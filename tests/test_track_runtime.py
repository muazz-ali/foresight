"""Isaac-free checks for control/track_runtime.py (per-frame tracking glue for eval_policy)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from interfaces.state import ObjectState
from interfaces.wrist_cam import WristMount, project_points, wrist_cam_pose_world
from perception.camera import PinholeCamera
from perception.wrist_measure import TRACK, NumpyColourTracker, finger_mask
from control.track_runtime import (
    HANDOFF_CODES,
    LOG_KEYS,
    TrackConfig,
    TrackRuntime,
    radius_from_box,
    static_measurement,
    truth_diagnostics,
)

H = 1.0 / 30.0
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # TCP pointing down (robot.init_pose)
RED, GREEN, GREY = (200, 40, 40), (40, 170, 60), (128, 128, 128)
R_OBJ = 0.02
PLANE_Z = 0.02
# sim/mode2_cfg.yaml static camera: 480×360, fx 240, at (1, 0, 0.7), XYZ Euler (0, 50, 90).
CAM_CFG = {"static_camera": {"width": 480, "height": 360, "focal_length": 2.3, "horizontal_aperture": 4.6,
                             "position": [1.0, 0.0, 0.7], "rotation_deg": [0.0, 50.0, 90.0]}}
CAM = PinholeCamera.from_cfg(CAM_CFG)


# ----------------------------------------------------------------------------- fakes
def mount() -> WristMount:
    return WristMount()


def render(m, ee, q, objs, gripper_width=None):
    """Grey wrist image, disks (far first) at projected centres with r = fx·r/d, fingers dark
    (copy of tests/test_wrist_measure.render)."""
    img = np.full((m.height, m.width, 3), GREY, np.uint8)
    pose = wrist_cam_pose_world(ee, q, m)
    vv, uu = np.mgrid[: m.height, : m.width]
    proj = []
    for p, r, col in objs:
        uv, d = project_points(np.asarray(p, float), pose, m)
        if d[0] > m.near_m and np.all(np.isfinite(uv[0])):
            proj.append((d[0], uv[0], m.fx * r / d[0], col))
    for _, uv, rp, col in sorted(proj, key=lambda x: -x[0]):
        img[(uu - uv[0]) ** 2 + (vv - uv[1]) ** 2 <= rp * rp] = col
    img[finger_mask(m, gripper_width)] = (30, 30, 30)
    return img


def static_seed_image(col=RED):
    img = np.full((200, 200, 3), (150, 120, 90), np.uint8)
    vv, uu = np.mgrid[:200, :200]
    img[(uu - 100) ** 2 + (vv - 100) ** 2 <= 12**2] = col
    return img, np.array([100.0, 100.0, 12.0, 12.0])


class FakeEst:
    """Duck-typed StaticCamEstimator after ``step``: the attributes TrackRuntime reads."""

    def __init__(self, camera=CAM, plane_z=PLANE_Z):
        self.camera = camera
        self.plane_z = plane_z
        self.uv_bias_px = np.zeros(2)
        self.last_lift_xy = None
        self.last_uv = None
        self.last_gated = False
        self.n_redetects = 0

    def see(self, p, rng=None, sigma=0.001):
        self.last_gated = False
        self.last_uv = self.camera.project(np.asarray(p, float))
        n = np.zeros(2) if rng is None else rng.normal(0, sigma, 2)
        self.last_lift_xy = np.asarray(p, float)[:2] + n

    def blind(self, gated=True):
        self.last_lift_xy = self.last_uv = None
        self.last_gated = gated


def kstate(p, v=(0.0, 0.0), valid=True, t=0.0):
    return ObjectState(np.r_[np.asarray(p, float)[:2], PLANE_Z], np.r_[np.asarray(v, float), 0.0],
                       np.eye(6) * 1e-6, t, valid)


def approach(cfg: TrackConfig, *, bias=(0.0, 0.0, 0.0), n_hover=15, v_desc=0.15, lag_s=0.05, n_static_off=20,
             latched_from=None, seed=0, static_vel_err=(0.0, 0.0), static_err_tref=0.0, static_offset_from=None,
             wrist_blank=(), depth_fn=None):
    """Object slides +y at 0.2 m/s; TCP follows with ``lag_s`` lag and descends 0.30 m to the
    centre height. Static points every frame except the last ``n_static_off`` (hand-gated).
    The wrist image is rendered from the TRUE TCP; the runtime gets the TCP reported with
    ``bias`` (robot translation error, same for camera chain and TCP).
    ``static_vel_err``: static points are off by δv·(t − ``static_err_tref``) (a velocity error
    the CV fit inherits, ~zero position error around t_ref);
    ``static_offset_from``: from that frame on the static points are 5 cm off (must be unused);
    ``wrist_blank``: frames whose wrist image shows no object;
    ``depth_fn(tcp, p) -> m``: finger-window wrist depth passed to the runtime (None: not passed)."""
    rng = np.random.default_rng(seed)
    m = mount()
    v_obj = np.array([0.0, 0.2])
    obj = lambda t: np.r_[np.array([0.5, -0.25]) + v_obj * t, PLANE_Z]
    n_desc = round(0.30 / v_desc / H)
    N = n_hover + n_desc + 1
    dist_p = np.array([0.56, -0.25 + 0.2 * N * H * 0.6, PLANE_Z])
    rt = TrackRuntime(cfg, mount=m, tracker=NumpyColourTracker())
    img0, box0 = static_seed_image()
    rt.seed(img0, box0, PLANE_Z, R_OBJ)
    est = FakeEst()
    b = np.asarray(bias, float)
    rec = []
    for k in range(N):
        t = k * H
        p = obj(t)
        tcp = np.r_[obj(t - lag_s)[:2], PLANE_Z + 0.30 - v_desc * H * max(0, k - n_hover)]
        tcp[2] = max(tcp[2], PLANE_Z)
        objs = [] if k in wrist_blank else [(p, R_OBJ, RED)]
        rgb = render(m, tcp, DOWN, objs + [(dist_p, R_OBJ, GREEN)])
        static_on = k < N - n_static_off
        p_static = p + np.r_[np.asarray(static_vel_err, float) * (t - static_err_tref), 0.0]
        if static_offset_from is not None and k >= static_offset_from:
            p_static = p_static + np.array([0.05, 0.0, 0.0])
        est.see(p_static, rng) if static_on else est.blind()
        latched = latched_from is not None and k >= latched_from
        out = rt.step(t, None, rgb, est, tcp + b, DOWN, None, 0.08, latched=latched,
                      wrist_depth_m=None if depth_fn is None else depth_fn(tcp, p))
        rec.append({"k": k, "t": t, "p": p, "tcp": tcp, "ee_rep": tcp + b, "out": out, "static_on": static_on,
                    "gap": float(np.linalg.norm(p - tcp))})
    return rt, rec


# ----------------------------------------------------------------------------- kalman (default)
def test_default_config_is_todays_kalman_path():
    cfg = TrackConfig()
    assert (cfg.mode, cfg.wrist, cfg.require_valid_to_close) == ("kalman", False, False)
    assert not hasattr(cfg, "servo") and not hasattr(cfg, "velocity_source")  # removed 2026-12-20


def test_kalman_mode_returns_estimator_state_unchanged():
    rt = TrackRuntime(TrackConfig())
    assert rt.fit is None and rt.handoff is None
    est = FakeEst()
    est.see([0.55, -0.1, PLANE_Z])
    st = kstate([0.551, -0.099], v=(0.1, 0.0))
    before = (st.position.copy(), st.velocity.copy(), st.covariance.copy(), st.timestamp, st.valid)
    lift_before = est.last_lift_xy.copy()
    out = rt.step(0.0, None, None, est, np.array([0.5, 0.0, 0.3]), DOWN, None, 0.08, est_state=st)
    assert out.state is st
    np.testing.assert_array_equal(st.position, before[0])
    np.testing.assert_array_equal(st.velocity, before[1])
    np.testing.assert_array_equal(st.covariance, before[2])
    assert (st.timestamp, st.valid) == before[3:]
    np.testing.assert_array_equal(est.last_lift_xy, lift_before)
    np.testing.assert_array_equal(out.anchor_xy, st.position[:2])
    assert not out.align_active and out.close_ok
    assert set(out.log) == set(LOG_KEYS)
    assert out.log["handoff_state"] == HANDOFF_CODES["OFF"] and out.log["static_meas_valid"] == 1.0
    assert out.log["kf_pos_x"] == pytest.approx(0.551) and np.isnan(out.log["fit_pos_x"])
    # None state passes through too; dedup on a repeated capture time.
    assert rt.step(H, None, None, est, np.zeros(3), DOWN, est_state=None).state is None
    again = rt.step(H, None, None, est, np.zeros(3), DOWN, est_state=st)
    assert again.state is None and rt.n_frames == 2
    # Coast bookkeeping without measurements (max_blind_s).
    est.blind()
    for k in range(2, 6):
        rt.step(k * H, None, None, est, np.zeros(3), DOWN, est_state=st)
    assert rt.episode_summary()["max_blind_s"] == pytest.approx(4 * H)


def test_config_validation():
    for bad in (dict(mode="x"), dict(mode="fusion"), dict(wrist=True), dict(mode="cv", wrist=True),
                dict(mode="handoff"), dict(mode="handoff", wrist=True, wrist_tracker="cnn"),
                dict(static_tracker="learned")):
        with pytest.raises(ValueError):
            TrackRuntime(TrackConfig(**bad), mount=mount())
    with pytest.raises(ValueError):
        TrackRuntime(TrackConfig(mode="handoff", wrist=True, wrist_tracker="numpy"))  # no mount
    for gone in ("servo", "velocity_source", "fuser_kwargs"):
        with pytest.raises(TypeError):
            TrackConfig(**{gone: None})


def test_noise_file_loads_and_rejects_typos(tmp_path: Path):
    p = tmp_path / "noise.json"
    p.write_text(json.dumps({"static": {"pix_sigma": 2.0}, "wrist": {"pix_sigma": 0.7, "uv_bias_px": [0.5, -0.5]},
                             "fit": {"min_frames": 8}, "handoff": {"confirm_frames": 3}}))
    cfg = TrackConfig(mode="handoff", wrist=True, wrist_tracker="numpy").load_noise(p)
    assert cfg.static_noise.pix_sigma == 2.0 and cfg.wrist_noise.pix_sigma == 0.7
    assert cfg.wrist_noise.uv_bias_px == (0.5, -0.5)
    rt = TrackRuntime(cfg, mount=mount())
    assert rt.fit.min_frames == 8 and rt.handoff.p.confirm_frames == 3
    meta = cfg.to_meta()
    assert meta["noise_path"] == str(p) and meta["handoff_codes"]["TRACK"] == 2
    assert meta["verdict_codes"]["ok"] == 1 and meta["freeze_codes"]["frozen"] == 6 and "phase_codes" in meta
    json.dumps(meta)
    p.write_text(json.dumps({"fuser": {"min_frames": 8}}))  # old key name: explicit hint, not a silent miss
    with pytest.raises(ValueError, match="renamed to 'fit'"):
        TrackConfig().load_noise(p)
    p.write_text(json.dumps({"fit": {"min_frame": 8}}))
    with pytest.raises(ValueError, match="unknown CV fit"):
        TrackConfig().load_noise(p)
    p.write_text(json.dumps({"statik": {}}))
    with pytest.raises(ValueError):
        TrackConfig().load_noise(p)
    p.write_text(json.dumps({"static": {"pix_sigmaa": 1.0}}))
    with pytest.raises(TypeError):
        TrackConfig().load_noise(p)


# ----------------------------------------------------------------------------- static measurement
def test_static_measurement_cov_from_jacobian_and_none_when_gated():
    est = FakeEst()
    est.see([0.55, -0.1, PLANE_Z])
    cfg = TrackConfig()
    m = static_measurement(est, 0.5, cfg.static_noise)
    assert m.source == "static" and m.t == 0.5
    np.testing.assert_allclose(m.xy, [0.55, -0.1])
    # 1 px at ~0.9 m range / fx 240 ≈ 3–6 mm σ along the slanted axis, plus calib/plane terms.
    sig = np.sqrt(np.linalg.eigvalsh(m.cov))
    assert 0.002 < sig.min() and sig.max() < 0.010
    est.blind()
    assert static_measurement(est, 0.5, cfg.static_noise) is None
    est.see([0.55, -0.1, PLANE_Z])
    est.last_gated = True
    assert static_measurement(est, 0.5, cfg.static_noise) is None


def test_radius_from_static_box():
    p = np.array([0.6, -0.05, 0.03])
    box = CAM.project_box(p, np.full(3, 0.06))
    r = radius_from_box(CAM, box, p[2])
    assert 0.025 < r < 0.04  # projected cube box is a little wider than the radius


# ----------------------------------------------------------------------------- cv (static-only fit)
def test_cv_static_only_coasts_through_blackout():
    rt, rec = approach(TrackConfig(mode="cv"))
    assert rt.handoff is None and rt.fit is not None
    coast = [r["out"].log["coast_duration_s"] for r in rec if not r["static_on"]]
    assert coast[-1] == pytest.approx(20 * H)
    assert not rec[-1]["out"].state.valid  # 0.67 s > max_coast_s 0.30
    assert rt.episode_summary()["max_blind_s"] == pytest.approx(20 * H)
    assert all(r["out"].log["handoff_state"] == -1 for r in rec)
    assert all(r["out"].log["fit_pushed"] == 1.0 for r in rec)
    # The fit state is the policy state; the anchor is p̂ (no wrist in this mode).
    for r in rec[15:]:
        out = r["out"]
        np.testing.assert_allclose(out.state.position[:2], [out.log["fit_pos_x"], out.log["fit_pos_y"]])
        np.testing.assert_allclose(out.anchor_xy, out.state.position[:2])
        assert out.log["anchor_code"] == 0.0 and not out.align_active
    s = rt.episode_summary()
    assert "freeze_t" not in s and "timeline" not in s  # handoff-only keys stay out of the cv summary
    # Before the blackout the CV fit follows the object closely (σ 1 mm points).
    on = [r for r in rec if r["static_on"]][-1]
    assert np.linalg.norm(on["out"].state.position[:2] - on["p"][:2]) < 0.002


# ----------------------------------------------------------------------------- close gate
def test_require_valid_to_close_blocks_only_when_invalid_and_wrist_not_tracking():
    est = FakeEst()
    est.see([0.55, -0.1, PLANE_Z])
    off = TrackRuntime(TrackConfig())
    on = TrackRuntime(TrackConfig(require_valid_to_close=True))
    for k, (st, want_on) in enumerate([(kstate([0.55, -0.1], valid=True), True),
                                       (kstate([0.55, -0.1], valid=False), False), (None, False)]):
        assert off.step(k * H, None, None, est, np.zeros(3), DOWN, est_state=st).close_ok
        assert on.step(k * H, None, None, est, np.zeros(3), DOWN, est_state=st).close_ok is want_on
    # cv mode: an invalid fit (min_frames never reached) holds every close; valid → allowed.
    cfg = TrackConfig(mode="cv", require_valid_to_close=True, fit_kwargs={"min_frames": 200, "max_frames": 200})
    _, rec = approach(cfg)
    assert all(not r["out"].state.valid and not r["out"].close_ok for r in rec)
    _, rec = approach(TrackConfig(mode="cv", require_valid_to_close=True))
    assert all(r["out"].close_ok == r["out"].state.valid for r in rec)
    assert any(r["out"].close_ok for r in rec) and not all(r["out"].close_ok for r in rec)


# ----------------------------------------------------------------------------- after-the-fact scoring
def test_truth_diagnostics():
    T = 30
    obj = np.c_[np.linspace(0.5, 0.6, T), np.zeros(T)]
    est = obj + np.array([0.003, 0.004])  # 5 mm everywhere
    est[20] = obj[20] + [0.0, 0.010]  # 10 mm at the close row
    grip = np.ones(T)
    grip[20:] = 0.0
    ee_post = np.c_[obj, np.full(T, 0.05)]
    obj_post = np.c_[obj, np.full(T, 0.02)]
    d = truth_diagnostics(est, obj, grip, ee_post, obj_post, {"lime": np.array([0.6, 0.012, 0.02])},
                          anchor_xy=obj)
    assert d["first_close_row"] == 20
    assert d["est_err_at_close_mm"] == pytest.approx(10.0)
    assert d["est_err_last10_mm"] == pytest.approx(5.0)
    assert d["hand_obj_dist_at_close_mm"] == pytest.approx(30.0) and d["hand_obj_xy_at_close_mm"] == pytest.approx(0.0)
    assert d["anchor_err_at_close_mm"] == pytest.approx(0.0)
    # Distractor 12 mm beside the target at the close row; p̂ is 10 mm off toward... not nearer.
    assert d["wrong_object"] is False
    d2 = truth_diagnostics(est, obj, grip, ee_post, obj_post, {"lime": obj[20] + [0.0, 0.011]})
    assert d2["wrong_object"] is True
    d3 = truth_diagnostics(est, obj, np.ones(T), ee_post, obj_post, None)
    assert d3["first_close_row"] is None and d3["est_err_at_close_mm"] is None and d3["wrong_object"] is None
    assert not d3["distractors_available"]


def test_summarize_tracking_table(tmp_path: Path, capsys):
    from eval.summarize_tracking import main

    def rec(ok, err, blind, wrong, speed=0.1):
        return {"success": ok, "b1_success": ok, "speed_m_s": speed,
                "track": {"summary": {"max_blind_s": blind, "max_blind_all_s": 7.0, "frames_wrist_track": 10},
                          "diag": {"est_err_at_close_mm": err, "est_err_last10_mm": err, "wrong_object": wrong,
                                   "hand_obj_dist_at_close_mm": 20.0}}}
    arm = tmp_path / "hsv_cv"
    arm.mkdir()
    recs = [rec(True, 2.0, 0.03, False), rec(False, 6.0, 0.6, True, 0.2), rec(True, None, 0.0, None)]
    (arm / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    rows = main([str(arm), "--json", str(tmp_path / "t.json")])
    s = rows["hsv_cv"]
    assert s["n"] == 3 and s["success"] == pytest.approx(2 / 3) and s["n_closed"] == 2
    assert s["est_err_at_close_med_mm"] == pytest.approx(4.0) and s["wrong_object_rate"] == pytest.approx(0.5)
    assert s["max_blind_med_s"] == pytest.approx(0.03)
    assert "hsv_cv" in capsys.readouterr().out and (tmp_path / "t.json").exists()
    by = main([str(arm), "--by-speed"])
    assert set(by) == {"hsv_cv v0.10", "hsv_cv v0.20"}


def test_eval_policy_default_path_only_substitutes_behind_flags():
    """Static sanity (eval_policy imports torch): in the default kalman mode the runtime's
    output never replaces the estimator state, the anchor or the gripper command."""
    src = (Path(__file__).resolve().parents[1] / "scripts" / "eval_policy.py").read_text()
    assert 'if runtime.cfg.mode != "kalman":\n                filt_state = trk.state' in src
    assert src.count("filt_state = trk.state") == 1
    assert "if trk is not None and trk.align_active and last_est is not None:\n            anchor_src = ObjectState(" in src
    assert "trk is not None and runtime.cfg.close_gate_on and not vgate_done" in src
    for gone in ("--wrist-servo", "--velocity-source", "--servo-gap-m", "--wrist-hard-cap-m", "--wrist-tilt-deg",
                 "--fuser-min-frames", "servo_active", "perception.fusion"):
        assert gone not in src, gone  # removed 2026-12-20 (parallel fusion / servo / tilt)
    for flag, default in (("--track-mode", '"kalman"'), ("--wrist-track", '"off"'),
                          ("--require-valid-to-close", '"off"')):
        i = src.index(f'p.add_argument("{flag}"')
        assert f"default={default}" in src[i:i + 200], flag


def test_warmup_frames_resolver_defaults():
    """--filter-warmup-frames: kalman keeps today's default (None → FILTER_WARMUP_BEFORE),
    cv / handoff default to min_frames − 1 so the first plan sees a valid CV fit."""
    import ast
    import types
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "eval_policy.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "resolve_warmup_frames")
    ns: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "eval_policy", "exec"), ns)
    f, A = ns["resolve_warmup_frames"], (lambda **k: types.SimpleNamespace(**k))
    from perception.cv_fit import CVFit

    assert f(A(filter_warmup_frames=None, track_mode="kalman")) is None
    assert f(A(filter_warmup_frames=None, track_mode="cv")) == CVFit().min_frames - 1
    assert f(A(filter_warmup_frames=4, track_mode="cv")) == 4


def test_max_blind_counts_only_before_the_grasp_latch():
    """After the HoldLatch latches the object is in the hand (hidden by design): that carry
    must not count as blind (scout 2026-12-20 read ~7 s from it)."""
    rt, rec = approach(TrackConfig(mode="cv"))
    pre = rt.episode_summary()["max_blind_s"]
    est = FakeEst()
    est.blind()
    for k in range(1, 60):  # 2 s of carry, static gated, latched
        rt.step(rec[-1]["t"] + k * H, None, None, est, np.array([0.5, 0.0, 0.3]), DOWN, None, 0.02,
                latched=True)
    s = rt.episode_summary()
    assert s["max_blind_s"] == pytest.approx(pre)
    assert s["max_blind_all_s"] > 1.9


def test_summary_drops_old_whole_episode_blind_and_reads_h5(tmp_path: Path):
    import h5py

    from eval.summarize_tracking import blind_from_h5, summarize

    old = {"success": False, "track": {"summary": {"max_blind_s": 7.6}, "diag": {}}}
    assert summarize([old])["max_blind_med_s"] is None  # whole-episode value: not W3
    c = np.r_[np.zeros(30), np.arange(1, 6) * H, np.zeros(5), np.arange(1, 200) * H]
    lat = np.r_[np.zeros(40), np.ones(199)]
    with h5py.File(tmp_path / "eval_model_v0.10_s1_cond.h5", "w") as h:
        h["trk_coast_duration_s"], h["hold_latched"] = c, lat
    assert blind_from_h5(tmp_path) == pytest.approx([5 * H])
    assert blind_from_h5(tmp_path, 0.2).size == 0


def test_wrist_track_error_tool(tmp_path: Path, capsys):
    import h5py

    from tools.diag.wrist_track_error import main

    n = 40
    truth = np.c_[np.linspace(0.5, 0.6, n), np.zeros(n), np.full(n, 0.03)]
    with h5py.File(tmp_path / "eval_model_v0.10_s1_cond.h5", "w") as h:
        h["hold_latched"] = np.r_[np.zeros(30), np.ones(10)]
        h["obj_pos_capture"] = truth
        h["trk_coast_duration_s"] = np.zeros(n)
        h["trk_wrist_meas_valid"] = np.r_[np.zeros(20), np.ones(20)]
        h["trk_wrist_u"], h["trk_wrist_v"] = np.full(n, 243.0), np.full(n, 184.0)
        h["point_box_wrist"] = np.c_[np.full(n, 240.0), np.full(n, 180.0), np.full(n, 20.0), np.full(n, 20.0)]
        h["point_wrist_valid"] = np.ones(n)
        h["trk_wrist_meas_x"], h["trk_wrist_meas_y"] = truth[:, 0] + 0.004, np.full(n, 0.003)
        h["trk_fit_pos_x"], h["trk_fit_pos_y"] = truth[:, 0], np.full(n, 0.001)
        h["trk_anchor_x"], h["trk_anchor_y"] = truth[:, 0], np.full(n, 0.0002)
        h["trk_wrist_reason_code"] = np.r_[np.full(20, 13.0), np.ones(20)]
        h["trk_verdict_code"] = np.r_[np.full(20, 3.0), np.full(5, 5.0), np.full(15, 1.0)]
        h["trk_freeze_code"] = np.r_[np.full(15, 2.0), [4.0], np.full(24, 6.0)]
        h["trk_handoff_phase"] = np.r_[np.full(15, 1.0), np.full(5, 2.0), np.full(20, 3.0)]
    (e,) = main([str(tmp_path)])
    assert e["pre_frames"] == 30 and e["wrist_points"] == 10
    assert e["pix_err_med_px"] == pytest.approx(5.0) and e["hit_err_med_mm"] == pytest.approx(5.0)
    assert e["static_err_last10_mm"] == pytest.approx(1.0) and e["anchor_err_last10_mm"] == pytest.approx(0.2)
    assert e["reasons"] == {"far": 20, "ok": 10}
    assert e["verdicts"] == {"no_wrist": 20, "misaligned": 5, "ok": 5}
    assert e["freeze"] == {"live_wait_wrist": 15, "freeze_wrist_track": 1, "frozen": 14}
    assert e["phases"] == {"static_fit": 15, "frozen_wait_wrist": 5, "align": 10}
    # A pre-2026-12-20 run (trk_fused_pos_*) still gives the static error.
    with h5py.File(tmp_path / "eval_model_v0.10_s1_cond.h5", "a") as h:
        h["trk_fused_pos_x"], h["trk_fused_pos_y"] = h["trk_fit_pos_x"][:], h["trk_fit_pos_y"][:]
        del h["trk_fit_pos_x"], h["trk_fit_pos_y"]
    (e,) = main([str(tmp_path)])
    assert e["static_err_last10_mm"] == pytest.approx(1.0)
    assert "verdict codes" in capsys.readouterr().out


# ----------------------------------------------------------------------------- 2026-12-20 review fixes
ROOT = Path(__file__).resolve().parents[1]


def _ast_fn(path: Path, name: str, ns: dict | None = None):
    """Extract one top-level function from a module that imports torch (eval_policy)."""
    import ast

    src = path.read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {} if ns is None else ns
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def test_every_wrist_reason_string_has_a_non_negative_code():
    """grep perception/wrist_measure.py for every reason it can emit; none may log -1 / unknown."""
    import re

    from control.track_runtime import WRIST_REASON_CODES, wrist_reason_code

    src = (ROOT / "perception" / "wrist_measure.py").read_text()
    reasons = set(re.findall(r'reason\s*=\s*"([a-z_]*)"', src))
    reasons |= set(re.findall(r'return False, "([a-z_]+)"', src))
    reasons |= set(re.findall(r'return None, uv, vis, "([a-z_]+)"', src))
    reasons |= set(re.findall(r'return m, uv, vis, "([a-z_]+)"', src))
    reasons |= set(re.findall(r'return "([a-z_]+)"', src))  # _check
    reasons |= set(re.findall(r'WristResult\(None, self\.state, nan, nan, "([a-z_]+)"\)', src))
    reasons |= {f"init({w})" for w in re.findall(r'return True, "([a-z_]+)"', src)}
    reasons.add("")  # WristResult default before a reason is set
    assert {"low_conf", "occluded", "identity", "init(gap)", "init(static_lost)", "no_state"} <= reasons
    codes = {r: wrist_reason_code(r) for r in reasons}
    assert all(c >= 0 and c != WRIST_REASON_CODES["unknown"] for c in codes.values()), codes
    assert len(set(WRIST_REASON_CODES.values())) == len(WRIST_REASON_CODES)  # codes are unique
    assert wrist_reason_code("something new") == 99


def test_track_entry_logs_an_init_code_and_no_unknown_reason():
    rt, rec = approach(_ho())
    codes = {r["out"].log["wrist_reason_code"] for r in rec}
    assert codes & {101.0, 102.0, 103.0}  # TRACK entry logged as init(...), not -1
    assert -1.0 not in codes and 99.0 not in codes
    assert rt.episode_summary()["n_unknown_wrist_reason"] == 0


def _blind_run(pattern):
    """Kalman-mode runtime; ``pattern`` = per frame (static seen?, latched?)."""
    rt = TrackRuntime(TrackConfig())
    est = FakeEst()
    for k, (seen, latched) in enumerate(pattern):
        est.see([0.5, 0.0, PLANE_Z]) if seen else est.blind()
        rt.step(k * H, None, None, est, np.zeros(3), DOWN, est_state=None, latched=latched)
    return rt.episode_summary()


def test_blind_counts_again_after_a_miss_unlatches():
    # 10 seen, 5 blind latched (closing), then the close misses: 5 blind unlatched.
    s = _blind_run([(True, False)] * 10 + [(False, True)] * 5 + [(False, False)] * 5)
    assert s["max_blind_s"] == pytest.approx(10 * H)  # the old first-latch rule gave 0
    assert s["max_blind_all_s"] == pytest.approx(10 * H) and not s["never_measured"]
    s2 = _blind_run([(True, False)] * 10 + [(False, True)] * 10)
    assert s2["max_blind_s"] == pytest.approx(0.0) and s2["max_blind_all_s"] == pytest.approx(10 * H)


def test_never_measured_reports_time_since_seed():
    s = _blind_run([(False, False)] * 10)
    assert s["never_measured"] is True and s["max_blind_s"] == pytest.approx(9 * H)


def test_blind_from_h5_per_frame_latch_record_paths_and_never_measured(tmp_path: Path):
    import h5py

    from eval.summarize_tracking import blind_from_h5, blind_one_h5

    c = np.r_[np.zeros(10), np.arange(1, 11) * H]
    lat = np.r_[np.zeros(10), np.ones(5), np.zeros(5)]  # miss: unlatched again for the last 5
    other = tmp_path / "elsewhere"
    other.mkdir()
    f = other / "eval_model_v0.10_s7_cond.h5"
    with h5py.File(f, "w") as h:
        h["trk_coast_duration_s"], h["hold_latched"] = c, lat
        h["trk_t_capture"] = np.arange(20) * H
    assert blind_one_h5(f) == (pytest.approx(10 * H), False)
    # rec["h5"] points outside the arm dir: used as is; a moved run falls back to arm_dir/<name>.
    assert blind_from_h5(tmp_path, recs=[{"h5": str(f), "speed_m_s": 0.1, "seed": 7}]) == pytest.approx([10 * H])
    assert blind_from_h5(tmp_path).size == 0  # glob of arm_dir finds nothing
    with h5py.File(tmp_path / "eval_model_v0.10_s8_cond.h5", "w") as h:
        h["trk_coast_duration_s"], h["hold_latched"] = np.full(6, np.nan), np.zeros(6)
        h["trk_t_capture"] = 1.0 + np.arange(6) * H
    assert blind_one_h5(tmp_path / "eval_model_v0.10_s8_cond.h5") == (pytest.approx(5 * H), True)
    moved = [{"h5": "/gone/eval_model_v0.10_s8_cond.h5", "speed_m_s": 0.1, "seed": 8}]
    assert blind_from_h5(tmp_path, 0.1, moved) == pytest.approx([5 * H])


def test_every_log_key_is_logged_every_frame_with_the_right_length(tmp_path: Path):
    import h5py

    from control.track_runtime import EVAL_LOG_KEYS
    from sim.collect import write_episode_h5

    assert set(EVAL_LOG_KEYS) <= set(LOG_KEYS) and len(set(LOG_KEYS)) == len(LOG_KEYS)
    for cfg in (TrackConfig(), TrackConfig(mode="cv"), _ho()):
        rt, rec = approach(cfg)
        logs = [r["out"].log for r in rec]
        assert all(list(lg) == list(LOG_KEYS) for lg in logs)
        ep = {f"trk_{k}": np.asarray([float(lg[k]) for lg in logs]) for k in LOG_KEYS}
        ep["object_pos"] = np.zeros((len(rec), 3))
        write_episode_h5(tmp_path / "e.h5", ep, attrs={"label_timing": "capture"})
        with h5py.File(tmp_path / "e.h5", "r") as h:
            assert h.attrs["label_timing"] == "capture"
            for k in LOG_KEYS:
                assert h[f"trk_{k}"].shape == (len(rec),), k
        np.testing.assert_allclose(ep["trk_t_capture"], [r["t"] for r in rec])
        for k in EVAL_LOG_KEYS:
            assert np.all(np.isnan(ep[f"trk_{k}"]))  # eval_policy fills these
        for k in ("t_capture", "state_valid", "close_ok", "tcp_vel_x", "gripper_width", "static_meas_valid",
                  "static_src", "last_gated", "handoff_state", "repoint_count"):
            assert np.isfinite(ep[f"trk_{k}"]).all(), (cfg.mode, k)
        if cfg.mode == "kalman":
            assert np.isfinite(ep["trk_static_meas_x"][:5]).all() and np.isfinite(ep["trk_static_u"][:5]).all()
            assert np.all(np.isnan(ep["trk_fit_pushed"])) and np.all(np.isnan(ep["trk_handoff_phase"]))
            continue
        assert np.isfinite(ep["trk_n_window"]).all() and np.isfinite(ep["trk_fit_flags"][ep["trk_fit_pushed"] == 1]).all()
        if cfg.mode == "cv":
            assert np.all(ep["trk_fit_pushed"] == 1) and np.all(np.isnan(ep["trk_verdict_code"]))
            continue
        # handoff: every decision column is filled on every frame.
        for k in ("handoff_phase", "freeze_code", "frozen", "unfreeze_count", "verdict_code", "align_active",
                  "align_n_hits", "anchor_code", "fit_pushed", "fit_pos_x", "wrist_miss_count"):
            assert np.isfinite(ep[f"trk_{k}"]).all(), k
        trk = ep["trk_handoff_state"] == HANDOFF_CODES[TRACK]
        for k in ("wrist_u_raw", "wrist_score", "wrist_gate_px", "wrist_depth_m", "wrist_gap_m",
                  "wrist_plane_z", "wrist_rel_x", "wrist_meas_x"):
            assert np.isfinite(ep[f"trk_{k}"][trk]).sum() >= 20, k
        np.testing.assert_allclose(ep["trk_wrist_plane_z"][trk], PLANE_Z)
        al = ep["trk_align_active"] == 1
        assert al.sum() >= 20 and set(ep["trk_anchor_code"][al]) == {1.0}
        for k in ("align_hit_age_s", "align_hit_spread_mm", "align_dx_preclip", "align_corr_mm", "align_err_lead_mm",
                  "verdict_rel_lead_x"):
            assert np.isfinite(ep[f"trk_{k}"][al]).all(), k
        s = rt.episode_summary()
        ev = s["handoff_events"]
        assert ev and ev[0][1:3] == ["FAR", "ACQUIRE"] and any(e[2] == "TRACK" for e in ev)
        assert s["handoff_n_init"] >= 1 and s["fit_nonfinite_drops"] == 0
        json.dumps(s)


def test_cli_gate_overrides_reach_handoff_and_fit():
    cfg = TrackConfig(mode="handoff", wrist=True, wrist_tracker="numpy")
    cfg.override(handoff={"gate_r_k": 0.7, "min_conf": None}, fit={"min_frames": 12})
    assert cfg.handoff_params == {"gate_r_k": 0.7} and cfg.fit_kwargs == {"min_frames": 12}
    rt = TrackRuntime(cfg, mount=mount(), tracker=NumpyColourTracker())
    assert rt.handoff.p.gate_r_k == 0.7 and rt.handoff.p.min_conf == 0.3
    assert rt.fit.min_frames == 12
    r = cfg.resolved()
    assert r["handoff_params"]["gate_r_k"] == 0.7 and r["fit_params"]["min_frames"] == 12
    assert r["fit_params"]["gate_d2"] == pytest.approx(9.21) and "wrist_hard_cap_m" not in r["fit_params"]
    json.dumps(r)
    with pytest.raises(TypeError):
        TrackConfig().override(handoff={"gate_rk": 1.0})
    with pytest.raises(ValueError, match="unknown CV fit"):
        TrackConfig().override(fit={"wrist_hard_cap_m": 0.01})


def test_track_config_from_args_and_warmup_honour_overrides():
    import types

    ep = ROOT / "scripts" / "eval_policy.py"
    tcfa = _ast_fn(ep, "track_config_from_args")
    warm = _ast_fn(ep, "resolve_warmup_frames")
    A = lambda **k: types.SimpleNamespace(**k)  # noqa: E731
    cfg = tcfa(A(track_mode="handoff", wrist_track="on", wrist_tracker="numpy", wrist_gate_r_k=0.8,
                 wrist_min_conf=0.2, fit_min_frames=6))
    assert cfg.handoff_params == {"gate_r_k": 0.8, "min_conf": 0.2}
    assert cfg.fit_kwargs == {"min_frames": 6}
    assert warm(A(filter_warmup_frames=None, track_mode="handoff"), cfg) == 5
    assert warm(A(filter_warmup_frames=None, track_mode="cv", fit_min_frames=7)) == 6
    assert warm(A(filter_warmup_frames=None, track_mode="kalman"), cfg) is None
    default = tcfa(A())
    assert default.mode == "kalman" and default.handoff_params == {} and default.fit_kwargs == {}
    assert TrackRuntime(cfg, mount=mount(), tracker=NumpyColourTracker()).fit.min_frames == 6
    with pytest.raises(ValueError):  # the wrist only exists in handoff
        tcfa(A(track_mode="cv", wrist_track="on"))


def test_truth_diagnostics_logs_distance_to_target_and_each_distractor():
    T = 30
    obj = np.c_[np.linspace(0.5, 0.6, T), np.zeros(T)]
    est = obj.copy()
    est[20] = obj[20] + [0.0, 0.010]
    grip = np.r_[np.ones(20), np.zeros(10)]
    post = np.c_[obj, np.full(T, 0.02)]
    d = truth_diagnostics(est, obj, grip, post, post, {"lime": obj[20] + [0.0, 0.030], "egg": [0.0, 0.0, 0.02]})
    assert d["dist_to_target_at_close_mm"] == pytest.approx(10.0)
    assert d["dist_to_distractors_at_close_mm"]["lime"] == pytest.approx(20.0)
    assert set(d["dist_to_distractors_at_close_mm"]) == {"lime", "egg"} and d["wrong_object"] is False
    assert truth_diagnostics(est, obj, grip, post, post, None)["dist_to_target_at_close_mm"] is None


def test_summary_counts_crashes_and_common_seeds(tmp_path: Path, capsys):
    from eval.summarize_tracking import main

    def ok(seed, success=True):
        return {"seed": seed, "speed_m_s": 0.1, "success": success, "track": {"summary": {}, "diag": {}}}

    crash = {"seed": 3, "speed_m_s": 0.1, "success": False, "failure": "crashed", "crashed": True}
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in [ok(1), ok(2, False), crash]) + "\n{torn")
    (b / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in [ok(1), ok(3)]) + "\n")
    rows = main([str(a), str(b)])
    assert rows["a"]["n"] == 3 and rows["a"]["n_crashed"] == 1
    assert rows["a"]["success"] == pytest.approx(1 / 3) and rows["a"]["success_completed"] == pytest.approx(0.5)
    rows = main([str(a), str(b), "--common-seeds"])
    assert rows["a"]["n"] == 1 and rows["b"]["n"] == 1 and rows["a"]["success"] == 1.0  # only seed 1
    assert "completed in all 2 arms" in capsys.readouterr().out


def test_run_records_crash_resume_and_meta(tmp_path: Path):
    from eval.run_records import (build_run_meta, crash_record, done_episodes, dumps, outcome_summary,
                                  read_metrics, write_run_meta)

    try:
        raise RuntimeError("boom")
    except RuntimeError as ex:
        rec = crash_record(ex, seed=9, speed=0.15, config={"arm": "handoff"})
    assert rec["failure"] == "crashed" and rec["error_type"] == "RuntimeError" and rec["error_msg"] == "boom"
    assert "RuntimeError: boom" in rec["traceback"] and rec["config"]["arm"] == "handoff"
    m = tmp_path / "metrics.jsonl"
    m.write_text(dumps(rec) + "\n" + dumps({"seed": 10, "speed_m_s": 0.15, "success": True,
                                            "x": np.float32(1.5), "a": np.arange(2)}) + "\n{\"torn")
    assert done_episodes(m) == {(0.15, 9), (0.15, 10)}
    o = outcome_summary(read_metrics(m))
    assert o == {"n": 2, "n_crashed": 1, "n_completed": 1, "success_all": 0.5, "success_completed": 1.0}
    noise = tmp_path / "noise.json"
    noise.write_text('{"wrist": {"pix_sigma": 1.0}}')
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"x" * 1000)
    args = SimpleNamespace(track_noise=str(noise), checkpoint=str(ck), _hidden=object(), p=Path("/x"))
    cfg = TrackConfig().load_noise(noise)
    meta = build_run_meta(args, root=tmp_path, track_cfg=cfg, mount=mount(),
                          checkpoints={"policy": str(ck), "missing": str(tmp_path / "nope"), "none": None},
                          argv=["eval_policy.py", "--x"])
    p = write_run_meta(tmp_path, meta)
    back = json.loads(p.read_text())
    assert back["git"] == {"sha": None, "dirty": None}  # tmp dir is no repository: tolerated
    assert back["argv"] == ["eval_policy.py", "--x"] and "_hidden" not in back["args"]
    assert back["noise_file"]["text"] == noise.read_text() and len(back["noise_file"]["sha256"]) == 64
    assert "tilt_deg" not in back["wrist_mount"] and len(back["wrist_mount"]["quat_wxyz"]) == 4
    assert back["checkpoints"]["policy"]["size"] == 1000 and not back["checkpoints"]["policy"]["partial"]
    assert back["checkpoints"]["missing"]["exists"] is False and back["checkpoints"]["none"] is None
    assert back["track"]["handoff_params"]["gate_r_k"] == 0.5 and back["track"]["wrist_noise"]["pix_sigma"] == 1.0
    assert "python" in back["versions"] and back["hostname"]


def test_eval_policy_robustness_and_capture_labels_wired():
    """Static checks (eval_policy imports torch / Isaac): capture-time wrist labels, crash
    records, consecutive-crash abort, resume, json default, config built once."""
    src = (ROOT / "scripts" / "eval_policy.py").read_text()
    assert "wrist_point_label(oracle_now.position, diag_size, ee_cap, ee_q_cap, diag_mount)" in src
    assert "wrist_cam_pose_world(ee_cap, ee_q_cap, diag_mount)" in src
    assert 'meta["label_timing"] = "capture"' in src and '"label_timing": str(meta.get("label_timing"' in src
    assert "crash_record(ex, seed=seed, speed=speed, config=run_cfg, tb=traceback.format_exc())" in src
    assert "args._consec_crashes >= max_cc" in src and '"--max-consecutive-crashes", type=int, default=5' in src
    assert '"--resume", action="store_true"' in src and "done_episodes(metrics_path)" in src
    assert "json.dumps(rec)" not in src and "fp.write(dumps(rec)" in src
    assert "track_cfg=track_cfg," in src and "track_cfg=track_config_from_args(args)" not in src
    assert src.count("args._track_cfg = track_config_from_args(args)") == 1
    assert "write_run_meta(out_dir, rm, name)" in src
    for k in ("delta_applied_s", "est_stale_s", "policy_grip_raw", "gate_wait_s", "time_perception_ms",
              "time_policy_ms", "time_control_ms"):
        assert f"{k}=" in src, k


# ----------------------------------------------------------------------------- handoff mode (2026-12-20)
from control.track_runtime import FREEZE_CODES, PHASE_CODES, VERDICT_CODES, cv_propagate  # noqa: E402


def _ho(**kw) -> TrackConfig:
    """Sequential handoff config; XY-only verdict unless the test gives a depth margin."""
    from perception.wrist_measure import WristNoise

    return TrackConfig(**{"mode": "handoff", "wrist": True, "wrist_tracker": "numpy", "verdict_top_margin_m": None,
                          "wrist_noise": WristNoise(centroid_dz_m=0.0), **kw})


def _freeze_k(rec) -> int:
    return next(r["k"] for r in rec if r["out"].log["frozen"] == 1.0)


def test_handoff_config_validation():
    TrackConfig(mode="handoff", wrist=True).validate()
    for bad in ({"wrist": False}, {"wrist": True, "align_tol_m": 0.04, "align_max_m": 0.03},
                {"wrist": True, "unfreeze_frames": 0}, {"wrist": True, "verdict_max_age_s": 0.0},
                {"wrist": True, "verdict_top_margin_m": -0.001}):
        with pytest.raises(ValueError):
            TrackConfig(mode="handoff", **bad).validate()
    assert TrackConfig(mode="handoff", wrist=True).close_gate_on and not TrackConfig().close_gate_on


def test_handoff_freezes_before_the_static_blind_and_never_uses_static_after():
    rt, rec = approach(_ho(), lag_s=0.0)
    kf = _freeze_k(rec)
    s = rt.episode_summary()
    # Frozen at the wrist takeover, while the static camera still saw the object.
    assert s["freeze_reason"] == "wrist_track" and rec[kf]["static_on"] and s["freeze_n_window"] >= 10
    assert rec[kf]["out"].log["handoff_state"] == HANDOFF_CODES[TRACK]
    assert all(r["out"].log["frozen"] == 1.0 for r in rec[kf:])
    assert all(r["out"].log["fit_accepted"] != 1.0 and r["out"].log["fit_pushed"] == 0.0 for r in rec[kf + 1:])
    assert s["n_fit_push_frozen"] == 0 and s["n_static_ignored"] == sum(r["static_on"] for r in rec[kf + 1:])
    # After the freeze the static estimate is exactly the CV forecast of the frozen state
    # (v constant, p linear in t); the policy state takes the wrist XY while aligning.
    st_f = rt._frozen
    for r in rec[kf + 1:]:
        out = r["out"]
        fc = cv_propagate(st_f, r["t"])
        np.testing.assert_allclose([out.log["fit_pos_x"], out.log["fit_pos_y"]], fc.position[:2], atol=1e-12)
        np.testing.assert_allclose(out.state.velocity, st_f.velocity, atol=1e-12)
        assert out.state.position[2] == pytest.approx(fc.position[2])
        if out.align_active:
            np.testing.assert_allclose(out.state.position[:2], out.anchor_xy, atol=1e-12)
        else:
            np.testing.assert_allclose(out.state.position, fc.position, atol=1e-12)
    # Static points 5 cm off after the freeze change nothing (static is not used).
    _, rec2 = approach(_ho(), lag_s=0.0, static_offset_from=kf + 1)
    for a, b in zip(rec[kf:], rec2[kf:]):
        np.testing.assert_allclose(a["out"].state.position, b["out"].state.position, atol=1e-12)
        np.testing.assert_allclose(a["out"].anchor_xy, b["out"].anchor_xy, atol=1e-12)
        assert a["out"].close_ok == b["out"].close_ok
    for r in rec:
        assert set(r["out"].log) == set(LOG_KEYS)


def test_handoff_freezes_on_the_static_hand_gate_when_the_wrist_never_tracks():
    blank = range(0, 200)
    rt, rec = approach(_ho(), lag_s=0.0, wrist_blank=blank)
    s = rt.episode_summary()
    assert s["freeze_reason"] == "static_gated"
    kf = _freeze_k(rec)
    assert not rec[kf]["static_on"] and rec[kf - 1]["static_on"]  # first blind frame
    assert s["n_align"] == 0 and s["n_verdict_ok"] == 0
    codes = {r["out"].log["verdict_code"] for r in rec}
    assert codes == {VERDICT_CODES["no_wrist"]} and not any(r["out"].close_ok for r in rec)


def test_handoff_alignment_cancels_robot_bias_and_gives_the_verdict():
    b = np.array([0.003, 0.004, 0.0])  # 5 mm reported-TCP error
    rt, rec = approach(_ho(), lag_s=0.0, bias=b)
    act = [r for r in rec if r["out"].align_active]
    assert len(act) >= 20 and all(r["out"].log["align_active"] == 1.0 for r in act)
    for r in act:
        out = r["out"]
        rel_true = r["p"][:2] - r["tcp"][:2]
        # The anchor relative to the REPORTED TCP is the true object − TCP offset: bias cancels.
        assert np.linalg.norm((out.anchor_xy - r["ee_rep"][:2]) - rel_true) < 0.001
        assert out.log["align_err_mm"] < 1.0 and out.log["align_clipped"] == 0.0
        assert out.close_ok and out.log["verdict_code"] == VERDICT_CODES["ok"]
        assert out.log["anchor_code"] == 1.0
    # The velocity feed-forward stays the static (frozen) one.
    kf = _freeze_k(rec)
    np.testing.assert_allclose(rec[-1]["out"].state.velocity, rec[kf]["out"].state.velocity)
    s = rt.episode_summary()
    assert s["n_align"] == len(act) and s["n_verdict_ok"] == len(act) and s["first_verdict_ok_t"] is not None
    # Blind time now ends at the last wrist hit: never more than one frame.
    assert s["max_blind_s"] <= H + 1e-9


def test_handoff_verdict_rejects_a_misaligned_hand():
    rt, rec = approach(_ho(), lag_s=0.10)  # TCP 20 mm behind the object (0.2 m/s × 0.1 s)
    act = [r for r in rec if r["out"].align_active]
    assert act and not any(r["out"].close_ok for r in rec)
    for r in act:
        assert r["out"].log["verdict_code"] == VERDICT_CODES["misaligned"]
        assert r["out"].log["align_err_lead_mm"] == pytest.approx(20.0, abs=1.5)
    assert rt.episode_summary()["n_verdict_ok"] == 0


def test_handoff_verdict_looks_one_close_time_ahead():
    """Same 10 mm offset now, but the hand moves 0.1 m/s slower than the object: in 0.18 s
    the offset grows by 18 mm → no verdict; with the hand matching the object → verdict."""
    rt = TrackRuntime(_ho(), mount=mount(), tracker=NumpyColourTracker())
    st = kstate([0.5, 0.0], v=(0.0, 0.2), t=1.0)
    log = dict.fromkeys(LOG_KEYS, np.nan)
    rt._wrist_hits = [(1.0, np.array([0.5, 0.0]))]
    ee = np.array([0.5, -0.008, 0.1])
    _, act, ok = rt._align_and_verdict(1.0, st, ee, np.array([0.0, 0.2]), False, None, log)
    assert act and ok and log["align_err_lead_mm"] == pytest.approx(8.0)
    _, _, ok = rt._align_and_verdict(1.0, st, ee, np.array([0.0, 0.1]), False, None, log)
    assert not ok and log["verdict_code"] == VERDICT_CODES["misaligned"]
    assert log["align_err_lead_mm"] == pytest.approx(8.0 + 18.0)
    # A hit older than verdict_max_age_s: anchor still used, but no verdict.
    rt._wrist_hits = [(1.0 - 0.1, np.array([0.5, -0.02]))]
    _, act, ok = rt._align_and_verdict(1.0, st, ee, np.array([0.0, 0.2]), False, None, log)
    assert act and not ok and log["verdict_code"] == VERDICT_CODES["stale"]


def test_handoff_anchor_does_not_drift_while_the_frozen_forecast_does():
    """A 2 cm/s static velocity error: the frozen forecast drifts δv·t, the wrist anchor not."""
    rt, rec = approach(_ho(), lag_s=0.0, static_vel_err=(0.0, 0.02), static_err_tref=1.2)
    kf = _freeze_k(rec)
    last = rec[-1]
    t_since = last["t"] - rec[kf]["t"]
    drift = np.linalg.norm(np.array([last["out"].log["fit_pos_x"], last["out"].log["fit_pos_y"]]) - last["p"][:2])
    assert drift > 0.6 * 0.02 * t_since  # the forecast inherits the velocity error
    assert np.linalg.norm(last["out"].anchor_xy - last["p"][:2]) < 0.0015
    assert np.linalg.norm(last["out"].state.position[:2] - last["p"][:2]) < 0.0015  # policy sees the wrist XY
    assert all(r["out"].close_ok for r in rec[kf + 2:])


def test_handoff_clip_blocks_the_verdict_and_latched_turns_alignment_off():
    b = np.array([0.003, 0.004, 0.0])  # wrist anchor (robot frame) 5 mm from the static world forecast
    _, rec = approach(_ho(align_tol_m=0.002, align_max_m=0.002), lag_s=0.0, bias=b, n_static_off=0)
    act = [r for r in rec if r["out"].align_active]
    assert act
    for r in act:
        out = r["out"]
        assert out.log["align_clipped"] == 1.0 and out.log["verdict_code"] == VERDICT_CODES["clipped"]
        assert not out.close_ok
        p_static = np.array([out.log["fit_pos_x"], out.log["fit_pos_y"]])
        assert np.linalg.norm(out.anchor_xy - p_static) <= 0.002 + 1e-12
    _, rec2 = approach(_ho(), lag_s=0.0, latched_from=0)
    assert not any(r["out"].align_active for r in rec2)
    assert {r["out"].log["verdict_code"] for r in rec2 if r["out"].state is not None} == {VERDICT_CODES["latched"]}


def test_handoff_unfreezes_when_the_wrist_is_lost_and_static_is_back_then_refreezes():
    _, rec0 = approach(_ho(), lag_s=0.0, n_static_off=0)
    kf = _freeze_k(rec0)
    blank = range(kf + 2, kf + 14)  # wrist sees nothing for 12 frames, static still on
    rt, rec = approach(_ho(), lag_s=0.0, n_static_off=0, wrist_blank=blank)
    ev = [e[1] for e in rt.episode_summary()["freeze_events"]]
    assert ev[:3] == ["freeze", "unfreeze", "freeze"]
    assert rt.episode_summary()["n_unfreeze"] >= 1
    unfrozen = [r for r in rec[kf + 2:] if r["out"].log["frozen"] == 0.0]
    assert unfrozen and all(r["out"].log["fit_accepted"] == 1.0 for r in unfrozen)
    codes = [r["out"].log["freeze_code"] for r in rec]
    assert FREEZE_CODES["frozen_unfreeze_pending"] in codes and FREEZE_CODES["unfreeze_static_back"] in codes
    kinds = [e[1] for e in rt.episode_summary()["timeline"]]
    assert kinds.count("freeze") >= 2 and "unfreeze" in kinds


def test_handoff_height_verdict_from_the_finger_depth():
    from interfaces.wrist_cam import pinch_depth_m

    m = mount()
    top = lambda tcp, p: pinch_depth_m(m) - (p[2] + R_OBJ - tcp[2])  # object top vs pinch line
    rt, rec = approach(_ho(verdict_top_margin_m=0.005), lag_s=0.0, depth_fn=top)
    assert rt.verdict_depth_m == pytest.approx(pinch_depth_m(m) - 0.005)
    act = [r for r in rec if r["out"].align_active]
    for r in act:
        out = r["out"]
        inside = (r["p"][2] + R_OBJ - r["tcp"][2]) >= 0.005  # top ≥ 5 mm above the pinch
        assert out.close_ok == inside
        if not inside:
            assert out.log["verdict_code"] == VERDICT_CODES["too_high"]
    assert any(r["out"].close_ok for r in act) and not all(r["out"].close_ok for r in act)
    _, rec2 = approach(_ho(verdict_top_margin_m=0.005), lag_s=0.0)  # no depth given
    assert {r["out"].log["verdict_code"] for r in rec2 if r["out"].align_active} == {VERDICT_CODES["no_depth"]}


def test_handoff_eval_wiring():
    import types

    ep = ROOT / "scripts" / "eval_policy.py"
    src = ep.read_text()
    tcfa = _ast_fn(ep, "track_config_from_args")
    warm = _ast_fn(ep, "resolve_warmup_frames")
    A = lambda **k: types.SimpleNamespace(**k)  # noqa: E731
    cfg = tcfa(A(track_mode="handoff", wrist_track="on", wrist_tracker="numpy", align_tol_m=0.008))
    assert cfg.mode == "handoff" and cfg.align_tol_m == 0.008 and cfg.close_gate_on
    from perception.cv_fit import CVFit

    assert warm(A(filter_warmup_frames=None, track_mode="handoff"), cfg) == CVFit().min_frames - 1
    assert '"kalman", "cv", "handoff"' in src and "wrist_depth_m=finger_depth" in src
    assert "args._track_cfg.verdict_lead_s = float(args._close_time[0])" in src
    sh = (ROOT / "eval" / "launch_tracking_ablation.sh").read_text()
    assert "handoff) TRK=(--track-mode handoff --wrist-track on" in sh
    code = "\n".join(ln for ln in sh.splitlines() if not ln.lstrip().startswith("#"))  # comments may name history
    for gone in ("dual_cv", "dual_kalman", "servo", "TILT", "--track-mode fusion", "--velocity-source"):
        assert gone not in code, gone


# ----------------------------------------------------------------------------- handoff logging (2026-12-20)
def test_handoff_logs_tell_the_whole_story_in_order(caplog):
    """Codes, timeline and logger lines agree and come in the handoff order
    static_fit → frozen/align → (verdict ok) — so a failed episode can be read off the log."""
    import logging

    caplog.set_level(logging.INFO, logger="foresight.track")
    rt, rec = approach(_ho(), lag_s=0.0)
    s = rt.episode_summary()
    logs = [r["out"].log for r in rec]
    # Phase codes never go backwards on a clean approach (no unfreeze here).
    ph = [lg["handoff_phase"] for lg in logs]
    assert ph[0] == PHASE_CODES["static_fit"] and ph == sorted(ph) and PHASE_CODES["align"] in ph
    assert set(ph) <= set(PHASE_CODES.values())
    # Freeze code: live codes before the freeze, then freeze_wrist_track once, then frozen.
    fc = [lg["freeze_code"] for lg in logs]
    kf = _freeze_k(rec)
    assert fc[kf] == FREEZE_CODES["freeze_wrist_track"] and fc.count(FREEZE_CODES["freeze_wrist_track"]) == 1
    assert all(c in (FREEZE_CODES["live_no_fit"], FREEZE_CODES["live_wait_wrist"],
                     FREEZE_CODES["live_window_short"]) for c in fc[:kf])
    assert all(c == FREEZE_CODES["frozen"] for c in fc[kf + 1:])
    assert logs[kf]["freeze_age_s"] == 0.0 and logs[-1]["freeze_age_s"] == pytest.approx(rec[-1]["t"] - rec[kf]["t"])
    # Leak bookkeeping: frozen ⇒ the static fit was not pushed; each ignored static point counted.
    assert all(lg["fit_pushed"] == (0.0 if lg["frozen"] == 1.0 and i > kf else 1.0) for i, lg in enumerate(logs)
               if i != kf)
    assert s["n_fit_push_frozen"] == 0
    assert sum(lg["static_ignored"] for lg in logs) == s["n_static_ignored"] > 0
    # Histograms sum to the frame count.
    for h in ("phase_frames", "freeze_code_frames", "verdict_code_frames"):
        assert sum(s[h].values()) == len(rec), h
    assert s["verdict_code_frames"].get("ok", 0) == s["n_verdict_ok"] > 0
    # Timeline: first hit → freeze → align_start → first_verdict_ok, times non-decreasing.
    tl = s["timeline"]
    kinds = [e[1] for e in tl]
    order = [kinds.index(k) for k in ("first_wrist_hit", "freeze", "align_start", "first_verdict_ok")]
    assert order == sorted(order) and s["timeline_dropped"] == 0
    assert [e[0] for e in tl] == sorted(e[0] for e in tl)
    fr = tl[kinds.index("freeze")][2]
    assert fr["reason"] == "wrist_track" and fr["n_window"] >= 10
    assert s["first_hit_t"] <= s["freeze_t"] <= s["first_verdict_ok_t"]
    json.dumps(s)
    # The same events reach the ``foresight.track`` logger (INFO; verdict changes are DEBUG).
    msgs = [r.getMessage() for r in caplog.records if r.name == "foresight.track"]
    for k in ("first_wrist_hit", "freeze", "align_start", "first_verdict_ok"):
        assert any(f" {k} " in m for m in msgs), k
    assert not any("verdict:" in m for m in msgs)


def test_handoff_clip_and_unfreeze_are_logged_with_the_reason(caplog):
    import logging

    caplog.set_level(logging.DEBUG, logger="foresight.track")
    # Static velocity 5 cm/s off → the frozen forecast drifts → the anchor clips (WARNING once).
    rt, rec = approach(_ho(align_max_m=0.004, align_tol_m=0.004), lag_s=0.0, static_vel_err=(0.0, 0.05),
                      static_err_tref=1.2)  # ~no position error at the freeze (t≈1.23 s), then drift
    s = rt.episode_summary()
    assert s["n_align_clipped"] > 0 and s["max_align_corr_mm"] >= 4.0
    clipped = [r["out"].log for r in rec if r["out"].log["align_clipped"] == 1.0]
    assert all(lg["align_corr_mm"] == pytest.approx(4.0, abs=1e-6) for lg in clipped)
    assert all(lg["verdict_code"] == VERDICT_CODES["clipped"] for lg in clipped)
    warn = [r for r in caplog.records if r.levelno == logging.WARNING and "align_max_m" in r.getMessage()]
    assert len(warn) == 1
    assert any("verdict:clipped" in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)
    # Wrist lost while static is back → unfreeze with its reason in the timeline.
    caplog.clear()
    rt, rec = approach(_ho(), lag_s=0.0, n_static_off=0, wrist_blank=range(40, 200))
    tl = rt.episode_summary()["timeline"]
    un = [e for e in tl if e[1] == "unfreeze"]
    assert un and un[0][2]["reason"] == "static_back" and un[0][2]["frozen_for_s"] > 0
    assert any(" unfreeze " in r.getMessage() for r in caplog.records)


def test_eval_vgate_record_and_episode_summary_line(caplog):
    """eval_policy's valid-to-close record names the failing check and its numbers; the
    per-episode INFO line is written for handoff only, and a broken freeze invariant is an ERROR."""
    import logging

    ep = ROOT / "scripts" / "eval_policy.py"
    ns = {"np": np, "logging": logging}
    vrec = _ast_fn(ep, "_vgate_record", ns)
    fmt = _ast_fn(ep, "_fmt_vgate", ns)
    summ = _ast_fn(ep, "log_track_summary", ns)
    rt, rec = approach(_ho(), lag_s=0.0, wrist_blank=range(0, 200))
    out = rec[-1]["out"]
    r = vrec(rec[-1]["t"], 3, out)
    assert r["verdict"] == "no_wrist" and r["close_ok"] is False and r["wait"] == 3
    assert r["verdict_code"] == VERDICT_CODES["no_wrist"] and "verdict=no_wrist" in fmt(r)
    json.dumps(r)
    _, rec2 = approach(_ho(), lag_s=0.0)
    r2 = vrec(rec2[-1]["t"], 0, rec2[-1]["out"])
    assert r2["verdict"] == "ok" and r2["close_ok"] and r2["align_err_lead_mm"] < 10.0
    caplog.set_level(logging.INFO)
    summ({"summary": {"mode": "kalman"}}, seed=1, speed=0.1)
    assert not caplog.records
    s = rt.episode_summary()
    summ({"summary": s, "valid_close_log": [dict(r, outcome="timeout")]}, seed=1, speed=0.1)
    assert len(caplog.records) == 1 and "close-gate=timeout/no_wrist" in caplog.records[0].getMessage()
    summ({"summary": dict(s, n_fit_push_frozen=2)}, seed=1, speed=0.1)
    assert caplog.records[-1].levelno == logging.ERROR and "frozen" in caplog.records[-1].getMessage()
