"""Isaac-free checks for control/track_runtime.py (per-frame tracking glue for eval_policy)."""

from __future__ import annotations

import dataclasses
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
def mount(tilt=25.0) -> WristMount:
    return dataclasses.replace(WristMount(), tilt_deg=float(tilt))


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
             latched_from=None, seed=0):
    """Object slides +y at 0.2 m/s; TCP follows with ``lag_s`` lag and descends 0.30 m to the
    centre height. Static points every frame except the last ``n_static_off`` (hand-gated).
    The wrist image is rendered from the TRUE TCP; the runtime gets the TCP reported with
    ``bias`` (robot translation error, same for camera chain and TCP)."""
    rng = np.random.default_rng(seed)
    m = mount(25.0)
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
        rgb = render(m, tcp, DOWN, [(p, R_OBJ, RED), (dist_p, R_OBJ, GREEN)])
        static_on = k < N - n_static_off
        est.see(p, rng) if static_on else est.blind()
        latched = latched_from is not None and k >= latched_from
        out = rt.step(t, None, rgb, est, tcp + b, DOWN, None, 0.08, latched=latched)
        rec.append({"k": k, "t": t, "p": p, "tcp": tcp, "ee_rep": tcp + b, "out": out, "static_on": static_on,
                    "gap": float(np.linalg.norm(p - tcp))})
    return rt, rec


# ----------------------------------------------------------------------------- kalman (default)
def test_default_config_is_todays_kalman_path():
    cfg = TrackConfig()
    assert (cfg.mode, cfg.wrist, cfg.servo, cfg.require_valid_to_close, cfg.velocity_source) == \
           ("kalman", False, False, False, "cv")


def test_kalman_mode_returns_estimator_state_unchanged():
    rt = TrackRuntime(TrackConfig())
    assert rt.fuser is None and rt.handoff is None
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
    assert not out.servo_active and out.close_ok
    assert set(out.log) == set(LOG_KEYS)
    assert out.log["handoff_state"] == HANDOFF_CODES["OFF"] and out.log["static_meas_valid"] == 1.0
    assert out.log["kf_pos_x"] == pytest.approx(0.551) and np.isnan(out.log["fused_pos_x"])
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
    for bad in (dict(mode="x"), dict(wrist=True), dict(servo=True), dict(velocity_source="kalman"),
                dict(mode="fusion", servo=True), dict(mode="fusion", wrist_tracker="cnn")):
        with pytest.raises(ValueError):
            TrackRuntime(TrackConfig(**bad), mount=mount())
    with pytest.raises(ValueError):
        TrackRuntime(TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy"))  # no mount


def test_noise_file_loads_and_rejects_typos(tmp_path: Path):
    p = tmp_path / "noise.json"
    p.write_text(json.dumps({"static": {"pix_sigma": 2.0}, "wrist": {"pix_sigma": 0.7, "uv_bias_px": [0.5, -0.5]},
                             "fuser": {"min_frames": 8}, "handoff": {"confirm_frames": 3}}))
    cfg = TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy").load_noise(p)
    assert cfg.static_noise.pix_sigma == 2.0 and cfg.wrist_noise.pix_sigma == 0.7
    assert cfg.wrist_noise.uv_bias_px == (0.5, -0.5)
    rt = TrackRuntime(cfg, mount=mount())
    assert rt.fuser.min_frames == 8 and rt.handoff.p.confirm_frames == 3
    assert cfg.to_meta()["noise_path"] == str(p) and cfg.to_meta()["handoff_codes"]["TRACK"] == 2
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


# ----------------------------------------------------------------------------- fusion
def test_fusion_static_only_coasts_through_blackout():
    rt, rec = approach(TrackConfig(mode="fusion"))
    coast = [r["out"].log["coast_duration_s"] for r in rec if not r["static_on"]]
    assert coast[-1] == pytest.approx(20 * H)
    assert not rec[-1]["out"].state.valid  # 0.67 s > max_coast_s 0.30
    assert rt.episode_summary()["max_blind_s"] == pytest.approx(20 * H)
    assert all(r["out"].log["handoff_state"] == -1 for r in rec)


def test_fusion_with_wrist_keeps_coast_within_one_frame_and_logs():
    cfg = TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy")
    rt, rec = approach(cfg)
    blackout = [r for r in rec if not r["static_on"]]
    assert len(blackout) == 20
    assert all(r["out"].log["handoff_state"] == HANDOFF_CODES[TRACK] for r in blackout)
    assert max(r["out"].log["coast_duration_s"] for r in blackout) <= H + 1e-9
    assert all(r["out"].state.valid for r in blackout)
    final = rec[-1]
    assert np.linalg.norm(final["out"].state.position[:2] - final["p"][:2]) < 0.002
    np.testing.assert_allclose(final["out"].anchor_xy, final["out"].state.position[:2])  # servo off
    must_be_finite = ("static_meas_valid", "wrist_meas_valid", "wrist_conf", "last_gated", "coast_duration_s",
                      "sigma_pos_mm", "sigma_vel_cms", "handoff_state", "wrist_margin_px", "wrist_visible",
                      "wrist_id_score", "last_d2", "n_reinit", "servo_active", "kf_pos_x", "kf_pos_y", "kf_vel_x",
                      "kf_vel_y", "fused_pos_x", "fused_pos_y", "fused_vel_x", "fused_vel_y", "repoint_count",
                      "anchor_x", "anchor_y", "close_ok", "state_valid")
    for r in blackout:
        lg = r["out"].log
        assert set(lg) == set(LOG_KEYS)
        bad = [k for k in must_be_finite if not np.isfinite(lg[k])]
        assert not bad, f"frame {r['k']}: non-finite {bad}"
        assert lg["static_meas_valid"] == 0.0 and lg["wrist_meas_valid"] == 1.0 and np.isnan(lg["static_conf"])
        assert np.isnan(lg["servo_corr_mm"])
    s = rt.episode_summary()
    assert s["frames_wrist_track"] >= 20 and s["first_track_gap_m"] > 0.10 and s["n_wrist_meas"] >= 20
    assert s["max_blind_s"] <= H + 1e-9 and s["seed"]["identity_ok"]
    rt.note_repoint()
    assert rt.episode_summary()["repoint_count"] == 1


def test_velocity_source_kalman_outputs_the_comparison_filter():
    rt, rec = approach(TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy", velocity_source="kalman"))
    out = rec[-1]["out"]
    lg = out.log
    assert out.state.position[0] == pytest.approx(lg["kf_pos_x"]) and out.state.velocity[1] == pytest.approx(lg["kf_vel_y"])
    assert out.state.position[0] != pytest.approx(lg["fused_pos_x"], abs=1e-9)
    assert out.state.position[2] == pytest.approx(PLANE_Z)


# ----------------------------------------------------------------------------- servo
def test_servo_cancels_robot_translation_bias_and_is_clipped():
    b = np.array([0.003, 0.004, 0.0])  # 5 mm reported-TCP error
    cfg = TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy", servo=True)
    rt, rec = approach(cfg, bias=b)
    act = [r for r in rec if r["out"].servo_active]
    assert len(act) >= 5
    assert all(r["gap"] <= cfg.servo_gap_m + 0.01 for r in act)
    for r in act:
        out = r["out"]
        # Servo anchor relative to the REPORTED TCP is the true object − true TCP offset.
        rel_true = r["p"][:2] - r["tcp"][:2]
        assert np.linalg.norm((out.anchor_xy - r["ee_rep"][:2]) - rel_true) < 0.001
        assert np.linalg.norm(out.anchor_xy - out.state.position[:2]) <= cfg.servo_max_m + 1e-12
        assert out.log["servo_corr_mm"] == pytest.approx(np.linalg.norm(out.anchor_xy - out.state.position[:2]) * 1e3)
    # The world-lifted wrist point carries the full 5 mm robot error.
    m = rt.handoff
    assert m is not None
    last = rec[-1]
    lifted_err = np.array([last["out"].log["fused_pos_x"], last["out"].log["fused_pos_y"]]) - last["p"][:2]
    assert np.linalg.norm(lifted_err - b[:2]) < 0.0015 and np.linalg.norm(lifted_err) > 0.0035
    # Velocity FF unaffected: TrackOut.state is the fused state, not shifted.
    assert last["out"].state.position[0] == pytest.approx(last["out"].log["fused_pos_x"])
    assert rt.episode_summary()["n_servo"] == len(act)


def test_servo_clip_and_latch_off():
    b = np.array([0.003, 0.004, 0.0])
    cfg = TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy", servo=True, servo_max_m=0.0005)
    _, rec = approach(cfg, bias=b, n_static_off=0)  # static keeps p̂ near the world truth
    act = [r for r in rec if r["out"].servo_active]
    assert act and all(np.linalg.norm(r["out"].anchor_xy - r["out"].state.position[:2]) <= 0.0005 + 1e-12 for r in act)
    assert max(r["out"].log["servo_corr_mm"] for r in act) == pytest.approx(0.5, abs=1e-6)
    cfg2 = TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy", servo=True)
    _, rec2 = approach(cfg2, bias=b, latched_from=0)
    assert not any(r["out"].servo_active for r in rec2)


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
    # Invalid fused state but wrist in TRACK → allowed (min_frames never reached here).
    cfg = TrackConfig(mode="fusion", wrist=True, wrist_tracker="numpy", require_valid_to_close=True,
                      fuser_kwargs={"min_frames": 200, "max_frames": 200})
    _, rec = approach(cfg)
    for r in rec:
        out = r["out"]
        assert not out.state.valid
        assert out.close_ok == (out.log["handoff_state"] == HANDOFF_CODES[TRACK])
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
                "track": {"summary": {"max_blind_s": blind, "frames_wrist_track": 10, "n_servo": 0},
                          "diag": {"est_err_at_close_mm": err, "est_err_last10_mm": err, "wrong_object": wrong,
                                   "hand_obj_dist_at_close_mm": 20.0}}}
    arm = tmp_path / "dual_cv"
    arm.mkdir()
    recs = [rec(True, 2.0, 0.03, False), rec(False, 6.0, 0.6, True, 0.2), rec(True, None, 0.0, None)]
    (arm / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    rows = main([str(arm), "--json", str(tmp_path / "t.json")])
    s = rows["dual_cv"]
    assert s["n"] == 3 and s["success"] == pytest.approx(2 / 3) and s["n_closed"] == 2
    assert s["est_err_at_close_med_mm"] == pytest.approx(4.0) and s["wrong_object_rate"] == pytest.approx(0.5)
    assert s["max_blind_med_s"] == pytest.approx(0.03)
    assert "dual_cv" in capsys.readouterr().out and (tmp_path / "t.json").exists()
    by = main([str(arm), "--by-speed"])
    assert set(by) == {"dual_cv v0.10", "dual_cv v0.20"}


def test_eval_policy_default_path_only_substitutes_behind_flags():
    """Static sanity (eval_policy imports torch): in the default kalman mode the runtime's
    output never replaces the estimator state, the anchor or the gripper command."""
    src = (Path(__file__).resolve().parents[1] / "scripts" / "eval_policy.py").read_text()
    assert 'if runtime.cfg.mode != "kalman":\n                filt_state = trk.state' in src
    assert src.count("filt_state = trk.state") == 1
    assert "if trk is not None and trk.servo_active and last_est is not None:\n            anchor_src = ObjectState(" in src
    assert "trk is not None and runtime.cfg.require_valid_to_close and not vgate_done" in src
    for flag, default in (("--track-mode", '"kalman"'), ("--wrist-track", '"off"'), ("--wrist-servo", '"off"'),
                          ("--require-valid-to-close", '"off"'), ("--velocity-source", '"cv"')):
        i = src.index(f'p.add_argument("{flag}"')
        assert f"default={default}" in src[i:i + 200], flag


def test_warmup_frames_resolver_defaults():
    """--filter-warmup-frames: kalman keeps today's default (None → FILTER_WARMUP_BEFORE),
    fusion defaults to min_frames − 1 so the first plan sees a valid CV fit."""
    import ast
    import types
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "eval_policy.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "resolve_warmup_frames")
    ns: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "eval_policy", "exec"), ns)
    f, A = ns["resolve_warmup_frames"], (lambda **k: types.SimpleNamespace(**k))
    from perception.fusion import DualCamFuser

    assert f(A(filter_warmup_frames=None, track_mode="kalman")) is None
    assert f(A(filter_warmup_frames=None, track_mode="fusion")) == DualCamFuser().min_frames - 1
    assert f(A(filter_warmup_frames=4, track_mode="fusion")) == 4
