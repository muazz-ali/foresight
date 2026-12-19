"""Isaac/torch-free checks for the learned fast tracker runtime (S5).

perception/fast_head.py: heatmap → (uv, confidence), crop geometry, LearnedTracker with a
numpy stand-in network; control/track_runtime.py: learned static source with HSV fallback,
static_src logging, re-point hook, config validation; tools/diag/m1_fast_head.py pure
helpers (confidence thresholds, runs, gate check, wrist labels)."""

from __future__ import annotations

import ast
import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import pytest

from control.track_runtime import (
    LOG_KEYS,
    STATIC_SRC_CODES,
    TrackConfig,
    TrackRuntime,
    learned_static_measurement,
)
from perception.fast_head import (
    LearnedTracker,
    crop_box,
    crop_scale,
    crop_to_image,
    heatmap_to_uv_conf,
    image_to_crop,
    read_ckpt_meta,
    sample_crop,
)
from perception.fast_head_model import crop as m1_crop
from test_track_runtime import CAM, DOWN, PLANE_Z, FakeEst

ROOT = Path(__file__).resolve().parents[1]
H = 1.0 / 30.0
S = 128


def gauss(hh, ww, i, j, sigma=3.0, amp=12.0):
    ii, jj = np.mgrid[:hh, :ww]
    return amp * np.exp(-((ii - i) ** 2 + (jj - j) ** 2) / (2 * sigma * sigma))


def disk_image(u, v, r, shape=(360, 480), col=(220, 30, 30), bg=(90, 110, 100)):
    img = np.full((*shape, 3), bg, np.uint8)
    vv, uu = np.mgrid[: shape[0], : shape[1]]
    img[(uu - u) ** 2 + (vv - v) ** 2 <= r * r] = col
    return img


def red_centroid(crop):
    m = (crop[..., 0] > 150) & (crop[..., 1] < 100)
    if m.sum() == 0:
        return None
    vv, uu = np.nonzero(m)
    w = m[vv, uu].astype(float)
    return np.array([(uu * w).sum() / w.sum(), (vv * w).sum() / w.sum()]), float(m.sum())


def disk_net(crop, tmpl):
    """Numpy stand-in for Siam.logits: a sharp peak at the red blob centroid of the crop."""
    c = red_centroid(crop)
    if c is None:
        return np.zeros(crop.shape[:2])
    (cx, cy), _ = c
    return gauss(crop.shape[0], crop.shape[1], cy, cx, sigma=2.0, amp=15.0)


# ============================================================================ heatmap → uv, conf
def test_heatmap_single_peak_maps_back_with_offset_and_scale():
    box = (37.0, -12.0, 2.0)  # x0, y0, image px per crop px
    heat = gauss(S, S, 40.3, 70.6)
    uv, score, info = heatmap_to_uv_conf(heat, box, S)
    np.testing.assert_allclose(uv, [37.0 + 70.6 * 2.0, -12.0 + 40.3 * 2.0], atol=0.05)
    assert score > 0.95 and info["mass"] > 0.9 and info["psr"] > 100
    # Round trip helpers.
    np.testing.assert_allclose(image_to_crop(crop_to_image((70.6, 40.3), box), box), [70.6, 40.3])


def test_heatmap_coarse_grid_cell_to_crop_pixel():
    """A 32×32 map over a 128-px crop: cell j ↔ crop px j·127/31 (torch.linspace in training)."""
    heat = gauss(32, 32, 10.0, 20.0, sigma=1.0)
    uv, score, _ = heatmap_to_uv_conf(heat, (0.0, 0.0, 1.0), S, win=2)
    np.testing.assert_allclose(uv, [20.0 * 127 / 31, 10.0 * 127 / 31], atol=0.05)
    assert score > 0.9


def test_heatmap_double_peak_is_low_confidence_and_flat_is_none():
    single = heatmap_to_uv_conf(gauss(S, S, 40, 30), (0, 0, 1.0), S)[1]
    double = heatmap_to_uv_conf(gauss(S, S, 40, 30) + gauss(S, S, 90, 100), (0, 0, 1.0), S)
    assert double is not None and double[1] < 0.1 < 0.9 < single
    assert double[2]["psr"] == pytest.approx(1.0, abs=0.05) and double[2]["mass"] == pytest.approx(0.5, abs=0.05)
    assert heatmap_to_uv_conf(np.zeros((S, S)), (0, 0, 1.0), S) is None
    assert heatmap_to_uv_conf(np.full((S, S), 3.0), (0, 0, 1.0), S) is None
    bad = gauss(S, S, 40, 30)
    bad[0, 0] = np.nan
    assert heatmap_to_uv_conf(bad, (0, 0, 1.0), S) is None
    # Weak, diffuse peak: valid uv, low score.
    weak = heatmap_to_uv_conf(gauss(S, S, 40, 70, amp=2.0), (0, 0, 1.0), S)
    assert weak[1] < 0.3


def test_local_refine_ignores_a_far_blob_global_does_not():
    heat = gauss(S, S, 40, 30, amp=12.0) + gauss(S, S, 90, 100, amp=9.5)
    loc = heatmap_to_uv_conf(heat, (0, 0, 1.0), S, refine="local")[0]
    glo = heatmap_to_uv_conf(heat, (0, 0, 1.0), S, refine="global")[0]
    np.testing.assert_allclose(loc, [30.0, 40.0], atol=0.05)
    assert np.linalg.norm(glo - [30.0, 40.0]) > 2.0
    with pytest.raises(ValueError):
        heatmap_to_uv_conf(heat, (0, 0, 1.0), S, refine="x")


# ============================================================================ crop geometry
def test_native_crop_is_bit_identical_to_m1_crop():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (360, 480, 3), dtype=np.uint8)
    for uv in [(100.3, 50.7), (5.0, 5.0), (470.0, 355.0), (-30.0, 400.0), (240.5, 180.5)]:
        ref, org = m1_crop(img, uv[0], uv[1], S)
        box = crop_box(uv, S, 1.0)
        assert (box[0], box[1]) == (org[0], org[1])
        np.testing.assert_array_equal(sample_crop(img, box, S), ref)


@pytest.mark.parametrize("r", [5.0, 9.0, 12.0, 24.0, 48.0])
def test_scale_normalised_crop_round_trip(r):
    """A disk of radius r crops to radius ≈ ref (12 px) and its centre maps back to the true pixel."""
    u, v, ref = 231.4, 170.8, 12.0
    img = disk_image(u, v, r)
    s = crop_scale(r, ref, lo=0.25, hi=8.0)
    pred = np.array([u + 0.6 * r, v - 0.4 * r])  # off-centre prediction
    box = crop_box(pred, S, s)
    cr = sample_crop(img, box, S)
    c, area = red_centroid(cr)
    np.testing.assert_allclose(crop_to_image(c, box), [u, v], atol=0.35 * max(s, 1.0))
    assert np.sqrt(area / np.pi) == pytest.approx(ref, rel=0.15)


def test_crop_scale_and_mask_fill():
    assert crop_scale(10.0, None) == 1.0 and crop_scale(np.nan, 12.0) == 1.0
    assert crop_scale(48.0, 12.0) == 4.0 and crop_scale(96.0, 12.0) == 4.0 and crop_scale(2.0, 12.0) == 0.5
    img = np.full((360, 480, 3), 200, np.uint8)
    mask = np.zeros((360, 480), bool)
    mask[:, :240] = True  # finger pixels → 0, like the zero padding the net was trained with
    cr = sample_crop(img, crop_box((240, 180), S, 1.0), S, mask)
    assert np.all(cr[:, : S // 2] == 0) and np.all(cr[:, S // 2:] == 200)
    cr2 = sample_crop(img, crop_box((470, 180), S, 1.0), S)  # outside the image → 0
    assert np.all(cr2[:, -20:] == 0)


# ============================================================================ LearnedTracker
def test_learned_tracker_follows_growing_object_with_own_template():
    """Wrist-like descent: the disk grows 8 → 32 px; crops normalised to ref 8 px keep the
    object the same size for the net; the static instance keeps its own template."""
    wrist = LearnedTracker(disk_net, size=S, ref_r_px=8.0, min_score=0.3)
    static = LearnedTracker(disk_net, size=S)
    img_s = disk_image(100, 120, 10, col=(220, 30, 30))
    assert static.start(img_s, (102.0, 118.0), 10.0, None)
    u, v = 240.0, 150.0
    img0 = disk_image(u, v, 8)
    assert wrist.start(img0, (u + 3, v - 2), 8.0, None)
    assert not np.array_equal(static.template, wrist.template)  # templates never shared
    pred = np.array([u + 3, v - 2])
    for k, r in enumerate(np.linspace(8, 32, 13)):
        uu, vv = u + 2.0 * k, v + 1.5 * k
        hit = wrist.track(disk_image(uu, vv, r), pred, r, None)
        assert hit is not None and hit[1] > 0.9
        assert np.linalg.norm(hit[0] - [uu, vv]) < 1.0
        assert wrist.scale(r) == pytest.approx(min(r / 8.0, 4.0))
        pred = hit[0] + [2.0, 1.5]
    # Lost object (blank frame) → flat heatmap → None; low score → None too.
    assert wrist.track(np.full((360, 480, 3), 90, np.uint8), pred, 20.0, None) is None
    wrist.min_score = 1.01
    assert wrist.track(disk_image(u, v, 8), (u, v), 8.0, None) is None and wrist.last_score > 0.9


def test_learned_tracker_start_fails_without_object_and_refresh_is_opt_in():
    lt = LearnedTracker(disk_net, size=S)
    assert not lt.start(np.full((360, 480, 3), 90, np.uint8), (200.0, 200.0), 10.0, None)
    assert lt.template is None and lt.track(disk_image(200, 200, 10), (200, 200), 10.0, None) is None
    img = disk_image(200, 200, 10)
    assert lt.start(img, (200.0, 200.0), 10.0, None)
    t0 = lt.template.copy()
    lt.track(img, (200.0, 200.0), 10.0, None)
    assert not lt.feedback(True) and np.array_equal(lt.template, t0)  # default: off
    lt2 = LearnedTracker(disk_net, size=S, refresh_alpha=0.5, refresh_score=0.8, refresh_k=3)
    assert lt2.start(img, (200.0, 200.0), 10.0, None)
    t0 = lt2.template.copy()
    img_b = disk_image(205, 200, 10, col=(250, 60, 60))
    flags = []
    for acc in (True, True, False, True, True, True):
        lt2.track(img_b, (205.0, 200.0), 10.0, None)
        flags.append(lt2.feedback(acc))
    assert flags == [False, False, False, False, False, True]  # k consecutive ACCEPTED frames
    assert lt2.n_refresh == 1 and not np.array_equal(lt2.template, t0)


# ============================================================================ TrackRuntime fallback
class StubLearned:
    """Scripted learned tracker: each track() pops (uv, score) | None."""

    def __init__(self, script=(), start_ok=True):
        self.script = list(script)
        self.start_ok = start_ok
        self.template = None
        self.starts = []
        self.preds = []
        self.feedbacks = []
        self.last_score = float("nan")

    def start(self, rgb, uv, r_px, mask):
        self.starts.append((np.asarray(uv, float).copy(), float(r_px)))
        self.template = "T" if self.start_ok else None
        return self.start_ok

    def track(self, rgb, uv_pred, r_px, mask):
        self.preds.append(None if uv_pred is None else np.asarray(uv_pred, float).copy())
        item = self.script.pop(0) if self.script else None
        if item is None:
            self.last_score = 0.05
            return None
        self.last_score = item[1]
        return np.asarray(item[0], float), float(item[1])

    def feedback(self, accepted):
        self.feedbacks.append(bool(accepted))
        return False


@pytest.fixture
def ckpt(tmp_path):
    p = tmp_path / "siam.pt"
    p.write_bytes(b"stub")  # validate() only checks the file exists; the stub replaces the model
    return str(p)


def learned_rt(ckpt, script, **kw):
    cfg = TrackConfig(mode="fusion", static_tracker="learned", fast_head_ckpt=ckpt, **kw)
    stub = StubLearned(script)
    rt = TrackRuntime(cfg, static_tracker=stub)
    img = np.zeros((360, 480, 3), np.uint8)
    p0 = np.array([0.55, -0.10, PLANE_Z])
    uv0 = CAM.project(p0)
    rt.seed(img, np.r_[uv0, 9.0, 12.0], PLANE_Z, 0.02)
    return rt, stub, img, p0, uv0


def test_learned_static_point_used_and_logged(ckpt):
    p = np.array([0.55, -0.10, PLANE_Z])
    uv = CAM.project(p + [0.004, 0.0, 0.0])
    rt, stub, img, p0, uv0 = learned_rt(ckpt, [(uv, 0.8)])
    assert stub.starts[0][1] == 9.0 and np.allclose(stub.starts[0][0], uv0)  # box seed, r = min(hw, hh)
    assert rt.seed_info["static_learned_ok"] is True
    est = FakeEst()
    est.see(p + [0.02, 0.0, 0.0])  # HSV point 2 cm away: must NOT be the one used
    out = rt.step(0.0, img, None, est, np.array([0.5, 0.0, 0.3]), DOWN)
    assert set(out.log) == set(LOG_KEYS)
    assert out.log["static_src"] == STATIC_SRC_CODES["learned"] and out.log["static_conf"] == pytest.approx(0.8)
    assert out.log["learned_score"] == pytest.approx(0.8)
    np.testing.assert_allclose(rt.fuser._pts[-1].xy, CAM.lift(uv, PLANE_Z), atol=1e-9)
    np.testing.assert_allclose(rt.fuser._pts[-1].xy, p[:2] + [0.004, 0.0], atol=1e-6)
    assert stub.feedbacks == [True]
    # Confidence folded into the covariance: lower score → larger pixel term.
    m_hi = learned_static_measurement(CAM, uv, 0.9, PLANE_Z, 0.0, rt.cfg.learned_noise)
    m_lo = learned_static_measurement(CAM, uv, 0.3, PLANE_Z, 0.0, rt.cfg.learned_noise)
    assert np.trace(m_lo.cov) > np.trace(m_hi.cov) and m_lo.confidence == pytest.approx(0.3)


def test_fallback_to_hsv_then_none(ckpt):
    rt, stub, img, p0, _ = learned_rt(ckpt, [None, None])
    est = FakeEst()
    est.see(p0)
    out = rt.step(0.0, img, None, est, np.array([0.5, 0.0, 0.3]), DOWN)
    assert out.log["static_src"] == STATIC_SRC_CODES["hsv"] and out.log["static_conf"] == 1.0
    assert out.log["learned_score"] == pytest.approx(0.05)
    np.testing.assert_allclose(rt.fuser._pts[-1].xy, p0[:2], atol=1e-9)
    est.blind(gated=False)
    out = rt.step(H, img, None, est, np.array([0.5, 0.0, 0.3]), DOWN)
    assert out.log["static_src"] == STATIC_SRC_CODES["none"] and out.log["static_meas_valid"] == 0.0
    s = rt.episode_summary()
    assert (s["n_static_learned"], s["n_static_hsv"], s["static_tracker"]) == (0, 1, "learned")
    # Crop centre: the fused state predicted to t (here the single HSV point), projected.
    np.testing.assert_allclose(stub.preds[1], CAM.project(p0), atol=1e-6)


def test_hand_gate_skips_learned_and_never_counts_a_miss(ckpt):
    rt, stub, img, p0, _ = learned_rt(ckpt, [], repoint_after=3)
    est = FakeEst()
    calls = []
    for k in range(10):
        est.blind(gated=True)
        out = rt.step(k * H, img, None, est, np.zeros(3), DOWN, repoint_fn=lambda: calls.append(1))
        assert out.log["static_src"] == STATIC_SRC_CODES["none"] and np.isnan(out.log["learned_score"])
    assert stub.preds == [] and calls == [] and rt.n_repoint == 0


def test_repoint_fires_after_n_misses_only_when_not_gated(ckpt):
    rt, stub, img, p0, uv0 = learned_rt(ckpt, [], repoint_after=4)
    est = FakeEst()
    new_box = np.r_[uv0 + [3.0, -2.0], 8.0, 10.0]
    calls = []

    def repoint():
        calls.append(len(stub.preds))
        return new_box

    logs = []
    for k in range(11):
        if k in (2, 3):  # two gated frames in the middle: no miss counted
            est.blind(gated=True)
        else:
            est.see(p0)
        logs.append(rt.step(k * H, img, None, est, np.zeros(3), DOWN, repoint_fn=repoint).log)
    # Misses on frames 0,1,4,5 → re-point at the 4th miss (frame 5), then 6,7,8,9 → second at frame 9.
    assert calls == [4, 8]
    assert rt.n_repoint == 2 and rt.n_repoint_requests == 2
    assert [lg["repoint_count"] for lg in logs] == [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
    assert len(stub.starts) == 3 and np.allclose(stub.starts[1][0], new_box[:2]) and stub.starts[1][1] == 8.0
    assert all(lg["static_src"] in (STATIC_SRC_CODES["hsv"], STATIC_SRC_CODES["none"]) for lg in logs)
    # No repoint_fn (spawn seed / no pointing head): counter only, nothing restarted.
    rt2, stub2, img2, p02, _ = learned_rt(ckpt, [], repoint_after=2)
    for k in range(6):
        est.see(p02)
        rt2.step(k * H, img2, None, est, np.zeros(3), DOWN)
    assert rt2.n_repoint == 0 and rt2.n_repoint_requests == 0 and len(stub2.starts) == 1


def test_failed_seed_is_repaired_by_repoint(ckpt):
    cfg = TrackConfig(mode="fusion", static_tracker="learned", fast_head_ckpt=ckpt, repoint_after=2)
    stub = StubLearned(start_ok=False)
    rt = TrackRuntime(cfg, static_tracker=stub)
    img = np.zeros((360, 480, 3), np.uint8)
    rt.seed(img, np.array([200.0, 150.0, 8.0, 8.0]), PLANE_Z, 0.02)
    assert rt.seed_info["static_learned_ok"] is False
    stub.start_ok = True
    est = FakeEst()
    for k in range(2):
        est.see([0.55, -0.1, PLANE_Z])
        rt.step(k * H, img, None, est, np.zeros(3), DOWN, repoint_fn=lambda: np.array([201.0, 151.0, 8.0, 8.0]))
    assert rt.n_repoint == 1 and stub.template == "T" and stub.preds == []  # never tracked w/o template


def test_static_rgb_none_keeps_hsv_path(ckpt):
    rt, stub, img, p0, _ = learned_rt(ckpt, [((1.0, 1.0), 0.9)], repoint_after=1)
    est = FakeEst()
    est.see(p0)
    out = rt.step(0.0, None, None, est, np.zeros(3), DOWN, repoint_fn=lambda: None)
    assert out.log["static_src"] == STATIC_SRC_CODES["hsv"] and stub.preds == [] and rt.n_repoint_requests == 0


# ============================================================================ config
def test_config_validation_learned(ckpt, tmp_path):
    assert TrackConfig().static_tracker == "hsv" and TrackConfig().fast_head_ckpt is None
    assert TrackConfig().repoint_after == 15 and not TrackConfig().uses_learned
    bad = [
        dict(mode="fusion", static_tracker="learned"),  # no ckpt
        dict(mode="fusion", static_tracker="learned", fast_head_ckpt=str(tmp_path / "missing.pt")),
        dict(mode="kalman", static_tracker="learned", fast_head_ckpt=ckpt),  # learned feeds the fuser
        dict(mode="fusion", static_tracker="cnn"),
        dict(mode="fusion", wrist=True, wrist_tracker="learned"),  # wrist learned, no ckpt
        dict(mode="fusion", static_tracker="learned", fast_head_ckpt=ckpt, repoint_after=0),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            TrackConfig(**kw).validate()
    TrackConfig(mode="fusion", wrist=False, wrist_tracker="learned").validate()  # wrist off: unused
    TrackConfig(mode="fusion", static_tracker="learned", fast_head_ckpt=ckpt).validate()
    meta = TrackConfig(mode="fusion", static_tracker="learned", fast_head_ckpt=ckpt).to_meta()
    assert meta["static_src_codes"] == STATIC_SRC_CODES and meta["fast_head_ckpt"] == ckpt


def test_noise_file_learned_keys(tmp_path):
    p = tmp_path / "n.json"
    p.write_text(json.dumps({"learned": {"pix_sigma": 0.3}, "fast_head": {"min_score": 0.45}}))
    cfg = TrackConfig().load_noise(p)
    assert cfg.learned_noise.pix_sigma == 0.3 and cfg.fast_head_kwargs == {"min_score": 0.45}
    p.write_text(json.dumps({"learned": {"pix_sigmaa": 0.3}}))
    with pytest.raises(TypeError):
        TrackConfig().load_noise(p)


def test_wrist_learned_ref_from_static_box(ckpt):
    from test_track_runtime import mount

    stub_w = LearnedTracker(disk_net, size=S)
    cfg = TrackConfig(mode="fusion", wrist=True, wrist_tracker="learned", fast_head_ckpt=ckpt)
    rt = TrackRuntime(cfg, mount=mount(), tracker=stub_w)
    assert rt.wrist_learned is stub_w and rt.static_learned is None and rt.handoff.tracker is stub_w
    img = disk_image(100, 100, 12)
    rt.seed(img, np.array([100.0, 100.0, 11.0, 14.0]), PLANE_Z, 0.02)
    assert stub_w.ref_r_px == 11.0 and stub_w.template is None  # no wrist template from the static image
    rt2 = TrackRuntime(TrackConfig(mode="fusion", wrist=True, wrist_tracker="learned", fast_head_ckpt=ckpt,
                                   wrist_ref_r_px=7.5), mount=mount(), tracker=LearnedTracker(disk_net, size=S))
    rt2.seed(img, np.array([100.0, 100.0, 11.0, 14.0]), PLANE_Z, 0.02)
    assert rt2.wrist_learned.ref_r_px == 7.5


def test_ckpt_sidecar_meta(tmp_path):
    p = tmp_path / "siam.pt"
    assert read_ckpt_meta(p) == {}
    (tmp_path / "siam.json").write_text(json.dumps({"crop": 96, "scale_ref_px": 10.0}))
    assert read_ckpt_meta(p) == {"crop": 96, "scale_ref_px": 10.0}


# ============================================================================ eval flags (source-level; eval imports torch)
def _eval_fn(name):
    src = (ROOT / "scripts" / "eval_policy.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "eval_policy", "exec"), ns)
    return ns[name], src


def test_eval_flags_default_off_and_config_from_args(ckpt):
    f, src = _eval_fn("track_config_from_args")
    for flag, default in (("--static-tracker", '"hsv"'), ("--fast-head-ckpt", "None"), ("--repoint-after", "15"),
                          ("--wrist-tracker", '"blob"')):
        i = src.index(f'p.add_argument("{flag}"')
        assert f"default={default}" in src[i:i + 200], flag
    A = lambda **k: types.SimpleNamespace(**k)  # noqa: E731
    cfg = f(A())
    assert (cfg.mode, cfg.static_tracker, cfg.fast_head_ckpt) == ("kalman", "hsv", None)
    cfg = f(A(track_mode="fusion", static_tracker="learned", fast_head_ckpt=ckpt, repoint_after=9))
    assert (cfg.static_tracker, cfg.fast_head_ckpt, cfg.repoint_after) == ("learned", ckpt, 9)
    with pytest.raises(ValueError):
        f(A(track_mode="fusion", static_tracker="learned"))
    # Runtime gets the static frame + the pointing head for the re-point hook.
    assert "float(t_cap), static_rgb, None if wrist is None else _rgb_frame(wrist)" in src
    assert "point_fn=point_fn)" in src and "return snap_to_blob(static_rgb, box)" in src


def test_ablation_launcher_learned_arms():
    sh = (ROOT / "eval" / "launch_tracking_ablation.sh").read_text()
    assert "learned_cv) TRK=(--static-tracker learned" in sh
    assert "dual_learned_cv) TRK=(--static-tracker learned --wrist-tracker learned" in sh
    assert 'skip $arm: set FAST_HEAD_CKPT' in sh


# ============================================================================ m1 pure helpers
def _m1():
    spec = importlib.util.spec_from_file_location("m1_fast_head", ROOT / "tools" / "diag" / "m1_fast_head.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_m1_confidence_report_thresholds():
    m1 = _m1()
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 2000)
    err = np.where(s > 0.5, rng.uniform(0, 1.5, 2000), rng.uniform(0, 6, 2000))  # high score → good
    rep = m1.confidence_report(s, err)
    assert rep["n"] == 2000 and len(rep["bins"]) == 10
    good = err < 2.0
    assert rep["tau_keep95_good"] == pytest.approx(np.percentile(s[good], 5))
    tp = rep["tau_precision95"]
    assert (err[s >= tp] < 2.0).mean() >= 0.95
    assert 0.4 < tp < 0.55  # below 0.5 good fraction ≈ 1/3, so τ sits just under the step
    assert rep["bins"][-1]["frac_good"] == 1.0 and rep["bins"][0]["frac_good"] < 0.5
    assert m1.confidence_report([], [])["n"] == 0


def test_m1_segments_gate_and_wrist_labels():
    m1 = _m1()
    assert m1.segments(np.array([0, 1, 1, 0, 1, 0, 0, 1, 1], bool)) == [(1, 3), (4, 5), (7, 9)]
    assert m1.segments(np.ones(4, bool)) == [(0, 4)]
    blk = {"learned_reseed": {"pos_mm_pre": {"rmse": 5.0, "p95": 11.0}, "vel_cms_pre": {"rmse": 2.5}}}
    g = m1.gate_check(blk, ("learned_reseed", "hsv_kalman"))
    assert "6.1 mm" in g["quote"] and "hsv_kalman" not in g
    assert g["learned_reseed"]["pos_rmse_le_6.1"] and not g["learned_reseed"]["pos_p95_le_10"]
    assert not g["learned_reseed"]["vel_rmse_le_2"] and g["learned_reseed"]["vel_rmse_le_3"]
    # Wrist labels: valid label AND |object − TCP| <= gap.
    T = 5
    e = {"ep": 0, "t": np.arange(T) * H, "pos": np.tile([0.5, 0.0, 0.02], (T, 1)),
         "ee_pos": np.array([[0.5, 0.0, z] for z in (0.5, 0.25, 0.2, 0.1, 0.05)]),
         "point_box_wrist": np.array([[240, 200, 10, 10]] * T, float),
         "point_wrist_valid": np.array([1, 1, 1, 0, 1], bool)}
    e["point_box_wrist"][2, 0] = np.nan
    uv = m1.prepare_camera([e], CAM, types.SimpleNamespace(camera="wrist", wrist_max_gap=0.20))
    assert e["valid"].tolist() == [False, False, False, False, True]
    assert np.isnan(uv[0][:4]).all() and uv[0][4].tolist() == [240.0, 200.0]
    sc = m1.scale_series({"ep": 0, "box": np.array([[0, 0, 6, 8], [0, 0, 12, 12], [0, 0, 24, 30]], float)}, 12.0)
    np.testing.assert_allclose(sc, [0.5, 0.5, 1.0])  # previous frame's half-size / ref


def test_summarize_tracking_learned_columns():
    from eval.summarize_tracking import summarize

    recs = [{"success": True, "track": {"summary": {"static_tracker": "learned", "n_static_learned": 30,
                                                    "n_static_hsv": 10, "repoint_count": 1}}},
            {"success": False, "track": {"summary": {"static_tracker": "learned", "n_static_learned": 10,
                                                     "n_static_hsv": 10, "repoint_count": 0}}},
            {"success": True, "track": {"summary": {"static_tracker": "hsv", "n_static_learned": 0,
                                                    "n_static_hsv": 40}}}]
    s = summarize(recs)
    assert s["learned_static_frac_med"] == pytest.approx(0.625) and s["repoint_med"] == pytest.approx(0.5)
