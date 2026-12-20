"""eval_policy ↔ control/track_runtime wiring on the Isaac-free fakes (needs torch, like
tests/test_eval_runtime_contract.py). Checks: default kalman mode feeds the estimator state
untouched; cv mode feeds the static CV-fit state; the handoff wrist-alignment anchor replaces p̂ XY
for the re-anchor and the latch anchor (v̂ FF stays the tracked v̂); the close gate holds the first
close and logs every held frame + the outcome; logs + meta present."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from interfaces.state import oracle_from_gt  # noqa: E402
from perception.camera import PinholeCamera  # noqa: E402
from test_eval_overlays import FakeScene, ep  # noqa: E402
from test_eval_runtime_contract import _ClosePolicy  # noqa: E402

from control.track_runtime import LOG_KEYS, TrackConfig, TrackOut, TrackRuntime  # noqa: E402

CAM = PinholeCamera.from_cfg({"static_camera": {"width": 480, "height": 360, "focal_length": 2.3,
                                                "horizontal_aperture": 4.6, "position": [1.0, 0.0, 0.7],
                                                "rotation_deg": [0.0, 50.0, 90.0]}})


def _run(monkeypatch, track_cfg=None, est_pos=(0.45, 0.20, 0.05), grip=1.0, n_steps=10, noise_mm=3.0, **kw):
    """Filter arm, fake estimator: KF state at est_pos + 0.1 m/s·t; lifted point = that + noise."""
    import perception.estimator as pe

    est = SimpleNamespace(n_redetects=0, camera=CAM, plane_z=float(est_pos[2]), uv_bias_px=np.zeros(2),
                          last_lift_xy=None, last_uv=None, last_gated=False)
    rng = np.random.default_rng(0)
    monkeypatch.setattr(pe.StaticCamEstimator, "from_cfg", classmethod(lambda cls, cfg: est))
    monkeypatch.setattr(ep, "warm_filter", lambda scene, est, **kw: 0)

    def fake_step(e, rgb, t, hand=None):
        p = np.asarray(est_pos, float) + [0.1 * t, 0.0, 0.0]
        e.last_lift_xy = p[:2] + rng.normal(0.0, noise_mm * 1e-3, 2)
        e.last_uv = CAM.project(p)
        return oracle_from_gt(p, [0.1, 0.0, 0.0], timestamp=t)

    monkeypatch.setattr(ep, "_filter_state_for_frame", fake_step)
    scene, policy = FakeScene(), _ClosePolicy(n_exec=2, chunk=4)
    policy.grip = grip
    episode, meta = ep.run_episode_policy(
        scene, policy, seed=1, speed=0.1, delta=0.0, device="cpu", zero_conditioning=False,
        n_steps=n_steps, close_time=(0.2, "test"), cond_source="filter",
        sanity={"forecast_rel": True}, velocity_ff=True, target_source="spawn", track_cfg=track_cfg, **kw)
    return episode, meta


def test_default_kalman_mode_feeds_estimator_state_and_logs(monkeypatch):
    episode, meta = _run(monkeypatch)
    t = np.arange(10) * 0.04
    np.testing.assert_allclose(episode["conditioning"][:, 0], 0.45 + 0.1 * t, atol=1e-9)  # KF state, not lifts
    np.testing.assert_allclose(episode["anchor"][:, 0], 0.45 + 0.1 * t, atol=1e-9)
    for k in LOG_KEYS:
        assert episode[f"trk_{k}"].shape == (10,)
    assert np.all(np.isnan(episode["trk_align_active"])) and np.all(episode["close_held_invalid"] == 0)  # handoff-only column
    assert meta["track_config"]["mode"] == "kalman"
    assert meta["track"]["summary"]["mode"] == "kalman" and "diag" in meta["track"]
    assert episode["est_err_mm"].shape == (10,) and episode["obj_pos_capture"].shape == (10, 3)


def test_cv_mode_feeds_the_static_fit_state(monkeypatch):
    episode, meta = _run(monkeypatch, TrackConfig(mode="cv"))
    c = episode["conditioning"]
    # CV fit of the noisy lifts: close to the KF line but not equal to it.
    t = np.arange(10) * 0.04
    err = np.abs(c[:, 0] - (0.45 + 0.1 * t))
    assert err.max() < 0.02 and err.max() > 1e-6
    np.testing.assert_allclose(c[:, 0], episode["trk_fit_pos_x"], atol=1e-6)
    np.testing.assert_allclose(c[:, 2], 0.05)  # z = estimator plane, never GT (0.03)
    assert meta["track"]["summary"]["mode"] == "cv" and meta["track"]["summary"]["n_static_meas"] == 10


def test_align_anchor_replaces_p_hat_for_re_anchor_and_latch(monkeypatch):
    shift = np.array([0.004, -0.003])
    real_step = TrackRuntime.step

    def align_step(self, *a, **k):
        out = real_step(self, *a, **k)
        if out.state is None:
            return out
        return TrackOut(out.state, out.state.position[:2] + shift, True, True, dict(out.log))

    monkeypatch.setattr(TrackRuntime, "step", align_step)
    episode, meta = _run(monkeypatch, est_pos=(0.45, 0.0, 0.40), grip=0.0)
    t = np.arange(10) * 0.04
    # Frame 0 free: anchor = wrist alignment anchor (p̂ + shift); cond keeps the tracked p̂.
    np.testing.assert_allclose(episode["anchor"][0, :2], np.r_[0.45, 0.0] + shift, atol=1e-9)
    np.testing.assert_allclose(episode["conditioning"][0, :2], [0.45, 0.0], atol=1e-9)
    # Latch at frame 1 = the alignment anchor at that capture; v̂ FF stays the tracked v̂.
    np.testing.assert_allclose(meta["hold_anchor"][:2], np.r_[0.45 + 0.1 * t[1], 0.0] + shift, atol=1e-9)
    np.testing.assert_allclose(meta["hold_anchor"][2], 0.40)
    np.testing.assert_allclose(episode["v_ff"][0, 0], 0.1)


def test_require_valid_to_close_holds_first_close(monkeypatch):
    real_step = TrackRuntime.step

    def blocked(self, *a, **k):
        out = real_step(self, *a, **k)
        return TrackOut(out.state, out.anchor_xy, False, False, dict(out.log))

    monkeypatch.setattr(TrackRuntime, "step", blocked)
    episode, meta = _run(monkeypatch, TrackConfig(require_valid_to_close=True), est_pos=(0.45, 0.0, 0.40),
                         grip=0.0, valid_close_max_wait=3)
    assert episode["close_held_invalid"].tolist() == [1.0] * 3 + [0.0] * 7
    assert episode["gripper"].tolist() == [1.0] * 3 + [0.0] * 7
    vlog = meta["track"]["valid_close_log"]
    assert [r["outcome"] for r in vlog] == ["hold"] * 3 + ["timeout"] and [r["wait"] for r in vlog] == [0, 1, 2, 3]
    assert meta["hold_latch_t"] == pytest.approx(0.16)  # first capture after the first sent close (frame 3)


def test_handoff_mode_holds_the_first_close_on_the_wrist_verdict(monkeypatch):
    """--track-mode handoff: the close gate is on without --require-valid-to-close; the policy
    state is the runtime's (frozen) state and the anchor the wrist alignment anchor."""
    from interfaces.wrist_cam import WristMount

    monkeypatch.setattr(FakeScene, "wrist_mount", WristMount(), raising=False)
    shift = np.array([0.002, -0.001])
    seen = {}

    def verdict_step(self, t_cap, static_rgb, wrist_rgb, est, ee_pos, ee_quat, ee_vel_xy=None, gripper_width=None,
                     *, est_state=None, latched=False, repoint_fn=None, wrist_depth_m=None):
        seen.setdefault("depth", []).append(wrist_depth_m)
        log = dict.fromkeys(LOG_KEYS, float("nan"))
        log["verdict_code"] = 5.0  # misaligned
        st = est_state
        return TrackOut(st, None if st is None else st.position[:2] + shift, st is not None, False, log)

    monkeypatch.setattr(TrackRuntime, "step", verdict_step)
    cfg = TrackConfig(mode="handoff", wrist=True, wrist_tracker="numpy")
    assert not cfg.require_valid_to_close and cfg.close_gate_on
    episode, meta = _run(monkeypatch, cfg, est_pos=(0.45, 0.0, 0.40), grip=0.0, valid_close_max_wait=3)
    assert episode["close_held_invalid"].tolist() == [1.0] * 3 + [0.0] * 7
    assert episode["gripper"].tolist() == [1.0] * 3 + [0.0] * 7
    vlogs = meta["track"]["valid_close_log"]
    assert [r["outcome"] for r in vlogs] == ["hold"] * 3 + ["timeout"]
    vlog = vlogs[-1]
    assert vlog["wait"] == 3 and vlog["close_ok"] is False and vlog["verdict_code"] == 5.0
    assert vlog["verdict"] == "misaligned" and all(r["verdict"] == "misaligned" for r in vlogs)
    np.testing.assert_allclose(episode["anchor"][0, :2], np.r_[0.45, 0.0] + shift, atol=1e-9)
    assert seen["depth"] and all(d is None for d in seen["depth"])  # FakeScene has no wrist depth camera
    assert meta["track_config"]["mode"] == "handoff" and "verdict_codes" in meta["track"]
