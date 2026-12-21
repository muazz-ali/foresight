"""Isaac-free: eval runtime matches DESIGN_V3 §4.1 items 4, 5, 7.

Two-event latch L/H (no sim attach flag), 14-D state layout, flag defaults for forecast
checkpoints, and no sim-GT height in the filter-arm policy path.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from interfaces.state import oracle_from_gt
from test_eval_overlays import FakePolicy, FakeScene, ep  # shared Isaac-free fakes

DT = 1.0 / 30.0
CLOSE = 0.18


# ----- two-event hold latch (policy.relabel.HoldLatch, shared with convert) -----


def test_hold_latch_two_events_then_never_unlatches():
    h = ep.HoldLatch(CLOSE)
    tcp = np.array([0.5, 0.0, 0.05])
    obj = lambda k: tcp + [0.002 * k, 0.0, 0.0]  # noqa: E731  tracked object, ≤ 4 cm away
    vel = np.array([0.2, -0.1, 0.0])
    for k in range(3):  # open: never latched however close
        h.sent(k * DT, 1.0)
        assert not h.update((k + 1) * DT, obj(k), vel, tcp) and not h.latched
    assert h.cond() is None
    np.testing.assert_allclose(h.ff_velocity(vel), vel)  # free: live v̂
    t0 = 3 * DT
    h.sent(t0, 0.0)  # first closed command → L at the next capture
    k = 4
    h.update(k * DT, obj(k), vel, tcp)
    assert h.latched and not h.held
    np.testing.assert_allclose(h.anchor, obj(k))
    np.testing.assert_allclose(h.cond(), np.r_[obj(k), vel[:2]])  # (anchor, latched v̂)
    np.testing.assert_allclose(h.ff_velocity(np.zeros(3)), [0.2, -0.1, 0.0])  # latched v̂ until H
    while h.last_closed_t - t0 < CLOSE - 1e-6:
        h.sent(k * DT, 0.0)
        k += 1
        if h.last_closed_t - t0 < CLOSE - 1e-6:
            assert not h.update(k * DT, obj(k), 2 * vel, tcp), k
    assert h.update(k * DT, obj(k), 2 * vel, tcp)  # H: newest closed send ≥ close time after the first
    np.testing.assert_allclose(h.anchor, obj(4))  # anchor and v̂ stay frozen at L
    np.testing.assert_allclose(h.cond(), np.r_[obj(4), 0.0, 0.0])
    np.testing.assert_allclose(h.ff_velocity(vel), 0.0)
    h.sent((k + 1) * DT, 1.0)  # release after H + object far away: stays latched and held
    assert h.update((k + 2) * DT, tcp + [0.5, 0.0, 0.0], vel, tcp)
    assert h.update((k + 3) * DT, None, None, tcp)
    np.testing.assert_allclose(h.anchor, obj(4))


def test_hold_latch_reopen_before_hold_unlatches():
    tcp = np.zeros(3)
    h = ep.HoldLatch(CLOSE)
    h.sent(0.0, 0.0)
    h.update(DT, np.array([0.01, 0.0, 0.0]), np.array([0.1, 0.0, 0.0]), tcp)
    assert h.latched
    h.sent(DT, 1.0)  # a miss: open again before H
    assert not h.latched and h.cond() is None and h.close_t0 is None
    np.testing.assert_allclose(h.ff_velocity([0.3, 0.0, 0.0]), [0.3, 0.0, 0.0])  # live again
    h.sent(2 * DT, 0.0)  # second attempt latches a fresh anchor
    h.update(3 * DT, np.array([0.02, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), tcp)
    np.testing.assert_allclose(h.anchor, [0.02, 0.0, 0.0])
    np.testing.assert_allclose(h.v_latch, [0.2, 0.0])


def test_hold_latch_needs_object_near_tcp_and_an_estimate():
    tcp = np.zeros(3)
    far = ep.HoldLatch(CLOSE)
    far.sent(0.0, 0.0)
    far.sent(1.0, 0.0)  # closed long
    assert not far.update(1.1, np.array([0.041, 0.0, 0.0]), None, tcp)  # 4.1 cm away: latched, not held
    assert far.latched and not far.held
    none = ep.HoldLatch(CLOSE)
    none.sent(0.0, 0.0)
    assert not none.update(0.1, None, None, tcp) and not none.latched  # no estimate: no event


def test_hold_latch_rows_match_convert_rows_in_sim_timing():
    """Sim loop: command row r is sent at t_{r−1}, obs row r captured at t_r. The runtime latch
    must land on convert's L (start of the closed run) and the hold on the attach row i_h = c + 6."""
    from policy.relabel import latch_hold_rows

    T, c = 40, 12
    grip = np.ones(T)
    grip[5:8] = 0.0  # an earlier aborted close (reopened before any hold)
    grip[c:] = 0.0
    holding = (np.arange(T) >= c + 6).astype(float)  # sim attaches 6 rows after the close starts
    assert latch_hold_rows(grip, holding) == (c, c + 6)
    h = ep.HoldLatch(CLOSE)
    h.sent(-DT, grip[0])
    rows_latched, rows_held = [], []
    for r in range(T):
        h.update(r * DT, np.array([0.5, 0.0, 0.03]), np.zeros(3), np.array([0.5, 0.0, 0.035]))
        rows_latched.append(h.latched)
        rows_held.append(h.held)
        if r + 1 < T:
            h.sent(r * DT, grip[r + 1])
    assert rows_latched.index(True) == 5 and not rows_latched[8]  # aborted run latched, then unlatched
    assert [r for r in range(9, T) if rows_latched[r]][0] == c
    assert rows_held.index(True) == c + 6


# ----- 14-D state -----


class _StateScene(FakeScene):
    def get_ee_pose(self):
        return np.array([0.45, 0.01, 0.40]), np.array([0.0, 1.0, 0.0, 0.0])

    def get_gripper_open(self):
        return 0.0  # last command executed before capture = closed


def test_state_is_proprio_cond_delta_est():
    scene = _StateScene()
    est = oracle_from_gt([0.6, 0.1, 0.05], [0.2, -0.1, 0.0], timestamp=0.0)
    kw = dict(delta=0.25, language="pick", device="cpu", zero_conditioning=False,
              cond_source="filter", filter_state=est, sanity={"_pack_delta": 0.1})
    batch, aux = ep.build_obs_batch(scene, delta_est_slot=0.1, **kw)
    st = batch["observation.state"][0].numpy()
    assert st.shape == (14,)
    np.testing.assert_allclose(st[:3], [0.45, 0.01, 0.40], atol=1e-6)
    assert st[7] == pytest.approx(0.0)  # gripper = last executed command
    np.testing.assert_allclose(st[8:13], [0.62, 0.09, 0.05, 0.2, -0.1], atol=1e-6)  # p̂ + v̂·Δ_est, centre z
    assert st[13] == pytest.approx(0.1)
    legacy, _ = ep.build_obs_batch(scene, delta_est_slot=None, **kw)
    assert legacy["observation.state"].shape == (1, 13)
    held, _ = ep.build_obs_batch(scene, delta_est_slot=0.1, hold_anchor=np.array([0.5, 0.0, 0.04]), **kw)
    np.testing.assert_allclose(held["observation.state"][0, 8:].numpy(), [0.5, 0.0, 0.04, 0.0, 0.0, 0.1],
                               atol=1e-6)


# ----- defaults -----


@pytest.mark.parametrize("frame, argv, want", [
    ("forecast", [], ("on", "on")),
    ("forecast", ["--forecast-rel", "off", "--velocity-ff", "off"], ("off", "off")),
    ("abs", [], ("off", "off")),
    ("abs", ["--velocity-ff", "on"], ("off", "on")),
])
def test_forecast_checkpoint_defaults(frame, argv, want):
    args = ep._build_parser().parse_args(argv)
    ep.resolve_frame_defaults(args, {"action_frame": frame})
    assert (args.forecast_rel, args.velocity_ff) == want


# ----- filter arm: estimator z, hold latch in the loop, no GT -----


class _ClosePolicy(FakePolicy):
    """Forecast-frame chunk: d_k = (0, 0, 0.01), gripper ``grip`` (default closed)."""

    foresight_frames = {"cond_frame": "abs", "action_frame": "forecast"}
    grip = 0.0

    def predict_action_chunk(self, batch, noise=None):
        self.states = getattr(self, "states", []) + [batch["observation.state"].clone()]
        a = torch.zeros(1, self.config.chunk_size, 8)
        a[0, :, 2] = 0.01
        a[0, :, 3] = 1.0
        a[0, :, 7] = self.grip
        return a


def _run_filter(monkeypatch, est_pos, n_steps=10, forecast_rel=True, grip=0.0, **kw):
    """Filter arm with a fake estimator at ``est_pos`` moving +x 0.1 m/s; GT stays at z = 0.03."""
    import perception.estimator as pe

    monkeypatch.setattr(pe.StaticCamEstimator, "from_cfg", classmethod(lambda cls, cfg: SimpleNamespace(n_redetects=0)))
    monkeypatch.setattr(ep, "warm_filter", lambda scene, est, **kw: 0)
    monkeypatch.setattr(ep, "_filter_state_for_frame",
                        lambda est, rgb, t, hand=None: oracle_from_gt(np.asarray(est_pos) + [0.1 * t, 0, 0],
                                                           [0.1, 0.0, 0.0], timestamp=t))
    scene, policy = FakeScene(), _ClosePolicy(n_exec=2, chunk=4)
    policy.grip = grip
    episode, meta = ep.run_episode_policy(
        scene, policy, seed=1, speed=0.1, delta=0.0, device="cpu", zero_conditioning=False,
        n_steps=n_steps, close_time=(0.2, "test"), cond_source="filter",
        sanity={"forecast_rel": forecast_rel}, velocity_ff=True, target_source="spawn", **kw)
    return scene, policy, episode, meta


def test_filter_arm_uses_estimator_z_not_gt(monkeypatch):
    # Gripper open: never latches; z = 0.05 everywhere (GT is 0.03).
    _, policy, episode, meta = _run_filter(monkeypatch, [0.45, 0.20, 0.05], grip=1.0)
    np.testing.assert_allclose(episode["conditioning"][:, 2], 0.05)
    np.testing.assert_allclose(episode["anchor"][:, 2], 0.05)
    np.testing.assert_allclose(episode["action_pos"][:, 2], 0.06)  # anchor z + d_z
    assert meta["hold_latch_t"] is None and meta["n_est_invalid"] == 0
    np.testing.assert_allclose(episode["v_ff"][:, 0], 0.1)  # free: v̂ feed-forward
    assert all(s.shape == (1, 14) for s in policy.states)


def test_filter_arm_latch_then_hold_freeze_cond_anchor_and_ff(monkeypatch):
    # Estimator at the TCP, policy closes from frame 0 (sent at t = 0). FakeScene: capture and
    # send of frame r both at t = r·0.04. L = frame 1 (first capture after a closed send);
    # H = frame 6 (newest closed send at 0.2 s ≥ close time 0.2 s after the first). Sim attach never set.
    _, policy, episode, meta = _run_filter(monkeypatch, [0.45, 0.0, 0.40])
    assert episode["hold_latched"].tolist() == [0.0] + [1.0] * 9
    assert episode["hold_confirmed"].tolist() == [0.0] * 6 + [1.0] * 4
    assert episode["holding"].max() == 0.0
    assert meta["hold_latch_t"] == pytest.approx(0.04) and meta["hold_confirm_t"] == pytest.approx(0.24)
    anchor = np.asarray(meta["hold_anchor"])
    np.testing.assert_allclose(anchor, [0.45 + 0.1 * 0.04, 0.0, 0.40])  # tracked object at L
    np.testing.assert_allclose(episode["conditioning"][1:6], np.tile(np.r_[anchor, 0.1, 0.0], (5, 1)))
    np.testing.assert_allclose(episode["conditioning"][6:], np.tile(np.r_[anchor, 0.0, 0.0], (4, 1)))
    np.testing.assert_allclose(episode["anchor"][1:], np.tile(anchor, (9, 1)))
    np.testing.assert_allclose(episode["v_ff"][:6, 0], 0.1)  # live, then latched v̂ until H
    np.testing.assert_allclose(episode["v_ff"][6:], 0.0)
    states = [s_[0].numpy() for s_ in policy.states]  # replans at frames 0, 2, 4, 6, 8
    np.testing.assert_allclose(states[2][8:13], np.r_[anchor, 0.1, 0.0], atol=1e-6)  # in [L, H)
    np.testing.assert_allclose(states[-1][8:13], np.r_[anchor, 0.0, 0.0], atol=1e-6)  # after H


def test_forecast_checkpoint_re_anchor_off_uses_plan_time_anchors(monkeypatch):
    # --forecast-rel off: slot k anchored at plan time t_obs + Δ_est + k·h from the plan's estimate.
    _, _, episode, _ = _run_filter(monkeypatch, [0.45, 0.20, 0.05], forecast_rel=False, grip=1.0)
    i = np.arange(10)
    np.testing.assert_allclose(episode["action_pos"][:, 0], 0.45 + 0.1 * 0.04 * i, atol=1e-9)
    np.testing.assert_allclose(episode["action_pos"][:, 2], 0.06)
    assert "anchor" not in episode  # no per-frame re-anchor log


def test_hand_xy_input_off_reaches_only_the_model(monkeypatch):
    """Checkpoint trained --no-hand-xy-input: every state the net reads has hand X, Y = 0, hand Z and the
    rest as before; the targets the arm gets (anchor + d_k) are unchanged."""
    monkeypatch.setattr(_ClosePolicy, "foresight_frames",
                        {"cond_frame": "abs", "action_frame": "forecast", "hand_xy_input": False})
    _, off, ep_off, _ = _run_filter(monkeypatch, [0.45, 0.20, 0.05], grip=1.0)
    monkeypatch.setattr(_ClosePolicy, "foresight_frames", {"cond_frame": "abs", "action_frame": "forecast"})
    _, on, ep_on, _ = _run_filter(monkeypatch, [0.45, 0.20, 0.05], grip=1.0)
    assert len(off.states) == len(on.states) > 1
    for a, b in zip(on.states, off.states):
        assert torch.all(b[0, 0:2] == 0) and torch.any(a[0, 0:2] != 0)
        torch.testing.assert_close(b[0, 2:], a[0, 2:])
    np.testing.assert_allclose(ep_off["action_pos"], ep_on["action_pos"])


def test_hand_xy_input_free_hides_hand_only_before_the_latch(monkeypatch):
    """Checkpoint trained --hand-xy-input free: the net reads hand X, Y = 0 at plans whose capture is
    before the HoldLatch L, the real hand after it; the arm's targets do not change."""
    monkeypatch.setattr(_ClosePolicy, "foresight_frames",
                        {"cond_frame": "abs", "action_frame": "forecast", "hand_xy_input": "free"})
    _, fr, ep_fr, _ = _run_filter(monkeypatch, [0.45, 0.0, 0.40])
    monkeypatch.setattr(_ClosePolicy, "foresight_frames", {"cond_frame": "abs", "action_frame": "forecast"})
    _, on, ep_on, _ = _run_filter(monkeypatch, [0.45, 0.0, 0.40])
    assert ep_fr["hold_latched"].tolist() == [0.0] + [1.0] * 9  # replans at frames 0, 2, 4, 6, 8
    a, b = [s_[0] for s_ in on.states], [s_[0] for s_ in fr.states]
    assert torch.all(b[0][0:2] == 0) and torch.any(a[0][0:2] != 0)  # frame 0: free
    for x, y in zip(a[1:], b[1:]):  # latched: untouched
        torch.testing.assert_close(y, x)
    torch.testing.assert_close(b[0][2:], a[0][2:])
    np.testing.assert_allclose(ep_fr["action_pos"], ep_on["action_pos"])
