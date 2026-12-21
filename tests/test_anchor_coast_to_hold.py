"""Tests for Phase B Q1: anchor-coast-to-hold training and runtime support."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from policy.features import HOLD_NEVER
from policy.relabel import HoldLatch, anchors_for_chunk
from policy.transforms import AugConfig, PolicyDataset


def test_anchors_for_chunk_coast_to_hold_eliminates_ramp():
    """With coast_to_hold=True, anchors coast through L..H-1 and freeze at hold_pos for m >= H."""
    dt = 1.0 / 30.0
    p = np.array([0.50, 0.10, 0.80])
    v = np.array([0.20, 0.0, 0.0])  # 0.20 m/s in +X -> 6.67 mm/frame
    ftl = 4  # L = j + 4
    fth = 10  # H = j + 10 (6 frames after L -> +40 mm)
    hold_anchor_L = p + np.array([v[0] * ftl * dt, 0.0, 0.0])
    hold_pos_H = p + np.array([v[0] * fth * dt, 0.0, 0.0])
    ticks = np.arange(15)

    # Legacy (default coast_to_hold=False): freezes at L for ticks >= 4
    anc_legacy = anchors_for_chunk(p, v, hold_anchor_L, ftl, ticks, dt)
    assert np.allclose(anc_legacy[4:10], hold_anchor_L)
    assert np.allclose(anc_legacy[10:], hold_anchor_L)

    # Q1 (coast_to_hold=True): coasts for ticks 0..9, freezes at hold_pos_H for ticks >= 10
    anc_q1 = anchors_for_chunk(
        p, v, hold_anchor_L, ftl, ticks, dt,
        coast_to_hold=True, frames_to_hold=fth, hold_pos=hold_pos_H,
    )
    # Before L (ticks 0..3): identical to legacy
    assert np.allclose(anc_q1[:4], anc_legacy[:4])
    # Between L and H-1 (ticks 4..9): coasts with object velocity (zero ramp vs moving hand!)
    for k in range(4, 10):
        expected = np.array([p[0] + v[0] * k * dt, p[1], p[2]])
        assert np.allclose(anc_q1[k], expected, atol=1e-12)
    # At and after H (ticks 10..14): frozen at hold_pos_H (not hold_anchor_L)
    assert np.allclose(anc_q1[10:], hold_pos_H, atol=1e-12)
    assert abs(anc_q1[10, 0] - anc_legacy[10, 0]) == pytest.approx(v[0] * (fth - ftl) * dt, abs=1e-9)

    # Hand moving exactly with object through L..H has zero relative label ramp under Q1
    hand_pos = np.stack([p + np.array([v[0] * min(k, fth) * dt, 0.0, 0.0]) for k in ticks])
    d_legacy = hand_pos - anc_legacy
    d_q1 = hand_pos - anc_q1
    assert np.max(np.abs(d_legacy[4:10, 0])) == pytest.approx(v[0] * 5 * dt, abs=1e-9)
    assert np.max(np.abs(d_q1[:, 0])) < 1e-12


def test_anchors_for_chunk_legacy_default_unchanged():
    """Passing frames_to_hold / hold_pos with coast_to_hold=False keeps legacy behavior."""
    dt = 1.0 / 30.0
    p = np.array([0.1, 0.2, 0.3])
    v = np.array([0.15, -0.05, 0.0])
    hold_L = np.array([0.12, 0.19, 0.3])
    hold_H = np.array([0.15, 0.18, 0.3])
    ticks = np.arange(12)
    a1 = anchors_for_chunk(p, v, hold_L, 3, ticks, dt)
    a2 = anchors_for_chunk(p, v, hold_L, 3, ticks, dt, coast_to_hold=False, frames_to_hold=9, hold_pos=hold_H)
    assert np.array_equal(a1, a2)


def test_hold_latch_records_hold_H_anchor():
    """HoldLatch records hold_H_anchor when held transitions False -> True without altering anchor/cond."""
    close_s = 0.20
    h = HoldLatch(close_s)
    p_L = np.array([0.50, 0.10, 0.80])
    v = np.array([0.20, 0.0, 0.0])
    p_mid = np.array([0.52, 0.10, 0.80])
    p_H = np.array([0.54, 0.10, 0.80])

    # Send close command at t=1.0 -> L latches at t=1.033
    h.sent(1.00, 0.0)
    assert not h.update(1.033, p_L, v, p_L)
    assert h.latched
    assert not h.held
    assert np.allclose(h.anchor, p_L)
    assert h.hold_H_anchor is None

    # Mid-close (t=1.10): still not held
    h.sent(1.10, 0.0)
    assert not h.update(1.10, p_mid, v, p_mid)
    assert not h.held
    assert h.hold_H_anchor is None

    # Reopen before H -> unlatches both anchor and hold_H_anchor
    h.sent(1.13, 1.0)
    assert not h.latched
    assert h.anchor is None
    assert h.hold_H_anchor is None

    # New close run at t=2.0 -> L at t=2.033, H at t=2.233
    h.sent(2.00, 0.0)
    assert not h.update(2.033, p_L, v, p_L)
    assert np.allclose(h.anchor, p_L)
    assert h.hold_H_anchor is None

    h.sent(2.20, 0.0)
    assert h.update(2.233, p_H, v, p_H)
    assert h.held
    # anchor (L) unchanged; hold_H_anchor recorded at H; cond() still uses anchor (L) with zero vel
    assert np.allclose(h.anchor, p_L)
    assert np.allclose(h.hold_H_anchor, p_H)
    assert np.allclose(h.cond(), np.r_[p_L, 0.0, 0.0])

    # Further updates after H do not overwrite hold_H_anchor
    assert h.update(2.30, np.array([0.99, 0.99, 0.99]), v, np.array([0.99, 0.99, 0.99]))
    assert np.allclose(h.hold_H_anchor, p_H)


def test_policy_dataset_coast_to_hold_with_hf_dataset():
    """PolicyDataset precomputes per-episode H anchor from hf_dataset and handles H beyond chunk."""
    dt = 1.0 / 30.0
    T = 40
    L, H = 10, 16
    v = np.array([0.20, 0.0, 0.0])
    obj_pos = np.stack([np.array([0.50 + v[0] * min(i, H) * dt, 0.10, 0.80]) for i in range(T)])
    oracle = np.zeros((T, 14), dtype=np.float32)
    oracle[:, 0:3] = obj_pos
    oracle[:H, 3:6] = v
    fth_arr = np.array([[H - i] for i in range(T)], dtype=np.float32)
    ftl_arr = np.array([[L - i] for i in range(T)], dtype=np.float32)

    class MockHF:
        column_names = ["observation.oracle_state", "observation.frames_to_hold"]
        def __getitem__(self, k):
            if k == "observation.oracle_state":
                return oracle
            if k == "observation.frames_to_hold":
                return fth_arr
            raise KeyError(k)

    class MockBase:
        hf_dataset = MockHF()
        episode_data_index = {"from": [0], "to": [T]}
        def __len__(self):
            return T
        def __getitem__(self, idx):
            n_act = 10
            end_i = min(idx + n_act, T)
            act = np.zeros((n_act, 8), dtype=np.float32)
            for k in range(n_act):
                m = min(idx + k, T - 1)
                act[k, 0:3] = obj_pos[m]  # expert hand tracks object exactly
            return {
                "episode_index": torch.tensor(0),
                "observation.state": torch.zeros(8, dtype=torch.float32),
                "observation.conditioning": torch.zeros(5, dtype=torch.float32),
                "observation.oracle_state": torch.tensor(oracle[idx]),
                "observation.hold_anchor": torch.tensor(obj_pos[L], dtype=torch.float32),
                "observation.latch_velocity": torch.tensor(v[:2], dtype=torch.float32),
                "observation.frames_to_latch": torch.tensor(ftl_arr[idx]),
                "observation.frames_to_hold": torch.tensor(fth_arr[idx]),
                "action": torch.tensor(act),
            }

    aug_q1 = AugConfig(
        delta_min=0.0, delta_max=0.0, pos_noise_std=0.0, vel_noise_std=0.0, ee_noise_std=0.0,
        chunk_size=10, dt=dt, anchor_coast_to_hold=True,
    )
    aug_leg = AugConfig(
        delta_min=0.0, delta_max=0.0, pos_noise_std=0.0, vel_noise_std=0.0, ee_noise_std=0.0,
        chunk_size=10, dt=dt, anchor_coast_to_hold=False,
    )
    ds_q1 = PolicyDataset(MockBase(), aug=aug_q1, apply_aug=False)
    ds_leg = PolicyDataset(MockBase(), aug=aug_leg, apply_aug=False)

    # Capture at frame 8 (L=10, H=16 -> chunk covers frames 8..17, straddling L and H)
    act_q1 = ds_q1[8]["action"].numpy()
    act_leg = ds_leg[8]["action"].numpy()
    assert np.max(np.abs(act_q1[:, 0:3])) < 1e-5
    assert np.max(np.abs(act_leg[2:, 0])) == pytest.approx(v[0] * (H - L) * dt, abs=1e-4)

    # Capture at frame 25 (well after H=16, fth=-9): frozen at obj_pos[H], so d_k == 0
    act_q1_after = ds_q1[25]["action"].numpy()
    assert np.max(np.abs(act_q1_after[:, 0:3])) < 1e-5

    # Capture at frame 0 (H=16 is beyond chunk 0..9): coasts through whole chunk, d_k == 0
    act_q1_early = ds_q1[0]["action"].numpy()
    assert np.max(np.abs(act_q1_early[:, 0:3])) < 1e-5
