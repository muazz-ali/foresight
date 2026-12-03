"""PolicyDataset with label_shift=True: one Δ for token and labels, shifted slice, logged p̂z."""

import numpy as np
import torch

from interfaces.forecast import forecast_horizon
from policy.transforms import AugConfig, PolicyDataset, oracle_flat_to_state

DT = 1.0 / 30.0
CHUNK = 25
P = np.array([0.55, -0.04, 0.03])
V = np.array([0.20, 0.10, 0.0])
PZ_LOGGED = 0.0123  # latched grasp height; differs from the oracle centre z on purpose
ORACLE = np.concatenate([P, V, np.zeros(6), [0.0], [1.0]])
EXTRA = 6  # round(0.2 / dt)
# Distinct target per step so the slice start is readable from the labels.
ACT = np.array([[0.40 + 0.001 * i, 0.02, 0.05, 0, 1, 0, 0, 1] for i in range(CHUNK + EXTRA)])
# Measured hand at capture (shift=0 keeps this; must differ from ACT[0]).
MEASURED = np.array([0.48, 0.05, 0.10, 0, 1, 0, 0, 1], dtype=np.float64)


class _Base:
    def __len__(self):
        return 1000

    def __getitem__(self, i):
        return {
            "observation.state": torch.tensor(MEASURED, dtype=torch.float32),
            "action": torch.tensor(ACT, dtype=torch.float32),
            "observation.oracle_state": torch.tensor(ORACLE, dtype=torch.float32),
            "observation.conditioning": torch.tensor([0.0, 0.0, PZ_LOGGED, 0.0, 0.0], dtype=torch.float32),
        }


def _ds(action_frame):
    cfg = AugConfig(
        pos_noise_std=0.0, vel_noise_std=0.0, ee_noise_std=0.0,
        delta_min=0.0, delta_max=0.2, label_shift=True, chunk_size=CHUNK, dt=DT,
        action_frame=action_frame,
    )
    assert cfg.extra_action_steps() == EXTRA
    return PolicyDataset(_Base(), aug=cfg, apply_aug=True)


def _token_delta(tok):
    return (float(tok[0]) - P[0]) / V[0]


def test_slice_starts_at_shift_and_token_uses_same_delta():
    ds, shifts = _ds("abs"), set()
    for i in range(1000):
        it = ds[i]
        st = it["observation.state"].numpy().astype(np.float64)
        tok = st[8:]
        shift = int(round(_token_delta(tok) / DT))
        shifts.add(shift)
        # Token Δ is a whole tick, and y agrees with x (one Δ for the whole token).
        np.testing.assert_allclose(_token_delta(tok), shift * DT, atol=1e-5)
        np.testing.assert_allclose(tok[1], P[1] + V[1] * shift * DT, atol=1e-5)
        assert it["action"].shape == (CHUNK, 8)
        np.testing.assert_allclose(it["action"].numpy(), ACT[shift: shift + CHUNK], atol=1e-6)
        # Proprio = last command before t+Δ (shift−1); shift=0 → measured at t_c.
        # Must not equal action[0] (= ACT[shift]), or the net can copy input → out.
        if shift == 0:
            np.testing.assert_allclose(st[:8], MEASURED, atol=1e-6)
        else:
            np.testing.assert_allclose(st[:8], ACT[shift - 1], atol=1e-6)
        assert not np.allclose(st[:8], it["action"].numpy()[0], atol=1e-6)
    assert shifts == set(range(EXTRA + 1))


def test_forecast_labels_share_token_delta_and_logged_pz():
    ds = _ds("forecast")
    st = oracle_flat_to_state(ORACLE)
    for i in range(1000):
        it = ds[i]
        tok = it["observation.state"][8:].numpy().astype(np.float64)
        assert abs(tok[2] - PZ_LOGGED) < 1e-6  # p̂z from observation.conditioning[2]
        delta = _token_delta(tok)
        shift = int(round(delta / DT))
        p_hat = forecast_horizon(st, shift * DT, dt=DT, n=CHUNK, p_hat_z=PZ_LOGGED)
        # Token p̂ = label p̂_0, and d_k + p̂_k gives back the shifted targets.
        np.testing.assert_allclose(tok[:3], p_hat[0], atol=1e-5)
        d = it["action"].numpy().astype(np.float64)
        np.testing.assert_allclose(d[:, :3] + p_hat, ACT[shift: shift + CHUNK, :3], atol=1e-5)
        np.testing.assert_allclose(d[:, 3:], ACT[shift: shift + CHUNK, 3:], atol=1e-6)


def test_anchor_at_leads_newest_state_and_latches_z():
    from interfaces.forecast import anchor_at
    from interfaces.state import ObjectState

    st = ObjectState(P, V, np.zeros(6), 1.0, True)
    np.testing.assert_allclose(anchor_at(st, 1.2), P + V * 0.2)
    np.testing.assert_allclose(anchor_at(st, 0.9), P)  # never leads backwards
    assert anchor_at(st, 1.2, p_hat_z=PZ_LOGGED)[2] == PZ_LOGGED


def test_velocity_ff_is_object_xy_until_held():
    from interfaces.forecast import object_velocity_ff
    from interfaces.state import ObjectState

    st = ObjectState(P, np.array([0.2, 0.1, -0.3]), np.zeros(6), 1.0, True)
    np.testing.assert_allclose(object_velocity_ff(st, holding=False), [0.2, 0.1, 0.0])
    np.testing.assert_allclose(object_velocity_ff(st, holding=True), 0.0)
    np.testing.assert_allclose(object_velocity_ff(None, holding=False), 0.0)
    bad = ObjectState(P, V, np.zeros(6), 1.0, False)
    np.testing.assert_allclose(object_velocity_ff(bad, holding=False), 0.0)
