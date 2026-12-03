"""Roll proprio from sent arm targets (claim input timing)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from control.proprio_roll import overwrite_batch_proprio, roll_proprio_from_targets


def _act(x: float) -> np.ndarray:
    a = np.zeros(8, dtype=np.float64)
    a[0] = x
    a[3] = 1.0  # quat w
    a[7] = 1.0  # open
    return a


def test_roll_picks_last_target_before_query():
    # Strictly before t_query: command stamped exactly at query time is excluded
    # (that slot is label[0], not proprio).
    times = [0.0, 0.1, 0.2]
    targets = [_act(0.40), _act(0.41), _act(0.42)]
    np.testing.assert_allclose(roll_proprio_from_targets(times, targets, 0.15)[0], 0.41)
    np.testing.assert_allclose(roll_proprio_from_targets(times, targets, 0.20)[0], 0.41)
    np.testing.assert_allclose(roll_proprio_from_targets(times, targets, 0.25)[0], 0.42)


def test_roll_before_first_target_uses_fallback():
    fb = _act(0.55)
    out = roll_proprio_from_targets([0.1], [_act(0.40)], 0.0, fallback=fb)
    np.testing.assert_allclose(out, fb)


def test_roll_empty_log_uses_fallback_or_zeros():
    fb = _act(0.33)
    np.testing.assert_allclose(roll_proprio_from_targets([], [], 0.5, fallback=fb), fb)
    np.testing.assert_allclose(roll_proprio_from_targets([], [], 0.5), 0.0)


def test_overwrite_batch_keeps_cond_pack():
    st = torch.arange(13, dtype=torch.float32).unsqueeze(0)
    batch = {"observation.state": st}
    overwrite_batch_proprio(batch, _act(9.0))
    out = batch["observation.state"][0].numpy()
    assert out[0] == pytest.approx(9.0)
    np.testing.assert_allclose(out[8:], np.arange(8, 13, dtype=np.float32))
