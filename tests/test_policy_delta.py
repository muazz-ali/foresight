"""Policy look-ahead Δ has one source: sim yaml policy_look_ahead_s (0.25 s)."""

from __future__ import annotations

import pytest

from interfaces.config import (
    FORESIGHT_ROOT,
    load_yaml,
    policy_aug_defaults,
    policy_look_ahead_s,
)


def test_policy_delta_is_250ms_everywhere():
    assert policy_look_ahead_s(load_yaml(FORESIGHT_ROOT / "sim" / "phase0_cfg.yaml")) == pytest.approx(0.25)
    assert policy_look_ahead_s(load_yaml(FORESIGHT_ROOT / "sim" / "mode2_cfg.yaml")) == pytest.approx(0.25)
    aug = policy_aug_defaults()
    assert aug["delta_min"] == pytest.approx(0.25)
    assert aug["delta_max"] == pytest.approx(0.25)


def test_missing_policy_delta_raises():
    # No silent fallback to max_aim_ahead_s.
    with pytest.raises(KeyError):
        policy_look_ahead_s({"state_machine_params": {"max_aim_ahead_s": 0.4}})
