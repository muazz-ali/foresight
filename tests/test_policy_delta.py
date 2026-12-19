"""Δ sources: sim yaml policy_look_ahead_s (0.25 s) is the expert's collect-time Δ;
policy training draws its own 0–0.2 s range (DESIGN_V3 §4.1 item 4)."""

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


def test_training_delta_does_not_follow_sim_yaml():
    from policy.transforms import TRAIN_DELTA_MAX_S, TRAIN_DELTA_MIN_S, AugConfig

    assert (TRAIN_DELTA_MIN_S, TRAIN_DELTA_MAX_S) == (0.0, 0.2)
    cfg = AugConfig()
    assert (cfg.delta_min, cfg.delta_max) == (0.0, 0.2)
    assert cfg.extra_action_steps() == 6  # dataset loads chunk + 6 actions


def test_missing_policy_delta_raises():
    # No silent fallback to max_aim_ahead_s.
    with pytest.raises(KeyError):
        policy_look_ahead_s({"state_machine_params": {"max_aim_ahead_s": 0.4}})
