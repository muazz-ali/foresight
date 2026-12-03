"""Pointing label: static_cam projection of the target box (DESIGN_V3 §3)."""

from __future__ import annotations

import numpy as np
import pytest

from interfaces.config import load_yaml
from perception.camera import PinholeCamera
from policy.features import POINTING_NAMES, make_features

FORESIGHT_CFG = "sim/phase0_cfg.yaml"


def _cam() -> PinholeCamera:
    return PinholeCamera.from_cfg(load_yaml(FORESIGHT_CFG))


def test_box_centre_is_the_projected_centre_and_zero_size_has_no_extent():
    cam = _cam()
    c = np.array([0.6, -0.05, 0.03])
    box = cam.project_box(c, np.zeros(3))
    np.testing.assert_allclose(box[:2], cam.project(c))
    np.testing.assert_allclose(box[2:], 0.0, atol=1e-9)


def test_box_grows_with_size_and_shrinks_with_distance():
    cam = _cam()
    near, far = np.array([0.5, 0.0, 0.03]), np.array([0.8, 0.0, 0.03])
    size = np.array([0.06, 0.06, 0.06])
    b_near, b_far = cam.project_box(near, size), cam.project_box(far, size)
    assert b_near[2] > 0 and b_near[3] > 0
    assert cam.project_box(near, 2 * size)[2] == pytest.approx(2 * b_near[2], rel=0.1)
    # The static camera sits at x = 1.0 m looking back at the table: x = 0.8 is closer.
    assert b_far[2] > b_near[2]


def test_pointing_feature_only_when_requested():
    assert "observation.pointing" not in make_features()
    f = make_features(include_pointing=True)["observation.pointing"]
    assert f["shape"] == (4,) and f["names"] == POINTING_NAMES
