"""Isaac-free checks for the DESIGN_V3 motion model (constant velocity, >= 10 frames)."""

from __future__ import annotations

import numpy as np
import pytest

from perception.cv_window import MIN_FRAMES, CVWindow

H = 1.0 / 30.0


def test_invalid_until_min_frames_then_exact_on_straight_line():
    w = CVWindow()
    p0, v = np.array([0.5, -0.1]), np.array([0.2, 0.05])
    for k in range(MIN_FRAMES + 3):
        st = w.push(k * H, p0 + v * k * H)
        assert st.valid == (k + 1 >= MIN_FRAMES)
    np.testing.assert_allclose(st.velocity[:2], v, atol=1e-9)
    np.testing.assert_allclose(st.position[:2], p0 + v * (MIN_FRAMES + 2) * H, atol=1e-9)


def test_velocity_noise_matches_cramer_rao_at_4mm():
    """10 frames, sigma_p = 4 mm → sigma_v ≈ 1.32 cm/s (DESIGN_V3 §2 table)."""
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(3000):
        w = CVWindow(min_frames=10, max_frames=10)
        for k in range(10):
            st = w.push(k * H, np.array([0.2 * k * H, 0.0]) + rng.normal(0, 0.004, 2))
        errs.append(st.velocity[0] - 0.2)
    assert np.std(errs) == pytest.approx(0.0132, rel=0.08)
    assert np.sqrt(st.covariance[3, 3]) == pytest.approx(0.0132, rel=0.02)


def test_window_slides_and_misses_do_not_add_points():
    w = CVWindow(min_frames=3, max_frames=5)
    for k in range(8):
        w.push(k * H, np.array([k * 0.01, 0.0]))
    assert len(w) == 5
    st = w.push(8 * H, None)  # not seen: same points, fit evaluated at the new time
    assert len(w) == 5
    np.testing.assert_allclose(st.position[0], 0.08, atol=1e-9)


def test_no_acceleration_is_estimated_but_a_known_prior_is_removed():
    a = np.array([0.0, -1.0])
    pts = [(k * H, np.array([0.1 * k * H, 0.5 * a[1] * (k * H) ** 2])) for k in range(12)]
    plain, prior = CVWindow(), CVWindow(accel_prior=a)
    for t, xy in pts:
        s_plain, s_prior = plain.push(t, xy), prior.push(t, xy)
    # Prior removed → exact; without it the CV fit is biased (accel is not fitted).
    np.testing.assert_allclose(s_prior.velocity[:2], [0.1, a[1] * pts[-1][0]], atol=1e-9)
    assert abs(s_plain.velocity[1] - a[1] * pts[-1][0]) > 1e-3


def test_rejects_too_few_frames_and_non_increasing_time():
    with pytest.raises(ValueError):
        CVWindow(min_frames=2)
    w = CVWindow()
    w.push(0.0, np.zeros(2))
    with pytest.raises(ValueError):
        w.push(0.0, np.zeros(2))
