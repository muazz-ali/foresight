"""Isaac-free checks for perception/cv_fit.py (static-camera weighted CV fit, gate, re-init)."""

from __future__ import annotations

import numpy as np
import pytest

from interfaces.wrist_cam import WristMount, project_points, quat_wxyz_to_rotmat, wrist_cam_pose_world
from perception.cv_fit import (
    CHI2_2DOF_99,
    FIT_FLAGS,
    CVFit,
    Measurement,
    lift_plane,
    measurement_cov,
    pixel_jacobian_plane,
)
from perception.cv_window import CVWindow

H = 1.0 / 30.0

def M(t, xy, sigma, source="static", **kw):
    return Measurement(t=t, xy=np.asarray(xy, float), cov=np.eye(2) * sigma**2, source=source, **kw)


def truth(t, p0=(0.5, -0.1), v=(0.15, 0.05), a=(0.0, 0.0)):
    p0, v, a = (np.asarray(x, float) for x in (p0, v, a))
    return p0 + v * t + 0.5 * a * t**2


def test_noiseless_cv_exact_and_valid_after_min_frames():
    f = CVFit()
    v = np.array([0.15, 0.05])
    for k in range(14):
        st = f.push([M(k * H, truth(k * H), 0.004)], k * H)
        assert st.valid == (k + 1 >= 10)
    t_now = 13 * H + 0.21  # forecast horizon: extrapolated from the newest point
    st = f.push([], t_now)
    np.testing.assert_allclose(st.velocity[:2], v, atol=1e-9)
    np.testing.assert_allclose(st.position[:2], truth(t_now), atol=1e-9)
    assert st.timestamp == t_now and st.valid  # coast 0.21 s ≤ max_coast_s 0.30
    assert f.coast_duration_s == pytest.approx(0.21)


def test_valid_tracks_coast_limit():
    f = CVFit()
    for k in range(12):
        f.push([M(k * H, truth(k * H), 0.004)], k * H)
    t_last = 11 * H
    assert f.push([], t_last + 0.29).valid
    assert not f.push([], t_last + 0.31).valid


def test_acceleration_prior_subtracted_not_estimated():
    a = np.array([0.0, -0.8])
    pts = [(k * H, truth(k * H, a=a)) for k in range(12)]
    plain, prior = CVFit(), CVFit(accel_prior=a)
    for t, xy in pts:
        s_plain = plain.push([M(t, xy, 0.004)], t)
        s_prior = prior.push([M(t, xy, 0.004)], t)
    t_now = pts[-1][0] + 0.1
    s_prior = prior.push([], t_now)
    np.testing.assert_allclose(s_prior.velocity[:2], np.array([0.15, 0.05]) + a * t_now, atol=1e-9)
    np.testing.assert_allclose(s_prior.position[:2], truth(t_now, a=a), atol=1e-9)
    assert abs(s_plain.velocity[1] - (0.05 + a[1] * pts[-1][0])) > 1e-3


def test_equal_weights_match_cv_window_including_fixed_covariance():
    rng = np.random.default_rng(3)
    f, w = CVFit(), CVWindow()
    for k in range(15):
        z = truth(k * H) + rng.normal(0, 0.004, 2)
        sf, sw = f.push([M(k * H, z, 0.004)], k * H), w.push(k * H, z)
    np.testing.assert_allclose(sf.position, sw.position, atol=1e-12)
    np.testing.assert_allclose(sf.velocity, sw.velocity, atol=1e-12)
    np.testing.assert_allclose(sf.covariance, sw.covariance, rtol=1e-6, atol=1e-15)  # 1e-12 m² cov floor
    # Var p at the newest of 15 points = σ²(1/n + τ̄²/Sττ), not σ² (old cv_window bug).
    n, tau = 15, (np.arange(15) - 14) * H
    expect = 0.004**2 * (1 / n + tau.mean() ** 2 / ((tau - tau.mean()) ** 2).sum())
    assert sw.covariance[0, 0] == pytest.approx(expect, rel=1e-9)
    assert sw.covariance[0, 3] != 0.0


@pytest.mark.parametrize("n,analytic_sv", [(10, 0.0132), (15, 0.0072)])
def test_cramer_rao_and_reported_covariance(n, analytic_sv):
    """σ = 4 mm, 30 Hz: σ_v ≈ 1.3 / 0.7 cm/s (DESIGN_V3 §2) and cov is honest."""
    rng = np.random.default_rng(42 + n)
    sig, horizon = 0.004, 0.21
    ev, ep, ep_h = [], [], []
    for _ in range(1500):
        f = CVFit(min_frames=n, max_frames=n)
        for k in range(n):
            st = f.push([M(k * H, truth(k * H) + rng.normal(0, sig, 2), sig)], k * H)
        ev.append(st.velocity[0] - 0.15)
        ep.append(st.position[0] - truth((n - 1) * H)[0])
        st_h = f.push([], (n - 1) * H + horizon)
        ep_h.append(st_h.position[0] - truth((n - 1) * H + horizon)[0])
    ev, ep, ep_h = map(np.asarray, (ev, ep, ep_h))
    assert np.std(ev) == pytest.approx(analytic_sv, rel=0.15)
    assert np.sqrt(st.covariance[3, 3]) == pytest.approx(np.std(ev), rel=0.20)
    assert np.sqrt(st.covariance[0, 0]) == pytest.approx(np.std(ep), rel=0.20)
    # Propagated 0.21 s ahead (cross terms kept) still matches the empirical spread.
    assert np.sqrt(st_h.covariance[0, 0]) == pytest.approx(np.std(ep_h), rel=0.20)
    assert st_h.covariance[0, 0] > st.covariance[0, 0]


def _blackout_run(kalman: bool = False, seed: int = 7):
    rng = np.random.default_rng(seed)
    f = CVFit(kalman_compare=kalman)
    log = []
    for k in range(60):
        t = k * H
        ms = []
        if k < 40:  # hand over the static camera for the last 20 frames (0.667 s)
            ms.append(M(t, truth(t) + rng.normal(0, 0.004, 2), 0.004, "static"))
        st = f.push(ms, t)
        log.append((t, st, f.coast_duration_s, f.diag()))
    return f, log


def test_static_blackout_without_wrist_coasts_and_goes_invalid():
    f, log = _blackout_run()
    coasts = [c for _, _, c, _ in log[40:]]
    assert coasts[-1] == pytest.approx(20 * H)  # 0.667 s blind at close
    for t, st, coast, _ in log[40:]:
        assert st.valid == (coast <= 0.30 + 1e-12)
    var = [st.covariance[0, 0] for _, st, _, _ in log[39:]]
    assert np.all(np.diff(var) > 0)  # position doubt grows with the coast
    assert log[-1][3]["sigma_pos_mm"] > 2 * log[39][3]["sigma_pos_mm"]


def test_kalman_compare_runs_on_same_points_without_touching_cv_output():
    f0, log0 = _blackout_run(kalman=False, seed=11)
    f1, log1 = _blackout_run(kalman=True, seed=11)
    for (_, a, _, _), (_, b, _, _) in zip(log0, log1):
        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(a.covariance, b.covariance)
    ks = f1.kalman_state()
    assert ks is not None and ks.timestamp == pytest.approx(59 * H)
    assert not ks.valid  # 0.667 s > Kalman max_coast_s 0.5 (the measured failure)
    assert "kf_x" in log1[-1][3] and "kf_x" not in log0[-1][3]


def _steady(f, n=20, sig=0.004, src="static", rng=None):
    rng = rng or np.random.default_rng(0)
    for k in range(n):
        f.push([M(k * H, truth(k * H) + rng.normal(0, sig, 2), sig, src)], k * H)


def test_single_jump_rejected_and_logged():
    f = CVFit()
    _steady(f)
    t = 20 * H
    st = f.push([M(t, truth(t) + [0.05, 0.0], 0.004)], t)
    assert f.last_d2 > CHI2_2DOF_99 and f.last_gated
    assert f.diag()["last_d2"] == pytest.approx(f.last_d2)
    assert np.linalg.norm(st.position[:2] - truth(t)) < 0.004
    assert f.n_rejected == 1 and f.n_reinit == 0 and f.last_flags & FIT_FLAGS["reject"]
    st = f.push([M(t + H, truth(t + H), 0.004)], t + H)  # good point accepted again
    assert f.last_d2 < CHI2_2DOF_99 and not f.last_gated


def test_genuine_jump_reinitialises_after_reinit_after_frames():
    f = CVFit(reinit_after=8)
    _steady(f)
    off = np.array([0.05, 0.0])
    for j in range(7):
        t = (20 + j) * H
        f.push([M(t, truth(t) + off, 0.004)], t)
        assert f.n_reinit == 0
    t = 27 * H
    f.push([M(t, truth(t) + off, 0.004)], t)
    assert f.n_reinit == 1 and len(f) == 1 and f.diag()["n_reinit"] == 1.0
    for j in range(1, 12):
        t = (27 + j) * H
        st = f.push([M(t, truth(t) + off, 0.004)], t)
    assert st.valid and np.linalg.norm(st.position[:2] - (truth(t) + off)) < 0.004


def _cams():
    mount = WristMount()
    ee_q = np.array([0.0, 1.0, 0.0, 0.0])  # TCP pointing down
    pos, q = wrist_cam_pose_world(np.array([0.5, 0.0, 0.25]), ee_q, mount)
    yield pos, quat_wxyz_to_rotmat(q), mount, (240.0, 326.0)
    # Oblique "static" camera: 1.0 m up, pitched ~55° down, looking +x.
    pitch = np.deg2rad(55.0)
    fwd = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    x_c = np.array([0.0, -1.0, 0.0])  # image right
    z_c = -fwd  # OpenGL: camera looks along −Z
    R = np.column_stack([x_c, np.cross(z_c, x_c), z_c])
    yield np.array([-0.2, 0.1, 1.0]), R, mount, (300.0, 200.0)


@pytest.mark.parametrize("cam", list(_cams()))
def test_pixel_jacobian_plane_matches_finite_difference_and_reprojects(cam):
    pos, R, mt, uv = cam
    z0 = 0.03
    J, g, xy = pixel_jacobian_plane(pos, R, mt.fx, mt.fy, uv, z0, cx=mt.cx, cy=mt.cy)
    lift = lambda uv_, z_: lift_plane(pos, R, mt.fx, mt.fy, mt.cx, mt.cy, uv_, z_)
    np.testing.assert_allclose(xy, lift(uv, z0), atol=1e-12)
    e = 1e-3
    Jn = np.column_stack(
        [(lift(np.add(uv, d), z0) - lift(np.subtract(uv, d), z0)) / (2 * e) for d in ([e, 0], [0, e])]
    )
    gn = (lift(uv, z0 + e) - lift(uv, z0 - e)) / (2 * e)
    np.testing.assert_allclose(J, Jn, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(g, gn, rtol=1e-6, atol=1e-12)
    # Same convention as interfaces/wrist_cam.project_points (OpenGL R_wc, OpenCV pixels).
    q = _rot_to_quat(R)
    back, _ = project_points(np.r_[xy, z0], (pos, q), mt)
    np.testing.assert_allclose(back[0], uv, atol=1e-6)


def _rot_to_quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-3:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    x = np.sqrt(max(1e-12, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    return np.array([(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)])


def test_nadir_wrist_jacobian_is_range_over_f_and_plane_term_small():
    pos, R, mt, _ = next(_cams())
    J, g, _ = pixel_jacobian_plane(pos, R, mt.fx, mt.fy, (mt.cx, mt.cy), 0.0, cx=mt.cx, cy=mt.cy)
    rng_m = pos[2]
    np.testing.assert_allclose(np.abs(np.linalg.svd(J)[1]), rng_m / mt.fx, rtol=1e-9)
    assert np.linalg.norm(g) < 1e-9  # optical axis vertical: plane error does not move XY


def test_measurement_cov_terms_add_up():
    J = np.array([[0.0015, 0.0002], [-0.0001, 0.0011]])
    v = np.array([0.2, 0.0])
    g = np.array([0.5, 0.3])
    kw = dict(
        J_uv=J, pixel_sigma_px=2.0, calib_sigma_m=0.002, robot_pose_sigma_m=0.001,
        timing_sigma_s=0.005, v_hat=v, plane_sigma_z_m=0.004, g_z=g,
    )  # fmt: skip
    total, terms = measurement_cov(**kw, return_terms=True)
    np.testing.assert_allclose(total, sum(terms.values()), atol=1e-18)
    assert set(terms) == {"pixel", "calib", "robot", "timing", "plane"}
    np.testing.assert_allclose(terms["pixel"], 4.0 * J @ J.T, atol=1e-18)
    np.testing.assert_allclose(terms["calib"] + terms["robot"], np.eye(2) * (0.002**2 + 0.001**2), atol=1e-18)
    # Timing: σ_t·|v| along v̂, zero across it.
    assert terms["timing"][0, 0] == pytest.approx((0.005 * 0.2) ** 2) and terms["timing"][1, 1] == 0.0
    np.testing.assert_allclose(terms["plane"], 0.004**2 * np.outer(g, g), atol=1e-18)
    # Confidence inflates the pixel variance by 1/max(conf, 0.05)².
    _, t_half = measurement_cov(**{**kw, "confidence": 0.5}, return_terms=True)
    _, t_zero = measurement_cov(**{**kw, "confidence": 0.0}, return_terms=True)
    np.testing.assert_allclose(t_half["pixel"], 4.0 * terms["pixel"])
    np.testing.assert_allclose(t_zero["pixel"], 400.0 * terms["pixel"])
    np.testing.assert_allclose(t_half["calib"], terms["calib"])


def test_reset_and_empty_frames():
    f = CVFit()
    assert f.push([], 0.0) is None and f.diag()["valid"] == 0.0
    f.push([M(0.0, [0.1, 0.2], 0.004)], 0.0)
    assert f.state is not None and f.state.covariance[3, 3] == pytest.approx(0.09)
    f.push([M(H, [np.nan, 0.2], 0.004)], H)  # non-finite measurement ignored
    assert len(f) == 1
    f.reset(plane_z=0.05)
    assert len(f) == 0 and f.state is None and f.plane_z == 0.05


def test_gated_outlier_never_reaches_the_kalman_comparison_filter():
    def run(with_outlier: bool):
        f = CVFit(kalman_compare=True)
        _steady(f, rng=np.random.default_rng(3))
        t = 20 * H
        meas = [M(t, truth(t) + [0.08, 0.0], 0.004)] if with_outlier else []
        f.push(meas, t)
        assert not with_outlier or f.last_gated
        return f.kalman_state()

    a, b = run(False), run(True)
    np.testing.assert_allclose(b.position, a.position, atol=1e-12)
    np.testing.assert_allclose(b.velocity, a.velocity, atol=1e-12)


def test_kalman_comparison_restarts_on_window_reinit():
    f = CVFit(kalman_compare=True, reinit_after=3)
    _steady(f)
    off = np.array([0.10, 0.0])
    for j in range(3):
        t = (20 + j) * H
        f.push([M(t, truth(t) + off, 0.004)], t)
    assert f.n_reinit == 1 and f.last_flags & FIT_FLAGS["reinit"]
    ks = f.kalman_state()
    np.testing.assert_allclose(ks.position[:2], truth(22 * H) + off, atol=1e-9)  # restarted at the jump


def test_nonfinite_measurement_counted_and_flagged():
    f = CVFit()
    f.push([M(0.0, [0.5, 0.0], 0.004), M(0.0, [np.nan, 0.0], 0.004)], 0.0)
    assert f.n_nonfinite == 1 and f.last_flags & FIT_FLAGS["nonfinite"]
    assert f.last_n_offered == 1 and len(f) == 1
    d = f.diag()
    assert d["n_nonfinite"] == 1.0 and d["flags"] == float(f.last_flags)
    f.push([], H)
    assert f.last_flags & FIT_FLAGS["coast"] and f.last_flags & FIT_FLAGS["invalid"]


def test_duplicate_or_older_capture_is_dropped_not_double_counted():
    """One camera, one point per capture: a repeated / older capture time adds no information."""
    f = CVFit()
    _steady(f, n=12)
    n0, st0 = len(f), f.state
    t_new = 11 * H
    f.push([M(t_new, truth(t_new), 0.004)], t_new)  # same capture as the newest window point
    assert len(f) == n0 and f.n_stale == 1 and f.last_flags & FIT_FLAGS["stale"]
    f.push([M(5 * H, truth(5 * H), 0.004)], 12 * H)  # out of order
    assert len(f) == n0 and f.n_stale == 2
    np.testing.assert_allclose(f.state.velocity, st0.velocity, atol=1e-12)
    assert f.n_reinit == 0  # stale points never count toward a re-init


def test_last_point_time_and_window_bookkeeping():
    f = CVFit(min_frames=3, max_frames=4)
    assert np.isnan(f.last_point_t)
    for k in range(6):
        f.push([M(k * H, truth(k * H), 0.004)], k * H)
    assert len(f) == 4 and f.last_point_t == pytest.approx(5 * H) and f.n_accepted == 6
