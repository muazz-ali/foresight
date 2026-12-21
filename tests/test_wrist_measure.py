"""Isaac/cv2-free checks for perception/wrist_measure.py (wrist geometry, finger mask,
identity, numpy tracker, static→wrist handoff through the static blackout). Fixed mount (no tilt)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from interfaces.state import ObjectState
from interfaces.wrist_cam import WristMount, pinch_uv, project_points, wrist_cam_pose_world
from perception.cv_fit import CVFit, Measurement
from perception.wrist_measure import (
    ACQUIRE,
    FAR,
    FINGER_BOX_TCP_M,
    LOST,
    TRACK,
    HandoffParams,
    NumpyColourTracker,
    WristHandoff,
    WristNoise,
    _finger_mask_from_pose,
    box_visible_fraction,
    correct_truncated_centroid,
    finger_mask,
    hist_similarity,
    hue_hist,
    lift_wrist,
    predict_in_wrist,
    rel_offset,
    rgb_to_hsv,
    scale_px,
    wrist_meas_cov,
)

H = 1.0 / 30.0
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # TCP pointing down (robot.init_pose)
RED, GREEN, GREY = (200, 40, 40), (40, 170, 60), (128, 128, 128)


def mount() -> WristMount:
    return WristMount()


def yawed_down(yaw):
    """Down quat followed by a yaw about world z."""
    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = DOWN
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


# ----------------------------------------------------------------------------- geometry
@pytest.mark.parametrize("dxy", [(0.0, 0.0), (0.02, -0.015), (-0.03, 0.01)])
def test_projection_lift_round_trip(dxy):
    m = mount()
    ee = np.array([0.5, 0.05, 0.14])
    q = yawed_down(0.4)
    p = np.array([0.5 + dxy[0], 0.05 + dxy[1], 0.03])
    uv, d, margin = predict_in_wrist(p, ee, q, m)
    assert d > 0 and margin > 0
    np.testing.assert_allclose(lift_wrist(uv, p[2], ee, q, m), p[:2], atol=1e-10)
    assert scale_px(0.02, d, m) == pytest.approx(m.fx * 0.02 / d)
    # rel_offset = object − TCP when the pose is right (plane and depth versions).
    np.testing.assert_allclose(rel_offset(uv, p[2], ee, q, m), p[:2] - ee[:2], atol=1e-10)
    np.testing.assert_allclose(rel_offset(uv, 0.0, ee, q, m, depth_m=d), p[:2] - ee[:2], atol=1e-10)


def test_behind_camera_prediction():
    m = mount()
    uv, d, margin = predict_in_wrist(np.array([0.5, 0, 0.5]), np.array([0.5, 0, 0.1]), DOWN, m)
    assert d < 0 and np.all(np.isnan(uv)) and margin == -np.inf


def test_rel_offset_cancels_robot_translation_error_lift_does_not():
    """Image from the TRUE pose; robot reports ee_pos + δ (camera pose and TCP both shift).

    XY δ (5 mm): lift moves by δ, rel_offset unchanged (plane version).
    3-D δ (5 mm incl. z): only the depth version is unchanged; the plane version
    leaks δz · ray slope (documented)."""
    m = mount()
    ee_true = np.array([0.45, -0.1, 0.13])
    q = yawed_down(-0.7)
    p = np.array([0.46, -0.085, 0.025])
    uv, d, _ = predict_in_wrist(p, ee_true, q, m)
    rel_true = p[:2] - ee_true[:2]
    delta = np.array([0.003, -0.004, 0.0])  # |δ| = 5 mm
    ee_rep = ee_true + delta
    np.testing.assert_allclose(lift_wrist(uv, p[2], ee_rep, q, m) - p[:2], delta[:2], atol=1e-10)
    np.testing.assert_allclose(rel_offset(uv, p[2], ee_rep, q, m), rel_true, atol=1e-10)
    delta3 = np.array([0.003, 0.0, -0.004])
    ee_rep3 = ee_true + delta3
    np.testing.assert_allclose(rel_offset(uv, p[2], ee_rep3, q, m, depth_m=d), rel_true, atol=1e-10)
    leak = np.linalg.norm(rel_offset(uv, p[2], ee_rep3, q, m) - rel_true)
    assert 0 < leak < 0.004  # δz · slope, slope < 1 here
    assert np.linalg.norm(lift_wrist(uv, p[2], ee_rep3, q, m) - p[:2]) > 0.002


def test_wrist_meas_cov_nadir_pixel_term_and_growth_with_depth():
    m = mount()
    q = DOWN
    out = []
    for h in (0.10, 0.20, 0.30):
        ee = np.array([0.5, 0.0, h])
        cam = wrist_cam_pose_world(ee, q, m)[0]
        depth = cam[2] - 0.02
        tot, terms = wrist_meas_cov((m.cx, m.cy), 0.02, ee, q, m, pix_sigma=1.5, return_terms=True)
        np.testing.assert_allclose(terms["pixel"], np.eye(2) * (depth / m.fx * 1.5) ** 2, rtol=1e-9, atol=1e-20)
        np.testing.assert_allclose(terms["plane"], 0.0, atol=1e-20)  # optical axis vertical
        out.append(np.trace(terms["pixel"]))
        assert np.all(np.linalg.eigvalsh(tot) > 0)
    assert out[0] < out[1] < out[2]
    # Confidence inflates only the pixel term; pose 0 removes the robot term.
    _, t_lo = wrist_meas_cov((m.cx, m.cy), 0.02, ee, q, m, conf=0.5, pose_sigma=0.0, return_terms=True)
    np.testing.assert_allclose(t_lo["pixel"], 4 * terms["pixel"], rtol=1e-9)
    assert np.all(t_lo["robot"] == 0)


# ----------------------------------------------------------------------------- finger mask
def test_finger_box_copy_matches_estimator_source():
    src = (Path(__file__).resolve().parents[1] / "perception" / "estimator.py").read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "HAND_BOXES_M" for t in node.targets):
            hand_box = ast.literal_eval(node.value)[0]
            # Decoupled +X bound trimmed to match rendered Franka fingers; Y/Z and -X match estimator.
            assert hand_box[0][0] == FINGER_BOX_TCP_M[0][0]
            assert 0.0 < FINGER_BOX_TCP_M[0][1] <= hand_box[0][1]
            assert hand_box[1:] == FINGER_BOX_TCP_M[1:]
            return
    pytest.fail("HAND_BOXES_M not found in estimator.py")


def test_finger_mask_constant_across_poses_and_brackets_pinch():
    m = mount()
    fm = finger_mask(m)
    assert fm.shape == (m.height, m.width) and fm.any()
    assert finger_mask(m) is fm  # cached
    rng = np.random.default_rng(0)
    for _ in range(4):
        qq = rng.normal(size=4)
        np.testing.assert_array_equal(_finger_mask_from_pose(m, None, rng.uniform(-1, 1, 3), qq / np.linalg.norm(qq)), fm)
    pu, pv = pinch_uv(m)
    row = round(min(pv, m.height - 1))
    assert not fm[row, round(pu)]  # pinch is in the open gap
    cols = np.nonzero(fm[row])[0]
    left, right = cols[cols < pu], cols[cols > pu]
    assert len(left) and len(right)  # one finger blob on each side of the pinch point
    # Gap ≈ the 8 cm pad gap at the pinch depth (finger box inner face, |y| = 0.04).
    gap_px = right.min() - left.max()
    assert 0.6 * m.fx * 0.08 / 0.1034 < gap_px < 1.4 * m.fx * 0.08 / 0.1034
    # Found: fingers occupy rows 247..359 only (bottom 31%), columns either side of
    # u = 240 ± ~80 px; the top 2/3 of the image is free.
    rows = np.nonzero(fm.any(axis=1))[0]
    assert rows.min() > 0.6 * m.height and rows.max() == m.height - 1
    # Closing the gripper moves the fingers in toward the pinch column.
    shut = finger_mask(m, gripper_width=0.02)
    cs = np.nonzero(shut[row])[0]
    assert cs[cs < pu].max() > left.max() and cs[cs > pu].min() < right.min()


def test_box_visible_fraction():
    mask = np.zeros((100, 100), bool)
    assert box_visible_fraction([50, 50, 10, 10], mask) == pytest.approx(1.0)
    mask[:, :50] = True
    assert box_visible_fraction([50, 50, 10, 10], mask) == pytest.approx(11 / 21)
    assert box_visible_fraction([95, 50, 10, 10], np.zeros((100, 100), bool)) == pytest.approx(15 / 21)
    assert np.isnan(box_visible_fraction([np.nan, 1, 1, 1], mask))
    # A lost-track box must not allocate a giant grid.
    # (exact value: 100² visible pixels / (2e5 + 1)² box pixels ≈ 2.5e-7)
    assert box_visible_fraction([0.0, 0.0, 1.0e5, 1.0e5], np.zeros((100, 100), bool)) == pytest.approx(
        1e4 / (2e5 + 1) ** 2)


def test_truncated_centroid_correction():
    shape = (120, 160)
    mask = np.zeros(shape, bool)
    mask[:, 100:] = True
    c_true, r = np.array([90.3, 60.7]), 20.0
    vv, uu = np.mgrid[: shape[0], : shape[1]]
    vis = ((uu - c_true[0]) ** 2 + (vv - c_true[1]) ** 2 <= r * r) & ~mask
    obs = np.array([uu[vis].mean(), vv[vis].mean()])
    assert np.linalg.norm(obs - c_true) > 3  # raw centroid biased (3.8 px)
    np.testing.assert_allclose(correct_truncated_centroid(obs, r, mask, shape), c_true, atol=0.3)
    full = np.array([50.0, 60.0])
    np.testing.assert_allclose(correct_truncated_centroid(full, r, mask, shape), full)


# ----------------------------------------------------------------------------- identity
def test_rgb_to_hsv_and_hist():
    hsv = rgb_to_hsv(np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0]]], np.uint8))
    np.testing.assert_allclose(hsv[0, :, 0], [0, 1 / 3, 2 / 3, 0, 0], atol=1e-12)
    np.testing.assert_allclose(hsv[0, :, 1], [1, 1, 1, 0, 0])
    np.testing.assert_allclose(hsv[0, :, 2], [1, 1, 1, 1, 0])
    red = rgb_to_hsv(np.full((10, 10, 3), RED, np.uint8))
    red2 = rgb_to_hsv(np.full((10, 10, 3), (150, 30, 35), np.uint8))  # darker, same hue
    green = rgb_to_hsv(np.full((10, 10, 3), GREEN, np.uint8))
    assert hist_similarity(hue_hist(red), hue_hist(red2)) > 0.9
    assert hist_similarity(hue_hist(red), hue_hist(green)) < 0.1
    assert hue_hist(red, np.zeros((10, 10), bool)) is None


# ----------------------------------------------------------------------------- synthetic world
def render(m, ee, q, objs, gripper_width=None):
    """Grey wrist image, disks (far first) at projected centres with r = fx·r/d, fingers dark."""
    img = np.full((m.height, m.width, 3), GREY, np.uint8)
    pose = wrist_cam_pose_world(ee, q, m)
    vv, uu = np.mgrid[: m.height, : m.width]
    proj = []
    for p, r, col in objs:
        uv, d = project_points(np.asarray(p, float), pose, m)
        if d[0] > m.near_m and np.all(np.isfinite(uv[0])):
            proj.append((d[0], uv[0], m.fx * r / d[0], col))
    for _, uv, rp, col in sorted(proj, key=lambda x: -x[0]):
        img[(uu - uv[0]) ** 2 + (vv - uv[1]) ** 2 <= rp * rp] = col
    img[finger_mask(m, gripper_width)] = (30, 30, 30)
    return img


def static_seed_image(col=RED):
    img = np.full((200, 200, 3), (150, 120, 90), np.uint8)  # wooden table
    vv, uu = np.mgrid[:200, :200]
    img[(uu - 100) ** 2 + (vv - 100) ** 2 <= 12**2] = col
    return img, np.array([100.0, 100.0, 12.0, 12.0])


R_OBJ = 0.02
PLANE_Z = 0.02  # object centre height (on a z = 0 table)


def run_approach(*, n_hover=15, v_desc=0.15, lag_s=0.05, n_static_off=20, distractor=True, seed=0):
    """Object slides +y at 0.2 m/s; TCP follows its XY with ``lag_s`` lag and descends from
    0.30 m above the object centre to the centre height. Static points (σ 1 mm) every frame
    except the last ``n_static_off`` (hand-gated) feed a static-only CV fit; the wrist is
    pointed by that fit (which only propagates during the blackout = the handoff's frozen
    forecast). Wrist points are NEVER pushed into the fit. Returns per-frame records."""
    rng = np.random.default_rng(seed)
    m = mount()
    v_obj = np.array([0.0, 0.2])
    obj = lambda t: np.r_[np.array([0.5, -0.25]) + v_obj * t, PLANE_Z]
    dist_p = np.array([0.56, -0.25 + 0.2 * (n_hover + 0.20 / v_desc / H) * H, PLANE_Z])  # beside the path
    n_desc = round(0.30 / v_desc / H)
    N = n_hover + n_desc + 1
    ho = WristHandoff(m, NumpyColourTracker(), noise=WristNoise(centroid_dz_m=0.0))
    ho.seed_identity(*static_seed_image())
    fit = CVFit()
    rec = []
    for k in range(N):
        t = k * H
        p = obj(t)
        tcp = np.r_[obj(t - lag_s)[:2], PLANE_Z + 0.30 - v_desc * H * max(0, k - n_hover)]
        tcp[2] = max(tcp[2], PLANE_Z)
        objs = [(p, R_OBJ, RED)] + ([(dist_p, R_OBJ, GREEN)] if distractor else [])
        rgb = render(m, tcp, DOWN, objs)
        static_on = k < N - n_static_off
        res = ho.step(t=t, rgb=rgb, state=fit.state, ee_pos=tcp, ee_quat_wxyz=DOWN, plane_z=PLANE_Z,
                      radius_m=R_OBJ, static_ok=static_on, static_hand_gated=not static_on)
        meas = []
        if static_on:
            meas.append(Measurement(t, p[:2] + rng.normal(0, 0.001, 2), np.eye(2) * 0.0015**2, "static"))
        st = fit.push(meas, t)  # static only
        rec.append({"k": k, "t": t, "p": p, "tcp": tcp, "gap": float(np.linalg.norm(p - tcp)), "res": res,
                    "static_on": static_on, "coast": fit.coast_duration_s, "state": st, "dist": dist_p})
    return rec


def test_handoff_synthetic_approach_tracks_through_static_blackout():
    rec = run_approach()
    states = [r["res"].state for r in rec]
    # Order FAR → ACQUIRE → TRACK, TRACK reached while the gap is still > 0.10 m.
    i_acq, i_trk = states.index(ACQUIRE), states.index(TRACK)
    assert states[0] == FAR and set(states[:i_acq]) == {FAR} and set(states[i_acq:i_trk]) == {ACQUIRE}
    assert i_trk == i_acq + 1  # confirm_frames = 2
    assert rec[i_trk]["gap"] > 0.10
    assert rec[i_trk]["res"].reason.startswith("init(")
    meas = [(r, r["res"].measurement) for r in rec if r["res"].measurement is not None]
    assert len(meas) >= 20
    err = [np.linalg.norm(mm.xy - r["p"][:2]) for r, mm in meas]
    rel_err = [np.linalg.norm(mm.rel_xy - (r["p"][:2] - r["tcp"][:2])) for r, mm in meas]
    d_dist = [np.linalg.norm(mm.xy - r["dist"][:2]) for r, mm in meas]
    assert max(err) < 0.001, f"lifted error max {max(err) * 1e3:.2f} mm"
    assert max(rel_err) < 0.001
    assert min(d_dist) > 0.03  # never the green distractor
    # Static off for the last 20 frames: the static fit only coasts (blind 0.667 s), while the
    # wrist keeps giving a fresh, accurate object − TCP offset every frame.
    blackout = [r for r in rec if not r["static_on"]]
    assert len(blackout) == 20 and all(r["res"].state == TRACK for r in blackout)
    assert all(r["res"].measurement is not None for r in blackout)
    assert rec[-1]["coast"] == pytest.approx(20 * H)  # the fit never saw a wrist point
    final = rec[-1]
    assert np.linalg.norm(final["res"].measurement.rel_xy - (final["p"][:2] - final["tcp"][:2])) < 0.001


def test_identity_rejects_wrong_object_under_the_prediction():
    """Prediction lands on the green distractor (bad seed): tracker would lock on it,
    the static-seeded hue identity refuses the init; no measurement ever."""
    m = mount()
    tcp = np.array([0.5, 0.0, PLANE_Z + 0.15])
    target, other = np.array([0.5, 0.0, PLANE_Z]), np.array([0.56, 0.0, PLANE_Z])
    rgb = render(m, tcp, DOWN, [(target, R_OBJ, RED), (other, R_OBJ, GREEN)])
    ho = WristHandoff(m, NumpyColourTracker(), params=HandoffParams(confirm_frames=1), noise=WristNoise(centroid_dz_m=0.0))
    ho.seed_identity(*static_seed_image(RED))
    wrong = ObjectState(other, np.zeros(3), np.eye(6) * 1e-6, 0.0, True)
    for k in range(5):
        res = ho.step(t=k * H, rgb=rgb, state=wrong, ee_pos=tcp, ee_quat_wxyz=DOWN, plane_z=PLANE_Z, radius_m=R_OBJ)
        assert res.state == ACQUIRE and res.measurement is None and res.reason == "identity"
        assert res.id_score < 0.5
    # Same scene, right prediction → TRACK with a measurement on the red target.
    right = ObjectState(target, np.zeros(3), np.eye(6) * 1e-6, 0.0, True)
    res = ho.step(t=1.0, rgb=rgb, state=right, ee_pos=tcp, ee_quat_wxyz=DOWN, plane_z=PLANE_Z, radius_m=R_OBJ)
    assert res.state == TRACK and np.linalg.norm(res.measurement.xy - target[:2]) < 0.001


def test_no_identity_ref_never_initialises():
    m = mount()
    tcp = np.array([0.5, 0.0, PLANE_Z + 0.15])
    target = np.array([0.5, 0.0, PLANE_Z])
    rgb = render(m, tcp, DOWN, [(target, R_OBJ, RED)])
    ho = WristHandoff(m)
    st = ObjectState(target, np.zeros(3), np.eye(6) * 1e-6, 0.0, True)
    res = ho.step(t=0.0, rgb=rgb, state=st, ee_pos=tcp, ee_quat_wxyz=DOWN, plane_z=PLANE_Z, radius_m=R_OBJ)
    assert res.state == ACQUIRE and res.reason == "no_identity_ref"


def test_far_when_gap_large_and_static_fine_then_static_gate_triggers():
    m = mount()
    target = np.array([0.5, 0.0, PLANE_Z])
    tcp = np.array([0.5, 0.0, PLANE_Z + 0.22])  # gap 0.22 > 0.20, depth inside d_max
    rgb = render(m, tcp, DOWN, [(target, R_OBJ, RED)])
    st = ObjectState(target, np.zeros(3), np.eye(6) * 1e-6, 0.0, True)
    ho = WristHandoff(m, params=HandoffParams(confirm_frames=1))
    ho.seed_identity(*static_seed_image())
    kw = {"rgb": rgb, "state": st, "ee_pos": tcp, "ee_quat_wxyz": DOWN, "plane_z": PLANE_Z, "radius_m": R_OBJ}
    res = ho.step(t=0.0, static_ok=True, **kw)
    assert res.state == FAR and res.reason == "far" and res.measurement is None
    res = ho.step(t=H, static_ok=False, static_hand_gated=True, **kw)
    assert res.state == TRACK and res.reason == "init(static_hand_gated)"


def test_lost_when_object_leaves_image_then_reacquire():
    m = mount()
    tcp = np.array([0.5, 0.0, PLANE_Z + 0.12])
    ho = WristHandoff(m, params=HandoffParams(lost_after=3, confirm_frames=1), noise=WristNoise(centroid_dz_m=0.0))
    ho.seed_identity(*static_seed_image())
    v = np.array([0.0, 0.6, 0.0])
    p0 = np.array([0.5, 0.0, PLANE_Z])
    states, meas, reasons = [], [], []
    for k in range(30):
        t = k * H
        p = p0 + v * H * (k if k < 15 else 30 - k)  # out of the image and back
        st = ObjectState(p, v if k < 15 else -v, np.eye(6) * 1e-6, t, True)
        rgb = render(m, tcp, DOWN, [(p, R_OBJ, RED)])
        res = ho.step(t=t, rgb=rgb, state=st, ee_pos=tcp, ee_quat_wxyz=DOWN, plane_z=PLANE_Z, radius_m=R_OBJ)
        states.append(res.state)
        meas.append(res.measurement)
        reasons.append(res.reason)
        if res.measurement is not None:
            assert np.linalg.norm(res.measurement.xy - p[:2]) < 0.001
    assert states[0] == TRACK
    i_lost = states.index(LOST)
    assert reasons[i_lost] == "left_image" and meas[i_lost] is None
    assert all(meas[i] is None for i, s in enumerate(states) if s == LOST)
    i_back = next(i for i in range(i_lost, 30) if states[i] == TRACK)
    assert i_back > i_lost and reasons[i_back].startswith("init(")
    assert ho.n_lost >= 1 and ho.n_init >= 2


def test_lost_after_consecutive_misses_when_object_vanishes():
    m = mount()
    tcp = np.array([0.5, 0.0, PLANE_Z + 0.12])
    p = np.array([0.5, 0.0, PLANE_Z])
    st = ObjectState(p, np.zeros(3), np.eye(6) * 1e-6, 0.0, True)
    ho = WristHandoff(m, params=HandoffParams(lost_after=4, confirm_frames=1))
    ho.seed_identity(*static_seed_image())
    kw = {"state": st, "ee_pos": tcp, "ee_quat_wxyz": DOWN, "plane_z": PLANE_Z, "radius_m": R_OBJ}
    assert ho.step(t=0.0, rgb=render(m, tcp, DOWN, [(p, R_OBJ, RED)]), **kw).state == TRACK
    empty = render(m, tcp, DOWN, [])
    out = [ho.step(t=(k + 1) * H, rgb=empty, **kw) for k in range(4)]
    assert [r.state for r in out] == [TRACK, TRACK, TRACK, LOST]
    assert all(r.measurement is None and r.reason == "no_blob" for r in out)
    # Conditions still hold → next frame tries ACQUIRE again (object back → TRACK).
    r = ho.step(t=6 * H, rgb=render(m, tcp, DOWN, [(p, R_OBJ, RED)]), **kw)
    assert r.state == TRACK


def test_numpy_tracker_ignores_masked_pixels_and_scores_area():
    shape = (100, 120)
    img = np.full(shape + (3,), GREY, np.uint8)
    vv, uu = np.mgrid[: shape[0], : shape[1]]
    img[(uu - 60) ** 2 + (vv - 50) ** 2 <= 10**2] = RED
    mask = np.zeros(shape, bool)
    tr = NumpyColourTracker()
    assert tr.start(img, np.array([61.0, 49.0]), 10.0, mask)
    uv, score = tr.track(img, np.array([64.0, 52.0]), 10.0, mask)
    np.testing.assert_allclose(uv, [60, 50], atol=0.05)
    assert score > 0.9
    # Paint red under the mask: never counted.
    img2 = img.copy()
    img2[:, 80:] = RED
    mask[:, 80:] = True
    uv2, _ = tr.track(img2, np.array([64.0, 52.0]), 10.0, mask)
    np.testing.assert_allclose(uv2, [60, 50], atol=0.05)
    # Nothing red in reach → None.
    assert tr.track(np.full(shape + (3,), GREY, np.uint8), np.array([60.0, 50.0]), 10.0, None) is None


def test_core_imports_without_cv2_and_blob_tracker_is_lazy():
    import importlib.util
    import sys

    assert "perception.track" not in sys.modules or importlib.util.find_spec("cv2") is not None
    if importlib.util.find_spec("cv2") is None:
        from perception.wrist_measure import WristBlobTracker

        with pytest.raises(ModuleNotFoundError):
            WristBlobTracker()


def test_visible_fraction_exact_and_bounded_memory():
    """Clipped counting equals the old full-grid definition and never allocates the box."""
    import tracemalloc

    from perception.wrist_measure import box_visible_fraction

    rng = np.random.default_rng(0)
    mask = rng.random((60, 80)) < 0.3
    for box in ([40, 30, 10, 8], [5, 5, 12, 9], [78, 58, 6, 6], [-20, 30, 5, 5], [40, 30, 100, 90]):
        u0, u1 = int(np.ceil(box[0] - box[2])), int(np.floor(box[0] + box[2]))
        v0, v1 = int(np.ceil(box[1] - box[3])), int(np.floor(box[1] + box[3]))
        vv, uu = np.mgrid[v0 : v1 + 1, u0 : u1 + 1]
        inimg = (uu >= 0) & (uu < 80) & (vv >= 0) & (vv < 60)
        vis = inimg.copy()
        vis[inimg] &= ~mask[vv[inimg], uu[inimg]]
        assert box_visible_fraction(box, mask) == pytest.approx(float(vis.mean()))
    tracemalloc.start()
    f = box_visible_fraction([0.0, 0.0, 1.4e5, 1.4e5], mask)  # the scout's exploded box
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert 0.0 < f < 1e-5 and peak < 5e6


def test_size_explodes_near_camera_plane_is_rejected():
    """Depth below the near plane → no size (r_px NaN), never a giant box."""
    from interfaces.wrist_cam import WristMount
    from perception.wrist_measure import scale_px

    m = WristMount()
    assert scale_px(0.03, 1e-4, m) > 5e4  # the raw formula does explode ...
    assert 1e-4 < m.near_m  # ... which is why step() only sizes centres beyond near_m


# ----------------------------------------------------------------------------- 2026-12-20 review fixes
EE0 = np.array([0.5, 0.0, 0.30])


def _measure(ho, score=1.0, uv=(240.0, 180.0), r_px=20.0, mask=None):
    m = ho.mount
    mask = finger_mask(m, 0.08) if mask is None else mask
    return ho._measure(0.0, np.asarray(uv, float), r_px, mask, PLANE_Z, EE0, DOWN, score, np.zeros(2))


def test_low_confidence_wrist_point_is_dropped():
    ho = WristHandoff(mount(), NumpyColourTracker())
    assert ho.p.min_conf == pytest.approx(0.3)
    m, _, vis, reason = _measure(ho, score=0.25)
    assert vis == pytest.approx(1.0) and m is None and reason == "low_conf"
    m, _, _, reason = _measure(ho, score=0.35)
    assert m is not None and reason == "ok" and m.confidence == pytest.approx(0.35)
    ho2 = WristHandoff(mount(), NumpyColourTracker(), params=HandoffParams(min_conf=0.0))
    assert _measure(ho2, score=0.25)[0] is not None


def test_gate_r_k_default_is_half_a_radius():
    ho = WristHandoff(mount(), NumpyColourTracker())
    st = ObjectState(np.r_[0.5, 0.0, PLANE_Z], np.zeros(3), np.zeros((6, 6)), 0.0, True)
    assert HandoffParams().gate_r_k == pytest.approx(0.5)
    assert ho._gate_px(40.0, 0.28, st) == pytest.approx(20.0)  # max(12, 0.5·40) + 0 σ term
    old = WristHandoff(mount(), NumpyColourTracker(), params=HandoffParams(gate_r_k=1.0))
    assert old._gate_px(40.0, 0.28, st) == pytest.approx(40.0)


def test_blob_tracker_score_normalised_by_visible_disk():
    """Half the disk under the finger mask, blob area = the visible half: score ≈ 1 (the old
    area / ref gave 0.5, and the handoff confidence score × visibility became ≈ vis²)."""
    from types import SimpleNamespace

    from perception.wrist_measure import WristBlobTracker

    shape, r = (100, 120), 10.0
    mask = np.zeros(shape, bool)
    mask[:, 60:] = True  # right half of a disk centred at u = 60 (column 60 included)
    vis = float(box_visible_fraction([60, 50, r, r], mask))  # ≈ 0.5 (column 60 masked)
    from perception.wrist_measure import disk_visible_fraction

    dvis = disk_visible_fraction(np.array([60.0, 50.0]), r, mask, shape)
    area = np.pi * r * r * dvis
    tr = object.__new__(WristBlobTracker)
    tr._track_mod = SimpleNamespace(MAX_AREA_GROWTH=4.0)
    tr.gate_k, tr.gate_min_px, tr._r0, tr.last_area = 1.5, 15.0, r, float("nan")
    tr.bt = SimpleNamespace(mode="hist", ref_area=np.pi * r * r,
                            _nearest=lambda img, mode, uv, gate_px, area_range: (np.array([60.0, 50.0]), area))
    uv, score = tr.track(np.zeros(shape + (3,), np.uint8), np.array([60.0, 50.0]), r, mask)
    assert 0.4 < vis < 0.6 and score == pytest.approx(1.0, abs=1e-9) and tr.last_area == pytest.approx(area)


def test_only_one_lift_correction_is_applied():
    from perception.wrist_measure import WristNoise

    both = WristNoise(uv_bias_px=(3.0, -1.0), centroid_dz_m=0.01)
    b, dz = both.lift_corrections()
    np.testing.assert_allclose(b, [3.0, -1.0])
    assert dz == 0.0  # uv bias given → no second (height) correction
    assert WristNoise(centroid_dz_m=0.01).lift_corrections()[1] == pytest.approx(0.01)
    m_both = _measure(WristHandoff(mount(), NumpyColourTracker(), noise=both))[0]
    m_bias = _measure(WristHandoff(mount(), NumpyColourTracker(), noise=WristNoise(uv_bias_px=(3.0, -1.0))))[0]
    m_dz = _measure(WristHandoff(mount(), NumpyColourTracker(), noise=WristNoise(centroid_dz_m=0.01)))[0]
    np.testing.assert_allclose(m_both.xy, m_bias.xy, atol=1e-12)
    assert np.linalg.norm(m_both.xy - m_dz.xy) > 1e-4


def test_mask_and_image_shape_must_match():
    m = mount()
    with pytest.raises(ValueError, match="mask shape"):
        box_visible_fraction([10, 10, 3, 3], np.zeros((50, 60), bool), image_shape=(60, 50))
    ho = WristHandoff(m, NumpyColourTracker())
    st = ObjectState(np.r_[0.5, 0.0, PLANE_Z], np.zeros(3), np.eye(6) * 1e-6, 0.0, True)
    with pytest.raises(ValueError, match="wrist image"):
        ho.step(t=0.0, rgb=np.zeros((m.height // 2, m.width // 2, 3), np.uint8), state=st, ee_pos=EE0,
                ee_quat_wxyz=DOWN, plane_z=PLANE_Z, radius_m=R_OBJ)


def test_handoff_records_every_state_change():
    rec = run_approach()
    ho_states = [r["res"].state for r in rec]
    # Rebuild the transitions from the per-frame states and compare with the event list
    # of a fresh run on the same inputs (run_approach is deterministic).
    import perception.wrist_measure as wm

    seen = []
    orig = wm.WristHandoff.step

    def spy(self, **kw):
        out = orig(self, **kw)
        seen.append(self)
        return out

    wm.WristHandoff.step = spy
    try:
        run_approach()
    finally:
        wm.WristHandoff.step = orig
    ev = seen[-1].events
    changes = [(a, b) for a, b in zip([FAR] + ho_states[:-1], ho_states) if a != b]
    assert [(e[1], e[2]) for e in ev] == changes and len(ev) >= 2
    assert ev[1][2] == TRACK and ev[1][3].startswith("init(")
