"""Isaac-free: wrist camera mount / tilt / pose / projection (interfaces/wrist_cam.py)."""

from __future__ import annotations

import dataclasses
import json

import h5py
import numpy as np
import pytest

from interfaces.config import FORESIGHT_ROOT, load_yaml
from interfaces.wrist_cam import (
    DEFAULT_TCP_OFFSET_M,
    DEFAULT_WRIST_POS_M,
    DEFAULT_WRIST_QUAT_WXYZ,
    WristMount,
    apply_tilt_override,
    box_valid,
    edge_margin_px,
    mount_quat_wxyz,
    project_box,
    project_points,
    quat_axis_angle,
    quat_mul,
    quat_opengl_to_opencv,
    quat_wxyz_to_rotmat,
    R_opengl_to_opencv,
    tilt_axis_hand,
    visible_fraction,
    wrist_cam_pose_world,
    wrist_point_label,
)

MODE2_CFG = FORESIGHT_ROOT / "sim" / "mode2_cfg.yaml"
DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])  # robot.init_pose quat: gripper pointing down
PINCH_ANGLE_DEG = float(np.degrees(np.arctan2(0.065, 0.1034)))  # TCP angle below the axis


def _old_wrist_cam_pose_from_ee(ee_pos, ee_quat_wxyz, tcp=None, wpos=None, wq=None):
    """Verbatim copy of interfaces/grasp_height.py::wrist_cam_pose_from_ee at 185a22b."""
    tcp = np.asarray(DEFAULT_TCP_OFFSET_M if tcp is None else tcp, dtype=np.float64).reshape(3)
    wpos = np.asarray(DEFAULT_WRIST_POS_M if wpos is None else wpos, dtype=np.float64).reshape(3)
    wq = np.asarray(DEFAULT_WRIST_QUAT_WXYZ if wq is None else wq, dtype=np.float64).reshape(4)
    ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    R = quat_wxyz_to_rotmat(ee_quat_wxyz)
    hand_pos = ee - R @ tcp
    cam_pos = hand_pos + R @ wpos
    look = -(R @ quat_wxyz_to_rotmat(wq))[:, 2]
    n = float(np.linalg.norm(look))
    if n > 1e-9:
        look = look / n
    return cam_pos, look


def _rand_quat(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def _down_yawed(yaw_rad: float) -> np.ndarray:
    """Gripper pointing down, turned about world Z."""
    return quat_mul(quat_axis_angle([0, 0, 1], yaw_rad), DOWN_QUAT)


# ----------------------------------------------------------------------------- config / tilt 0
def test_from_cfg_matches_yaml_and_scene_numbers():
    cfg = load_yaml(MODE2_CFG)
    m = WristMount.from_cfg(cfg)
    assert (m.width, m.height) == (480, 360)
    assert m.fx == pytest.approx(240.0) and m.fy == pytest.approx(240.0)
    assert (m.cx, m.cy) == (240.0, 180.0)
    assert m.tilt_deg == 0.0
    np.testing.assert_array_equal(m.pos_m, cfg["wrist_camera"]["pos"])
    np.testing.assert_array_equal(m.tcp_offset_m, cfg["robot"]["tcp_offset"])
    assert (m.near_m, m.far_m) == (0.01, 2.0)
    # grasp_height defaults are the same numbers (single source).
    from interfaces import grasp_height as gh

    assert gh.DEFAULT_WRIST_QUAT_WXYZ is DEFAULT_WRIST_QUAT_WXYZ
    np.testing.assert_array_equal(m.quat_wxyz, DEFAULT_WRIST_QUAT_WXYZ)
    np.testing.assert_array_equal(m.tcp_offset_m, DEFAULT_TCP_OFFSET_M)
    assert gh.wrist_intrinsics(cfg) == (m.fx, m.cx, m.cy)


def test_tilt_zero_quat_is_the_yaml_quat_bit_for_bit():
    m = WristMount.from_cfg(load_yaml(MODE2_CFG))
    np.testing.assert_array_equal(mount_quat_wxyz(m), np.asarray(m.quat_wxyz))


def test_tilt_zero_regression_vs_old_helper():
    from interfaces.grasp_height import wrist_cam_pose_from_ee

    rng = np.random.default_rng(0)
    m = WristMount()
    for _ in range(50):
        ee, q = rng.uniform(-1, 1, 3), _rand_quat(rng)
        old_pos, old_look = _old_wrist_cam_pose_from_ee(ee, q)
        new_pos, new_look = wrist_cam_pose_from_ee(ee, q)
        np.testing.assert_array_equal(new_pos, old_pos)
        np.testing.assert_allclose(new_look, old_look, atol=1e-15)
        # Full pose: same centre; OpenGL −Z of the logged quat = the old look.
        pos, qw = wrist_cam_pose_world(ee, q, m)
        np.testing.assert_allclose(pos, old_pos, atol=1e-12)
        np.testing.assert_allclose(-quat_wxyz_to_rotmat(qw)[:, 2], old_look, atol=1e-6)
    # Explicit offsets still honoured.
    ee, q = rng.uniform(-1, 1, 3), _rand_quat(rng)
    kw = dict(tcp=[0, 0, 0.107], wpos=[0.05, 0.01, 0.0], wq=[1.0, 0, 0, 0])
    o = _old_wrist_cam_pose_from_ee(ee, q, **kw)
    n = wrist_cam_pose_from_ee(ee, q, tcp_offset_m=kw["tcp"], wrist_pos_m=kw["wpos"], wrist_quat_wxyz=kw["wq"])
    np.testing.assert_allclose(n[0], o[0], atol=1e-15)
    np.testing.assert_allclose(n[1], o[1], atol=1e-15)


def test_down_pose_camera_height_and_tcp_pixel_at_tilt_zero():
    """Hand down: cam 103.4 mm above the TCP, TCP at v = 180 + 240·0.065/0.1034 ≈ 331."""
    m = WristMount()
    ee = np.array([0.5, 0.0, 0.12])
    pose = wrist_cam_pose_world(ee, DOWN_QUAT, m)
    assert pose[0][2] == pytest.approx(0.12 + 0.1034)
    uv, d = project_points(ee, pose, m)
    assert d[0] == pytest.approx(0.1034)
    assert uv[0, 0] == pytest.approx(240.0, abs=1e-9)
    assert uv[0, 1] == pytest.approx(180.0 + 240.0 * 0.065 / 0.1034)


# ----------------------------------------------------------------------------- tilt direction
@pytest.mark.parametrize("yaw_deg", [0.0, 37.0, -90.0, 160.0])
@pytest.mark.parametrize("below_m", [0.0, 0.02])
def test_tilt_moves_pinch_point_and_object_toward_centre_row(yaw_deg, below_m):
    """PROOF of the tilt axis/sign: more tilt → TCP (and an object below it) → row cy."""
    ee = np.array([0.55, -0.05, 0.10])
    q = _down_yawed(np.deg2rad(yaw_deg))
    target = ee - np.array([0.0, 0.0, below_m])
    vs = []
    # Up to 25° (below the 27.8°/32.2° angle at which these points sit on the axis).
    for tilt in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
        m = WristMount(tilt_deg=tilt)
        uv, d = project_points(target, wrist_cam_pose_world(ee, q, m), m)
        assert d[0] > 0
        assert uv[0, 0] == pytest.approx(240.0, abs=1e-6)  # stays on the centre column
        vs.append(uv[0, 1])
    vs = np.asarray(vs)
    assert np.all(vs > 180.0)  # still below centre up to 25°
    assert np.all(np.diff(vs) < 0)  # strictly toward the centre row
    assert vs[0] > 300.0  # tilt 0 = low in the image (the 34 px margin problem)


def test_tilt_equal_to_pinch_angle_centres_the_tcp():
    ee = np.array([0.5, 0.1, 0.2])
    m = WristMount(tilt_deg=PINCH_ANGLE_DEG)
    uv, d = project_points(ee, wrist_cam_pose_world(ee, DOWN_QUAT, m), m)
    np.testing.assert_allclose(uv[0], [240.0, 180.0], atol=1e-6)
    assert d[0] == pytest.approx(np.hypot(0.065, 0.1034))


def test_tilt_axis_is_minus_hand_y_and_camera_position_is_fixed():
    m = WristMount(tilt_deg=25.0)
    np.testing.assert_allclose(tilt_axis_hand(m), [0.0, -1.0, 0.0], atol=1e-12)
    # Same as −tilt about the OpenGL camera +X (child frame).
    q_cam = quat_mul(DEFAULT_WRIST_QUAT_WXYZ, quat_axis_angle([1, 0, 0], -np.deg2rad(25.0)))
    np.testing.assert_allclose(quat_wxyz_to_rotmat(mount_quat_wxyz(m)), quat_wxyz_to_rotmat(q_cam), atol=1e-6)
    # Look in hand = (−sin t, 0, cos t): toward −X_hand, where the TCP is from the camera.
    look = -quat_wxyz_to_rotmat(mount_quat_wxyz(m))[:, 2]
    t = np.deg2rad(25.0)
    np.testing.assert_allclose(look, [-np.sin(t), 0.0, np.cos(t)], atol=1e-6)
    ee = np.array([0.4, 0.0, 0.3])
    p0 = wrist_cam_pose_world(ee, DOWN_QUAT, WristMount())[0]
    np.testing.assert_allclose(wrist_cam_pose_world(ee, DOWN_QUAT, m)[0], p0, atol=1e-15)


def test_apply_tilt_override():
    cfg = load_yaml(MODE2_CFG)
    apply_tilt_override(cfg, None)
    assert cfg["wrist_camera"]["tilt_deg"] == 0.0
    apply_tilt_override(cfg, 20)
    assert WristMount.from_cfg(cfg).tilt_deg == 20.0


# ----------------------------------------------------------------------------- projection
@pytest.mark.parametrize("tilt", [0.0, 25.0])
def test_point_on_optical_axis_hits_principal_point(tilt):
    rng = np.random.default_rng(1)
    m = WristMount(tilt_deg=tilt)
    for _ in range(10):
        pos, q = wrist_cam_pose_world(rng.uniform(-1, 1, 3), _rand_quat(rng), m)
        look = -quat_wxyz_to_rotmat(q)[:, 2]
        for dist in (0.05, 0.3):
            uv, d = project_points(pos + dist * look, (pos, q), m)
            np.testing.assert_allclose(uv[0], [m.cx, m.cy], atol=1e-9)
            assert d[0] == pytest.approx(dist)


def test_round_trip_through_opencv_backprojection():
    rng = np.random.default_rng(2)
    m = WristMount(tilt_deg=15.0)
    pos, q = wrist_cam_pose_world([0.5, 0.0, 0.25], _down_yawed(0.3), m)
    R_cv = R_opengl_to_opencv(quat_wxyz_to_rotmat(q))
    np.testing.assert_allclose(quat_wxyz_to_rotmat(quat_opengl_to_opencv(q)), R_cv, atol=1e-12)
    pts = pos + (R_cv @ np.c_[rng.uniform(-0.05, 0.05, (20, 2)), rng.uniform(0.05, 0.5, 20)].T).T
    uv, d = project_points(pts, (pos, q), m)
    # OpenCV: x = (u−cx)/fx·d, y = (v−cy)/fy·d, z = d  (Z forward, Y down).
    pc = np.c_[(uv[:, 0] - m.cx) / m.fx * d, (uv[:, 1] - m.cy) / m.fy * d, d]
    np.testing.assert_allclose(pc @ R_cv.T + pos, pts, atol=1e-12)


def test_behind_camera_gives_nan_pixels_and_invalid_label():
    m = WristMount()
    ee = np.array([0.5, 0.0, 0.12])
    pose = wrist_cam_pose_world(ee, DOWN_QUAT, m)
    behind = pose[0] + np.array([0.0, 0.0, 0.05])  # above a down-looking camera
    uv, d = project_points(behind, pose, m)
    assert d[0] < 0 and np.isnan(uv).all()
    box, ok, depth = wrist_point_label(behind, [0.04] * 3, ee, DOWN_QUAT, m)
    assert not ok and np.isnan(box).all() and depth < 0
    box, ok, depth = wrist_point_label(ee - [0, 0, 0.01], [0.04] * 3, ee, DOWN_QUAT, m)
    assert ok and np.isfinite(box).all() and depth == pytest.approx(0.1134)


def test_box_matches_pinhole_camera_project_box():
    from perception.camera import PinholeCamera

    m = WristMount(tilt_deg=20.0)
    pose = wrist_cam_pose_world([0.5, 0.05, 0.18], _down_yawed(0.5), m)
    cam = PinholeCamera(m.fx, m.fy, m.cx, m.cy, m.width, m.height, pose[0], quat_wxyz_to_rotmat(pose[1]))
    for c, size in (([0.5, 0.05, 0.03], [0.05, 0.04, 0.06]), ([0.53, 0.02, 0.02], [0.0, 0.0, 0.0])):
        np.testing.assert_allclose(project_box(c, size, None, pose, m), cam.project_box(c, size), atol=1e-9)
    # Oriented box: a 90° yaw swaps the X/Y extents → same as the swapped AABB.
    q90 = quat_axis_angle([0, 0, 1], np.pi / 2)
    np.testing.assert_allclose(
        project_box([0.5, 0.05, 0.03], [0.05, 0.03, 0.06], q90, pose, m),
        cam.project_box([0.5, 0.05, 0.03], [0.03, 0.05, 0.06]),
        atol=1e-9,
    )


def test_box_valid_edges():
    m = WristMount()
    assert box_valid([0.0, 0.0, 5, 5], 0.2, m)
    assert box_valid([480.0, 360.0, 5, 5], 0.2, m)
    assert not box_valid([0.0, 100.0, 5, 5], 0.2, m, margin_px=1.0)
    assert box_valid([1.0, 359.0, 5, 5], 0.2, m, margin_px=1.0)
    assert not box_valid([480.01, 100.0, 5, 5], 0.2, m)
    assert not box_valid([100.0, -0.01, 5, 5], 0.2, m)
    assert not box_valid([np.nan, 100.0, 5, 5], 0.2, m)
    assert not box_valid([100.0, 100.0, 5, 5], float("nan"), m)
    assert not box_valid([100.0, 100.0, 5, 5], -0.2, m)
    assert not box_valid([100.0, 100.0, 5, 5], 0.005, m)  # inside the near clip
    assert not box_valid([100.0, 100.0, 5, 5], 2.5, m)  # past the far clip
    assert box_valid([100.0, 100.0, 5, 5], 0.005, m, near_m=0.001)
    np.testing.assert_allclose(edge_margin_px([[10, 300], [-5, 10]], m), [10, -5])


def test_visible_fraction_sees_finger_occlusion():
    depth = np.full((360, 480), 0.12, np.float32)  # object surface
    box = np.array([240.0, 300.0, 20.0, 20.0])
    assert visible_fraction(depth, box, 0.13, 0.02) == pytest.approx(1.0)
    depth[:, :240] = 0.04  # finger covers the left half
    assert visible_fraction(depth, box, 0.13, 0.02, stride=1) == pytest.approx(21 / 41)
    assert np.isnan(visible_fraction(None, box, 0.13, 0.02))
    assert np.isnan(visible_fraction(depth, np.full(4, np.nan), 0.13, 0.02))


# ----------------------------------------------------------------------------- data path
def _write_h5(path, T=6, wrist=True):
    with h5py.File(path, "w") as f:
        f["point_box"] = np.tile(np.arange(T, dtype=np.float64)[:, None], (1, 4))
        if wrist:
            wb = np.tile(np.arange(T, dtype=np.float64)[:, None] + 100, (1, 4))
            wb[2] = np.nan
            f["point_box_wrist"] = wb
            f["point_wrist_valid"] = np.arange(T) != 2


def test_convert_pointing_fields_with_and_without_wrist(tmp_path):
    from policy.features import POINTING_WRIST_NAMES, h5_pointing_flags, make_features, pointing_frame_fields

    _write_h5(tmp_path / "old.h5", wrist=False)
    _write_h5(tmp_path / "new.h5")
    with h5py.File(tmp_path / "old.h5", "r") as f:
        flags = h5_pointing_flags(f)
        assert flags == (True, False)
        fr = pointing_frame_fields(f, 3, include_pointing=flags[0], include_pointing_wrist=flags[1])
        assert set(fr) == {"observation.pointing"} and fr["observation.pointing"][0] == 3
    with h5py.File(tmp_path / "new.h5", "r") as f:
        flags = h5_pointing_flags(f)
        assert flags == (True, True)
        fr = pointing_frame_fields(f, 3, include_pointing=True, include_pointing_wrist=True)
        assert fr["observation.pointing_wrist"].dtype == np.float32
        assert fr["observation.pointing_wrist"][0] == 103  # obs row j, not j+1
        assert fr["observation.pointing_wrist_valid"].tolist() == [1.0]
        bad = pointing_frame_fields(f, 2, include_pointing=True, include_pointing_wrist=True)
        assert np.isnan(bad["observation.pointing_wrist"]).all()
        assert bad["observation.pointing_wrist_valid"].tolist() == [0.0]
    feats = make_features(include_pointing=True, include_pointing_wrist=True)
    assert feats["observation.pointing_wrist"]["shape"] == (4,)
    assert feats["observation.pointing_wrist"]["names"] == POINTING_WRIST_NAMES
    assert feats["observation.pointing_wrist_valid"]["shape"] == (1,)
    assert "observation.pointing_wrist" not in make_features(include_pointing=True)


def test_calibration_meta_is_plain_json():
    from perception.camera import PinholeCamera
    from sim.collect import _calibration_meta

    cfg = load_yaml(MODE2_CFG)
    apply_tilt_override(cfg, 15.0)
    meta = _calibration_meta(PinholeCamera.from_cfg(cfg), WristMount.from_cfg(cfg))
    back = json.loads(json.dumps(meta))
    assert back["wrist_cam"]["tilt_deg"] == 15.0
    assert "OpenGL" in back["wrist_cam"]["quat_convention"]
    assert back["static_cam"]["fx"] == pytest.approx(240.0)
    assert len(back["static_cam"]["R_wc"]) == 3
    assert _calibration_meta(None, None) == {}


def test_state_machine_depth_lift_uses_tilted_mount():
    from sim.state_machine import PickPlaceStateMachine

    cfg = load_yaml(MODE2_CFG)
    sm0 = PickPlaceStateMachine(cfg, dt=float(cfg["sim"]["dt"]))
    np.testing.assert_array_equal(sm0._wrist_quat, cfg["wrist_camera"]["quat_wxyz"])
    apply_tilt_override(cfg, 25.0)
    sm = PickPlaceStateMachine(cfg, dt=float(cfg["sim"]["dt"]))
    np.testing.assert_allclose(sm._wrist_quat, mount_quat_wxyz(WristMount.from_cfg(cfg)))


def test_wrist_pose_replay_diag_runs(tmp_path, monkeypatch, capsys):
    """Synthetic episode: hand descends straight onto a still object, closes at row 8."""
    import sys

    from tools.diag import wrist_pose_replay as diag

    T = 14
    rows = np.arange(T)
    obj = np.tile([0.5, 0.0, 0.03], (T, 1))
    ee = obj + np.c_[np.zeros((T, 2)), np.clip(0.2 - 0.025 * rows, 0.0, None)]
    with h5py.File(tmp_path / "ep.h5", "w") as f:
        f["object_pos"], f["ee_pos"] = obj, ee
        f["ee_quat"] = np.tile(DOWN_QUAT, (T, 1))
        f["gripper"] = (rows < 8).astype(np.float64)
        f["holding"] = (rows >= 10).astype(np.float64)
        f["wrist_cam_z"] = np.full(T, 0.8)  # stale constant, like the old logs
    (tmp_path / "ep.json").write_text(json.dumps({"success": True}))
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["x", "--input-dir", str(tmp_path), "--tilts", "0", "25", "--out", str(out)])
    diag.main()
    rep = json.loads(out.read_text())
    assert rep["n_episodes"] == 1
    t0, t25 = rep["tilts"]["0"], rep["tilts"]["25"]
    assert t0["u_p50"] == pytest.approx(240.0)
    assert t25["margin_px_p50"] > t0["margin_px_p50"]  # tilt buys bottom-edge margin
    # Row L−1 = 7: TCP 25 mm above the centre → logged constant Z is far off.
    assert rep["logged_wrist_cam_z_abs_err_mm_p50"] == pytest.approx(1000 * (0.8 - (0.055 + 0.1034)), abs=1e-6)
    assert "episodes" in capsys.readouterr().out


def test_dataclass_replace_keeps_mount():
    m = WristMount.from_cfg(load_yaml(MODE2_CFG))
    m2 = dataclasses.replace(m, tilt_deg=10.0)
    assert m2.fx == m.fx and m2.tilt_deg == 10.0


def test_finger_depth_window_follows_pinch_point():
    import dataclasses

    from interfaces.wrist_cam import WristMount, finger_depth_window, pinch_uv

    m0 = WristMount()
    assert finger_depth_window(m0) == ((0.70, 1.0), (0.40, 0.60))
    assert abs(pinch_uv(m0)[1] - 331.0) < 1.0 and abs(pinch_uv(m0)[0] - 240.0) < 1e-6
    m25 = dataclasses.replace(m0, tilt_deg=25.0)
    rows, cols = finger_depth_window(m25)
    v = pinch_uv(m25)[1] / m25.height
    assert rows[0] < v < rows[1]  # the pinch point stays inside the moved window
    assert cols == (0.40, 0.60)
