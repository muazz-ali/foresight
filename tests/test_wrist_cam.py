"""Isaac-free: wrist camera mount / pose / projection (interfaces/wrist_cam.py). Fixed mount, no tilt."""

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
    box_valid,
    edge_margin_px,
    mount_quat_wxyz,
    pinch_depth_m,
    pinch_uv,
    project_box,
    project_points,
    quat_mul,
    quat_opengl_to_opencv,
    quat_wxyz_to_rotmat,
    R_opengl_to_opencv,
    visible_fraction,
    wrist_cam_pose_world,
    wrist_point_label,
)

MODE2_CFG = FORESIGHT_ROOT / "sim" / "mode2_cfg.yaml"
DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])  # robot.init_pose quat: gripper pointing down


def quat_axis_angle(axis, angle_rad) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return np.r_[np.cos(0.5 * angle_rad), np.sin(0.5 * angle_rad) * a]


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


# ----------------------------------------------------------------------------- config
def test_from_cfg_matches_yaml_and_scene_numbers():
    cfg = load_yaml(MODE2_CFG)
    m = WristMount.from_cfg(cfg)
    assert (m.width, m.height) == (480, 360)
    assert m.fx == pytest.approx(240.0) and m.fy == pytest.approx(240.0)
    assert (m.cx, m.cy) == (240.0, 180.0)
    assert not hasattr(m, "tilt_deg")
    np.testing.assert_array_equal(m.pos_m, cfg["wrist_camera"]["pos"])
    np.testing.assert_array_equal(m.tcp_offset_m, cfg["robot"]["tcp_offset"])
    assert (m.near_m, m.far_m) == (0.01, 2.0)
    # grasp_height defaults are the same numbers (single source).
    from interfaces import grasp_height as gh

    assert gh.DEFAULT_WRIST_QUAT_WXYZ is DEFAULT_WRIST_QUAT_WXYZ
    np.testing.assert_array_equal(m.quat_wxyz, DEFAULT_WRIST_QUAT_WXYZ)
    np.testing.assert_array_equal(m.tcp_offset_m, DEFAULT_TCP_OFFSET_M)
    assert gh.wrist_intrinsics(cfg) == (m.fx, m.cx, m.cy)


def test_mount_quat_is_the_yaml_quat_bit_for_bit():
    m = WristMount.from_cfg(load_yaml(MODE2_CFG))
    q = mount_quat_wxyz(m)
    np.testing.assert_array_equal(q, np.asarray(m.quat_wxyz))
    q[0] = 9.0  # a copy: callers cannot corrupt the mount
    assert m.quat_wxyz[0] != 9.0


def test_tilted_config_is_refused_zero_tilt_key_accepted():
    """The tilt option was removed: an old yaml with tilt_deg != 0 must not silently change
    the geometry; tilt_deg: 0 (old default) still loads."""
    cfg = load_yaml(MODE2_CFG)
    cfg["wrist_camera"]["tilt_deg"] = 25.0
    with pytest.raises(ValueError, match="tilt option was removed"):
        WristMount.from_cfg(cfg)
    cfg["wrist_camera"]["tilt_deg"] = 0.0
    assert WristMount.from_cfg(cfg).fx == pytest.approx(240.0)
    assert "tilt_deg" not in load_yaml(MODE2_CFG)["wrist_camera"]


def test_pinch_point_pixel_and_depth_constants():
    """The handoff height verdict and the finger window depend on these two numbers."""
    m = WristMount()
    np.testing.assert_allclose(pinch_uv(m), [240.0, 180.0 + 240.0 * 0.065 / 0.1034], atol=1e-9)
    assert pinch_depth_m(m) == pytest.approx(0.1034, abs=1e-12)
    # The scene's finger depth window (sim.physics_grasp.gripper_depth_m defaults: rows 0.70–1.0,
    # cols 0.40–0.60) contains the pinch point.
    u, v = pinch_uv(m)
    assert 0.70 * m.height <= v <= m.height and 0.40 * m.width <= u <= 0.60 * m.width


def test_pose_regression_vs_old_helper():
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


def test_down_pose_camera_height_and_tcp_pixel():
    """Hand down: cam 103.4 mm above the TCP, TCP at v = 180 + 240·0.065/0.1034 ≈ 331."""
    m = WristMount()
    ee = np.array([0.5, 0.0, 0.12])
    pose = wrist_cam_pose_world(ee, DOWN_QUAT, m)
    assert pose[0][2] == pytest.approx(0.12 + 0.1034)
    uv, d = project_points(ee, pose, m)
    assert d[0] == pytest.approx(0.1034)
    assert uv[0, 0] == pytest.approx(240.0, abs=1e-9)
    assert uv[0, 1] == pytest.approx(180.0 + 240.0 * 0.065 / 0.1034)


# ----------------------------------------------------------------------------- projection
def test_point_on_optical_axis_hits_principal_point():
    rng = np.random.default_rng(1)
    m = WristMount()
    for _ in range(10):
        pos, q = wrist_cam_pose_world(rng.uniform(-1, 1, 3), _rand_quat(rng), m)
        look = -quat_wxyz_to_rotmat(q)[:, 2]
        for dist in (0.05, 0.3):
            uv, d = project_points(pos + dist * look, (pos, q), m)
            np.testing.assert_allclose(uv[0], [m.cx, m.cy], atol=1e-9)
            assert d[0] == pytest.approx(dist)


def test_round_trip_through_opencv_backprojection():
    rng = np.random.default_rng(2)
    m = WristMount()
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

    m = WristMount()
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
    meta = _calibration_meta(PinholeCamera.from_cfg(cfg), WristMount.from_cfg(cfg))
    back = json.loads(json.dumps(meta))
    assert "tilt_deg" not in back["wrist_cam"]
    assert back["wrist_cam"]["mount_quat_wxyz"] == list(cfg["wrist_camera"]["quat_wxyz"])
    assert "OpenGL" in back["wrist_cam"]["quat_convention"]
    assert back["static_cam"]["fx"] == pytest.approx(240.0)
    assert len(back["static_cam"]["R_wc"]) == 3
    assert _calibration_meta(None, None) == {}


def test_state_machine_depth_lift_uses_the_mount_quat():
    from sim.state_machine import PickPlaceStateMachine

    cfg = load_yaml(MODE2_CFG)
    sm = PickPlaceStateMachine(cfg, dt=float(cfg["sim"]["dt"]))
    np.testing.assert_array_equal(sm._wrist_quat, cfg["wrist_camera"]["quat_wxyz"])
    np.testing.assert_array_equal(sm._wrist_quat, mount_quat_wxyz(WristMount.from_cfg(cfg)))


def test_dataclass_replace_keeps_mount():
    m = WristMount.from_cfg(load_yaml(MODE2_CFG))
    m2 = dataclasses.replace(m, fx=200.0)
    assert m2.cx == m.cx and m2.fx == 200.0 and m.fx == pytest.approx(240.0)
