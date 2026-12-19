"""Wrist camera geometry — one source of truth (numpy only, no Isaac).

Why this file exists:
  Isaac's ``Camera.data.pos_w`` / ``quat_w_*`` for the hand camera are stale
  (``CameraCfg.update_latest_camera_pose`` defaults to False), so every log /
  label / depth lift rebuilds the wrist pose from the post-step TCP pose
  (``ee_pos`` / ``ee_quat``) plus the fixed mount. ``sim/scene.py`` spawns the
  camera from ``mount_quat_wxyz`` too, so the rendered view and this math agree.

Frames and conventions (state them, never guess):
  * ``ee_pos`` / ``ee_quat_wxyz`` = TCP pose in world. TCP = panda_hand ⊕
    ``tcp_offset`` with identity rotation, so ``ee_quat`` is the hand quat.
  * Mount: camera at ``pos_m`` in panda_hand; orientation ``quat_wxyz`` is the
    **OpenGL** camera frame (as passed to ``CameraCfg.OffsetCfg(convention="opengl")``):
    camera looks along −Z, +Y is image-up, +X is image-right.
  * ``wrist_cam_pose_world`` returns ``(pos_w, quat_wxyz_world)`` with the quat in
    the same **OpenGL** convention (world ← camera_gl). For OpenCV / ROS optical
    (+Z forward, +Y down, +X right) use ``quat_opengl_to_opencv`` / ``R_opengl_to_opencv``.
  * Pixels: OpenCV convention, ``u`` right, ``v`` down, principal point
    ``(cx, cy) = (W/2, H/2)``, same as ``perception.camera.PinholeCamera``.
    ``depth`` = distance along the optical axis (Isaac ``distance_to_image_plane``).

Tilt (``wrist_camera.tilt_deg``, default 0):
  Rotates the optical axis about the camera centre toward the TCP pinch point,
  about ``axis = look × (tcp − cam)`` in panda_hand. With the default mount this is
  +tilt about panda_hand −Y (= −tilt about the OpenGL camera +X), i.e. the view
  pitches toward the fingers and the object (which sits low in the image,
  v ≈ 326 of 360 just before close) moves up toward row ``cy``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# Franka defaults (sim/cfg/collect.yaml). interfaces/grasp_height.py re-exports these.
DEFAULT_TCP_OFFSET_M = np.array([0.0, 0.0, 0.1034], dtype=np.float64)
DEFAULT_WRIST_POS_M = np.array([0.065, 0.0, 0.0], dtype=np.float64)
DEFAULT_WRIST_QUAT_WXYZ = np.array([0.0, 0.7071068, 0.7071068, 0.0], dtype=np.float64)
QUAT_CONVENTION = "wxyz, world<-camera, OpenGL camera axes (-Z forward, +Y up, +X right)"
PIXEL_CONVENTION = "OpenCV pixels: u right, v down, (cx, cy) = (W/2, H/2); depth along optical axis"
# OpenGL camera axes → OpenCV/ROS optical axes: flip Y and Z (180° about camera X).
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])
_Q_GL_TO_CV = np.array([0.0, 1.0, 0.0, 0.0])


# ----------------------------------------------------------------------------- quats
def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w,x,y,z) → 3×3 rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b (wxyz): rotate by b first, then a."""
    w1, x1, y1, z1 = np.asarray(a, dtype=np.float64).reshape(4)
    w2, x2, y2, z2 = np.asarray(b, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Quaternion (wxyz) of a right-handed rotation by ``angle_rad`` about ``axis``."""
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    a = a / np.linalg.norm(a)
    h = 0.5 * float(angle_rad)
    return np.r_[np.cos(h), np.sin(h) * a]


def _canon(q: np.ndarray) -> np.ndarray:
    """Unit quat with w ≥ 0 (q and −q are the same rotation; log one of them)."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    return -q if q[0] < 0 else q


def R_opengl_to_opencv(R_wc_gl: np.ndarray) -> np.ndarray:
    """World←camera rotation, OpenGL axes → OpenCV/ROS optical axes (+Z fwd, +Y down)."""
    return np.asarray(R_wc_gl, dtype=np.float64).reshape(3, 3) @ _GL_TO_CV


def quat_opengl_to_opencv(q_wc_gl: np.ndarray) -> np.ndarray:
    """Quat version of ``R_opengl_to_opencv`` (wxyz)."""
    return _canon(quat_mul(q_wc_gl, _Q_GL_TO_CV))


# ----------------------------------------------------------------------------- mount
@dataclass(frozen=True)
class WristMount:
    """Hand-camera mount + intrinsics. Defaults = sim/cfg/collect.yaml."""

    pos_m: np.ndarray = field(default_factory=lambda: DEFAULT_WRIST_POS_M.copy())
    quat_wxyz: np.ndarray = field(default_factory=lambda: DEFAULT_WRIST_QUAT_WXYZ.copy())
    tilt_deg: float = 0.0
    tcp_offset_m: np.ndarray = field(default_factory=lambda: DEFAULT_TCP_OFFSET_M.copy())
    width: int = 480
    height: int = 360
    fx: float = 240.0
    fy: float = 240.0
    cx: float = 240.0
    cy: float = 180.0
    near_m: float = 0.01
    far_m: float = 2.0

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> WristMount:
        """``wrist_camera`` (lens, mount, tilt) + ``robot.tcp_offset`` from the sim yaml.

        Square pixels: Isaac derives the vertical aperture from the aspect ratio,
        so fy = fx = focal_length / horizontal_aperture · width (same as
        ``grasp_height.wrist_intrinsics`` and ``PinholeCamera.from_cfg``).
        """
        wc = cfg["wrist_camera"]
        w, h = int(wc["width"]), int(wc["height"])
        f_px = float(wc["focal_length"]) / float(wc["horizontal_aperture"]) * w
        clip = wc["clipping_range"]
        return cls(
            pos_m=np.asarray(wc["pos"], dtype=np.float64).reshape(3),
            quat_wxyz=np.asarray(wc["quat_wxyz"], dtype=np.float64).reshape(4),
            tilt_deg=float(wc.get("tilt_deg", 0.0)),
            tcp_offset_m=np.asarray(cfg["robot"]["tcp_offset"], dtype=np.float64).reshape(3),
            width=w,
            height=h,
            fx=f_px,
            fy=f_px,
            cx=w / 2.0,
            cy=h / 2.0,
            near_m=float(clip[0]),
            far_m=float(clip[1]),
        )

    def to_meta(self) -> dict[str, Any]:
        """Plain-JSON calibration record (episode meta)."""
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}
        d["mount_quat_wxyz"] = mount_quat_wxyz(self).tolist()
        d["mount_frame"] = "panda_hand"
        d["quat_convention"] = QUAT_CONVENTION
        d["pixel_convention"] = PIXEL_CONVENTION
        d["pose_source"] = "reconstructed from post-step ee_pos/ee_quat (TCP) + mount"
        return d


def tilt_axis_hand(mount: WristMount) -> np.ndarray:
    """Unit axis (panda_hand) that turns the base optical axis toward the TCP for +tilt."""
    look = -quat_wxyz_to_rotmat(mount.quat_wxyz)[:, 2]  # OpenGL looks along −Z
    to_tcp = np.asarray(mount.tcp_offset_m, np.float64) - np.asarray(mount.pos_m, np.float64)
    axis = np.cross(look, to_tcp)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        raise ValueError("wrist camera already looks straight at the TCP; tilt axis undefined")
    return axis / n


def mount_quat_wxyz(mount: WristMount) -> np.ndarray:
    """Camera orientation in panda_hand (OpenGL, wxyz) after the inward tilt.

    tilt 0 → the yaml ``quat_wxyz`` returned unchanged (bit-identical spawn / math).
    Otherwise q = q_tilt(axis_hand, +tilt) ⊗ q_base (axis expressed in the hand frame).
    """
    base = np.asarray(mount.quat_wxyz, dtype=np.float64).reshape(4)
    if float(mount.tilt_deg) == 0.0:
        return base.copy()
    q_t = quat_axis_angle(tilt_axis_hand(mount), np.deg2rad(float(mount.tilt_deg)))
    return _canon(quat_mul(q_t, base))


# ----------------------------------------------------------------------------- pose
def cam_pose_from_ee(
    ee_pos: np.ndarray,
    ee_quat_wxyz: np.ndarray,
    *,
    tcp_offset_m: np.ndarray,
    cam_pos_m: np.ndarray,
    cam_quat_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Low level: (cam_pos_w, R_wc OpenGL) from TCP pose + explicit mount numbers."""
    ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    R = quat_wxyz_to_rotmat(ee_quat_wxyz)
    hand_pos = ee - R @ np.asarray(tcp_offset_m, dtype=np.float64).reshape(3)
    cam_pos = hand_pos + R @ np.asarray(cam_pos_m, dtype=np.float64).reshape(3)
    return cam_pos, R @ quat_wxyz_to_rotmat(cam_quat_wxyz)


def wrist_cam_pose_world(
    ee_pos: np.ndarray, ee_quat_wxyz: np.ndarray, mount: WristMount
) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the wrist camera: ``(pos_w (3,), quat_wxyz_world (4,))``.

    Quat convention: world ← camera, **OpenGL** camera axes (−Z forward, +Y up),
    canonical w ≥ 0. ``quat_opengl_to_opencv`` gives the OpenCV/ROS optical quat.
    """
    pos, _ = cam_pose_from_ee(
        ee_pos,
        ee_quat_wxyz,
        tcp_offset_m=mount.tcp_offset_m,
        cam_pos_m=mount.pos_m,
        cam_quat_wxyz=mount_quat_wxyz(mount),
    )
    q = quat_mul(np.asarray(ee_quat_wxyz, dtype=np.float64), mount_quat_wxyz(mount))
    return pos, _canon(q)


# ----------------------------------------------------------------------------- projection
def project_points(
    p_world: np.ndarray,
    pose: tuple[np.ndarray, np.ndarray],
    mount: WristMount,
) -> tuple[np.ndarray, np.ndarray]:
    """World points (N,3) → pixels (N,2) and depth (N,) along the optical axis.

    ``pose`` = ``wrist_cam_pose_world`` output. Points at or behind the camera
    plane get NaN pixels (depth is still returned, ≤ 0).
    """
    p = np.asarray(p_world, dtype=np.float64).reshape(-1, 3)
    pos, q = pose
    R_wc = quat_wxyz_to_rotmat(q)
    pc = (p - np.asarray(pos, dtype=np.float64).reshape(1, 3)) @ R_wc  # rows = R_wcᵀ (p − c)
    depth = -pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = mount.cx + mount.fx * pc[:, 0] / depth
        v = mount.cy - mount.fy * pc[:, 1] / depth
    bad = ~(depth > 1e-9)
    u[bad] = np.nan
    v[bad] = np.nan
    return np.stack([u, v], axis=1), depth


def pinch_uv(mount: WristMount) -> np.ndarray:
    """Pixel (u, v) of the TCP pinch point. Constant: TCP and camera are both fixed
    in the hand frame. Tilt 0 → about (240, 331); tilt atan(0.065/0.1034) → centre."""
    eye = np.array([1.0, 0.0, 0.0, 0.0])
    pose = wrist_cam_pose_world(np.zeros(3), eye, mount)
    uv, _ = project_points(np.zeros((1, 3)), pose, mount)
    return uv[0]


def finger_depth_window(
    mount: WristMount,
    rows: tuple[float, float] = (0.70, 1.0),
    cols: tuple[float, float] = (0.40, 0.60),
) -> tuple[tuple[float, float], tuple[float, float]]:
    """``gripper_depth_m`` window moved with the pinch point. Identical to the
    given window at tilt 0 (the window was tuned for that view); for a tilted
    mount it is shifted by the pinch point's pixel move and clipped to the image."""
    if float(mount.tilt_deg) == 0.0:
        return rows, cols
    base = dataclasses.replace(mount, tilt_deg=0.0)
    dv = (pinch_uv(mount)[1] - pinch_uv(base)[1]) / float(mount.height)
    du = (pinch_uv(mount)[0] - pinch_uv(base)[0]) / float(mount.width)
    clip = lambda a, b: (max(0.0, a), min(1.0, b))
    return clip(rows[0] + dv, rows[1] + dv), clip(cols[0] + du, cols[1] + du)


def project_box(
    centre: np.ndarray,
    size_xyz: np.ndarray,
    quat_obj_wxyz: np.ndarray | None,
    pose: tuple[np.ndarray, np.ndarray],
    mount: WristMount,
) -> np.ndarray:
    """``[u, v, half_w, half_h]`` px of an object box in the wrist image.

    Same definition as ``PinholeCamera.project_box``: (u, v) = projected centre;
    half sizes = half the pixel range of the 8 projected box corners. The box is
    world-axis-aligned (``quat_obj_wxyz=None``, matches the static ``point_box``)
    or oriented by the object quat. Corners at/behind the near plane are skipped;
    if the centre is not in front of the camera the whole box is NaN.
    """
    c = np.asarray(centre, dtype=np.float64).reshape(3)
    h = 0.5 * np.abs(np.asarray(size_xyz, dtype=np.float64).reshape(3))
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
    off = signs * h
    if quat_obj_wxyz is not None:
        off = off @ quat_wxyz_to_rotmat(quat_obj_wxyz).T
    uv_c, d_c = project_points(c, pose, mount)
    if not (d_c[0] > float(mount.near_m)):
        return np.full(4, np.nan)
    uv, d = project_points(off + c, pose, mount)
    ok = d > float(mount.near_m)
    if not ok.any():
        return np.r_[uv_c[0], np.nan, np.nan]
    half_w = 0.5 * float(uv[ok, 0].max() - uv[ok, 0].min())
    half_h = 0.5 * float(uv[ok, 1].max() - uv[ok, 1].min())
    return np.array([uv_c[0, 0], uv_c[0, 1], half_w, half_h], dtype=np.float64)


def box_valid(
    box: np.ndarray,
    depth_centre: float,
    mount: WristMount,
    margin_px: float = 0.0,
    near_m: float | None = None,
    far_m: float | None = None,
) -> bool:
    """Centre pixel inside the image (with ``margin_px``) and in front of the camera.

    ``near_m`` / ``far_m`` default to the mount's clipping range.
    """
    b = np.asarray(box, dtype=np.float64).reshape(-1)
    near = float(mount.near_m if near_m is None else near_m)
    far = float(mount.far_m if far_m is None else far_m)
    d = float(depth_centre)
    if b.size < 2 or not np.all(np.isfinite(b[:2])) or not np.isfinite(d):
        return False
    if not (near < d <= far):
        return False
    m = float(margin_px)
    u, v = float(b[0]), float(b[1])
    return bool(m <= u <= mount.width - m and m <= v <= mount.height - m)


def edge_margin_px(uv: np.ndarray, mount: WristMount) -> np.ndarray:
    """Distance (px) from each pixel to the nearest image edge (negative = outside)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    return np.minimum.reduce([uv[:, 0], mount.width - uv[:, 0], uv[:, 1], mount.height - uv[:, 1]])


def wrist_point_label(
    centre: np.ndarray,
    size_xyz: np.ndarray,
    ee_pos: np.ndarray,
    ee_quat_wxyz: np.ndarray,
    mount: WristMount,
    *,
    quat_obj_wxyz: np.ndarray | None = None,
    margin_px: float = 0.0,
) -> tuple[np.ndarray, bool, float]:
    """Wrist pointing label for one row: (box (4,) NaN if invalid, valid, centre depth m)."""
    pose = wrist_cam_pose_world(ee_pos, ee_quat_wxyz, mount)
    box = project_box(centre, size_xyz, quat_obj_wxyz, pose, mount)
    _, d = project_points(centre, pose, mount)
    depth = float(d[0])
    ok = box_valid(box, depth, mount, margin_px=margin_px)
    return (box if ok else np.full(4, np.nan)), bool(ok), depth


def visible_fraction(
    depth_img: np.ndarray | None,
    box: np.ndarray,
    depth_centre: float,
    radius_m: float,
    *,
    tol_m: float = 0.01,
    stride: int = 2,
) -> float:
    """Share of in-image box pixels not covered by something nearer than the object.

    A pixel counts as occluded when the rendered depth is < ``depth_centre −
    radius_m − tol_m`` (fingers, another object). NaN when there is no depth image
    or the box has no in-image pixel. Rough: the box is the projected AABB.
    """
    if depth_img is None:
        return float("nan")
    b = np.asarray(box, dtype=np.float64).reshape(-1)
    if b.size < 4 or not np.all(np.isfinite(b)) or not np.isfinite(depth_centre):
        return float("nan")
    d = np.asarray(depth_img, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape
    u0, u1 = int(max(0, np.floor(b[0] - b[2]))), int(min(w, np.ceil(b[0] + b[2]) + 1))
    v0, v1 = int(max(0, np.floor(b[1] - b[3]))), int(min(h, np.ceil(b[1] + b[3]) + 1))
    if u1 <= u0 or v1 <= v0:
        return float("nan")
    crop = d[v0:v1:stride, u0:u1:stride]
    near = float(depth_centre) - float(radius_m) - float(tol_m)
    occluded = np.isfinite(crop) & (crop < near)
    return float(1.0 - occluded.mean())


def apply_tilt_override(cfg: dict[str, Any], tilt_deg: float | None) -> None:
    """CLI ``--wrist-tilt-deg``: set ``wrist_camera.tilt_deg`` in place (None = keep yaml)."""
    if tilt_deg is not None:
        cfg["wrist_camera"]["tilt_deg"] = float(tilt_deg)
