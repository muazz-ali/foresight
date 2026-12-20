"""PIPELINE STAGE: wrist measurement + static→wrist handoff (wrist pixels in, ``Measurement`` out).

Why this file exists (evidence 2026-12-19):
  The hand covers the object in the static camera for the last ~0.67 s before
  close (median 20 frames). The wrist camera sees it then at ~0.3–0.8 mm/px. This
  file turns wrist pixels into ``perception.fusion.Measurement``\\ s (source
  "wrist") so ``DualCamFuser`` keeps getting fresh points, and it also gives the
  DIRECT object − pinch offset ``rel_xy`` for a final grasp correction.

Layout (pure numpy core, fully tested without cv2 / Isaac):
  * geometry   ``predict_in_wrist``, ``scale_px``, ``lift_wrist``, ``rel_offset``,
               ``wrist_meas_cov`` (+ ``WristNoise``), ``finger_mask``,
               ``box_visible_fraction``, ``correct_truncated_centroid``.
  * identity   ``rgb_to_hsv``, ``hue_hist``, ``hist_similarity`` (Bhattacharyya).
  * trackers   protocol ``track(rgb, uv_pred, r_px, mask) -> (uv, score) | None``,
               ``start(rgb, uv, r_px, mask) -> bool``. ``NumpyColourTracker``
               (numpy, hue window) and ``WristBlobTracker`` (wraps
               ``perception.track.BlobTracker``; cv2 imported lazily in __init__).
  * handoff    ``WristHandoff``: FAR → ACQUIRE → TRACK → LOST → ACQUIRE.

Conventions: wrist pose / quats / OpenGL camera axes as in ``interfaces/wrist_cam.py``.
Pixels: OpenCV (u right, v down); **pixel (row i, col j) has centre (u=j, v=i)**,
the convention of cv2 centroids fed to ``PinholeCamera.lift`` in estimator.py. A
possible half-pixel offset vs Isaac's renderer is folded into ``WristNoise.uv_bias_px``
(to be measured, see that docstring).

Never uses sim ground truth: ``plane_z`` (object-centre height) comes from the
static tracker / depth latch, the radius from the static / pointing box.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from interfaces.state import ObjectState
from interfaces.wrist_cam import (
    WristMount,
    edge_margin_px,
    project_points,
    quat_wxyz_to_rotmat,
    wrist_cam_pose_world,
)
from perception.fusion import Measurement, lift_plane, measurement_cov, pixel_jacobian_plane

# Franka fingers in the TCP frame (m): copy of ``perception.estimator.HAND_BOXES_M[0]``
# (+z flange → fingertips, fingers open along y). Copied, not imported, because
# estimator.py imports cv2 at module load; ``tests/test_wrist_measure.py`` parses
# estimator.py and fails if the two drift apart.
FINGER_BOX_TCP_M = ((-0.035, 0.035), (-0.055, 0.055), (-0.055, 0.005))
# Full pad-to-pad gap when open: 2 × robot.gripper_open (0.04, sim/cfg/collect.yaml).
OPEN_GAP_M = 0.08

FAR, ACQUIRE, TRACK, LOST = "FAR", "ACQUIRE", "TRACK", "LOST"


# ============================================================================ geometry
def _pose_R(ee_pos, ee_quat_wxyz, mount: WristMount) -> tuple[np.ndarray, np.ndarray]:
    pos, q = wrist_cam_pose_world(ee_pos, ee_quat_wxyz, mount)
    return pos, quat_wxyz_to_rotmat(q)


def predict_in_wrist(
    p_world: np.ndarray, ee_pos: np.ndarray, ee_quat_wxyz: np.ndarray, mount: WristMount
) -> tuple[np.ndarray, float, float]:
    """World point → ``(uv (2,), depth m, margin_px)`` in the wrist image.

    ``margin_px`` = distance to the nearest image edge (negative = outside). Behind
    the camera: uv NaN, margin −inf.
    """
    pose = wrist_cam_pose_world(ee_pos, ee_quat_wxyz, mount)
    uv, d = project_points(np.asarray(p_world, dtype=np.float64).reshape(1, 3), pose, mount)
    uv = uv[0]
    margin = float(edge_margin_px(uv, mount)[0]) if np.all(np.isfinite(uv)) else -np.inf
    return uv, float(d[0]), margin


def scale_px(radius_m: float, depth_m: float, mount: WristMount) -> float:
    """Object half-size in pixels: fx · r / d (crop / template / gate size)."""
    return float(mount.fx) * float(radius_m) / max(float(depth_m), 1e-6)


def lift_wrist(uv, plane_z: float, ee_pos, ee_quat_wxyz, mount: WristMount) -> np.ndarray:
    """Wrist pixel → world XY where its ray meets z = ``plane_z`` (``fusion.lift_plane``).

    The camera pose comes from the robot (TCP pose + mount), so a robot pose error
    moves this point 1:1. Use ``rel_offset`` for the pose-free object − pinch offset.
    """
    pos, R = _pose_R(ee_pos, ee_quat_wxyz, mount)
    return lift_plane(pos, R, mount.fx, mount.fy, mount.cx, mount.cy, uv, plane_z)


def rel_offset(
    uv,
    plane_z: float,
    ee_pos,
    ee_quat_wxyz,
    mount: WristMount,
    *,
    depth_m: float | None = None,
) -> np.ndarray:
    """Object − TCP pinch point, world XY axes, built only from the hand chain.

    rel = R_ee·(cam_m − tcp_m)  [camera relative to TCP, rotation only]
          + s · R_wc·ray(u, v)  [object relative to camera]
    ``ee_pos`` never enters except through the ray length s:
      * ``depth_m`` given (object-centre depth along the optical axis, e.g. wrist
        depth image + radius): s = depth → **any** robot translation error cancels
        (x, y and z).
      * else s from the plane: s = (plane_z − cam_z) / d_z. A robot XY translation
        error cancels exactly; a robot Z error δz leaks as δz · d_xy/d_z (the ray
        slope, ``pixel_jacobian_plane`` g), because ``plane_z`` is a world height.
    A robot ROTATION error does not cancel (it turns both terms); fold it into
    ``WristNoise.calib_sigma``.
    """
    R_ee = quat_wxyz_to_rotmat(ee_quat_wxyz)
    pos, R_wc = _pose_R(ee_pos, ee_quat_wxyz, mount)
    u, v = (float(x) for x in np.asarray(uv, dtype=np.float64).reshape(2))
    ray_c = np.array([(u - mount.cx) / mount.fx, -(v - mount.cy) / mount.fy, -1.0])
    d = R_wc @ ray_c
    cam_rel_tcp = R_ee @ (np.asarray(mount.pos_m, np.float64) - np.asarray(mount.tcp_offset_m, np.float64))
    if depth_m is not None:
        s = float(depth_m)  # ray_c has unit optical-axis component
    else:
        if abs(d[2]) < 1e-12:
            raise ValueError("ray is parallel to the plane")
        s = (float(plane_z) - pos[2]) / d[2]
    if s <= 0:
        raise ValueError("object is behind the camera along this ray")
    return cam_rel_tcp[:2] + s * d[:2]


@dataclass(frozen=True)
class WristNoise:
    """Wrist measurement noise + bias. ALL DEFAULTS ARE PLACEHOLDERS (2026-12-19).

    Measure on server recordings that log the post-step wrist pose + ``point_box_wrist``:
      pix_sigma    (px) tracker centre noise: std of (tracked uv − point_box_wrist uv)
                   after removing the mean, on frames with visible_fraction ≥ 0.8.
      uv_bias_px   (px) mean of that residual (silhouette vs projected centre, and the
                   half-pixel convention); subtracted before lifting.
      centroid_dz_m (m) height above the object centre at which the blob centroid is
                   lifted (top face seen from above: > 0). Fit by least squares of
                   lift(uv_tracked, plane_z + dz) vs object xy on held-out episodes.
      pose_sigma   (m) robot TCP position error (sim ≈ 0; hardware: encoder/kinematics).
      calib_sigma  (m on the table) mount/intrinsic error: residual of lift(point_box_wrist)
                   vs object xy with the reconstructed pose, per tilt.
      t_sigma      (s) wrist capture-time error vs the static stamp (sim: same step → 0).
      z_sigma      (m) error of ``plane_z`` (static ``box_centre_z`` / depth latch vs truth).
    """

    pix_sigma: float = 1.5
    pose_sigma: float = 0.002
    calib_sigma: float = 0.001
    t_sigma: float = 0.002
    z_sigma: float = 0.003
    uv_bias_px: tuple[float, float] = (0.0, 0.0)
    centroid_dz_m: float = 0.0


def wrist_meas_cov(
    uv,
    plane_z: float,
    ee_pos,
    ee_quat_wxyz,
    mount: WristMount,
    *,
    pix_sigma: float = 1.5,
    conf: float = 1.0,
    pose_sigma: float = 0.002,
    calib_sigma: float = 0.001,
    t_sigma: float = 0.002,
    v_xy=None,
    z_sigma: float = 0.003,
    return_terms: bool = False,
):
    """2×2 world covariance (m²) of one wrist point via ``fusion.measurement_cov``.

    pixel = J σ² Jᵀ / conf² with J = ``pixel_jacobian_plane`` (≈ depth/fx · I for a
    straight-down view at the principal point), robot = pose_sigma² I, calib,
    timing (σ_t² v vᵀ), plane (σ_z² g gᵀ, g = ray slope — NOT small at the bottom of
    a tilt-0 image). Defaults are placeholders: see ``WristNoise``. Pass
    ``pose_sigma=0`` for the covariance of ``rel_offset`` (pose error cancels).
    """
    pos, R = _pose_R(ee_pos, ee_quat_wxyz, mount)
    J, g, _ = pixel_jacobian_plane(pos, R, mount.fx, mount.fy, uv, plane_z, cx=mount.cx, cy=mount.cy)
    return measurement_cov(
        J_uv=J,
        pixel_sigma_px=pix_sigma,
        confidence=conf,
        calib_sigma_m=calib_sigma,
        robot_pose_sigma_m=pose_sigma,
        timing_sigma_s=t_sigma,
        v_hat=v_xy,
        plane_sigma_z_m=z_sigma,
        g_z=g,
        return_terms=return_terms,
    )


# ----------------------------------------------------------------------------- finger mask
def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain, CCW, (k,2). Degenerate input returns what it can."""
    p = np.unique(np.asarray(pts, dtype=np.float64).reshape(-1, 2), axis=0)
    if len(p) < 3:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper: list[np.ndarray] = []
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _raster_convex(hull: np.ndarray, h: int, w: int) -> np.ndarray:
    """bool (h,w): pixel centres (u=j, v=i) inside a CCW convex polygon."""
    out = np.zeros((h, w), dtype=bool)
    if len(hull) < 3:
        return out
    u0, v0 = np.floor(hull.min(axis=0)).astype(int)
    u1, v1 = np.ceil(hull.max(axis=0)).astype(int)
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, w - 1), min(v1, h - 1)
    if u1 < u0 or v1 < v0:
        return out
    vv, uu = np.mgrid[v0 : v1 + 1, u0 : u1 + 1].astype(np.float64)
    inside = np.ones(uu.shape, dtype=bool)
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        inside &= (b[0] - a[0]) * (vv - a[1]) - (b[1] - a[1]) * (uu - a[0]) >= 0
    out[v0 : v1 + 1, u0 : u1 + 1] = inside
    return out


def finger_boxes_tcp(gripper_width: float | None = None) -> list[np.ndarray]:
    """Two finger boxes (each (2,3): rows lo/hi xyz) in the TCP frame.

    ``FINGER_BOX_TCP_M`` spans the full OPEN width (y ±0.055 = open half-gap 0.04 +
    0.015 finger) as ONE solid box, which would also cover the object between the
    pads. So it is split: finger s ∈ {−1, +1} occupies |y| ∈ [w/2, w/2 + t] with
    t = 0.055 − 0.04 = 0.015 m and w = ``gripper_width`` (pad-to-pad gap, m;
    None = open, 0.08). x and z extents are the padded box as is (padding kept:
    the real finger is ~2 cm wide in x, the box 7 cm), so the mask is conservative.
    """
    (x0, x1), (_, y1), (z0, z1) = FINGER_BOX_TCP_M
    t = y1 - 0.5 * OPEN_GAP_M
    half = 0.5 * (OPEN_GAP_M if gripper_width is None else max(float(gripper_width), 0.0))
    return [
        np.array([[x0, half, z0], [x1, half + t, z1]]),
        np.array([[x0, -half - t, z0], [x1, -half, z1]]),
    ]


def _box_corners(box: np.ndarray) -> np.ndarray:
    lo, hi = box
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _clip_near(corners_t: np.ndarray, pc: np.ndarray, near: float) -> np.ndarray:
    """Camera-frame (OpenGL) box points with depth ≥ near: kept corners + the points
    where box edges cross the near plane. Edges = corner pairs differing in one TCP axis."""
    depth = -pc[:, 2]
    keep = [pc[k] for k in range(len(pc)) if depth[k] >= near]
    for a in range(8):
        for b in range(a + 1, 8):
            if np.count_nonzero(corners_t[a] != corners_t[b]) != 1:
                continue  # not a box edge
            da, db = depth[a] - near, depth[b] - near
            if da * db < 0:
                s = da / (da - db)
                keep.append(pc[a] + s * (pc[b] - pc[a]))
    return np.array(keep).reshape(-1, 3)


def _finger_mask_from_pose(
    mount: WristMount,
    gripper_width: float | None,
    ee_pos=None,
    ee_quat_wxyz=None,
) -> np.ndarray:
    """Uncached finger mask through the full WORLD chain: finger corners TCP → world
    (ee pose) → camera (``wrist_cam_pose_world``). Any ee pose gives the same mask
    (``finger_mask`` caches the identity-pose result; tested)."""
    ee_pos = np.zeros(3) if ee_pos is None else np.asarray(ee_pos, np.float64).reshape(3)
    ee_quat_wxyz = np.array([1.0, 0, 0, 0]) if ee_quat_wxyz is None else np.asarray(ee_quat_wxyz, np.float64)
    R_ee = quat_wxyz_to_rotmat(ee_quat_wxyz)
    pos, R_wc = _pose_R(ee_pos, ee_quat_wxyz, mount)
    near = max(float(mount.near_m), 1e-3)
    mask = np.zeros((mount.height, mount.width), dtype=bool)
    for box in finger_boxes_tcp(gripper_width):
        corners_t = _box_corners(box)
        world = ee_pos + corners_t @ R_ee.T
        pc = _clip_near(corners_t, (world - pos) @ R_wc, near)
        if len(pc) == 0:
            continue
        d = -pc[:, 2]
        uv = np.column_stack([mount.cx + mount.fx * pc[:, 0] / d, mount.cy - mount.fy * pc[:, 1] / d])
        uv = np.round(uv, 6)  # pose-independent ties on pixel centres (float noise ~1e-12 px)
        mask |= _raster_convex(_convex_hull(uv), mount.height, mount.width)
    return mask


_MASK_CACHE: dict[tuple, np.ndarray] = {}


def _mount_key(mount: WristMount) -> tuple:
    return tuple(
        tuple(np.asarray(v, np.float64).ravel().tolist()) if isinstance(v, np.ndarray) else v
        for v in dataclasses.astuple(mount)
    )


def finger_mask(mount: WristMount, gripper_width: float | None = None) -> np.ndarray:
    """bool (H, W) wrist-image pixels covered by the two Franka fingers.

    CONSTANT in the camera frame (fingers and camera are both fixed to the hand),
    so it is computed once per (mount, width rounded to 1 mm) and cached; the
    returned array is read-only. Points behind the near plane are clipped.
    """
    wkey = None if gripper_width is None else round(float(gripper_width), 3)
    key = (_mount_key(mount), wkey)
    m = _MASK_CACHE.get(key)
    if m is None:
        m = _finger_mask_from_pose(mount, wkey)
        m.setflags(write=False)
        _MASK_CACHE[key] = m
    return m


# A lost track can predict a huge box / radius. Building that grid OOMs
# (scout dual_cv: 137681×137680). Real boxes on 480×360 stay far below this.
_MAX_GRID_SPAN = 4096


def _visible_grid(h: int, w: int, mask: np.ndarray | None, u0: int, u1: int, v0: int, v1: int):
    """Index grids over [v0,v1]×[u0,u1] (may exceed the image) + in-image & unmasked flags.

    Empty grids when the window is inverted or wider than ``_MAX_GRID_SPAN``.
    """
    if u1 < u0 or v1 < v0 or (u1 - u0) > _MAX_GRID_SPAN or (v1 - v0) > _MAX_GRID_SPAN:
        z = np.zeros((0,), dtype=np.int64)
        return z, z, z.astype(bool)
    vv, uu = np.mgrid[v0 : v1 + 1, u0 : u1 + 1]
    inimg = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
    vis = inimg.copy()
    if mask is not None:
        vis[inimg] &= ~mask[vv[inimg], uu[inimg]]
    return uu, vv, vis


def box_visible_fraction(box, mask: np.ndarray, *, image_shape: tuple[int, int] | None = None) -> float:
    """Share of the object box ``[u, v, half_w, half_h]`` px that is in the image AND
    not under ``mask``. Out-of-image box pixels count as NOT visible. NaN for a
    non-finite box. ``image_shape`` defaults to ``mask.shape``.
    """
    b = np.asarray(box, dtype=np.float64).reshape(-1)
    if b.size < 4 or not np.all(np.isfinite(b[:4])):
        return float("nan")
    h, w = image_shape if image_shape is not None else mask.shape[:2]
    u0, u1 = int(np.ceil(b[0] - b[2])), int(np.floor(b[0] + b[2]))
    v0, v1 = int(np.ceil(b[1] - b[3])), int(np.floor(b[1] + b[3]))
    if u1 < u0 or v1 < v0:
        return float("nan")
    # Huge / exploded boxes count as not visible (do not allocate the grid).
    if (u1 - u0) > _MAX_GRID_SPAN or (v1 - v0) > _MAX_GRID_SPAN:
        return 0.0
    _, _, vis = _visible_grid(h, w, mask, u0, u1, v0, v1)
    return float(vis.mean()) if vis.size else float("nan")


def _disk_visible(uv, r: float, h: int, w: int, mask: np.ndarray | None):
    u, v = float(uv[0]), float(uv[1])
    u0, u1 = int(np.ceil(u - r)), int(np.floor(u + r))
    v0, v1 = int(np.ceil(v - r)), int(np.floor(v + r))
    uu, vv, vis = _visible_grid(h, w, mask, u0, u1, v0, v1)
    disk = (uu - u) ** 2 + (vv - v) ** 2 <= r * r
    return uu[disk], vv[disk], vis[disk]


def disk_visible_fraction(uv, r_px: float, mask: np.ndarray | None, shape: tuple[int, int]) -> float:
    """Share of a disk of radius ``r_px`` at ``uv`` in the image and not masked."""
    if not np.all(np.isfinite(uv)) or not np.isfinite(r_px) or r_px <= 0:
        return float("nan")
    if float(r_px) > _MAX_GRID_SPAN:
        return 0.0
    _, _, vis = _disk_visible(uv, r_px, shape[0], shape[1], mask)
    return float(vis.mean()) if vis.size else float("nan")


def correct_truncated_centroid(
    uv_obs, r_px: float, mask: np.ndarray | None, shape: tuple[int, int], iters: int = 6
) -> np.ndarray:
    """Centre of a disk whose VISIBLE part (in image, not masked) has centroid ``uv_obs``.

    A blob cut by the image edge or the finger mask has its centroid pulled toward
    the visible side. Model the object as a disk of the known radius (``scale_px``)
    and solve c such that centroid(visible disk at c) = uv_obs by fixed-point
    iteration c ← c + (uv_obs − m(c)). Unchanged when the disk is fully visible.
    Disk model: exact for spheres/fruit seen from above, approximate for a cube.
    """
    c = np.asarray(uv_obs, dtype=np.float64).reshape(2).copy()
    obs = c.copy()
    h, w = shape
    for _ in range(iters):
        uu, vv, vis = _disk_visible(c, r_px, h, w, mask)
        if vis.sum() < 5 or vis.all():
            break
        m = np.array([uu[vis].mean(), vv[vis].mean()])
        step = obs - m
        c = c + step
        if np.hypot(*step) < 0.02:
            break
    return c


# ============================================================================ identity
def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB (…,3) uint8 or float in [0,1] → HSV float, h ∈ [0,1), s, v ∈ [0,1]."""
    a = np.asarray(rgb)[..., :3]
    x = a.astype(np.float64) / 255.0 if a.dtype == np.uint8 or a.max(initial=0) > 1.0 else a.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(axis=-1)
    mn = x.min(axis=-1)
    c = mx - mn
    safe = np.where(c > 0, c, 1.0)
    h = np.where(mx == r, ((g - b) / safe) % 6.0, np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    h = np.where(c > 0, h / 6.0, 0.0) % 1.0
    s = np.where(mx > 0, c / np.where(mx > 0, mx, 1.0), 0.0)
    return np.stack([h, s, mx], axis=-1)


def hue_hist(
    hsv: np.ndarray,
    sel: np.ndarray | None = None,
    *,
    n_hue: int = 16,
    n_grey: int = 4,
    s_min: float = 0.25,
    v_min: float = 0.15,
    min_px: int = 10,
) -> np.ndarray | None:
    """Normalised colour statistic: ``n_hue`` soft (circular, linear-interpolated) hue
    bins for coloured pixels (s ≥ s_min, v ≥ v_min) + ``n_grey`` value bins for the
    rest (hue meaningless there: white egg, grey). None with < ``min_px`` pixels.
    """
    hsv = np.asarray(hsv, dtype=np.float64)
    px = hsv.reshape(-1, 3) if sel is None else hsv[np.asarray(sel, dtype=bool)]
    if len(px) < min_px:
        return None
    h, s, v = px[:, 0], px[:, 1], px[:, 2]
    col = (s >= s_min) & (v >= v_min)
    out = np.zeros(n_hue + n_grey)
    x = h[col] * n_hue - 0.5
    lo = np.floor(x).astype(int)
    fr = x - lo
    np.add.at(out, lo % n_hue, 1.0 - fr)
    np.add.at(out, (lo + 1) % n_hue, fr)
    gb = np.minimum((v[~col] * n_grey).astype(int), n_grey - 1)
    np.add.at(out, n_hue + gb, 1.0)
    return out / out.sum()


def hist_similarity(p: np.ndarray | None, q: np.ndarray | None) -> float:
    """Bhattacharyya coefficient Σ √(p q) ∈ [0, 1] (1 = same colours); 0 if missing."""
    if p is None or q is None:
        return 0.0
    return float(np.sum(np.sqrt(np.asarray(p) * np.asarray(q))))


def seed_identity(rgb_static: np.ndarray, box_px, *, disk_frac: float = 0.7) -> np.ndarray | None:
    """Colour statistic of the pointed object from the STATIC image at seed time.

    Inner disk of radius ``disk_frac`` · min(half_w, half_h) around the box centre
    (box corners are table). This is the only thing carried from the static view
    to the wrist: never a template image (different view and scale).
    """
    u, v, hw, hh = (float(x) for x in np.asarray(box_px, dtype=np.float64).reshape(4))
    img = np.asarray(rgb_static)
    r = max(disk_frac * min(hw, hh), 1.5)
    uu, vv, vis = _disk_visible((u, v), r, img.shape[0], img.shape[1], None)
    if not vis.any():
        return None
    return hue_hist(rgb_to_hsv(img[vv[vis], uu[vis]]))


def candidate_hist(
    rgb: np.ndarray, uv, r_px: float, mask: np.ndarray | None, *, disk_frac: float = 0.7
) -> np.ndarray | None:
    """Same statistic on the wrist candidate (inner disk, finger pixels excluded)."""
    img = np.asarray(rgb)
    uu, vv, vis = _disk_visible(uv, max(disk_frac * r_px, 1.5), img.shape[0], img.shape[1], mask)
    if not vis.any():
        return None
    return hue_hist(rgb_to_hsv(img[vv[vis], uu[vis]]))


# ============================================================================ trackers
class WristTracker(Protocol):
    def start(self, rgb: np.ndarray, uv: np.ndarray, r_px: float, mask: np.ndarray | None) -> bool: ...

    def track(
        self, rgb: np.ndarray, uv_pred: np.ndarray, r_px: float, mask: np.ndarray | None
    ) -> tuple[np.ndarray, float] | None: ...


class NumpyColourTracker:
    """Pure-numpy hue-window tracker (fallback + makes the whole path testable here).

    start: learn the object's colour in an inner disk at ``uv`` (coloured → circular
    mean hue; mostly unsaturated → value window) and check the matched blob near
    ``uv`` is object-sized. track: matched, unmasked pixels within the search
    radius (``search_k`` · r_px, ≥ ``min_search_px``) → centroid, refined a few
    times on a 1.3 · r_px disk (locks onto the blob nearest the prediction). Masked
    pixels never count. score = min(a, 1/a), a = matched area / expected visible area.
    A same-hue object closer than ~1.3 r_px would bias it (no connected components).
    """

    def __init__(
        self,
        *,
        hue_tol: float = 0.045,
        s_min: float = 0.25,
        v_min: float = 0.15,
        grey_v_tol: float = 0.12,
        search_k: float = 2.0,
        min_search_px: float = 15.0,
        area_ok: tuple[float, float] = (0.3, 2.5),
        refine_iters: int = 4,
    ) -> None:
        self.hue_tol, self.s_min, self.v_min, self.grey_v_tol = hue_tol, s_min, v_min, grey_v_tol
        self.search_k, self.min_search_px = float(search_k), float(min_search_px)
        self.area_ok = area_ok
        self.refine_iters = int(refine_iters)
        self.mode: str | None = None
        self.hue_ref = self.v_ref = float("nan")

    def _match(self, hsv: np.ndarray) -> np.ndarray:
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        if self.mode == "hue":
            dh = np.abs((h - self.hue_ref + 0.5) % 1.0 - 0.5)
            return (dh <= self.hue_tol) & (s >= self.s_min) & (v >= self.v_min)
        return (s < self.s_min) & (np.abs(v - self.v_ref) <= self.grey_v_tol)

    def start(self, rgb, uv, r_px, mask) -> bool:
        img = np.asarray(rgb)
        hgt, wid = img.shape[:2]
        uu, vv, vis = _disk_visible(uv, max(0.7 * float(r_px), 1.5), hgt, wid, mask)
        if vis.sum() < 5:
            self.mode = None
            return False
        hsv = rgb_to_hsv(img[vv[vis], uu[vis]])
        col = (hsv[:, 1] >= self.s_min) & (hsv[:, 2] >= self.v_min)
        if col.mean() >= 0.5:
            ang = 2 * np.pi * hsv[col, 0]
            self.mode, self.hue_ref = "hue", float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi)) % 1.0)
        else:
            self.mode, self.v_ref = "grey", float(np.median(hsv[~col, 2]))
        if self.track(img, np.asarray(uv, np.float64), r_px, mask) is None:
            self.mode = None
            return False
        return True

    def track(self, rgb, uv_pred, r_px, mask):
        if self.mode is None or not np.all(np.isfinite(uv_pred)):
            return None
        img = np.asarray(rgb)
        hgt, wid = img.shape[:2]
        r = float(r_px)
        R = max(self.min_search_px, self.search_k * r)
        uu, vv, vis = _disk_visible(uv_pred, R, hgt, wid, mask)
        if vis.sum() < 5:
            return None
        uu, vv = uu[vis], vv[vis]
        hit = self._match(rgb_to_hsv(img[vv, uu]))
        if hit.sum() < 4:
            return None
        pu, pv = uu[hit].astype(np.float64), vv[hit].astype(np.float64)
        c = np.array([pu.mean(), pv.mean()])
        rr = 1.3 * r
        for _ in range(self.refine_iters):
            near = (pu - c[0]) ** 2 + (pv - c[1]) ** 2 <= rr * rr
            if near.sum() < 4:
                return None
            c = np.array([pu[near].mean(), pv[near].mean()])
        n = float(((pu - c[0]) ** 2 + (pv - c[1]) ** 2 <= rr * rr).sum())
        vis_c = disk_visible_fraction(c, r, mask, (hgt, wid))
        expected = np.pi * r * r * max(vis_c, 1e-3)
        a = n / expected
        if not (self.area_ok[0] <= a <= self.area_ok[1]):
            return None
        return c, float(min(a, 1.0 / a))


def _apply_mask(rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Copy of ``rgb`` with masked pixels zeroed (black: never "object" for BlobTracker:
    "hist" learns black as rest, "colour"/"bright" need V > 50)."""
    img = np.ascontiguousarray(np.asarray(rgb)[..., :3]).copy()
    if mask is not None:
        img[np.asarray(mask, dtype=bool)] = 0
    return img


class WristBlobTracker:
    """``perception.track.BlobTracker`` on the wrist image (cv2, imported lazily here).

    * Mask: BlobTracker has no mask argument, so finger pixels are zeroed in a copy
      before every call (see ``_apply_mask``).
    * Seed: ``start`` at the predicted uv with r_px from ``scale_px``.
    * Gate scales with depth: gate_px = max(gate_min_px, gate_k · r_px) per call.
    * Scale: the object grows as the hand descends (depth halves → area ×4), which
      ``BlobTracker.step``'s fixed ``MAX_AREA_GROWTH × ref_area`` would reject, so
      ``track`` calls ``BlobTracker._nearest`` (private API) with the area bound
      rescaled by (r_px / r_px at start)². score = min(a, 1/a), a = area / scaled ref.
    """

    def __init__(self, gate_k: float = 1.5, gate_min_px: float = 15.0) -> None:
        from perception import track as _track  # lazy: cv2

        self._track_mod = _track
        self.bt = _track.BlobTracker(gate_px=gate_min_px)
        self.gate_k, self.gate_min_px = float(gate_k), float(gate_min_px)
        self._r0 = float("nan")

    def start(self, rgb, uv, r_px, mask) -> bool:
        self.bt.gate_px = max(self.gate_min_px, self.gate_k * float(r_px))  # start gate scales too
        ok = bool(self.bt.start(_apply_mask(rgb, mask), np.asarray(uv, np.float64), r_px=float(r_px)))
        self._r0 = float(r_px) if ok else float("nan")
        return ok

    def track(self, rgb, uv_pred, r_px, mask):
        bt = self.bt
        if bt.mode is None or bt.ref_area is None or not np.isfinite(self._r0):
            return None
        grow = (float(r_px) / self._r0) ** 2
        ref = bt.ref_area * grow
        gate = max(self.gate_min_px, self.gate_k * float(r_px))
        hit = bt._nearest(
            _apply_mask(rgb, mask),
            bt.mode,
            np.asarray(uv_pred, np.float64),
            gate_px=gate,
            area_range=(0.0, self._track_mod.MAX_AREA_GROWTH * ref),
        )
        if hit is None:
            return None
        uv, area = hit
        a = float(area) / max(ref, 1e-9)
        return np.asarray(uv, np.float64), float(min(a, 1.0 / a)) if a > 0 else 0.0


# ============================================================================ handoff
@dataclass(frozen=True)
class HandoffParams:
    """WristHandoff thresholds. Geometry ones from the 688-episode analysis; the
    identity / visibility / gate ones are PLACEHOLDERS to be measured (report)."""

    margin_px: float = 30.0  # ACQUIRE: predicted centre this far inside the image
    d_min: float = 0.05  # ACQUIRE: centre depth window (m)
    d_max: float = 0.35
    handoff_gap_m: float = 0.20  # ACQUIRE: |object − TCP| ≤ this, or static hand-gated
    acquire_on_static_loss: bool = True  # ...or no static measurement this frame
    lost_after: int = 5  # TRACK → LOST after this many consecutive misses
    lost_margin_px: float = 0.0  # TRACK → LOST at once when the prediction leaves the image
    min_visible: float = 0.3  # no measurement below this visible fraction
    init_min_visible: float = 0.5  # template init needs this much of the predicted box visible
    id_thresh: float = 0.5  # Bhattacharyya: init
    id_track_thresh: float = 0.4  # Bhattacharyya: every TRACK frame
    require_identity: bool = True  # no seed_identity → never initialise
    confirm_frames: int = 2  # consecutive agreeing frames before TRACK (wrong-object guard; costs 1 frame)
    gate_min_px: float = 12.0  # |uv − uv_pred| gate = max(min, k·r_px) + σ_k·σ_pred_px
    gate_r_k: float = 1.0
    gate_sigma_k: float = 3.0
    gate_max_px: float = 150.0
    truncation_correct: bool = True  # see correct_truncated_centroid


@dataclass
class WristResult:
    """One frame of the wrist path (log every field)."""

    measurement: Measurement | None
    state: str
    margin_px: float
    visible_fraction: float
    reason: str
    uv: np.ndarray | None = None
    uv_pred: np.ndarray | None = None
    depth_m: float = float("nan")
    gap_m: float = float("nan")
    r_px: float = float("nan")
    score: float = float("nan")
    id_score: float = float("nan")
    rel_cov: np.ndarray | None = None

    def diag(self) -> dict[str, float]:
        m = self.measurement
        return {
            "wrist_state": float([FAR, ACQUIRE, TRACK, LOST].index(self.state)),
            "wrist_measurement_valid": float(m is not None),
            "wrist_confidence": float(m.confidence) if m is not None else 0.0,
            "wrist_margin_px": float(self.margin_px),
            "wrist_visible_fraction": float(self.visible_fraction),
            "wrist_depth_m": float(self.depth_m),
            "wrist_gap_m": float(self.gap_m),
            "wrist_id_score": float(self.id_score),
        }


class WristHandoff:
    """Static → wrist handoff state machine (numpy; tracker injected).

    FAR      static only. → ACQUIRE when ``_acquire_ok`` (see ``HandoffParams``).
    ACQUIRE  each frame: tracker.start at the predicted uv, then track; TRACK when the
             predicted location (gate), the identity (hue histogram vs the static
             seed) and the visibility (finger mask + image edges) all agree for
             ``confirm_frames``. Back to FAR when the conditions stop holding.
    TRACK    tracker every frame, gated around the fused prediction; identity
             re-checked; a measurement when visible_fraction ≥ min_visible.
             → LOST after ``lost_after`` misses, or at once when the prediction
             leaves the image.
    LOST     no wrist measurement (fuser coasts / static fallback). → ACQUIRE
             (fresh template) when the conditions hold again.
    """

    def __init__(
        self,
        mount: WristMount,
        tracker: WristTracker | None = None,
        *,
        params: HandoffParams | None = None,
        noise: WristNoise | None = None,
    ) -> None:
        self.mount = mount
        self.tracker = tracker if tracker is not None else NumpyColourTracker()
        self.p = params or HandoffParams()
        self.noise = noise or WristNoise()
        self.id_ref: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        self.state = FAR
        self.misses = 0
        self.confirm = 0
        self.n_init = 0
        self.n_lost = 0

    def seed_identity(self, rgb_static: np.ndarray, box_px) -> np.ndarray | None:
        """Call once at pointing-seed time with the static image + pointing box."""
        self.id_ref = seed_identity(rgb_static, box_px)
        return self.id_ref

    # ------------------------------------------------------------------ helpers
    def _acquire_ok(self, uv, depth, margin, gap, static_ok, static_gated) -> tuple[bool, str]:
        p = self.p
        if not np.all(np.isfinite(uv)):
            return False, "behind_camera"
        if margin < p.margin_px:
            return False, "margin"
        if not (p.d_min <= depth <= p.d_max):
            return False, "depth"
        if gap <= p.handoff_gap_m:
            return True, "gap"
        if static_gated:
            return True, "static_hand_gated"
        if p.acquire_on_static_loss and not static_ok:
            return True, "static_lost"
        return False, "far"

    def _gate_px(self, r_px: float, depth: float, state: ObjectState) -> float:
        p = self.p
        Pp = np.asarray(state.covariance, np.float64)[np.ix_([0, 1], [0, 1])]
        sig = float(np.sqrt(max(np.linalg.eigvalsh(Pp).max(), 0.0)))
        sig_px = self.mount.fx * sig / max(depth, 1e-3)
        return float(min(max(p.gate_min_px, p.gate_r_k * r_px) + p.gate_sigma_k * sig_px, p.gate_max_px))

    def _measure(self, t, uv_obs, r_px, mask, plane_z, ee_pos, ee_quat, score, v_xy):
        """(Measurement | None, uv used, visible fraction, reason, rel_cov)."""
        shape = (self.mount.height, self.mount.width)
        uv = np.asarray(uv_obs, np.float64)
        if self.p.truncation_correct:
            uv = correct_truncated_centroid(uv, r_px, mask, shape)
        vis = box_visible_fraction([uv[0], uv[1], r_px, r_px], mask, image_shape=shape)
        if not (vis >= self.p.min_visible):
            return None, uv, vis, "occluded", None
        n = self.noise
        uv_l = uv - np.asarray(n.uv_bias_px, np.float64)
        z = float(plane_z) + float(n.centroid_dz_m)
        conf = float(np.clip(score, 0.0, 1.0)) * float(vis)
        try:
            xy = lift_wrist(uv_l, z, ee_pos, ee_quat, self.mount)
            rel = rel_offset(uv_l, z, ee_pos, ee_quat, self.mount)
            kw = {"pix_sigma": n.pix_sigma, "conf": conf, "calib_sigma": n.calib_sigma, "t_sigma": n.t_sigma,
                      "v_xy": v_xy, "z_sigma": n.z_sigma}
            cov = wrist_meas_cov(uv_l, z, ee_pos, ee_quat, self.mount, pose_sigma=n.pose_sigma, **kw)
            rel_cov = wrist_meas_cov(uv_l, z, ee_pos, ee_quat, self.mount, pose_sigma=0.0, **kw)
        except ValueError:
            return None, uv, vis, "lift_failed", None
        m = Measurement(t=t, xy=xy, cov=cov, source="wrist", confidence=conf, rel_xy=rel)
        return m, uv, vis, "ok", rel_cov

    # ------------------------------------------------------------------ main
    def step(
        self,
        *,
        t: float,
        rgb: np.ndarray,
        state: ObjectState | None,
        ee_pos,
        ee_quat_wxyz,
        plane_z: float,
        radius_m: float,
        static_ok: bool = True,
        static_hand_gated: bool = False,
        gripper_width: float | None = None,
    ) -> WristResult:
        """One wrist frame captured at ``t``. ``state`` = latest fused ObjectState
        (predicted to ``t`` here at constant velocity, z replaced by ``plane_z``)."""
        mask = finger_mask(self.mount, gripper_width)
        nan = float("nan")
        if state is None:
            if self.state == TRACK:
                self._miss()
            return WristResult(None, self.state, nan, nan, "no_state")
        dt = float(t) - float(state.timestamp)
        p = np.asarray(state.position, np.float64) + np.asarray(state.velocity, np.float64) * dt
        p[2] = float(plane_z)
        ee_pos = np.asarray(ee_pos, np.float64)
        uv_pred, depth, margin = predict_in_wrist(p, ee_pos, ee_quat_wxyz, self.mount)
        gap = float(np.linalg.norm(p - ee_pos))
        r_px = scale_px(radius_m, depth, self.mount) if depth > 0 else nan
        shape = (self.mount.height, self.mount.width)
        vis_pred = (
            box_visible_fraction([uv_pred[0], uv_pred[1], r_px, r_px], mask, image_shape=shape)
            if np.isfinite(r_px)
            else nan
        )
        v_xy = np.asarray(state.velocity, np.float64)[:2]
        res = WristResult(None, self.state, margin, vis_pred, "", None, uv_pred, depth, gap, r_px)

        if self.state == TRACK:
            if not (margin >= self.p.lost_margin_px) or not (depth > self.mount.near_m):
                self._lose()
                res.state, res.reason = self.state, "left_image"
                return res
            self._track_frame(res, t, rgb, state, mask, plane_z, ee_pos, ee_quat_wxyz, v_xy)
            return res

        ok, why = self._acquire_ok(uv_pred, depth, margin, gap, static_ok, static_hand_gated)
        if not ok:
            if self.state == ACQUIRE:
                self.state = FAR
            self.confirm = 0
            res.state, res.reason = self.state, why
            return res
        self.state = ACQUIRE
        res.state = ACQUIRE
        self._acquire_frame(res, t, rgb, state, mask, plane_z, ee_pos, ee_quat_wxyz, v_xy, why)
        return res

    def _miss(self) -> None:
        self.misses += 1
        if self.misses >= self.p.lost_after:
            self._lose()

    def _lose(self) -> None:
        self.state = LOST
        self.misses = 0
        self.confirm = 0
        self.n_lost += 1

    def _check(self, res, rgb, uv, r_px, mask, gate, thresh) -> str:
        """'' if the tracked uv passes gate + identity, else the reason."""
        if np.hypot(*(np.asarray(uv) - res.uv_pred)) > gate:
            return "gate"
        if self.p.require_identity or self.id_ref is not None:
            res.id_score = hist_similarity(self.id_ref, candidate_hist(rgb, uv, r_px, mask))
            if res.id_score < thresh:
                return "identity" if self.id_ref is not None else "no_identity_ref"
        return ""

    def _acquire_frame(self, res, t, rgb, state, mask, plane_z, ee_pos, ee_quat, v_xy, why) -> None:
        r_px = res.r_px
        if self.p.require_identity and self.id_ref is None:
            res.reason = "no_identity_ref"
            return
        if not (res.visible_fraction >= self.p.init_min_visible):
            self.confirm = 0
            res.reason = "occluded_pred"
            return
        if not self.tracker.start(rgb, res.uv_pred, r_px, mask):
            self.confirm = 0
            res.reason = "start_failed"
            return
        hit = self.tracker.track(rgb, res.uv_pred, r_px, mask)
        if hit is None:
            self.confirm = 0
            res.reason = "no_blob"
            return
        uv, score = hit
        res.uv, res.score = np.asarray(uv, np.float64), float(score)
        bad = self._check(res, rgb, uv, r_px, mask, self._gate_px(r_px, res.depth_m, state), self.p.id_thresh)
        if bad:
            self.confirm = 0
            res.reason = bad
            return
        self.confirm += 1
        if self.confirm < self.p.confirm_frames:
            res.reason = "confirming"
            return
        self.state, self.misses, self.confirm = TRACK, 0, 0
        self.n_init += 1
        res.state = TRACK
        m, uv_c, vis, reason, rel_cov = self._measure(t, uv, r_px, mask, plane_z, ee_pos, ee_quat, score, v_xy)
        res.measurement, res.uv, res.visible_fraction, res.rel_cov = m, uv_c, vis, rel_cov
        res.reason = f"init({why})" if m is not None else reason

    def _track_frame(self, res, t, rgb, state, mask, plane_z, ee_pos, ee_quat, v_xy) -> None:
        r_px = res.r_px
        hit = self.tracker.track(rgb, res.uv_pred, r_px, mask)
        if hit is None:
            self._miss()
            res.state, res.reason = self.state, "no_blob"
            return
        uv, score = hit
        res.uv, res.score = np.asarray(uv, np.float64), float(score)
        bad = self._check(res, rgb, uv, r_px, mask, self._gate_px(r_px, res.depth_m, state), self.p.id_track_thresh)
        if bad:
            self._miss()
            res.state, res.reason = self.state, bad
            return
        m, uv_c, vis, reason, rel_cov = self._measure(t, uv, r_px, mask, plane_z, ee_pos, ee_quat, score, v_xy)
        res.uv, res.visible_fraction, res.rel_cov = uv_c, vis, rel_cov
        if m is None:
            self._miss()
            res.state, res.reason = self.state, reason
            return
        self.misses = 0
        res.measurement, res.reason = m, "ok"
