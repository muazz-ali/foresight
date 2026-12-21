"""PIPELINE STAGE: glue (camera picture in, ``ObjectState`` out).

Camera frames → ``ObjectState``: the drop-in for ``scene.get_object_state()``.
Output is the frozen message: ``position, velocity, covariance, timestamp, valid``.

Per frame: guess where the object is → tracker finds the blob → lift pixel to the
table → Kalman filter smooths it. No new maths lives here, only the wiring.

Wires detector-once + ``BlobTracker`` + ``PinholeCamera.lift`` + ``CVKalman``.
The policy pack is then built by the same ``interfaces.state.conditioning_vector``
the oracle uses, so the swap changes the source of the numbers and nothing else.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from interfaces.state import ObjectState
from perception.camera import PinholeCamera
from perception.kalman import CVKalman
from perception.track import BlobTracker

SEARCH_MARGIN_M = 0.03  # re-detect looks this far outside the object play area
MAX_HALF_WIDTH_M = 0.035  # cans / bottles / cups stand tall but are at most ~7 cm wide
# Franka hand as two boxes in the TCP frame (m; +z runs flange → fingertips, fingers open
# along y): fingers (open or shut), then the palm. Padded: overlays on smoke demos.
HAND_BOXES_M = (
    ((-0.035, 0.035), (-0.055, 0.055), (-0.055, 0.005)),
    ((-0.035, 0.035), (-0.105, 0.105), (-0.13, -0.045)),
)

HAND_GATE_R = 1.0  # gate when the hull is within this × the object's pixel radius of its centre


def hand_polygons(camera: PinholeCamera, tcp_pos: np.ndarray, tcp_quat_wxyz: np.ndarray) -> list[np.ndarray]:
    """Static-cam pixel hulls of the hand boxes at this TCP pose (robot proprio, no object truth)."""
    R = Rotation.from_quat(np.asarray(tcp_quat_wxyz, dtype=np.float64), scalar_first=True).as_matrix()
    p = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    out = []
    for bx in HAND_BOXES_M:
        corners = np.array([[x, y, z] for x in bx[0] for y in bx[1] for z in bx[2]])
        uv = np.array([camera.project(p + R @ c) for c in corners], dtype=np.float32)
        out.append(cv2.convexHull(uv))
    return out


def box_centre_z(camera: PinholeCamera, box_px: np.ndarray, table_z: float) -> float:
    """Object-centre height from a static-cam box + the table plane (no sim truth).

    The box centre (u, v) is the projected object centre (pointing label), so the centre
    lies on that pixel's ray. Model the object as a cube of half-size h resting on the
    table (centre at table_z + h) and solve h so its projected box half-height = half_h.
    Table height is a calibrated scene constant. Measured on the 711 smoke demos (GT
    boxes, frame 0): bias -0.18 cm, |e| median 0.12 / max 0.68 cm (half_w px × range / fx
    rule: +0.61 cm bias, max 1.99 cm). Raises ValueError if the ray misses the table.
    """
    u, v, hw, hh = (float(x) for x in np.asarray(box_px, dtype=np.float64).reshape(4))
    lo, hi = 0.005, 0.055  # clamp tabletop object half-height to [5, 55] mm (prevents +97 mm outliers)
    for _ in range(30):  # projected half-height grows with h along the ray: bisection
        h = 0.5 * (lo + hi)
        c = np.r_[camera.lift((u, v), float(table_z) + h), float(table_z) + h]
        if camera.project_box(c, np.full(3, 2.0 * h))[3] > hh:
            hi = h
        else:
            lo = h
    return float(table_z) + 0.5 * (lo + hi)


class StaticCamEstimator:
    """Runs track → lift → filter once per camera frame. Call ``start`` once, then ``step``."""

    def __init__(
        self,
        camera: PinholeCamera,
        *,
        search_xy_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
        tracker: BlobTracker | None = None,
        kalman_kwargs: dict[str, Any] | None = None,
        # Mean (blob − projected centre) with the shadow-tolerant tracker:
        # (−0.51, +0.07) px at 0–30 cm/s, no speed trend (fit on AB_recordings_v4,
        # objects sliding flat; scored held-out on AB_recordings_v5).
        # ``_lift_xy`` does ``uv - uv_bias``, so negative bias recentres the blob.
        # The old 6 ms lead pulled back a blob that crept ahead in the hand's
        # shadow; with track.SHADOW_V_BINS that drift is gone, so lead = 0.
        uv_bias_px: tuple[float, float] | np.ndarray = (-0.51, 0.07),
        centroid_lead_s: float = 0.0,
    ) -> None:
        self.camera = camera
        self.search_xy_bounds = search_xy_bounds
        self.tracker = tracker or BlobTracker()
        self._kalman_kwargs = dict(kalman_kwargs or {})
        self.kf = CVKalman(**self._kalman_kwargs)
        self.plane_z = 0.0  # height (m) of the object centre; set in ``start``
        self._uv_last: np.ndarray | None = None  # last pixel we trusted
        self.last_uv: np.ndarray | None = None  # tracker output this frame (None = missed)
        self.last_lift_xy: np.ndarray | None = None  # corrected lift this frame (A5 / diag)
        self.n_redetects = 0
        self.last_gated = False  # this frame skipped: hand over the object (``step(hand=...)``)
        # Blob centre ≠ projected geometric centre (lit face / silhouette).
        # Defaults fitted on AB_recordings_v4 (see the constructor defaults).
        self.uv_bias_px = np.asarray(uv_bias_px, dtype=np.float64).reshape(2)
        # Optional pull-back along velocity (s) if a blob runs ahead; 0 by default.
        self.centroid_lead_s = float(centroid_lead_s)

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any], **kwargs: Any) -> StaticCamEstimator:
        """Static camera + object play area (``scene.object_xy_bounds``) from the sim yaml."""
        bounds = cfg["scene"].get("object_xy_bounds")
        return cls(
            PinholeCamera.from_cfg(cfg),
            search_xy_bounds=None if bounds is None else tuple(map(tuple, bounds)),
            **kwargs,
        )

    def start(self, rgb: np.ndarray, spawn_xyz: np.ndarray) -> bool:
        """Detector-once at the spawn pose; ``plane_z`` = object centre height.

        In sim the spawn pose stands in for an open-vocabulary detector (plan §3).
        It is used once; every later frame is pixels only.
        """
        self.kf = CVKalman(**self._kalman_kwargs)  # fresh filter for a fresh episode
        self.n_redetects = 0
        p = np.asarray(spawn_xyz, dtype=np.float64).reshape(3)
        self.plane_z = float(p[2])
        self._uv_last = self.camera.project(p)
        # Rough object size in pixels. Resting on the table, the centre height is
        # the half-height; a fruit is as wide as it is tall, a bottle is not.
        r_m = min(self.plane_z, MAX_HALF_WIDTH_M)
        r_px = self.camera.fx * r_m / float(np.linalg.norm(p - self.camera.position))
        # Tall objects: the upright axis, minus a half-width at each end, in pixels.
        up = np.array([0.0, 0.0, self.plane_z - r_m])
        seg = np.array([self.camera.project(p + up), self.camera.project(p - up)])
        return self.tracker.start(rgb, self._uv_last, r_px=r_px, seg=seg)

    def start_from_box(self, rgb: np.ndarray, box_px: np.ndarray, table_z: float) -> bool:
        """Detector-once from a pointing box ``[u, v, half_w, half_h]`` px; no sim truth.

        Seed pixel = box centre; tracker size from the box. ``plane_z`` from
        ``box_centre_z`` (table height is a calibrated scene constant, like hardware).
        """
        self.kf = CVKalman(**self._kalman_kwargs)
        self.n_redetects = 0
        u, v, hw, hh = (float(x) for x in np.asarray(box_px, dtype=np.float64).reshape(4))
        try:
            self.plane_z = box_centre_z(self.camera, box_px, table_z)
        except ValueError:  # box bottom at/above the horizon: not a table object
            return False
        self._uv_last = np.array([u, v])
        r_px = max(min(hw, hh), 2.0)  # same seed rule as policy/train_pointing.seed_args
        ext = max(hh - r_px, 0.0)
        return self.tracker.start(rgb, self._uv_last, r_px=r_px, seg=np.array([[u, v - ext], [u, v + ext]]))

    def _in_play_area(self, uv: np.ndarray) -> bool:
        """True if this pixel, lifted to the table, lands in the play area (+ small margin)."""
        if self.search_xy_bounds is None:
            return True
        (x0, x1), (y0, y1) = self.search_xy_bounds
        try:
            x, y = self.camera.lift(uv, self.plane_z)
        except ValueError:  # a wall or ceiling pixel (house scenes): never on the table
            return False
        m = SEARCH_MARGIN_M
        # Cast: numpy comparisons return np.bool_, and callers use ``is False``.
        return bool(x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m)

    def _lift_xy(self, uv: np.ndarray) -> np.ndarray:
        """Pixel → table XY with silhouette bias + short motion-lead pullback.

        Why: the hist blob is not the projected geometric centre, and it sits a
        little ahead along velocity. Callers use this instead of raw ``lift`` so
        the pack's XY stays inside the A5 2 mm bar. ``plane_z`` is still the
        object-centre height (the parallax correction).
        """
        u = np.asarray(uv, dtype=np.float64).reshape(2) - self.uv_bias_px
        xy = np.asarray(self.camera.lift(u, self.plane_z), dtype=np.float64).reshape(2)
        if self.kf.started and self.centroid_lead_s > 0.0 and self.kf.x is not None:
            xy = xy - np.asarray(self.kf.x[2:4], dtype=np.float64) * self.centroid_lead_s
        return xy

    def hand_occludes(self, uv: np.ndarray, hand: tuple[np.ndarray, np.ndarray]) -> bool:
        """True if the hand's pixel hull touches the object disk around ``uv`` (r from frame-0 blob)."""
        r = float(np.sqrt((self.tracker.ref_area or 0.0) / np.pi))
        pt = (float(uv[0]), float(uv[1]))
        return any(cv2.pointPolygonTest(h, pt, True) > -HAND_GATE_R * r for h in hand_polygons(self.camera, *hand))

    def step(
        self, rgb: np.ndarray, t: float, hand: tuple[np.ndarray, np.ndarray] | None = None
    ) -> ObjectState | None:
        """One camera frame at time ``t``. None until the object has been seen once.

        ``hand`` = (TCP position, quat wxyz) from robot proprio. When the hand's image hull
        touches the predicted object disk, the blob is only the uncovered part (its centre
        slides away from the hand: smoke demos, 2 → 10 mm median over the last 15 frames
        before close), so the frame is not measured and the filter coasts at constant
        velocity (Mode 2 targets slide at constant speed); ``valid`` as usual (≤ max_coast_s).
        """
        self.last_gated = False
        if hand is not None and self.kf.started:
            uv_pred = self.camera.project(np.r_[self.kf.predict_xy(t), self.plane_z])
            self.last_gated = self.hand_occludes(uv_pred, hand)
        # "Blind" = filter exists but ``valid`` is False (unseen too long).
        blind = self.kf.started and not self.kf.state(self.plane_z).valid
        if self.last_gated:
            uv = None
        elif blind:
            # Coast rule: past max_coast_s the old guess is stale — search the play area.
            uv = self.tracker.search(rgb, self._uv_last, self._in_play_area)
            if uv is not None:
                self.kf = CVKalman(**self._kalman_kwargs)  # fresh track: speed unknown
                self.n_redetects += 1
        else:
            # Normal case: filter predicts where the object is now (metres); project
            # that to a pixel so the tracker looks in the right spot.
            if self.kf.started:
                guess = self.kf.predict_xy(t)
                uv_guess = self.camera.project(np.r_[guess, self.plane_z])
            else:
                uv_guess = self._uv_last
            uv = self.tracker.step(rgb, uv_guess)
        self.last_uv = uv
        # Pixel → table point (metres). None means "not seen": the filter will coast.
        z = None if uv is None else self._lift_xy(uv)
        self.last_lift_xy = None if z is None else np.asarray(z, dtype=np.float64).copy()
        if uv is not None:
            self._uv_last = uv
        # shortcut: no time cap on a hand-gated coast; a long hover drifts by |v err|·t
        # (KF v̂ is 2–5 cm/s off after ~10 frames), cap it or fit v̂ longer if hovers fail.
        self.kf.step(t, z, keep_velocity=self.last_gated)
        return self.kf.state(self.plane_z) if self.kf.started else None
