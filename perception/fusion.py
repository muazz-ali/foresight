"""PIPELINE STAGE: dual-camera fusion (world XY points from any camera → p, v).

Why this file exists (DESIGN_V3 §2–3, evidence 2026-12-19, 72 episodes / 5 unseen houses):
  * The hand blocks the static camera for a median 0.667 s (p95 0.715 s) right
    before close; 72/72 episodes coasted past the Kalman ``max_coast_s`` at close.
    A second camera on the wrist must keep supplying fresh points.
  * On the same HSV points a 10–15 frame constant-velocity least-squares fit beat
    ``CVKalman`` at the last frame before close (median 3.29 vs 5.08 mm, velocity
    p95 1.31 vs 2.43 cm/s). So velocity comes from a **weighted CV fit on real
    timestamps**, never an acceleration fit; Kalman stays as comparison/fallback.

Per control frame the caller hands ``DualCamFuser.push`` zero or more
``Measurement``\\ s (static, wrist, anything), each with its own 2×2 world
covariance (``measurement_cov`` builds it from pixel / calibration / pose /
timing / plane-height terms). Steps:

  1. **Merge same instant first.** Points whose capture times differ by < 1 ms are
     one observation of the same object state; they are combined in information
     form (``merge_same_instant``) into ONE window point. Feeding them as two points
     would (a) count one instant twice, halving the reported variance of the
     velocity fit's time spread for free, and (b) treat errors as independent
     although both cameras share the robot/scene timing and the same physical
     instant (the object's true position is common to both). One merged point
     carries exactly the information of that instant.
  2. **Gate** every individual point, then the merged point, with Mahalanobis
     d² = rᵀ S⁻¹ r against the CV prediction at the capture time, S = predicted
     position cov + measurement cov (+ a small white-acceleration model-error
     term, ``gate_accel_psd``, so long coasts widen the gate). Threshold χ²₂(99%)
     = 9.21. Gating starts once the window holds ``min_frames`` points. Per-source
     first so one bad camera never drags a good one into a rejected merge.
     **Gating cannot fix a wrong-object initialisation**: once the window has
     locked onto the wrong object, the right object is the "outlier". That is the
     pointing / learned-tracker's job (re-point), not this filter's.
  3. **Fit** p, v by weighted least squares over the newest ``max_frames``
     accepted points (≥ ``min_frames`` for ``valid``), full 2×2 inverse-covariance
     weights, real timestamps, known ``accel_prior`` subtracted (never estimated).
     Covariance = (Hᵀ W H)⁻¹ propagated to ``t_now``.

Equations (per frame; θ = [p_x, p_y, v_x, v_y] at the reference time t_r = newest
accepted point time, τ_i = t_i − t_r, z_i = point, C_i = its 2×2 covariance):

  H_i = [I₂, τ_i I₂]  (2×4),   z̃_i = z_i − ½ a τ_i²
  N   = Σ H_iᵀ C_i⁻¹ H_i,      θ̂ = N⁻¹ Σ H_iᵀ C_i⁻¹ z̃_i,      P_r = N⁻¹
  Δ   = t_now − t_r,   F = [[I, Δ I], [0, I]]
  x(t_now) = F θ̂ + [½ a Δ², a Δ],      P(t_now) = F P_r Fᵀ
  ⇒ Var p(t_now) = P_pp + Δ(P_pv + P_vp) + Δ² P_vv  (cross terms kept).

Merge of k same-instant points:  Λ = Σ C_j⁻¹,  C = Λ⁻¹,  z = C Σ C_j⁻¹ z_j.

Output is the frozen ``ObjectState`` (position, velocity, covariance, timestamp,
valid). ``valid`` = window ≥ ``min_frames`` AND coast ≤ ``max_coast_s``; when
invalid the CV prediction (with its grown covariance) is still returned.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from interfaces.state import ObjectState
from perception.kalman import CVKalman

CHI2_2DOF_99 = 9.21  # χ²₂ 99% quantile: d² gate for a 2-D point
MERGE_DT_S = 1e-3  # capture times closer than this are the same instant
_COV_FLOOR = 1e-12  # m²: keeps a "perfect" measurement invertible


# ----------------------------------------------------------------------------- data
@dataclass
class Measurement:
    """One object centre on the table plane, from one camera, at one capture time.

    ``t``: capture time (s, same clock as ``t_now``). ``xy``: world XY (m).
    ``cov``: 2×2 world covariance (m²), e.g. from ``measurement_cov``.
    ``source``: "static" | "wrist" | any label. ``confidence``: 0–1, informational
    here (fold it into ``cov`` with ``measurement_cov(confidence=...)``).
    ``rel_xy``: object − TCP in world XY measured directly by the wrist camera
    (independent of the robot pose error); carried for a final correction, not
    used by the fit. ``rel_cov``: optional 2×2 covariance of ``rel_xy`` (m²; the
    wrist covariance WITHOUT the robot-pose term, see ``wrist_meas_cov(pose_sigma=0)``);
    None → ``cov`` is used (conservative). ``tcp_vel_xy``: optional TCP XY velocity
    (m/s) at capture, stored with the rel offset for ``DualCamFuser.predict_rel``.
    """

    t: float
    xy: np.ndarray
    cov: np.ndarray
    source: str = "static"
    confidence: float = 1.0
    rel_xy: np.ndarray | None = None
    rel_cov: np.ndarray | None = None
    tcp_vel_xy: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.t = float(self.t)
        self.xy = np.asarray(self.xy, dtype=np.float64).reshape(2)
        c = np.asarray(self.cov, dtype=np.float64)
        c = np.eye(2) * float(c) if c.ndim == 0 else c.reshape(2, 2)
        self.cov = 0.5 * (c + c.T) + np.eye(2) * _COV_FLOOR
        self.confidence = float(self.confidence)
        if self.rel_xy is not None:
            self.rel_xy = np.asarray(self.rel_xy, dtype=np.float64).reshape(2)
        if self.rel_cov is not None:
            rc = np.asarray(self.rel_cov, dtype=np.float64)
            rc = np.eye(2) * float(rc) if rc.ndim == 0 else rc.reshape(2, 2)
            self.rel_cov = 0.5 * (rc + rc.T) + np.eye(2) * _COV_FLOOR
        if self.tcp_vel_xy is not None:
            self.tcp_vel_xy = np.asarray(self.tcp_vel_xy, dtype=np.float64).reshape(-1)[:2].copy()

    def ok(self) -> bool:
        return bool(np.isfinite(self.t) and np.all(np.isfinite(self.xy)) and np.all(np.isfinite(self.cov)))


@dataclass
class _Point:
    """One accepted (merged) window point."""

    t: float
    xy: np.ndarray
    cov: np.ndarray
    sources: frozenset[str] = field(default_factory=frozenset)


# ----------------------------------------------------------------------------- geometry
def lift_plane(
    cam_pos: np.ndarray, R_wc_gl: np.ndarray, fx: float, fy: float, cx: float, cy: float, uv, plane_z: float
) -> np.ndarray:
    """Pixel → world XY where its ray meets the plane z = ``plane_z``.

    Pinhole, OpenCV pixels (u right, v down), ``R_wc_gl`` = world←camera in the
    OpenGL convention (camera looks along −Z, +Y up), as in
    ``interfaces/wrist_cam.py`` and ``perception.camera.PinholeCamera.lift``.
    """
    c = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    u, v = (float(x) for x in np.asarray(uv, dtype=np.float64).reshape(2))
    d = np.asarray(R_wc_gl, dtype=np.float64).reshape(3, 3) @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    if abs(d[2]) < 1e-12:
        raise ValueError("ray is parallel to the plane")
    s = (float(plane_z) - c[2]) / d[2]
    if s <= 0:
        raise ValueError("plane is behind the camera along this ray")
    return c[:2] + s * d[:2]


def pixel_jacobian_plane(
    cam_pos: np.ndarray,
    R_wc_gl: np.ndarray,
    fx: float,
    fy: float,
    uv,
    plane_z: float,
    *,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic Jacobians of the plane-lifted point: ``(J_uv (2×2), g_z (2,), xy (2,))``.

    Ray d(u,v) = R_wc · [(u−cx)/fx, −(v−cy)/fy, −1]; xy = c_xy + (z₀ − c_z) d_xy / d_z.
      ∂xy/∂u = (z₀ − c_z) (∂d_xy d_z − d_xy ∂d_z) / d_z²,  ∂d/∂u = R[:,0]/fx,
      ∂xy/∂v likewise with ∂d/∂v = −R[:,1]/fy,
      ∂xy/∂z₀ = d_xy / d_z  (ray slope: how far XY slides per metre of plane error).
    Checked against central differences in ``tests/test_fusion.py``.
    """
    c = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    R = np.asarray(R_wc_gl, dtype=np.float64).reshape(3, 3)
    u, v = (float(x) for x in np.asarray(uv, dtype=np.float64).reshape(2))
    d = R @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    if abs(d[2]) < 1e-12:
        raise ValueError("ray is parallel to the plane")
    h = float(plane_z) - c[2]
    if h / d[2] <= 0:
        raise ValueError("plane is behind the camera along this ray")
    J = np.empty((2, 2))
    for k, dd in enumerate((R[:, 0] / fx, -R[:, 1] / fy)):
        J[:, k] = h * (dd[:2] * d[2] - d[:2] * dd[2]) / d[2] ** 2
    g = d[:2] / d[2]
    xy = c[:2] + h * g
    return J, g, xy


def measurement_cov(
    *,
    J_uv: np.ndarray | None = None,
    pixel_sigma_px: float = 0.0,
    confidence: float = 1.0,
    calib_sigma_m: float = 0.0,
    robot_pose_sigma_m: float = 0.0,
    timing_sigma_s: float = 0.0,
    v_hat: np.ndarray | None = None,
    plane_sigma_z_m: float = 0.0,
    g_z: np.ndarray | None = None,
    return_terms: bool = False,
):
    """2×2 world covariance of one measured centre = SUM of independent terms (m²).

    pixel   : J σ_px² Jᵀ / max(conf, 0.05)²  — detector/tracker centre noise in
              pixels, mapped by J = d(xy)/d(uv) (``pixel_jacobian_plane``, or
              range/fx·I for a nadir view). Low confidence inflates the variance.
    calib   : σ_c² I — extrinsic/intrinsic calibration error of the camera, already
              expressed on the table (m). Static camera: a constant per rig.
    robot   : σ_r² I — wrist camera only: the camera pose comes from the TCP pose +
              mount, so arm joint/encoder error moves the lifted point ≈ 1:1 in XY.
              (Rotation error ≈ range × angle; fold it into σ_r.)
    timing  : σ_t² v̂ v̂ᵀ — capture-time stamp error σ_t (s) shifts the point along
              the motion by v̂·δt; i.e. σ = σ_t |v̂| along v̂, 0 across it.
    plane   : σ_z² g gᵀ — error of the assumed object-centre height; the lifted
              point slides along the ray by g = d(xy)/dz (``pixel_jacobian_plane``).
              Large for a slanted static camera, ~0 for a nadir wrist view.

    ``return_terms=True`` returns ``(total, {name: 2×2})``.
    """
    terms: dict[str, np.ndarray] = {}
    if J_uv is not None and pixel_sigma_px > 0:
        J = np.asarray(J_uv, dtype=np.float64).reshape(2, 2)
        c = max(float(confidence), 0.05)
        terms["pixel"] = J @ J.T * (float(pixel_sigma_px) / c) ** 2
    terms["calib"] = np.eye(2) * float(calib_sigma_m) ** 2
    terms["robot"] = np.eye(2) * float(robot_pose_sigma_m) ** 2
    if v_hat is not None and timing_sigma_s > 0:
        v = np.asarray(v_hat, dtype=np.float64).reshape(-1)[:2]
        terms["timing"] = np.outer(v, v) * float(timing_sigma_s) ** 2
    if g_z is not None and plane_sigma_z_m > 0:
        g = np.asarray(g_z, dtype=np.float64).reshape(2)
        terms["plane"] = np.outer(g, g) * float(plane_sigma_z_m) ** 2
    total = sum(terms.values(), np.zeros((2, 2)))
    return (total, terms) if return_terms else total


def merge_same_instant(meas: list[Measurement]) -> tuple[float, np.ndarray, np.ndarray]:
    """Information-form merge: (t, xy, cov) with Λ = Σ C⁻¹, xy = Λ⁻¹ Σ C⁻¹ z.

    Time = information-weighted mean of the (≤ 1 ms apart) capture times.
    """
    info = np.zeros((2, 2))
    vec = np.zeros(2)
    tw = 0.0
    for m in meas:
        Ci = np.linalg.inv(m.cov)
        info += Ci
        vec += Ci @ m.xy
        tw += float(np.trace(Ci)) * m.t
    cov = np.linalg.inv(info)
    return tw / float(np.trace(info)), cov @ vec, cov


# ----------------------------------------------------------------------------- fit
def _wls_cv(points: list[_Point], accel: np.ndarray, t_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """Weighted CV fit, θ = [px, py, vx, vy] at ``t_ref`` and its 4×4 covariance N⁻¹."""
    N = np.zeros((4, 4))
    b = np.zeros(4)
    for p in points:
        tau = p.t - t_ref
        H = np.hstack([np.eye(2), tau * np.eye(2)])
        W = np.linalg.inv(p.cov)
        N += H.T @ W @ H
        b += H.T @ W @ (p.xy - 0.5 * accel * tau**2)
    P = np.linalg.inv(N)
    P = 0.5 * (P + P.T)
    return P @ b, P


def _propagate(theta: np.ndarray, P: np.ndarray, dt: float, accel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    x = F @ theta + np.r_[0.5 * accel * dt**2, accel * dt]
    return x, F @ P @ F.T


# ----------------------------------------------------------------------------- fuser
class DualCamFuser:
    """Weighted CV least-squares fusion of static + wrist (+ any) camera points.

    Call ``push(measurements, t_now)`` once per control frame (an empty list when
    nothing was measured). Returns the frozen ``ObjectState`` at ``t_now`` (None
    before the first accepted point). ``diag()`` gives flat floats for logging.
    """

    def __init__(
        self,
        *,
        min_frames: int = 10,
        max_frames: int = 15,
        max_coast_s: float = 0.30,
        gate_d2: float = CHI2_2DOF_99,
        reinit_after: int = 8,
        reject_flag_k: int = 3,
        accel_prior: np.ndarray | None = None,
        gate_accel_psd: float = 0.02,
        init_vel_std: float = 0.3,
        merge_dt: float = MERGE_DT_S,
        plane_z: float = 0.0,
        kalman_compare: bool = False,
        kalman_kwargs: dict | None = None,
        kalman_use_meas_cov: bool = True,
    ) -> None:
        if min_frames < 3:
            raise ValueError(f"min_frames must be >= 3 for a usable velocity, got {min_frames}")
        if max_frames < min_frames:
            raise ValueError("max_frames must be >= min_frames")
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.max_coast_s = float(max_coast_s)
        self.gate_d2 = float(gate_d2)
        self.reinit_after = int(reinit_after)
        self.reject_flag_k = int(reject_flag_k)
        # Known acceleration (m/s², XY), subtracted before the fit; never estimated.
        self.accel_prior = np.zeros(2) if accel_prior is None else np.asarray(accel_prior, float).reshape(2)
        # Gate only: white-acceleration PSD (m²/s³) → model-error var q·Δ³/3 added to S.
        # 1 frame: ~0.15 mm σ; 0.67 s coast: ~4.5 cm σ. Not in the reported covariance.
        self.gate_accel_psd = float(gate_accel_psd)
        self.init_vel_std = float(init_vel_std)  # m/s: velocity doubt with a single point
        self.merge_dt = float(merge_dt)
        self.plane_z = float(plane_z)
        self._kalman_on = bool(kalman_compare)
        self._kalman_kwargs = dict(kalman_kwargs or {})
        self._kalman_use_meas_cov = bool(kalman_use_meas_cov)
        self.reset(plane_z=plane_z)

    # ------------------------------------------------------------------ state
    def reset(self, *, plane_z: float | None = None) -> None:
        if plane_z is not None:
            self.plane_z = float(plane_z)
        self._pts: list[_Point] = []
        self.t_now = float("nan")
        self.n_accepted_by_source: dict[str, int] = {}  # frames in which the source had a point accepted
        self.n_rejected_by_source: dict[str, int] = {}
        self.consec_rejects: dict[str, int] = {}
        self.last_rejects: dict[str, bool] = {}  # source rejected ≥ k in a row while another source agreed
        self.last_sources: frozenset[str] = frozenset()
        self.last_d2 = float("nan")  # largest d² gated this frame (nan: nothing gated)
        self.last_gated = False  # at least one point rejected this frame
        self.n_reinit = 0
        self._all_rej_frames = 0
        self.last_rel_xy: np.ndarray | None = None
        self.last_rel_t = float("nan")
        self.last_rel_cov: np.ndarray | None = None
        self.last_rel_tcp_vel: np.ndarray | None = None
        self._state: ObjectState | None = None
        self.kalman: CVKalman | None = CVKalman(**self._kalman_kwargs) if self._kalman_on else None

    def __len__(self) -> int:
        return len(self._pts)

    @property
    def window_full(self) -> bool:
        return len(self._pts) >= self.min_frames

    # ------------------------------------------------------------------ fit / predict
    def _fit_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(x = [px,py,vx,vy], P 4×4) at time ``t`` from the current window."""
        pts = self._pts
        t_ref = pts[-1].t
        if len(pts) == 1:
            theta = np.r_[pts[0].xy, 0.0, 0.0]
            P = np.zeros((4, 4))
            P[:2, :2] = pts[0].cov
            P[2:, 2:] = np.eye(2) * self.init_vel_std**2
        else:
            theta, P = _wls_cv(pts, self.accel_prior, t_ref)
        return _propagate(theta, P, float(t) - t_ref, self.accel_prior)

    def _d2(self, t: float, xy: np.ndarray, cov: np.ndarray) -> float:
        x, P = self._fit_at(t)
        dt = max(float(t) - self._pts[-1].t, 0.0)
        S = P[:2, :2] + cov + np.eye(2) * self.gate_accel_psd * dt**3 / 3.0
        r = xy - x[:2]
        return float(r @ np.linalg.solve(S, r))

    # ------------------------------------------------------------------ window
    def _insert(self, t: float, xy: np.ndarray, cov: np.ndarray, sources: frozenset[str]) -> None:
        """Add a point in time order; same instant as a stored point → information merge."""
        for i, p in enumerate(self._pts):
            if abs(p.t - t) < self.merge_dt:
                Ci, Cj = np.linalg.inv(p.cov), np.linalg.inv(cov)
                C = np.linalg.inv(Ci + Cj)
                self._pts[i] = _Point(p.t, C @ (Ci @ p.xy + Cj @ xy), C, p.sources | sources)
                return
        self._pts.append(_Point(float(t), xy.copy(), cov.copy(), sources))
        self._pts.sort(key=lambda p: p.t)
        del self._pts[: max(0, len(self._pts) - self.max_frames)]

    @staticmethod
    def _group(meas: list[Measurement], merge_dt: float) -> list[list[Measurement]]:
        groups: list[list[Measurement]] = []
        for m in sorted(meas, key=lambda m: m.t):
            if groups and abs(m.t - groups[-1][0].t) < merge_dt:
                groups[-1].append(m)
            else:
                groups.append([m])
        return groups

    # ------------------------------------------------------------------ main
    def push(self, meas_list: list[Measurement] | None, t_now: float) -> ObjectState | None:
        """Fold this frame's measurements in, return the state at ``t_now``."""
        t_now = float(t_now)
        self.t_now = t_now
        meas = [m for m in (meas_list or []) if m.ok()]
        groups = self._group(meas, self.merge_dt)
        accepted_src: set[str] = set()
        rejected_src: set[str] = set()
        d2_max = float("nan")
        any_rejected = False
        for g in groups:
            if self.window_full:
                keep = []
                for m in g:
                    d2 = self._d2(m.t, m.xy, m.cov)
                    d2_max = d2 if not np.isfinite(d2_max) else max(d2_max, d2)
                    if d2 <= self.gate_d2:
                        keep.append(m)
                    else:
                        rejected_src.add(m.source)
                if keep:
                    t, xy, cov = merge_same_instant(keep)
                    if len(keep) > 1 and self._d2(t, xy, cov) > self.gate_d2:
                        # Each passed but the combination does not: keep the tightest one.
                        keep = [min(keep, key=lambda m: np.trace(m.cov))]
                        rejected_src.update(m.source for m in g if m not in keep)
                        t, xy, cov = merge_same_instant(keep)
                else:
                    any_rejected = True
                    continue
            else:
                keep = g
                t, xy, cov = merge_same_instant(keep)
            if len(keep) < len(g):
                any_rejected = True
            srcs = frozenset(m.source for m in keep)
            self._insert(t, xy, cov, srcs)
            accepted_src |= srcs
            for m in keep:
                if m.rel_xy is not None:
                    self.last_rel_xy, self.last_rel_t = m.rel_xy.copy(), m.t
                    self.last_rel_cov = (m.rel_cov if m.rel_cov is not None else m.cov).copy()
                    self.last_rel_tcp_vel = None if m.tcp_vel_xy is None else m.tcp_vel_xy.copy()

        # Bookkeeping: per-source counts and consecutive-reject flags.
        for s in accepted_src:
            self.n_accepted_by_source[s] = self.n_accepted_by_source.get(s, 0) + 1
            self.consec_rejects[s] = 0
            self.last_rejects[s] = False
        for s in rejected_src - accepted_src:
            self.n_rejected_by_source[s] = self.n_rejected_by_source.get(s, 0) + 1
            self.consec_rejects[s] = self.consec_rejects.get(s, 0) + 1
            others_agree = bool(accepted_src - {s})
            if self.consec_rejects[s] >= self.reject_flag_k and others_agree:
                self.last_rejects[s] = True
        self.last_sources = frozenset(accepted_src)
        self.last_d2 = d2_max
        self.last_gated = any_rejected

        # Re-init: every point of `reinit_after` measured frames rejected → the object
        # really moved (or the track is wrong); restart from the newest measurement.
        if groups and not accepted_src:
            self._all_rej_frames += 1
            if self._all_rej_frames >= self.reinit_after:
                g = groups[-1]
                t, xy, cov = merge_same_instant(g)
                self._pts = [_Point(t, xy, cov, frozenset(m.source for m in g))]
                self.n_reinit += 1
                self._all_rej_frames = 0
                self.last_sources = self._pts[0].sources
        elif accepted_src:
            self._all_rej_frames = 0

        if self._kalman_on:
            self._kalman_step(groups, t_now)

        self._state = self._make_state(t_now) if self._pts else None
        return self._state

    def _make_state(self, t_now: float) -> ObjectState:
        x, P = self._fit_at(t_now)
        cov = np.zeros((6, 6))
        idx = [0, 1, 3, 4]  # x, y, vx, vy inside [x, y, z, vx, vy, vz]
        cov[np.ix_(idx, idx)] = P
        cov[2, 2] = cov[5, 5] = 1e-8  # on-table: z and vz are known
        return ObjectState(
            position=np.array([x[0], x[1], self.plane_z]),
            velocity=np.array([x[2], x[3], 0.0]),
            covariance=cov,
            timestamp=t_now,
            valid=self.window_full and self.coast_duration_s <= self.max_coast_s + 1e-9,  # float slack
        )

    def _kalman_step(self, groups: list[list[Measurement]], t_now: float) -> None:
        """Comparison only: feed each merged instant once to CVKalman (never read back)."""
        kf = self.kalman
        assert kf is not None
        for g in groups:
            t, xy, cov = merge_same_instant(g)
            if kf.started and t <= kf.t:
                continue
            if self._kalman_use_meas_cov:
                kf.R = cov.copy()
            kf.step(t, xy)

    # ------------------------------------------------------------------ outputs
    @property
    def coast_duration_s(self) -> float:
        """Seconds from the newest accepted point to ``t_now`` (inf before any point)."""
        if not self._pts:
            return float("inf")
        return max(self.t_now - self._pts[-1].t, 0.0)

    @property
    def state(self) -> ObjectState | None:
        return self._state

    def kalman_state(self, keep_velocity: bool = True) -> ObjectState | None:
        """CVKalman (comparison) state predicted to ``t_now`` on a copy; the filter
        itself only ever steps at measurement times, so capture latency never makes
        it skip points. ``keep_velocity`` as in ``CVKalman.step`` (hand-gated coast)."""
        if self.kalman is None or not self.kalman.started:
            return None
        kf = self.kalman
        if np.isfinite(self.t_now) and self.t_now > kf.t:
            kf = copy.deepcopy(kf)
            kf.step(self.t_now, None, keep_velocity=keep_velocity)
        return kf.state(self.plane_z)

    def predict_rel(self, t: float, v_tcp_xy=None) -> tuple[np.ndarray, np.ndarray] | None:
        """Object − TCP offset (world XY) predicted from the newest accepted ``rel_xy``.

          rel(t) = rel_last + (v̂_obj − v_tcp) · (t − t_rel)
          Cov    = rel_cov + (t − t_rel)² · Cov(v̂_obj)

        v̂_obj and Cov(v̂) = the fused CV state at ``t_now``; ``v_tcp_xy`` = TCP XY
        velocity (m/s) over [t_rel, t]; None → the one stored with the measurement
        (else 0). The TCP velocity is treated as exact (proprio). None when no rel
        offset was ever accepted or there is no state. ``t`` before ``t_rel`` is
        allowed (negative lead).
        """
        if self.last_rel_xy is None or self._state is None:
            return None
        st = self._state
        v_obj = np.asarray(st.velocity, np.float64)[:2]
        if v_tcp_xy is not None:
            v_tcp = np.asarray(v_tcp_xy, np.float64).reshape(-1)[:2]
        elif self.last_rel_tcp_vel is not None:
            v_tcp = self.last_rel_tcp_vel
        else:
            v_tcp = np.zeros(2)
        dt = float(t) - float(self.last_rel_t)
        rel = self.last_rel_xy + (v_obj - v_tcp) * dt
        Pv = np.asarray(st.covariance, np.float64)[np.ix_([3, 4], [3, 4])]
        base = self.last_rel_cov if self.last_rel_cov is not None else np.zeros((2, 2))
        return rel, base + dt * dt * Pv

    def window_sources(self) -> dict[str, int]:
        """How many window points each source contributed to (merged points count for both)."""
        out: dict[str, int] = {}
        for p in self._pts:
            for s in p.sources:
                out[s] = out.get(s, 0) + 1
        return out

    def diag(self) -> dict[str, float]:
        """Flat floats for per-frame logging."""
        st = self._state
        nan = float("nan")
        if st is not None:
            Pp = st.covariance[np.ix_([0, 1], [0, 1])]
            Pv = st.covariance[np.ix_([3, 4], [3, 4])]
            sp = float(np.sqrt(max(np.linalg.eigvalsh(Pp).max(), 0.0))) * 1e3
            sv = float(np.sqrt(max(np.linalg.eigvalsh(Pv).max(), 0.0))) * 1e2
        else:
            sp = sv = nan
        ws = self.window_sources()
        d = {
            "coast_duration_s": float(self.coast_duration_s),
            "n_static": float(ws.get("static", 0)),
            "n_wrist": float(ws.get("wrist", 0)),
            "n_window": float(len(self._pts)),
            "n_acc_static": float(self.n_accepted_by_source.get("static", 0)),
            "n_acc_wrist": float(self.n_accepted_by_source.get("wrist", 0)),
            "src_static_now": float("static" in self.last_sources),
            "src_wrist_now": float("wrist" in self.last_sources),
            "sigma_pos_mm": sp,
            "sigma_vel_cms": sv,
            "last_d2": float(self.last_d2),
            "last_gated": float(self.last_gated),
            "flag_static": float(self.last_rejects.get("static", False)),
            "flag_wrist": float(self.last_rejects.get("wrist", False)),
            "n_reinit": float(self.n_reinit),
            "valid": float(bool(st is not None and st.valid)),
        }
        ks = self.kalman_state()
        if ks is not None:
            d.update(
                kf_x=float(ks.position[0]),
                kf_y=float(ks.position[1]),
                kf_vx=float(ks.velocity[0]),
                kf_vy=float(ks.velocity[1]),
                kf_valid=float(ks.valid),
            )
        return d
