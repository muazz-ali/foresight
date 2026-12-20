"""PIPELINE STAGE: static-camera constant-velocity fit (world XY points → p, v).

Why this file exists (DESIGN_V3 §2–3, evidence 2026-12-19, 72 episodes / 5 unseen houses):
  On the same HSV points a 10–15 frame constant-velocity weighted least-squares fit beat
  ``CVKalman`` at the last frame before close (median 3.29 vs 5.08 mm, velocity p95 1.31
  vs 2.43 cm/s). So velocity comes from a **weighted CV fit on real timestamps**, never
  an acceleration fit (DESIGN_V3 §4.4: at 30 Hz / σ 3 mm the acceleration is not
  observable well enough to help). ``CVKalman`` runs beside it on the same accepted points
  as a logged comparison only.

What feeds it (2026-12-20): ONLY static-camera points (HSV lift or the learned static
tracker, one per frame). The wrist camera never feeds this fit: in the ``handoff`` mode
(``control/track_runtime.py``) the fit is frozen when the wrist takes over and the wrist
only aligns the gripper. The earlier parallel static + wrist fusion (same-instant merge,
wrist hard cap, servo ``predict_rel``) was removed.

Per control frame the caller hands ``CVFit.push`` zero or one ``Measurement`` (a list
for convenience), each with its own 2×2 world covariance (``measurement_cov``). Steps:

  1. **Gate** the point with the Mahalanobis d² = rᵀ S⁻¹ r against the CV prediction at
     its capture time, S = predicted position cov + measurement cov + a small
     white-acceleration model-error term (``gate_accel_psd``: long coasts widen the
     gate). Threshold χ²₂(99 %) = 9.21. Gating starts once the window holds
     ``min_frames`` points. **Gating cannot fix a wrong-object initialisation**: once
     the window has locked onto the wrong object, the right object is the "outlier".
     That is the pointing / learned-tracker's job (re-point), not this filter's.
  2. **Re-init** after ``reinit_after`` consecutive measured-but-rejected frames: the
     object really moved (or the track was wrong) → restart from the newest point.
  3. **Fit** p, v by weighted least squares over the newest ``max_frames`` accepted
     points (≥ ``min_frames`` for ``valid``), full 2×2 inverse-covariance weights, real
     timestamps, known ``accel_prior`` subtracted (never estimated).

Equations (θ = [p_x, p_y, v_x, v_y] at the reference time t_r = newest accepted point
time, τ_i = t_i − t_r, z_i = point, C_i = its 2×2 covariance):

  H_i = [I₂, τ_i I₂]  (2×4),   z̃_i = z_i − ½ a τ_i²
  N   = Σ H_iᵀ C_i⁻¹ H_i,      θ̂ = N⁻¹ Σ H_iᵀ C_i⁻¹ z̃_i,      P_r = N⁻¹
  Δ   = t_now − t_r,   F = [[I, Δ I], [0, I]]
  x(t_now) = F θ̂ + [½ a Δ², a Δ],      P(t_now) = F P_r Fᵀ
  ⇒ Var p(t_now) = P_pp + Δ(P_pv + P_vp) + Δ² P_vv  (cross terms kept).

Output is a fresh ``ObjectState`` (position, velocity, covariance, timestamp, valid).
``valid`` = window ≥ ``min_frames`` AND coast ≤ ``max_coast_s``; when invalid the CV
prediction (with its grown covariance) is still returned.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from interfaces.state import ObjectState
from perception.kalman import CVKalman

CHI2_2DOF_99 = 9.21  # χ²₂ 99% quantile: d² gate for a 2-D point
# Per-frame ``CVFit.last_flags`` bits (logged as ``trk_fit_flags``).
FLAG_REINIT = 1  # window restarted from the newest measurement this frame
FLAG_COAST = 2  # no point accepted this frame (prediction only)
FLAG_INVALID = 4  # returned state is not valid (window short or coast too long)
FLAG_REJECT = 8  # the point offered this frame was χ²-rejected
FLAG_STALE = 16  # a point not newer than the window's newest was dropped (duplicate / out of order)
FLAG_NONFINITE = 32  # a non-finite measurement was dropped
FIT_FLAGS = {"reinit": FLAG_REINIT, "coast": FLAG_COAST, "invalid": FLAG_INVALID, "reject": FLAG_REJECT,
             "stale": FLAG_STALE, "nonfinite": FLAG_NONFINITE}
_COV_FLOOR = 1e-12  # m²: keeps a "perfect" measurement invertible
_SAME_T_S = 1e-6  # a point at most this much newer than the newest window point is a duplicate


# ----------------------------------------------------------------------------- data
@dataclass(eq=False)  # identity equality: the generated __eq__ would compare numpy arrays (ValueError)
class Measurement:
    """One object centre on the table plane, from one camera, at one capture time.

    ``t``: capture time (s, same clock as ``t_now``). ``xy``: world XY (m).
    ``cov``: 2×2 world covariance (m²), e.g. from ``measurement_cov``.
    ``source``: "static" | "wrist". ``confidence``: 0–1, informational (fold it into
    ``cov`` with ``measurement_cov(confidence=...)``).
    ``rel_xy``: wrist only — object − TCP in world XY from the hand chain alone
    (``perception.wrist_measure.rel_offset``; a robot translation error cancels). The
    handoff alignment uses it; ``CVFit`` never does.
    """

    t: float
    xy: np.ndarray
    cov: np.ndarray
    source: str = "static"
    confidence: float = 1.0
    rel_xy: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.t = float(self.t)
        self.xy = np.asarray(self.xy, dtype=np.float64).reshape(2)
        c = np.asarray(self.cov, dtype=np.float64)
        c = np.eye(2) * float(c) if c.ndim == 0 else c.reshape(2, 2)
        self.cov = 0.5 * (c + c.T) + np.eye(2) * _COV_FLOOR
        self.confidence = float(self.confidence)
        if self.rel_xy is not None:
            self.rel_xy = np.asarray(self.rel_xy, dtype=np.float64).reshape(2)

    def ok(self) -> bool:
        return bool(np.isfinite(self.t) and np.all(np.isfinite(self.xy)) and np.all(np.isfinite(self.cov)))


@dataclass
class _Point:
    """One accepted window point."""

    t: float
    xy: np.ndarray
    cov: np.ndarray
    source: str = "static"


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
    Checked against central differences in ``tests/test_cv_fit.py``.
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


# ----------------------------------------------------------------------------- fit object
class CVFit:
    """Weighted CV least-squares fit over the static camera's points.

    Call ``push(measurements, t_now)`` once per control frame (an empty list when
    nothing was measured). Returns a fresh ``ObjectState`` at ``t_now`` (None before
    the first accepted point). ``diag()`` gives flat floats for logging.
    """

    def __init__(
        self,
        *,
        min_frames: int = 10,
        max_frames: int = 15,
        max_coast_s: float = 0.30,
        gate_d2: float = CHI2_2DOF_99,
        reinit_after: int = 8,
        accel_prior: np.ndarray | None = None,
        gate_accel_psd: float = 0.02,
        init_vel_std: float = 0.3,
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
        # Known acceleration (m/s², XY), subtracted before the fit; never estimated.
        self.accel_prior = np.zeros(2) if accel_prior is None else np.asarray(accel_prior, float).reshape(2)
        # Gate only: white-acceleration PSD (m²/s³) → model-error var q·Δ³/3 added to S.
        # 1 frame: ~0.15 mm σ; 0.67 s coast: ~4.5 cm σ. Not in the reported covariance.
        self.gate_accel_psd = float(gate_accel_psd)
        self.init_vel_std = float(init_vel_std)  # m/s: velocity doubt with a single point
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
        self.n_accepted = 0
        self.n_rejected = 0
        self.n_reinit = 0
        self.n_nonfinite = 0  # measurements dropped because t / xy / cov were not finite
        self.n_stale = 0  # points not newer than the window's newest (duplicate / out of order)
        self.last_n_offered = 0  # finite points offered this frame
        self.last_sources: frozenset[str] = frozenset()  # sources of the points accepted this frame
        self.last_d2 = float("nan")  # largest d² gated this frame (nan: nothing gated)
        self.last_gated = False  # a point was rejected this frame
        self.last_flags = 0  # FLAG_* bits of the newest push
        self._all_rej_frames = 0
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

    # ------------------------------------------------------------------ main
    def push(self, meas_list: list[Measurement] | None, t_now: float) -> ObjectState | None:
        """Fold this frame's point(s) in (oldest first), return the state at ``t_now``."""
        t_now = float(t_now)
        self.t_now = t_now
        raw = list(meas_list or [])
        meas = sorted((m for m in raw if m.ok()), key=lambda m: m.t)
        n_bad = len(raw) - len(meas)
        self.n_nonfinite += n_bad
        self.last_n_offered = len(meas)
        accepted: list[Measurement] = []
        d2_max = float("nan")
        any_rejected = stale = False
        for m in meas:
            if self._pts and m.t <= self._pts[-1].t + _SAME_T_S:
                self.n_stale += 1  # a repeated / older capture is not new information
                stale = True
                continue
            if self.window_full:
                d2 = self._d2(m.t, m.xy, m.cov)
                d2_max = d2 if not np.isfinite(d2_max) else max(d2_max, d2)
                if d2 > self.gate_d2:
                    any_rejected = True
                    self.n_rejected += 1
                    continue
            self._pts.append(_Point(m.t, m.xy.copy(), m.cov.copy(), m.source))
            del self._pts[: max(0, len(self._pts) - self.max_frames)]
            accepted.append(m)
        self.n_accepted += len(accepted)
        self.last_sources = frozenset(m.source for m in accepted)
        self.last_d2 = d2_max
        self.last_gated = any_rejected

        # Re-init: every offered point of ``reinit_after`` measured frames rejected → the
        # object really moved (or the track is wrong); restart from the newest point.
        reinit = False
        if any_rejected and not accepted:
            self._all_rej_frames += 1
            if self._all_rej_frames >= self.reinit_after:
                m = meas[-1]
                self._pts = [_Point(m.t, m.xy.copy(), m.cov.copy(), m.source)]
                accepted = [m]
                self.n_reinit += 1
                self._all_rej_frames = 0
                self.last_sources = frozenset([m.source])
                reinit = True
        elif accepted:
            self._all_rej_frames = 0

        if self._kalman_on:
            if reinit:  # the comparison filter restarts with the window
                self.kalman = CVKalman(**self._kalman_kwargs)
            self._kalman_step(accepted)

        self._state = self._make_state(t_now) if self._pts else None
        flags = 0
        flags |= FLAG_REINIT if reinit else 0
        flags |= FLAG_COAST if not self.last_sources else 0
        flags |= FLAG_INVALID if self._state is None or not self._state.valid else 0
        flags |= FLAG_REJECT if any_rejected else 0
        flags |= FLAG_STALE if stale else 0
        flags |= FLAG_NONFINITE if n_bad else 0
        self.last_flags = flags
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

    def _kalman_step(self, points: list[Measurement]) -> None:
        """Feed each ACCEPTED point once to the CVKalman comparison filter (log only).
        Gated-out points never reach it; it restarts on a window re-init (see ``push``)."""
        kf = self.kalman
        assert kf is not None
        for m in points:
            if kf.started and m.t <= kf.t:
                continue
            if self._kalman_use_meas_cov:
                kf.R = m.cov.copy()
            kf.step(m.t, m.xy)

    # ------------------------------------------------------------------ outputs
    @property
    def coast_duration_s(self) -> float:
        """Seconds from the newest accepted point to ``t_now`` (inf before any point)."""
        if not self._pts:
            return float("inf")
        return max(self.t_now - self._pts[-1].t, 0.0)

    @property
    def last_point_t(self) -> float:
        """Capture time of the newest accepted point (nan before any)."""
        return self._pts[-1].t if self._pts else float("nan")

    @property
    def state(self) -> ObjectState | None:
        return self._state

    def kalman_state(self, keep_velocity: bool = True) -> ObjectState | None:
        """CVKalman (comparison) state predicted to ``t_now`` on a copy; the filter
        itself only ever steps at measurement times. ``keep_velocity`` as in
        ``CVKalman.step`` (hand-gated coast)."""
        if self.kalman is None or not self.kalman.started:
            return None
        kf = self.kalman
        if np.isfinite(self.t_now) and self.t_now > kf.t:
            kf = copy.deepcopy(kf)
            kf.step(self.t_now, None, keep_velocity=keep_velocity)
        return kf.state(self.plane_z)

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
        d = {
            "coast_duration_s": float(self.coast_duration_s),
            "n_window": float(len(self._pts)),
            "n_accepted": float(self.n_accepted),
            "n_rejected": float(self.n_rejected),
            "sigma_pos_mm": sp,
            "sigma_vel_cms": sv,
            "last_d2": float(self.last_d2),
            "last_gated": float(self.last_gated),
            "n_reinit": float(self.n_reinit),
            "valid": float(bool(st is not None and st.valid)),
            "flags": float(self.last_flags),
            "n_nonfinite": float(self.n_nonfinite),
            "n_stale": float(self.n_stale),
        }
        ks = self.kalman_state()
        if ks is not None:
            d.update(kf_x=float(ks.position[0]), kf_y=float(ks.position[1]), kf_vx=float(ks.velocity[0]),
                     kf_vy=float(ks.velocity[1]), kf_valid=float(ks.valid))
        return d
