"""PIPELINE STAGE: per-frame motion fit (object centres in metres → p, v).

DESIGN_V3 §2–3 motion model: constant velocity, least squares over the last
``max_frames`` centres, **no output until ``min_frames`` centres** (default 10),
and **no acceleration estimated from frames** (a 3-term fit makes forecasts
4–7× worse at the same frame count; acceleration may only come as a known
per-scene prior, passed in ``accel_prior``).

Why 10: at σ_p = 4 mm and 30 Hz, a 10-frame fit gives σ_v ≈ 1.3 cm/s, inside the
2–3 cm/s velocity budget; 2 frames give ≈ 17 cm/s (Cramér–Rao, any estimator).

Used by the fast tracker (learned head or HSV fallback) once per frame. The
output is the frozen ``ObjectState``; ``valid`` is False until the window holds
``min_frames`` centres.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from interfaces.state import ObjectState

MIN_FRAMES = 10
MAX_FRAMES = 15  # 0.5 s at 30 Hz


class CVWindow:
    """Least-squares constant-velocity fit on a sliding window of XY centres."""

    def __init__(
        self,
        *,
        min_frames: int = MIN_FRAMES,
        max_frames: int = MAX_FRAMES,
        meas_std: float = 0.004,
        accel_prior: np.ndarray | None = None,
    ) -> None:
        if min_frames < 3:
            raise ValueError(f"min_frames must be >= 3 for a usable velocity, got {min_frames}")
        if max_frames < min_frames:
            raise ValueError("max_frames must be >= min_frames")
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.meas_std = float(meas_std)
        # Known acceleration (m/s², XY) removed before the fit; None = 0 (conveyor/coast).
        self.accel_prior = np.zeros(2) if accel_prior is None else np.asarray(accel_prior, float).reshape(2)
        self._t: deque[float] = deque(maxlen=self.max_frames)
        self._xy: deque[np.ndarray] = deque(maxlen=self.max_frames)
        self.plane_z = 0.0

    def reset(self, *, plane_z: float = 0.0) -> None:
        self._t.clear()
        self._xy.clear()
        self.plane_z = float(plane_z)

    def __len__(self) -> int:
        return len(self._t)

    def push(self, t: float, xy: np.ndarray | None) -> ObjectState | None:
        """Add one centre (None = not seen this frame). Returns the fit at the newest time."""
        if xy is not None:
            if self._t and float(t) <= self._t[-1]:
                raise ValueError(f"timestamps must increase: {t} after {self._t[-1]}")
            self._t.append(float(t))
            self._xy.append(np.asarray(xy, dtype=np.float64).reshape(2).copy())
        return self.fit(float(t))

    def fit(self, t_now: float) -> ObjectState | None:
        """CV fit evaluated at ``t_now``; None before the first centre."""
        n = len(self._t)
        if n == 0:
            return None
        t = np.asarray(self._t, dtype=np.float64)
        xy = np.asarray(self._xy, dtype=np.float64)
        tau = t - float(t_now)
        # Known acceleration prior is subtracted, never estimated.
        xy = xy - 0.5 * np.outer(tau ** 2, self.accel_prior)
        if n < 2:
            p, v = xy[-1], np.zeros(2)
            sp2, spv, sv2 = self.meas_std ** 2, 0.0, 1.0  # one point: speed unknown
        else:
            # Columns [1, τ] with τ = t − t_now, so beta = (p, v) AT t_now and
            # (AᵀA)⁻¹σ² is already the covariance at t_now (extrapolation included):
            # Var p = σ²(1/n + τ̄²/Sττ), Var v = σ²/Sττ, Cov(p, v) = −σ² τ̄/Sττ.
            # (Before 2026-12-19 Var p was reported as σ², ignoring both.)
            A = np.column_stack([np.ones_like(tau), tau])
            beta, *_ = np.linalg.lstsq(A, xy, rcond=None)
            p, v = beta[0], beta[1]
            c = np.linalg.inv(A.T @ A) * self.meas_std ** 2
            sp2, spv, sv2 = float(c[0, 0]), float(c[0, 1]), float(c[1, 1])
        cov = np.diag([sp2, sp2, 1e-8, sv2, sv2, 1e-8])
        cov[0, 3] = cov[3, 0] = cov[1, 4] = cov[4, 1] = spv
        return ObjectState(
            position=np.array([p[0], p[1], self.plane_z]),
            velocity=np.array([v[0], v[1], 0.0]),
            covariance=cov,
            timestamp=float(t_now),
            valid=n >= self.min_frames,
        )
