"""PIPELINE STAGE: per-frame tracking glue for the closed loop (numpy only, no Isaac / cv2).

Why this file exists (DESIGN_V3 §2–3, §4.1.7; evidence 2026-12-19):
  The hand blinds the static camera for a median 0.667 s before close, and on the
  same HSV points a 10–15 frame CV fit beat ``CVKalman`` at the last frame before
  close (3.29 vs 5.08 mm median). ``perception.fusion.DualCamFuser`` (S2) and
  ``perception.wrist_measure.WristHandoff`` (S3) implement the pieces; this module
  is the ONE place that wires them into a control frame so ``scripts/eval_policy.py``
  only calls ``TrackRuntime.seed`` / ``TrackRuntime.step`` and stays testable here.

Modes (``TrackConfig.mode``):
  * ``kalman`` (default, today): ``step`` returns the ``StaticCamEstimator`` state it
    is handed, the same object, untouched. Nothing else is computed except logging
    reads of the estimator's attributes. No wrist, no servo (config refuses them).
  * ``fusion``: the estimator's lifted point (when present and not hand-gated) becomes
    a static ``Measurement`` (covariance from ``pixel_jacobian_plane`` + ``measurement_cov``),
    the wrist handoff (optional) adds a wrist ``Measurement`` at the SAME capture time,
    both go into ``DualCamFuser.push`` together (merged once, never double counted).
    Output: the CV fit (``velocity_source="cv"``) or the fuser's CVKalman comparison
    on the same merged points (``"kalman"``; position AND velocity from that filter).

Servo (``servo``, fusion + wrist only): while the wrist is in TRACK, the tracked object
is within ``servo_gap_m`` of the TCP and the HoldLatch is not latched,
  anchor_xy = ee_xy + rel(t),  rel(t) = rel_last + (v̂_obj − v_tcp)(t − t_rel)
(``DualCamFuser.predict_rel``; rel comes from the hand chain only, so a robot
translation error cancels in the robot's own frame), clipped to ``servo_max_m`` around
the fused p̂. It REPLACES p̂_xy for the re-anchor and the latch anchor (never added on
top); the velocity feed-forward stays the fused v̂. Without servo anchor_xy = p̂_xy.

Static source (``static_tracker``, fusion only; S5):
  * ``hsv`` (default): the estimator's HSV blob lift (``static_measurement``).
  * ``learned``: ``perception.fast_head.LearnedTracker`` on the static frame, seeded in
    ``seed`` from the same (snapped) pointing box — no GT — lifted on the estimator's
    ``plane_z`` (``box_centre_z``, never the true height) through the static camera, its
    heatmap confidence folded into the covariance (pixel term / conf²,
    ``learned_static_measurement``). When it returns None (score < min_score / flat
    heatmap) or the hand gate fires, that frame falls back to the HSV lift (gate: none).
    Logged per frame as ``static_src`` (``STATIC_SRC_CODES``: none 0 / hsv 1 / learned 2).
    Re-point hook: ``repoint_after`` consecutive learned misses while NOT hand-gated →
    ``repoint_fn()`` (caller: pointing head + snap) re-starts the learned template and
    ``note_repoint`` counts it (``repoint_count``).
  The wrist can use the same checkpoint (``wrist_tracker="learned"``) in a SEPARATE
  LearnedTracker instance with its own wrist template (templates never cross cameras).

Never reads sim ground truth: ``plane_z`` from the estimator (pointing box + table),
radius from the static pointing box (``radius_from_box``). ``truth_diagnostics`` is
the after-the-fact scorer (sim truth allowed there, logs only, never fed back).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from interfaces.state import ObjectState
from perception.fusion import DualCamFuser, Measurement, measurement_cov, pixel_jacobian_plane
from perception.wrist_measure import (
    ACQUIRE,
    FAR,
    LOST,
    TRACK,
    HandoffParams,
    NumpyColourTracker,
    WristHandoff,
    WristNoise,
)

MODES = ("kalman", "fusion")
STATIC_TRACKERS = ("hsv", "learned")
WRIST_TRACKERS = ("blob", "numpy", "learned")
STATIC_SRC_CODES = {"none": 0, "hsv": 1, "learned": 2}  # per-frame ``static_src`` (float in the log)
VELOCITY_SOURCES = ("cv", "kalman")
# Per-frame ``handoff_state`` code (float in the log; mapping goes into episode meta).
HANDOFF_CODES = {"OFF": -1, FAR: 0, ACQUIRE: 1, TRACK: 2, LOST: 3}
SAME_T_S = 1e-8  # a repeated capture time is the same frame (warm-up planning frame)

LOG_KEYS = (
    "static_meas_valid",
    "wrist_meas_valid",
    "static_conf",
    "wrist_conf",
    "last_gated",  # static hand-occlusion gate of the estimator this frame
    "fuser_rejected",  # fusion: at least one point χ²-rejected this frame
    "coast_duration_s",
    "sigma_pos_mm",
    "sigma_vel_cms",
    "handoff_state",
    "wrist_margin_px",
    "wrist_visible",
    "wrist_id_score",
    "last_d2",
    "n_reinit",
    "servo_active",
    "servo_corr_mm",
    "anchor_x",
    "anchor_y",
    "kf_pos_x",
    "kf_pos_y",
    "kf_vel_x",
    "kf_vel_y",
    "fused_pos_x",
    "fused_pos_y",
    "fused_vel_x",
    "fused_vel_y",
    "tcp_vel_x",
    "tcp_vel_y",
    "repoint_count",
    "static_src",  # STATIC_SRC_CODES: which static point went to the fuser this frame
    "learned_score",  # static LearnedTracker heatmap confidence (NaN when not run)
    "close_ok",
    "state_valid",
)


# ============================================================================ config
@dataclass(frozen=True)
class StaticNoise:
    """Static-camera point noise for the fusion covariance. PLACEHOLDERS (2026-12-19).

    pix_sigma  (px) HSV blob-centre noise (residual vs projected centre, after bias).
    calib_sigma (m on the table) extrinsic/intrinsic error of the static rig.
    z_sigma    (m) error of the estimator's ``plane_z`` (``box_centre_z``: |e| median
               1.2 mm, max 6.8 mm on 711 smoke demos); slides the point along the ray.
    t_sigma    (s) capture-stamp error (sim: 0).
    """

    pix_sigma: float = 1.0
    calib_sigma: float = 0.002
    z_sigma: float = 0.003
    t_sigma: float = 0.0


def _learned_noise_default() -> StaticNoise:
    """Learned static point noise. PLACEHOLDER: M1 (GT aids) 0.68–1.02 mm vs HSV 2.2–2.6 mm,
    i.e. ~0.4× the HSV pixel noise; 0.5 px until m1 --plane-z box --seed-from pointing_box
    measures it. The heatmap confidence divides this term (``measurement_cov(confidence)``)."""
    return StaticNoise(pix_sigma=0.5)


@dataclass
class TrackConfig:
    """Runtime switches. Defaults = today's HSV + CVKalman path (``mode="kalman"``)."""

    mode: str = "kalman"
    wrist: bool = False
    wrist_tracker: str = "blob"
    velocity_source: str = "cv"
    servo: bool = False
    servo_gap_m: float = 0.08
    servo_max_m: float = 0.015
    require_valid_to_close: bool = False
    static_noise: StaticNoise = field(default_factory=StaticNoise)
    wrist_noise: WristNoise = field(default_factory=WristNoise)
    fuser_kwargs: dict = field(default_factory=dict)  # DualCamFuser overrides
    handoff_params: dict = field(default_factory=dict)  # HandoffParams overrides
    noise_path: str | None = None
    # S5 learned tracker (perception/fast_head.py). Defaults: nothing learned runs.
    static_tracker: str = "hsv"
    fast_head_ckpt: str | None = None
    fast_head_kwargs: dict = field(default_factory=dict)  # LearnedTracker overrides (min_score, refresh_*)
    learned_noise: StaticNoise = field(default_factory=_learned_noise_default)
    wrist_ref_r_px: float | None = None  # wrist crop normalisation; None → static seed half-size
    repoint_after: int = 15

    @property
    def uses_learned(self) -> bool:
        return self.static_tracker == "learned" or (self.wrist and self.wrist_tracker == "learned")

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"track mode must be one of {MODES}, got {self.mode!r}")
        if self.wrist_tracker not in WRIST_TRACKERS:
            raise ValueError(f"wrist tracker must be one of {WRIST_TRACKERS}, got {self.wrist_tracker!r}")
        if self.velocity_source not in VELOCITY_SOURCES:
            raise ValueError(f"velocity source must be one of {VELOCITY_SOURCES}, got {self.velocity_source!r}")
        if self.mode == "kalman" and (self.wrist or self.servo or self.velocity_source != "cv"):
            raise ValueError("track mode kalman is today's estimator path: --wrist-track / --wrist-servo / "
                             "--velocity-source kalman need --track-mode fusion")
        if self.servo and not self.wrist:
            raise ValueError("--wrist-servo on needs --wrist-track on")
        if not (self.servo_gap_m > 0 and self.servo_max_m >= 0):
            raise ValueError("servo_gap_m must be > 0 and servo_max_m >= 0")
        if self.static_tracker not in STATIC_TRACKERS:
            raise ValueError(f"static tracker must be one of {STATIC_TRACKERS}, got {self.static_tracker!r}")
        if self.static_tracker == "learned" and self.mode != "fusion":
            raise ValueError("--static-tracker learned feeds the fuser: needs --track-mode fusion")
        if self.uses_learned:
            if not self.fast_head_ckpt:
                raise ValueError("--static-tracker learned / --wrist-tracker learned need --fast-head-ckpt")
            if not Path(self.fast_head_ckpt).is_file():
                raise ValueError(f"--fast-head-ckpt {self.fast_head_ckpt!r} is not a file")
        if int(self.repoint_after) < 1:
            raise ValueError("repoint_after must be >= 1")

    def load_noise(self, path: str | Path | None) -> TrackConfig:
        """Apply a small json/yaml noise file in place; returns self.

        Keys (all optional): ``static`` → StaticNoise fields, ``wrist`` → WristNoise
        fields, ``fuser`` → DualCamFuser kwargs, ``handoff`` → HandoffParams fields,
        ``learned`` → StaticNoise fields of the learned static point, ``fast_head`` →
        LearnedTracker kwargs (e.g. ``min_score`` from m1 --report-confidence).
        Unknown keys raise (a typo must not silently keep a placeholder).
        """
        if path is None:
            return self
        p = Path(path)
        text = p.read_text()
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        unknown = set(data) - {"static", "wrist", "fuser", "handoff", "learned", "fast_head"}
        if unknown:
            raise ValueError(f"{p}: unknown top-level keys {sorted(unknown)}")
        if "static" in data:
            self.static_noise = dataclasses.replace(self.static_noise, **data["static"])
        if "wrist" in data:
            w = dict(data["wrist"])
            if "uv_bias_px" in w:
                w["uv_bias_px"] = tuple(float(x) for x in w["uv_bias_px"])
            self.wrist_noise = dataclasses.replace(self.wrist_noise, **w)
        if "fuser" in data:
            self.fuser_kwargs = {**self.fuser_kwargs, **data["fuser"]}
        if "handoff" in data:
            HandoffParams(**data["handoff"])  # validates the field names
            self.handoff_params = {**self.handoff_params, **data["handoff"]}
        if "learned" in data:
            self.learned_noise = dataclasses.replace(self.learned_noise, **data["learned"])
        if "fast_head" in data:
            self.fast_head_kwargs = {**self.fast_head_kwargs, **data["fast_head"]}
        self.noise_path = str(p)
        return self

    def to_meta(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["handoff_codes"] = dict(HANDOFF_CODES)
        d["static_src_codes"] = dict(STATIC_SRC_CODES)
        return d


@dataclass
class TrackOut:
    """One control frame of the tracking runtime."""

    state: ObjectState | None  # what the policy path uses wherever ``est_now`` was used
    anchor_xy: np.ndarray | None  # re-anchor / latch XY (servo anchor or p̂_xy)
    servo_active: bool
    close_ok: bool
    log: dict[str, float]


# ============================================================================ helpers
def radius_from_box(camera: Any, box_px, plane_z: float) -> float:
    """Object radius (m) from a static pointing box: min(half_w, half_h) · range / fx.

    range = distance camera → box centre lifted to ``plane_z`` (static camera model:
    ``camera.lift``, ``camera.position``, ``camera.fx``). No sim truth.
    """
    u, v, hw, hh = (float(x) for x in np.asarray(box_px, dtype=np.float64).reshape(4))
    xy = np.asarray(camera.lift((u, v), float(plane_z)), dtype=np.float64).reshape(2)
    rng = float(np.linalg.norm(np.r_[xy, float(plane_z)] - np.asarray(camera.position, dtype=np.float64)))
    return float(max(min(hw, hh), 1.0) * rng / float(camera.fx))


def box_from_estimator(est: Any) -> np.ndarray | None:
    """``[u, v, r, r]`` px from the static tracker's seed (spawn-seeded runs have no box)."""
    uv = getattr(est, "last_uv", None)
    if uv is None:
        uv = getattr(est, "_uv_last", None)
    area = getattr(getattr(est, "tracker", None), "ref_area", None)
    if uv is None or not area:
        return None
    r = float(np.sqrt(float(area) / np.pi))
    return np.array([float(uv[0]), float(uv[1]), r, r])


def static_measurement(est: Any, t: float, noise: StaticNoise, v_hat=None) -> Measurement | None:
    """The estimator's lifted point this frame as a fusion ``Measurement`` (or None).

    None when the estimator measured nothing (``last_lift_xy`` None) or the hand gate
    fired (``last_gated``). ``xy`` = ``est.last_lift_xy`` (bias-corrected lift); the
    Jacobian is taken at the bias-corrected pixel on ``est.plane_z``.
    """
    xy = getattr(est, "last_lift_xy", None)
    if xy is None or bool(getattr(est, "last_gated", False)):
        return None
    uv = getattr(est, "last_uv", None)
    cam = est.camera
    cov = np.eye(2) * float(noise.calib_sigma) ** 2
    if uv is not None:
        uvc = np.asarray(uv, dtype=np.float64).reshape(2) - np.asarray(getattr(est, "uv_bias_px", (0.0, 0.0)), float)
        try:
            J, g, _ = pixel_jacobian_plane(cam.position, cam.R_wc, cam.fx, cam.fy, uvc, float(est.plane_z),
                                           cx=cam.cx, cy=cam.cy)
            cov = measurement_cov(J_uv=J, pixel_sigma_px=noise.pix_sigma, calib_sigma_m=noise.calib_sigma,
                                  timing_sigma_s=noise.t_sigma, v_hat=v_hat, plane_sigma_z_m=noise.z_sigma, g_z=g)
        except ValueError:
            return None
    return Measurement(t=float(t), xy=np.asarray(xy, dtype=np.float64).reshape(2), cov=cov, source="static",
                       confidence=1.0)


def learned_static_measurement(camera: Any, uv, score: float, plane_z: float, t: float, noise: StaticNoise,
                               v_hat=None) -> Measurement | None:
    """A learned static pixel as a fusion ``Measurement`` (source "static", same camera as HSV).

    xy = ``camera.lift(uv, plane_z)`` (``plane_z`` = estimator ``box_centre_z``, never the
    true height; no silhouette bias: the net is trained on projected centres). Covariance
    as ``static_measurement`` with ``noise`` (``TrackConfig.learned_noise``) and the heatmap
    confidence folded in (pixel term / max(score, 0.05)²). None if the ray misses the plane.
    """
    try:
        uvc = np.asarray(uv, dtype=np.float64).reshape(2)
        J, g, xy = pixel_jacobian_plane(camera.position, camera.R_wc, camera.fx, camera.fy, uvc, float(plane_z),
                                        cx=camera.cx, cy=camera.cy)
    except ValueError:
        return None
    conf = float(np.clip(score, 0.0, 1.0))
    cov = measurement_cov(J_uv=J, pixel_sigma_px=noise.pix_sigma, confidence=conf, calib_sigma_m=noise.calib_sigma,
                          timing_sigma_s=noise.t_sigma, v_hat=v_hat, plane_sigma_z_m=noise.z_sigma, g_z=g)
    return Measurement(t=float(t), xy=xy, cov=cov, source="static", confidence=conf)


def _sigmas(state: ObjectState | None) -> tuple[float, float]:
    if state is None:
        return float("nan"), float("nan")
    C = np.asarray(state.covariance, np.float64)
    sp = float(np.sqrt(max(np.linalg.eigvalsh(C[np.ix_([0, 1], [0, 1])]).max(), 0.0))) * 1e3
    sv = float(np.sqrt(max(np.linalg.eigvalsh(C[np.ix_([3, 4], [3, 4])]).max(), 0.0))) * 1e2
    return sp, sv


# ============================================================================ runtime
class TrackRuntime:
    """Per-episode tracking runtime. Build one per episode (or call ``reset``).

    ``mount``: ``interfaces.wrist_cam.WristMount`` (needed only with ``wrist``).
    ``tracker``: injected wrist tracker (tests); default from ``cfg.wrist_tracker``
    (``blob`` imports cv2 lazily; ``numpy`` is pure numpy).
    ``kalman_kwargs``: CVKalman settings of the fuser's comparison filter (default:
    the estimator's CVKalman defaults).
    ``static_tracker``: injected static learned tracker (tests); default with
    ``cfg.static_tracker == "learned"``: ``perception.fast_head.make_learned_tracker`` on
    ``cfg.fast_head_ckpt`` (torch, lazy; model cached across episodes). ``device``: torch
    device of that model ("auto" → cuda if available).
    """

    def __init__(self, cfg: TrackConfig | None = None, *, mount: Any = None, tracker: Any = None,
                 kalman_kwargs: dict | None = None, static_tracker: Any = None, device: str = "auto") -> None:
        self.cfg = cfg if cfg is not None else TrackConfig()
        self.cfg.validate()
        self.mount = mount
        self.fuser: DualCamFuser | None = None
        self.handoff: WristHandoff | None = None
        self.static_learned = None  # perception.fast_head.LearnedTracker (static camera template)
        self.wrist_learned = None  # separate instance + template for the wrist camera
        if self.cfg.mode == "fusion":
            self.fuser = DualCamFuser(kalman_compare=True, kalman_kwargs=kalman_kwargs, **self.cfg.fuser_kwargs)
        if self.cfg.static_tracker == "learned":
            if static_tracker is None:
                from perception.fast_head import make_learned_tracker  # torch inside

                static_tracker = make_learned_tracker(self.cfg.fast_head_ckpt, device, name="static",
                                                      **self.cfg.fast_head_kwargs)
            self.static_learned = static_tracker
        if self.cfg.wrist:
            if mount is None:
                raise ValueError("wrist tracking needs the wrist mount (interfaces.wrist_cam.WristMount)")
            if tracker is None:
                if self.cfg.wrist_tracker == "blob":
                    from perception.wrist_measure import WristBlobTracker  # cv2 inside

                    tracker = WristBlobTracker()
                elif self.cfg.wrist_tracker == "learned":
                    from perception.fast_head import make_learned_tracker  # torch inside

                    tracker = make_learned_tracker(self.cfg.fast_head_ckpt, device, name="wrist",
                                                   **self.cfg.fast_head_kwargs)
                else:
                    tracker = NumpyColourTracker()
            if self.cfg.wrist_tracker == "learned":
                self.wrist_learned = tracker
                self._wrist_ref0 = getattr(tracker, "ref_r_px", None)  # ckpt scale_ref_px, else None
            self.handoff = WristHandoff(mount, tracker, params=HandoffParams(**self.cfg.handoff_params),
                                        noise=self.cfg.wrist_noise)
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self.plane_z: float | None = None
        self.radius_m = float("nan")
        self.seeded = False
        self.seed_info: dict[str, Any] = {}
        if self.fuser is not None:
            self.fuser.reset()
        if self.handoff is not None:
            self.handoff.reset()
            self.handoff.id_ref = None
        self._last_t = float("nan")
        self._last_out: TrackOut | None = None
        self._prev_ee: tuple[float, np.ndarray] | None = None
        self._last_static_t = float("nan")
        self.n_repoint = 0
        self.n_repoint_requests = 0
        self._learned_uv: np.ndarray | None = None  # last static learned pixel (crop centre fallback)
        self._learned_r_px = float("nan")
        self._learned_miss = 0
        self.static_learned_seed_ok: bool | None = None
        self.n_static_learned = 0
        self.n_static_hsv = 0
        # episode summary counters
        self.n_frames = 0
        self.max_blind_s = 0.0
        self.frames_wrist_track = 0
        self.first_track_gap_m = float("nan")
        self.n_servo = 0
        self.n_static_meas = 0
        self.n_wrist_meas = 0
        self.n_close_blocked = 0
        self._n_reinit_est = 0

    def note_repoint(self) -> None:
        """Count one re-point (pointing head re-seeded the learned static tracker)."""
        self.n_repoint += 1

    def _start_static_learned(self, static_rgb, box_px) -> bool:
        """(Re)start the static learned template at a pointing box ``[u, v, half_w, half_h]``.

        r_px = max(min(half_w, half_h), 2) — the ``StaticCamEstimator.start_from_box`` rule.
        """
        if self.static_learned is None or static_rgb is None or box_px is None:
            return False
        b = np.asarray(box_px, dtype=np.float64).reshape(-1)
        if b.size < 4 or not np.all(np.isfinite(b[:4])):
            return False
        r_px = max(min(float(b[2]), float(b[3])), 2.0)
        ok = bool(self.static_learned.start(static_rgb, b[:2], r_px, None))
        self._learned_r_px = r_px
        self._learned_uv = b[:2].copy()
        self._learned_miss = 0
        return ok

    def seed(self, static_rgb, point_box_px, plane_z: float, radius_m: float) -> bool:
        """Seed from the static pointing box (call right after the estimator's seed).

        Sets ``plane_z`` / ``radius_m`` and the wrist identity (hue statistic of the
        box's inner disk in the STATIC image). Kalman mode: stored only.
        Returns True when the wrist identity exists (or the wrist is off).
        """
        self.plane_z = float(plane_z)
        self.radius_m = float(radius_m)
        self.seeded = True
        if self.fuser is not None:
            self.fuser.reset(plane_z=self.plane_z)
        ok = True
        if self.handoff is not None:
            self.handoff.reset()
            ok = point_box_px is not None and self.handoff.seed_identity(static_rgb, point_box_px) is not None
        if self.static_learned is not None:
            self.static_learned_seed_ok = self._start_static_learned(static_rgb, point_box_px)
        if self.wrist_learned is not None and point_box_px is not None:
            # Wrist crops normalised to the object's static-view size (what the net trained
            # on) unless the checkpoint / config names a reference; the template stays wrist-only.
            if self.cfg.wrist_ref_r_px is not None:
                self.wrist_learned.ref_r_px = float(self.cfg.wrist_ref_r_px)
            elif getattr(self, "_wrist_ref0", None) is not None:
                self.wrist_learned.ref_r_px = float(self._wrist_ref0)
            else:
                b = np.asarray(point_box_px, dtype=np.float64).reshape(-1)
                self.wrist_learned.ref_r_px = max(min(float(b[2]), float(b[3])), 2.0)
        self.seed_info = {
            "plane_z": self.plane_z,
            "radius_m": self.radius_m,
            "box_px": None if point_box_px is None else [float(x) for x in np.asarray(point_box_px).reshape(-1)],
            "identity_ok": bool(ok) if self.handoff is not None else None,
            "static_learned_ok": self.static_learned_seed_ok,
            "wrist_ref_r_px": None if self.wrist_learned is None else getattr(self.wrist_learned, "ref_r_px", None),
        }
        return bool(ok)

    def _learned_uv_pred(self, est: Any, t: float, plane_z: float) -> np.ndarray | None:
        """Static crop centre: the fused state predicted to ``t`` (CV) projected at ``plane_z``,
        else the last learned pixel."""
        st = self.fuser.state if self.fuser is not None else None
        if st is not None and np.isfinite(plane_z):
            p = np.asarray(st.position, np.float64) + np.asarray(st.velocity, np.float64) * (t - float(st.timestamp))
            try:
                uv = np.asarray(est.camera.project(np.r_[p[:2], plane_z]), dtype=np.float64)
                if np.all(np.isfinite(uv)):
                    return uv
            except (ValueError, AttributeError):
                pass
        return None if self._learned_uv is None else self._learned_uv.copy()

    def _static_learned_frame(self, t, static_rgb, est, plane_z, gated, v_hat, repoint_fn, log):
        """Learned static Measurement for this frame (or None → caller uses the HSV lift)."""
        lt = self.static_learned
        if static_rgb is None or gated or lt is None:
            return None
        if getattr(lt, "template", None) is None:
            hit = None
        else:
            hit = lt.track(static_rgb, self._learned_uv_pred(est, t, plane_z), self._learned_r_px, None)
        sc = getattr(lt, "last_score", float("nan"))
        log["learned_score"] = float(sc) if sc is not None else float("nan")
        meas = None
        if hit is not None:
            uv, score = hit
            meas = learned_static_measurement(est.camera, uv, score, plane_z, t, self.cfg.learned_noise, v_hat=v_hat)
        if meas is not None:
            self._learned_uv = np.asarray(hit[0], np.float64).copy()
            self._learned_miss = 0
            return meas
        # Miss while the hand is NOT over the object: after ``repoint_after`` of them ask the
        # pointing head again (``repoint_fn() -> box | None``) and restart the template.
        self._learned_miss += 1
        if self._learned_miss >= int(self.cfg.repoint_after) and repoint_fn is not None:
            self.n_repoint_requests += 1
            self._learned_miss = 0
            try:
                box = repoint_fn()
            except Exception:  # noqa: BLE001 — a failed re-point must not kill the episode
                box = None
            if box is not None and self._start_static_learned(static_rgb, box):
                self.note_repoint()
        return None

    # ------------------------------------------------------------------ main
    def step(
        self,
        t_cap: float,
        static_rgb,
        wrist_rgb,
        est: Any,
        ee_pos,
        ee_quat,
        ee_vel_xy=None,
        gripper_width: float | None = None,
        *,
        est_state: ObjectState | None = None,
        latched: bool = False,
        repoint_fn=None,
    ) -> TrackOut:
        """One control frame captured at ``t_cap``. ``est`` = the StaticCamEstimator
        ALREADY stepped on this frame; ``est_state`` = what that step returned.
        ``ee_vel_xy`` None → finite difference of ``ee_pos`` over capture times.
        ``latched`` = HoldLatch.latched before this frame's update (servo is off once
        latched). A repeated ``t_cap`` (warm-up planning frame) returns the same
        ``TrackOut`` without stepping anything.
        ``static_rgb``: the static frame the estimator saw (only the learned static tracker
        reads it). ``repoint_fn() -> box | None``: pointing-head re-call for the re-point hook.
        """
        t = float(t_cap)
        if self._last_out is not None and abs(t - self._last_t) <= SAME_T_S:
            return self._last_out
        nan = float("nan")
        log = dict.fromkeys(LOG_KEYS, nan)
        ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        if ee_vel_xy is not None:
            v_tcp = np.asarray(ee_vel_xy, dtype=np.float64).reshape(-1)[:2].copy()
        elif self._prev_ee is not None and t > self._prev_ee[0]:
            v_tcp = (ee[:2] - self._prev_ee[1][:2]) / (t - self._prev_ee[0])
        else:
            v_tcp = np.zeros(2)
        self._prev_ee = (t, ee.copy())
        log["tcp_vel_x"], log["tcp_vel_y"] = float(v_tcp[0]), float(v_tcp[1])

        plane_z = float(getattr(est, "plane_z", np.nan)) if self.plane_z is None else float(self.plane_z)
        prev = self.fuser.state if self.fuser is not None else None
        v_prev = None if prev is None else prev.velocity[:2]
        st_meas = static_measurement(est, t, self.cfg.static_noise, v_hat=v_prev)
        gated = bool(getattr(est, "last_gated", False))
        src = "hsv" if st_meas is not None else "none"
        if self.static_learned is not None and self.cfg.mode == "fusion":
            lm = self._static_learned_frame(t, static_rgb, est, plane_z, gated, v_prev, repoint_fn, log)
            if lm is not None:
                st_meas, src = lm, "learned"
        static_ok = st_meas is not None
        log["static_meas_valid"] = float(static_ok)
        log["static_conf"] = float(st_meas.confidence) if static_ok else nan
        log["static_src"] = float(STATIC_SRC_CODES[src])
        log["last_gated"] = float(gated)
        if static_ok:
            self.n_static_meas += 1
            self._last_static_t = t
            if src == "learned":
                self.n_static_learned += 1
            else:
                self.n_static_hsv += 1

        res = None
        cv_state = kf_state = None
        if self.cfg.mode == "kalman":
            state = est_state  # untouched: same object the estimator returned
            coast = t - self._last_static_t if np.isfinite(self._last_static_t) else nan
            log["coast_duration_s"] = coast
            if state is not None:
                kf_state = state
            self._n_reinit_est = int(getattr(est, "n_redetects", 0) or 0)
            log["n_reinit"] = float(self._n_reinit_est)
        else:
            fz = self.fuser
            if self.plane_z is None:
                fz.plane_z = plane_z
            meas = [st_meas] if static_ok else []
            if self.handoff is not None and wrist_rgb is not None:
                res = self.handoff.step(
                    t=t, rgb=wrist_rgb, state=prev, ee_pos=ee, ee_quat_wxyz=ee_quat, plane_z=plane_z,
                    radius_m=self.radius_m if np.isfinite(self.radius_m) else 0.03,
                    static_ok=static_ok, static_hand_gated=gated, gripper_width=gripper_width,
                )
                m = res.measurement
                if m is not None:
                    m = dataclasses.replace(m, rel_cov=res.rel_cov, tcp_vel_xy=v_tcp.copy())
                    meas.append(m)
                    self.n_wrist_meas += 1
            cv_state = fz.push(meas, t)
            if src == "learned" and hasattr(self.static_learned, "feedback"):
                # Template refresh (off by default) only from points the fuser accepted.
                self.static_learned.feedback("static" in fz.last_sources)
            kf_state = fz.kalman_state()
            state = cv_state if self.cfg.velocity_source == "cv" else kf_state
            log["coast_duration_s"] = float(fz.coast_duration_s) if np.isfinite(fz.coast_duration_s) else nan
            log["last_d2"] = float(fz.last_d2)
            log["fuser_rejected"] = float(fz.last_gated)
            log["n_reinit"] = float(fz.n_reinit)
            if cv_state is not None:
                log["fused_pos_x"], log["fused_pos_y"] = (float(x) for x in cv_state.position[:2])
                log["fused_vel_x"], log["fused_vel_y"] = (float(x) for x in cv_state.velocity[:2])

        if kf_state is not None:
            log["kf_pos_x"], log["kf_pos_y"] = (float(x) for x in kf_state.position[:2])
            log["kf_vel_x"], log["kf_vel_y"] = (float(x) for x in kf_state.velocity[:2])
        log["sigma_pos_mm"], log["sigma_vel_cms"] = _sigmas(state)
        log["state_valid"] = float(state is not None and bool(state.valid))

        # Wrist bookkeeping.
        tracking = False
        if self.handoff is not None:
            hs = res.state if res is not None else self.handoff.state
            tracking = hs == TRACK
            log["handoff_state"] = float(HANDOFF_CODES[hs])
            log["wrist_meas_valid"] = float(res is not None and res.measurement is not None)
            if res is not None:
                log["wrist_conf"] = float(res.measurement.confidence) if res.measurement is not None else nan
                log["wrist_margin_px"] = float(res.margin_px)
                log["wrist_visible"] = float(res.visible_fraction)
                log["wrist_id_score"] = float(res.id_score)
                if tracking:
                    self.frames_wrist_track += 1
                    if not np.isfinite(self.first_track_gap_m):
                        self.first_track_gap_m = float(res.gap_m)
        else:
            log["handoff_state"] = float(HANDOFF_CODES["OFF"])

        # Servo: replaces p̂_xy for the re-anchor / latch anchor (never added on top).
        anchor_xy = None if state is None else np.asarray(state.position[:2], np.float64).copy()
        servo_active = False
        log["servo_active"] = 0.0
        if self.cfg.servo and tracking and not latched and state is not None and self.fuser is not None:
            gap = float(np.linalg.norm(np.r_[state.position[:2], plane_z] - ee))
            pr = self.fuser.predict_rel(t, v_tcp) if gap <= self.cfg.servo_gap_m else None
            if pr is not None:
                corr = ee[:2] + pr[0] - anchor_xy
                n = float(np.linalg.norm(corr))
                if n > self.cfg.servo_max_m:
                    corr = corr * (self.cfg.servo_max_m / n)
                anchor_xy = anchor_xy + corr
                servo_active = True
                self.n_servo += 1
                log["servo_active"] = 1.0
                log["servo_corr_mm"] = float(np.linalg.norm(corr)) * 1e3
        if anchor_xy is not None:
            log["anchor_x"], log["anchor_y"] = float(anchor_xy[0]), float(anchor_xy[1])

        state_ok = state is not None and bool(state.valid)
        close_ok = not (self.cfg.require_valid_to_close and not state_ok and not tracking)
        log["close_ok"] = float(close_ok)
        log["repoint_count"] = float(self.n_repoint)

        self.n_frames += 1
        if np.isfinite(log["coast_duration_s"]):
            self.max_blind_s = max(self.max_blind_s, float(log["coast_duration_s"]))
        out = TrackOut(state=state, anchor_xy=anchor_xy, servo_active=servo_active, close_ok=close_ok, log=log)
        self._last_t, self._last_out = t, out
        return out

    # ------------------------------------------------------------------ outputs
    def episode_summary(self) -> dict[str, Any]:
        n_reinit = self.fuser.n_reinit if self.fuser is not None else self._n_reinit_est
        return {
            "mode": self.cfg.mode,
            "wrist": bool(self.cfg.wrist),
            "velocity_source": self.cfg.velocity_source,
            "servo": bool(self.cfg.servo),
            "max_blind_s": float(self.max_blind_s),
            "frames_wrist_track": int(self.frames_wrist_track),
            "first_track_gap_m": None if not np.isfinite(self.first_track_gap_m) else float(self.first_track_gap_m),
            "n_reinit": int(n_reinit),
            "n_frames": int(self.n_frames),
            "n_static_meas": int(self.n_static_meas),
            "n_wrist_meas": int(self.n_wrist_meas),
            "n_servo": int(self.n_servo),
            "repoint_count": int(self.n_repoint),
            "static_tracker": self.cfg.static_tracker,
            "n_static_learned": int(self.n_static_learned),
            "n_static_hsv": int(self.n_static_hsv),
            "n_repoint_requests": int(self.n_repoint_requests),
            "static_learned_seed_ok": self.static_learned_seed_ok,
            "static_learned_stats": None if self.static_learned is None or not hasattr(self.static_learned, "stats")
            else self.static_learned.stats(),
            "wrist_learned_stats": None if self.wrist_learned is None or not hasattr(self.wrist_learned, "stats")
            else self.wrist_learned.stats(),
            "seed": dict(self.seed_info),
        }


# ============================================================================ after-the-fact scoring
def truth_diagnostics(
    est_xy: np.ndarray,
    obj_xy_capture: np.ndarray,
    gripper: np.ndarray,
    ee_pos_post: np.ndarray,
    obj_pos_post: np.ndarray,
    distractors_xy: dict[str, np.ndarray] | None = None,
    *,
    anchor_xy: np.ndarray | None = None,
    last_n: int = 10,
) -> dict[str, Any]:
    """Sim-truth scoring of the tracked position, computed AFTER the episode (logs only).

    Row i: ``est_xy[i]`` = tracked p̂ XY at capture i, ``obj_xy_capture[i]`` = true target
    XY at that same capture, ``gripper[i]`` = command sent from it (< 0.5 = closed),
    ``ee_pos_post`` / ``obj_pos_post`` = post-step poses (as ``went_to``).
    k = first closed command row.
      est_err_mm (per row), est_err_at_close_mm (row k), est_err_last10_mm (mean of the
      ``last_n`` rows before k), hand_obj_dist_at_close_mm (3-D, row k post-step, + XY),
      wrong_object (p̂ at k nearer to a distractor than to the target; None without
      distractors). ``anchor_xy`` (servo anchor) adds anchor_err_* the same way.
    """
    e = np.asarray(est_xy, np.float64).reshape(-1, 2)
    o = np.asarray(obj_xy_capture, np.float64).reshape(-1, 2)
    err = np.linalg.norm(e - o, axis=1) * 1e3
    g = np.asarray(gripper, np.float64).reshape(-1)
    closed = np.where(g < 0.5)[0]
    k = int(closed[0]) if closed.size else None

    def _f(x):
        return None if x is None or not np.isfinite(x) else float(x)

    def _last(a: np.ndarray) -> float | None:
        if k is None or k == 0:
            return None
        w = a[max(0, k - last_n):k]
        w = w[np.isfinite(w)]
        return float(w.mean()) if w.size else None

    out: dict[str, Any] = {
        "est_err_mm": err,
        "first_close_row": k,
        "est_err_at_close_mm": None if k is None else _f(err[k]),
        "est_err_last10_mm": _last(err),
        "est_err_median_mm": _f(float(np.nanmedian(err))) if np.isfinite(err).any() else None,
        "hand_obj_dist_at_close_mm": None,
        "hand_obj_xy_at_close_mm": None,
        "wrong_object": None,
        "distractors_available": bool(distractors_xy),
    }
    if k is not None:
        d = np.asarray(ee_pos_post, np.float64)[k] - np.asarray(obj_pos_post, np.float64)[k]
        out["hand_obj_dist_at_close_mm"] = _f(float(np.linalg.norm(d)) * 1e3)
        out["hand_obj_xy_at_close_mm"] = _f(float(np.linalg.norm(d[:2])) * 1e3)
        if distractors_xy and np.all(np.isfinite(e[k])):
            d_t = float(np.linalg.norm(e[k] - o[k]))
            d_d = min(float(np.linalg.norm(e[k] - np.asarray(p, np.float64).reshape(-1)[:2]))
                      for p in distractors_xy.values())
            out["wrong_object"] = bool(d_d < d_t)
    if anchor_xy is not None:
        a = np.asarray(anchor_xy, np.float64).reshape(-1, 2)
        aerr = np.linalg.norm(a - o, axis=1) * 1e3
        out["anchor_err_mm"] = aerr
        out["anchor_err_at_close_mm"] = None if k is None else _f(aerr[k])
        out["anchor_err_last10_mm"] = _last(aerr)
    return out
