"""PIPELINE STAGE: per-frame tracking glue for the closed loop (numpy only, no Isaac / cv2).

Why this file exists (DESIGN_V3 §2–3, §4.1.7, §4.3; evidence 2026-12-19/20):
  The hand blinds the static camera for a median 0.667 s (p95 0.715 s) before close, and
  on the same HSV points a 10–15 frame CV fit beat ``CVKalman`` at the last frame before
  close (3.29 vs 5.08 mm median). ``perception.cv_fit.CVFit`` (static CV fit) and
  ``perception.wrist_measure.WristHandoff`` (wrist tracker state machine) implement the
  pieces; this module is the ONE place that wires them into a control frame, so
  ``scripts/eval_policy.py`` only calls ``TrackRuntime.seed`` / ``TrackRuntime.step`` and
  everything here stays testable without Isaac.

Modes (``TrackConfig.mode``):
  * ``kalman`` (default, today's training path): ``step`` returns the ``StaticCamEstimator``
    state it is handed, the same object, untouched. Only logging reads happen.
  * ``cv`` (baseline arm): the estimator's static point (HSV lift, or the learned static
    tracker) → ``CVFit`` → p, v. Static camera only; no wrist.
  * ``handoff`` (the method, 2026-12-20; DESIGN_V3 §4.3): static and wrist are used ONE
    AFTER THE OTHER, never merged.
      1. Static phase: static points → the same CV fit as ``cv`` → p, v.
      2. Freeze: at the first frame the wrist is in TRACK with a full fit window, or the
         static hand gate fires, the fit state is frozen and NO static point is used after
         that (the hand starts covering the object in the static view: biased centroids,
         then blind). p̂(t) = p_f + v_f (t − t_f), Cov by the CV transition (``cv_propagate``).
      3. Wrist = alignment only: every wrist hit gives the object in the robot's own frame,
         p_i = ee(t_i) + rel_i (``rel_offset``: hand chain only, so a robot translation
         error cancels). anchor(t) = mean_i [p_i + v_f (t − t_i)] over the hits of the last
         ``align_hist_s``. The anchor REPLACES p̂_xy for the re-anchor, the latch AND the
         policy state XY (conditioning and arm agree). It is clipped to ``align_max_m``
         around p̂(t): a larger jump is a wrong object, not drift (p95 frozen-forecast drift
         = 13.5 mm at 0.667 s). v stays v_f.
      4. Final verdict (``close_ok``): the policy's first close waits (eval close gate, max
         ``--close-gate-max-wait`` frames) until
           XY: a fresh hit (≤ ``verdict_max_age_s``) says the object will be within
               ``align_tol_m`` of the pinch when the fingers finish closing:
               |(p_w − ee) + (v_f − v_tcp)·verdict_lead_s| ≤ align_tol_m, and
           Z:  the wrist depth between the fingertips ≤ pinch depth − ``verdict_top_margin_m``
               (object top above the pinch line = inside the pads).
         The verdict only HOLDS a close; it never triggers one.
      5. Unfreeze: wrist not tracking, not latched, and the static camera measures again
         (not hand-gated) for ``unfreeze_frames`` → the static fit resumes (missed grasp).

Debugging a handoff episode (every decision is logged; codes → names in the episode meta):
  per frame  ``handoff_phase`` (PHASE_CODES) where we are; ``freeze_code`` (FREEZE_CODES)
             why we did / did not freeze or unfreeze; ``fit_pushed`` (must be 0 while
             frozen: the no-static-after-freeze guarantee); ``static_ignored`` (a static point
             existed but was ignored because frozen); ``wrist_reason_code`` why the wrist
             gave / did not give a hit; ``align_*`` the anchor inputs (hits, ages, spread,
             correction before / after the clip); ``verdict_code`` (VERDICT_CODES) the first
             check that failed, with its inputs ``align_err_lead_mm``, ``verdict_rel_lead_*``,
             ``finger_depth_m`` and ``verdict_depth_thr_m``.
  episode    ``episode_summary()``: ``timeline`` (freeze / unfreeze / first hit / align
             start+stop / clip / verdict changes, with numbers), ``phase_frames``,
             ``verdict_code_frames``, ``freeze_code_frames``, freeze / align / verdict counters.
  python log logger ``foresight.track``: INFO at freeze / unfreeze / align start+stop /
             first verdict ok, WARNING at an anchor clip, DEBUG at every verdict change.

Never reads sim ground truth: ``plane_z`` from the estimator (pointing box + table), radius
from the static pointing box (``radius_from_box``), finger depth from the rendered wrist
depth image. ``truth_diagnostics`` is the after-the-fact scorer (sim truth allowed there,
logs only, never fed back).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from interfaces.state import ObjectState
from perception.cv_fit import CVFit, Measurement, measurement_cov, pixel_jacobian_plane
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

logger = logging.getLogger("foresight.track")

MODES = ("kalman", "cv", "handoff")
STATIC_TRACKERS = ("hsv", "learned")
WRIST_TRACKERS = ("blob", "numpy", "learned")
STATIC_SRC_CODES = {"none": 0, "hsv": 1, "learned": 2}  # per-frame ``static_src`` (float in the log)
# Per-frame ``handoff_state`` code: the WristHandoff state machine (OFF = no wrist in this mode).
HANDOFF_CODES = {"OFF": -1, FAR: 0, ACQUIRE: 1, TRACK: 2, LOST: 3}
SAME_T_S = 1e-8  # a repeated capture time is the same frame (warm-up planning frame)
TIMELINE_MAX = 400  # episode timeline entries kept (a flickering verdict must not grow it unbounded)

# ---- handoff mode codes (float in the per-frame log; the dicts go into the episode meta) ----
# Where the handoff is this frame (evaluated after the freeze decision and the alignment).
PHASE_CODES = {"no_state": 0, "static_fit": 1, "frozen_wait_wrist": 2, "align": 3, "latched": 4}
# Freeze / unfreeze decision of this frame. "live_*" = not frozen, with the reason it did not freeze.
FREEZE_CODES = {
    "live_no_fit": 1,  # no static fit yet (nothing accepted since the seed)
    "live_wait_wrist": 2,  # fit running; wrist not in TRACK and static not hand-gated
    "live_window_short": 3,  # wrist in TRACK but the fit window < min_frames (velocity not trusted yet)
    "freeze_wrist_track": 4,  # froze now: wrist took over
    "freeze_static_gated": 5,  # froze now: static hand gate fired (hand over the object)
    "frozen": 6,  # stays frozen (static ignored)
    "frozen_unfreeze_pending": 7,  # frozen; static back and wrist not tracking for < unfreeze_frames
    "unfreeze_static_back": 8,  # unfroze now (missed grasp / hand gone): static fit resumes this frame
}
# Why the close verdict is / is not given this frame: the FIRST failing check, in this order.
VERDICT_CODES = {"ok": 1, "no_state": 2, "no_wrist": 3, "stale": 4, "misaligned": 5, "clipped": 6, "latched": 7,
                 "no_depth": 8, "too_high": 9}
# What the re-anchor / latch XY came from this frame.
ANCHOR_CODES = {"none": -1, "p_hat": 0, "wrist_align": 1}

LOG_KEYS = (
    # --- every mode ---
    "t_capture",  # capture time of this frame (s)
    "state_valid",
    "sigma_pos_mm",
    "sigma_vel_cms",
    "coast_duration_s",  # time since the last information the policy state used (s)
    "tcp_vel_x",  # TCP XY velocity (m/s; finite difference of proprio over capture times)
    "tcp_vel_y",
    "gripper_width",  # finger gap given to the wrist finger mask (m)
    "anchor_x",  # re-anchor / latch XY handed to the eval
    "anchor_y",
    "anchor_code",  # ANCHOR_CODES
    "close_ok",
    "n_reinit",
    "repoint_count",
    # --- static point (cv / handoff; kalman reads the estimator for logging only) ---
    "static_meas_valid",
    "static_meas_x",  # static point offered to the fit (world m)
    "static_meas_y",
    "static_u",  # static pixel it was lifted from (HSV: after uv_bias; learned: net output)
    "static_v",
    "static_sigma_px",  # effective pixel sigma = pix_sigma / max(conf, 0.05)
    "static_conf",
    "static_src",  # STATIC_SRC_CODES
    "learned_score",  # static LearnedTracker heatmap confidence (NaN when not run)
    "last_gated",  # static hand-occlusion gate of the estimator this frame
    # --- CV fit (cv / handoff) ---
    "fit_pushed",  # 1 = the fit was stepped this frame (always 0 while handoff is frozen)
    "fit_accepted",  # the static point entered the fit window this frame
    "fit_d2",  # Mahalanobis d² of the point vs the CV prediction (NaN: window not full yet)
    "fit_rejected",  # the point was χ²-rejected
    "fit_flags",  # perception.cv_fit.FIT_FLAGS bitmask
    "fit_nonfinite_drops",  # cumulative non-finite points the fit dropped
    "n_window",  # fit window points
    "fit_pos_x",  # static estimate: live fit, or (handoff, frozen) the frozen forecast p̂(t)
    "fit_pos_y",
    "fit_vel_x",
    "fit_vel_y",
    "kf_pos_x",  # CVKalman comparison on the same accepted points (kalman mode: the estimator state)
    "kf_pos_y",
    "kf_vel_x",
    "kf_vel_y",
    "time_fit_ms",  # CVFit.push wall time
    # --- wrist (handoff) ---
    "handoff_state",  # HANDOFF_CODES
    "wrist_reason_code",  # WRIST_REASON_CODES (wrist_reason_code())
    "wrist_meas_valid",  # a wrist hit this frame
    "wrist_conf",
    "wrist_margin_px",
    "wrist_visible",
    "wrist_id_score",
    "wrist_u",  # tracked centre after truncation correction (when measured), BEFORE uv_bias (px)
    "wrist_v",
    "wrist_u_raw",  # tracker centre as returned: before truncation correction and uv_bias (px)
    "wrist_v_raw",
    "wrist_u_pred",  # where the prediction said the object is (px)
    "wrist_v_pred",
    "wrist_r_px",  # expected object radius in the wrist image (px) = fx·r/depth
    "wrist_score",  # tracker score (area ratio / heatmap)
    "wrist_blob_area",  # tracker matched area (px²), NaN if the tracker does not report one
    "wrist_gate_px",  # |uv − uv_pred| gate used this frame (px)
    "wrist_depth_m",  # predicted centre depth along the wrist optical axis
    "wrist_gap_m",  # |predicted object − TCP| (m)
    "wrist_plane_z",  # height the wrist pixel was lifted on (plane_z + applied centroid dz)
    "wrist_miss_count",  # consecutive TRACK misses (WristHandoff.misses)
    "wrist_nonfinite_drops",  # cumulative non-finite wrist lifts dropped by the handoff
    "wrist_rel_x",  # this frame's hit: object − TCP from the hand chain (m)
    "wrist_rel_y",
    "wrist_meas_x",  # this frame's hit in the robot frame: ee(t) + rel (m) — what the anchor averages
    "wrist_meas_y",
    # --- handoff decisions ---
    "handoff_phase",  # PHASE_CODES
    "freeze_code",  # FREEZE_CODES
    "frozen",  # 1 = static fit frozen at the end of this frame
    "freeze_age_s",  # t − freeze time
    "unfreeze_count",  # consecutive frames meeting the unfreeze condition
    "static_ignored",  # 1 = a static point existed this frame but was ignored (frozen)
    "align_active",  # 1 = anchor from the wrist hits this frame
    "align_n_hits",  # wrist hits averaged into the anchor
    "align_hit_age_s",  # t − newest hit time
    "align_hit_spread_mm",  # max |propagated hit − their mean| (hit consistency)
    "align_dx_preclip",  # anchor − p̂_static before the align_max_m clip (m)
    "align_dy_preclip",
    "align_corr_mm",  # |anchor − p̂_static| after the clip
    "align_clipped",  # 1 = the clip was active (wrong object / bad hit suspected)
    "align_err_mm",  # |wrist object − TCP| now (XY)
    "align_err_lead_mm",  # same, predicted verdict_lead_s ahead (what the verdict checks)
    "verdict_rel_lead_x",  # (p_w − ee) + (v_f − v_tcp)·lead (m)
    "verdict_rel_lead_y",
    "verdict_code",  # VERDICT_CODES
    "finger_depth_m",  # nearest depth between the fingertips given to the verdict (m)
    "verdict_depth_thr_m",  # pass when finger_depth_m <= this (pinch depth − top margin)
    # --- filled by scripts/eval_policy.py (EVAL_LOG_KEYS; NaN from the runtime itself) ---
    "delta_applied_s",
    "est_stale_s",  # t_c − timestamp of the estimate the policy path used
    "policy_grip_raw",  # policy's gripper command before any gate / overlay
    "gate_wait_s",  # close-gate + valid-to-close + P_s veto waiting so far this episode
    "time_perception_ms",  # estimator step + TrackRuntime.step
    "time_policy_ms",  # predict_action_chunk (NaN on frames without a replan)
    "time_control_ms",  # glue: action decode → command sent
)
# Keys of LOG_KEYS that only scripts/eval_policy.py can fill (the runtime leaves them NaN).
EVAL_LOG_KEYS = ("delta_applied_s", "est_stale_s", "policy_grip_raw", "gate_wait_s", "time_perception_ms",
                 "time_policy_ms", "time_control_ms")

# Why the wrist gave / did not give a point this frame (WristResult.reason → int for H5).
# Every string perception/wrist_measure.py can emit has a code (tests/test_track_runtime.py
# greps the module); anything else maps to 99 "unknown" and is counted.
WRIST_REASON_CODES = {"": 0, "ok": 1, "no_state": 2, "left_image": 3, "no_blob": 4, "gate": 5, "identity": 6,
                      "no_identity_ref": 7, "occluded_pred": 8, "bad_size": 9, "behind_camera": 10,
                      "confirming": 11, "depth": 12, "far": 13, "margin": 14, "start_failed": 15,
                      "occluded": 16, "lift_failed": 17, "low_conf": 18, "nonfinite": 19, "unknown": 99,
                      # TRACK entry with a measurement: "init(<why ACQUIRE was allowed>)"
                      "init(gap)": 101, "init(static_hand_gated)": 102, "init(static_lost)": 103}


def wrist_reason_code(reason: str) -> int:
    """``WristResult.reason`` → int (99 = unknown string; never -1)."""
    return int(WRIST_REASON_CODES.get(str(reason), WRIST_REASON_CODES["unknown"]))


def _inv(codes: dict[str, int]) -> dict[int, str]:
    return {v: k for k, v in codes.items()}


_VERDICT_NAME = _inv(VERDICT_CODES)


# ============================================================================ config
@dataclass(frozen=True)
class StaticNoise:
    """Static-camera point noise for the fit covariance. PLACEHOLDERS (2026-12-19).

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
    wrist: bool = False  # wrist camera tracking; exactly the handoff mode needs it
    wrist_tracker: str = "blob"
    require_valid_to_close: bool = False  # kalman / cv: hold the first close while the state is invalid
    static_noise: StaticNoise = field(default_factory=StaticNoise)
    wrist_noise: WristNoise = field(default_factory=WristNoise)
    fit_kwargs: dict = field(default_factory=dict)  # CVFit overrides (min_frames, max_coast_s, ...)
    handoff_params: dict = field(default_factory=dict)  # HandoffParams overrides
    noise_path: str | None = None
    # S5 learned tracker (perception/fast_head.py). Defaults: nothing learned runs.
    static_tracker: str = "hsv"
    fast_head_ckpt: str | None = None
    fast_head_kwargs: dict = field(default_factory=dict)  # LearnedTracker overrides (min_score, refresh_*)
    learned_noise: StaticNoise = field(default_factory=_learned_noise_default)
    wrist_ref_r_px: float | None = None  # wrist crop normalisation; None → static seed half-size
    repoint_after: int = 15
    # ---- handoff mode (see the module docstring) ----
    # Tolerance = DESIGN_V3 w = 10 mm. Lead = the gripper close time (eval sets it from
    # robot.gripper_close_time_s, 0.180 s in sim/cfg/collect.yaml).
    align_tol_m: float = 0.010
    align_max_m: float = 0.030  # ≥ 2× the p95 frozen-forecast drift (13.5 mm at 0.667 s)
    align_hist_s: float = 0.10  # wrist hits averaged into the anchor (≈3 frames at 30 Hz)
    verdict_lead_s: float = 0.180
    verdict_max_age_s: float = 0.07  # newest wrist hit at most ~2 frames old
    # Height part of the verdict: nearest depth between the fingertips (wrist depth image,
    # ``scene.get_wrist_depth_m``) ≤ pinch depth − this margin → the object top is at least
    # this far above the pinch line, i.e. inside the pads. The expert grasps 10 mm below the
    # top (interfaces/grasp_height DEFAULT_INSERT_M), so a nominal grasp passes with 5 mm to
    # spare. Pinch depth from the mount (``pinch_depth_m``: 0.1034 m). None = XY verdict only.
    verdict_top_margin_m: float | None = 0.005
    unfreeze_frames: int = 3

    @property
    def uses_learned(self) -> bool:
        return self.static_tracker == "learned" or (self.wrist and self.wrist_tracker == "learned")

    @property
    def close_gate_on(self) -> bool:
        """The eval holds the first close on ``TrackOut.close_ok`` (handoff: the wrist verdict)."""
        return bool(self.require_valid_to_close or self.mode == "handoff")

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"track mode must be one of {MODES}, got {self.mode!r}")
        if self.wrist_tracker not in WRIST_TRACKERS:
            raise ValueError(f"wrist tracker must be one of {WRIST_TRACKERS}, got {self.wrist_tracker!r}")
        if self.wrist and self.mode != "handoff":
            raise ValueError("the wrist camera is only used by --track-mode handoff (static and wrist are never "
                             "merged; parallel fusion was removed 2026-12-20)")
        if self.mode == "handoff":
            if not self.wrist:
                raise ValueError("track mode handoff aligns with the wrist camera: needs --wrist-track on")
            if not (0 < self.align_tol_m <= self.align_max_m):
                raise ValueError("need 0 < align_tol_m <= align_max_m")
            if not (self.align_hist_s > 0 and self.verdict_lead_s >= 0 and self.verdict_max_age_s > 0):
                raise ValueError("need align_hist_s > 0, verdict_lead_s >= 0, verdict_max_age_s > 0")
            if int(self.unfreeze_frames) < 1:
                raise ValueError("unfreeze_frames must be >= 1")
            if self.verdict_top_margin_m is not None and not self.verdict_top_margin_m >= 0:
                raise ValueError("verdict_top_margin_m must be >= 0 (or None = XY verdict only)")
        if self.static_tracker not in STATIC_TRACKERS:
            raise ValueError(f"static tracker must be one of {STATIC_TRACKERS}, got {self.static_tracker!r}")
        if self.static_tracker == "learned" and self.mode == "kalman":
            raise ValueError("--static-tracker learned feeds the CV fit: needs --track-mode cv or handoff")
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
        fields, ``fit`` → CVFit kwargs, ``handoff`` → HandoffParams fields,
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
        if "fuser" in data:
            raise ValueError(f"{p}: key 'fuser' was renamed to 'fit' (perception.cv_fit.CVFit kwargs)")
        unknown = set(data) - {"static", "wrist", "fit", "handoff", "learned", "fast_head"}
        if unknown:
            raise ValueError(f"{p}: unknown top-level keys {sorted(unknown)}")
        if "static" in data:
            self.static_noise = dataclasses.replace(self.static_noise, **data["static"])
        if "wrist" in data:
            w = dict(data["wrist"])
            if "uv_bias_px" in w:
                w["uv_bias_px"] = tuple(float(x) for x in w["uv_bias_px"])
            self.wrist_noise = dataclasses.replace(self.wrist_noise, **w)
        if "fit" in data:
            self.override(fit=data["fit"])
        if "handoff" in data:
            HandoffParams(**data["handoff"])  # validates the field names
            self.handoff_params = {**self.handoff_params, **data["handoff"]}
        if "learned" in data:
            self.learned_noise = dataclasses.replace(self.learned_noise, **data["learned"])
        if "fast_head" in data:
            self.fast_head_kwargs = {**self.fast_head_kwargs, **data["fast_head"]}
        self.noise_path = str(p)
        return self

    def override(self, *, handoff: dict | None = None, fit: dict | None = None) -> TrackConfig:
        """CLI overrides on top of the noise file (in place; returns self). ``None`` values are
        skipped. Handoff names are checked against ``HandoffParams``, fit names against
        ``CVFit``'s keyword arguments."""
        import inspect

        h = {k: v for k, v in (handoff or {}).items() if v is not None}
        f = {k: v for k, v in (fit or {}).items() if v is not None}
        if h:
            HandoffParams(**{**self.handoff_params, **h})  # validates names
            self.handoff_params = {**self.handoff_params, **h}
        if f:
            ok = set(inspect.signature(CVFit.__init__).parameters) - {"self"}
            bad = set(f) - ok
            if bad:
                raise ValueError(f"unknown CV fit parameters {sorted(bad)}")
            self.fit_kwargs = {**self.fit_kwargs, **f}
        return self

    def resolved(self) -> dict[str, Any]:
        """Effective HandoffParams / CVFit settings (defaults + overrides) for run meta."""
        import inspect

        fz = {k: p.default for k, p in inspect.signature(CVFit.__init__).parameters.items()
              if k != "self" and p.default is not inspect.Parameter.empty}
        fz.update(self.fit_kwargs)
        return {"handoff_params": dataclasses.asdict(HandoffParams(**self.handoff_params)),
                "fit_params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fz.items()},
                "wrist_noise": dataclasses.asdict(self.wrist_noise),
                "static_noise": dataclasses.asdict(self.static_noise)}

    def to_meta(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.update(codes_meta())
        return d


def codes_meta() -> dict[str, dict]:
    """Every per-frame code table (name → int) for the episode / run meta."""
    return {"handoff_codes": dict(HANDOFF_CODES), "static_src_codes": dict(STATIC_SRC_CODES),
            "phase_codes": dict(PHASE_CODES), "freeze_codes": dict(FREEZE_CODES),
            "verdict_codes": dict(VERDICT_CODES), "anchor_codes": dict(ANCHOR_CODES),
            "wrist_reason_codes": dict(WRIST_REASON_CODES)}


@dataclass
class TrackOut:
    """One control frame of the tracking runtime."""

    state: ObjectState | None  # what the policy path uses wherever ``est_now`` was used
    anchor_xy: np.ndarray | None  # re-anchor / latch XY (wrist anchor in handoff, else p̂_xy)
    align_active: bool  # handoff: anchor_xy comes from the wrist hits (replaces p̂_xy)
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
    """The estimator's lifted point this frame as a CV-fit ``Measurement`` (or None).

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
    """A learned static pixel as a CV-fit ``Measurement`` (source "static", same camera as HSV).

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


def cv_propagate(st: ObjectState, t: float) -> ObjectState:
    """Constant-velocity prediction of ``st`` to time ``t``: p + v·dt, Cov = F Cov Fᵀ."""
    dt = float(t) - float(st.timestamp)
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    P = np.asarray(st.covariance, np.float64)
    return ObjectState(np.asarray(st.position, np.float64) + np.asarray(st.velocity, np.float64) * dt,
                       np.asarray(st.velocity, np.float64).copy(), F @ P @ F.T, float(t), bool(st.valid))


def _sigmas(state: ObjectState | None) -> tuple[float, float]:
    if state is None:
        return float("nan"), float("nan")
    C = np.asarray(state.covariance, np.float64)
    sp = float(np.sqrt(max(np.linalg.eigvalsh(C[np.ix_([0, 1], [0, 1])]).max(), 0.0))) * 1e3
    sv = float(np.sqrt(max(np.linalg.eigvalsh(C[np.ix_([3, 4], [3, 4])]).max(), 0.0))) * 1e2
    return sp, sv


def _r(x: float, nd: int = 4) -> float | None:
    """Round for the timeline json (None for non-finite)."""
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ============================================================================ runtime
class TrackRuntime:
    """Per-episode tracking runtime. Build one per episode (or call ``reset``).

    ``mount``: ``interfaces.wrist_cam.WristMount`` (handoff only).
    ``tracker``: injected wrist tracker (tests); default from ``cfg.wrist_tracker``
    (``blob`` imports cv2 lazily; ``numpy`` is pure numpy).
    ``kalman_kwargs``: CVKalman settings of the fit's comparison filter (default: the
    estimator's CVKalman defaults).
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
        self.fit: CVFit | None = None
        self.handoff: WristHandoff | None = None
        self.static_learned = None  # perception.fast_head.LearnedTracker (static camera template)
        self.wrist_learned = None  # separate instance + template for the wrist camera
        if self.cfg.mode in ("cv", "handoff"):  # the fit only ever sees static points
            self.fit = CVFit(kalman_compare=True, kalman_kwargs=kalman_kwargs, **self.cfg.fit_kwargs)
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
        # Handoff verdict height threshold (m) from the mount geometry; None = XY verdict only.
        self.verdict_depth_m: float | None = None
        if self.cfg.mode == "handoff" and self.cfg.verdict_top_margin_m is not None:
            from interfaces.wrist_cam import pinch_depth_m

            self.verdict_depth_m = pinch_depth_m(mount) - float(self.cfg.verdict_top_margin_m)
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self.plane_z: float | None = None
        self.radius_m = float("nan")
        self.seeded = False
        self.seed_info: dict[str, Any] = {}
        if self.fit is not None:
            self.fit.reset()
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
        # Episode summary counters.
        self.n_frames = 0
        # Blind = gap since the last information the state used (before any: time since the
        # first frame after the seed). ``max_blind_s`` counts frames where the HoldLatch is NOT
        # latched (``latched`` of that frame): while latched the object is in the closing /
        # closed hand, hidden by design; a miss that unlatches counts again.
        self.max_blind_s = 0.0
        self.max_blind_all_s = 0.0  # whole episode, incl. carry (diagnostic only)
        self._t_first = float("nan")
        self._ever_measured = False
        self.n_unknown_reason = 0
        self.frames_wrist_track = 0
        self.first_track_gap_m = float("nan")
        self.n_static_meas = 0
        self.n_wrist_meas = 0
        self._n_reinit_est = 0
        # ---- handoff mode ----
        self._frozen: ObjectState | None = None  # fit state at the freeze (no static point after it)
        self.freeze_t = float("nan")
        self.freeze_reason = ""
        self.freeze_n_window = 0
        self.freeze_events: list[list] = []  # [t, "freeze" | "unfreeze", reason, n_window]
        self._unfreeze_count = 0
        self.n_unfreeze = 0
        self._wrist_hits: list[tuple[float, np.ndarray]] = []  # (t_i, ee_xy(t_i) + rel_i), last align_hist_s
        self._last_used_static_t = float("nan")  # newest static point the fit accepted (never after a freeze)
        self.n_fit_push_frozen = 0  # leak sentinel: fit stepped while frozen (must stay 0)
        self.n_static_ignored = 0  # static points available while frozen (ignored by design)
        self.n_align = 0
        self.n_align_clipped = 0
        self.max_align_corr_mm = float("nan")
        self.n_verdict_ok = 0
        self.first_verdict_ok_t = float("nan")
        self.first_hit_t = float("nan")
        self._align_was_active = False
        self._last_verdict = ""
        self.phase_frames: dict[str, int] = {}
        self.freeze_code_frames: dict[str, int] = {}
        self.verdict_code_frames: dict[str, int] = {}
        self.timeline: list[list] = []  # [t, event, {numbers}] — see _event
        self.n_timeline_dropped = 0

    def _event(self, t: float, kind: str, level: int = logging.INFO, **info: Any) -> None:
        """One handoff event: episode timeline entry (capped) + a ``foresight.track`` log line."""
        info = {k: (_r(v) if isinstance(v, (float, np.floating)) else v) for k, v in info.items()}
        if len(self.timeline) < TIMELINE_MAX:
            self.timeline.append([_r(t, 4), kind, info])
        else:
            self.n_timeline_dropped += 1
        if logger.isEnabledFor(level):
            logger.log(level, "track t=%.3f %s %s", t, kind, " ".join(f"{k}={v}" for k, v in info.items()))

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
        if self.fit is not None:
            self.fit.reset(plane_z=self.plane_z)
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
        if self.handoff is not None and not ok:
            logger.warning("track seed: no wrist identity (box %s) — the wrist will never enter TRACK, "
                           "handoff falls back to freezing on the static hand gate", self.seed_info["box_px"])
        return bool(ok)

    def _learned_uv_pred(self, est: Any, t: float, plane_z: float) -> np.ndarray | None:
        """Static crop centre: the fit state predicted to ``t`` (CV) projected at ``plane_z``,
        else the last learned pixel."""
        st = self.fit.state if self.fit is not None else None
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
                logger.exception("track: re-point call failed (episode continues)")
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
        wrist_depth_m: float | None = None,
    ) -> TrackOut:
        """One control frame captured at ``t_cap``.

        ``est`` = the StaticCamEstimator ALREADY stepped on this frame; ``est_state`` = what
        that step returned. ``ee_vel_xy`` None → finite difference of ``ee_pos`` over capture
        times. ``latched`` = HoldLatch.latched before this frame's update (alignment is off
        once latched). A repeated ``t_cap`` (warm-up planning frame) returns the same
        ``TrackOut`` without stepping anything.
        ``static_rgb``: the static frame the estimator saw (only the learned static tracker
        reads it). ``repoint_fn() -> box | None``: pointing-head re-call for the re-point hook.
        ``wrist_depth_m``: nearest depth between the fingertips (handoff verdict height check).
        """
        t = float(t_cap)
        if self._last_out is not None and abs(t - self._last_t) <= SAME_T_S:
            return self._last_out
        nan = float("nan")
        log = dict.fromkeys(LOG_KEYS, nan)
        log["t_capture"] = t
        log["gripper_width"] = nan if gripper_width is None else float(gripper_width)
        if not np.isfinite(self._t_first):
            self._t_first = t

        # ---- 1. TCP velocity (proprio only) ----
        ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        if ee_vel_xy is not None:
            v_tcp = np.asarray(ee_vel_xy, dtype=np.float64).reshape(-1)[:2].copy()
        elif self._prev_ee is not None and t > self._prev_ee[0]:
            v_tcp = (ee[:2] - self._prev_ee[1][:2]) / (t - self._prev_ee[0])
        else:
            v_tcp = np.zeros(2)
        self._prev_ee = (t, ee.copy())
        log["tcp_vel_x"], log["tcp_vel_y"] = float(v_tcp[0]), float(v_tcp[1])

        # ---- 2. this frame's static point (HSV lift, or the learned static tracker) ----
        plane_z = float(getattr(est, "plane_z", np.nan)) if self.plane_z is None else float(self.plane_z)
        prev = self.fit.state if self.fit is not None else None
        v_prev = None if prev is None else prev.velocity[:2]
        st_meas = static_measurement(est, t, self.cfg.static_noise, v_hat=v_prev)
        gated = bool(getattr(est, "last_gated", False))
        src = "hsv" if st_meas is not None else "none"
        frozen_now = self.cfg.mode == "handoff" and self._frozen is not None
        # The learned static tracker is not even run while frozen (its point would be ignored).
        if self.static_learned is not None and self.cfg.mode != "kalman" and not frozen_now:
            lm = self._static_learned_frame(t, static_rgb, est, plane_z, gated, v_prev, repoint_fn, log)
            if lm is not None:
                st_meas, src = lm, "learned"
        self._log_static(st_meas, src, gated, est, log)

        # ---- 3. the policy state of this mode ----
        res = None
        if self.cfg.mode == "kalman":
            state = est_state  # untouched: same object the estimator returned
            log["coast_duration_s"] = t - self._last_static_t if np.isfinite(self._last_static_t) else nan
            if state is not None:
                log["kf_pos_x"], log["kf_pos_y"] = (float(x) for x in state.position[:2])
                log["kf_vel_x"], log["kf_vel_y"] = (float(x) for x in state.velocity[:2])
            self._n_reinit_est = int(getattr(est, "n_redetects", 0) or 0)
            log["n_reinit"] = float(self._n_reinit_est)
        elif self.cfg.mode == "cv":
            state = self._push_fit(t, st_meas, plane_z, log)
            if src == "learned" and hasattr(self.static_learned, "feedback"):
                # Template refresh (off by default) only from points the fit accepted.
                self.static_learned.feedback("static" in self.fit.last_sources)
            log["coast_duration_s"] = float(self.fit.coast_duration_s) if np.isfinite(self.fit.coast_duration_s) \
                else nan
        else:
            state, res = self._handoff_frame(t, st_meas, gated, wrist_rgb, ee, ee_quat, plane_z, gripper_width,
                                             latched, log)
        log["sigma_pos_mm"], log["sigma_vel_cms"] = _sigmas(state)
        log["state_valid"] = float(state is not None and bool(state.valid))

        # ---- 4. wrist bookkeeping (handoff) ----
        tracking = self._log_wrist(res, ee, log)

        # ---- 5. anchor / close permission ----
        anchor_xy = None if state is None else np.asarray(state.position[:2], np.float64).copy()
        log["anchor_code"] = float(ANCHOR_CODES["none" if state is None else "p_hat"])
        align_active = False
        if self.cfg.mode == "handoff":
            anchor_xy, align_active, close_ok = self._align_and_verdict(t, state, ee, v_tcp, latched, anchor_xy, log,
                                                                        wrist_depth_m)
            if align_active:
                # The policy path gets the same object position the arm aligns to (wrist XY in the
                # robot frame, replaced, not merged); z and the velocity stay the static ones.
                pos = np.asarray(state.position, np.float64).copy()
                pos[:2] = anchor_xy
                state = dataclasses.replace(state, position=pos)
            self._count_phase(state, latched, align_active, log)
        else:
            state_ok = state is not None and bool(state.valid)
            close_ok = not (self.cfg.require_valid_to_close and not state_ok and not tracking)
        if anchor_xy is not None:
            log["anchor_x"], log["anchor_y"] = float(anchor_xy[0]), float(anchor_xy[1])
        log["close_ok"] = float(close_ok)
        log["repoint_count"] = float(self.n_repoint)

        # ---- 6. blind-time bookkeeping ----
        self.n_frames += 1
        c = float(log["coast_duration_s"])
        if np.isfinite(c):
            self._ever_measured = True
        else:  # nothing used yet: blind since the first frame after the seed
            c = t - self._t_first
        if np.isfinite(c):
            self.max_blind_all_s = max(self.max_blind_all_s, c)
            if not latched:
                self.max_blind_s = max(self.max_blind_s, c)
        out = TrackOut(state=state, anchor_xy=anchor_xy, align_active=align_active, close_ok=close_ok, log=log)
        self._last_t, self._last_out = t, out
        return out

    # ------------------------------------------------------------------ step pieces
    def _log_static(self, st_meas, src, gated, est, log) -> None:
        """Static point logging + counters (every mode)."""
        static_ok = st_meas is not None
        if static_ok:
            log["static_meas_x"], log["static_meas_y"] = (float(x) for x in st_meas.xy)
            if src == "learned":
                suv = self._learned_uv
                pix = self.cfg.learned_noise.pix_sigma
            else:
                luv = getattr(est, "last_uv", None)
                suv = None if luv is None else (np.asarray(luv, np.float64).reshape(2)
                                                - np.asarray(getattr(est, "uv_bias_px", (0.0, 0.0)), float))
                pix = self.cfg.static_noise.pix_sigma
            if suv is not None:
                log["static_u"], log["static_v"] = float(suv[0]), float(suv[1])
            log["static_sigma_px"] = float(pix) / max(float(st_meas.confidence), 0.05)
            self.n_static_meas += 1
            self._last_static_t = float(st_meas.t)
            if src == "learned":
                self.n_static_learned += 1
            else:
                self.n_static_hsv += 1
        log["static_meas_valid"] = float(static_ok)
        log["static_conf"] = float(st_meas.confidence) if static_ok else float("nan")
        log["static_src"] = float(STATIC_SRC_CODES[src])
        log["last_gated"] = float(gated)

    def _push_fit(self, t, st_meas, plane_z, log) -> ObjectState | None:
        """Step the static CV fit with this frame's static point (or none) and log it."""
        fit = self.fit
        if self.plane_z is None:
            fit.plane_z = plane_z
        t0 = time.perf_counter()
        st = fit.push([st_meas] if st_meas is not None else [], t)
        log["time_fit_ms"] = (time.perf_counter() - t0) * 1e3
        log["fit_pushed"] = 1.0
        log["fit_accepted"] = float(bool(fit.last_sources))
        log["fit_d2"] = float(fit.last_d2)
        log["fit_rejected"] = float(fit.last_gated)
        log["fit_flags"] = float(fit.last_flags)
        log["fit_nonfinite_drops"] = float(fit.n_nonfinite)
        log["n_window"] = float(len(fit))
        log["n_reinit"] = float(fit.n_reinit)
        if fit.last_sources:
            self._last_used_static_t = float(fit.last_point_t)
        if st is not None:
            log["fit_pos_x"], log["fit_pos_y"] = (float(x) for x in st.position[:2])
            log["fit_vel_x"], log["fit_vel_y"] = (float(x) for x in st.velocity[:2])
        kf = fit.kalman_state()
        if kf is not None:
            log["kf_pos_x"], log["kf_pos_y"] = (float(x) for x in kf.position[:2])
            log["kf_vel_x"], log["kf_vel_y"] = (float(x) for x in kf.velocity[:2])
        return st

    def _log_wrist(self, res, ee, log) -> bool:
        """Wrist per-frame log (handoff); returns whether the wrist is in TRACK."""
        if self.handoff is None:
            log["handoff_state"] = float(HANDOFF_CODES["OFF"])
            return False
        hs = res.state if res is not None else self.handoff.state
        tracking = hs == TRACK
        log["handoff_state"] = float(HANDOFF_CODES[hs])
        log["wrist_meas_valid"] = float(res is not None and res.measurement is not None)
        log["wrist_miss_count"] = float(self.handoff.misses)
        log["wrist_nonfinite_drops"] = float(self.handoff.n_nonfinite)
        if res is None:
            return tracking
        m = res.measurement
        log["wrist_conf"] = float(m.confidence) if m is not None else float("nan")
        log["wrist_margin_px"] = float(res.margin_px)
        log["wrist_visible"] = float(res.visible_fraction)
        log["wrist_id_score"] = float(res.id_score)
        if res.uv is not None:
            log["wrist_u"], log["wrist_v"] = (float(x) for x in np.asarray(res.uv)[:2])
        if res.uv_raw is not None:
            log["wrist_u_raw"], log["wrist_v_raw"] = (float(x) for x in np.asarray(res.uv_raw)[:2])
        if res.uv_pred is not None:
            log["wrist_u_pred"], log["wrist_v_pred"] = (float(x) for x in np.asarray(res.uv_pred)[:2])
        log["wrist_r_px"] = float(res.r_px)
        if m is not None and m.rel_xy is not None:
            log["wrist_rel_x"], log["wrist_rel_y"] = (float(x) for x in m.rel_xy)
            hit = ee[:2] + m.rel_xy
            log["wrist_meas_x"], log["wrist_meas_y"] = float(hit[0]), float(hit[1])
        code = wrist_reason_code(res.reason)
        if code == WRIST_REASON_CODES["unknown"]:
            self.n_unknown_reason += 1
            logger.warning("track: unknown wrist reason %r (add it to WRIST_REASON_CODES)", res.reason)
        log["wrist_reason_code"] = float(code)
        log["wrist_score"] = float(res.score)
        log["wrist_blob_area"] = float(res.blob_area)
        log["wrist_gate_px"] = float(res.gate_px)
        log["wrist_depth_m"] = float(res.depth_m)
        log["wrist_gap_m"] = float(res.gap_m)
        log["wrist_plane_z"] = float(res.plane_z_used)
        if tracking:
            self.frames_wrist_track += 1
            if not np.isfinite(self.first_track_gap_m):
                self.first_track_gap_m = float(res.gap_m)
        return tracking

    # ------------------------------------------------------------------ handoff mode
    def _handoff_frame(self, t, st_meas, gated, wrist_rgb, ee, ee_quat, plane_z, gripper_width, latched,
                       log) -> tuple[ObjectState | None, Any]:
        """Static CV fit until the freeze, then the frozen forecast; wrist tracked for alignment.

        Order inside the frame (each step logged):
          a. unfreeze check (BEFORE the static push, so the unfreeze frame's static point is used)
          b. static: push the fit (not frozen) or propagate the frozen state (static ignored)
          c. wrist: step the handoff state machine around the best prediction; store the hit
          d. freeze decision (after the wrist step: "wrist in TRACK" is this frame's state)
          e. blind time + validity of the returned state
        Returns (static state for the policy path — the anchor replaces its XY later, WristResult).
        """
        fit, cfg = self.fit, self.cfg
        # a. Unfreeze: the wrist lost the object (not TRACK since the last frame), nothing is in
        #    the hand, and the static camera sees the object again without the hand over it.
        unfroze = False
        if self._frozen is not None:
            back = (not latched) and self.handoff.state != TRACK and st_meas is not None and not gated
            self._unfreeze_count = self._unfreeze_count + 1 if back else 0
            if self._unfreeze_count >= int(cfg.unfreeze_frames):
                self._event(t, "unfreeze", reason="static_back", frozen_for_s=t - self.freeze_t,
                            n_window=len(fit), hits_dropped=len(self._wrist_hits))
                self.freeze_events.append([t, "unfreeze", "static_back", len(fit)])
                self._frozen = None
                self._unfreeze_count = 0
                self.n_unfreeze += 1
                self._wrist_hits = []  # hits were relative to the old approach; start over
                unfroze = True
        log["unfreeze_count"] = float(self._unfreeze_count)

        # b. Static.
        if self._frozen is None:
            log["static_ignored"] = 0.0  # live: every static point goes to the fit
            static_state = self._push_fit(t, st_meas, plane_z, log)
        else:
            # No fit.push here: this is the "no static information after the freeze" guarantee.
            log["fit_pushed"] = 0.0
            log["n_window"] = float(len(fit))
            log["static_ignored"] = float(st_meas is not None)
            self.n_static_ignored += int(st_meas is not None)
            static_state = cv_propagate(self._frozen, t)
            log["fit_pos_x"], log["fit_pos_y"] = (float(x) for x in static_state.position[:2])
            log["fit_vel_x"], log["fit_vel_y"] = (float(x) for x in static_state.velocity[:2])

        # c. Wrist: look where the newest hit says (propagated with v_f), else the static estimate.
        res = None
        if self.handoff is not None and wrist_rgb is not None:
            pred = None if static_state is None else self._wrist_pred_state(t, static_state)
            res = self.handoff.step(
                t=t, rgb=wrist_rgb, state=pred, ee_pos=ee, ee_quat_wxyz=ee_quat, plane_z=plane_z,
                radius_m=self.radius_m if np.isfinite(self.radius_m) else 0.03,
                static_ok=st_meas is not None, static_hand_gated=gated, gripper_width=gripper_width,
            )
            m = res.measurement
            if m is not None and m.rel_xy is not None and not latched:
                # The hit in the robot's own frame: TCP now + direct object − TCP offset.
                self._wrist_hits.append((t, ee[:2] + np.asarray(m.rel_xy, np.float64).reshape(2)))
                self.n_wrist_meas += 1
                if not np.isfinite(self.first_hit_t):
                    self.first_hit_t = t
                    self._event(t, "first_wrist_hit", rel_mm=1e3 * float(np.linalg.norm(m.rel_xy)),
                                frozen=self._frozen is not None, gap_m=float(res.gap_m))
        tracking = res is not None and res.state == TRACK
        keep = t - float(cfg.align_hist_s)
        self._wrist_hits = [h for h in self._wrist_hits if h[0] >= keep - 1e-9]

        # d. Freeze decision.
        if self._frozen is None:
            if fit.state is None:
                code = "live_no_fit"
            elif gated or (tracking and fit.window_full):
                code = "freeze_static_gated" if gated else "freeze_wrist_track"
                why = "static_gated" if gated else "wrist_track"
                self._frozen = fit.state
                self.freeze_t, self.freeze_reason, self.freeze_n_window = t, why, len(fit)
                self.freeze_events.append([t, "freeze", why, len(fit)])
                self._unfreeze_count = 0
                st = self._frozen
                self._event(t, "freeze", reason=why, n_window=len(fit), valid=bool(st.valid),
                            p_x=float(st.position[0]), p_y=float(st.position[1]),
                            v_x=float(st.velocity[0]), v_y=float(st.velocity[1]),
                            sigma_v_cms=_sigmas(st)[1], last_static_age_s=t - self._last_used_static_t,
                            wrist_state=res.state if res is not None else None)
                if why == "static_gated" and not tracking:
                    logger.info("track t=%.3f freeze on the static hand gate before the wrist tracked: the "
                                "frozen forecast must carry the approach until the wrist finds the object", t)
                static_state = cv_propagate(self._frozen, t)
            elif tracking:
                code = "live_window_short"
            else:
                code = "live_wait_wrist"
            if unfroze and code in ("live_wait_wrist", "live_window_short", "live_no_fit"):
                code = "unfreeze_static_back"
        else:
            code = "frozen_unfreeze_pending" if self._unfreeze_count > 0 else "frozen"
        frozen = self._frozen is not None
        log["freeze_code"] = float(FREEZE_CODES[code])
        self.freeze_code_frames[code] = self.freeze_code_frames.get(code, 0) + 1
        log["frozen"] = float(frozen)
        log["freeze_age_s"] = t - self.freeze_t if frozen else np.nan
        if frozen and log["fit_pushed"] == 1.0 and code not in ("freeze_wrist_track", "freeze_static_gated"):
            self.n_fit_push_frozen += 1  # cannot happen by construction; counted so a test / summary sees it

        # e. Blind = time since the last information the loop USED (static point before the
        #    freeze, wrist hit after it).
        last_info = max([x for x in (self._last_used_static_t,
                                     self._wrist_hits[-1][0] if self._wrist_hits else np.nan) if np.isfinite(x)],
                        default=np.nan)
        log["coast_duration_s"] = t - last_info if np.isfinite(last_info) else np.nan
        if static_state is None:
            return None, res
        if frozen:
            # Valid while the wrist has a fresh hit, else within the fit's own coast limit.
            fresh = bool(self._wrist_hits) and t - self._wrist_hits[-1][0] <= cfg.verdict_max_age_s + 1e-9
            coast_ok = np.isfinite(self._last_used_static_t) and t - self._last_used_static_t <= fit.max_coast_s + 1e-9
            static_state = dataclasses.replace(static_state, valid=bool(self._frozen.valid and (fresh or coast_ok)))
        return static_state, res

    def _wrist_pred_state(self, t: float, static_state: ObjectState) -> ObjectState:
        """Where the wrist should look: the newest wrist hit propagated with the static v,
        else the static state. Covariance: the static (CV-propagated) one."""
        if not self._wrist_hits:
            return static_state
        t_i, p_i = self._wrist_hits[-1]
        v = np.asarray(static_state.velocity, np.float64)
        pos = np.asarray(static_state.position, np.float64).copy()
        pos[:2] = p_i + v[:2] * (t - t_i)
        return dataclasses.replace(static_state, position=pos)

    def _align_and_verdict(self, t, state, ee, v_tcp, latched, anchor_xy, log, wrist_depth_m=None):
        """(anchor_xy, align_active, close_ok) for the handoff mode (module docstring steps 3–4).

        Checks run in a fixed order and ``verdict_code`` names the FIRST one that failed:
        no_state → latched → no_wrist (no hit in align_hist_s) → clipped → stale →
        misaligned → no_depth → too_high → ok.
        """
        nan = float("nan")
        log["finger_depth_m"] = nan if wrist_depth_m is None else float(wrist_depth_m)
        log["verdict_depth_thr_m"] = nan if self.verdict_depth_m is None else float(self.verdict_depth_m)
        log["align_n_hits"] = float(len(self._wrist_hits))
        code = "ok"
        active = False
        close_ok = False
        info: dict[str, Any] = {}
        if state is None:
            code = "no_state"
        elif latched:
            code = "latched"
        elif not self._wrist_hits:
            code = "no_wrist"
        else:
            v = np.asarray(state.velocity, np.float64)[:2]
            p_hat = np.asarray(state.position, np.float64)[:2]
            # Every hit carried to "now" with the frozen static velocity, then averaged.
            props = np.array([p_i + v * (t - t_i) for t_i, p_i in self._wrist_hits])
            p_w = props.mean(axis=0)
            corr = p_w - p_hat
            log["align_dx_preclip"], log["align_dy_preclip"] = float(corr[0]), float(corr[1])
            n = float(np.linalg.norm(corr))
            clipped = n > self.cfg.align_max_m
            if clipped:
                corr = corr * (self.cfg.align_max_m / n)
                self.n_align_clipped += 1
                if self.n_align_clipped == 1:
                    logger.warning("track t=%.3f wrist anchor %.1f mm from the frozen forecast > align_max_m "
                                   "%.1f mm: clipped, no verdict (wrong object or bad hit?)", t, 1e3 * n,
                                   1e3 * self.cfg.align_max_m)
            anchor_xy = p_hat + corr
            active = True
            self.n_align += 1
            corr_mm = float(np.linalg.norm(corr)) * 1e3
            self.max_align_corr_mm = corr_mm if not np.isfinite(self.max_align_corr_mm) else max(
                self.max_align_corr_mm, corr_mm)
            # Verdict geometry: object − TCP now, and predicted one gripper close time ahead.
            rel = p_w - ee[:2]
            rel_lead = rel + (v - np.asarray(v_tcp, np.float64)[:2]) * float(self.cfg.verdict_lead_s)
            age = t - self._wrist_hits[-1][0]
            log["align_hit_age_s"] = age
            log["align_hit_spread_mm"] = float(np.linalg.norm(props - p_w, axis=1).max()) * 1e3
            log["align_corr_mm"] = corr_mm
            log["align_clipped"] = float(clipped)
            log["align_err_mm"] = float(np.linalg.norm(rel)) * 1e3
            log["align_err_lead_mm"] = float(np.linalg.norm(rel_lead)) * 1e3
            log["verdict_rel_lead_x"], log["verdict_rel_lead_y"] = float(rel_lead[0]), float(rel_lead[1])
            log["anchor_code"] = float(ANCHOR_CODES["wrist_align"])
            info = {"err_lead_mm": log["align_err_lead_mm"], "corr_mm": corr_mm, "age_s": age,
                    "n_hits": len(self._wrist_hits), "finger_depth_m": log["finger_depth_m"]}
            if clipped:
                code = "clipped"
            elif age > self.cfg.verdict_max_age_s + 1e-9:
                code = "stale"
            elif float(np.linalg.norm(rel_lead)) > self.cfg.align_tol_m:
                code = "misaligned"
            elif self.verdict_depth_m is not None and not (wrist_depth_m is not None
                                                           and np.isfinite(float(wrist_depth_m))):
                code = "no_depth"
            elif self.verdict_depth_m is not None and float(wrist_depth_m) > self.verdict_depth_m:
                code = "too_high"
            else:
                close_ok = True
                self.n_verdict_ok += 1
        log["align_active"] = float(active)
        log["verdict_code"] = float(VERDICT_CODES[code])
        self.verdict_code_frames[code] = self.verdict_code_frames.get(code, 0) + 1
        # Transitions → timeline / log (not every frame).
        if active != self._align_was_active:
            self._event(t, "align_start" if active else "align_stop", **(info if active else {"why": code}))
            self._align_was_active = active
        if code != self._last_verdict:
            self._event(t, f"verdict:{code}", level=logging.DEBUG, **info)
            self._last_verdict = code
        if close_ok and not np.isfinite(self.first_verdict_ok_t):
            self.first_verdict_ok_t = t
            self._event(t, "first_verdict_ok", **info)
        return anchor_xy, active, close_ok

    def _count_phase(self, state, latched, align_active, log) -> None:
        """Per-frame ``handoff_phase`` (after the freeze decision and the alignment)."""
        if state is None:
            ph = "no_state"
        elif latched:
            ph = "latched"
        elif align_active:
            ph = "align"
        elif self._frozen is not None:
            ph = "frozen_wait_wrist"
        else:
            ph = "static_fit"
        log["handoff_phase"] = float(PHASE_CODES[ph])
        self.phase_frames[ph] = self.phase_frames.get(ph, 0) + 1

    # ------------------------------------------------------------------ outputs
    def episode_summary(self) -> dict[str, Any]:
        n_reinit = self.fit.n_reinit if self.fit is not None else self._n_reinit_est
        out = {
            "mode": self.cfg.mode,
            "wrist": bool(self.cfg.wrist),
            "max_blind_s": float(self.max_blind_s),  # frames with the HoldLatch not latched (W3)
            "max_blind_all_s": float(self.max_blind_all_s),
            "never_measured": not self._ever_measured,  # then max_blind_s = time since the seed frame
            "n_reinit": int(n_reinit),
            "n_frames": int(self.n_frames),
            "n_static_meas": int(self.n_static_meas),
            "fit_nonfinite_drops": None if self.fit is None else int(self.fit.n_nonfinite),
            "fit_rejected": None if self.fit is None else int(self.fit.n_rejected),
            "repoint_count": int(self.n_repoint),
            "static_tracker": self.cfg.static_tracker,
            "n_static_learned": int(self.n_static_learned),
            "n_static_hsv": int(self.n_static_hsv),
            "n_repoint_requests": int(self.n_repoint_requests),
            "static_learned_seed_ok": self.static_learned_seed_ok,
            "static_learned_stats": None if self.static_learned is None or not hasattr(self.static_learned, "stats")
            else self.static_learned.stats(),
            "seed": dict(self.seed_info),
        }
        if self.cfg.mode != "handoff":
            return out
        out.update({
            # wrist
            "n_unknown_wrist_reason": int(self.n_unknown_reason),
            "handoff_events": [list(e) for e in self.handoff.events],
            "handoff_n_init": int(self.handoff.n_init),
            "handoff_n_lost": int(self.handoff.n_lost),
            "wrist_nonfinite_drops": int(self.handoff.n_nonfinite),
            "frames_wrist_track": int(self.frames_wrist_track),
            "first_track_gap_m": None if not np.isfinite(self.first_track_gap_m) else float(self.first_track_gap_m),
            "n_wrist_meas": int(self.n_wrist_meas),
            "wrist_learned_stats": None if self.wrist_learned is None or not hasattr(self.wrist_learned, "stats")
            else self.wrist_learned.stats(),
            "first_hit_t": _r(self.first_hit_t),
            # freeze
            "freeze_t": None if not np.isfinite(self.freeze_t) else float(self.freeze_t),
            "freeze_reason": self.freeze_reason or None,
            "freeze_n_window": int(self.freeze_n_window),
            "freeze_events": [list(e) for e in self.freeze_events],
            "n_unfreeze": int(self.n_unfreeze),
            "n_static_ignored": int(self.n_static_ignored),
            "n_fit_push_frozen": int(self.n_fit_push_frozen),  # must be 0
            # alignment + verdict
            "n_align": int(self.n_align),
            "n_align_clipped": int(self.n_align_clipped),
            "max_align_corr_mm": _r(self.max_align_corr_mm, 2),
            "n_verdict_ok": int(self.n_verdict_ok),
            "first_verdict_ok_t": None if not np.isfinite(self.first_verdict_ok_t) else float(self.first_verdict_ok_t),
            "verdict_depth_m": self.verdict_depth_m,
            # per-frame code histograms + the event timeline (codes → names in codes_meta())
            "phase_frames": dict(self.phase_frames),
            "freeze_code_frames": dict(self.freeze_code_frames),
            "verdict_code_frames": dict(self.verdict_code_frames),
            "timeline": [list(e) for e in self.timeline],
            "timeline_dropped": int(self.n_timeline_dropped),
        })
        return out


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
      distractors). ``anchor_xy`` (re-anchor XY actually used) adds anchor_err_* the same way.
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
        "dist_to_target_at_close_mm": None,  # p̂ at the close row vs target / each distractor
        "dist_to_distractors_at_close_mm": None,
        "distractors_available": bool(distractors_xy),
    }
    if k is not None:
        d = np.asarray(ee_pos_post, np.float64)[k] - np.asarray(obj_pos_post, np.float64)[k]
        out["hand_obj_dist_at_close_mm"] = _f(float(np.linalg.norm(d)) * 1e3)
        out["hand_obj_xy_at_close_mm"] = _f(float(np.linalg.norm(d[:2])) * 1e3)
        if distractors_xy and np.all(np.isfinite(e[k])):
            d_t = float(np.linalg.norm(e[k] - o[k]))
            dists = {str(name): float(np.linalg.norm(e[k] - np.asarray(p, np.float64).reshape(-1)[:2]))
                     for name, p in distractors_xy.items()}
            out["wrong_object"] = bool(min(dists.values()) < d_t)
            out["dist_to_target_at_close_mm"] = d_t * 1e3
            out["dist_to_distractors_at_close_mm"] = {n: d * 1e3 for n, d in dists.items()}
    if anchor_xy is not None:
        a = np.asarray(anchor_xy, np.float64).reshape(-1, 2)
        aerr = np.linalg.norm(a - o, axis=1) * 1e3
        out["anchor_err_mm"] = aerr
        out["anchor_err_at_close_mm"] = None if k is None else _f(aerr[k])
        out["anchor_err_last10_mm"] = _last(aerr)
    return out
