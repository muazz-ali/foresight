#!/usr/bin/env python3
"""Test a trained policy in Isaac.

WHAT THIS FILE DOES
  Load a trained SmolVLA checkpoint. Drop a moving object in the sim at a few
  belt speeds (default 0 / 10 / 15 / 20 cm/s). Let the policy try to pick it up
  and put it in the bowl. Count how often it works at each speed.

WHAT THE POLICY SEES
  Two camera images, the hand state, and a 5-number pack: where the object
  will be (x, y), object-centre height p̂z, and how fast it moves (vx, vy), looked
  ahead by Δ_est seconds (constant-velocity guess), then Δ_est itself (14-D state,
  DESIGN_V3 §4.1). p̂z comes from the estimator, never sim GT.
  Two events, no sim attach flag (policy.relabel.HoldLatch):
    L = first capture after a closed gripper command: anchor = tracked object, v̂ frozen;
        pack = (anchor, latched v̂), anchors = anchor, feed-forward = latched v̂.
        Reopening before H (a miss) unlatches.
    H = closed ≥ close time and tracked object ≤ 4 cm from the TCP: pack = (anchor, 0),
        feed-forward = 0, for the rest of the episode.

  `--cond-source oracle|filter` picks where those numbers come from.
    oracle = simulator truth (default). This is Gate G1.
    filter = static camera + Kalman filter. This is Gate G2b (filter swap).
  `--zero-conditioning` sets the pack to all zeros. It is the sanity
    check: if the policy really uses the numbers, success should drop a lot.
    It cannot be mixed with `--cond-source filter`.
  `--claim-timing on` enables DelayInjection. Network inputs share one capture
    time t_c; the pack uses Δ_est (reported), never the true applied Δ.
  Proprio roll-forward follows the checkpoint's ``label_shift`` flag (not the
    claim-timing switch): last sent command before t_c + Δ_est; measured state
    when Δ_est < h/2. Rel cond is rebuilt from the rolled hand.
  `--delta-est-bias` / `--delta-est-jitter` make Δ_est ≠ applied (Task 16).
  `--forecast-rel on` decodes actions as offsets from the object forecast, re-anchored
    every frame. `--forecast-rel` / `--velocity-ff` default on for forecast checkpoints.

WHAT SUCCESS LOOKS LIKE (see foresight_plan.md for the real gate text)
  G1 needs two runs of this script on the same checkpoint:
    (a) normal run: success stays flat from 0 to 20 cm/s (drop < 15 points).
    (b) `--zero-conditioning` run: success at mid speed falls by >= 15 points.
  This script only writes the per-speed table (gate_g1_report.json) and one
  line per episode (metrics.jsonl). 
  The pass/fail verdict is made by scripts/gate_g1.py, which merges the (a) and (b) reports.
  Sample size: trials n >= 80 per speed before you claim G1 passed or failed.

FAILURE LABELS (policy only)
  The code currently stores: never-held | held-no-lift | lifted-no-place |
  success. The plan calls the first two never-glued and glued-no-lift.
  "Held" means the grasp latch closed on the object, or the diagnostic
  finger hold with --no-attach. Labels use the 0/1 holding log and max object height via
  sim.success.classify_policy_failure.
  We do not use the expert stage labels here.
  Physics-grasp (house / throw) episodes also get a timing label
  (eval/timing_labels.py): never-closed | off-table | aim | early | late |
  short-close | success. Gate G3 scores those with eval/gate_g3.py.

SEEDING
  Every episode seeds python/numpy/torch from the episode seed, and the
  SmolVLA flow-matching noise is drawn from its own seeded generator. 
  Same seed + same flags = same rollout (see --torch-deterministic for GPU kernels).

TIMING OVERLAYS (Phase 3, eval-time only; all default off = old behaviour)
  --reflex on            ReflexClose steers XY + closes in the last ~10 cm.
                         Close time = robot.gripper_close_time_s in the config.
  --action-buffer on     timestamped ActionBuffer: stale chunk slots are dropped.
  --inject-latency-s L   the policy plans from an observation L s old. Buffer
                         off: its chunk still plays from the first action (late
                         by L). Buffer on: slots already in the past are skipped.
"""

from __future__ import annotations

import argparse
import json
import inspect
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

FORESIGHT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = FORESIGHT_ROOT / "sim" / "phase0_cfg.yaml"

sys.path.insert(0, str(FORESIGHT_ROOT))
from eval.gate_g1 import G1_SPEEDS, HIGH_M_S, MID_M_S  # noqa: E402
from interfaces.state import ObjectState  # noqa: E402

# (--trials-per-speed 80) before claiming G1 pass or fail.
G1_TRIALS = 100

# --force-place is a DEBUG helper, not part of the G1 score. After the policy
# picks the object, a simple script (not the policy) carries it to the bowl and
# lets go. It tests "does release/drop work?" on its own.
# These are the script's steps (mirrors expert carry→lower→open→home).
_FP_IDLE = 0
_FP_CARRY = 1
_FP_LOWER = 2
_FP_UNGLUE = 3
_FP_OPEN = 4
_FP_HOME = 5
_FP_DONE = 6
# Soft-start only (right after attach). Place waypoints are full targets — DiffIK smooths.
_FP_SOFT_STEP_M = 0.02


def _step_toward(current: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
    """Move at most ``max_step`` meters toward ``target`` (soft-start after attach)."""
    cur = np.asarray(current, dtype=np.float64).reshape(3)
    tgt = np.asarray(target, dtype=np.float64).reshape(3)
    delta = tgt - cur
    dist = float(np.linalg.norm(delta))
    if dist <= max_step or dist < 1e-9:
        return tgt.copy()
    return cur + delta * (max_step / dist)


def _build_parser() -> argparse.ArgumentParser:
    """All CLI flags. Isaac's own launcher flags (--headless etc.) are added in main()."""
    p = argparse.ArgumentParser(description="Foresight G1 closed-loop policy eval")
    p.add_argument("--checkpoint", type=str, default="runs/p3_throw/pretrained_model")
    p.add_argument("--zero-conditioning", action="store_true", help="Sanity: zero conditioning vector")
    p.add_argument(
        "--cond-shift-m",
        type=float,
        nargs=2,
        default=None,
        metavar=("DX", "DY"),
        help="Claim test: add (DX, DY) m to p̂ the model sees. If the model uses the "
        "numbers, the hand should miss by about this much.",
    )
    p.add_argument(
        "--cond-source",
        choices=["oracle", "filter"],
        default="filter",
        help="Where the 4 conditioning numbers come from. oracle = sim truth (default). "
        "filter = static camera + Kalman. Filter runs warm up 2 frames before the first plan.",
    )
    p.add_argument(
        "--delta",
        type=float,
        default=None,
        help="conditioning look-ahead (s); default = state_machine_params.policy_look_ahead_s",
    )
    p.add_argument("--trials-per-speed", type=int, default=G1_TRIALS)
    p.add_argument("--episode-seeds", type=int, nargs="+", default=None,
                   help="run exactly these episode seeds (overrides --trials-per-speed and the "
                   "seed + speed*1000 + i scheme); the asset world still comes from --seed")
    p.add_argument("--speeds", type=float, nargs="+", default=list(G1_SPEEDS))
    p.add_argument("-c", "--sim_cfg_file", default=str(DEFAULT_CFG))
    p.add_argument("-o", "--output_dir", default=str(FORESIGHT_ROOT / "data" / "p1_throw" / "eval"))
    p.add_argument("--seed", type=int, default=9000)
    p.add_argument("--object-usd", default=None)
    p.add_argument(
        "--force-target", default=None,
        help="Mode 2 only: pin the target category for every episode (e.g. onion, cube_red; one of "
             "scene.object_categories). Diagnostics such as the pad-timing sweep "
             "(tools/diag/pad_timing.py); default off = the seed draws the target.")
    p.add_argument("--container-usd", default=None)
    p.add_argument("--debug", action="store_true", help="DEBUG logs + write stitched MP4 per episode")
    p.add_argument(
        "--save-conditioning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save per-episode .h5 + .json (object motion, cond, cameras if debug). Default on.",
    )
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="How many actions to execute from each policy chunk before replan "
        "(default: value in checkpoint, usually 50). Plan target ~5–8 (~200 ms).",
    )
    p.add_argument(
        "--no-attach",
        action="store_true",
        help="Diagnostic: never set the grasp latch; rely on finger close + PhysX only",
    )
    p.add_argument(
        "--force-place",
        action="store_true",
        help="Diagnostic: after lift, servo to drop pose then open+freeze (tests release/drop)",
    )
    # Phase 3 timing overlays. Defaults = old eval behaviour.
    p.add_argument("--reflex", choices=["on", "off"], default="off",
                   help="ReflexClose overlay in the last ~10 cm (G3 arm). Default off.")
    p.add_argument("--action-buffer", choices=["on", "off"], default="off",
                   help="Timestamped ActionBuffer: drop chunk slots whose time has passed.")
    p.add_argument("--inject-latency-s", type=float, default=0.0,
                   help="Simulated inference delay (s): plan from an observation this old.")
    p.add_argument(
        "--claim-timing",
        choices=["on", "off"],
        default="off",
        help="Use DelayInjection reported Δ for the 5-D pack (claim path).",
    )
    p.add_argument(
        "--delta-est-bias",
        type=float,
        default=0.0,
        help="Add this many seconds to Δ_est (Task 16: exercise streamer Δ−Δ_est).",
    )
    p.add_argument(
        "--delta-est-jitter",
        type=float,
        default=0.0,
        help="Gaussian std (s) on Δ_est, redrawn every step (the replan step's value is used). 0 = none. Task 16.",
    )
    p.add_argument(
        "--forecast-rel",
        choices=["on", "off"],
        default=None,
        help="Per-frame re-anchor: action XYZ relative to the object forecast at run time. "
        "Default: on for action_frame=forecast checkpoints, else off.",
    )
    # Sanity checks: change one input the model reads, keep everything else.
    p.add_argument(
        "--velocity-ff",
        choices=["on", "off"],
        default=None,
        help="Send v̂_obj (XY, zero once held) as arm velocity feed-forward, like the expert. "
        "Default: on for action_frame=forecast checkpoints, else off.",
    )
    p.add_argument("--blank-cam", choices=["none", "static", "wrist", "both"], default="none",
                   help="Gray frames for this camera everywhere the robot looks: policy, pointing head "
                   "and (static) the tracker. The .mp4 still shows the real view.")
    p.add_argument("--blank-cam-policy-only", action="store_true",
                   help="Old behaviour: blank only the images given to the action policy.")
    p.add_argument("--target-source", choices=["pointing", "spawn"], default="pointing",
                   help="Filter arm: what seeds the tracker. pointing = pointing head box on the first "
                   "static frame (same instruction as the policy). spawn = ORACLE baseline: sim spawn pose.")
    p.add_argument("--pointing-head", default=None, help="PointingHead .pt (policy/pointing.py)")
    p.add_argument("--instruction-target", default="target",
                   help="target, or distractor[:i] = name the i-th still on-table distractor (C7 swap).")
    p.add_argument("--replay-json", nargs="+", default=None,
                   help="Mode 2 collect episode jsons to replay exactly (same asset_seed, seed, speed, "
                   "target); needs -c sim/mode2_cfg.yaml. Overrides --seed/--speeds/--episode-seeds.")
    p.add_argument("--house-split", default=None,
                   help="house_split.json: refuse --replay-json episodes not in its test houses.")
    p.add_argument("--language", type=str, default=None,
                   help="Override the task text (default: built from the scene's object/container).")
    p.add_argument("--distractor-usd", default=None,
                   help="E3: add a static second object (this USD) 12-16 cm from the target's start.")
    p.add_argument("--cond-donor-dir", default=None,
                   help="E1: feed the 4 numbers of a different logged episode at the same speed "
                   "(eval h5 files eval_model_v<speed>_s<seed>_cond.h5 in this dir; donor = next seed).")
    p.add_argument("--hand-shift-m", type=float, nargs=2, default=None, metavar=("DX", "DY"),
                   help="E1: tell the model its hand is (DX, DY) m elsewhere; the real hand is unchanged.")
    p.add_argument("--cond-vel-override", type=float, nargs=2, default=None, metavar=("VX", "VY"),
                   help="Replace v̂ (m/s) fed to the model; p̂ unchanged.")
    p.add_argument("--gripper-state-override", choices=["none", "open", "closed"], default="none",
                   help="Replace the gripper slot of the state the model reads.")
    # Wrist depth ≈ 1.25 × (hand − object centre height) + 7.8 cm in the demos
    # (σ 0.7 cm); the expert closes at ~8.4 cm. 9.0 cm ≈ hand ≤ 1 cm above centre.
    p.add_argument("--close-gate", choices=["on", "off"], default="off",
                   help="Hold the policy's first close until wrist depth and tracked XY say "
                   "the hand is in place (times out).")
    p.add_argument("--close-gate-depth-m", type=float, default=0.090)
    p.add_argument("--close-gate-xy-m", type=float, default=0.012)
    p.add_argument("--close-gate-max-wait", type=int, default=8, help="frames (25 Hz)")
    # Stage 1: grasp-capture probability P_s (control/capture.py, params from Stage 0).
    p.add_argument("--ps-close", choices=["off", "observe", "time", "veto", "dist"], default="off",
                   help="observe = log P_s only; time = also close at the P_s peak (first close "
                   "only); veto = time + hold a policy close while P_s < --ps-min (times out); "
                   "dist = control rule: close when hand-object distance <= --dist-close-m and "
                   "not shrinking (P_s still logged).")
    # Youden-optimal distance on the Stage 0 tangerine closes (TPR 0.90, FPR 0.085).
    p.add_argument("--dist-close-m", type=float, default=0.0256)
    p.add_argument("--ps-min", type=float, default=0.5)
    p.add_argument("--ps-max-wait", type=int, default=8, help="veto: frames (25 Hz)")
    p.add_argument("--ps-source", choices=["truth", "filter"], default="truth",
                   help="object state for P_s: sim truth, or the filter estimate (filter arm)")
    p.add_argument("--torch-deterministic", action="store_true",
                   help="torch.use_deterministic_algorithms + cuDNN deterministic (slower).")
    # Tracking runtime (control/track_runtime.py; filter arm only). Defaults = today's
    # HSV + CVKalman path, bit-for-bit (the runtime only reads and logs).
    p.add_argument("--filter-warmup-frames", type=int, default=None,
                   help="Filter frames before the first plan (object slides, robot waits). Default: "
                   "2 (today) for --track-mode kalman, min_frames-1 = 9 for cv / handoff (the CV fit is "
                   "invalid below 10 points). Set the same value on every arm of an ablation.")
    p.add_argument("--track-mode", choices=["kalman", "cv", "handoff"], default="kalman",
                   help="kalman = StaticCamEstimator's CVKalman state (today); cv = weighted CV fit over "
                   "the static camera's points (baseline); handoff = that CV fit frozen when the wrist "
                   "takes over (or the hand gates static), wrist = alignment + close verdict only, never "
                   "merged (needs --wrist-track on; control/track_runtime.py)")
    p.add_argument("--wrist-track", choices=["on", "off"], default="off",
                   help="handoff only: track the object in the wrist camera (WristHandoff)")
    p.add_argument("--wrist-tracker", choices=["blob", "numpy", "learned"], default="blob",
                   help="wrist tracker: blob = perception.track.BlobTracker (cv2), numpy = hue window, "
                   "learned = perception.fast_head.LearnedTracker (needs --fast-head-ckpt; own wrist template)")
    p.add_argument("--static-tracker", choices=["hsv", "learned"], default="hsv",
                   help="cv / handoff: static point source. hsv = estimator HSV lift (today); learned = "
                   "LearnedTracker seeded from the snapped pointing box, lifted on the estimator plane_z, "
                   "HSV lift as the per-frame fallback (logged trk_static_src)")
    p.add_argument("--fast-head-ckpt", default=None,
                   help="m1_fast_head siam.pt for --static-tracker / --wrist-tracker learned")
    p.add_argument("--repoint-after", type=int, default=15,
                   help="learned static: re-call the pointing head after this many consecutive misses "
                   "while the hand is not over the object")
    p.add_argument("--require-valid-to-close", choices=["on", "off"], default="off",
                   help="kalman / cv: hold the policy's first close while the track is invalid (max "
                   "--close-gate-max-wait frames). handoff always holds it on the wrist verdict")
    p.add_argument("--track-noise", default=None,
                   help="json/yaml with static/wrist/fit/handoff noise overrides (TrackConfig.load_noise)")
    # Gate overrides (applied on top of --track-noise; default None = keep the file / code default).
    p.add_argument("--wrist-gate-r-k", type=float, default=None,
                   help="HandoffParams.gate_r_k: wrist pixel gate = max(min, k·r_px) + σ term (code default 0.5)")
    p.add_argument("--wrist-min-conf", type=float, default=None,
                   help="HandoffParams.min_conf: drop wrist points with score × visibility below this (default 0.3)")
    p.add_argument("--fit-min-frames", type=int, default=None,
                   help="CVFit.min_frames (CV fit valid from this many points; default 10)")
    p.add_argument("--align-tol-m", type=float, default=0.020,
                   help="handoff: close verdict when |wrist object − TCP| predicted gripper-close-time "
                   "ahead is within this (m; DESIGN_V3 w = 10 mm)")
    p.add_argument("--align-max-m", type=float, default=0.030,
                   help="handoff: max |wrist anchor − frozen static forecast| (m); beyond = clipped, no verdict")
    # Run robustness.
    p.add_argument("--max-consecutive-crashes", type=int, default=5,
                   help="abort the run after this many crashed episodes in a row (0 = never)")
    p.add_argument("--resume", action="store_true",
                   help="keep metrics.jsonl and skip (speed, seed) episodes already recorded in it")
    return p


def resolve_warmup_frames(args, track_cfg=None) -> int | None:
    """--filter-warmup-frames, else None (= FILTER_WARMUP_BEFORE) for kalman and
    CVFit min_frames − 1 for cv / handoff, so the first plan sees a valid CV fit.
    min_frames honours an override (``track_cfg.fit_kwargs`` from --track-noise /
    --fit-min-frames) before the code default."""
    n = getattr(args, "filter_warmup_frames", None)
    if n is not None:
        if int(n) < 0:
            raise SystemExit("--filter-warmup-frames must be >= 0")
        return int(n)
    if getattr(args, "track_mode", "kalman") in ("cv", "handoff"):
        mf = (getattr(track_cfg, "fit_kwargs", None) or {}).get("min_frames")
        if mf is None:
            mf = getattr(args, "fit_min_frames", None)
        if mf is None:
            from perception.cv_fit import CVFit

            mf = CVFit().min_frames
        return int(mf) - 1
    return None


def track_config_from_args(args):
    """TrackConfig from the CLI (validated; --track-noise applied)."""
    from control.track_runtime import TrackConfig

    cfg = TrackConfig(
        mode=str(getattr(args, "track_mode", "kalman")),
        wrist=getattr(args, "wrist_track", "off") == "on",
        wrist_tracker=str(getattr(args, "wrist_tracker", "blob")),
        require_valid_to_close=getattr(args, "require_valid_to_close", "off") == "on",
        static_tracker=str(getattr(args, "static_tracker", "hsv")),
        fast_head_ckpt=getattr(args, "fast_head_ckpt", None),
        repoint_after=int(getattr(args, "repoint_after", 15)),
        align_tol_m=float(getattr(args, "align_tol_m", 0.020)),
        align_max_m=float(getattr(args, "align_max_m", 0.030)),
    )
    cfg.load_noise(getattr(args, "track_noise", None))
    cfg.override(
        handoff={"gate_r_k": getattr(args, "wrist_gate_r_k", None), "min_conf": getattr(args, "wrist_min_conf", None)},
        fit={"min_frames": getattr(args, "fit_min_frames", None)},
    )
    cfg.validate()
    return cfg


def seed_episode(seed: int) -> None:
    """Seed python, numpy and torch (CPU + every GPU) from the episode seed."""
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def gripper_close_time(cfg: dict) -> tuple[float, str]:
    """One gripper close time for the whole stack: robot.gripper_close_time_s.

    Missing key: fall back to ReflexClose's default and say so in the log."""
    val = (cfg.get("robot") or {}).get("gripper_close_time_s")
    if val is not None:
        return float(val), "robot.gripper_close_time_s"
    from control.reflex import ReflexClose

    default = float(inspect.signature(ReflexClose).parameters["close_time"].default)
    logging.warning("robot.gripper_close_time_s missing in sim config; using ReflexClose default %.3f s",
                    default)
    return default, "control.reflex default"


def _setup_logging(output_dir: Path, *, debug: bool = False) -> None:
    """Send logs to the screen and to <output_dir>/eval_policy.log. Called once in main()."""
    output_dir.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter("[%(levelname)s] %(asctime)s %(message)s")
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    for h in (
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(output_dir / "eval_policy.log", mode="a"),
    ):
        h.setLevel(level)
        h.setFormatter(fmt)
        root.addHandler(h)


def _as_chw_float(img: np.ndarray) -> torch.Tensor:
    """HWC uint8/float → CHW float32 in [0,1] for SmolVLA."""
    # Sim images can be CHW or HWC, 3 or 4 channels, 0-255 or 0-1.
    # Make them all look the same as the training images did.
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr) if arr.size else 1) <= 1.5:
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    return t


def _lerobot_device_tag(device: str) -> str:
    """LeRobot config accepts only cuda|mps|cpu (rejects cuda:N)."""
    d = str(device)
    if d.startswith("cuda"):
        return "cuda"
    if d.startswith("mps"):
        return "mps"
    return "cpu"


def load_policy(checkpoint: str,device: str, *, n_action_steps: int | None = None):
    """Load the SmolVLA checkpoint onto the GPU in eval mode. Called once in main()."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    # Training may have written device=cuda:N; rewrite so from_pretrained can parse.
    cfg_path = Path(checkpoint) / "config.json"
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text())
        tag = _lerobot_device_tag(raw.get("device", device))
        if raw.get("device") != tag:
            raw["device"] = tag
            cfg_path.write_text(json.dumps(raw, indent=4) + "\n")

    policy = SmolVLAPolicy.from_pretrained(checkpoint)
    # chunk_size = SmolVLA predicts chunk of future actions in one fwd pass (default 50).
    # n_action_steps = how many of those "action chunks"we execute on robot before calling the net again (replan).
    # @25hz (25 actions/s) n_action_steps=50 means 2s of action execution (50*0.04s/action = 2s).
    # smaller n = the net looks at fresh numbers more often (replans sooner).
    if n_action_steps is not None:
        n = int(n_action_steps)
        if n < 1:
            raise ValueError(f"n_action_steps must be >= 1, got {n}")
        chunk = int(policy.config.chunk_size)
        if n > chunk:
            raise ValueError(f"n_action_steps ({n}) > chunk_size ({chunk})")
        policy.config.n_action_steps = n
        logging.info(
            "eval replan: n_action_steps=%d (%.0f ms @ 25 Hz), chunk_size=%d",
            n,
            1000.0 * n / 25.0,
            chunk,
        )
    from policy.transforms import load_frames

    # How this checkpoint reads p̂ and writes actions (abs / rel / delta).
    policy.foresight_frames = load_frames(checkpoint)
    logging.info("policy frames: %s", policy.foresight_frames)
    policy.to(device)
    policy.eval()
    return policy


def _rgb_frame(img: np.ndarray) -> np.ndarray:
    """Static-camera frame as the tracker expects (RGB, no alpha)."""
    frame = np.ascontiguousarray(img)
    if frame.ndim == 3 and frame.shape[-1] == 4:
        frame = np.ascontiguousarray(frame[..., :3])
    return frame


def _hold_slide(scene) -> None:
    """One sim step with the hand held and the object still sliding.

    Used only by warm_filter, so the filter can watch the object move while
    the robot waits."""
    ee, quat = scene.get_ee_pose()
    scene.set_ee_target(ee, quat, float(scene.get_gripper_open()))
    scene.step(kinematic_object=True, attach_object=False, freeze_object=False)


def _blank_images(imgs: dict, blank: str) -> dict:
    """Same frames with the blanked camera(s) mid-gray (what a blind robot sees)."""
    out = dict(imgs)
    for cam in ("static", "wrist"):
        if blank in (cam, "both"):
            out[f"{cam}_cam"] = np.full_like(np.asarray(imgs[f"{cam}_cam"]), 128)
    return out


def warm_filter(scene, est, *, point_fn=None, table_z: float = 0.0, blank: str = "none",
                log: dict | None = None, runtime=None, n_before: int | None = None) -> int:
    """Show the filter a few frames before the policy plans.

    The filter's first guess has speed 0. Two frames go in before the planning
    frame, so that first chunk is not off by speed × Δ.
    Returns how many frames were fed before that planning frame.

    ``point_fn(images) -> [u, v, half_w, half_h]`` px seeds the tracker (pointing
    head); this path never reads sim object state. ``point_fn=None`` = ORACLE
    baseline: the spawn pose seeds it (``--target-source spawn``).
    ``blank``: frames given to the pointing head and tracker are blanked too.
    Called once per episode, only when --cond-source filter (G2b).
    ``runtime`` (control.track_runtime.TrackRuntime): seeded right after the estimator
    from the same frame + box, then stepped on every warm-up frame (wrist frames
    blanked like the static ones).
    """
    from eval.cond_source import FILTER_WARMUP_BEFORE

    log = {} if log is None else log
    seen_before = 0
    # ``n_before`` (--filter-warmup-frames): frames before the planning frame; default
    # FILTER_WARMUP_BEFORE (today). The CV fit (--track-mode cv / handoff) needs min_frames − 1.
    n_before = FILTER_WARMUP_BEFORE if n_before is None else int(n_before)
    seeded = False
    seed_tries = 0
    max_seed_tries = 3
    # One extra loop turn: the last frame is the planning frame itself.
    for i in range(n_before + 1):
        _hold_slide(scene)
        t_cap = float(scene.last_capture_t0)  # capture clock, not object truth
        imgs = _blank_images(scene.get_images(), blank)
        rgb = _rgb_frame(imgs["static_cam"])
        if i == 0:
            cam = scene.cfg.get("static_camera", {})
            want_h, want_w = int(cam["height"]), int(cam["width"])
            if rgb.shape[0] != want_h or rgb.shape[1] != want_w:
                raise RuntimeError(
                    f"static frame is {rgb.shape[:2]}, static_camera config is {want_h}x{want_w}"
                )
            logging.info("filter warmup static frame %s", tuple(rgb.shape))
        if not seeded and seed_tries < max_seed_tries:
            seed_tries += 1
            log["t_point"] = t_cap
            log["seed_tries"] = seed_tries
            if point_fn is None:
                ok = est.start(rgb, scene.get_object_state().position)  # ORACLE seed
            else:
                from policy.pointing import snap_to_blob

                box = np.asarray(point_fn(imgs), dtype=np.float64).reshape(4)
                log["box_px_raw"] = box.tolist()
                # Token grid is coarse (~11 px off): snap to the nearest object blob (test seed hit 52→61%).
                box = snap_to_blob(rgb, box)
                log["box_px"] = box.tolist()
                ok = est.start_from_box(rgb, box, float(table_z))
            log["start_ok"] = bool(ok)
            log["plane_z"] = float(est.plane_z)
            if not ok:
                logging.warning(
                    "filter did not find the object on warmup frame %d (try %d/%d, seed=%s)",
                    i,
                    seed_tries,
                    max_seed_tries,
                    getattr(scene, "_meta", {}).get("seed"),
                )
            seed_rt = bool(ok)
            if (not ok and seed_tries >= max_seed_tries and runtime is not None and log.get("box_px") is not None
                    and getattr(runtime.cfg, "static_tracker", "hsv") == "learned"):
                # HSV could not lock (e.g. low-saturation egg) but the learned tracker only
                # needs the box + plane_z: seed it anyway if the box gives a table height.
                from perception.estimator import box_centre_z

                try:
                    est.plane_z = box_centre_z(est.camera, np.asarray(log["box_px"]), float(table_z))
                    seed_rt = True
                    log["runtime_seed_without_hsv"] = True
                except ValueError:
                    pass
            if seed_rt:
                seeded = True
                if runtime is not None:
                    _seed_runtime(runtime, est, rgb, log.get("box_px"), log)
        filt = est.step(rgb, t_cap, hand=scene.get_ee_pose())  # proprio TCP: hand-occlusion gate
        if runtime is not None:
            _step_runtime(runtime, scene, est, filt, imgs, t_cap, latched=False, point_fn=point_fn)
        if i < n_before:
            seen_before += 1
    return seen_before


def _seed_runtime(runtime, est, rgb: np.ndarray, box_px, log: dict) -> None:
    """TrackRuntime seed from the static pointing box (spawn seed: the tracker's own box).

    Radius = min(half_w, half_h) · range / fx on the static camera model; no sim truth.
    """
    from control.track_runtime import box_from_estimator, radius_from_box

    box = np.asarray(box_px, dtype=np.float64) if box_px is not None else box_from_estimator(est)
    radius = float("nan")
    if box is not None:
        try:
            radius = radius_from_box(est.camera, box, float(est.plane_z))
        except ValueError:
            pass
    runtime.seed(rgb, box, float(est.plane_z), radius)
    log["track_seed"] = dict(runtime.seed_info, box_source="pointing" if box_px is not None else "tracker")


def _step_runtime(runtime, scene, est, filt_state, imgs_robot: dict, t_cap: float, *, latched: bool,
                  point_fn=None):
    """One TrackRuntime frame: static + wrist RGB the robot sees (already blanked), proprio TCP
    pose, finger gap; TCP velocity = finite difference over capture times (inside the runtime).

    ``point_fn`` (pointing head, filter arm with --target-source pointing): the learned static
    tracker's re-point hook calls it (same frame, + snap_to_blob like the seed) after
    ``--repoint-after`` misses while the hand is not over the object. None = no re-point.
    """
    ee, ee_q = scene.get_ee_pose()
    wrist = imgs_robot.get("wrist_cam")
    static = imgs_robot.get("static_cam")
    static_rgb = None if static is None else _rgb_frame(static)
    repoint_fn = None
    if point_fn is not None and static_rgb is not None and runtime.cfg.static_tracker == "learned":
        def repoint_fn():
            from policy.pointing import snap_to_blob

            box = np.asarray(point_fn(imgs_robot), dtype=np.float64).reshape(4)
            return snap_to_blob(static_rgb, box)
    # handoff verdict height check: nearest depth between the fingertips (wrist depth image).
    finger_depth = None
    if runtime.cfg.mode == "handoff" and "wrist_cam" in getattr(scene, "cameras", {}):
        finger_depth = float(scene.get_wrist_depth_m())
    return runtime.step(
        float(t_cap), static_rgb, None if wrist is None else _rgb_frame(wrist), est, ee, ee_q, None,
        float(scene.get_finger_gap_m()), est_state=filt_state, latched=bool(latched), repoint_fn=repoint_fn,
        wrist_depth_m=finger_depth,
    )


def _vgate_record(t: float, wait: int, trk) -> dict:
    """One valid-to-close decision with the inputs that made it (meta ``track.valid_close_log``).

    Handoff: ``verdict`` names the first failing check (control.track_runtime.VERDICT_CODES) and
    the numbers behind it (alignment error predicted one close time ahead, hit age, finger depth
    vs threshold, anchor clip). Other modes: just ``close_ok`` / ``state_valid``."""
    from control.track_runtime import VERDICT_CODES

    lg = trk.log
    names = {v: k for k, v in VERDICT_CODES.items()}

    def f(k):
        v = lg.get(k)
        return None if v is None or not np.isfinite(v) else round(float(v), 4)

    vc = f("verdict_code")
    return {"t": round(float(t), 4), "wait": int(wait), "close_ok": bool(trk.close_ok),
            "verdict_code": vc, "verdict": None if vc is None else names.get(int(vc), "?"),
            "align_err_lead_mm": f("align_err_lead_mm"), "align_err_mm": f("align_err_mm"),
            "align_hit_age_s": f("align_hit_age_s"), "align_n_hits": f("align_n_hits"),
            "align_corr_mm": f("align_corr_mm"), "align_clipped": f("align_clipped"),
            "finger_depth_m": f("finger_depth_m"), "verdict_depth_thr_m": f("verdict_depth_thr_m"),
            "handoff_state": f("handoff_state"), "wrist_reason_code": f("wrist_reason_code"),
            "frozen": f("frozen"), "state_valid": f("state_valid")}


def _fmt_vgate(rec: dict) -> str:
    keys = ("verdict", "align_err_lead_mm", "align_hit_age_s", "align_n_hits", "finger_depth_m",
            "verdict_depth_thr_m", "align_clipped", "handoff_state", "wrist_reason_code", "state_valid")
    return " ".join(f"{k}={rec.get(k)}" for k in keys if rec.get(k) is not None)


def log_track_summary(track: dict, *, seed=None, speed=None) -> None:
    """One INFO line per episode with the handoff story (freeze → align → verdict → close)."""
    s = (track or {}).get("summary") or {}
    if s.get("mode") != "handoff":
        return
    vlog = track.get("valid_close_log") or []
    last = vlog[-1] if vlog else {}
    logging.info(
        "handoff episode seed=%s v=%s: freeze t=%s (%s, window %s) unfreeze=%s first_hit t=%s align=%d fr "
        "(clipped %d, max corr %s mm) verdict_ok=%d fr first t=%s close-gate=%s/%s wait=%s "
        "static_ignored=%d fit_push_frozen=%d phases=%s verdicts=%s",
        seed, speed, s.get("freeze_t"), s.get("freeze_reason"), s.get("freeze_n_window"), s.get("n_unfreeze"),
        s.get("first_hit_t"), s.get("n_align", 0), s.get("n_align_clipped", 0), s.get("max_align_corr_mm"),
        s.get("n_verdict_ok", 0), s.get("first_verdict_ok_t"), last.get("outcome", "never-asked"),
        last.get("verdict"), last.get("wait"), s.get("n_static_ignored", 0), s.get("n_fit_push_frozen", 0),
        s.get("phase_frames"), s.get("verdict_code_frames"))
    if s.get("n_fit_push_frozen"):
        logging.error("handoff invariant broken: the static fit was stepped %d time(s) while frozen",
                      s["n_fit_push_frozen"])


def instruction_for(meta: dict, instruction_target: str, *, seed: int | None) -> tuple[str, str]:
    """(named object, task text). ``distractor[:i]`` names the i-th still on-table distractor
    with the collect-time composer (policy.features.default_language), same scene."""
    from policy.features import default_language

    target = meta.get("category")
    if instruction_target == "target":
        named = target
    elif instruction_target.split(":")[0] == "distractor":
        i = int(instruction_target.split(":")[1]) if ":" in instruction_target else 0
        dis = [c for c in meta.get("on_table") or [] if c != target]
        if i >= len(dis):
            raise ValueError(f"--instruction-target {instruction_target}: scene has distractors {dis}")
        named = dis[i]
    else:
        raise ValueError(f"--instruction-target must be target or distractor[:i], got {instruction_target!r}")
    return str(named), default_language(named, meta.get("container_category"), seed=seed)


def scene_objects(meta: dict, episode: dict) -> dict[str, np.ndarray]:
    """name → (T, 3) GT centre track (target moves, Mode 2 distractors are pinned). Logs only."""
    T = len(episode["object_pos"])
    objs = {str(meta.get("category")): np.asarray(episode["object_pos"], dtype=np.float64)}
    for c in meta.get("cubes") or []:
        if c.get("on_table") and not c.get("is_target"):
            objs[str(c["category"])] = np.tile(np.asarray(c["pos"], dtype=np.float64), (T, 1))
    if len(objs) == 1 and meta.get("distractor_pos") is not None:  # phase-0 E3 distractor
        objs[str(meta.get("distractor_category"))] = np.tile(np.asarray(meta["distractor_pos"], float), (T, 1))
    return objs


def _nearest(objs: dict, k: int, p: np.ndarray, xy_only: bool = False) -> tuple[str | None, float]:
    sl = slice(0, 2) if xy_only else slice(0, 3)
    d = {n: float(np.linalg.norm(tr[k, sl] - np.asarray(p)[sl])) for n, tr in objs.items()}
    if not d:
        return None, float("nan")
    n = min(d, key=d.get)
    return n, d[n]


def _pointing_diag(scene, meta: dict, est, point_log: dict) -> dict:
    """LOG ONLY (GT, after the seed is chosen; never fed back): which object the seed box is
    nearest / inside, and the plane_z error. Target at the pointing frame = init + v·t (coast)."""
    t = float(point_log.get("t_point", 0.0))
    target = str(meta.get("category"))
    pos = {target: np.asarray(meta.get("init_pos", np.full(3, np.nan)), float)
           + np.asarray(meta.get("init_vel", np.zeros(3)), float) * t}
    for c in meta.get("cubes") or []:
        if c.get("on_table") and not c.get("is_target"):
            pos[str(c["category"])] = np.asarray(c["pos"], float)
    pz, ref = point_log.get("plane_z"), pos.get(str(meta.get("named_object")), pos[target])
    out = {"plane_z_err_m": float(pz - ref[2]) if pz is not None and np.all(np.isfinite(ref)) else None}
    box = point_log.get("box_px")
    if box is None:
        return out
    sizes = getattr(scene, "_mode2_size", {}) or {}
    uv = np.asarray(box[:2], float)
    gt_box = {n: est.camera.project_box(p, sizes[n]) for n, p in pos.items() if n in sizes}
    d_px = {n: float(np.linalg.norm(est.camera.project(p) - uv)) for n, p in pos.items()}
    nearest = min(d_px, key=d_px.get) if d_px else None
    inside = [n for n, b in gt_box.items() if abs(uv[0] - b[0]) <= b[2] and abs(uv[1] - b[1]) <= b[3]]
    out.update(nearest=nearest, nearest_px=d_px.get(nearest), inside=inside,
               named=meta.get("named_object"),
               pick_correct=nearest == meta.get("named_object"),
               centre_err_px=d_px.get(str(meta.get("named_object"))))
    return out


def went_to(episode: dict, meta: dict, radius_m: float = 0.05) -> dict:
    """Which object the hand went for (C7 swap scoring, GT logs only).

    went_to = nearest object to the TCP at the first closed command if within
    ``radius_m`` (the attach radius), else "none". held = the object that was ever
    held (only the target can be: Mode 2 pins distractors every substep).
    """
    objs = scene_objects(meta, episode)
    grip = np.asarray(episode["gripper"], dtype=np.float64)
    closed = np.where(grip < 0.5)[0]
    out = {"went_to": "none", "first_close_frame": None, "nearest_at_close": None,
           "nearest_dist_m": None, "held": None}
    if np.asarray(episode.get("holding", [0])).max() > 0.5:
        out["held"] = str(meta.get("category"))
    if closed.size:
        k = int(closed[0])
        n, d = _nearest(objs, k, np.asarray(episode["ee_pos"])[k])
        out.update(first_close_frame=k, nearest_at_close=n, nearest_dist_m=d,
                   went_to=n if d <= radius_m else "none")
    return out


def tracker_on(episode: dict, meta: dict) -> dict:
    """Nearest object (XY) to the estimator position at the first frame and the first close."""
    objs = scene_objects(meta, episode)
    est = np.asarray(episode.get("est_pos", np.zeros((0, 3))), dtype=np.float64)
    out = {}
    grip = np.asarray(episode["gripper"], dtype=np.float64)
    closed = np.where(grip < 0.5)[0]
    for name, k in (("start", 0), ("close", int(closed[0]) if closed.size else None)):
        if k is None or k >= len(est) or not np.all(np.isfinite(est[k])):
            out[name], out[f"{name}_dist_m"] = None, None
            continue
        out[name], out[f"{name}_dist_m"] = _nearest(objs, k, est[k], xy_only=True)
    return out


def track_episode_meta(runtime, episode: dict, meta: dict) -> dict:
    """Tracking summary for the episode meta / metrics.jsonl (``eval/summarize_tracking.py``).

    ``summary`` = TrackRuntime.episode_summary() (filter arm). ``diag`` = sim-truth scoring
    computed AFTER the episode (control.track_runtime.truth_diagnostics; logs only):
    est_err_at_close_mm, est_err_last10_mm, hand_obj_dist_at_close_mm, wrong_object (tracked
    p̂ nearer a pinned distractor than the target at the first closed command; distractors
    from meta ``cubes`` / phase-0 ``distractor_pos``, None when the scene has none). Adds the
    per-row ``est_err_mm`` (and ``anchor_err_mm`` with a runtime) to ``episode`` in place.
    """
    from control.track_runtime import codes_meta, truth_diagnostics

    out: dict = {}
    if runtime is not None:
        out["summary"] = runtime.episode_summary()
        out.update(codes_meta())  # every per-frame code table: handoff / phase / freeze / verdict / ...
        out["config"] = meta.get("track_config")
    if "est_pos" not in episode or "obj_pos_capture" not in episode or "gripper" not in episode:
        return out
    target = str(meta.get("category"))
    distract = {n: tr[0] for n, tr in scene_objects(meta, episode).items() if n != target}
    anchor = None
    if "trk_anchor_x" in episode:
        anchor = np.c_[episode["trk_anchor_x"], episode["trk_anchor_y"]]
    d = truth_diagnostics(
        np.asarray(episode["est_pos"], dtype=np.float64)[:, :2],
        np.asarray(episode["obj_pos_capture"], dtype=np.float64)[:, :2],
        episode["gripper"], episode["ee_pos"], episode["object_pos"], distract or None, anchor_xy=anchor,
    )
    episode["est_err_mm"] = d.pop("est_err_mm")
    if "anchor_err_mm" in d:
        episode["anchor_err_mm"] = d.pop("anchor_err_mm")
    out["diag"] = d
    return out


def policy_b1(episode: dict, meta: dict) -> tuple[bool, str | None]:
    """eval/b1_success on a policy rollout: stages rebuilt from logs (judge, GT allowed).

    CLOSE = closed command before the hold settles; LIFT starts one gripper close time
    after the first held frame (the expert lifts after its close dwell).
    """
    from eval.b1_success import b1_success
    from sim.state_machine import STAGE_CLOSE, STAGE_LIFT

    grip = np.asarray(episode["gripper"], dtype=np.float64)
    hold = np.asarray(episode.get("holding", np.zeros_like(grip))) > 0.5
    dt = float(meta.get("dt", 1.0 / 30.0))
    stage = np.zeros(len(grip), dtype=np.int64)
    i0 = len(grip)
    if hold.any():
        close_s = float((meta.get("overlays") or {}).get("gripper_close_time_s", 0.0))
        i0 = min(int(np.argmax(hold)) + int(np.ceil(close_s / dt)), len(grip))
    stage[:i0][grip[:i0] < 0.5] = STAGE_CLOSE
    stage[i0:] = STAGE_LIFT
    return b1_success(dict(episode, stage=stage), meta, z_table=float(meta.get("table_z", 0.0)), dt=dt)


def _filter_state_for_frame(est, rgb: np.ndarray, t: float, hand=None):
    """Update the filter on this frame once. Same time ⇒ already warmed.

    The last warmup frame was already fed in warm_filter. If we fed it again
    the filter would see the same time twice, so we just reuse its answer."""
    t = float(t)
    if est.kf.started and abs(float(est.kf.t) - t) <= 1e-8:
        return est.kf.state(est.plane_z)
    return est.step(rgb, t, hand=hand)


# DESIGN_V3 §4.1.7 two-event latch (L: closing → anchor + v̂ frozen; H: hold confirmed).
# One copy, shared with convert/training: policy/relabel.py.
from policy.relabel import HOLD_MAX_DIST_M, HoldLatch  # noqa: E402,F401


def runtime_anchor(state: ObjectState, t_run: float, hold_anchor: np.ndarray | None = None) -> np.ndarray:
    """Anchor a_k for a slot running at ``t_run`` (DESIGN_V3 §4.1.6–7).

    Free: p̂(t) + v̂·(t_run − t) in XY, z = estimate z (object centre, no vz). Held: hold anchor.
    Same rule as the training labels (policy.relabel.anchors_for_chunk), lead in seconds.
    """
    from policy.features import HOLD_NEVER
    from policy.relabel import anchors_for_chunk

    if hold_anchor is not None:
        return np.asarray(hold_anchor, dtype=np.float64).reshape(3).copy()
    lead = max(float(t_run) - float(state.timestamp), 0.0)
    return anchors_for_chunk(state.position, state.velocity, np.full(3, np.nan), HOLD_NEVER,
                             np.array([lead]), dt=1.0)[0]


def policy_state_dim(policy) -> int:
    """observation.state width the checkpoint was trained on (14 = with Δ_est, 13 = legacy)."""
    from policy.features import STATE_DIM

    feat = (getattr(policy.config, "input_features", None) or {}).get("observation.state")
    return int(feat.shape[0]) if feat is not None else STATE_DIM


def resolve_frame_defaults(args, frames: dict) -> None:
    """Forecast checkpoints default --forecast-rel / --velocity-ff on; explicit flags win."""
    on = frames.get("action_frame") == "forecast"
    for key in ("forecast_rel", "velocity_ff"):
        if getattr(args, key, None) is None:
            setattr(args, key, "on" if on else "off")
    logging.info("resolved: action_frame=%s forecast_rel=%s velocity_ff=%s",
                 frames.get("action_frame"), args.forecast_rel, args.velocity_ff)


def build_obs_batch(
    scene,
    *,
    delta: float,
    language: str,
    device: str,
    zero_conditioning: bool,
    cond_source: str = "oracle",
    images: dict | None = None,
    oracle_state=None,
    filter_state=None,
    frames: dict | None = None,
    cond_shift: np.ndarray | None = None,
    sanity: dict | None = None,
    delta_est_slot: float | None = None,
    hold_anchor: np.ndarray | None = None,
    latch_velocity: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """One SmolVLA observation dict + the packs we logged.

    Aux keys: cond, truth, filter, valid.

    Called every sim step from run_episode_policy. "observation.state" is
    [8 proprio | 5 cond | Δ_est] (DESIGN_V3 §4.1.4); legacy 13-D checkpoints get
    no Δ_est slot (``delta_est_slot=None``). cond is what the net sees (truth,
    filter, or zeros); free: p̂ + v̂·Δ_est (XY), p̂z = estimate z, v̂ XY; latched
    (``hold_anchor`` set): (anchor, ``latch_velocity`` — None after H = 0).
    truth is the sim answer, for logs.
    """
    from eval.cond_source import choose_pack
    from policy.convert_h5 import pack_proprio

    imgs = scene.get_images() if images is None else images
    ee_pos, ee_quat = scene.get_ee_pose()
    # Same channel as collect/convert: commanded open∈{0,1}, not raw finger width,
    # i.e. the last command executed before this capture (§4.1.1).
    grip_cmd = float(scene.get_gripper_open())
    sanity = sanity or {}
    grip_seen = {"open": 1.0, "closed": 0.0}.get(sanity.get("gripper_state", "none"), grip_cmd)
    ee_seen = np.asarray(ee_pos, dtype=np.float64)
    if sanity.get("hand_shift") is not None:
        # E1 counterfactual: the model is told its hand is elsewhere (real hand unchanged).
        ee_seen = ee_seen + np.r_[np.asarray(sanity["hand_shift"], dtype=np.float64).reshape(2), 0.0]
    state = pack_proprio(ee_seen, ee_quat, grip_seen)
    obj = scene.get_object_state() if oracle_state is None else oracle_state
    # choose_pack decides the 5 numbers: sim truth (oracle), camera filter,
    # or all zeros (--zero-conditioning). The images and hand state do not change
    # in the zero path; only these numbers are wiped.
    # p̂z = the source's own centre z (filter: estimator plane, vz = 0), never a GT latch.
    # Pack lead = Δ_est (reported), never true Δ.
    pack_delta = sanity.get("_pack_delta")
    if pack_delta is None:
        pack_delta = delta
    aux = choose_pack(
        source=cond_source,
        oracle_state=obj,
        filter_state=filter_state,
        delta=float(pack_delta),
        zero=zero_conditioning,
    )
    if cond_source == "filter":
        # No-GT contract: the filter arm's pack is the estimator's (or zeros), never the truth pack.
        assert aux["cond"] is not aux["truth"] and np.array_equal(aux["cond"], aux["filter"]), \
            "filter arm pack must come from the estimator"
    if hold_anchor is not None and not zero_conditioning:
        v_l = np.zeros(2) if latch_velocity is None else np.asarray(latch_velocity, dtype=np.float64).reshape(2)
        aux["cond"] = np.r_[np.asarray(hold_anchor, dtype=np.float64).reshape(3), v_l]
    if sanity.get("cond_donor") is not None and not zero_conditioning:
        # E1 counterfactual (in-distribution): the pack of a real, different episode
        # at the same speed, replayed frame by frame. The scene, images and hand are unchanged.
        donor = np.asarray(sanity["cond_donor"], dtype=np.float64)
        k = min(int(sanity.get("_step", 0)), len(donor) - 1)
        aux["cond"] = donor[k].copy()
    if cond_shift is not None and not zero_conditioning:
        # Claim test: feed a deliberately wrong p̂ (logged as the cond we fed).
        aux["cond"] = np.asarray(aux["cond"], dtype=np.float64).copy()
        aux["cond"][0:2] += np.asarray(cond_shift, dtype=np.float64).reshape(2)
    if sanity.get("cond_vel") is not None and not zero_conditioning:
        aux["cond"] = np.asarray(aux["cond"], dtype=np.float64).copy()
        # Layout: p̂x,p̂y,p̂z,vx,vy — velocities sit at indices 3:5.
        aux["cond"][3:5] = np.asarray(sanity["cond_vel"], dtype=np.float64).reshape(2)
    from policy.transforms import cond_to_model

    cond_frame = (frames or {}).get("cond_frame", "abs")
    # Zero-out hides the numbers in the model's own frame (all zeros fed).
    model_cond = aux["cond"] if zero_conditioning else cond_to_model(aux["cond"], ee_pos, cond_frame)
    aux["cond_model"] = np.asarray(model_cond, dtype=np.float32)
    # Δ_est is timing, not object info: fed even under --zero-conditioning.
    tail = [] if delta_est_slot is None else [np.float32(delta_est_slot)]
    state = np.concatenate([state, aux["cond_model"], tail], axis=0).astype(np.float32)

    batch = image_task_batch(imgs, language, device, sanity.get("blank_cam", "none"))
    batch["observation.state"] = torch.as_tensor(state, device=device).unsqueeze(0)
    return batch, aux


def image_task_batch(imgs: dict, language: str, device: str, blank: str = "none") -> dict:
    """Images + task of one SmolVLA batch (batch dim 1); shared by the policy and pointing head.

    The task text ends with a newline, as in training. Blanked cams are mid-gray."""
    batch = {
        "observation.images.static_cam": _as_chw_float(imgs["static_cam"]).unsqueeze(0).to(device),
        "observation.images.wrist_cam": _as_chw_float(imgs["wrist_cam"]).unsqueeze(0).to(device),
        "task": [language if language.endswith("\n") else language + "\n"],
    }
    for cam in ("static", "wrist"):
        if blank in (cam, "both"):
            key = f"observation.images.{cam}_cam"
            batch[key] = torch.full_like(batch[key], 0.5)  # mid-gray, same shape
    return batch


def action_to_ee(action: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Unpack policy action → (pos3, quat_wxyz4, gripper_open01).

    Net output is 8 numbers: hand x,y,z, hand turn (4), gripper. Gripper above
    0.5 means open, otherwise closed. Called once per sim step."""
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    pos = a[0:3]
    quat = a[3:7]
    # Normalize quat.
    n = np.linalg.norm(quat)
    if n < 1e-8:
        quat = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        quat = quat / n
    grip_open = float(a[7] > 0.5) if a.shape[0] > 7 else 1.0
    return pos, quat, grip_open



def _donor_files(donor_dir: str | None, speed: float) -> list[tuple[int, Path]]:
    """Logged eval episodes at this speed: [(seed, h5)], sorted by seed."""
    if not donor_dir:
        return []
    import re as _re

    out = []
    for h5 in Path(donor_dir).glob(f"eval_model_v{speed:.2f}_s*_cond.h5"):
        m = _re.search(r"_s(\d+)_cond\.h5$", h5.name)
        if m:
            out.append((int(m.group(1)), h5))
    return sorted(out)


def _donor_seed(donor_dir: str | None, speed: float, seed: int) -> int | None:
    """E1 donor = the next logged seed after this one (wraps); never the episode itself."""
    files = [s for s, _ in _donor_files(donor_dir, speed) if s != seed]
    if not files:
        return None
    later = [s for s in files if s > seed]
    return later[0] if later else files[0]


def _donor_cond(donor_dir: str | None, speed: float, seed: int):
    ds = _donor_seed(donor_dir, speed, seed)
    if ds is None:
        if donor_dir:
            raise FileNotFoundError(f"no donor episode at speed {speed:.2f} in {donor_dir}")
        return None
    import h5py

    h5 = dict(_donor_files(donor_dir, speed))[ds]
    with h5py.File(h5, "r") as f:
        return np.asarray(f["conditioning"][:], dtype=np.float64)


def run_episode_policy(
    scene,
    policy,
    *,
    seed: int,
    speed: float,
    delta: float,
    device: str,
    zero_conditioning: bool,
    n_steps: int,
    save_images: bool = False,
    cond_source: str = "oracle",
    checkpoint: str = "",
    n_action_steps: int | None = None,
    no_attach: bool = False,
    force_place: bool = False,
    reflex_on: bool = False,
    action_buffer_on: bool = False,
    inject_latency_s: float = 0.0,
    close_time: tuple[float, str] | None = None,
    cond_shift: np.ndarray | None = None,
    close_gate: dict | None = None,
    sanity: dict | None = None,
    ps_close: dict | None = None,
    velocity_ff: bool = False,
    target_source: str = "pointing",
    pointing_head=None,
    instruction_target: str = "target",
    replay: dict | None = None,
    track_cfg=None,
    filter_warmup_frames: int | None = None,
    valid_close_max_wait: int = 8,
) -> tuple[dict, dict]:
    """Closed-loop policy rollout. Logs the same arrays as expert collect.

    Filter arm: ``target_source`` pointing = the pointing head's box seeds the tracker
    (no sim truth); spawn = ORACLE seed. ``replay`` = a Mode 2 collect json (exact scene).

    Called once per trial by eval_speed_bin. Returns (episode arrays, meta).
    The policy supplies an action every step (often from its queued chunk).
    This function only adds the
    "glue" rules around it (see the attach comments in the loop).
    """
    # Zero-out is an oracle-only check. Mixing it with the filter would mean
    # nothing, so stop early.
    if zero_conditioning and cond_source == "filter":
        raise ValueError("Pass only one of --zero-conditioning / --cond-source filter")

    if replay is not None:
        scene._mode2_force_target = str(replay["category"])  # collect used --force-target
    # Same seed + same speed = same start. That makes runs repeatable.
    meta = scene.reset_episode(seed=seed, speed=speed)
    if replay is not None:
        err = float(np.max(np.abs(np.asarray(meta["init_pos"]) - np.asarray(replay["init_pos"]))))
        if err > 1e-4 or list(meta.get("on_table") or []) != list(replay.get("on_table") or []):
            raise RuntimeError(f"replay mismatch seed={seed}: init_pos err {err:.2e} m, "
                               f"on_table {meta.get('on_table')} vs {replay.get('on_table')}")
        meta["replay_json"] = replay.get("_path")
    # Same seed = same policy noise too (SmolVLA samples noise every replan).
    seed_episode(seed)
    meta["policy_seed"] = int(seed)
    sanity = dict(sanity or {})
    lang_seed = int(seed) if replay is not None else None  # replay: collect wording (seed=episode seed)
    _, language = instruction_for(meta, "target", seed=lang_seed)
    meta["language_scene"] = language
    if replay is not None and language != replay.get("language"):
        logging.warning("replay language differs from collect: %r vs %r", language, replay.get("language"))
    named, swapped = instruction_for(meta, instruction_target, seed=lang_seed)
    meta["instruction_target"], meta["named_object"] = instruction_target, named
    if instruction_target != "target":
        if sanity.get("language"):
            raise ValueError("--language and --instruction-target distractor do not mix")
        language = swapped
    if sanity.get("language"):
        language = str(sanity["language"])  # sanity check: model reads this text instead
    meta["language"] = language
    meta["sanity"] = {k: v for k, v in sanity.items() if k != "cond_donor"}  # donor array stays out of the json
    meta["no_attach"] = bool(no_attach)
    meta["force_place"] = bool(force_place)
    meta["cond_source"] = cond_source
    frames = dict(getattr(policy, "foresight_frames", None) or {"cond_frame": "abs", "action_frame": "abs"})
    meta["frames"] = frames
    meta["cond_shift_m"] = None if cond_shift is None else [float(v) for v in cond_shift]
    meta["checkpoint"] = checkpoint
    meta["n_action_steps"] = None if n_action_steps is None else int(n_action_steps)
    meta["delta"] = float(delta)
    # Real PhysX grasp (attach frees the object).
    meta["grasp_mode"] = "physics"
    # --force-place is a weld-era debug helper; physics grasps skip it.
    if force_place:
        logging.warning("physics grasp: ignoring --force-place (no weld to script-place)")
        force_place = False
        meta["force_place"] = False

    # ----- Phase 3 overlays (explicit flags only; config use_reflex is for collect) -----
    from collections import deque

    from control import ActionBuffer, ReflexClose

    dt = float(scene.dt)
    lat_steps = int(round(float(inject_latency_s) / dt))
    if abs(lat_steps * dt - float(inject_latency_s)) > 1e-6:
        logging.warning("inject latency %.3f s rounded to %d steps (%.3f s)",
                        inject_latency_s, lat_steps, lat_steps * dt)
    if close_time is None:
        close_time = gripper_close_time(scene.cfg)
    reflex = None
    if reflex_on:
        reflex = ReflexClose(close_time=float(close_time[0]), radius=0.10, vmax=0.5)
        reflex.reset()
    action_buf = ActionBuffer(max_age=0.20) if action_buffer_on else None
    # Physics-rate reflex when the scene offers a per-substep hook.
    substep_ok = "substep_cb" in inspect.signature(scene.step).parameters
    meta["overlays"] = {
        "reflex": bool(reflex_on),
        "reflex_rate": (None if reflex is None else ("substep" if substep_ok else "control_step")),
        "action_buffer": bool(action_buffer_on),
        "inject_latency_s": float(inject_latency_s),
        "latency_steps": lat_steps,
        "gripper_close_time_s": float(close_time[0]),
        "gripper_close_time_source": close_time[1],
    }
    meta["reflex"] = bool(reflex_on)
    meta["action_buffer"] = bool(action_buffer_on)
    reflex_close_t = None  # sim time the reflex first forced a close
    reflex_owns_grip = False  # reflex closed; policy has not asked to close yet
    reflex_engaged = False  # the current reflex close was already handled
    reflex_close_t_list: list = []  # earlier reflex closes that slipped
    n_hold_steps = 0  # buffer on: steps with no due action (held the last one)
    # Close gate state: first close only (a later re-close is the policy's own).
    gate_done, gate_wait, gate_hold, gate_log = False, 0, None, []
    # --require-valid-to-close: first close only, like the close gate.
    vgate_done, vgate_wait, vgate_hold, vgate_log = False, 0, None, []
    close_dwell_n = int(np.ceil(float(close_time[0]) / float(dt))) + 2
    close_dwell_ticks = 0
    # P_s close rule state (Stage 1). First close only; after a rule close the
    # fingers stay shut until the policy asks to close itself.
    ps_rule = None
    if ps_close is not None:
        from control.capture import CaptureRule, collider_dims

        approx = False
        try:
            r_obj, hc_obj = collider_dims(str(meta.get("usd")))
        except Exception as ex:  # e.g. held-out meshes without a capsule collider
            # Fallback: a sphere from the visual box (P_s is then approximate; logged as such).
            size = np.asarray(getattr(scene, "_object_size", [0.07, 0.07, 0.07]), dtype=np.float64)
            r_obj, hc_obj, approx = 0.5 * float(max(size[0], size[1])), 0.0, True
            logging.warning("P_s geometry fallback (%s): sphere r=%.3f m", ex, r_obj)
        open_half = float(scene.cfg.get("robot", {}).get("gripper_open", 0.04))
        ps_rule = CaptureRule(r_obj, hc_obj, p_min=float(ps_close["p_min"]), open_half=open_half)
        meta["ps_geometry"] = {"radius_m": r_obj, "half_straight_m": hc_obj, "open_half_m": open_half,
                               "approx_sphere": approx}
    ps_done, ps_wait, ps_hold, ps_owns_grip, ps_prev, ps_log = False, 0, None, False, None, []

    # Only the filter arm (G2b) needs a camera tracker + Kalman filter.
    est = None
    runtime = None  # control.track_runtime.TrackRuntime (filter arm)
    point_fn = None  # pointing head (filter arm, --target-source pointing); seed + learned re-point
    blank = str(sanity.get("blank_cam", "none") or "none")
    # Whole robot blind unless --blank-cam-policy-only: tracker + pointing get gray frames too.
    robot_blank = "none" if sanity.get("blank_cam_policy_only") else blank
    meta["robot_blank_cam"] = robot_blank
    meta["target_source"] = target_source if cond_source == "filter" else None
    if cond_source == "filter" and ps_close is not None and ps_close.get("source") == "truth":
        raise ValueError("filter arm: --ps-source truth would feed sim truth to the gripper; use filter")
    if cond_source == "filter":
        from perception.estimator import StaticCamEstimator

        est = StaticCamEstimator.from_cfg(scene.cfg)
        point_fn = None
        if target_source == "pointing":
            if pointing_head is None:
                raise ValueError("--target-source pointing needs --pointing-head")
            from policy.pointing import predict_box

            n_state = policy_state_dim(policy)

            def point_fn(imgs):
                # Same instruction + blanking as the policy; state token is masked from image/lang rows.
                b = image_task_batch(imgs, language, device, robot_blank)
                b["observation.state"] = torch.zeros((1, n_state), device=device)
                dev_type = torch.device(device).type
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=dev_type == "cuda"):
                    return predict_box(policy, pointing_head, b)[0].float().cpu().numpy()
        elif target_source != "spawn":
            raise ValueError(f"target_source must be pointing or spawn, got {target_source!r}")
        point_log: dict = {}
        table_z = float(meta.get("table_z", getattr(scene, "_table_z", 0.0)))  # calibrated constant
        # Tracking runtime (control/track_runtime.py). Kalman mode (default) only reads + logs.
        from control.track_runtime import TrackConfig, TrackRuntime

        track_cfg = track_cfg if track_cfg is not None else TrackConfig()
        runtime = TrackRuntime(track_cfg, mount=getattr(scene, "wrist_mount", None) if track_cfg.wrist else None,
                               device=device)
        meta["track_config"] = track_cfg.to_meta()
        meta["filter_warmup_frames"] = warm_filter(scene, est, point_fn=point_fn, table_z=table_z,
                                                   blank=robot_blank, log=point_log, runtime=runtime,
                                                   n_before=filter_warmup_frames)
        meta["pointing"] = dict(point_log, **_pointing_diag(scene, meta, est, point_log))
        logging.info("target seed (%s): %s", target_source, meta["pointing"])

    # One list per thing we record, one entry per sim step. Same names as the
    # expert collect files so the same tools can read both.
    # "holding" is the 0/1 glue flag. Failure labels are built from it.
    log: dict[str, list] = {
        "holding": [],
        "object_pos": [],
        "object_vel": [],
        "ee_pos": [],
        "ee_quat": [],
        "proprio": [],
        "action_pos": [],
        "action_quat": [],
        "gripper": [],
        "oracle_state": [],
        "conditioning": [],
        "truth_pack": [],
        "filter_pack": [],
        "filter_valid": [],
        "filter_redetect_counts": [],
        "timestamp": [],
        "container_pos": [],
        "policy_replan": [],
        "finger_gap": [],
        "p_s": [],
    }
    if save_images:
        log["static_cam_rgb"] = []
        log["wrist_cam_rgb"] = []
    # Clear the old action queue from the last trial.
    policy.reset()
    # Our own plan queue (replaces LeRobot's ACTION queue so we can delay and
    # re-time chunks). With no overlays it plays exactly like select_action.
    n_exec = int(policy.config.n_action_steps)
    if action_buf is not None and int(policy.config.chunk_size) < lat_steps + n_exec:
        logging.warning(
            "action buffer: chunk_size %d < latency %d + replan %d steps; the buffer runs dry "
            "between plans, so the policy replans more often (or holds if latency >= chunk)",
            int(policy.config.chunk_size), lat_steps, n_exec)
    # Per-frame re-anchor (--forecast-rel on; default on for forecast checkpoints).
    # Forecast checkpoint with --forecast-rel off: anchors fixed at plan time (no re-anchor).
    anchor_rel = bool(sanity.get("forecast_rel"))
    forecast_ckpt = frames.get("action_frame") == "forecast"
    anchor_coast_to_hold = bool(frames.get("anchor_coast_to_hold", False))
    meta["anchor_at_run"] = anchor_rel
    # 14-D state = [8 proprio | 5 cond | Δ_est]; legacy 13-D checkpoints have no Δ_est slot.
    from policy.features import STATE_DIM

    state_dim = policy_state_dim(policy)
    if state_dim not in (STATE_DIM, STATE_DIM - 1):
        raise ValueError(f"checkpoint observation.state is {state_dim}-D, want {STATE_DIM} (or legacy 13)")
    with_delta_slot = state_dim == STATE_DIM
    meta["state_dim"] = state_dim
    hold = HoldLatch(float(close_time[0]))
    last_est = None  # newest object estimate the policy path may use (never sim truth in the filter arm)
    n_est_invalid = 0  # frames with no / stale estimate
    meta["velocity_ff"] = bool(velocity_ff)
    log["v_ff"] = []
    log["delta_est"], log["hold_latched"], log["hold_confirmed"], log["est_valid"] = [], [], [], []
    log["est_pos"] = []  # estimator position (NaN = none yet): which object the tracker is on
    # Diagnostics only (sim truth / reconstructed poses, never fed to the robot):
    # target centre at the capture the estimate is for, wrist pose and target wrist box.
    log["obj_pos_capture"], log["close_held_invalid"] = [], []
    log["wrist_cam_pos_w"], log["wrist_cam_quat_wxyz"] = [], []
    log["point_box_wrist"], log["point_wrist_valid"] = [], []
    diag_mount = getattr(scene, "wrist_mount", None)
    _size = getattr(scene, "_object_size", None)
    diag_size = np.full(3, np.nan) if _size is None else np.asarray(_size, dtype=np.float64).reshape(3)
    meta["object_size_m"] = [float(x) for x in diag_size]  # target box size (diagnostics only)
    log["d_k"], log["anchor"] = [], []  # anchored slots only (NaN on held slots)
    plan: deque = deque()  # buffer off: actions in play order
    steps_since_plan = n_exec  # buffer on: replan on the first step, then every n_exec steps
    obs_hist: deque = deque(maxlen=lat_steps + 1)  # oldest = obs L seconds ago
    noise_gen = torch.Generator(device=device).manual_seed(int(seed))
    noise_shape = (1, int(policy.config.chunk_size), int(policy.config.max_action_dim))
    last_act = None
    # --- glue state (all reset each episode) ---
    attached = False  # grasp latch: object freed to PhysX in the closed hand ("glued")
    gripping = False  # --no-attach: fingers closed near object (physics hold)
    placed = False  # opened after a hold (release/place done)
    lift_frames = 0  # steps spent holding the object above 12 cm
    close_dwell = 0  # frames closed+near before attach (smooth pick)
    fp_stage = _FP_IDLE  # --force-place step (debug only)
    fp_timer = 0
    # Fixed spots for the debug place script (bowl drop point, carry height, home).
    # Unused unless --force-place.
    drop_pos = np.asarray(scene.get_drop_target(), dtype=np.float64).reshape(3)
    carry_pose = np.asarray(scene.get_carry_pose(), dtype=np.float64).reshape(-1)
    place_xy = carry_pose[:2].copy()
    retract_z = float(max(carry_pose[2], drop_pos[2] + 0.08))
    carry_xyz = np.array([place_xy[0], place_xy[1], retract_z], dtype=np.float64)
    init_pose = np.asarray(scene.cfg["robot"]["init_pose"], dtype=np.float64).reshape(7)
    home_xyz, down_quat = init_pose[:3].copy(), init_pose[3:].copy()

    claim_delay = None
    if bool(sanity.get("claim_timing")):
        from control import DelayInjection

        claim_delay = DelayInjection.from_cfg(scene.cfg, seed=int(seed))
        claim_delay.set_eval_delta(float(sanity.get("claim_eval_delta_s", 0.0)))
    elif with_delta_slot:
        logging.warning("14-D checkpoint without --claim-timing: Δ_est slot = look-ahead %.3f s "
                        "(training drew 0–0.2 s)", float(delta))
    # Arm targets actually sent (time, 8-D). Proprio rolls forward from these
    # when the checkpoint was trained with label_shift (foresight_policy.json).
    label_shift = bool(frames.get("label_shift", False))
    if label_shift and claim_delay is None:
        # Without claim timing Δ_est would fall back to the yaml look-ahead while no
        # delay is applied, so the roll-forward would use the wrong Δ.
        raise ValueError("label_shift checkpoint: run eval with --claim-timing on")
    sent_t: list[float] = []
    sent_a: list[np.ndarray] = []
    ee0, q0 = scene.get_ee_pose()
    sent_t.append(float(getattr(scene, "last_capture_t0", 0.0)))
    sent_a.append(
        np.concatenate([ee0, q0, [float(scene.get_gripper_open())]]).astype(np.float64)
    )
    # Seeded noise for --delta-est-jitter (streamer absorbs Δ − Δ_est).
    delta_est_rng = np.random.default_rng(int(seed) ^ 0xDE17A)

    # ===== MAIN EPISODE LOOP =====
    # One turn = one sim step:
    #   1. read cameras + object at capture time t_c
    #   2. build the 5-number pack with Δ_est (reported), never true Δ
    #   3. on replan: roll proprio from sent targets to t_c + Δ_est; ask the net
    #   4. apply glue rules
    #   5. step the sim; log the target we actually sent
    #   6. log everything
    for t in range(n_steps):
        sanity["_step"] = t
        # Capture time for this frame's images / object / pack (one t_c).
        t_c = float(
            getattr(scene, "last_capture_t0", scene.get_object_state().timestamp)
        )
        delta_est = float(delta)
        delta_applied = float(delta)
        if claim_delay is not None:
            samp = claim_delay.sample(t_c, mode="eval")
            # Pack / proprio roll use Δ_est (reported). Motions use applied.
            delta_est = float(samp.reported_delta_s)
            delta_applied = float(samp.applied_delta_s)
        # Task 16: optional bias/jitter so Δ_est ≠ applied and the streamer works.
        bias = float(sanity.get("delta_est_bias", 0.0) or 0.0)
        jit = float(sanity.get("delta_est_jitter", 0.0) or 0.0)
        if bias != 0.0 or jit > 0.0:
            noise = float(delta_est_rng.normal(0.0, jit)) if jit > 0.0 else 0.0
            delta_est = max(0.0, float(delta_est) + bias + noise)
        if claim_delay is not None or bias != 0.0 or jit > 0.0:
            sanity["_pack_delta"] = delta_est
        else:
            sanity["_pack_delta"] = None
        # Empty plan means the net runs this step.
        if action_buf is not None:
            # Buffer holds the whole chunk; keep the usual cadence (every n_exec steps).
            will_replan = len(action_buf) == 0 or steps_since_plan >= n_exec
        else:
            will_replan = len(plan) == 0
        steps_since_plan = 1 if will_replan else steps_since_plan + 1
        imgs = scene.get_images()
        oracle_now = scene.get_object_state()
        # TCP pose at this capture (pre-step): the pose the runtime projects the wrist with,
        # so the wrist diagnostics labels below use it too (label_timing = "capture").
        ee_cap, ee_q_cap = (np.asarray(x, dtype=np.float64).copy() for x in scene.get_ee_pose())
        # Filter arm: feed this frame to the camera filter so it can give us
        # its guess. Oracle and zero arms skip this (filt_state stays None).
        filt_state = None
        trk = None  # TrackOut of this frame (filter arm)
        t_perc0 = time.perf_counter()
        time_policy_ms = float("nan")
        if est is not None:
            # shortcut: HSV+Kalman estimator; the learned fast tracker (TASKS 13) plugs in here,
            # returning the same ObjectState (position, velocity, covariance, timestamp, valid).
            imgs_robot = _blank_images(imgs, robot_blank)
            filt_state = _filter_state_for_frame(
                est,
                _rgb_frame(imgs_robot["static_cam"]),
                t_c,  # capture clock (same value as the sim stamp), not object truth
                hand=scene.get_ee_pose(),  # robot proprio (TCP pos, quat wxyz), never object truth
            )
            # Tracking runtime: kalman mode hands filt_state back untouched (not substituted here);
            # cv mode returns the static CV fit; handoff returns the static fit until the freeze, then
            # the frozen forecast with XY replaced by the wrist anchor while the wrist aligns.
            trk = _step_runtime(runtime, scene, est, filt_state, imgs_robot, t_c, latched=hold.latched,
                                point_fn=point_fn)
            if runtime.cfg.mode != "kalman":
                filt_state = trk.state
        time_perception_ms = (time.perf_counter() - t_perc0) * 1e3
        # Policy-path estimate: filter arm never falls back to sim truth (oracle arm = explicit G1 truth).
        est_now = filt_state if est is not None else oracle_now
        if est_now is None or not bool(est_now.valid):
            n_est_invalid += 1
        if est_now is not None:
            last_est = est_now
        # Re-anchor / latch source: the tracked p̂, or (handoff) the wrist alignment anchor when
        # it is active (replaces p̂ XY, never added on top; z and v̂ stay the tracked ones).
        anchor_src = last_est
        if trk is not None and trk.align_active and last_est is not None:
            anchor_src = ObjectState(np.r_[trk.anchor_xy, last_est.position[2]], last_est.velocity.copy(),
                                     last_est.covariance, last_est.timestamp, last_est.valid)
        # Latch / hold events at capture (§4.1.7), from the tracked object only.
        fg_hold = float(scene.get_finger_gap_m()) if float(scene.get_gripper_open()) < 0.5 else None
        hold.update(t_c, None if anchor_src is None else runtime_anchor(anchor_src, t_c),
                    None if last_est is None else last_est.velocity, scene.get_ee_pose()[0],
                    finger_gap_m=fg_hold)
        batch, aux = build_obs_batch(
            scene,
            delta=delta,
            language=language,
            device=device,
            zero_conditioning=zero_conditioning,
            cond_source=cond_source,
            images=imgs,
            oracle_state=oracle_now,
            filter_state=filt_state,
            frames=frames,
            cond_shift=cond_shift,
            sanity=sanity,
            delta_est_slot=float(sanity["_pack_delta"] if sanity["_pack_delta"] is not None else delta)
            if with_delta_slot else None,
            hold_anchor=hold.anchor,
            latch_velocity=None if hold.held else hold.v_latch,
        )
        aux["est"], aux["hold_anchor"] = last_est, hold.anchor  # plan-time anchors (re-anchor off)
        aux["step_hold_anchor"] = (
            (hold.hold_H_anchor if hold.held else None) if anchor_coast_to_hold else hold.anchor
        )
        # Latency: the policy plans from the observation lat_steps ago
        # (clamped to the first frame at episode start). L=0: this frame.
        # Keep t_c / Δ_est / applied with the batch so a delayed plan still
        # uses the capture that produced those images + pack.
        obs_hist.append((batch, aux, t_c, delta_est, delta_applied))
        batch_used, aux_used, t_obs, d_est, d_applied = obs_hist[0]
        # cond = the 4 numbers the net sees (zeros in --zero-conditioning).
        cond = aux_used["cond"]
        now_k = t * dt  # step clock for the buffer (the plan's obs is lat_steps older)
        if will_replan:
            # Roll when the checkpoint used label_shift (not the --claim-timing flag).
            # Δ_est < h/2 → keep measured state (matches training shift=0).
            if label_shift and float(d_est) >= 0.5 * float(dt):
                from control import overwrite_batch_proprio, roll_proprio_from_targets
                from policy.transforms import cond_to_model

                fallback = batch_used["observation.state"][0, :8].detach().cpu().numpy()
                rolled = roll_proprio_from_targets(
                    sent_t, sent_a, float(t_obs) + float(d_est), fallback=fallback
                )
                overwrite_batch_proprio(batch_used, rolled)
                # Rel cond was built with the measured hand; rebuild from rolled XYZ.
                if (
                    frames.get("cond_frame") == "rel"
                    and not zero_conditioning
                    and aux_used.get("cond") is not None
                ):
                    model_cond = cond_to_model(
                        aux_used["cond"], rolled[:3], "rel"
                    ).astype(np.float32)
                    st = batch_used["observation.state"].clone()
                    st[0, 8 : 8 + model_cond.shape[0]] = torch.as_tensor(
                        model_cond, dtype=st.dtype, device=st.device
                    )
                    batch_used["observation.state"] = st
            # Seeded flow-matching noise (else LeRobot draws torch.normal unseeded).
            noise = torch.randn(noise_shape, generator=noise_gen, device=device)
            from policy.transforms import hand_to_model

            # Model input only (ee_plan below keeps the real hand): hand XY zeroed when trained so;
            # "free" = not latched at this plan's capture (train: capture before L).
            model_batch = {**batch_used, "observation.state": hand_to_model(
                batch_used["observation.state"], frames.get("hand_xy_input", True),
                free=aux_used.get("hold_anchor") is None)}
            t_pol0 = time.perf_counter()
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(model_batch, noise=noise)
            time_policy_ms = (time.perf_counter() - t_pol0) * 1e3
            # Buffer on: keep the whole chunk, so slots past the latency are still there
            # to run until the next replan (else L >= n_exec·dt leaves nothing due).
            n_keep = int(chunk.shape[1]) if action_buf is not None else n_exec
            chunk = chunk[0, :n_keep].detach().cpu().numpy().astype(np.float64)
            # Delta checkpoints predict moves from the hand in the planning obs.
            from policy.transforms import action_from_model

            ee_plan = batch_used["observation.state"][0, 0:3].detach().cpu().numpy()
            # Forecast frame: keep d_k relative; add the object anchor when the slot RUNS
            # (newest state), so token, labels and decode share one reference.
            if not anchor_rel and forecast_ckpt:
                # Re-anchor off: anchors fixed at plan time, slot k at t_obs + Δ_est + k·h (§4.1.6).
                est_obs = aux_used["est"] if aux_used["est"] is not None else last_est
                if est_obs is None:
                    raise RuntimeError("forecast checkpoint: no object estimate to anchor the plan")
                fc = np.stack([runtime_anchor(est_obs, float(t_obs) + float(d_est) + k * dt,
                                              aux_used.get("step_hold_anchor", aux_used["hold_anchor"])) for k in range(chunk.shape[0])])
                chunk = action_from_model(chunk, ee_plan, "forecast", forecasts=fc)
            else:
                chunk_frame = "abs" if anchor_rel else frames.get("action_frame", "abs")
                chunk = action_from_model(chunk, ee_plan, chunk_frame)
            if action_buf is not None:
                # Buffer clock: treat the plan's obs as lat_steps old (can be <0 at
                # episode start) so already-past slots drop. Claim pack/proprio still
                # use the stamped capture t_obs + Δ_est above.
                t_obs_buf = now_k - lat_steps * dt
                # Slot times follow the plan's own Δ_est; the true delay only picks
                # which slot is due now (the buffer absorbs Δ − Δ_est).
                from control import plan_slot0_time

                t_slot0 = plan_slot0_time(t_obs_buf, d_est, anchor_rel or forecast_ckpt)
                action_buf.push_chunk(
                    chunk, t0=t_slot0, dt=dt, now=now_k - 1e-6, obs_t=float(t_obs_buf)
                )
            else:
                plan.extend(chunk)  # play from the first action, however stale
        t_ctrl0 = time.perf_counter()
        if action_buf is not None:
            act_np = action_buf.pop_due(now_k + 1e-6)
            if act_np is None:  # everything was stale: hold the last command
                n_hold_steps += 1
                if last_act is None:
                    ee0, q0 = scene.get_ee_pose()
                    last_act = np.concatenate([ee0, q0, [float(scene.get_gripper_open())]])
                act_np = last_act
        else:
            act_np = plan.popleft()
        now_t = t_c
        # Overlays and v̂ FF read the same estimate as the policy (None = none yet).
        ref_state = last_est
        frozen_anchor = (
            (hold.hold_H_anchor if hold.held else None)
            if anchor_coast_to_hold
            else hold.anchor
        )
        if anchor_rel and act_np is not last_act and (ref_state is not None or frozen_anchor is not None):
            # d_k + anchor for the moment this slot runs: newest estimate (wrist alignment
            # anchor when active), or the hold anchor (at H if anchor_coast_to_hold else at L).
            act_np = np.asarray(act_np, dtype=np.float64).reshape(-1).copy()
            anchor_k = runtime_anchor(anchor_src, now_t, frozen_anchor)
            log["d_k"].append(act_np[0:3].copy())
            log["anchor"].append(anchor_k.copy())
            act_np[0:3] += anchor_k
        elif anchor_rel:
            # Held slot, or no estimate yet: no new d_k, the last sent target stays.
            if act_np is not last_act:
                ee0, q0 = scene.get_ee_pose()
                act_np = last_act if last_act is not None else np.concatenate(
                    [ee0, q0, [float(scene.get_gripper_open())]])
            log["d_k"].append(np.full(3, np.nan))
            log["anchor"].append(np.full(3, np.nan))
        last_act = np.asarray(act_np, dtype=np.float64).reshape(-1)
        pos, quat, grip = action_to_ee(last_act)
        policy_grip_raw = float(grip)  # before close gate / valid-to-close / P_s / reflex

        # ----- GLUE (grasp latch) -----
        # Close near object → free to PhysX in the closed hand.
        # --no-attach: never set attach; finger contact only.
        obj = scene.get_object_state()
        ee, ee_q = scene.get_ee_pose()
        dist = float(np.linalg.norm(ee - obj.position))
        want_close = grip < 0.5

        # ----- CLOSE GATE (Job 3 overlay, eval only) -----
        # The policy picks *when*; the gate checks the hand is really there before
        # the first close: wrist depth (height above the object) and the tracked
        # object XY (filter arm: the filter, never sim truth). While waiting, hold
        # the pre-close target and carry it along with the object. Times out.
        if (close_gate is not None and not gate_done and want_close and ref_state is not None
                and float(scene.get_gripper_open()) > 0.5):
            src = ref_state
            p_now = src.position + src.velocity * max(now_t - float(src.timestamp), 0.0)
            if gate_hold is None:
                gate_hold = (np.asarray(pos, dtype=np.float64).reshape(3).copy(), p_now.copy())
            depth = float(scene.get_wrist_depth_m())
            xy_err = float(np.linalg.norm(ee[:2] - p_now[:2]))
            ready = xy_err <= close_gate["xy_m"] and np.isfinite(depth) and depth <= close_gate["depth_m"]
            if ready or gate_wait >= close_gate["max_wait"]:
                gate_done = True
                gate_log.append({"t": now_t, "wait": gate_wait, "ready": bool(ready),
                                 "depth_m": depth, "xy_err_m": xy_err})
            else:
                gate_wait += 1
                hold_pos, p0 = gate_hold
                pos = hold_pos.copy()
                pos[0:2] += (p_now - p0)[0:2]
                grip, want_close = 1.0, False

        # ----- VALID-TO-CLOSE (tracking runtime: --require-valid-to-close on, or --track-mode handoff) -----
        # Keep the gripper open while TrackOut.close_ok is False: kalman / cv = track invalid;
        # handoff = no wrist close verdict yet (object not within align_tol_m of the pinch at close
        # completion, or its top not inside the pads). First close only; times out after
        # --close-gate-max-wait. Every outcome is logged (vgate_log → meta track.valid_close_log).
        close_held_invalid = 0.0
        if trk is not None and runtime.cfg.close_gate_on and not vgate_done:
            if not want_close:
                vgate_hold = None
            elif float(scene.get_gripper_open()) > 0.5:
                rec = _vgate_record(now_t, vgate_wait, trk)
                anc_p = None if anchor_src is None else runtime_anchor(anchor_src, now_t)
                anc_ok = anc_p is not None and bool(np.all(np.isfinite(anc_p)))
                timeout_safe = (not anc_ok) or (float(np.linalg.norm(ee - anc_p)) <= 0.060)
                fallback_ok = (
                    rec.get("verdict") in ("no_wrist", "clipped")
                    and anc_ok
                    and float(np.linalg.norm(ee - anc_p)) <= 0.030
                )
                close_allowed = bool(trk.close_ok or fallback_ok)
                if close_allowed or (vgate_wait >= int(valid_close_max_wait) and timeout_safe):
                    vgate_done = True
                    vgate_hold = None
                    rec["outcome"] = "pass" if close_allowed else "timeout"
                    vgate_log.append(rec)
                    (logging.info if close_allowed else logging.warning)(
                        "valid-to-close %s after %d held frame(s): %s", rec["outcome"], vgate_wait, _fmt_vgate(rec))
                else:
                    if vgate_wait == 0:
                        logging.info("valid-to-close: holding the first close (%s)", _fmt_vgate(rec))
                    if ref_state is not None:
                        p_now_v = ref_state.position + ref_state.velocity * max(now_t - float(ref_state.timestamp), 0.0)
                        if vgate_hold is None:
                            vgate_hold = (np.asarray(pos, dtype=np.float64).reshape(3).copy(), p_now_v.copy())
                        hold_pos_v, p0_v = vgate_hold
                        pos = hold_pos_v.copy()
                        pos[0:2] += (p_now_v - p0_v)[0:2]
                    rec["outcome"] = "hold"
                    vgate_log.append(rec)
                    vgate_wait += 1
                    close_held_invalid = 1.0
                    grip, want_close = 1.0, False

        # ----- MIN CLOSE-DWELL LATCH & MID-CARRY REOPEN GUARD -----
        if want_close and close_dwell_ticks == 0 and float(scene.get_gripper_open()) > 0.5:
            close_dwell_ticks = close_dwell_n
        if close_dwell_ticks > 0:
            grip, want_close = 0.0, True
            close_dwell_ticks -= 1
        elif hold.held and not want_close and float(scene.get_finger_gap_m()) > 0.010:
            ctr_guard = scene.get_container_pose()
            if ctr_guard is not None and float(np.linalg.norm(ee[:2] - np.asarray(ctr_guard[0], dtype=np.float64)[:2])) > 0.15:
                grip, want_close = 0.0, True

        # ----- P_s CLOSE RULE (Stage 1 overlay, eval only) -----
        # time: close at the P_s peak (P_s >= p_min and not rising) even if the policy
        #       has not asked. veto: also hold a policy close while P_s < p_min (hold the
        #       target, carry it with the object; times out). First close only.
        ps_now = float("nan")
        if ps_rule is not None:
            ee_arr = np.asarray(ee, dtype=np.float64)
            v_hand = np.zeros(3) if ps_prev is None else (ee_arr - ps_prev) / dt
            ps_prev = ee_arr.copy()
            if ps_owns_grip:
                if want_close:
                    ps_owns_grip = False  # the policy asked to close: it owns the gripper again
                else:
                    grip, want_close = 0.0, True
            elif not ps_done and float(scene.get_gripper_open()) > 0.5 and not attached and not placed:
                src = filt_state if (ps_close["source"] == "filter" and filt_state is not None) else obj
                p_obj = np.asarray(src.position, dtype=np.float64) + np.asarray(src.velocity) * max(
                    now_t - float(src.timestamp), 0.0)
                ps_now, ps_next = ps_rule.evaluate(ee_arr, ee_q, p_obj, src.velocity, v_hand, dt)
                if (want_close and ps_close["mode"] == "veto" and ps_now < ps_rule.p_min
                        and ps_wait < int(ps_close["max_wait"])):
                    if ps_hold is None:
                        ps_hold = (np.asarray(pos, dtype=np.float64).reshape(3).copy(), p_obj.copy())
                    ps_wait += 1
                    hold_pos, p0 = ps_hold
                    pos = hold_pos.copy()
                    pos[0:2] += (p_obj - p0)[0:2]
                    grip, want_close = 1.0, False
                elif want_close:
                    ps_done = True
                    ps_log.append({"t": now_t, "kind": "policy", "ps": ps_now, "ps_next": ps_next,
                                   "wait": ps_wait})
                else:
                    if ps_close["mode"] == "dist":
                        v_o = np.asarray(src.velocity, dtype=np.float64).copy()
                        v_o[2] = 0.0
                        d_now = float(np.linalg.norm(p_obj - ee_arr))
                        d_next = float(np.linalg.norm((p_obj + v_o * dt) - (ee_arr + v_hand * dt)))
                        fire = d_now <= float(ps_close["dist_m"]) and d_next >= d_now - 1e-9
                    else:
                        fire = ps_close["mode"] != "observe" and ps_rule.fire(ps_now, ps_next)
                    if fire:
                        ps_done = True
                        ps_owns_grip = True
                        grip, want_close = 0.0, True
                        ps_log.append({"t": now_t, "kind": "rule", "ps": ps_now, "ps_next": ps_next,
                                       "wait": ps_wait})

        # Reflex (control rate): steer XY at the meeting point, close on time-to-arrival.
        # Uses the filter state when there is one, else sim truth. A close stays latched.
        reflex_live = reflex is not None and ref_state is not None and not attached and not placed
        if reflex_live:
            rout = reflex.step(ref_state, ee, max(now_t, float(ref_state.timestamp)))
            if rout.active:
                pos = np.asarray(pos, dtype=np.float64).reshape(3).copy()
                pos[0], pos[1] = float(rout.target[0]), float(rout.target[1])
        # Hand-over: the reflex holds the gripper shut until the policy itself
        # asks to close once; then the policy owns the gripper again (so it can release).
        if reflex is not None and reflex.closed and not reflex_engaged:
            reflex_engaged = True
            reflex_owns_grip = True
            if reflex_close_t is None:
                reflex_close_t = now_t
        if reflex_owns_grip and want_close:
            reflex_owns_grip = False
        if reflex_owns_grip and not placed:
            grip = 0.0
            want_close = True

        # Count steps where we hold it above 12 cm. Only --force-place uses
        # this count, to know the lift is real before it starts carrying.
        holding_now = attached if not no_attach else gripping
        if holding_now and float(obj.position[2]) >= 0.12:
            lift_frames += 1

        # Smooth pick: short closed + near dwell before the grasp latch.
        # Close within 5 cm for 1 step (3 steps in --force-place) to glue.
        attach_dist = 0.05
        attach_dwell_need = 3 if force_place else 1
        if want_close and dist < attach_dist and not attached and not placed:
            close_dwell += 1
        else:
            close_dwell = 0

        # ----- DEBUG ONLY: --force-place -----
        # Why: separates "can the policy pick?" from "does release work?".
        # Once the policy has glued and lifted, a script takes over the hand
        # and overrides pos/quat/grip. Steps: carry → lower → unglue → open → home.
        # Not used in a normal G1 run.
        # Waypoints are full targets (DiffIK smooths). Soft-step only right after attach.
        if force_place and not no_attach:
            if fp_stage == _FP_IDLE and attached:
                pos = _step_toward(ee, pos, _FP_SOFT_STEP_M)
                want_close, grip = True, 0.0
                fp_timer += 1
                if lift_frames >= 10 and fp_timer >= 8:
                    fp_stage = _FP_CARRY
                    fp_timer = 0
                    logging.info("force-place: carry to bowl")
            elif fp_stage == _FP_CARRY:
                pos = carry_xyz.copy()
                quat = down_quat.copy()
                want_close, grip = True, 0.0
                attached = True
                fp_timer += 1
                if (
                    float(np.linalg.norm(ee[:2] - carry_xyz[:2])) < 0.04
                    and abs(float(ee[2] - carry_xyz[2])) < 0.05
                ) or fp_timer > 120:
                    fp_stage = _FP_LOWER
                    fp_timer = 0
                    logging.info("force-place: lower into bowl")
            elif fp_stage == _FP_LOWER:
                pos = drop_pos.copy()
                quat = down_quat.copy()
                want_close, grip = True, 0.0
                attached = True
                fp_timer += 1
                xy_ok = float(np.linalg.norm(ee[:2] - drop_pos[:2])) < 0.04
                z_ok = abs(float(ee[2] - drop_pos[2])) < 0.035
                # Never unglue until XY is over the bowl (timeout alone caused table drops).
                if xy_ok and (z_ok or fp_timer > 80):
                    fp_stage = _FP_UNGLUE
                    fp_timer = 0
                    placed = True
                    attached = False
                    logging.info(
                        "force-place: unglue at drop (fingers closed) xy=%.1fcm z=%.1fcm",
                        100.0 * float(np.linalg.norm(ee[:2] - drop_pos[:2])),
                        100.0 * abs(float(ee[2] - drop_pos[2])),
                    )
                elif fp_timer > 200:
                    logging.warning("force-place: lower hard-timeout; unglue anyway")
                    fp_stage = _FP_UNGLUE
                    fp_timer = 0
                    placed = True
                    attached = False
            elif fp_stage == _FP_UNGLUE:
                pos = drop_pos.copy()
                quat = down_quat.copy()
                want_close, grip = True, 0.0
                attached = False
                placed = True
                fp_timer += 1
                if fp_timer >= 5:
                    fp_stage = _FP_OPEN
                    fp_timer = 0
                    logging.info("force-place: open gripper")
            elif fp_stage == _FP_OPEN:
                pos = drop_pos.copy()
                quat = down_quat.copy()
                want_close, grip = False, 1.0
                attached = False
                placed = True
                fp_timer += 1
                if fp_timer >= 8:
                    fp_stage = _FP_HOME
                    fp_timer = 0
                    logging.info("force-place: retract home")
            elif fp_stage in (_FP_HOME, _FP_DONE):
                if float(ee[2]) < retract_z - 0.03:
                    target = np.array([ee[0], ee[1], retract_z], dtype=np.float64)
                elif float(np.linalg.norm(ee[:2] - home_xyz[:2])) >= 0.04:
                    target = np.array(
                        [home_xyz[0], home_xyz[1], retract_z], dtype=np.float64
                    )
                else:
                    target = home_xyz.copy()
                pos = target
                quat = down_quat.copy()
                want_close, grip = False, 1.0
                attached = False
                placed = True
                fp_timer += 1
                if (
                    float(np.linalg.norm(ee[:2] - home_xyz[:2])) < 0.05
                    and abs(float(ee[2] - home_xyz[2])) < 0.08
                ) or fp_timer > 150:
                    if fp_stage != _FP_DONE:
                        logging.info("force-place: done at home")
                    fp_stage = _FP_DONE

        # ----- Turn the glue decision into 3 flags for the sim step -----
        #   kin    = object slides on its belt path (not yet held, not placed)
        #   attach = free-to-PhysX close (physics grasp)
        #   freeze = passed through; the scene ignores it
        # holding_log is the 0/1 value saved in log["holding"].
        if no_attach:
            # Diagnostic path: never set attach. "gripping" = hand closed within 5 cm.
            # Let go if the hand opens or the object slips >10 cm away.
            if (not placed) and (not gripping) and want_close and dist < attach_dist:
                if close_dwell >= attach_dwell_need:
                    gripping = True
            if gripping and (not want_close or dist > 0.10):
                if gripping and dist > 0.10 and want_close:
                    logging.info("no-attach slip at t=%d dist=%.3f m", t, dist)
                gripping = False
                if not want_close:
                    placed = True
            attach_flag = False
            freeze = bool(placed and not gripping)
            kin = (not gripping) and (not freeze)
            holding_log = float(gripping)
        else:
            # Close near the object → attach_flag: the scene frees the object to
            # PhysX with fingers closed.
            if (
                (not placed)
                and (not attached)
                and want_close
                and dist < attach_dist
                and close_dwell >= attach_dwell_need
                and fp_stage < _FP_UNGLUE
            ):
                attached = True
            if force_place and fp_stage >= _FP_UNGLUE:
                attached = False
            elif (not force_place) and attached and not want_close:
                attached = False
                placed = True
            # Physics: slip if the object flees while we still command close.
            if attached and dist > 0.10 and want_close:
                logging.info("physics slip at t=%d dist=%.3f m", t, dist)
                attached = False
                if reflex is not None:  # lost it: let the reflex try again
                    reflex.reset()
                    reflex_owns_grip = False
                    reflex_engaged = False
                    reflex_close_t_list.append(reflex_close_t)
                    reflex_close_t = None
            attach_flag = bool(attached)
            freeze = False
            kin = (not attached) and (not freeze)
            holding_log = float(attached)

        # Send the hand target to the robot and advance the sim one step.
        v_ff = None
        if velocity_ff:
            from interfaces.forecast import object_velocity_ff

            # Live v̂ while free, latched v̂ from L, zero from H (§3.8, §4.1.7), like the expert.
            v_ff = hold.ff_velocity(object_velocity_ff(ref_state, holding=False))
        log["v_ff"].append(np.zeros(3) if v_ff is None else np.asarray(v_ff))
        scene.set_ee_target(pos, quat, grip, vel_w=v_ff)
        time_control_ms = (time.perf_counter() - t_ctrl0) * 1e3
        hold.sent(now_t, grip)
        # Book the command we actually sent (claim proprio rolls from this log).
        sent_t.append(float(now_t))
        sent_a.append(
            np.concatenate(
                [
                    np.asarray(pos, dtype=np.float64).reshape(3),
                    np.asarray(quat, dtype=np.float64).reshape(4),
                    [float(grip)],
                ]
            )
        )
        step_kw = {}
        if reflex_live and substep_ok:
            # Physics-rate reflex: re-aim (and maybe close) before every physics substep.
            # Contract (sim/scene.py): only set_ee_target / get_* / release_object here.
            def _reflex_substep(sc, t_sim, _ref=ref_state, _pos=np.asarray(pos, dtype=np.float64),
                                _quat=quat, _grip=grip):
                nonlocal reflex_close_t
                ee_now, _ = sc.get_ee_pose()
                out = reflex.step(_ref, ee_now, max(float(t_sim), float(_ref.timestamp)))
                if not out.active:
                    return
                p = _pos.reshape(3).copy()
                p[0], p[1] = float(out.target[0]), float(out.target[1])
                if out.close and reflex_close_t is None:
                    reflex_close_t = float(t_sim)
                sc.set_ee_target(p, _quat, 0.0 if out.close else _grip)
                # Physics grasp: closing mid-step must also stop the scripted coast,
                # else the object is teleported through the closing fingers.
                if out.close and hasattr(sc, "release_object"):
                    sc.release_object()

            step_kw["substep_cb"] = _reflex_substep
        scene.step(
            kinematic_object=kin,
            attach_object=attach_flag,
            freeze_object=freeze,
            **step_kw,
        )

        # ----- Record what happened this step (state AFTER the sim step) -----
        st = scene.get_object_state()
        ee, ee_quat = scene.get_ee_pose()
        log["holding"].append(holding_log)
        log["object_pos"].append(st.position.copy())
        log["object_vel"].append(st.velocity.copy())
        log["ee_pos"].append(ee.copy())
        log["ee_quat"].append(ee_quat.copy())
        log["proprio"].append(scene.get_proprio())
        log["action_pos"].append(np.asarray(pos, dtype=np.float64).copy())
        log["action_quat"].append(np.asarray(quat, dtype=np.float64).copy())
        log["gripper"].append(grip)
        log["oracle_state"].append(st.to_flat())
        log["timestamp"].append(st.timestamp)
        ctr = scene.get_container_pose()
        log["container_pos"].append(
            ctr[0].copy() if ctr is not None else np.full(3, np.nan)
        )
        log["policy_replan"].append(1 if will_replan else 0)
        log["finger_gap"].append(scene.get_finger_gap_m())
        log["p_s"].append(ps_now)
        log["delta_est"].append(float(delta_est))
        log["hold_latched"].append(float(hold.latched))
        log["hold_confirmed"].append(float(hold.held))
        log["est_valid"].append(float(est_now is not None and bool(est_now.valid)))
        log["est_pos"].append(np.full(3, np.nan) if est_now is None else np.asarray(est_now.position, float).copy())
        log["obj_pos_capture"].append(np.asarray(oracle_now.position, dtype=np.float64).copy())
        log["close_held_invalid"].append(close_held_invalid)
        if trk is not None:
            # Copy: the runtime returns its cached TrackOut for a repeated capture time.
            trk_log = dict(trk.log)
            trk_log.update(
                delta_applied_s=float(delta_applied),
                est_stale_s=float("nan") if last_est is None else float(now_t) - float(last_est.timestamp),
                policy_grip_raw=policy_grip_raw,
                gate_wait_s=float(gate_wait + vgate_wait + ps_wait) * dt,
                time_perception_ms=time_perception_ms,
                time_policy_ms=time_policy_ms,
                time_control_ms=time_control_ms,
            )
            for k, v in trk_log.items():
                log.setdefault(f"trk_{k}", []).append(float(v))
        if diag_mount is not None:
            from interfaces.wrist_cam import wrist_cam_pose_world, wrist_point_label

            # Capture-time labels (same instant as trk_wrist_u/v): object truth at capture and
            # the TCP pose the wrist image was taken from (post-step poses were ~6.7 mm off at 1 m/s).
            w_pos, w_quat = wrist_cam_pose_world(ee_cap, ee_q_cap, diag_mount)
            w_box, w_ok, _ = wrist_point_label(oracle_now.position, diag_size, ee_cap, ee_q_cap, diag_mount)
        else:
            w_pos, w_quat, w_box, w_ok = np.full(3, np.nan), np.full(4, np.nan), np.full(4, np.nan), False
        log["wrist_cam_pos_w"].append(w_pos)
        log["wrist_cam_quat_wxyz"].append(w_quat)
        log["point_box_wrist"].append(w_box)
        log["point_wrist_valid"].append(bool(w_ok))
        # Log the exact 4 numbers the net saw (so a zero run shows all zeros).
        if cond is not None:
            log["conditioning"].append(np.asarray(cond, dtype=np.float64).copy())
        # Filter arm only: also log truth vs filter guess, to score the filter.
        if aux["truth"] is not None and est is not None:
            log["truth_pack"].append(np.asarray(aux["truth"], dtype=np.float64).copy())
            filt = aux["filter"]
            log["filter_pack"].append(
                np.asarray(filt if filt is not None else cond, dtype=np.float64).copy()
            )
            log["filter_valid"].append(float(aux["valid"] if aux["valid"] is not None else 0.0))
            log["filter_redetect_counts"].append(int(est.n_redetects))
        # Images are big. Only keep them in --debug (for the MP4).
        if save_images:
            imgs = scene.get_images()
            log["static_cam_rgb"].append(imgs["static_cam"])
            log["wrist_cam_rgb"].append(imgs["wrist_cam"])

    # ----- After the loop: turn lists into arrays and check shapes -----
    # A wrong shape here means a logging bug. Stop loudly instead of saving bad data.
    episode = {k: np.asarray(v) for k, v in log.items() if len(v)}
    t_len = int(episode["object_pos"].shape[0])
    assert episode["object_pos"].shape == (t_len, 3), episode["object_pos"].shape
    if "conditioning" in episode:
        from interfaces.state import CONDITIONING_DIM, CONDITIONING_LAYOUT

        assert episode["conditioning"].shape == (t_len, CONDITIONING_DIM), episode[
            "conditioning"
        ].shape
        for pack_key in ("truth_pack", "filter_pack"):
            if pack_key in episode:
                assert episode[pack_key].shape == (t_len, CONDITIONING_DIM), episode[
                    pack_key
                ].shape
        if "filter_valid" in episode:
            assert episode["filter_valid"].shape == (t_len,), episode["filter_valid"].shape
        if "filter_redetect_counts" in episode:
            assert episode["filter_redetect_counts"].shape == (t_len,), episode[
                "filter_redetect_counts"
            ].shape
    if "oracle_state" in episode:
        assert episode["oracle_state"].shape == (t_len, 14), episode["oracle_state"].shape
    meta["n_frames"] = t_len
    meta["delta"] = float(delta)
    meta["n_replans"] = int(episode["policy_replan"].sum())
    meta["placed_released"] = bool(placed)
    meta["reflex_close_t"] = reflex_close_t
    meta["reflex_close_t_slipped"] = reflex_close_t_list
    meta["n_hold_steps"] = int(n_hold_steps)
    meta["hold_latch_t"] = hold.t_latch
    meta["hold_confirm_t"] = hold.t_hold
    meta["hold_anchor"] = None if hold.anchor is None else hold.anchor.tolist()
    meta["hold_H_anchor"] = None if hold.hold_H_anchor is None else hold.hold_H_anchor.tolist()
    meta["n_est_invalid"] = int(n_est_invalid)
    meta["went_to"] = went_to(episode, meta)
    meta["tracker_on"] = tracker_on(episode, meta)
    meta["track"] = track_episode_meta(runtime, episode, meta)
    meta["track"]["valid_close_log"] = vgate_log
    log_track_summary(meta["track"], seed=seed, speed=speed)
    # Wrist diagnostics labels (point_box_wrist, wrist_cam_pos_w/quat) are at the capture
    # instant (object truth + TCP pose before the step), like trk_wrist_u/v.
    meta["label_timing"] = "capture"
    if diag_mount is not None:
        from eval.run_records import mount_meta

        meta["wrist_mount"] = mount_meta(diag_mount)
    meta["close_gate"] = close_gate
    meta["close_gate_log"] = gate_log
    meta["ps_close"] = ps_close
    meta["ps_log"] = ps_log
    meta["off_table"] = bool(getattr(scene, "off_table", False))
    meta["table_z"] = float(getattr(scene, "_table_z", 0.0))
    meta["dt"] = dt
    # Summary of the 4 numbers. "all_zero" is the quick proof that a
    # --zero-conditioning run really fed zeros (and a normal run did not).
    # "_replan" versions look only at steps where the net actually ran.
    if episode.get("conditioning", np.array([])).size:
        c = episode["conditioning"]
        replan = episode["policy_replan"].astype(bool)
        c_replan = c[replan] if replan.any() else c
        meta["conditioning_debug"] = {
            "layout": list(CONDITIONING_LAYOUT),
            "zero_conditioning": bool(zero_conditioning),
            "cond_source": cond_source,
            "first": c[0].tolist(),
            "first_replan": c_replan[0].tolist(),
            "mean": c.mean(axis=0).tolist(),
            "mean_replan": c_replan.mean(axis=0).tolist(),
            "l2_mean": float(np.linalg.norm(c, axis=1).mean()),
            "l2_mean_replan": float(np.linalg.norm(c_replan, axis=1).mean()),
            "all_zero": bool(np.allclose(c, 0.0)),
        }
    # Filter arm only: how far was the filter's guess from sim truth (x,y, in cm)?
    # This tells us if a G2b drop comes from a bad filter or from the policy.
    if est is not None and "filter_pack" in episode and "truth_pack" in episode:
        err_m = np.linalg.norm(
            episode["filter_pack"][:, :2] - episode["truth_pack"][:, :2], axis=1
        )
        # G2a scored frames before the first grasp. After that the fruit is in
        # the hand or the bowl, off the table plane the filter assumes.
        held = episode["holding"] > 0.5
        if np.any(held):
            before = np.arange(err_m.shape[0]) < int(np.argmax(held))
        else:
            before = np.ones(err_m.shape[0], dtype=bool)
        replan = episode["policy_replan"].astype(bool)

        def _err_stats(mask: np.ndarray) -> dict | None:
            e = err_m[mask]
            if e.size == 0:
                return None
            return {
                "n": int(e.size),
                "p_median_cm": float(np.median(e) * 100.0),
                "p_rmse_cm": float(np.sqrt(np.mean(np.square(e))) * 100.0),
            }

        meta["filter_redetects"] = int(est.n_redetects)
        meta["filter_valid_rate"] = float(np.mean(episode["filter_valid"][before]))
        meta["filter_vs_truth"] = {
            "before_hold": _err_stats(before),
            "before_hold_replan": _err_stats(before & replan),
        }
        before_stats = meta["filter_vs_truth"]["before_hold"] or {}
        logging.info(
            "filter vs truth (before grasp) p̂ median %.2f cm  rmse %.2f cm  n=%s  valid %.2f  redetects %d",
            float(before_stats.get("p_median_cm", float("nan"))),
            float(before_stats.get("p_rmse_cm", float("nan"))),
            before_stats.get("n"),
            meta["filter_valid_rate"],
            meta["filter_redetects"],
        )
    return episode, meta


def episode_success_policy(episode: dict, carry_pose: np.ndarray | None = None) -> bool:
    """Policy success (no expert stages): lift + high z or near bowl.

    Plain words: the object went above 12 cm AND it ended either still above
    10 cm or within 12 cm (x,y) of the bowl. Called once per trial.
    When carry_pose is given, the final XY distance to it is also checked.
    Whether the object was held is handled by the failure label, not here."""
    from sim.success import episode_diagnostics

    diag = episode_diagnostics(episode)
    lifted = diag["z_max"] >= 0.12
    placed = diag["z_end"] >= 0.10
    if carry_pose is not None and "object_pos" in episode:
        final = episode["object_pos"][-1]
        xy = np.linalg.norm(final[:2] - np.asarray(carry_pose)[:2])
        placed = placed or (lifted and xy < 0.12)
    return bool(lifted and placed)


def episode_timing(episode: dict, meta: dict, success: bool) -> dict:
    """Timing label + closest approach + pre-grasp smoothness (eval/timing_labels.py)."""
    from eval.timing_labels import timing_label

    return timing_label(
        ee_pos=episode["ee_pos"],
        object_pos=episode["object_pos"],
        gripper=episode["gripper"],
        holding=episode.get("holding"),
        success=bool(success),
        dt=float(meta.get("dt", 0.04)),
        table_z=float(meta.get("table_z", 0.0)),
        off_table_flag=bool(meta.get("off_table", False)),
    )


def _save_conditioning_trace(
    out_dir: Path,
    *,
    speed: float,
    seed: int,
    episode: dict,
    meta: dict,
    zero_conditioning: bool,
    success: bool,
    failure: str,
) -> Path | None:
    """Write lightweight JSON + H5 (same arrays as collect).

    One pair of files per trial, so we can replay what the net saw and did.
    Called by eval_speed_bin unless --no-save-conditioning."""
    from sim.collect import episode_for_json, write_episode_h5

    extra = {
        "delta": np.asarray([float(meta["delta"])], dtype=np.float32),
        "speed_m_s": np.asarray([float(speed)], dtype=np.float32),
        "seed": np.asarray([int(seed)], dtype=np.int64),
        "zero_conditioning": np.asarray([int(bool(zero_conditioning))], dtype=np.int8),
        "success": np.asarray([int(bool(success))], dtype=np.int8),
        "cond_source": np.asarray(str(meta.get("cond_source", "oracle")).encode("ascii")),
        "n_action_steps": np.asarray(
            [-1 if meta.get("n_action_steps") is None else int(meta["n_action_steps"])],
            dtype=np.int64,
        ),
        "force_place": np.asarray([int(bool(meta.get("force_place")))], dtype=np.int8),
    }
    h5_path = out_dir / f"eval_model_v{speed:.2f}_s{seed}_cond.h5"
    write_episode_h5(h5_path, episode, extra=extra,
                     attrs={"label_timing": str(meta.get("label_timing", "post_step"))})

    n_frames = int(np.asarray(episode["object_pos"]).shape[0]) if "object_pos" in episode else 0
    side = {
        "seed": int(seed),
        "speed_m_s": float(speed),
        "robot": "franka",
        "success": bool(success),
        "failure": failure,
        "model": "model",
        "n_frames": n_frames,
        "delta": float(meta["delta"]),
        "zero_conditioning": bool(zero_conditioning),
        "cond_source": meta.get("cond_source", "oracle"),
        "checkpoint": meta.get("checkpoint", ""),
        "n_action_steps": meta.get("n_action_steps"),
        "force_place": bool(meta.get("force_place")),
        "filter_warmup_frames": meta.get("filter_warmup_frames"),
        "filter_redetects": meta.get("filter_redetects"),
        "filter_valid_rate": meta.get("filter_valid_rate"),
        "filter_vs_truth": meta.get("filter_vs_truth"),
        "h5": str(h5_path),
        "grasp_mode": meta.get("grasp_mode"),
        "policy_seed": meta.get("policy_seed"),
        "overlays": meta.get("overlays"),
        "reflex_close_t": meta.get("reflex_close_t"),
        "reflex_close_t_slipped": meta.get("reflex_close_t_slipped"),
        "n_hold_steps": meta.get("n_hold_steps"),
        "off_table": meta.get("off_table"),
        "timing": meta.get("timing"),
        "track": meta.get("track"),
        "label_timing": meta.get("label_timing"),
        "wrist_mount": meta.get("wrist_mount"),
        # Target geometry for offline diagnostics (tools/diag/pad_timing.py); sim facts, never policy input.
        "category": meta.get("category"),
        "usd": meta.get("usd"),
        "object_half_height": meta.get("object_half_height"),
        "object_size_m": meta.get("object_size_m"),
        **{k: meta[k] for k in ("max_stage", "z_max", "z_end", "z_min") if k in meta},
        **episode_for_json(episode),
    }
    side_path = out_dir / f"eval_model_v{speed:.2f}_s{seed}_cond.json"
    side_path.write_text(json.dumps(side, indent=2, default=str))
    return h5_path


def eval_speed_bin(args, scene, policy, speed: float, metrics_path: Path) -> dict:
    """Run all trials for ONE belt speed. Called once per speed from main().

    For each trial: run the episode, score it, give it the code's policy label
    (never-held | held-no-lift | lifted-no-place | success), append one
    line to metrics.jsonl. Returns the speed's success rate.
    n = --trials-per-speed. 20 is a scout. Use n >= 80 to claim G1.

    A crashed episode writes a "crashed" record (error type / message / traceback) and
    counts as a failure in ``success_rate`` (``success_rate_completed`` leaves it out);
    ``--max-consecutive-crashes`` in a row abort the run (returned ``aborted``).
    ``--resume`` skips (speed, seed) already in metrics.jsonl; the rates are then computed
    from every record of this speed in the file.
    """
    import traceback

    from eval.run_records import crash_record, done_episodes, dumps, outcome_summary, read_metrics

    n = int(args.trials_per_speed)
    # Each speed gets its own seed range, and each trial adds 1.
    # Different speeds never reuse the same start. Reruns repeat exactly.
    base_seed = int(args.seed) + int(round(speed * 1000))
    t0 = time.time()
    # Built once in main() (validated there); per-speed fallback for direct callers.
    track_cfg = getattr(args, "_track_cfg", None) or track_config_from_args(args)
    warmup = resolve_warmup_frames(args, track_cfg)
    done = done_episodes(metrics_path) if bool(getattr(args, "resume", False)) else set()
    max_cc = int(getattr(args, "max_consecutive_crashes", 5) or 0)
    run_cfg = {k: (str(v) if v is not None else None) for k, v in (
        ("arm", Path(args.output_dir).name), ("cond_source", getattr(args, "cond_source", None)),
        ("checkpoint", getattr(args, "checkpoint", None)), ("track_mode", getattr(args, "track_mode", None)),
        ("wrist_track", getattr(args, "wrist_track", None)), ("wrist_tracker", getattr(args, "wrist_tracker", None)),
        ("static_tracker", getattr(args, "static_tracker", None)),
        ("track_noise", getattr(args, "track_noise", None)))}
    aborted = None
    device = args._device
    from sim.state_machine import episode_max_steps

    # Time limit per trial, in sim steps, from the config.
    n_steps = episode_max_steps(scene.cfg, scene.dt)
    if bool(getattr(args, "force_place", False)):
        # Carry→lower→unglue→open→home needs more than a pick-only window.
        n_steps = max(int(n_steps), 400)
    save_images = bool(args.debug)
    save_cond = bool(getattr(args, "save_conditioning", True))
    out_dir = Path(args.output_dir)

    # ===== TRIAL LOOP =====
    # One turn = one trial at this speed. The same --zero-conditioning /
    # --cond-source setting applies to every trial in the run.
    seed_list = getattr(args, "episode_seeds", None)
    if seed_list:
        n = len(seed_list)
    for i in range(n):
        seed = int(seed_list[i]) if seed_list else base_seed + i
        if (round(float(speed), 4), seed) in done:
            logging.info("eval speed=%.2f trial %d/%d seed=%d: already in %s (--resume), skip",
                         speed, i + 1, n, seed, metrics_path)
            continue
        logging.info("eval speed=%.2f trial %d/%d seed=%d", speed, i + 1, n, seed)
        # A crashed trial writes a "crashed" record with the full error. It still counts
        # in n (as a failure), so the rate is not inflated.
        try:
            n_act = args.n_action_steps
            if n_act is None:
                n_act = int(policy.config.n_action_steps)
            episode, meta = run_episode_policy(
                scene,
                policy,
                seed=seed,
                speed=speed,
                delta=float(args.delta),
                device=device,
                zero_conditioning=bool(args.zero_conditioning),
                cond_source=str(args.cond_source),
                checkpoint=str(args.checkpoint),
                n_action_steps=int(n_act),
                n_steps=n_steps,
                save_images=save_images,
                no_attach=bool(getattr(args, "no_attach", False)),
                force_place=bool(getattr(args, "force_place", False)),
                reflex_on=getattr(args, "reflex", "off") == "on",
                action_buffer_on=getattr(args, "action_buffer", "off") == "on",
                velocity_ff=getattr(args, "velocity_ff", "off") == "on",
                target_source=str(getattr(args, "target_source", "pointing")),
                pointing_head=getattr(args, "_pointing_head", None),
                instruction_target=str(getattr(args, "instruction_target", "target")),
                replay=(getattr(args, "_replay", None) or {}).get(int(seed)),
                track_cfg=track_cfg,
                filter_warmup_frames=warmup,
                valid_close_max_wait=int(getattr(args, "close_gate_max_wait", 8)),
                inject_latency_s=float(getattr(args, "inject_latency_s", 0.0)),
                close_time=getattr(args, "_close_time", None),
                cond_shift=getattr(args, "cond_shift_m", None),
                sanity={
                    "blank_cam": getattr(args, "blank_cam", "none"),
                    "blank_cam_policy_only": bool(getattr(args, "blank_cam_policy_only", False)),
                    "language": getattr(args, "language", None),
                    "cond_vel": getattr(args, "cond_vel_override", None),
                    "gripper_state": getattr(args, "gripper_state_override", "none"),
                    "hand_shift": getattr(args, "hand_shift_m", None),
                    "cond_donor": _donor_cond(getattr(args, "cond_donor_dir", None), speed, seed),
                    "cond_donor_seed": _donor_seed(getattr(args, "cond_donor_dir", None), speed, seed),
                    "claim_timing": getattr(args, "claim_timing", "off") == "on",
                    "claim_eval_delta_s": float(getattr(args, "inject_latency_s", 0.0) or 0.0),
                    "delta_est_bias": float(getattr(args, "delta_est_bias", 0.0) or 0.0),
                    "delta_est_jitter": float(getattr(args, "delta_est_jitter", 0.0) or 0.0),
                    "forecast_rel": getattr(args, "forecast_rel", "off") == "on",
                },
                close_gate=(
                    {
                        "depth_m": float(args.close_gate_depth_m),
                        "xy_m": float(args.close_gate_xy_m),
                        "max_wait": int(args.close_gate_max_wait),
                    }
                    if getattr(args, "close_gate", "off") == "on"
                    else None
                ),
                ps_close=(
                    {
                        "mode": str(args.ps_close),
                        "p_min": float(args.ps_min),
                        "max_wait": int(args.ps_max_wait),
                        "source": str(args.ps_source),
                        "dist_m": float(args.dist_close_m),
                    }
                    if getattr(args, "ps_close", "off") != "off"
                    else None
                ),
            )
            ok = episode_success_policy(episode, carry_pose=np.asarray(meta.get("carry_pose")))
            meta["b1_success"], meta["b1_failure"] = policy_b1(episode, meta)
        except Exception as ex:  # noqa: BLE001 — one bad episode must not kill the run
            logging.exception("eval episode crashed (speed=%.2f seed=%d): %s", speed, seed, ex)
            rec = crash_record(ex, seed=seed, speed=speed, config=run_cfg, tb=traceback.format_exc())
            try:
                with open(metrics_path, "a") as fp:
                    fp.write(dumps(rec) + "\n")
            except OSError:
                logging.exception("could not write the crash record")
            args._consec_crashes = int(getattr(args, "_consec_crashes", 0)) + 1
            if max_cc and args._consec_crashes >= max_cc:
                aborted = (f"{args._consec_crashes} consecutive crashed episodes (--max-consecutive-crashes "
                           f"{max_cc}); last: {type(ex).__name__}: {ex}")
                logging.error("ABORTING RUN: %s", aborted)
                break
            continue
        args._consec_crashes = 0
        try:
            _record_episode(args, scene, speed=speed, seed=seed, episode=episode, meta=meta, ok=ok,
                            metrics_path=metrics_path, save_cond=save_cond, save_images=save_images,
                            out_dir=out_dir)
        except Exception as ex:  # noqa: BLE001 — a logging failure must never kill the run
            logging.exception("post-episode logging failed (speed=%.2f seed=%d): %s", speed, seed, ex)
            try:
                with open(metrics_path, "a") as fp:
                    fp.write(dumps({"speed_m_s": speed, "seed": seed, "success": bool(ok), "failure": None,
                                    "post_episode_error": True, "error_type": type(ex).__name__,
                                    "error_msg": str(ex), "traceback": traceback.format_exc(),
                                    "config": run_cfg}) + "\n")
            except OSError:
                logging.exception("could not write the fallback record")

    # Summary row for this speed (from the file, so --resume counts earlier episodes).
    # Only a rate; no confidence range here. With n=20 it is a scout.
    elapsed = time.time() - t0
    recs = [r for r in read_metrics(metrics_path) if round(float(r.get("speed_m_s", -1)), 4) == round(float(speed), 4)]
    o = outcome_summary(recs)
    return {
        "speed_m_s": speed,
        "attempts": o["n"],
        "successes": int(sum(bool(r.get("success")) for r in recs)),
        "success_rate": o["success_all"] or 0.0,
        "n_crashed": o["n_crashed"],
        "success_rate_completed": o["success_completed"],
        "elapsed_s": elapsed,
        "aborted": aborted,
    }


def _record_episode(args, scene, *, speed, seed, episode, meta, ok, metrics_path, save_cond, save_images,
                    out_dir) -> None:
    """Label + save one finished episode: h5/json trace, metrics.jsonl line, --debug MP4."""
    from eval.run_records import dumps
    from sim.success import classify_policy_failure, episode_diagnostics

    # diag = max/end/min object height etc., logged so a label can be checked.
    diag = episode_diagnostics(episode if episode else None)
    holding = None
    if episode:
        holding = episode.get("holding")
    # Policy label from the 0/1 holding log + max object height:
    #   never held → never-held; held but z_max < 12 cm → held-no-lift;
    #   lifted but not in bowl → lifted-no-place; else success.
    tax = classify_policy_failure(
        success=ok,
        holding=holding,
        object_z_max=diag["z_max"],
    )
    # Physics grasp (throw): timing label from the logged tracks.
    if episode and meta.get("grasp_mode") == "physics":
        meta["timing"] = episode_timing(episode, meta, ok)
    cond_path = None
    if save_cond and episode:
        cond_path = _save_conditioning_trace(
            out_dir,
            speed=speed,
            seed=seed,
            episode=episode,
            meta=meta,
            zero_conditioning=bool(args.zero_conditioning),
            success=ok,
            failure=tax,
        )
    # One line per trial. Settings are stored with each line so a
    # normal run and a zero-conditioning run can be told apart later.
    rec = {
        "speed_m_s": speed,
        "seed": seed,
        "success": ok,
        "failure": tax,
        "model": "model",
        "zero_conditioning": bool(args.zero_conditioning),
        "cond_source": str(args.cond_source),
        "checkpoint": str(args.checkpoint),
        "n_action_steps": meta.get("n_action_steps"),
        "delta": meta.get("delta", float(args.delta)),
        "no_attach": bool(getattr(args, "no_attach", False)),
        "force_place": bool(getattr(args, "force_place", False)),
        "filter_warmup_frames": meta.get("filter_warmup_frames"),
        "filter_redetects": meta.get("filter_redetects"),
        "filter_valid_rate": meta.get("filter_valid_rate"),
        "filter_vs_truth": meta.get("filter_vs_truth"),
        "placed_released": meta.get("placed_released"),
        "n_replans": meta.get("n_replans"),
        "grasp_mode": meta.get("grasp_mode"),
        "policy_seed": meta.get("policy_seed"),
        "overlays": meta.get("overlays"),
        "reflex_close_t": meta.get("reflex_close_t"),
        "n_hold_steps": meta.get("n_hold_steps"),
        "off_table": meta.get("off_table"),
        "timing": meta.get("timing"),
        # Asset identity (fixed per process; proves multi-worker diversity).
        "frames": meta.get("frames"),
        "cond_shift_m": meta.get("cond_shift_m"),
        "hold_latch_t": meta.get("hold_latch_t"),
        "hold_confirm_t": meta.get("hold_confirm_t"),
        "n_est_invalid": meta.get("n_est_invalid"),
        "b1_success": meta.get("b1_success"),
        "b1_failure": meta.get("b1_failure"),
        "target_source": meta.get("target_source"),
        "robot_blank_cam": meta.get("robot_blank_cam"),
        "instruction_target": meta.get("instruction_target"),
        "named_object": meta.get("named_object"),
        "pointing": meta.get("pointing"),
        "went_to": meta.get("went_to"),
        "tracker_on": meta.get("tracker_on"),
        "replay_json": meta.get("replay_json"),
        "state_dim": meta.get("state_dim"),
        "language": meta.get("language"),
        "language_scene": meta.get("language_scene"),
        "sanity": meta.get("sanity"),
        "distractor_category": meta.get("distractor_category"),
        "distractor_pos": meta.get("distractor_pos"),
        "init_pos": meta.get("init_pos"),
        "init_vel": meta.get("init_vel"),
        "close_gate": meta.get("close_gate"),
        "close_gate_log": meta.get("close_gate_log"),
        "track": meta.get("track"),
        "ps_close": meta.get("ps_close"),
        "ps_log": meta.get("ps_log"),
        "asset_seed": meta.get("asset_seed"),
        "category": meta.get("category"),
        "container_category": meta.get("container_category"),
        "usd": meta.get("usd"),
        "container_usd": meta.get("container_usd"),
        **diag,
    }
    if meta.get("conditioning_debug"):
        rec["conditioning_debug"] = meta["conditioning_debug"]
    if cond_path is not None:
        rec["h5"] = str(cond_path)
    # Append right away so a crash later does not lose finished trials.
    with open(metrics_path, "a") as fp:
        fp.write(dumps(rec) + "\n")

    # --debug only: one stitched video per trial. File name has ok or the label.
    if save_images and episode:
        from sim.video import write_debug_mp4

        fps = int(scene.cfg["static_camera"]["fps"])
        tag = "ok" if ok else tax
        mp4 = out_dir / f"eval_model_v{speed:.2f}_s{seed}_{tag}.mp4"
        sv = meta.get("sanity") or {}
        info = [
            f"Task text fed: {meta.get('language')}",
            f"Scene: {meta.get('category')} -> {meta.get('container_category')}",
        ]
        if sv.get("blank_cam", "none") != "none":
            info.append(f"Model camera BLANKED: {sv['blank_cam']} (video shows real view)")
        if sv.get("cond_vel") is not None:
            info.append(f"v-hat overridden: {sv['cond_vel']} m/s")
        if sv.get("gripper_state", "none") != "none":
            info.append(f"Gripper state fed: {sv['gripper_state']}")
        if meta.get("cond_shift_m"):
            info.append(f"p-hat shifted: {meta['cond_shift_m']} m")
        write_debug_mp4(dict(episode, overlay_info=info), mp4, fps=fps)


def build_g1_report(summaries: list[dict], args, wall: float) -> dict:
    """Partial G1 table for one arm (full pass/fail is eval/gate_g1.py).

    "Arm" = one run of this script (normal, or --zero-conditioning, or filter).
    Called once at the end of main(). With --cond-source filter the report
    is tagged G2b instead of G1.
    """
    by_speed = {s["speed_m_s"]: s for s in summaries}
    rate0 = by_speed.get(0.0, {}).get("success_rate")
    rate_hi = by_speed.get(HIGH_M_S, {}).get("success_rate")
    rate_mid = by_speed.get(MID_M_S, {}).get("success_rate")
    if rate_mid is None:
        rate_mid = by_speed.get(HIGH_M_S, {}).get("success_rate")

    # "Flat" = success at 20 cm/s is less than 15 points below success at 0 cm/s.
    # This is a point guess. It is only trustworthy with n >= 80 per speed.
    flat_ok = None
    if rate0 is not None and rate_hi is not None:
        flat_ok = (rate0 - rate_hi) < MID_M_S

    # Zero-out sanity is a separate run; full G1 is eval/gate_g1.py.
    report = {
        "gate": "G2b" if args.cond_source == "filter" else "G1",
        "model": "model",
        "zero_conditioning": bool(args.zero_conditioning),
        "cond_source": args.cond_source,
        "delta": float(args.delta) if args.delta is not None else None,
        "force_place": bool(args.force_place),
        "checkpoint": args.checkpoint,
        "criterion": {
            "model_flat_drop_0_to_20_lt": MID_M_S,
            "mid_speed_m_s": MID_M_S,
        },
        "summaries": summaries,
        "flat_pass": flat_ok,
        "wall_time_s": wall,
        "n_action_steps": (
            int(args.n_action_steps)
            if args.n_action_steps is not None
            else None
        ),
        "overlays": {
            "reflex": args.reflex,
            "action_buffer": args.action_buffer,
            "inject_latency_s": float(args.inject_latency_s),
            "gripper_close_time_s": (getattr(args, "_close_time", None) or (None,))[0],
        },
        "seed": int(args.seed),
    }
    # Only the normal run claims a "flat" check. The zero-out run is the
    # control, so it carries no partial verdict.
    if not args.zero_conditioning:
        report["gate_g1_partial"] = {
            "flat_pass": flat_ok,
            "note": "Full G1 needs model-zero run + eval/gate_g1.py (zero-out collapse)",
        }
    return report


def load_replay(paths: list[str], house_split: str | None = None) -> dict[int, dict]:
    """episode seed → collect json meta (+ ``_path``). With ``house_split``: test houses only."""
    test = None if house_split is None else set(json.loads(Path(house_split).read_text())["test"])
    out = {}
    for p in paths:
        m = json.loads(Path(p).read_text())
        if test is not None and m.get("house_usd") not in test:
            raise SystemExit(f"{p}: house {m.get('house_usd')} is not a test house of {house_split}")
        m = {k: m[k] for k in ("seed", "asset_seed", "speed_m_s", "category", "init_pos", "on_table",
                               "language", "house_usd") if k in m}
        out[int(m["seed"])] = dict(m, _path=str(p))
    return out


def c7_summary(recs: list[dict]) -> dict:
    """C7 scoring: went_to == named object (swap: the named distractor counts as success)."""
    n = len(recs)
    hit = sum(1 for r in recs if (r.get("went_to") or {}).get("went_to") == r.get("named_object"))
    pts = [r["pointing"] for r in recs if (r.get("pointing") or {}).get("box_px") is not None]
    return {"n": n, "went_to_named": hit, "went_to_named_rate": hit / n if n else None,
            "b1_success": sum(bool(r.get("b1_success")) for r in recs),
            "pointing_pick_correct": sum(bool(p.get("pick_correct")) for p in pts), "pointing_n": len(pts)}


def main() -> None:
    """Entry point. Start Isaac, load scene + policy, sweep speeds, write report.

    Output files in --output_dir: metrics.jsonl (one line per trial),
    gate_g1_report.json (one row per speed), eval_policy.log, and per-trial
    .h5/.json (+ .mp4 with --debug).
    """
    print("[foresight] G1 eval — starting AppLauncher…", flush=True)
    if "--torch-deterministic" in sys.argv:
        # cuBLAS reads this once, at first CUDA use (Isaac starts CUDA next).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from isaaclab.app import AppLauncher

    # Isaac must start BEFORE we import sim code that needs omni/isaaclab.
    # That is why the sim imports below sit after AppLauncher(args).
    sys.argv = [a for a in sys.argv if a != ""]
    parser = _build_parser()
    AppLauncher.add_app_launcher_args(parser)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[foresight] Ignoring unknown args: {unknown}", flush=True)

    if args.cond_source == "filter" and bool(args.zero_conditioning):
        raise SystemExit("Choose only one of --zero-conditioning / --cond-source filter")
    try:
        # Built ONCE (fail fast on a bad --track-* combination / noise file); every episode
        # uses this same object (eval_speed_bin reads args._track_cfg).
        args._track_cfg = track_config_from_args(args)
    except (ValueError, TypeError, OSError) as ex:
        raise SystemExit(f"tracking flags: {ex}") from ex
    args._consec_crashes = 0
    if (args.track_mode != "kalman" or args.require_valid_to_close == "on") and args.cond_source != "filter":
        raise SystemExit("--track-mode cv|handoff / --require-valid-to-close on need --cond-source filter")
    if (args.delta_est_bias or args.delta_est_jitter) and args.action_buffer != "on":
        # Only the timestamped buffer can absorb Δ − Δ_est; the plain queue plays
        # slot 0 regardless, so the Task 16 check would measure the wrong thing.
        raise SystemExit("--delta-est-bias/--delta-est-jitter need --action-buffer on")

    # Cameras must be on or the images are black.
    args.enable_cameras = True
    app_launcher = AppLauncher(args)
    out_dir = Path(args.output_dir)
    _setup_logging(out_dir, debug=bool(args.debug))

    device = getattr(args, "device", None) or ("cuda:0" if torch.cuda.is_available() else "cpu")
    args._device = device
    if args.torch_deterministic:
        # Deterministic GPU kernels (env var for cuBLAS was set before AppLauncher).
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    from interfaces.config import policy_look_ahead_s
    from sim.scene import Phase0Scene, load_cfg

    cfg = load_cfg(args.sim_cfg_file)
    # Look-ahead delta must match training. Default comes from the config file.
    if args.delta is None:
        args.delta = policy_look_ahead_s(cfg)
    logging.info("eval conditioning Δ=%.3f s (from %s)", args.delta, args.sim_cfg_file)
    args._close_time = gripper_close_time(cfg)
    # handoff verdict looks one gripper close time ahead (same number as the whole stack).
    args._track_cfg.verdict_lead_s = float(args._close_time[0])
    logging.info("overlays: reflex=%s action_buffer=%s latency=%.3f s gripper_close_time=%.3f s (%s)",
                 args.reflex, args.action_buffer, args.inject_latency_s, *args._close_time)
    if getattr(args, "device", None):
        cfg.setdefault("sim", {})["device"] = args.device

    args._replay = load_replay(args.replay_json, args.house_split) if args.replay_json else None
    if args._replay:
        seeds = {int(m["asset_seed"]) for m in args._replay.values()}
        if len(seeds) != 1:
            raise SystemExit(f"--replay-json episodes span asset seeds {sorted(seeds)}: one house per process")
        args.seed = seeds.pop()
        args.speeds = sorted({float(m["speed_m_s"]) for m in args._replay.values()})
        if int(cfg.get("scene", {}).get("mode", 1)) != 2:
            raise SystemExit("--replay-json needs a Mode 2 config (-c sim/mode2_cfg.yaml)")
    # Create a new scene for each speed.
    scene = Phase0Scene(cfg, enable_cameras=True, object_usd=args.object_usd,container_usd=args.container_usd,asset_seed=int(args.seed),
                         distractor_usd=getattr(args, "distractor_usd", None))
    if args.force_target:
        # Pin the Mode 2 target (same mechanism as run_mode2.py --force-target): every episode
        # uses this category; layouts and motion still come from the episode seed.
        if getattr(args, "_replay", None):
            raise SystemExit("--force-target and --replay-json both pick the target: use one")
        cubes = getattr(scene, "_mode2_cubes", None) or {}
        if int(getattr(scene, "_mode", 1)) != 2 or args.force_target not in cubes:
            raise SystemExit(f"--force-target {args.force_target!r}: needs a Mode 2 config and one of "
                             f"{sorted(cubes)}")
        scene._mode2_force_target = str(args.force_target)
        logging.info("force target: %s (every episode)", args.force_target)
    
    # Load the policy for the given checkpoint.
    policy = load_policy(args.checkpoint,device,n_action_steps=args.n_action_steps)
    resolve_frame_defaults(args, policy.foresight_frames)
    args._pointing_head = None
    if args.cond_source == "filter" and args.target_source == "pointing":
        if not args.pointing_head:
            raise SystemExit("--target-source pointing needs --pointing-head (or --target-source spawn = oracle)")
        if not bool(getattr(policy.config, "train_expert_only", False)):
            raise SystemExit("pointing head reads the frozen base VLM; this checkpoint trained its VLM")
        from policy.pointing import PointingHead

        args._pointing_head = PointingHead.load(args.pointing_head).to(device).eval()
    logging.info("target source: %s (head %s)  blank_cam=%s policy_only=%s  instruction_target=%s",
                 args.target_source if args.cond_source == "filter" else "n/a (oracle)", args.pointing_head,
                 args.blank_cam, args.blank_cam_policy_only, args.instruction_target)
    tc = args._track_cfg
    logging.info("tracking: mode=%s wrist=%s (%s) require_valid_to_close=%s noise=%s static_tracker=%s "
                 "fast_head=%s repoint_after=%d", args.track_mode, args.wrist_track, args.wrist_tracker,
                 args.require_valid_to_close, args.track_noise, args.static_tracker, args.fast_head_ckpt,
                 args.repoint_after)
    if tc.mode == "handoff":
        logging.info("handoff: align_tol=%.1f mm align_max=%.1f mm hist=%.3f s verdict_lead=%.3f s max_age=%.3f s "
                     "top_margin=%s unfreeze_frames=%d close_gate_max_wait=%d", 1e3 * tc.align_tol_m,
                     1e3 * tc.align_max_m, tc.align_hist_s, tc.verdict_lead_s, tc.verdict_max_age_s,
                     tc.verdict_top_margin_m, tc.unfreeze_frames, int(args.close_gate_max_wait))

    # One run_meta.json per output dir: git sha, argv/args, resolved tracking params, noise
    # file text + sha256, wrist mount, checkpoint digests, versions. Never fatal.
    try:
        from eval.run_records import build_run_meta, write_run_meta

        rm = build_run_meta(args, root=FORESIGHT_ROOT, track_cfg=args._track_cfg,
                            mount=getattr(scene, "wrist_mount", None),
                            checkpoints={"policy": args.checkpoint, "pointing_head": args.pointing_head,
                                         "fast_head": args.fast_head_ckpt})
        rm["warmup_frames"] = resolve_warmup_frames(args, args._track_cfg)
        name = "run_meta.json" if not (args.resume and (out_dir / "run_meta.json").exists()) else \
            f"run_meta_resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
        logging.info("wrote %s", write_run_meta(out_dir, rm, name))
    except Exception as ex:  # noqa: BLE001
        logging.exception("run_meta.json failed (run continues): %s", ex)

    # Start a fresh metrics file so old trials do not mix into this run (--resume keeps it).
    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists() and not args.resume:
        metrics_path.unlink()

    # ===== SPEED SWEEP =====
    # One scene + one policy, reused for every speed. One summary row per speed.
    summaries = []
    wall0 = time.time()
    for speed in args.speeds:
        if args._replay:
            args.episode_seeds = sorted(s for s, m in args._replay.items() if float(m["speed_m_s"]) == speed)
        summaries.append(eval_speed_bin(args, scene, policy, float(speed), metrics_path))
        if summaries[-1].get("aborted"):
            break
    wall = time.time() - wall0
    report = build_g1_report(summaries, args, wall)
    from eval.run_records import outcome_summary, read_metrics

    all_recs = read_metrics(metrics_path)
    report["c7"] = c7_summary(all_recs)
    report["outcomes"] = outcome_summary(all_recs)  # n_crashed, success over all / completed
    report["aborted"] = next((s["aborted"] for s in summaries if s.get("aborted")), None)
    report_path = out_dir / "gate_g1_report.json"
    with open(report_path, "w") as fp:
        json.dump(report, fp, indent=2, default=str)
    logging.info("Wrote %s", report_path)
    print(json.dumps(report, indent=2, default=str))
    if report["aborted"]:
        print(f"[foresight] RUN ABORTED: {report['aborted']}", flush=True)
    # Hard exit: Isaac can hang on normal shutdown. Everything is saved by now.
    os._exit(3 if report["aborted"] else 0)


if __name__ == "__main__":
    main()
