# Server checklist: static → wrist tracking (TASKS T1–T8)

Design: [`DESIGN_V3.md`](DESIGN_V3.md) §4.2. Gates: [`GATES.md`](GATES.md) §2b (all PROPOSED).
Code S1–S5 is **done offline, Isaac-unverified**. Run the steps **in order**. Stop on the
first red step, write down what you saw, and diagnose before going on (AGENTS.md).
No commits unless a human asks.

Conventions below: run from the repo root, env `dynamicVLA_isaac`
(`conda activate dynamicVLA_isaac`; the launcher's default python is
`/home/gpuadmin/anaconda3/envs/dynamicVLA_isaac/bin/python`). Use absolute paths for
`-o` / `OUT`. `<...>` = fill in. Speeds are m/s.

---

## Step 0. Environment

```bash
cd <repo> && git log --oneline -1 && git status --short | head -40
PYTHONPATH=. python -c "import cv2, torch, h5py; print(cv2.__version__, torch.__version__, torch.cuda.is_available())"
```

Check: the S1–S5 files are present (`interfaces/wrist_cam.py`, `perception/cv_fit.py`,
`perception/wrist_measure.py`, `perception/fast_head.py`, `control/track_runtime.py`, …).
**Stop** if cv2 or torch does not import: the default wrist tracker (`blob`) needs cv2,
the eval and learned paths need torch.

## Step 1. Isaac-free tests (with torch + cv2 present)

```bash
PYTHONPATH=. python -m pytest -q -rs \
  tests/test_wrist_cam.py tests/test_cv_fit.py tests/test_wrist_measure.py \
  tests/test_track_runtime.py tests/test_fast_head_runtime.py tests/test_eval_track_wiring.py \
  tests/test_eval_runtime_contract.py tests/test_eval_overlays.py tests/test_eval_pointing.py \
  tests/test_occlusion_gate.py tests/test_convert_alignment.py tests/test_claim_labels.py
```

Pass: all pass, **0 skipped** (`-rs` lists skips; `test_eval_track_wiring.py` skips
without torch, which means it did not run). Stop on any failure or skip.

## Step 2. (removed 2026-12-20)

The wrist pose replay over tilts (`tools/diag/wrist_pose_replay.py`) was deleted with the
tilt option; its earlier numbers stay in DESIGN_V3 §5 as history. The pose math itself is
covered by `tests/test_wrist_cam.py` (Step 1).

## Step 3. Isaac wrist smoke (T1), fixed mount

```bash
python scripts/run_mode2.py -n 4 --seed 41 --speeds 0 0.2 --headless --enable_cameras \
  --save-images -o <abs>/data/diag/wrist_smoke
```

Overlay `point_box_wrist` on the wrist RGB (no overlay tool in the repo yet; this
one-off writes 6 tiles per episode, red box = label):

```bash
PYTHONPATH=. python - <episode.h5> <out.png> <<'EOF'
import sys, h5py, numpy as np
from PIL import Image, ImageDraw
f = h5py.File(sys.argv[1], "r")
rgb, box = f["wrist_cam_rgb"], f["point_box_wrist"][:]
ok = f["point_wrist_valid"][:].astype(bool)
rows = np.flatnonzero(ok); pick = rows[np.linspace(0, len(rows) - 1, 6).astype(int)]
tiles = []
for i in pick:
    im = Image.fromarray(np.asarray(rgb[i])); d = ImageDraw.Draw(im); u, v, hw, hh = box[i]
    d.rectangle([u - hw, v - hh, u + hw, v + hh], outline=(255, 0, 0)); d.text((4, 4), str(i), fill=(255, 255, 0))
    tiles.append(im)
out = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height)); x = 0
for t in tiles: out.paste(t, (x, 0)); x += t.width
out.save(sys.argv[2])
EOF
```

Check:
- `wrist_cam_z` **changes** over the episode and equals `wrist_cam_pos_w[:, 2]` (T1: pose fix).
- The red box sits on the target in every tile, including the last rows before close.
  Off by a constant few px → note it for `uv_bias_px` (Step 5). Off by a lot or mirrored → **stop**
  (mount mismatch between `sim/scene.py` spawn and `interfaces/wrist_cam.py`).
- `point_wrist_visible_frac` near close: fingers do not hide most of the object.
- Expert success (episode JSON `success`) matches the expert lock (DESIGN_V3 §5).

## Step 4. Small collect with the new fields (T3)

```bash
python scripts/run_mode2.py -n <N> --seed <collect seed> --speeds 0 0.1 0.2 0.3 \
  --headless --enable_cameras --save-images -o <abs>/data/collect_wrist_v1
```

Size: **PROPOSED** enough for Step 5 + M1 (TASKS 8 says ~50–100 episodes); include
unseen houses for held-out splits. Check every H5 has `wrist_cam_pos_w`,
`wrist_cam_quat_wxyz`, `wrist_capture_t`, `point_box_wrist`, `point_wrist_valid`,
`point_wrist_depth_m`, `point_wrist_visible_frac`, and meta `calibration`
(`static_cam`, `wrist_cam` mount).

## Step 5. Measure the noise parameters (T4)

There is **no measurement script yet** (code task for the parent). Definitions are in
`WristNoise` / `HandoffParams` (`perception/wrist_measure.py`) and `StaticNoise`
(`control/track_runtime.py`). Every default is a placeholder.

| Param | Default now | How to measure (from the docstrings) |
|---|---|---|
| wrist `pix_sigma` (px) | 1.5 | std of (tracked uv − `point_box_wrist` uv) after removing the mean, frames with visible fraction ≥ 0.8 |
| wrist `uv_bias_px` (px) | (0, 0) | mean of that residual (silhouette vs projected centre, half-pixel convention) |
| wrist `centroid_dz_m` (m) | 0 | least squares of lift(uv_tracked, plane_z + dz) vs object XY, held-out episodes |
| wrist `calib_sigma` (m) | 0.001 | residual of lift(`point_box_wrist`) vs object XY with the reconstructed pose |
| wrist `z_sigma` (m) | 0.003 | error of `plane_z` (static `box_centre_z` / depth latch vs truth) |
| wrist `pose_sigma`, `t_sigma` | 0.002 m, 0.002 s | sim ≈ 0 (same step); hardware later |
| static `pix_sigma` / `calib_sigma` / `z_sigma` | 1.0 px / 0.002 m / 0.003 m | HSV residual vs projected centre; rig error; `box_centre_z` error (doc: median 1.2 mm, max 6.8 mm on 711 smoke demos) |
| learned static `pix_sigma` | 0.5 px | from Step 6 static no-GT run |
| `id_thresh` / `id_track_thresh` | 0.5 / 0.4 | Bhattacharyya of target vs distractor histograms in the wrist view; pick to separate them |
| `min_visible` / `init_min_visible` | 0.3 / 0.5 | error vs `point_wrist_visible_frac` bins |
| finger mask extents `FINGER_BOX_TCP_M` | x ±0.035, y ±0.055, z −0.055…0.005 m | compare `finger_mask` with finger pixels in the wrist depth image (likely too wide in x) |
| `margin_px` / `handoff_gap_m` | 30 px / 0.20 m | first frame the wrist error is below the static error |
| `lost_after` | 5 frames | longest miss run that still re-acquires the same object |
| `fast_head.min_score` | — | `tau_keep95_good` / `tau_precision95` from m1 `--report-confidence` |

Write one noise file for `--track-noise` (keys: `static`, `wrist`, `fit`, `handoff`,
`learned`, `fast_head`; `TrackConfig.load_noise`), e.g. `<abs>/data/diag/track_noise_v1.yaml`:

```yaml
static:   {pix_sigma: <>, calib_sigma: <>, z_sigma: <>}
wrist:    {pix_sigma: <>, uv_bias_px: [<>, <>], centroid_dz_m: <>, calib_sigma: <>, z_sigma: <>}
handoff:  {id_thresh: <>, id_track_thresh: <>, min_visible: <>, init_min_visible: <>, margin_px: <>, handoff_gap_m: <>, lost_after: <>}
learned:  {pix_sigma: <>}
fast_head: {min_score: <>}
```

## Step 6. M1 without GT aids (T5)

```bash
# static, learned vs HSV, no GT seed / height / re-point
PYTHONPATH=. python tools/diag/m1_fast_head.py --h5-dir <abs>/data/collect_wrist_v1 --cfg sim/mode2_cfg.yaml \
  --device cuda --seed-from pointing_box --plane-z box --repoint-every 0 --report-confidence \
  --train-eps <...> --val-eps <...> --test-eps <unseen-house eps> --out <abs>/data/diag/m1_nogt_static
# wrist (learned only; frames with gap <= 0.20 m and a valid label; fixed mount, tilted old episodes skipped)
PYTHONPATH=. python tools/diag/m1_fast_head.py --h5-dir <abs>/data/collect_wrist_v1 --cfg sim/mode2_cfg.yaml \
  --device cuda --camera wrist --wrist-max-gap 0.20 --seed-from pointing_box --plane-z box \
  --repoint-every 0 --report-confidence --scale-ref-px <R, 0 = native> \
  --train-eps <...> --val-eps <...> --test-eps <...> --out <abs>/data/diag/m1_nogt_wrist
```

Optional: `--seed-noise-px <σ>` (pointing lands ~11 px off per the flag help); `--load <siam.pt>` to
re-score an existing checkpoint without training. Each run writes `report.json` + a
`siam.json` sidecar next to `siam.pt`.

Check: position RMSE / p95 / velocity RMSE per speed against M1 (DESIGN_V3 §6: ≤ 6.1 mm
or ≤ 9.1 mm, p95 ≤ 10 mm, vel ≤ 2–3 cm/s) and GATES W1. Copy the confidence thresholds
into `fast_head.min_score`. Note that wrist mode has no HSV baseline. A red static
learned result means the learned arms stay out of Step 8 (HSV arms still run).

## Step 7. Default-path regression gate W0 (before any ablation)

The launcher forces `--filter-warmup-frames 9` on every arm, so its `hsv_kalman` is
**not** today's default (2 frames). Run W0 directly, no new flags, no warm-up flag:

```bash
git worktree add <abs>/foresight_185a22b 185a22b        # pre-change code, read-only use
COMMON="--checkpoint <ckpt> --headless --enable_cameras --device cuda:0 -c sim/mode2_cfg.yaml \
  --speeds 0.0 0.10 0.15 0.20 --trials-per-speed 5 --seed 9000 --n-action-steps 8 \
  --cond-source filter --target-source pointing --pointing-head <head.pt>"
(cd <abs>/foresight_185a22b && PYTHONPATH=. python scripts/eval_policy.py $COMMON -o <abs>/data/eval/w0_pre_a)
(cd <abs>/foresight_185a22b && PYTHONPATH=. python scripts/eval_policy.py $COMMON -o <abs>/data/eval/w0_pre_b)
PYTHONPATH=. python scripts/eval_policy.py $COMMON --track-mode kalman -o <abs>/data/eval/w0_post
```

Compare (`pre_a` vs `pre_b` = run-to-run noise; `pre_a` vs `post` = the gate):

```bash
python - <abs>/data/eval/w0_pre_a <abs>/data/eval/w0_post <<'EOF'
import sys, glob, os, h5py, numpy as np
A, B = sys.argv[1:3]
for a in sorted(glob.glob(f"{A}/**/*_cond.h5", recursive=True)):
    b = os.path.join(B, os.path.relpath(a, A))
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        print(os.path.basename(a), {k: bool(np.array_equal(fa[k][:], fb[k][:])) for k in ("conditioning", "action_pos", "gripper")})
EOF
```

Pass: all `True` for `pre_a` vs `post`. If `pre_a` vs `pre_b` is already not identical,
the bar is "no larger than that difference" (write the measured difference into GATES W0).
**Stop** on a difference larger than run-to-run noise: S1–S5 changed the default path.

## Step 8. Tracking ablation (T6)

8a. One-episode smoke per new path (the cv2 blob wrist tracker and the torch learned
path have **never been executed**):

```bash
CHECKPOINT=<ckpt> POINTING_HEAD=<head.pt> OUT=<abs>/data/eval/track_smoke TRIALS=1 SPEEDS="0.20" \
  ARMS="hsv_cv handoff" TRACK_NOISE=<noise.yaml> DEBUG=1 DEVICE=cuda:0 \
  bash eval/launch_tracking_ablation.sh
# learned arms (skipped with a message if FAST_HEAD_CKPT is unset)
CHECKPOINT=<ckpt> POINTING_HEAD=<head.pt> OUT=<abs>/data/eval/track_smoke_learned TRIALS=1 SPEEDS="0.20" \
  ARMS="learned_cv learned_handoff" FAST_HEAD_CKPT=<siam.pt> TRACK_NOISE=<noise.yaml> DEBUG=1 \
  bash eval/launch_tracking_ablation.sh
```

Check: exit code 0 (it is the number of failed arms), no traceback in `$OUT/logs/<arm>.log`,
`frames_wrist_track` > 0 in the handoff arms, debug MP4 looks sane.

8b. Scout, n = 20 per speed (default arms `hsv_kalman hsv_cv handoff`,
default speeds `0.0 0.10 0.15 0.20`, seed 9000, warm-up 9 on every arm, Mode 2 cfg):

```bash
CHECKPOINT=<ckpt> POINTING_HEAD=<head.pt> OUT=<abs>/data/eval/tracking_scout TRIALS=20 \
  WRIST_TRACKER=blob TRACK_NOISE=<noise.yaml> DEVICE=cuda:0 bash eval/launch_tracking_ablation.sh
# + learned arms if Step 6 static was green:
CHECKPOINT=<ckpt> POINTING_HEAD=<head.pt> OUT=<abs>/data/eval/tracking_scout TRIALS=20 \
  ARMS="learned_cv learned_handoff" FAST_HEAD_CKPT=<siam.pt> TRACK_NOISE=<noise.yaml> \
  bash eval/launch_tracking_ablation.sh
```

Other env vars (launcher header): `SEED`, `SPEEDS`, `CFG` (Mode 2 = distractors, needed for
`wrong_object`), `WRIST_TRACKER` (`blob` | `numpy`), `REPOINT_AFTER` (default 15),
`WARMUP` (default 9), `EXTRA` (extra `eval_policy.py` args), `TARGET_SOURCE=spawn` (oracle
seed, no pointing head), `FORESIGHT_PYTHON`. Note the summary at the end of a second launch into
the same `OUT` only covers the arms of that launch; re-run
`python eval/summarize_tracking.py <OUT>/*/ --json <OUT>/summary_all.json` for all arms.

8c. Decision run, n ≥ 80 per cell for the arms that survive the scout: same command with
`TRIALS=80` and `ARMS="<survivors> hsv_kalman"`, same seed for every arm, seeds disjoint from training.

**What to look at in `summary.json` / `summary_by_speed.json`** (one row per arm):

| Column | Meaning | Look for |
|---|---|---|
| `n`, `success`, `b1_success` | episodes, success, b1 success | b1 is the gate success |
| `est_err_at_close_med_mm` / `_p95_mm` | p̂ error at the first closed command (sim truth, scored after) | GATES W5; handoff should beat `hsv_kalman` p95 (reference only, last frame before close on recordings, DESIGN_V3 §5: Kalman 17.87 mm, CV fit 13.50 mm) |
| `est_err_last10_med_mm` | mean error over the 10 frames before close | coast drift shows here |
| `max_blind_med_s` / `_p95_s` | longest coast per episode | GATES W3: p95 ≤ 0.034 s in wrist arms; `hsv_*` arms should show ~0.67 s |
| `wrong_object_rate` | p̂ at close nearer a distractor | GATES W4; must not rise in wrist arms |
| `hand_obj_dist_at_close_med_mm` | 3-D hand–object distance at close | handoff arm should be lower |
| `frames_wrist_track_med` | frames in TRACK | 0 in a handoff arm → wrist never acquired: **stop** |
| `close_gate_timeout_rate` | share of episodes whose first close timed out at the close gate | high → read `track.valid_close_log` (verdict + inputs per held frame) |
| `learned_static_frac_med` | share of static points from the learned tracker | near 0 → it always falls back to HSV |
| `repoint_med` | learned re-points | many → template drift |

W2 (handoff ≥ 10 frames before blind) has no scorer yet: read `trk_handoff_state` and
`trk_last_gated` from the `_cond.h5` files.

## Step 9. (removed 2026-12-20)

The wrist servo and the `dual_*` arms were removed (DESIGN_V3 §4.2); the comparison is Step 9b.

## Step 9b. Sequential handoff (T7b, DESIGN_V3 §4.3)

Fixed wrist mount (no tilt option; the checkpoint was trained on it).

```bash
# smoke first (1 episode, debug MP4), then the scout on the SAME seeds as the other arms
CHECKPOINT=<ckpt> POINTING_HEAD=<head.pt> OUT=<abs>/data/eval/handoff_smoke TRIALS=1 SPEEDS="0.20" \
  ARMS="handoff" TRACK_NOISE=<noise.yaml> DEBUG=1 DEVICE=cuda:0 bash eval/launch_tracking_ablation.sh
CHECKPOINT=<ckpt> POINTING_HEAD=<head.pt> OUT=<abs>/data/eval/handoff_scout TRIALS=20 \
  ARMS="hsv_kalman hsv_cv handoff" TRACK_NOISE=<noise.yaml> DEVICE=cuda:0 \
  bash eval/launch_tracking_ablation.sh
python eval/summarize_tracking.py <abs>/data/eval/handoff_scout/*/ --common-seeds --blind-from-h5
python eval/summarize_tracking.py <abs>/data/eval/handoff_scout/*/ --common-seeds --blind-from-h5 --by-speed
```

Server-agent run (verify only, report list, stop conditions):
[`ISAAC_CHECK_HANDOFF.md`](ISAAC_CHECK_HANDOFF.md).

| Column / log | Look for |
|---|---|
| `freeze@wrist` (`freeze_by_wrist_rate`) | high: the wrist took over BEFORE the static blind. Low → most freezes were forced by the hand gate (wrist acquires too late: check `handoff_gap_m`, `trk_wrist_reason_code`) |
| `verdict ok` (`verdict_ok_rate`) | share of episodes whose close got a wrist verdict; low → read `vgate_log[].verdict_code` (`VERDICT_CODES`: misaligned / too_high / no_wrist / stale / clipped / no_depth) |
| `anchor@close mm` | the XY the arm actually went to vs truth; should beat `est_err_at_close` of `hsv_cv` |
| `align fr`, `blind p95 s` | alignment frames; blind p95 ≈ one frame when the wrist keeps hitting |
| `trk_finger_depth_m` vs `summary.verdict_depth_m` | if `too_high` dominates, the expert/policy grasp height and the 5 mm margin disagree: look before changing `verdict_top_margin_m` |
| `summary.n_fit_push_frozen` | **must be 0** (static fit stepped while frozen = leak); eval logs an ERROR line otherwise |

Stop and report if `freeze@wrist` is 0, `verdict ok` is 0 (every close timed out), or any
`n_fit_push_frozen` > 0.

**Debugging one bad episode** (order = the handoff order, DESIGN_V3 §4.3 "Logging"):

1. `$OUT/logs/handoff.log`: one `handoff episode seed=… v=…` INFO line per episode (freeze,
   first hit, align / clip counts, verdict-ok frames, close-gate outcome + last verdict); with
   `DEBUG=1` also the `foresight.track` event lines (`first_wrist_hit`, `freeze`, `align_start`,
   `first_verdict_ok`, `unfreeze`, clip WARNING).
2. Episode meta `track.summary.timeline`: the same events with their numbers;
   `phase_frames` / `freeze_code_frames` / `verdict_code_frames` say where the frames went.
3. Per frame in the `_cond.h5`: `trk_handoff_phase`, `trk_freeze_code`, `trk_wrist_reason_code`,
   `trk_align_*`, `trk_verdict_code` (code tables in meta `track`).
4. `PYTHONPATH=. python tools/diag/wrist_track_error.py <OUT>/handoff`: wrist hit / static /
   anchor error vs truth + verdict / freeze / phase histograms.

## Step 10. Only then: expensive collection (T8)

Large M1 recording (TASKS 8) and the training collection (TASKS 14) with the fixed mount
and the new fields, after Steps 1–9 are green and the human has confirmed GATES §2b.

---

## Pass / stop summary

| Step | Pass | Stop |
|---|---|---|
| 1 | all 12 test files pass, 0 skipped | any fail / skip |
| 2 | (removed) | — |
| 3 | box on object, `wrist_cam_z` moves, expert success unchanged | box off / success drops |
| 4 | all new fields + meta present | missing field |
| 5 | every placeholder replaced by a measured value | — |
| 6 | M1 / W1 bars | learned red → drop learned arms only |
| 7 | W0 identical (or ≤ repeat noise) | default path changed |
| 8 | smoke runs clean; scout W3 / W4 trend right | traceback, wrist TRACK = 0 |
| 9 | (removed) | — |
| 9b | freeze@wrist > 0, verdict ok > 0, `n_fit_push_frozen` = 0 | any of those fails |

## Known residual risks

1. `WristBlobTracker` (cv2) has **never been executed**; it is the launcher's default wrist tracker.
2. The torch learned path (`load_fast_head`, `LearnedTracker` on a real checkpoint) has **never been executed**.
3. Finger mask x-padding (`FINGER_BOX_TCP_M` x ±0.035 m) is likely too large → hides object pixels.
4. `rel_offset` does not cancel a **rotation** error of the hand chain (only translation).
5. Plane-Z error leaks into XY through the ray slope unless `depth_m` is passed (large at the
   bottom of the wrist image).
6. The fit window counts **points, not time**: fine in sim (both cameras on one step);
   unsynchronised hardware cameras need a time-based window.
7. Learned static tracker without an HSV seed has **no hand-occlusion gate** (the estimator's
   Kalman never starts), so the wrist must cover the blind phase.
8. **All noise defaults are placeholders** (Step 5).
9. The launcher's `hsv_kalman` uses warm-up 9, not today's 2: it is a fair ablation baseline,
   not the regression check (Step 7 is).
10. The CV fit's `max_coast_s` default is 0.30 s (Kalman validity 0.5 s): `valid` drops sooner in `cv` arms;
    in `handoff` the frozen forecast is valid while the wrist aligns.
11. No scorer yet for W2, the wrist overlay, or the noise parameters (one-off scripts needed).
12. Wrong-object init (pointing 18.56 %) is not addressed by any of this.
