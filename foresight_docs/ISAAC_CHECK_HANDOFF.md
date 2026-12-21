# Isaac check: sequential handoff (2026-12-20 cleanup)

This is the first Isaac run after commit `8c3b468`. That commit:
- removed parallel fusion, the wrist servo, the Kalman-velocity arm, wrist tilt and the wrist `too_close` rule;
- renamed mode `fusion` to `cv`;
- added handoff logging.

Up to now everything is **offline-verified only** (pytest + synthetic renders).

**Rule for the server agent: verify only, implement nothing.** Do not change code, configs,
thresholds or tests, and do not try fixes. Run the steps, fill in the report and stop at the
first stop condition. Send back the outputs listed below. The parent conversation decides
and fixes.

Full procedure and column meanings: [`SERVER_CHECKLIST_TRACKING.md`](SERVER_CHECKLIST_TRACKING.md)
(Steps 1, 8, 9b). Gate numbers come from [`DESIGN_V3.md`](DESIGN_V3.md) §4.2–4.3 and
[`GATES.md`](GATES.md); do not quote them from memory.

**Status 2026-12-20, after the first smoke** (seed 9200, 0.20 m/s): the wrist took over at
t = 0.67 s with the object still 64 mm off the pinch, lost it at 0.97 s, and was blocked by
`margin` until the close (63 frames). `verdict ok = 0`. Two facts came out of it:
- `data/diag/track_noise_v1.yaml` was measured on **25° tilt** data, so its `wrist:` and
  `handoff:` values do not apply to the fixed mount;
- the pinch pixel is 29 px from the bottom edge, which is below `margin_px` = 30.

**Do Task 0 first.** Steps 2–6 wait until the switch rule is updated from its numbers.

**2026-12-21: Task 0 done** with `action_v1` and again with the 20k `hand_xy_input` checkpoints
(`data/eval/pad_timing_v5_free_20k`, `_v3_hand_20k`). `free` was chosen (DESIGN_V3 §4.1.4). The
parent decided to run **T7b with the current switch rule** (it is the measurement, not a fix).
Run the T7b section below; then §4–§6 for the report, stop rules and bad episodes.

## T7b. Sequential handoff vs static only (scout n = 20, fresh seeds)

Same machine rule: verify only, no code or config edits. Run §1 (tests) first.

```bash
cd <abs>/foresight
CK="CHECKPOINT=runs/pilot/action_v5_free_20k/checkpoint_020000 POINTING_HEAD=runs/pointing/seen_v1/pointing_head.pt"
T7B=<abs>/data/eval/t7b_free20k_s12000
# GPU 0: the method, then the diagnostic arm. GPU 1: both static-only arms. Run the two lines in parallel.
( env $CK DEVICE=cuda:0 OUT=$T7B ARMS="handoff" SEED=12000 TRIALS=20 EXTRA="--claim-timing on" \
    bash eval/launch_tracking_ablation.sh
  env $CK DEVICE=cuda:0 OUT=${T7B}_coast2s ARMS="hsv_cv" SEED=12000 TRIALS=20 EXTRA="--claim-timing on" \
    TRACK_NOISE=<abs>/foresight/tools/diag/track_coast_2s.yaml bash eval/launch_tracking_ablation.sh ) \
  > ${T7B}_gpu0.out 2>&1 &
( env $CK DEVICE=cuda:1 OUT=$T7B ARMS="hsv_cv hsv_kalman" SEED=12000 TRIALS=20 EXTRA="--claim-timing on" \
    bash eval/launch_tracking_ablation.sh ) > ${T7B}_gpu1.out 2>&1 &
wait
```

Seeds = `SEED + 1000·speed + i`: 12000–12019, 12100–12119, 12150–12169, 12200–12219 (no overlap
with Task 0's 9000–9202). Default close gate (no `--close-gate-max-wait 0`), no `--force-target`:
the pointing head picks the target, distractors on (Mode 2 cfg).

After both finish (the per-launcher `summary.json` only covers its own arms, so summarise here):

```bash
PY=/home/gpuadmin/anaconda3/envs/dynamicVLA_isaac/bin/python
PYTHONPATH=. $PY eval/summarize_tracking.py $T7B/handoff $T7B/hsv_cv $T7B/hsv_kalman --common-seeds --blind-from-h5 \
  --json $T7B/summary_common.json
PYTHONPATH=. $PY eval/summarize_tracking.py $T7B/handoff $T7B/hsv_cv $T7B/hsv_kalman --common-seeds --blind-from-h5 --by-speed \
  --json $T7B/summary_common_by_speed.json
PYTHONPATH=. $PY tools/diag/close_bias.py $T7B/handoff $T7B/hsv_cv $T7B/hsv_kalman --json $T7B/close_bias.json
# Diagnostic arm: its own files (its directory is also called hsv_cv; do not mix it into the lines above).
PYTHONPATH=. $PY eval/summarize_tracking.py $T7B/hsv_cv ${T7B}_coast2s/hsv_cv --common-seeds --blind-from-h5 --by-speed \
  --json ${T7B}_coast2s/summary_vs_default_by_speed.json   # row 1 = default 0.30 s coast, row 2 = 2 s
PYTHONPATH=. $PY tools/diag/close_bias.py ${T7B}_coast2s/hsv_cv --json ${T7B}_coast2s/close_bias.json
```

Why the diagnostic arm: in Task 0, `hsv_cv` had a valid estimate at 0% of closes (the static fit
goes invalid 0.30 s after the hand hides the object, `max_coast_s`), which zeroes the arm's
velocity feed-forward → 23–38 mm arm lag at 0.15–0.20 m/s. `handoff` kept it at 77–92%.
`track_coast_2s.yaml` only lengthens that coast (CV fit kwarg, no code), so the gap between the two
`hsv_cv` rows is the feed-forward cut, and the gap to `handoff` is what the wrist adds.

Send back: §4 tables (both summary jsons), `close_bias` tables (columns `ff@close`,
`valid@close`, `ff win`), the two `*_gpu*.out` files, the two diagnostic files, and §6 for up to 3 bad
handoff episodes. Stop rules: §5. n = 20 is a scout; claims need n ≥ 80 per cell.

Common environment. This checkpoint is a `label_shift` one, so every eval needs `--claim-timing on`:

```bash
CK="CHECKPOINT=runs/pilot/action_v1/pretrained_model POINTING_HEAD=runs/pointing/seen_v1/pointing_head.pt DEVICE=cuda:0"
```

## Task 0. Pad-timing sweep: when does the object come between the pads?

Goal: measure, per object and per speed, when the object centre comes near the pinch (≤ 10 mm
in the plane) and when it is fully between the pads, measured against the policy's first close.
Also record what each camera has at that moment. The static→wrist switch will be redesigned
from these numbers, so do not change any logic.

```bash
OBJS="egg kiwi lemon lime onion cube_blue cube_red cube_green cube_yellow"   # sim/mode2_cfg.yaml object_categories
for OBJ in $OBJS; do
  env $CK OUT=<abs>/data/eval/pad_timing/$OBJ ARMS="hsv_cv handoff" TRIALS=3 SPEEDS="0.0 0.10 0.15 0.20" \
    EXTRA="--claim-timing on --force-target $OBJ --close-gate-max-wait 0" \
    bash eval/launch_tracking_ablation.sh
done
PYTHONPATH=. python tools/diag/pad_timing.py <abs>/data/eval/pad_timing/*/hsv_cv \
  --json <abs>/data/eval/pad_timing/pad_timing_hsv_cv.json
PYTHONPATH=. python tools/diag/pad_timing.py <abs>/data/eval/pad_timing/*/handoff \
  --json <abs>/data/eval/pad_timing/pad_timing_handoff.json
```

Notes:
- **No `TRACK_NOISE`.** The 25° file does not fit the fixed mount, so defaults are used. The
  timing comes from sim truth; the wrist tracker columns are secondary.
- `--close-gate-max-wait 0` means the gate never holds a close, so `t_close` is the policy's own
  close. The verdict at that moment is still logged.
- `hsv_cv` is the static-only approach (the reference). `handoff` runs on the same seeds and
  shows what the wrist tracker did.
- 9 objects × 4 speeds × 3 trials × 2 arms = 216 episodes.
- Egg: HSV does not initialise on it (known, DESIGN_V3 §5). Run it anyway and report what happens.

Send back:
- both printed tables and both json files;
- the `n` per (object, speed), and any `skipped` lines;
- for each object, one episode's debug MP4 at 0.20 m/s (`DEBUG=1` on one extra
  `TRIALS=1 SPEEDS="0.20"` run, `hsv_cv` arm).

How to read the columns (tool docstring; all times are lead = t_close − t):

| Column | Meaning |
|---|---|
| `centred lead s` / `settled lead s` | first time the object came within 10 mm of the pinch / start of the last unbroken centred run before the close |
| `between lead s`, `between@close` | centred **and** the pinch line inside the object **and** it fits the open pads; share of closes that happened grasp-ready |
| `xy@close mm` | object centre to pinch at the first close (true alignment error) |
| `static blind s` | close time minus the last static point |
| `static@centred`, `wrist img@centred`, `margin@centred px` | at the centred moment: static still had a point; the object projects into the wrist image; its distance to the nearest image edge (compare with `margin_px` 30) |
| `margin@close px`, `wrist trk@centred`, `wrist trk@close` | wrist label margin at close; wrist tracker in TRACK (handoff arm) |

Stop rule: none (measurement only). Report crashes per object; do not patch.

## 1. Tests (torch + cv2 present)

```bash
PYTHONPATH=. python -m pytest -q -rs \
  tests/test_wrist_cam.py tests/test_cv_fit.py tests/test_wrist_measure.py \
  tests/test_track_runtime.py tests/test_fast_head_runtime.py tests/test_eval_track_wiring.py \
  tests/test_eval_runtime_contract.py tests/test_eval_overlays.py tests/test_eval_pointing.py \
  tests/test_occlusion_gate.py tests/test_convert_alignment.py tests/test_claim_labels.py
```

- **Pass:** all pass, **0 skipped** (`-rs` lists skips; `test_eval_track_wiring.py` skips without torch).
- **Stop:** any failure or skip. Send back the full pytest output.

## 2. Handoff smoke (1 episode)

```bash
env $CK OUT=<abs>/data/eval/handoff_smoke ARMS="handoff" TRIALS=1 SPEEDS="0.20" DEBUG=1 EXTRA="--claim-timing on" \
  bash eval/launch_tracking_ablation.sh
```

- **Pass:**
  - exit code 0 and no traceback in `<OUT>/logs/handoff.log`;
  - `frames_wrist_track > 0` (summary table or `track.summary.frames_wrist_track`);
  - the debug MP4 looks sane: the wrist box sits on the target in the last frames, and the hand
    closes on the object;
  - the log has one `handoff episode seed=…` INFO line;
  - `track.summary.timeline` has `first_wrist_hit` → `freeze` → `align_start`.
- **Stop:** a traceback, `frames_wrist_track = 0`, or no `freeze` event.

## 3. Scout (n = 20, same seeds for every arm)

```bash
env $CK OUT=<abs>/data/eval/handoff_scout ARMS="hsv_kalman hsv_cv handoff" TRIALS=20 EXTRA="--claim-timing on" \
  bash eval/launch_tracking_ablation.sh
python eval/summarize_tracking.py <abs>/data/eval/handoff_scout/*/ --common-seeds --blind-from-h5 \
  --json <abs>/data/eval/handoff_scout/summary_common.json
python eval/summarize_tracking.py <abs>/data/eval/handoff_scout/*/ --common-seeds --blind-from-h5 --by-speed \
  --json <abs>/data/eval/handoff_scout/summary_common_by_speed.json
```

The launcher gives every arm the same `SEED`. `--common-seeds` keeps only the (speed, seed)
episodes that completed in every arm. n = 20 is a scout: claims need n ≥ 80 per cell.

## 4. Numbers to report (per arm, and per arm × speed)

From `summary_common.json` / `summary_common_by_speed.json`:

| Report | Column |
|---|---|
| success, b1 success | `success`, `b1_success` |
| p̂ error at close, median / p95 | `est_err_at_close_med_mm`, `est_err_at_close_p95_mm` |
| where the arm actually aimed | `anchor@close mm` (`anchor_err_at_close_med_mm`) |
| wrist took over before the static blind | `freeze@wrist` (`freeze_by_wrist_rate`) |
| close got a wrist verdict | `verdict ok` (`verdict_ok_rate`) |
| first close timed out at the gate | `close_gate_timeout_rate` |
| longest blind per episode, p95 | `max_blind_p95_s` |
| aimed nearer a distractor | `wrong_object_rate` |

`anchor@close`, `freeze@wrist`, `verdict ok` and `close_gate_timeout_rate` are handoff-only
columns; they are empty for `hsv_*`. Paste both tables as printed (text), plus the two json files.

## 5. Stop conditions

Stop the run and report at once if any of these holds:

- `freeze@wrist = 0` (the wrist never took over before the blind);
- `verdict ok = 0` (every close timed out at the gate);
- any episode has `track.summary.n_fit_push_frozen > 0`, or the log has a `handoff invariant broken` ERROR line.

## 6. Bad episodes: send back, do not fix

Pick up to 3 bad handoff episodes: failed, `est_err_at_close` > 10 mm, or a close-gate
timeout. For each one, send back:

1. Its `handoff episode seed=… v=…` INFO line from `<OUT>/logs/handoff.log`, plus its
   `valid-to-close …` lines.
2. Its episode meta `track.summary.timeline`, plus `freeze_reason`, `phase_frames`,
   `freeze_code_frames` and `verdict_code_frames`.
3. The output of the diagnostic tool on the handoff arm:

```bash
PYTHONPATH=. python tools/diag/wrist_track_error.py <abs>/data/eval/handoff_scout/handoff \
  --json <abs>/data/eval/handoff_scout/wrist_track_error.json
```

Send the printed text plus the json. **Do not** change code, thresholds or the noise file
based on these outputs.

## Known untested paths

These have never run on real data, so read their failures as information, not as a reason to patch:
- the cv2 `WristBlobTracker`, which is the launcher default;
- the torch learned tracker;
- every noise default, all of which are placeholders.
