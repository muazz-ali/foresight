# Foresight gates (commit before any claim eval)

Contract: [`DESIGN_V3.md`](DESIGN_V3.md). Tasks: [`TASKS.md`](TASKS.md).
Rows marked **PROPOSED** are not fixed anywhere else in the repo yet: a human confirms
or edits them **before** the first run they govern, and they are not changed after.

Success (every gate): lifted + held 1 s from LIFT + placed (`eval/b1_success.py`).
Intervals: Wilson 95% (`eval/run_b1_grid.py:wilson`).

## 1. Expert lock v2 (TASKS 6)

Re-run on the final shared sim code (after Mode 2 + timing changes), same protocol as
`expert-lock-v1` (tag on `86fd830`: 1273/1280 = 99.45%, every cell ≥ 74/80).

```bash
bash eval/launch_b1_grid.sh data/eval/B_lock_v2 all
```

| Check | Bar | Source |
|---|---|---|
| Grid | 16 cells × 80 (5 low fruit × 16 seeds), every cell ≥ 74/80 | same as v1 |
| Delay check / negative control | as `run_b1_grid.py` phases `delay-check`, `neg-control` | v1 |
| C30 pre-check | all checks in `c30_prechek.json`; only the median \|Δv\| ≤ 0.7 cm/s check may be waived | `run_b1_grid.py` |
| Elbow-limit (j7) failures | allowed only in unseen cells; counted and listed in `LOCK.txt` | v1 scope note |

**C30 waiver (written, not silent).** v1 measured median \|Δv\| at close 0.989 cm/s vs the
0.7 bar while the end-to-end grid scored 99.45%. If v2 repeats this, run the launcher
with `C30_WAIVER` (it becomes `--c30-waiver`) into a fresh output dir (a STOP file blocks reruns):

```bash
C30_WAIVER="median |dv| <measured> cm/s > 0.7; end-to-end grid is the gate (v1: 99.45%)" \
  bash eval/launch_b1_grid.sh data/eval/B_lock_v2_<date> all
```

The flag waives only `dv_close_median_le_0p7`; it is stored as `waived` +
`waiver_reason` in `c30_prechek.json`. Copy the same line into `LOCK.txt`, then tag
`expert-lock-v2`.

**Mode 2 expert smoke** (TASKS 4), before the lock: `scripts/run_mode2.py --speeds 0 0.1 0.2 0.3`,
n = 20 per object. 30 cm/s restored 2026-12-19: Mode 2 play band Y ±0.25 m
(`mode2_play_y_half_m`) and spawn x ≤ 0.82 m (`mode2_spawn_x_max_m`, static camera
view); offline 80% of 30 cm/s seeds have a clear path. A seed with no path goes to `skipped.jsonl`, is not scored, and still counts toward `-n` (so ~16 scored per object at 0.3). **PROPOSED** bar: ≥ 18/20 per object at each speed; every failure has
a label; no "never reached the object".

## 2. M1 — learned fast tracker (TASKS 8–12)

From DESIGN_V3 §6 (error model, §2):

| Metric (pre-grasp, 3 seeds, same frames as HSV + Kalman) | Bar |
|---|---|
| position RMSE | ≤ 6.1 mm (σ_v 2 cm/s) — or ≤ 9.1 mm (σ_v 3 cm/s) |
| position p95 | ≤ 10 mm |
| velocity RMSE (10-frame CV fit) | ≤ 2–3 cm/s |
| speeds | 0, 10, 20, 30 cm/s, each passes on its own |
| distractors | look-alike, still (Mode 2) |
| full per-frame path, VLA on the same GPU | < 33 ms p95 |
| scope | seen objects only (unseen = TASKS 21) |

## 2b. Wrist tracking, handoff, identity, default-path regression (TASKS T1–T7, DESIGN_V3 §4.2)

All rows **PROPOSED** (nothing measured in Isaac yet). Commands:
[`SERVER_CHECKLIST_TRACKING.md`](SERVER_CHECKLIST_TRACKING.md).

| # | Gate | Test | Bar | Where to read it |
|---|---|---|---|---|
| W0 | **Default path unchanged** (run first) | `hsv_kalman` arm (`--track-mode kalman`, no new flags, **no `--filter-warmup-frames`**) vs a run of the pre-change code `185a22b`, same checkpoint / pointing head / cfg / seeds / speeds | **PROPOSED:** `conditioning`, `action_pos`, `gripper` arrays bit-identical (`np.array_equal`) in every `eval_model_v*_s*_cond.h5`. If two runs of `185a22b` itself differ (GPU physics), the bar becomes "no larger than the `185a22b` repeat difference" and that is written here | per-episode `_cond.h5` |
| W1 | **Wrist tracker accuracy** (M1-style) | `m1_fast_head.py --camera wrist --wrist-max-gap 0.20` on held-out episodes, frames with gap ≤ 0.20 m and a valid `point_box_wrist`, no GT aids | **PROPOSED:** same bars as M1 (DESIGN_V3 §6): position RMSE ≤ 6.1 mm (σ_v 2 cm/s) / ≤ 9.1 mm (3 cm/s), p95 ≤ 10 mm, velocity RMSE ≤ 2–3 cm/s, each speed on its own | m1 `report.json` |
| W2 | **Handoff timing** | per episode: first frame with `trk_handoff_state` = TRACK (2) vs the first frame of the last static hand-gated run before close (`trk_last_gated`) | **PROPOSED:** TRACK starts ≥ 10 frames before the static camera goes blind, in ≥ 95 % of episodes (no scorer script yet; read the `trk_*` columns of `_cond.h5`) | `_cond.h5` |
| W3 | **No blind gap** | `track.summary.max_blind_s` per episode | **PROPOSED:** ≤ 1 frame (1/30 s ≈ 0.033 s) in ≥ 95 % of episodes, i.e. `max_blind_p95_s` ≤ 0.034 | `summary.json` |
| W4 | **Identity** | `wrong_object_rate` (p̂ at close nearer a distractor than the target; Mode 2 cfg) | **PROPOSED:** each wrist arm ≤ the `hsv_kalman` arm on the same seeds (wrist must not add wrong locks); ≤ 5 % before any claim run. Expect W4 to fail while pointing has 18.56 % wrong-object init (`runs/pointing/seen_v1/report.json`) | `summary.json` |
| W5 | **Final error** | `est_err_at_close` per arm, same seeds | **PROPOSED:** report median / p95 per arm; a tracking arm (`cv` / `handoff`) replaces the default only if its p95 is lower than `hsv_kalman` and W0–W4 pass | `summary.json`, `summary_by_speed.json` |

Sample size: n = 20 per speed is a scout (no decision except "stop"); decisions need
n ≥ 80 per cell (AGENTS.md).

## 3. Claim gate (TASKS 14–16)

**Cells** (as `eval/run_b1_grid.py`): speed v ∈ {0, 10, 20, 30} cm/s × delay Δ ∈ {0, 100,
200, 300} ms = 16 cells. Seen = v ≤ 20 and Δ ≤ 200 (9 cells, train data only from these);
unseen = v = 30 or Δ = 300 (7 cells). n = 80 per cell (5 objects × 16 seeds), eval seeds
disjoint from training seeds.

| # | Claim | Test | Bar |
|---|---|---|---|
| C1 | Works everywhere | Foresight success per cell | ≥ 80% in every cell (foresight_plan.md, 2026-10-24) |
| C2 | Speed does not matter | per Δ row: S(v) − S(0) for v = 10/20/30 | **PROPOSED:** point drop ≤ 10 pp and 95% CI of the difference above −20 pp |
| C3 | Delay does not matter | per v column: S(Δ) − S(0) for Δ = 100/200/300 | **PROPOSED:** same as C2 |
| C4 | Unseen ≈ seen | mean unseen vs mean seen | within 10 pp (foresight_plan.md); **PROPOSED:** report the CI |
| C5 | Baselines fall off | (a) no forecast, (b) fixed 0.25 s look-ahead: success at v = 20/30 | **PROPOSED:** Foresight − baseline ≥ 20 pp with the 95% CI of the difference above 0 |
| C6 | Uses the forecast | shift test: hand follows a deliberate shift of p̂ | ratio 0.8–1.2 (foresight_plan.md) |
| C7 | Needs language + vision | swapped instruction, blank cameras | **PROPOSED:** swap → goes to the other object ≥ 80%; blank cameras → success drops ≥ 30 pp |
| C8 | Re-anchoring removes delay | re-anchor 30 Hz vs plan-rate only, Δ = 0–300 ms | **PROPOSED:** 30 Hz flat within C3 bar; plan-rate falls (DESIGN_V3 §2 prediction: 55 → 32%) |
| C9 | Error model holds | predicted vs measured success per cell | **PROPOSED:** report both; no pass bar (explanatory) |

Power note: at 80% success and n = 80 per cell, the 95% CI of a difference between two
cells is about ±12 pp, so a 10 pp claim needs the CI rule above (or larger n) to mean
anything.

## 4. Hardware (TASKS 18–19)

**PROPOSED:** conveyor at 3–4 speeds (5–30 cm/s), n ≥ 30 per speed, paired seeds across
methods, one delay-injection run; bar = C2 at the measured speeds.
