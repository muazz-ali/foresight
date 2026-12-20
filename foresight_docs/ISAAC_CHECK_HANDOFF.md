# Isaac check: sequential handoff (2026-12-20 cleanup)

Short go / no-go list for the first Isaac run after the 2026-12-20 cleanup. The cleanup removed
parallel fusion, the wrist servo, the Kalman-velocity arm, wrist tilt and the wrist `too_close` rule;
it renamed mode `fusion` to `cv` and added handoff logging.
The full procedure is [`SERVER_CHECKLIST_TRACKING.md`](SERVER_CHECKLIST_TRACKING.md); the step numbers below point there.
Gate numbers come from [`DESIGN_V3.md`](DESIGN_V3.md) §4.2–4.3 and [`GATES.md`](GATES.md).
Everything below is **offline-verified only** (pytest + synthetic renders), never run in Isaac.

| # | Check | How | Pass | Stop |
|---|---|---|---|---|
| 1 | Tests with torch + cv2 | Checklist Step 1 (`tests/test_cv_fit.py` replaces `test_fusion.py`) | all pass, 0 skipped | any fail / skip |
| 2 | Old config refused | `sim/cfg/*.yaml` and any local yaml: no `wrist_camera.tilt_deg` ≠ 0; a noise file uses key `fit` (not `fuser`) | starts cleanly | `ValueError` naming tilt / `fuser` → fix the file, not the code |
| 3 | Wrist pose + label in Isaac | Checklist Step 3 (fixed mount, `run_mode2.py --save-images`) | `wrist_cam_z` moves; red box on the target in the last frames; expert success unchanged | box off / mirrored |
| 4 | Default path unchanged (W0) | Checklist Step 7 | `conditioning`, `action_pos`, `gripper` identical to pre-change (or ≤ run-to-run noise) | larger difference |
| 5 | Handoff smoke | `ARMS="handoff" TRIALS=1 SPEEDS="0.20" DEBUG=1 bash eval/launch_tracking_ablation.sh` | no traceback; log has a `handoff episode seed=…` line; `track.summary.timeline` has `first_wrist_hit` → `freeze` → `align_start` | traceback, or no `freeze` event |
| 6 | Leak guard | episode meta `track.summary` | `n_fit_push_frozen` = 0 and no `handoff invariant broken` ERROR in the log | any > 0 |
| 7 | Freeze source | `freeze_reason` per episode (`summarize_tracking.py` column `freeze@wrist`) | mostly `wrist_track` (the wrist took over before the static blind, median 0.667 s) | `freeze@wrist` = 0 → wrist acquires too late (`trk_wrist_reason_code`, `handoff_gap_m`) |
| 8 | Close verdict | `verdict ok` rate, `close_gate_timeout_rate`, `track.valid_close_log` | verdict ok > 0; timeouts explained by `verdict` (`misaligned` / `too_high` / `no_depth` / `stale` / `clipped` / `no_wrist`) | verdict ok = 0 (every close timed out) |
| 9 | Height verdict | `trk_finger_depth_m` vs `summary.verdict_depth_m` (pinch 0.1034 m − 5 mm) | `too_high` rare | `too_high` dominates → compare grasp height before touching `verdict_top_margin_m` |
| 10 | Scout, same seeds | Checklist Step 9b: `ARMS="hsv_kalman hsv_cv handoff" TRIALS=20`, then `summarize_tracking.py … --common-seeds --blind-from-h5` | `anchor@close` p95 below `hsv_cv` `est_err_at_close` p95; success not lower | n = 20 is a scout only: claims need n ≥ 80 per cell |

Debugging one bad episode: checklist Step 9b, "Debugging one bad episode" (log line → timeline →
per-frame codes → `tools/diag/wrist_track_error.py`).

Known untested paths (checklist "Known residual risks"):
- the cv2 `WristBlobTracker`, which is the launcher default;
- the torch learned tracker;
- every noise default, all of which are placeholders.
