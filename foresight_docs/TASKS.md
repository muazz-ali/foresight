# Foresight remaining tasks (priority order)

Design contract: [`DESIGN_V3.md`](DESIGN_V3.md). As of 2026-12-03.
Each tier must finish before the next, because it changes what gets recorded or trained.
Start with items 1–3 as one code change; item 4 in parallel.
2026-12-19: tracking items T1–T8 (below P0) come before any large collection.

## P0: before the dataset collection

- [x] 1. Commit the server-side fixes: fps 30, timestamp guard, d_k/anchor logging, tests,
  M1 script changes (explicit splits, pre-grasp cut).
- [x] 2. Timing of the inputs: one capture time t_c for everything the network reads;
  Δ_est is the input, not the true Δ; robot state rolled forward from the arm targets
  actually sent.
- [x] 3. Motion model: constant velocity, ≥ 10-frame history, no acceleration from frames
  (`perception/cv_window.py`, `tests/test_cv_window.py`).
- [ ] 4. Mode 2 scene: one moving target (0–30 cm/s: 30 dropped 2026-12-15, restored 2026-12-19 with a Mode-2 Y band ±0.25 m → 80% of seeds fit offline; needs the Isaac smoke), still look-alike distractors, cubes +
  5 low fruit; drop beer and bottle. **Code done** (`sim/mode2_layout.py`, `sim/scene.py`,
  `sim/mode2_cfg.yaml`, `scripts/run_mode2.py --speeds`); **needs the Isaac smoke** in GATES §1.
- [ ] 5. VLA pointing output. **Label done:** `point_box` logged in collect →
  `observation.pointing` in convert (`PinholeCamera.project_box`). **Left:** the pointing
  head on SmolVLA (verify the LeRobot API on the server first, per AGENTS.md).
- [ ] 6. Re-lock the expert (`expert-lock-v2`) on the final sim code; C30 waiver in `LOCK.txt`.
  **Prepared:** procedure + `--c30-waiver` flag in GATES §1; launcher imports fixed.
  **Left:** the Isaac run.
- [ ] 7. Commit the gate table before any claim eval. **Drafted:** [`GATES.md`](GATES.md);
  **left:** a human confirms every PROPOSED row.

## P0/P1-T: static → wrist tracking (added 2026-12-19, DESIGN_V3 §4.2)

Code S1–S5 is **done offline, Isaac-unverified** (pytest only, no Isaac run yet):

| Stage | What | Files | State |
|---|---|---|---|
| S1 | Wrist pose from post-step ee pose + mount (fixed; the tilt option was removed 2026-12-20); new H5 fields `wrist_cam_pos_w`, `wrist_cam_quat_wxyz`, `wrist_capture_t`, `point_box_wrist`, `point_wrist_valid`, `point_wrist_depth_m`, `point_wrist_visible_frac` (with images), meta `calibration` | `interfaces/wrist_cam.py`, `sim/collect.py`, `sim/scene.py` | done-offline / Isaac-unverified |
| S2 | Static weighted CV fit (10–15 points), χ² gate, stale-capture drop (the dual-camera merge was removed 2026-12-20) | `perception/cv_fit.py` | done-offline / Isaac-unverified |
| S3 | Wrist measurement, finger mask, identity, handoff state machine | `perception/wrist_measure.py` | done-offline / Isaac-unverified |
| S4 | Per-frame runtime + eval flags + ablation launcher / summary (servo removed 2026-12-20) | `control/track_runtime.py`, `scripts/eval_policy.py`, `eval/launch_tracking_ablation.sh`, `eval/summarize_tracking.py` | done-offline / Isaac-unverified |
| S5 | Learned tracker at runtime (confidence, per-camera template, scale-normalised crop); m1 no-GT flags | `perception/fast_head.py`, `perception/fast_head_model.py`, `tools/diag/m1_fast_head.py` | done-offline / Isaac-unverified (torch path never executed) |
| H1 | Sequential handoff (`--track-mode handoff`, DESIGN_V3 §4.3): static CV (p, v) frozen at the wrist takeover / hand gate; wrist = alignment + close verdict (XY ≤ 10 mm at close completion, Z from finger depth); unfreeze after a miss. 2026-12-20: parallel fusion / servo / Kalman-velocity arm / tilt removed; end-to-end logging (phase, freeze, align, verdict codes + event timeline, DESIGN_V3 §4.3) | `control/track_runtime.py`, `interfaces/wrist_cam.py` (`pinch_depth_m`), `scripts/eval_policy.py`, launcher arm `handoff` | done-offline / Isaac-unverified |

Short Isaac go / no-go list for the handoff: [`ISAAC_CHECK_HANDOFF.md`](ISAAC_CHECK_HANDOFF.md).

Do these in order; each is a step of
[`SERVER_CHECKLIST_TRACKING.md`](SERVER_CHECKLIST_TRACKING.md).

- [ ] T1. **Verify the wrist pose fix in Isaac**: new recordings have a moving
  `wrist_cam_z`, and `point_box_wrist` drawn on the wrist RGB sits on the object.
- [x] T2. ~~Tilt smoke at 15° / 25°~~: done 2026-12-20 (no visibility gain), tilt option removed.
- [ ] T3. **Small collect with the new wrist fields** (`--save-images`, fixed mount).
- [ ] T4. **Measure the noise parameters** (all defaults are placeholders): `uv_bias_px`,
  `pix_sigma`, `centroid_dz_m`, `calib_sigma`, `z_sigma` (wrist and static), identity
  thresholds `id_thresh` / `id_track_thresh`, `min_visible` / `init_min_visible`, finger
  mask extents (`FINGER_BOX_TCP_M`), `margin_px` / `handoff_gap_m`, `lost_after`; learned
  `min_score`. Write them into one `--track-noise` file.
- [ ] T5. **M1 without GT aids**, static and wrist (`m1_fast_head.py --seed-from pointing_box
  --plane-z box --repoint-every 0 --report-confidence`; wrist `--camera wrist`).
- [ ] T6. **Tracking ablation**: scout n = 20, then n ≥ 80 for the arms that survive
  (`eval/launch_tracking_ablation.sh`). First the default-path regression gate (GATES §2b).
- [x] T7. ~~Wrist servo comparison~~: servo and `dual_*` arms removed 2026-12-20.
- [x] T7a. **Pad-timing sweep (before T7b)** (done 2026-12-21; `free` hand input chosen, DESIGN_V3 §4.1.4): every Mode 2 object × speed, `hsv_cv` + `handoff`,
  `--force-target`; `tools/diag/pad_timing.py` gives when the object is centred / between the
  pads vs the first close and what each camera had then (ISAAC_CHECK_HANDOFF Task 0). The
  first smoke lost the wrist 2 s before the close (`margin`, 25° noise file on the fixed
  mount): redesign the static→wrist switch from these numbers.
- [ ] T7b. **Sequential handoff vs static only**: `handoff` vs `hsv_cv` vs `hsv_kalman` on the
  same seeds (`--common-seeds`); check freeze-by-wrist rate, verdict-ok rate, close-gate
  timeout rate, anchor error at close (checklist Step 9b).
- [ ] T8. **Only then the expensive collection** (TASKS 8 at full size, TASKS 14).

## P1: finish the M1 gate on seen objects

- [ ] 8. Record M1 data at 0/10/20/30 cm/s, with distractors, ~50–100 episodes.
- [ ] 9. Re-run M1: pre-grasp, 3 seeds, same frames as HSV; pass bars in DESIGN_V3 §6.
- [ ] 10. Velocity comparison on the same frames for learned and HSV.
- [ ] 11. Full per-frame path latency (camera → crop → net → GRU) with the VLA on the same GPU; p50/p95.
- [ ] 12. Confidence check + fallback to HSV + Kalman and re-point.

## P2: build and run the claim

- [ ] 13. Fast tracker in the eval loop: per-frame re-anchor from its p, v; feed-forward from its v.
- [ ] 14. Collect (seen cells, success only, separate seeds, store τ₀); train Foresight.
- [ ] 15. Baselines, same data and seeds: (a) no forecast, (b) fixed 0.25 s look-ahead,
  (c) forecast + absolute actions, (d) HSV + Kalman per frame, (e) VLASH-style roll-forward only.
- [ ] 16. Experiments: speed × delay grid incl. unseen cells (n ≥ 80); 2³ alignment ablation;
  re-anchor rate sweep 0/5/10/30 Hz; injected delay 0–300 ms; instruction swap, blank
  cameras, zero state head; mean-offset and scripted-catch baselines; predicted bound vs measured.
- [ ] 17. Read DSDyn-VLA; fix the claim wording against it.

## P3: hardware and paper

- [ ] 18. Hardware: robot, GPU, cameras on one clock, conveyor 5–30 cm/s.
- [ ] 19. Real runs: 3–4 speeds, n ≥ 30 per speed, one delay-injection run.
- [ ] 20. Paper (RA-L or CoRL) with limitations.

## Later (parked)

- [ ] 21. Unseen-object generalization for the learned tracker: diagnose egg→kiwi
  (open- vs closed-loop), multi-object crops + wrong-template samples, pretrained
  ResNet-18 features (0.69 ms measured), leave-one-object-out.
- [ ] 22. Acceleration scenes, only if the claim extends beyond constant velocity.
