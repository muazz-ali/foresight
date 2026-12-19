# Foresight remaining tasks (priority order)

Design contract: [`DESIGN_V3.md`](DESIGN_V3.md). As of 2026-12-03.
Each tier must finish before the next, because it changes what gets recorded or trained.
Start with items 1–3 as one code change; item 4 in parallel.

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
