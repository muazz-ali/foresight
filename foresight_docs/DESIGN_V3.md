# Foresight design v3 (current contract)

Status: adopted 2026-12-03. Supersedes the "external token p̂ = p + v·Δ" design in
`foresight_plan.md` where they disagree. Task order: [`TASKS.md`](TASKS.md). Gates: [`GATES.md`](GATES.md).

## 1. Claim

If the robot plans its moves **relative to where the object will be**, re-anchors those
moves to a **fresh object estimate every frame**, and **moves at the object's speed**,
the grasp error no longer depends on object speed or network latency. Success at
20 cm/s and 300 ms equals success on a still object, within tracker accuracy and arm reach.

Not claimed as new (prior work, cite): predicting the future (AHEAD, Aegis, PAF-Grasp),
object-relative actions (SIDO), robot roll-forward (VLASH), stale-action dropping
(DynamicVLA), language-picked targets (AHEAD L+MO). Closest competitor to read:
DSDyn-VLA (arXiv 2609.39198).

## 2. Math (the proof the experiments must confirm)

Object `o(t) = p + v·t`; target `h* = p̂(τ) + d`; arm `ḣ = v̂ + K·(h* − h)`.
Error `e = h − (o + d)`:

```
ė = (v̂ − v) + K·(p̂ − o) − K·e        ⇒   e_ss = ε_p + δv / K
```

Object speed `v` cancels; only estimation errors remain.
Success (per axis Gaussian): `P = erf(w / (σ_e·√2))²`, `w = (80 mm − object width) / 2`.

Delay drops out with per-frame re-anchoring: the forecast that matters is always
`1/30 + 0.18 = 0.21 s` ahead (one frame + gripper close time), whatever Δ is.
Model prediction (10 frames, σ_p = 4 mm, w = 10 mm), to be confirmed by measurement:

| Δ | fresh state every frame | state only at plan time |
|---|---|---|
| 0 ms | 91.4% | 55.0% |
| 300 ms | 91.4% | 32.0% |

Frames needed (least squares = Cramér–Rao bound, σ_p = 4 mm, h = 1/30 s):

| frames | σ_v |
|---|---|
| 2 | 17.0 cm/s |
| 10 | 1.3 cm/s |
| 15 | 0.7 cm/s |

Estimating acceleration from frames makes forecasts 4–7× worse at the same frame count.

## 3. Architecture: two loops

**Slow loop (VLA, once per plan, ~0.2–1 s)**
1. Inputs, all from **one capture time t_c**: instruction, static + wrist frames,
   robot state, **Δ_est** (predicted delay; the true Δ is not known at t_c).
2. Robot state is **rolled forward** to `t_c + Δ_est` from the **arm targets actually sent**.
3. Outputs: a **pointing box** for the named object (feeds the fast tracker's crop and
   template), and 25 moves `d_k` + gripper `g_k`, each relative to `p̂(τ_k)`,
   `τ_k = t_c + Δ_est + k·h`.
4. Streamer: plays the move whose time has come; drops stale ones; absorbs `Δ − Δ_est`.

**Fast loop (every frame, 30 Hz)**
5. Per-frame object state `(p, v)`: **learned template-heatmap tracker** (~58k params) on a
   crop around the last estimate, template = the VLA's pointed crop, constant-velocity
   least-squares fit over **≥ 10 frames**. Scope: **seen objects**. Unseen objects or
   low confidence → **HSV + Kalman fallback** and re-point.
6. Forecast (fixed physics): `p̂(τ) = p + v·(τ − t)`. No acceleration fit; acceleration only
   as a known per-scene prior (e.g. gravity).
7. Re-anchor every frame: `target = p̂(now) + d_k`. Close when time-to-contact < close time.
8. Arm: DiffIK + velocity feed-forward `q̇* = J⁺·v̂` (filtered v̂), zero once held.

Learned: backbone, pointing, `d_k/g_k`, fast tracker. Fixed: roll-forward, forecast,
streamer, re-anchor, IK/feed-forward.

## 4. Timing rules (hard)

- One `t_c` for images, object state, robot state in every network input.
- The pack/forecast uses **Δ_est**; motions run at the **applied** Δ.
- Robot roll-forward from **sent** targets, not measured physics. “State at
  `t_c + Δ`” means the last command already executed *before* `t_c + Δ` (not the
  command that becomes due at that instant — that is label slot 0). When
  `Δ_est < h/2`, use the measured state at `t_c`.
- Labels: `d_k = u(t_c + Δ + k·h) − p(t_c + Δ + k·h)`, one Δ per sample shared by
  roll-forward, forecast and labels. Notation: `u` = end-effector command, `a` = acceleration.
- **Sim vs hardware roll-forward.** Eval often sets `Δ_est` = injected latency `L`,
  so `t_c + Δ_est` is “now” and every needed command is already in the sent log.
  On real async inference (hardware tier, TASKS P3), `t_c + Δ_est` is in the
  future: roll-forward must also include queued but not-yet-sent moves
  (VLASH-style). Do not treat the sim log-only roll as complete for deploy.

### 4.1 Data → label → runtime contract (2026-12-19)

One rule set shared by `policy/convert_h5.py`, `policy/transforms.py` and
`scripts/eval_policy.py`. Index `j` = a LeRobot frame = H5 row `j`.

1. **Alignment.** H5 row `i` logs images / object / proprio / `point_box` *after* step `i`,
   but `action_*[i]`, `gripper[i]` are the command planned *before* step `i` (from row
   `i−1`'s observation) and already executed. So the label of frame `j` is H5 action row
   `j+1`; the last row has no label and is dropped. Proprio gripper = `gripper[j]`
   (last command executed before capture), so state gripper ≠ label gripper.
2. **Demo filter.** Keep an episode only if collect says success **and**
   `eval/b1_success.py` (lifted + held 1 s + placed) passes.
3. **Two events** (`policy/relabel.py` `latch_hold_rows`). `H` = first row with
   `holding > 0.5` (hold confirmed; stays for the rest of the episode, release does not
   undo it). `L` = first row of the closed-gripper command run that contains `H`
   (anchor latch). Row `L`'s command is the first closed one, and obs row `L` is the first
   capture after it was sent; in the 2026-12-19 smoke `H − L = 6` in 688/688 demos and no
   demo has a second close attempt. `hold_anchor` = object position at row `L`,
   `latch_velocity` = object XY velocity at row `L`. Convert writes them with
   `frames_to_latch = L − j` and `frames_to_hold = H − j` (`HOLD_NEVER` if never held).
4. **State** = `[8 proprio | 5 cond | Δ_est]` (14). Δ is drawn per sample as `s` whole
   ticks, `s ∈ {0..6}` (0–200 ms, seen cells only), and the same `s` builds the cond,
   the roll-forward proprio and the labels (§4 above).
   **Hand XY input (2026-12-21).** The rolled proprio is the expert's previous command, so
   hand − p̂ predicts `d_0` (corr 1.00 for s ≥ 1). `action_v1` learned to repeat its hand
   (gain 0.47 on the finger axis); in closed loop at v = 0 that locked `d_k` at ≈ +15 mm
   (`tools/diag/close_bias.py`, `tools/diag/hand_copy_probe.py`). `--hand-xy-input`
   (`hand_xy_input` in `foresight_policy.json`, applied in train and eval by
   `policy.transforms.hand_to_model`): `all` (old), `none` (hand X, Y = 0 always: gain 0, but
   carry / place +10 mm offline, the hand is the held object there), `grasped` (X, Y = 0 while
   the gripper slot says open: also hides the hand after release, place stays +10 mm), `free`
   (X, Y = 0 while the object is free: train `frames_to_latch > 0`, runtime `HoldLatch` not
   latched at the plan's capture). Hand Z, quat and gripper always stay.
   **Chosen: `free` (training default).** Isaac Task 0, 20k steps, same 108 seeds per arm
   (`data/eval/pad_timing_v5_free_20k`, `_v3_hand_20k`): v = 0 closing-axis offset +10 → +3.7 mm
   for both; `handoff` success 69 → 90 (`free`) vs 78 (`all`) of 108, paired 16 vs 4 (sign test
   p = 0.012); `hsv_cv` 53 → 62 vs 71, 9 vs 18 (p = 0.12). The offline static p90 (17 vs 9 mm)
   did not predict closed loop. Residual +3.7 mm = arm tracking ≈ 2.7 (same in `action_v1`) +
   `d_k` ≈ 1, inside the 10 mm tolerance.
5. **Cond** (`cond_for_sample`). `j < L`: `p̂ = p_j + v_j·Δ` (XY), `p̂z` = object centre
   `p_j,z`, `v̂ = v_j,xy`. `L ≤ j < H`: `p̂ = hold_anchor`, `v̂ = latch_velocity` (the
   expert's close command still moves with the object, so the model must see v).
   `j ≥ H`: `p̂ = hold_anchor`, `v̂ = 0`. Noise on inputs only, never on `v̂` after `H`.
6. **Anchors / labels** (`anchors_for_chunk`). Slot `k` lands at row `m = j+s+k`.
   `m < L` (so also `j < L`): `a_k = p_j + v_j·(s+k)·h` (XY), `a_k,z = p_j,z`. Otherwise:
   `a_k = hold_anchor`. Label `d_k = u_m − a_k` (clean oracle, no noise).
7. **Runtime** (`HoldLatch`, no sim attach flag). While free: `a_k = p̂(now) + v̂·(τ_k − now)`
   every frame (re-anchor), feed-forward = live `v̂`. **L:** at the first capture after a
   closed gripper command was sent, latch anchor = tracked `p̂` and `v̂` at that capture
   (frozen); cond `(anchor, latched v̂)`, `a_k = anchor`, feed-forward = latched `v̂`.
   **H:** the newest closed command was sent ≥ close time after the first one of the run
   **and** the tracked object is ≤ 4 cm from the TCP; cond `(anchor, 0)`, feed-forward 0.
   If the gripper is commanded open before `H` (a miss), unlatch (anchor and `v̂` back to
   live tracking); after `H` nothing unlatches. In sim the latch lands on row `L` and the
   hold on row `H` (688/688); replay with GT tracking gives target and cond error
   ≤ 0.002 mm at Δ = 0/100/200 ms (`tools/diag/label_runtime_replay.py`).
   `p̂z` comes from the tracker/depth, never from sim GT or the expert's latch.
8. **Padding.** Chunk slots past the episode end are masked out of the loss
   (SmolVLA in LeRobot 0.3.3 reads `actions_id_pad`, the dataset writes `action_is_pad`).
9. **Splits.** Validation episodes come from houses never seen in training.

### 4.2 Static CV fit and wrist handoff (2026-12-19; parallel fusion removed 2026-12-20)

Status: **code done offline (S1–S5), Isaac-unverified.** Every number marked PROPOSED
below is a placeholder until measured (TASKS T4). Server checklist:
[`SERVER_CHECKLIST_TRACKING.md`](SERVER_CHECKLIST_TRACKING.md).

**Problem.** The hand covers the object in the static camera for the last
**median 20 frames = 0.667 s (p95 0.715 s)** before close; 72/72 evaluated episodes
were past the Kalman 0.5 s validity at close. While blind the tracker coasts, so the
error at close grows as `coast drift ≈ δv · T` (velocity error × blind time).
Example, arithmetic only: Kalman velocity p95 2.43 cm/s × 0.667 s ≈ 16 mm, the same size
as its measured final-frame p95 (17.87 mm). Also, the wrist pose logged until now was
wrong (`wrist_cam_z` constant in 688/688 recordings, median 349 mm off at close).

**Decision.**

| Part | Choice | Code |
|---|---|---|
| Wrist pose | Rebuild from the **post-step** TCP pose + fixed mount; never read Isaac's cached camera pose (`CameraCfg.update_latest_camera_pose` default False + pre-step read) | `interfaces/wrist_cam.py` |
| Cameras | **Static far, wrist near.** Wrist acquires when the object is ≤ 0.20 m from the TCP, or the static camera is hand-gated / has no point. States FAR → ACQUIRE → TRACK → LOST | `perception/wrist_measure.py` `WristHandoff` |
| Fit | **Weighted CV least squares over 10–15 static points** (`min_frames` 10, `max_frames` 15), full 2×2 covariances, real timestamps, no acceleration fit. Static camera only: wrist points are **never** fitted (§4.3) | `perception/cv_fit.py` `CVFit`, `--track-mode cv` |
| Gate | Mahalanobis χ²₂(99 %) = **9.21** per point; a stale / duplicate capture (t ≤ newest) is dropped, not double counted; re-init after 8 rejected-only frames | `CVFit.push` |
| Kalman | Today's default path and the baseline arm (`--track-mode kalman`) | `control/track_runtime.py` |
| Near the object | Sequential handoff, §4.3 (`--track-mode handoff`) | `TrackRuntime._handoff_frame` |
| Tracker | **Learned tracker primary, HSV fallback** per frame; re-point after 15 consecutive misses away from the hand | `perception/fast_head.py`, `--static-tracker learned` |
| Templates | **One template per camera** instance; static and wrist never share. Only a hue histogram goes from static to wrist (identity check) | `LearnedTracker`, `seed_identity` |
| Covariance | Per point: pixel (J σ² Jᵀ / conf²) + calibration + robot pose + timing + plane height. **Low confidence inflates the pixel term** | `measurement_cov`, `wrist_meas_cov` |

Why CV fit, not Kalman: on the same HSV points (72 episodes, 5 unseen houses) the
10–15 frame CV fit beat `CVKalman` at the last frame before close (median 3.29 vs
5.08 mm, velocity p95 1.31 vs 2.43 cm/s). Why the wrist offset is used relative (object −
TCP), never as a world point: a static↔wrist calibration offset goes straight into world
error (offline: 3 mm offset → 3 mm world error); the relative offset measured by the wrist
does not depend on where the world thinks the arm is.

**Removed 2026-12-20:** the parallel static+wrist fusion (`perception/fusion.py`
`DualCamFuser`, same-instant merge, `--track-mode fusion`), the bounded wrist servo
(`--wrist-servo`), the Kalman-velocity arm (`--velocity-source kalman`) and launcher arms
`dual_*`. Replaced by the sequential handoff (§4.3). Mode `fusion` is now `cv` (static
only); a noise file key `fuser` is now `fit` (an old key raises an error, never a silent miss).

**Error budget.** Same law as §2, `e = ε_p + δv / K`, but near close **ε_p is now the
wrist error** (wrist sees the object at ~0.3–0.8 mm/px) instead of a coasting static
estimate, and the coast term `δv · T` disappears when the wrist keeps supplying fresh
offsets (§4.3).

**Wrist tilt (option removed 2026-12-20).** `wrist_camera.tilt_deg` used to pitch the wrist
view toward the pinch point (default 0). The option is gone: the mount is the yaml
`quat_wxyz`, and a config with `tilt_deg` ≠ 0 is refused (`WristMount.from_cfg`). History: At tilt 0 the object centre sits
near pixel (240, 326) just before close, 34 px from the bottom edge, with only 15 mm
geometric margin. 15–25° is the candidate band, **to be tested in Isaac** (finger
occlusion is not in the geometry numbers).
**2026-12-20 (Isaac renders, last frames):** at 0 / 15 / 25° about 70 % of the object
is visible between the pads in every case. Tilt moves the object toward the image centre,
but the white hand body enters the bottom of the view and hides the same part the image
edge cut at 0°. The edge-margin gain above ignored the hand body: **no visibility gain**.
**Decision: keep tilt 0** (no new data / retraining, the image-edge cut is exactly known
for the truncation correction, and a tilted mount needs a hand-body mask). Check on
existing H5s: `point_wrist_visible_frac` over the last 20 pre-close frames, tilt 25
collection vs tilt 0 data; do not mix tilt-25 demos into tilt-0 training.

**What this does NOT solve.** Wrong-object initialisation. Gating cannot fix it: once the
window locks onto the wrong object, the right one is the "outlier". Measured pointing
(`runs/pointing/seen_v1/report.json`): multi-object pointing 70.95 %, centre inside the
target box 38.66 %, correct tracker init after snap 61.27 %, **wrong-object init 18.56 %**,
egg HSV init hit 1.67 % with the GT box. That is the pointing head's / re-point's job.

### 4.3 Sequential handoff: static gives (p, v), wrist only aligns (2026-12-20)

Status: **code done offline (`--track-mode handoff`), Isaac-unverified.** Replaced the
parallel fusion (removed, §4.2): the two cameras are **never merged**.

| Phase | What runs | Rule |
|---|---|---|
| Far | Static only | Same weighted CV fit (10–15 points) → p, v |
| Freeze | — | At the first wrist TRACK frame with a full fit window, or the first static hand-gate frame. **No static point is used after it** (the hand starts covering the object → biased centroids, then blind). p̂(t) = p_f + v_f (t − t_f) |
| Near | Wrist = alignment only | Each wrist hit: object in the robot's own frame, ee(t_i) + rel_i (hand chain only, robot translation error cancels). Anchor = mean over the last 0.10 s of [ee(t_i) + rel_i + v_f (t − t_i)]; replaces p̂ XY for re-anchor, latch **and the policy's conditioning** (so the policy and the arm see the same object); clipped to 30 mm around the static forecast (a larger jump = wrong object). Feed-forward stays v_f |
| Close | Wrist final verdict | The policy's first close waits (≤ `--close-gate-max-wait`) until (XY) a wrist hit ≤ 0.07 s old says ‖(p_w − ee) + (v_f − v_tcp)·t_close‖ ≤ **w = 10 mm** with t_close = `gripper_close_time_s` (0.180), and (Z) the wrist depth between the fingertips ≤ pinch depth − 5 mm (object top above the pinch line; pinch depth 103.4 mm on the fixed mount, expert grasps 10 mm below the top). The verdict only holds a close, it never triggers one: *when* stays the policy's `g_k` |
| Miss | Static back | Wrist not tracking + static measuring (not gated) for 3 frames → unfreeze, the static fit resumes |

Why it should beat static-only (arithmetic, same law `e = ε_p + δv/K`):
static only coasts the blind 0.667 s, `3.3 mm + 1.31 cm/s × 0.667 s ≈ 12 mm`, measured
p95 13.50 mm (§4.2) > w. Here the coast is replaced by a fresh wrist offset every frame, so
the δv·T term becomes δv × (age of the newest hit ≈ 1 frame) and the robot↔camera
calibration cancels (relative measurement). Remaining near-close terms: wrist pixel noise
(5.22 px × 0.10 m / 240 px ≈ 2.2 mm), controller lag δv/K, drift during the 0.18 s close.
Offline (`tests/test_track_runtime.py`, synthetic renders): 5 mm robot bias cancels to
< 1 mm; with a 2 cm/s static velocity error the frozen forecast drifts δv·t while the
wrist anchor stays < 1.5 mm. Offline Monte Carlo (400 episodes per speed, static σ 3 mm +
2.03 mm rig offset, wrist 5.22 px at 0.2→0.1 m, 2 mm robot bias, wrist TRACK 6 frames
before a 20-frame static blind; synthetic, not a gate): error at close, frozen static
forecast median 7.0–7.6 / p95 14.4–15.0 mm (72–78 % within 10 mm) vs handoff anchor
median 1.3–1.4 / p95 2.8–2.9 mm (100 % within 10 mm), flat over 0.1–1.0 m/s.
Re-run after the 2026-12-20 cleanup (`tests/test_track_runtime.py` renders, 40 episodes,
3 mm robot bias σ, 1 cm/s static velocity error σ, TCP-relative error over the last 10 align
frames): anchor median 0.69 / p95 2.34 mm vs frozen static 16.5 / 32.3 mm; 40/40 reach a
verdict ok; 0 static pushes while frozen. Launcher arm: `handoff`.

**Logging (debug order: phase → freeze → wrist → align → verdict).** Per frame (H5 `trk_*`,
code tables in meta `track` via `codes_meta()`):
`handoff_phase` (`PHASE_CODES`: static_fit / frozen_wait_wrist / align / latched),
`freeze_code` (`FREEZE_CODES`: why live or frozen this frame, e.g. `live_window_short`,
`freeze_wrist_track`, `frozen_unfreeze_pending`), `freeze_age_s`, `unfreeze_count`,
`fit_pushed` / `static_ignored` (frozen ⇒ 0 / 1: the no-static-after-freeze guarantee),
`fit_*` (window, accepted, d², flags), `wrist_*` (state, reason code, pixel, gate, depth,
`wrist_rel_x/y`, `wrist_meas_x/y` = ee + rel), `align_*` (hits, hit age, spread, correction
before the clip, clipped, error now and one close time ahead), `anchor_code`,
`verdict_code` (`VERDICT_CODES`: the first failing check), `finger_depth_m` vs
`verdict_depth_thr_m`. Per episode (`track.summary`): freeze time / reason / window,
unfreezes, `n_static_ignored`, `n_fit_push_frozen` (**must be 0**; eval logs an ERROR
otherwise), align / clip counts, verdict-ok frames, phase / freeze / verdict histograms and a
`timeline` of events (`first_wrist_hit`, `freeze`, `align_start`/`align_stop`,
`first_verdict_ok`, `unfreeze`, each with its numbers; also on logger `foresight.track`).
The eval close gate writes every held frame + the outcome (`hold` / `pass` / `timeout`)
with the verdict inputs to `track.valid_close_log`, and one INFO line per handoff episode.
Debug report: `tools/diag/wrist_track_error.py`.

**Real-robot caveat.** The Z verdict reads the wrist depth at ~0.09–0.12 m; the D405 is
unreliable in its last ~7 cm (`interfaces/grasp_height.py`). Fine in sim; on hardware
check the depth at the pinch range or use `verdict_top_margin_m=None` (XY verdict only).

### 4.4 Acceleration: not estimated (2026-12-20)

Scenes move at constant velocity in a straight line (`sim/motion.py`), so the true
acceleration is 0 and fitting one only adds noise. The noise is a hard floor
(Cramér–Rao): no estimator (least squares, Kalman, network) beats it, because the second
derivative of noisy positions amplifies noise ∝ σ / T². Constant-acceleration least
squares, static point noise σ = 3 mm, 30 Hz (computed, `numpy`):

| Window | σ_a | Extra error after 0.667 s (½ σ_a T²) | σ_v CV → CA |
|---|---|---|---|
| 10 frames (0.33 s) | 0.235 m/s² | 52 mm | 9.9 → 36.6 mm/s |
| 15 frames (0.5 s) | 0.084 m/s² | 19 mm | 5.4 → 20.3 mm/s |
| 20 frames | 0.041 m/s² | 9 mm | 3.5 → 13.4 mm/s |
| 30 frames (1 s) | 0.015 m/s² | — | — |
| 45 frames (1.5 s) | 0.005 m/s² | — | — |
| 15 frames at 60 Hz (same 0.5 s → 30 points) | 0.059 m/s² | — | — |
| 15 frames, σ = 1 mm | 0.028 m/s² | — | — |

Levers, strongest first: a longer window (σ_a ∝ T^-2.5 at fixed rate), less pixel noise
(∝ σ), a higher frame rate (∝ 1/√n at fixed T), a physics prior (fit one parameter, e.g.
friction μ, instead of a free 2-D a). If the claim is ever extended to accelerating
objects (TASKS 22): fit CV and CA and use CA only when |â| > 3 σ_a (model selection), so
a = 0 pays no noise. With the §4.3 handoff the static forecast is only needed until the
wrist takes over, which shortens the horizon over which an unmodelled a matters.

## 5. Measured so far

| item | result | source |
|---|---|---|
| fast tracker compute (RTX 4090) | 0.19 ms + GRU 0.06 ms median | `data/diag/fast_head_latency.json` |
| M1 smoke, 20 cm/s, seen objects, pre-grasp | learned 0.68–1.02 mm pos RMSE, 0.21–0.28 cm/s vel; HSV 2.2–2.6 mm | `data/diag/m1_fast_head_mixed/report.json` |
| M1 unseen object (egg→kiwi) | learned FAIL ~104 mm; HSV ~2.2 mm | parked (TASKS 21) |
| M1 image stress | ~1.75 mm, under 6.1 mm | agent report |
| expert lock v1 | 1273/1280 (99.45%) | tag `expert-lock-v1` |
| **§4.2 tracking, 2026-12-19** (server agent on recordings at `185a22b` unless noted) | | |
| wrist pose bug | `wrist_cam_z` constant in 688/688 recordings, median 349 mm off at close; cause `update_latest_camera_pose` False + pre-step read; fixed by post-step ee pose + mount | server agent, 688 recordings |
| object in wrist view just before close (tilt 0) | centre near pixel (240, 326), 34 px from the bottom edge | server agent, geometry |
| geometric margin around the centre (not rendered) | 0° 15 mm · 15° 54 mm · 25° 78 mm · 32° 91 mm; at 25° all 688 initial target centres inside the wrist image | server agent, geometry |
| TCP pinch pixel row v (new math) | ≈ 331 (0°) · 254 (15°) · 210 (25°) · 180 (32.2°) | parent check of `interfaces/wrist_cam.py` |
| hand blinds the static camera | median 20 frames = 0.667 s before close, p95 0.715 s; 72/72 episodes past the Kalman 0.5 s validity at close | server agent, 72 episodes |
| final frame before close, CVKalman (HSV points) | median 5.08 mm, p95 17.87 mm, vel p95 2.43 cm/s, 51/72 ≤ 10 mm | server agent, 72 eps / 5 unseen houses |
| final frame before close, 10–15 frame CV fit (same points) | median 3.29 mm, p95 13.50 mm, vel p95 1.31 cm/s, 63/72 ≤ 10 mm; moving objects median 6.34 (Kalman) vs 2.82 mm (CV) | same |
| egg | 15 egg episodes: HSV did not initialise | same |
| pointing | multi-object 70.95 %; centre in target box 38.66 %; correct tracker init after snap 61.27 %; wrong-object init 18.56 %; egg HSV init hit 1.67 % with GT box | `runs/pointing/seen_v1/report.json` |
| fuser Monte Carlo (fusion removed 2026-12-20; history) (synthetic, 300 runs, 0.2 m/s, static σ 4 mm, wrist σ 0.5 mm, static blind last 20 frames) | with wrist: final error median 0.28 mm, p95 0.62 mm, valid; without wrist: median 7.7 mm, p95 16.1 mm, coast 0.667 s, invalid; 3 mm static↔wrist calibration offset → 3 mm world error | parent, offline (not a gate) |

## 6. Gates

- **M1 (fast tracker):** pre-grasp position RMSE ≤ 6.1 mm (σ_v 2 cm/s) / ≤ 9.1 mm (3 cm/s),
  p95 ≤ 10 mm, velocity RMSE ≤ 2–3 cm/s, at 0/10/20/30 cm/s with distractors, 3 seeds,
  same frames as HSV; full per-frame path < 33 ms p95 with the VLA running.
- **Claim:** gate table committed before any claim eval; n ≥ 80 per cell; 95% CIs.
- **Wrist / handoff / identity / default-path regression (§4.2):** all PROPOSED, see
  [`GATES.md`](GATES.md) §2b.

## 7. Scope and non-goals

In: one moving target, still distractors, low fruit + cubes, constant velocity.
Out (state as limitations): several moving objects, chaotic contacts, unseen objects
for the learned tracker (until TASKS 21), tall / tip-prone objects (beer, bottle).
No latent world model, no new generative head, no DynamicVLA at runtime.
