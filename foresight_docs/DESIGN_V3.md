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

## 5. Measured so far

| item | result | source |
|---|---|---|
| fast tracker compute (RTX 4090) | 0.19 ms + GRU 0.06 ms median | `data/diag/fast_head_latency.json` |
| M1 smoke, 20 cm/s, seen objects, pre-grasp | learned 0.68–1.02 mm pos RMSE, 0.21–0.28 cm/s vel; HSV 2.2–2.6 mm | `data/diag/m1_fast_head_mixed/report.json` |
| M1 unseen object (egg→kiwi) | learned FAIL ~104 mm; HSV ~2.2 mm | parked (TASKS 21) |
| M1 image stress | ~1.75 mm, under 6.1 mm | agent report |
| expert lock v1 | 1273/1280 (99.45%) | tag `expert-lock-v1` |

## 6. Gates

- **M1 (fast tracker):** pre-grasp position RMSE ≤ 6.1 mm (σ_v 2 cm/s) / ≤ 9.1 mm (3 cm/s),
  p95 ≤ 10 mm, velocity RMSE ≤ 2–3 cm/s, at 0/10/20/30 cm/s with distractors, 3 seeds,
  same frames as HSV; full per-frame path < 33 ms p95 with the VLA running.
- **Claim:** gate table committed before any claim eval; n ≥ 80 per cell; 95% CIs.

## 7. Scope and non-goals

In: one moving target, still distractors, low fruit + cubes, constant velocity.
Out (state as limitations): several moving objects, chaotic contacts, unseen objects
for the learned tracker (until TASKS 21), tall / tip-prone objects (beer, bottle).
No latent world model, no new generative head, no DynamicVLA at runtime.
