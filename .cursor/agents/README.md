---
name: README
model: inherit
---

# Foresight Cursor agents — quick roles

Use with Task tool. Always include `WORKSTREAM: <tag>` in the prompt.
Contract: `foresight_docs/DESIGN_V3.md`. Order: `foresight_docs/TASKS.md`.

## sim-scene
In-repo Isaac scene, cameras, **Foresight** scripted expert (stage ids 0–8), Mode 2 collection.
Read: `DESIGN_V3.md`, `ppt.md` (connect only), `.cursor/rules/15-own-the-stack.mdc`.
Do **not** drive episodes through DynamicVLA `PickPlaceStateMachine` / `simulate`.
Drop beer/bottle; one mover + still distractors.

## perception
Learned template-heatmap tracker (seen objects) → HSV + Kalman fallback + re-point.
Constant-velocity fit ≥ 10 frames. Same `(p,v,…)` interface as oracle. Gate **M1**.
No acceleration from frames. Unseen-object work is parked (TASKS 21).

## policy
SmolVLA: pointing box + relative `d_k`/`g_k`. One `t_c`; input **Δ_est**; labels vs `p̂(τ_k)`.
Do not revive the old external 5-number pack as the claim path. No latent world model.

## control
Streamer (drop stale), robot roll-forward from **sent** targets, per-frame re-anchor,
DiffIK + filtered `v̂` feed-forward, time-to-contact close. Fixed physics — not learned.

## eval
M1: pre-grasp RMSE vs HSV on same frames; path latency with VLA on. Claim: committed gate
table first; n=20 scout; **n≥80** + 95% CIs to claim. Policy labels only on `{0,4}` glue.

## explore
Read-only. Paths + citations only. DynamicVLA skims are fine; do not propose re-wrapping their SM.
