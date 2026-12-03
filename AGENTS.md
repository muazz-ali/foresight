# AGENTS.md — Foresight lab contract

How humans and Cursor agents work in this repo.

## Project in one line
Relative moves + per-frame re-anchor + velocity feed-forward → grasp that does not care about object speed or network delay (within tracker accuracy). Contract: `foresight_docs/DESIGN_V3.md`. Task order: `foresight_docs/TASKS.md`. Isaac tips: `ppt.md` (launch / cameras / step loop only).

## Ownership
**Scene, scripted expert, success rules, and demo recording live in this repo (`sim/`, `scripts/`).** Do not depend on DynamicVLA at runtime. Wrapping their pick controller topped out ~40% — do not go back to that.

## External dependencies
| Path | Role |
|---|---|
| `~/Desktop/IsaacLab` | Symlink → `muazzam/IsaacLab`. Editable Isaac Lab install. Verify APIs here. |
| `ppt.md` | Headless AppLauncher / camera / step-loop facts only. |
| `~/Desktop/muazzam/{objects,scenes}` | USD meshes (read). |
| `~/Desktop/muazzam/DynamicVLA` | Optional *read-only* tips for launch. **Not** our state machine or success latch. |
| `~/Desktop/muazzam/IsaacLab` | Canonical Isaac Lab tree. |

Conda: `dynamicVLA_isaac` for sim; separate env for training. Never mix.

**Import rule:** try any outside module once before wiring it in. Fix breaks first.

## Suggested layout (create only when needed)
```
interfaces/     # shared object message + timing helpers
sim/            # Isaac scene, OUR scripted expert, recording
perception/     # fast tracker + HSV fallback + CV fit
policy/         # SmolVLA pointing + relative d_k/g_k
control/        # streamer, roll-forward, re-anchor, DiffIK + v̂ feed-forward
eval/           # M1 + claim gates
scripts/        # launchers only (run_*, train_*, launch_*)
tests/          # pytest
tools/diag/     # one-off probes / sanity checks
collection/     # stale dumps — do not import at runtime
foresight_docs/ # DESIGN_V3, TASKS (contract)
```
Do not invent more top-level packages. Put leftovers in `collection/`.

## Workstreams
Tag every subagent Task with `WORKSTREAM: <tag>`.

| Tag | Deliverable | Gate focus |
|---|---|---|
| `sim-scene` | Mode 2 scene + Foresight expert + logging (one mover, still distractors) | P0 expert lock |
| `perception` | Learned fast tracker → HSV fallback; ≥10-frame CV `(p,v)` | M1 |
| `policy` | Pointing + relative `d_k`/`g_k`; Δ_est; one `t_c` | Claim collect/train |
| `control` | Streamer, roll-forward from sent targets, re-anchor, DiffIK + `v̂` FF | Claim loop |
| `eval` | M1 RMSE/latency; claim grid; **policy** labels (`never-glued / …`). n=20 scout; n≥80 to claim | M1, claim |
| `explore` | Read-only investigation | — |

### Handoff checklist
1. Own only your directory (+ agreed interface files).
2. Preserve `position, velocity, covariance, timestamp, valid`.
3. Return: what changed, how verified, residual risks.
4. Follow `TASKS.md` order — do not skip tiers.
5. Do not reintroduce DynamicVLA as the expert.

## Parallelism
- Independent workstreams → launch in parallel.
- Shared interface change → one owner, others wait or read-only.
- Parent merges; parent runs the gate checklist.

## Non-negotiables
- No hallucination of Isaac APIs — verify in `ppt.md` / IsaacLab source.
- Prefer few lines + off-the-shelf libs over new frameworks.
- Never commit unless a human asks.
- Stop on red gates; diagnose before adding complexity.
- Runtime code path must work from this repo without DynamicVLA on `PYTHONPATH` for the state machine.
- Quote gate numbers from `DESIGN_V3.md`, not memory.
