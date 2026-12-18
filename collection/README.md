# Collection — one-off / stale dumps

Not part of the live stack. Keep product code in `sim/`, `policy/`, `control/`,
`perception/`, `eval/`, `interfaces/`, `tests/`, and launchers in `scripts/`.

| Path | What |
|---|---|
| `fix1/` | Old Fix-1 probes, shells, and reports |
| `debug/` | Old debug briefs / agent dumps |
| `smoke_pad_conditioning_4to5.py` | One-off 4→5 pad helper |
| `UNCOMMITTED_CHANGE_REPORT.md` | Stale snapshot (2026-10-25) |
| `oct_experiments/` | October plan-v2 eval/policy entry scripts (E0–E6, stage 0, G gates) |

Do not import from here in runtime code.
