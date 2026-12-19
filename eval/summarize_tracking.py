#!/usr/bin/env python3
"""Tracking ablation table: one row per arm from eval_policy metrics.jsonl files.

Each arm = a directory holding ``metrics.jsonl`` (or the file itself); the row label is
the directory name. Reads the per-episode ``track`` record written by
``scripts/eval_policy.py`` (``track.summary`` = TrackRuntime.episode_summary(),
``track.diag`` = sim-truth scoring after the episode).

  python eval/summarize_tracking.py data/eval/tracking_ablation/*/ [--by-speed] [--json out.json]

Columns: n, success, b1 success, est_err_at_close median / p95 (mm), est_err_last10
median (mm), max_blind_s median / p95, wrong_object rate (episodes whose scene has a
distractor), hand_obj_dist_at_close median (mm), frames_wrist_track median, servo frames
median. n = 20 is a scout; claims need n ≥ 80 per cell (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

COLUMNS = (
    ("n", "n"),
    ("success", "succ"),
    ("b1_success", "b1"),
    ("est_err_at_close_med_mm", "err@close med"),
    ("est_err_at_close_p95_mm", "err@close p95"),
    ("est_err_last10_med_mm", "err last10 med"),
    ("max_blind_med_s", "blind med s"),
    ("max_blind_p95_s", "blind p95 s"),
    ("wrong_object_rate", "wrong obj"),
    ("hand_obj_dist_at_close_med_mm", "hand-obj@close mm"),
    ("frames_wrist_track_med", "wrist TRACK fr"),
    ("n_servo_med", "servo fr"),
    ("learned_static_frac_med", "learned frac"),
    ("repoint_med", "repoints"),
)


def _rows(path: Path) -> list[dict]:
    f = path / "metrics.jsonl" if path.is_dir() else path
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def _vals(recs: list[dict], *keys: str) -> np.ndarray:
    out = []
    for r in recs:
        v: Any = r
        for k in keys:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            out.append(float(v))
    return np.asarray(out, dtype=np.float64)


def _q(a: np.ndarray, q: float) -> float | None:
    return float(np.quantile(a, q)) if a.size else None


def _learned_frac(recs: list[dict]) -> np.ndarray:
    """Per episode n_static_learned / (n_static_learned + n_static_hsv); only --static-tracker learned runs."""
    out = []
    for r in recs:
        s = (r.get("track") or {}).get("summary") or {}
        if s.get("static_tracker") != "learned":
            continue
        n_l, n_h = int(s.get("n_static_learned", 0)), int(s.get("n_static_hsv", 0))
        if n_l + n_h:
            out.append(n_l / (n_l + n_h))
    return np.asarray(out, dtype=np.float64)


def summarize(recs: list[dict]) -> dict[str, Any]:
    wrong = _vals(recs, "track", "diag", "wrong_object")
    err_c = _vals(recs, "track", "diag", "est_err_at_close_mm")
    blind = _vals(recs, "track", "summary", "max_blind_s")
    return {
        "n": len(recs),
        "success": float(np.mean([bool(r.get("success")) for r in recs])) if recs else None,
        "b1_success": (float(np.mean(_vals(recs, "b1_success"))) if _vals(recs, "b1_success").size else None),
        "est_err_at_close_med_mm": _q(err_c, 0.5),
        "est_err_at_close_p95_mm": _q(err_c, 0.95),
        "est_err_last10_med_mm": _q(_vals(recs, "track", "diag", "est_err_last10_mm"), 0.5),
        "max_blind_med_s": _q(blind, 0.5),
        "max_blind_p95_s": _q(blind, 0.95),
        "wrong_object_rate": float(wrong.mean()) if wrong.size else None,
        "wrong_object_n": int(wrong.size),
        "hand_obj_dist_at_close_med_mm": _q(_vals(recs, "track", "diag", "hand_obj_dist_at_close_mm"), 0.5),
        "frames_wrist_track_med": _q(_vals(recs, "track", "summary", "frames_wrist_track"), 0.5),
        "n_servo_med": _q(_vals(recs, "track", "summary", "n_servo"), 0.5),
        # S5 learned static tracker: share of static points from it (rest = HSV fallback), re-points.
        "learned_static_frac_med": _q(_learned_frac(recs), 0.5),
        "repoint_med": _q(_vals(recs, "track", "summary", "repoint_count"), 0.5),
        "n_closed": int(err_c.size),
    }


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def table(rows: dict[str, dict]) -> str:
    head = ["arm"] + [c[1] for c in COLUMNS]
    body = [[name] + [_fmt(s.get(k)) for k, _ in COLUMNS] for name, s in rows.items()]
    w = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    line = lambda r: "  ".join(x.rjust(w[i]) if i else x.ljust(w[i]) for i, x in enumerate(r))  # noqa: E731
    return "\n".join([line(head), line(["-" * x for x in w])] + [line(r) for r in body])


def main(argv: list[str] | None = None) -> dict[str, dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arms", nargs="+", help="arm directories (with metrics.jsonl) or metrics files")
    ap.add_argument("--by-speed", action="store_true", help="one row per arm × belt speed")
    ap.add_argument("--json", default=None, help="also write the table as json")
    args = ap.parse_args(argv)
    rows: dict[str, dict] = {}
    for a in args.arms:
        p = Path(a)
        name = (p if p.is_dir() else p.parent).name
        recs = _rows(p)
        if args.by_speed:
            for sp in sorted({float(r.get("speed_m_s", float("nan"))) for r in recs}):
                rows[f"{name} v{sp:.2f}"] = summarize([r for r in recs if float(r.get("speed_m_s", -1)) == sp])
        else:
            rows[name] = summarize(recs)
    print(table(rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    main()
