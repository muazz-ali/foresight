#!/usr/bin/env python3
"""Tracking ablation table: one row per arm from eval_policy metrics.jsonl files.

Each arm = a directory holding ``metrics.jsonl`` (or the file itself); the row label is
the directory name. Reads the per-episode ``track`` record written by
``scripts/eval_policy.py`` (``track.summary`` = TrackRuntime.episode_summary(),
``track.diag`` = sim-truth scoring after the episode).

  python eval/summarize_tracking.py data/eval/tracking_ablation/*/ [--by-speed] [--json out.json]

Columns: n, crashed, success (all episodes; crashed = failure), success over completed
episodes, b1 success, est_err_at_close median / p95 (mm), est_err_last10 median (mm),
max_blind_s median / p95 (frames with the HoldLatch not latched, see _blind_pre_grasp),
never-measured episodes, wrong_object rate (episodes whose scene has a distractor),
hand_obj_dist_at_close median (mm), frames_wrist_track median; handoff: anchor error at close,
align frames, verdict-ok rate, wrist-triggered freeze rate, close-gate timeout rate.
``--common-seeds``: only (speed, seed) episodes that completed (not crashed) in EVERY arm.
n = 20 is a scout; claims need n ≥ 80 per cell (AGENTS.md).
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
    ("n_crashed", "crash"),
    ("success", "succ"),
    ("success_completed", "succ done"),
    ("b1_success", "b1"),
    ("est_err_at_close_med_mm", "err@close med"),
    ("est_err_at_close_p95_mm", "err@close p95"),
    ("est_err_last10_med_mm", "err last10 med"),
    ("max_blind_med_s", "blind med s"),
    ("max_blind_p95_s", "blind p95 s"),
    ("never_measured_n", "never meas"),
    ("wrong_object_rate", "wrong obj"),
    ("hand_obj_dist_at_close_med_mm", "hand-obj@close mm"),
    ("frames_wrist_track_med", "wrist TRACK fr"),
    ("anchor_err_at_close_med_mm", "anchor@close mm"),
    ("n_align_med", "align fr"),
    ("verdict_ok_rate", "verdict ok"),
    ("freeze_by_wrist_rate", "freeze@wrist"),
    ("close_gate_timeout_rate", "gate timeout"),
    ("learned_static_frac_med", "learned frac"),
    ("repoint_med", "repoints"),
)


def _rows(path: Path) -> list[dict]:
    f = path / "metrics.jsonl" if path.is_dir() else path
    out = []
    for x in f.read_text().splitlines():
        if x.strip():
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:  # torn last line of a killed run
                continue
    return out


def _crashed(r: dict) -> bool:
    return bool(r.get("crashed")) or r.get("failure") == "crashed"


def _key(r: dict) -> tuple[float, int]:
    return round(float(r.get("speed_m_s", float("nan"))), 4), int(r.get("seed", -1))


def common_keys(arms: list[list[dict]]) -> set[tuple[float, int]]:
    """(speed, seed) that completed (not crashed) in every arm."""
    sets = [{_key(r) for r in recs if not _crashed(r)} for recs in arms]
    return set.intersection(*sets) if sets else set()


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


def _blind_pre_grasp(recs: list[dict]) -> np.ndarray:
    """``max_blind_s`` = blind time while the HoldLatch is not latched (W3). Records written
    before 2026-12-20 have no ``max_blind_all_s`` and their ``max_blind_s`` spans the whole
    episode (carry with the object hidden in the hand → seconds); those are dropped here
    (use --blind-from-h5)."""
    return _vals([r for r in recs if "max_blind_all_s" in ((r.get("track") or {}).get("summary") or {})],
                 "track", "summary", "max_blind_s")


def blind_one_h5(path: Path) -> tuple[float, bool] | None:
    """(max blind s on frames with ``hold_latched`` = 0, never_measured) from one ``*_cond.h5``.

    Same rule as ``TrackRuntime``: blind = ``trk_coast_duration_s``; frames before any
    accepted point (NaN coast) count as time since the first frame (``trk_t_capture``, else
    ``timestamp``). None when the file has no tracking log."""
    import h5py

    with h5py.File(path, "r") as h:
        if "trk_coast_duration_s" not in h:
            return None
        c = np.asarray(h["trk_coast_duration_s"], dtype=np.float64)
        n = len(c)
        lat = np.asarray(h["hold_latched"], dtype=np.float64)[:n] if "hold_latched" in h else np.zeros(n)
        tk = "trk_t_capture" if "trk_t_capture" in h else ("timestamp" if "timestamp" in h else None)
        t = np.asarray(h[tk], dtype=np.float64)[:n] if tk else np.full(n, np.nan)
    never = not np.isfinite(c).any()
    c = np.where(np.isfinite(c), c, t - t[0] if n else c)
    pre = c[(lat <= 0.5) & np.isfinite(c)]
    if not pre.size:
        return (float("nan"), never) if never else None
    return float(pre.max()), never


def _h5_paths(arm_dir: Path, speed: float | None, recs: list[dict] | None) -> list[Path]:
    """Per-episode h5: the record's own ``h5`` path when present (falls back to the same file
    name inside ``arm_dir`` if the run directory moved), else a glob of ``arm_dir``."""
    if recs is None:
        pat = "eval_model_v*_s*_cond.h5" if speed is None else f"eval_model_v{speed:.2f}_s*_cond.h5"
        return sorted(Path(arm_dir).glob(pat))
    out = []
    for r in recs:
        if speed is not None and round(float(r.get("speed_m_s", -1)), 4) != round(float(speed), 4):
            continue
        if r.get("h5"):
            p = Path(r["h5"])
            out.append(p if p.is_file() else Path(arm_dir) / p.name)
        elif "seed" in r and "speed_m_s" in r:
            out.append(Path(arm_dir) / f"eval_model_v{float(r['speed_m_s']):.2f}_s{int(r['seed'])}_cond.h5")
    return [p for p in out if p.is_file()]


def blind_from_h5(arm_dir: Path, speed: float | None = None, recs: list[dict] | None = None) -> np.ndarray:
    """Max blind time (HoldLatch not latched, per frame) per episode from the per-frame eval
    logs (``blind_one_h5``). ``recs`` given: exactly those episodes' h5 files (``rec["h5"]``).
    Works on runs made before the summary fix. Never-measured episodes count with their
    time since the first frame."""
    out = []
    for f in _h5_paths(Path(arm_dir), speed, recs):
        b = blind_one_h5(f)
        if b is not None and np.isfinite(b[0]):
            out.append(b[0])
    return np.asarray(out, dtype=np.float64)


def _rate(xs: list, pred) -> float | None:
    """Share of the non-None entries satisfying ``pred`` (None: no entry at all)."""
    xs = [x for x in xs if x is not None]
    return float(np.mean([bool(pred(x)) for x in xs])) if xs else None


def _vgate_outcome(r: dict) -> str | None:
    """Outcome of the gated first close ("pass" | "timeout"), None if no close was gated."""
    log = (r.get("track") or {}).get("valid_close_log") or []
    done = [x.get("outcome", "pass" if x.get("close_ok") else "timeout") for x in log
            if x.get("outcome") != "hold"]
    return done[-1] if done else None


def summarize(recs: list[dict], blind: np.ndarray | None = None) -> dict[str, Any]:
    wrong = _vals(recs, "track", "diag", "wrong_object")
    err_c = _vals(recs, "track", "diag", "est_err_at_close_mm")
    blind = _blind_pre_grasp(recs) if blind is None else blind
    done = [r for r in recs if not _crashed(r)]
    never = [bool(((r.get("track") or {}).get("summary") or {}).get("never_measured")) for r in done]
    return {
        "n": len(recs),
        "n_crashed": len(recs) - len(done),
        # success over ALL episodes (a crash is a failure) and over completed ones only.
        "success": float(np.mean([bool(r.get("success")) for r in recs])) if recs else None,
        "success_completed": float(np.mean([bool(r.get("success")) for r in done])) if done else None,
        "never_measured_n": int(sum(never)),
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
        # handoff mode: anchor actually used vs truth, wrist alignment frames, episodes whose
        # close got a wrist verdict, and freezes triggered by the wrist (vs the static hand gate).
        "anchor_err_at_close_med_mm": _q(_vals(recs, "track", "diag", "anchor_err_at_close_mm"), 0.5),
        "n_align_med": _q(_vals(recs, "track", "summary", "n_align"), 0.5),
        "verdict_ok_rate": _rate([((r.get("track") or {}).get("summary") or {}).get("n_verdict_ok") for r in done],
                                 lambda x: x > 0),
        "freeze_by_wrist_rate": _rate([((r.get("track") or {}).get("summary") or {}).get("freeze_reason")
                                       for r in done], lambda x: x == "wrist_track"),
        # Episodes whose first close was released by the --close-gate-max-wait timeout, not by a
        # wrist verdict (last valid-to-close record "timeout"); None when no close was gated.
        "close_gate_timeout_rate": _rate([_vgate_outcome(r) for r in done], lambda x: x == "timeout"),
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
    ap.add_argument("--blind-from-h5", action="store_true",
                    help="blind time from the per-frame *_cond.h5 logs (needed for runs made before "
                    "2026-12-20, whose summary blind time spans the whole episode)")
    ap.add_argument("--common-seeds", action="store_true",
                    help="compare arms only on (speed, seed) episodes that completed in every arm")
    args = ap.parse_args(argv)
    rows: dict[str, dict] = {}
    arms = []
    for a in args.arms:
        p = Path(a)
        arms.append(((p if p.is_dir() else p.parent).name, p if p.is_dir() else p.parent, _rows(p)))
    if args.common_seeds:
        keep = common_keys([recs for _, _, recs in arms])
        arms = [(n, d, [r for r in recs if _key(r) in keep]) for n, d, recs in arms]
        print(f"[summarize] --common-seeds: {len(keep)} episodes completed in all {len(arms)} arms")
    for name, arm_dir, recs in arms:
        if args.by_speed:
            for sp in sorted({float(r.get("speed_m_s", float("nan"))) for r in recs}):
                sub = [r for r in recs if float(r.get("speed_m_s", -1)) == sp]
                bl = blind_from_h5(arm_dir, sp, sub) if args.blind_from_h5 else None
                rows[f"{name} v{sp:.2f}"] = summarize(sub, bl)
        else:
            rows[name] = summarize(recs, blind_from_h5(arm_dir, None, recs) if args.blind_from_h5 else None)
    print(table(rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    main()
