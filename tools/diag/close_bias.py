#!/usr/bin/env python3
"""Where does the hand-object offset at the close come from? Offline, eval ``*_cond.h5`` only.

Every row with a policy move splits the sim-truth offset exactly:

  ee − obj = (est − obj)            estimate error   (static fit / handoff, what the policy saw)
           + (anchor − est)          anchor shift     (wrist alignment anchor replacing p̂ XY)
           + d_k                     policy move      (relative to the anchor, §3 item 7)
           + (target − anchor − d_k) overlays        (close gate hold etc.; 0 if none acted)
           + (ee − target)           arm tracking    (DiffIK lag)

All terms are rotated into the TCP frame of that row (y = finger closing axis, as
tools/diag/pad_timing.py). Reported per (arm, speed): medians at the first close command and
over the last ``--window-s`` before it. 2026-12-21: v=0 showed +10 mm y at close with
est ≈ 0 and d_k ≈ +16 mm → the policy move, not the estimate (see hand_copy_probe.py).

Feed-forward columns (when the h5 has ``v_ff`` / ``est_valid``): ``ff@close`` = share of closes
with a non-zero arm velocity feed-forward, ``valid@close`` = share with a valid estimate, ``ff win``
= mean share of window frames with feed-forward. An invalid estimate (CV fit past ``max_coast_s``)
zeroes v_ff (interfaces.forecast.object_velocity_ff), so the arm lags v × drive lag (2026-12-21:
hsv_cv 23–38 mm TCP x at 0.15–0.20 m/s).

  PYTHONPATH=. python tools/diag/close_bias.py data/eval/pad_timing/*/hsv_cv data/eval/pad_timing/*/handoff
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.diag.pad_timing import tcp_frame_offsets  # noqa: E402

TERMS = ("est_err", "anchor_shift", "d_k", "overlay", "track", "total")


def episode(h5_path: Path, window_s: float = 0.5) -> dict | None:
    """Per-term TCP-frame offsets (mm): at the close row and the median over the window. None = no close."""
    import h5py

    with h5py.File(h5_path, "r") as h:
        g = {k: np.asarray(h[k][:], dtype=np.float64) for k in
             ("object_pos", "est_pos", "anchor", "d_k", "action_pos", "ee_pos", "ee_quat", "gripper", "timestamp")}
        opt = {k: np.asarray(h[k][:], dtype=np.float64) for k in ("v_ff", "est_valid") if k in h}
        speed = float(h["speed_m_s"][0]) if "speed_m_s" in h else float("nan")
        success = bool(h["success"][0]) if "success" in h else None
    closed = np.flatnonzero(g["gripper"] < 0.5)
    if not closed.size:
        return None
    k = int(closed[0])
    obj, ee, q = g["object_pos"], g["ee_pos"], g["ee_quat"]
    world = {
        "est_err": g["est_pos"] - obj,
        "anchor_shift": g["anchor"] - g["est_pos"],
        "d_k": g["d_k"],
        "overlay": g["action_pos"] - g["anchor"] - g["d_k"],
        "track": ee - g["action_pos"],
        "total": ee - obj,
    }
    # Rotate offsets: tcp_frame_offsets(a, 0, q) = Rᵀ a.
    tcp = {n: 1e3 * tcp_frame_offsets(v, np.zeros_like(v), q) for n, v in world.items()}
    t = g["timestamp"]
    rows = np.flatnonzero((t >= t[k] - window_s) & (np.arange(len(t)) <= k) & np.isfinite(g["d_k"][:, 0]))
    kk = rows[-1] if rows.size else k  # last row with a policy move at/before the close
    win = np.flatnonzero((t >= t[k] - window_s) & (np.arange(len(t)) <= k))
    ff: dict = {}
    if "v_ff" in opt:
        on = np.linalg.norm(opt["v_ff"][:, :2], axis=1) > 1e-3
        ff["ff_on_at_close"], ff["ff_on_window"] = bool(on[k]), float(on[win].mean())
    if "est_valid" in opt:
        ff["est_valid_at_close"] = bool(opt["est_valid"][k] > 0.5)
    return {**ff,
        "file": h5_path.name, "arm": h5_path.parent.name, "speed": round(speed, 3), "success": success,
        "at_close": {n: tcp[n][kk].tolist() for n in TERMS},
        "window": {n: np.nanmedian(tcp[n][rows], 0).tolist() if rows.size else [np.nan] * 3 for n in TERMS},
    }


def summarize(recs: list[dict], where: str) -> dict:
    """Median (x, y, z) mm per term over episodes."""
    return {n: np.round(np.nanmedian([r[where][n] for r in recs], 0), 1).tolist() for n in TERMS}


def rate(recs: list[dict], key: str) -> float | None:
    """Mean of a per-episode flag / share over the episodes that have it (None: not logged)."""
    x = [float(r[key]) for r in recs if key in r]
    return round(float(np.mean(x)), 3) if x else None


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm_dirs", nargs="+")
    ap.add_argument("--window-s", type=float, default=0.5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    recs, errors = [], []
    for d in a.arm_dirs:
        for f in sorted(Path(d).glob("eval_model_v*_s*_cond.h5")):
            try:
                r = episode(f, a.window_s)
                if r is not None:
                    recs.append(r)
            except Exception as ex:  # one broken file must not hide the rest
                errors.append(f"{f}: {type(ex).__name__}: {ex}")
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(f"{r['arm']} v={r['speed']:.2f}", []).append(r)
    out = {"groups": {}, "episodes": recs, "errors": errors}
    print(f"TCP frame, mm (y = closing axis), ee − obj = −(pad_timing rel); median over episodes; "
          f"window = last {a.window_s} s before close")
    print(f"{'group':18s} {'n':>3s} " + " ".join(f"{n + ' y':>14s}" for n in TERMS)
          + f" {'ff@close':>9s} {'valid@close':>11s} {'ff win':>7s}")
    for name, rs in sorted(groups.items()):
        g = out["groups"][name] = {"n": len(rs), "at_close": summarize(rs, "at_close"), "window": summarize(rs, "window"),
                                   "ff_on_at_close": rate(rs, "ff_on_at_close"), "ff_on_window": rate(rs, "ff_on_window"),
                                   "est_valid_at_close": rate(rs, "est_valid_at_close")}
        w = g["window"]
        cols = [g["ff_on_at_close"], g["est_valid_at_close"], g["ff_on_window"]]
        print(f"{name:18s} {len(rs):3d} " + " ".join(f"{w[n][1]:14.1f}" for n in TERMS)
              + " " + " ".join(f"{'-' if c is None else c:>{wd}}" for c, wd in zip(cols, (9, 11, 7))))
    for e in errors:
        print(f"[close_bias] skipped {e}", file=sys.stderr)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
