#!/usr/bin/env python3
"""Where does a handoff error come from? Offline, from eval ``*_cond.h5`` logs (h5py + numpy).

Per episode, on pre-grasp frames (before the first ``hold_latched``) where the wrist gave a
point (``trk_wrist_meas_valid``), splits the error into:

  * pixel error   — tracked ``trk_wrist_u/v`` vs the true target ``point_box_wrist`` (px):
                    the tracker locked on the wrong pixels (fingers, distractor, shadow);
  * hit error     — the wrist hit in the robot frame ``trk_wrist_meas_x/y`` (= ee + rel) vs true
                    ``obj_pos_capture`` XY (mm): pixel error × mm/px plus plane-height errors;
  * static error  — ``trk_fit_pos_x/y`` (static fit, frozen forecast after the freeze) vs truth;
  * anchor error  — ``trk_anchor_x/y`` (what the arm actually aimed at) vs truth: if it is small
                    while the static error is large, the alignment did its job;
  * reasons       — how often each ``trk_wrist_reason_code`` occurs (why no hit), and the
                    handoff decisions ``trk_verdict_code`` / ``trk_freeze_code`` / ``trk_handoff_phase``.

Needs runs made after 2026-12-20 with --track-mode handoff (older runs: ``trk_fused_pos_*`` is
read as the static estimate when ``trk_fit_pos_*`` is missing).

  PYTHONPATH=. python tools/diag/wrist_track_error.py data/eval/tracking_ablation/handoff [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from control.track_runtime import FREEZE_CODES, PHASE_CODES, VERDICT_CODES, WRIST_REASON_CODES


def _a(h, k):
    return np.asarray(h[k], dtype=np.float64) if k in h else None


def episode(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as h:
        lat = _a(h, "hold_latched")
        n = len(lat) if lat is not None else len(h["trk_coast_duration_s"])
        first = int(np.argmax(lat > 0.5)) if lat is not None and np.any(lat > 0.5) else n
        sl = slice(0, first)
        truth = _a(h, "obj_pos_capture")
        out: dict = {"file": path.name, "pre_frames": first}
        valid = _a(h, "trk_wrist_meas_valid")
        if valid is not None:
            valid = valid[sl] > 0.5
            out["wrist_points"] = int(valid.sum())
        fx, fy = _a(h, "trk_fit_pos_x"), _a(h, "trk_fit_pos_y")
        if fx is None:  # runs before 2026-12-20
            fx, fy = _a(h, "trk_fused_pos_x"), _a(h, "trk_fused_pos_y")
        if truth is not None and fx is not None:
            e = np.hypot(fx[sl] - truth[sl, 0], fy[sl] - truth[sl, 1]) * 1e3
            out["static_err_last10_mm"] = float(np.nanmean(e[-10:])) if e.size else None
            if valid is not None and valid.any():
                out["static_err_wrist_frames_mm"] = float(np.nanmedian(e[valid]))
        ax, ay = _a(h, "trk_anchor_x"), _a(h, "trk_anchor_y")
        if truth is not None and ax is not None:
            e = np.hypot(ax[sl] - truth[sl, 0], ay[sl] - truth[sl, 1]) * 1e3
            out["anchor_err_last10_mm"] = float(np.nanmean(e[-10:])) if e.size and np.isfinite(e[-10:]).any() \
                else None
        u, v, box, bok = _a(h, "trk_wrist_u"), _a(h, "trk_wrist_v"), _a(h, "point_box_wrist"), _a(h, "point_wrist_valid")
        if u is not None and box is not None and valid is not None:
            ok = valid & (bok[sl] > 0.5 if bok is not None else True) & np.isfinite(u[sl])
            if ok.any():
                du, dv = u[sl][ok] - box[sl, 0][ok], v[sl][ok] - box[sl, 1][ok]
                out["pix_err_med_px"] = float(np.median(np.hypot(du, dv)))
                out["pix_bias_px"] = [float(np.mean(du)), float(np.mean(dv))]
        mx, my = _a(h, "trk_wrist_meas_x"), _a(h, "trk_wrist_meas_y")
        if mx is not None and truth is not None and valid is not None and valid.any():
            e = np.hypot(mx[sl][valid] - truth[sl, 0][valid], my[sl][valid] - truth[sl, 1][valid]) * 1e3
            out["hit_err_med_mm"] = float(np.nanmedian(e))
            out["hit_err_p95_mm"] = float(np.nanpercentile(e, 95))
        rc = _a(h, "trk_wrist_reason_code")
        if rc is not None:
            names = {c: k or "none" for k, c in WRIST_REASON_CODES.items()}
            codes, counts = np.unique(rc[sl][np.isfinite(rc[sl])].astype(int), return_counts=True)
            out["reasons"] = {names.get(int(c), str(int(c))): int(k) for c, k in zip(codes, counts)}
        for key, col_name, table in (("verdicts", "trk_verdict_code", VERDICT_CODES),
                                     ("freeze", "trk_freeze_code", FREEZE_CODES),
                                     ("phases", "trk_handoff_phase", PHASE_CODES)):
            col = _a(h, col_name)
            if col is not None:
                names = {c: k for k, c in table.items()}
                x = col[sl][np.isfinite(col[sl])].astype(int)
                codes, counts = np.unique(x, return_counts=True)
                out[key] = {names.get(int(c), str(int(c))): int(k) for c, k in zip(codes, counts)}
    return out


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm_dir")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    eps = [episode(f) for f in sorted(Path(args.arm_dir).glob("eval_model_v*_s*_cond.h5"))]
    def med(k):
        x = [e[k] for e in eps if e.get(k) is not None]
        return (float(np.median(x)), len(x)) if x else (None, 0)
    for k in ("wrist_points", "pix_err_med_px", "hit_err_med_mm", "hit_err_p95_mm",
              "static_err_wrist_frames_mm", "static_err_last10_mm", "anchor_err_last10_mm"):
        m, n = med(k)
        print(f"{k:28s} median over episodes: {m if m is None else round(m, 2)}  (n={n})")
    for key, label in (("reasons", "wrist reasons"), ("verdicts", "verdict codes"), ("freeze", "freeze codes"),
                       ("phases", "handoff phases")):
        tot: dict[str, int] = {}
        for e in eps:
            for r, c in (e.get(key) or {}).items():
                tot[r] = tot.get(r, 0) + c
        print(f"{label} (pre-grasp frames):", dict(sorted(tot.items(), key=lambda x: -x[1])))
    if args.json:
        Path(args.json).write_text(json.dumps(eps, indent=2))
    return eps


if __name__ == "__main__":
    main()
