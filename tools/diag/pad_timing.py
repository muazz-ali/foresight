#!/usr/bin/env python3
"""When is the object between the pads? Offline timing from eval ``*_cond.h5`` (h5py + numpy).

Question (2026-12-20 smoke): the wrist lost the object at t≈0.97 s and never re-acquired it,
because the static→wrist switch happened long before the hand was over the object. Before
changing the switch rule we measure, per object and per speed, WHEN the object actually comes
between the pads relative to the policy's first close, and what each camera sees at that
moment. This is a SIM-TRUTH diagnostic (object pose from the sim); nothing here feeds the robot.

Geometry, per frame, all post-step poses of the same instant:
  rel = R(ee_quat)ᵀ (object_pos − ee_pos), in the TCP frame. ``ee_pos`` is the DiffIK TCP =
  pad pinch (``tcp_offset`` 103.4 mm, sim/state_machine.py); TCP frame: +z flange → fingertips
  (approach), fingers open along ±y (perception/wrist_measure.py ``FINGER_BOX_TCP_M``), x runs
  along the pad faces.
  * ``xy_mm``      = ‖(rel_x, rel_y)‖: horizontal offset of the object centre from the pinch.
  * ``centred``    = xy_mm ≤ ``--tol-mm`` (default 10 mm = w, DESIGN_V3 §2): "almost in the
                     centre of the pads" in the plane.
  * ``in_height``  = |rel_z| ≤ object half height: the pinch line passes through the object
                     (top above it, bottom below it) — the pads can close around it.
  * ``fits_open``  = |rel_y| + ½·min(size_x, size_y) ≤ open half gap (0.04 m): the object is
                     inside the OPEN pads along the closing axis (object yaw unknown → min side).
  * ``between``    = centred ∧ in_height ∧ fits_open: grasp-ready.

Events (seconds, from ``timestamp``), all before the first close command (``gripper`` < 0.5):
  t_close, t_first(c) (first frame where condition c holds), t_settled(c) (start of the last
  unbroken run of c that reaches the close frame; None if c is false at close), and the lead
  times t_close − t. Per event the tool also records what the cameras had:
  * static: ``trk_static_meas_valid`` (a static point that frame) and the static blind time
    t_close − (last static point before close);
  * wrist label (truth projection, ``point_box_wrist`` / ``point_wrist_valid``): in the image,
    and its ``margin_px`` = distance of the projected centre to the nearest image edge — the
    same quantity the wrist ACQUIRE rule compares with ``HandoffParams.margin_px``;
  * wrist tracker (handoff arms): ``trk_handoff_state`` == TRACK.

Usage (one or more arm directories; category / object size come from the JSON sidecars):

  PYTHONPATH=. python tools/diag/pad_timing.py data/eval/pad_timing/*/hsv_cv \\
      --json data/eval/pad_timing/pad_timing_hsv_cv.json

Prints one row per (category, speed) and one per speed; ``--json`` also keeps every episode.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from interfaces.wrist_cam import WristMount, quat_wxyz_to_rotmat  # noqa: E402

OPEN_HALF_GAP_M = 0.04  # robot.gripper_open (sim/cfg/collect.yaml): one finger, full gap 0.08 m
TRACK_CODE = 2.0  # control.track_runtime.HANDOFF_CODES["TRACK"] (checked in tests/test_pad_timing.py)
CONDS = ("centred", "between")


def _f(x) -> float | None:
    """JSON-safe float (None for NaN / missing)."""
    if x is None:
        return None
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def tcp_frame_offsets(obj: np.ndarray, ee: np.ndarray, ee_q: np.ndarray) -> np.ndarray:
    """(T, 3) object centre in the TCP frame: Rᵀ (obj − ee) per row."""
    out = np.full((len(obj), 3), np.nan)
    for i in range(len(obj)):
        if np.all(np.isfinite(ee_q[i])) and np.all(np.isfinite(obj[i])) and np.all(np.isfinite(ee[i])):
            out[i] = quat_wxyz_to_rotmat(ee_q[i]).T @ (obj[i] - ee[i])
    return out


def label_margin_px(box: np.ndarray, valid: np.ndarray, mount: WristMount) -> np.ndarray:
    """(T,) distance of the projected object centre to the nearest wrist-image edge (px);
    NaN where the label is invalid (object not in front of / not in the wrist image)."""
    u, v = box[:, 0], box[:, 1]
    m = np.minimum.reduce([u, float(mount.width) - u, v, float(mount.height) - v])
    return np.where(np.asarray(valid, bool) & np.isfinite(m), m, np.nan)


def _first(mask: np.ndarray, upto: int) -> int | None:
    idx = np.flatnonzero(mask[: upto + 1])
    return int(idx[0]) if idx.size else None


def _settled(mask: np.ndarray, k: int) -> int | None:
    """Start of the unbroken run of ``mask`` that ends at frame k (None if mask[k] is False)."""
    if not mask[k]:
        return None
    j = k
    while j > 0 and mask[j - 1]:
        j -= 1
    return j


def episode(h5_path: Path, *, tol_mm: float = 10.0, mount: WristMount | None = None) -> dict[str, Any]:
    """Timing record for one eval episode (sidecar ``*_cond.json`` next to the H5)."""
    import h5py

    mount = mount or WristMount()
    side_p = h5_path.with_suffix(".json")
    side = json.loads(side_p.read_text()) if side_p.exists() else {}
    with h5py.File(h5_path, "r") as h:
        get = lambda k: np.asarray(h[k][:], dtype=np.float64) if k in h else None  # noqa: E731
        obj, ee, ee_q, grip = get("object_pos"), get("ee_pos"), get("ee_quat"), get("gripper")
        if obj is None or ee is None or ee_q is None or grip is None:
            raise KeyError(f"{h5_path.name}: needs object_pos, ee_pos, ee_quat, gripper")
        T = len(obj)
        t = get("timestamp")
        t = np.arange(T, dtype=np.float64) / 30.0 if t is None else t
        box = get("point_box_wrist")
        wvalid = get("point_wrist_valid")
        static_ok = get("trk_static_meas_valid")
        ho_state = get("trk_handoff_state")
        finger_depth = get("trk_finger_depth_m")
        speed = side.get("speed_m_s", float(h["speed_m_s"][0]) if "speed_m_s" in h else float("nan"))
        seed = side.get("seed", int(h["seed"][0]) if "seed" in h else None)
        success = side.get("success", bool(h["success"][0]) if "success" in h else None)

    size = np.asarray(side.get("object_size_m") or [np.nan] * 3, dtype=np.float64)
    hh = side.get("object_half_height")
    hh = float(hh) if hh is not None else 0.5 * float(size[2])
    half_w = 0.5 * float(np.nanmin(size[:2])) if np.any(np.isfinite(size[:2])) else 0.0

    rel = tcp_frame_offsets(obj, ee, ee_q)
    xy_mm = 1e3 * np.hypot(rel[:, 0], rel[:, 1])
    centred = np.nan_to_num(xy_mm, nan=np.inf) <= float(tol_mm)
    in_height = np.nan_to_num(np.abs(rel[:, 2]), nan=np.inf) <= hh if np.isfinite(hh) else np.zeros(T, bool)
    fits_open = np.nan_to_num(np.abs(rel[:, 1]), nan=np.inf) + half_w <= OPEN_HALF_GAP_M
    masks = {"centred": centred, "between": centred & in_height & fits_open}

    closed = np.flatnonzero(grip < 0.5)
    k_close = int(closed[0]) if closed.size else None
    k_end = k_close if k_close is not None else T - 1  # no close: events over the whole episode
    margin = (label_margin_px(box, wvalid if wvalid is not None else np.ones(T), mount)
              if box is not None else np.full(T, np.nan))
    tracking = (ho_state == TRACK_CODE) if ho_state is not None else None
    static_on = (static_ok == 1.0) if static_ok is not None else None

    def at(k: int | None) -> dict[str, Any]:
        """What the cameras had at frame k (truth geometry + logged camera state)."""
        if k is None:
            return {}
        return {
            "t": _f(t[k]), "lead_s": None if k_close is None else _f(t[k_close] - t[k]),
            "xy_mm": _f(xy_mm[k]), "rel_x_mm": _f(1e3 * rel[k, 0]), "rel_y_mm": _f(1e3 * rel[k, 1]),
            "rel_z_mm": _f(1e3 * rel[k, 2]), "gap_m": _f(np.linalg.norm(obj[k] - ee[k])),
            "static_meas": None if static_on is None else bool(static_on[k]),
            "wrist_label_in_image": None if wvalid is None else bool(wvalid[k]),
            "wrist_label_margin_px": _f(margin[k]),
            "wrist_tracking": None if tracking is None else bool(tracking[k]),
        }

    rec: dict[str, Any] = {
        "file": h5_path.name, "category": side.get("category") or "unknown", "speed": _f(speed),
        "seed": seed, "success": success, "n_frames": T, "tol_mm": float(tol_mm),
        "object_half_height_m": _f(hh), "object_half_width_m": _f(half_w),
        "t_close": None if k_close is None else _f(t[k_close]), "closed": k_close is not None,
        "at_close": at(k_close),
    }
    for c in CONDS:
        m = masks[c]
        rec[f"{c}_first"] = at(_first(m, k_end))
        rec[f"{c}_settled"] = at(_settled(m, k_close)) if k_close is not None else {}
        rec[f"{c}_at_close"] = None if k_close is None else bool(m[k_close])
        rec[f"{c}_frames_before_close"] = int(m[: k_end + 1].sum())
    # Static camera: last point before the close → how long the static camera was blind.
    if static_on is not None:
        idx = np.flatnonzero(static_on[: k_end + 1])
        rec["t_last_static"] = _f(t[idx[-1]]) if idx.size else None
        rec["static_blind_s"] = _f(t[k_end] - t[idx[-1]]) if idx.size else None
    # Wrist label: first frame in the image, and its margin in the last 0.5 s before close.
    if wvalid is not None:
        rec["wrist_label_first"] = at(_first(wvalid.astype(bool), k_end))
        last = (t >= t[k_end] - 0.5) & (np.arange(T) <= k_end)
        rec["wrist_label_margin_min_last05s_px"] = _f(np.nanmin(margin[last])) if np.any(
            np.isfinite(margin[last])) else None
    if tracking is not None:
        tr = np.flatnonzero(tracking[: k_end + 1])
        rec["wrist_track_first_t"] = _f(t[tr[0]]) if tr.size else None
        rec["wrist_track_last_t"] = _f(t[tr[-1]]) if tr.size else None
        rec["wrist_track_frames"] = int(tr.size)
    if finger_depth is not None and k_close is not None:
        rec["finger_depth_at_close_m"] = _f(finger_depth[k_close])
    return rec


def _q(x: list, q: float) -> float | None:
    a = np.asarray([v for v in x if v is not None], dtype=np.float64)
    return round(float(np.quantile(a, q)), 3) if a.size else None


def _rate(x: list) -> float | None:
    a = [bool(v) for v in x if v is not None]
    return round(float(np.mean(a)), 3) if a else None


def summarize(recs: list[dict]) -> dict[str, Any]:
    """One row for a group of episodes: medians (p10 / p90) of the lead times + rates."""
    g = lambda key, sub: [((r.get(key) or {}).get(sub)) for r in recs]  # noqa: E731
    row: dict[str, Any] = {"n": len(recs), "success": _rate([r.get("success") for r in recs]),
                           "closed": _rate([r.get("closed") for r in recs])}
    for c in CONDS:
        lead = g(f"{c}_first", "lead_s")
        row[f"{c}_lead_first_med_s"] = _q(lead, 0.5)
        row[f"{c}_lead_first_p10_s"], row[f"{c}_lead_first_p90_s"] = _q(lead, 0.1), _q(lead, 0.9)
        row[f"{c}_lead_settled_med_s"] = _q(g(f"{c}_settled", "lead_s"), 0.5)
        row[f"{c}_at_close_rate"] = _rate([r.get(f"{c}_at_close") for r in recs])
        row[f"{c}_static_meas_rate"] = _rate(g(f"{c}_first", "static_meas"))
        row[f"{c}_wrist_in_image_rate"] = _rate(g(f"{c}_first", "wrist_label_in_image"))
        row[f"{c}_wrist_margin_med_px"] = _q(g(f"{c}_first", "wrist_label_margin_px"), 0.5)
        row[f"{c}_wrist_tracking_rate"] = _rate(g(f"{c}_first", "wrist_tracking"))
    row["xy_at_close_med_mm"] = _q(g("at_close", "xy_mm"), 0.5)
    row["xy_at_close_p90_mm"] = _q(g("at_close", "xy_mm"), 0.9)
    row["static_blind_med_s"] = _q([r.get("static_blind_s") for r in recs], 0.5)
    row["wrist_label_lead_first_med_s"] = _q(g("wrist_label_first", "lead_s"), 0.5)
    row["wrist_margin_at_close_med_px"] = _q(g("at_close", "wrist_label_margin_px"), 0.5)
    row["wrist_margin_min_last05s_med_px"] = _q([r.get("wrist_label_margin_min_last05s_px") for r in recs], 0.5)
    row["wrist_tracking_at_close_rate"] = _rate(g("at_close", "wrist_tracking"))
    return row


COLS = (
    ("n", "n"), ("success", "succ"), ("closed", "closed"),
    ("centred_lead_first_med_s", "centred lead s"), ("centred_lead_settled_med_s", "settled lead s"),
    ("between_lead_first_med_s", "between lead s"), ("between_at_close_rate", "between@close"),
    ("xy_at_close_med_mm", "xy@close mm"), ("static_blind_med_s", "static blind s"),
    ("centred_static_meas_rate", "static@centred"), ("centred_wrist_in_image_rate", "wrist img@centred"),
    ("centred_wrist_margin_med_px", "margin@centred px"), ("wrist_margin_at_close_med_px", "margin@close px"),
    ("centred_wrist_tracking_rate", "wrist trk@centred"), ("wrist_tracking_at_close_rate", "wrist trk@close"),
)


def table(rows: dict[str, dict]) -> str:
    head = ["group"] + [lab for _, lab in COLS]
    body = [[name] + ["-" if r.get(k) is None else str(r.get(k)) for k, _ in COLS] for name, r in rows.items()]
    w = [max(len(x[i]) for x in [head] + body) for i in range(len(head))]
    line = lambda x: "  ".join(c.rjust(w[i]) if i else c.ljust(w[i]) for i, c in enumerate(x))  # noqa: E731
    return "\n".join([line(head), line(["-" * n for n in w])] + [line(x) for x in body])


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm_dirs", nargs="+", help="eval arm directories with eval_model_v*_s*_cond.h5 (+ .json)")
    ap.add_argument("--tol-mm", type=float, default=10.0, help="'centred' = object centre within this of the pinch")
    ap.add_argument("--json", default=None, help="write groups + every episode here")
    args = ap.parse_args(argv)
    recs, errors = [], []
    for d in args.arm_dirs:
        for f in sorted(Path(d).glob("eval_model_v*_s*_cond.h5")):
            try:
                recs.append(episode(f, tol_mm=args.tol_mm))
            except Exception as ex:  # one broken file must not hide the rest
                errors.append({"file": str(f), "error": f"{type(ex).__name__}: {ex}"})
    by_cat_speed: dict[str, list] = {}
    by_speed: dict[str, list] = {}
    for r in recs:
        by_cat_speed.setdefault(f"{r['category']} v={r['speed']}", []).append(r)
        by_speed.setdefault(f"ALL v={r['speed']}", []).append(r)
    groups = {k: summarize(v) for k, v in sorted(by_cat_speed.items())}
    groups.update({k: summarize(v) for k, v in sorted(by_speed.items())})
    if recs:
        groups["ALL"] = summarize(recs)
    print(table(groups))
    for e in errors:
        print(f"[pad_timing] skipped {e['file']}: {e['error']}", file=sys.stderr)
    out = {"tol_mm": args.tol_mm, "groups": groups, "episodes": recs, "errors": errors}
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
