"""Do training labels + runtime reconstruction give back the expert? (DESIGN_V3 §4.1)

  PYTHONPATH=. python tools/diag/label_runtime_replay.py --input-dir data/mode2_smoke_20261219

Raw H5 only (no images). For every kept episode (collect success + eval/b1_success),
capture frame j (aligned: label of frame j = command row j+1), shift s ∈ --shifts ticks
and chunk slot k (lands at frame m = j+s+k, command row m+1):

  train   d_k = u[m+1] − a_k           a_k = policy.relabel.anchors_for_chunk with convert's
                                       L / H rows (latch_hold_rows, §4.1 items 3, 6)
  runtime target = a_run + d_k         a_run = p̂(now) + v̂·(τ_k − now), now = frame m, GT object
                                       state as the tracker; the latch anchor once latched (item 7)

and reports |target − u[m+1]|_xy p50/p95/max per phase (stage of command row m+1), plus
the cond the runtime would build at capture j vs the training cond (cond_for_sample).
Runtime events: ``gt`` = convert's L / H rows; ``hw`` = policy.relabel.HoldLatch run on the
logged commands and the GT object/TCP (command row r is sent at t_{r−1}, obs row r is captured
at t_r, as in sim/collect.py). ``old`` = pre-§4.1 rule for reference: anchor p_j + v_j·(s+k)·dt,
no latch, runtime re-anchors every frame. NOT a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

FORESIGHT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FORESIGHT_ROOT))

from eval.b1_success import b1_success  # noqa: E402
from policy.features import HOLD_NEVER  # noqa: E402
from policy.relabel import HoldLatch, anchors_for_chunk, cond_for_sample, episode_latch  # noqa: E402

PHASES = {1: "approach", 2: "close", 3: "carry", 4: "carry", 5: "place", 6: "place", 7: "home", 8: "home"}
KEYS = ("object_pos", "object_vel", "action_pos", "holding", "stage", "gripper", "ee_pos",
        "timestamp", "container_pos")


def runtime_events(ep: dict, ev: dict, rule: str, close_s: float, near_m: float) -> dict:
    """Per obs row: latched, held, anchor, latched v̂ (what the runtime knows at that capture)."""
    T = len(ep["timestamp"])
    out = {"latched": np.zeros(T, bool), "held": np.zeros(T, bool),
           "anchor": np.full((T, 3), np.nan), "v_latch": np.zeros((T, 2))}
    if rule == "gt":
        if ev["L"] is not None:
            out["latched"][ev["L"]:] = True
            out["held"][ev["H"]:] = True
            out["anchor"][ev["L"]:] = ev["anchor"]
            out["v_latch"][ev["L"]:] = ev["v_latch"]
    elif rule == "hw":
        dt = float(np.median(np.diff(ep["timestamp"])))
        h = HoldLatch(close_s, near_m)
        h.sent(ep["timestamp"][0] - dt, ep["gripper"][0])
        for r in range(T):
            h.update(ep["timestamp"][r], ep["object_pos"][r], ep["object_vel"][r], ep["ee_pos"][r])
            out["latched"][r], out["held"][r] = h.latched, h.held
            if h.latched:
                out["anchor"][r], out["v_latch"][r] = h.anchor, h.v_latch
            if r + 1 < T:
                h.sent(ep["timestamp"][r], ep["gripper"][r + 1])
    return out


def replay(ep: dict, ev: dict, rt: dict, s: int, chunk: int, dt: float, rule: str):
    """XY target error (mm) + stage per valid (j, k), and per-capture cond error."""
    obj, vel, u, ts = ep["object_pos"], ep["object_vel"], ep["action_pos"], ep["timestamp"]
    T = len(ts)
    J = np.arange(T - 1)[:, None]  # aligned frames (last row has no label)
    K = np.arange(chunk)[None, :]
    M = J + s + K
    ok = M <= T - 2
    Mc = np.minimum(M, T - 2)
    never = ev["L"] is None or rule == "old"
    ftl = np.full(T - 1, HOLD_NEVER) if never else (ev["L"] - J[:, 0]).astype(np.float64)
    fth = np.full(T - 1, HOLD_NEVER) if never else (ev["H"] - J[:, 0]).astype(np.float64)
    a_train = anchors_for_chunk(obj[J[:, 0]], vel[J[:, 0]], ev["anchor"][None], ftl, s + K, dt)
    d = u[Mc + 1] - a_train  # clean label
    tau = ts[J] + (s + K) * dt
    a_run = obj[Mc] + vel[Mc] * (tau - ts[Mc])[..., None]
    a_run = np.where(rt["latched"][Mc][..., None], rt["anchor"][Mc], a_run)
    err = np.linalg.norm((a_run + d - u[Mc + 1])[..., :2], axis=-1) * 1000.0
    # Cond at capture j: training rule vs what the runtime would pack.
    jj = J[:, 0]
    c_train = cond_for_sample(obj[jj], vel[jj], np.broadcast_to(ev["anchor"], (T - 1, 3)),
                              np.broadcast_to(ev["v_latch"], (T - 1, 2)), ftl, fth, np.full(T - 1, s), dt)
    c_run = cond_for_sample(obj[jj], vel[jj], rt["anchor"][jj], rt["v_latch"][jj],
                            np.where(rt["latched"][jj], 0, HOLD_NEVER), np.where(rt["held"][jj], 0, HOLD_NEVER),
                            np.full(T - 1, s), dt)
    c_err = np.abs(c_train - c_run).max(axis=1) * 1000.0  # mm or mm/s
    return err[ok], ep["stage"][Mc + 1][ok], c_err


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=FORESIGHT_ROOT / "data" / "mode2_smoke_20261219")
    p.add_argument("--shifts", type=int, nargs="+", default=[0, 3, 6], help="Δ in ticks (0/100/200 ms)")
    p.add_argument("--chunk", type=int, default=25)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--close-s", type=float, default=0.18, help="hw detector: gripper_close_time_s")
    p.add_argument("--near-m", type=float, default=0.04, help="hw detector: obj–TCP distance")
    p.add_argument("--out", type=Path, default=FORESIGHT_ROOT / "tools" / "diag" / "out" / "label_runtime_replay.json")
    args = p.parse_args()
    dt = 1.0 / args.fps

    eps, dropped = [], {}
    events = {"multi_close_before_H": 0, "never_held": 0, "hw_L_eq_convert_L": 0, "hw_H_eq_convert_H": 0,
              "hw_anchor_eq": 0, "H_minus_L": {}}
    for h5 in sorted(args.input_dir.rglob("*.h5")):
        meta = json.loads(h5.with_suffix(".json").read_text())
        if not meta.get("success", False):
            continue
        with h5py.File(h5, "r") as f:
            ep = {k: np.asarray(f[k][:]) for k in KEYS}
        ok, why = b1_success(ep, meta, z_table=float(meta.get("table_z", 0.0)), dt=dt)
        if not ok:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        ev = episode_latch(ep)
        if ev["L"] is None:
            events["never_held"] += 1
            continue
        closed = ep["gripper"][: ev["H"] + 1] < 0.5
        events["multi_close_before_H"] += int(np.sum(closed[1:] & ~closed[:-1]) + closed[0] > 1)
        hl = str(ev["H"] - ev["L"])
        events["H_minus_L"][hl] = events["H_minus_L"].get(hl, 0) + 1
        rt = {r: runtime_events(ep, ev, r, args.close_s, args.near_m) for r in ("gt", "hw", "old")}
        hw = rt["hw"]
        # Final runtime latch run = the one that never unlatches; compare with convert's rows.
        lat = np.flatnonzero(~hw["latched"])
        L_hw = int(lat[-1] + 1) if lat.size else 0
        events["hw_L_eq_convert_L"] += int(L_hw == ev["L"])
        events["hw_H_eq_convert_H"] += int(hw["held"].any() and int(np.argmax(hw["held"])) == ev["H"])
        events["hw_anchor_eq"] += int(np.allclose(hw["anchor"][-1], ev["anchor"]))
        eps.append((ep, ev, rt))

    report: dict = {"episodes": len(eps), "b1_dropped": dropped, "events": events, "rows": []}
    print(f"episodes kept {len(eps)}; b1 dropped {dropped}")
    print(f"events: {events}")
    print(f"{'rule':5s} {'Δ ms':>5s} " + " ".join(f"{ph:>18s}" for ph in ("approach", "close", "carry", "place", "home"))
          + "   cond p95/max")
    for rule in ("old", "gt", "hw"):
        for s in args.shifts:
            errs, stages, cerrs = zip(*(replay(ep, ev, rt[rule], s, args.chunk, dt, rule) for ep, ev, rt in eps))
            err, stage, cerr = np.concatenate(errs), np.concatenate(stages), np.concatenate(cerrs)
            row = {"rule": rule, "delta_ms": round(1000 * s * dt)}
            cells = []
            for ph in ("approach", "close", "carry", "place", "home"):
                x = err[np.isin(stage, [k for k, v in PHASES.items() if v == ph])]
                row[ph] = {"n": int(x.size), "p50_mm": float(np.percentile(x, 50)),
                           "p95_mm": float(np.percentile(x, 95)), "max_mm": float(x.max())}
                cells.append(f"{row[ph]['p50_mm']:6.2f}/{row[ph]['p95_mm']:6.2f}/{row[ph]['max_mm']:6.1f}"[:18])
            if rule != "old":
                row["cond"] = {"p95": float(np.percentile(cerr, 95)), "max": float(cerr.max())}
            report["rows"].append(row)
            ctxt = f"   {row['cond']['p95']:.3f}/{row['cond']['max']:.3f}" if "cond" in row else ""
            print(f"{rule:5s} {row['delta_ms']:5d} " + " ".join(f"{c:>18s}" for c in cells) + ctxt)
    print("cells: p50 / p95 / max XY target error, mm; cond: max |train − runtime| over 5 numbers, mm or mm/s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
