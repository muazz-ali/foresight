"""Wrist camera margin replay from logged TCP poses (offline, h5py + numpy only).

  PYTHONPATH=. python tools/diag/wrist_pose_replay.py --input-dir data/mode2_smoke_20261219 \
      --tilts 0 15 25 32

For every episode H5 (collect ``success`` in the sibling JSON unless ``--all``):
rebuild the wrist camera pose per row from ``ee_pos`` / ``ee_quat`` (post-step TCP)
+ the mount in ``-c`` (``interfaces/wrist_cam.py``), with ``wrist_camera.tilt_deg``
replaced by each ``--tilts`` value, and project the target centre ``object_pos``.

Reported per tilt, at row ``L + --row-offset`` (default L−1 = the last capture before
the first closed-gripper command of the run that leads to the hold;
``policy.relabel.latch_hold_rows``):
  * centre pixel (u, v) p50, depth p50, share of episodes with the centre in the image;
  * edge margin of the centre in px and in mm at the centre depth (px · depth / fx),
    p5 / p50 / min;
  * share of approach rows (0 … row) with the centre in the image, and row-0 visibility.
Also, when the H5 has ``wrist_cam_z``: median |logged − reconstructed| cam Z (old
recordings ≈ 349 mm because Isaac's cached pose is stale; fixed recordings ≈ 0).

Geometry only: no finger occlusion, no rendering. NOT a gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import h5py
import numpy as np

FORESIGHT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FORESIGHT_ROOT))

from interfaces.config import load_yaml  # noqa: E402
from interfaces.wrist_cam import (  # noqa: E402
    WristMount,
    edge_margin_px,
    project_points,
    wrist_cam_pose_world,
)
from policy.relabel import latch_hold_rows  # noqa: E402

KEYS = ("object_pos", "ee_pos", "ee_quat", "gripper", "holding")


def _episodes(root: Path, include_all: bool) -> list[Path]:
    out = []
    for h5 in sorted(root.rglob("*.h5")):
        js = h5.with_suffix(".json")
        if not include_all:
            if not js.is_file():
                continue
            try:
                if not bool(json.loads(js.read_text()).get("success", False)):
                    continue
            except (OSError, ValueError):
                continue
        out.append(h5)
    return out


def _project_rows(ep: dict, rows: np.ndarray, mount: WristMount) -> tuple[np.ndarray, np.ndarray]:
    """(uv (R,2), depth (R,)) of the target centre at the given rows."""
    uv = np.full((len(rows), 2), np.nan)
    d = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        pose = wrist_cam_pose_world(ep["ee_pos"][r], ep["ee_quat"][r], mount)
        uv_i, d_i = project_points(ep["object_pos"][r], pose, mount)
        uv[i], d[i] = uv_i[0], d_i[0]
    return uv, d


def _inside(uv: np.ndarray, d: np.ndarray, mount: WristMount) -> np.ndarray:
    m = edge_margin_px(uv, mount)
    return np.isfinite(m) & (m >= 0.0) & (d > mount.near_m)


def _pct(x: np.ndarray, q: float) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", required=True)
    p.add_argument("-c", "--sim_cfg_file", default=str(FORESIGHT_ROOT / "sim" / "mode2_cfg.yaml"))
    p.add_argument("--tilts", type=float, nargs="+", default=[0.0, 15.0, 25.0, 32.0])
    p.add_argument("--row-offset", type=int, default=-1, help="report row = L + offset (default L-1)")
    p.add_argument("--all", action="store_true", help="include failed episodes too")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--out", default=None, help="write the report JSON here")
    args = p.parse_args()

    base = WristMount.from_cfg(load_yaml(args.sim_cfg_file))
    paths = _episodes(Path(args.input_dir), args.all)[: args.max_episodes]
    if not paths:
        raise SystemExit(f"no episodes under {args.input_dir}")

    eps, skipped = [], {"no_hold": 0, "missing_keys": 0, "row_out_of_range": 0}
    zdiff = []
    for h5 in paths:
        with h5py.File(h5, "r") as f:
            if not all(k in f for k in KEYS):
                skipped["missing_keys"] += 1
                continue
            ep = {k: np.asarray(f[k][:]) for k in KEYS}
            wz = np.asarray(f["wrist_cam_z"][:]) if "wrist_cam_z" in f else None
        L, _ = latch_hold_rows(ep["gripper"], ep["holding"])
        if L is None:
            skipped["no_hold"] += 1
            continue
        row = L + int(args.row_offset)
        if not 0 <= row < len(ep["ee_pos"]):
            skipped["row_out_of_range"] += 1
            continue
        if wz is not None and len(wz) > row and np.isfinite(wz[row]):
            pos, _ = wrist_cam_pose_world(ep["ee_pos"][row], ep["ee_quat"][row], base)
            zdiff.append(abs(float(wz[row]) - float(pos[2])))
        eps.append((h5, ep, row))

    report: dict = {
        "input_dir": str(args.input_dir),
        "cfg": str(args.sim_cfg_file),
        "n_episodes": len(eps),
        "skipped": skipped,
        "row": f"L{args.row_offset:+d}",
        "mount": {k: v for k, v in base.to_meta().items() if k != "tilt_deg"},
        "logged_wrist_cam_z_abs_err_mm_p50": None if not zdiff else 1000.0 * float(np.median(zdiff)),
        "tilts": {},
    }
    print(f"{len(eps)} episodes  (skipped {skipped})  row = L{args.row_offset:+d}")
    if zdiff:
        print(f"logged wrist_cam_z vs reconstructed: |Δz| p50 = {report['logged_wrist_cam_z_abs_err_mm_p50']:.1f} mm")
    print(f"{'tilt':>5} {'in_img':>7} {'u50':>6} {'v50':>6} {'d50mm':>6} "
          f"{'mpx_p5':>7} {'mpx50':>6} {'mmm_p5':>7} {'mmm50':>6} {'mm_min':>7} {'appr_in':>8} {'row0_in':>8}")
    for tilt in args.tilts:
        mount = dataclasses.replace(base, tilt_deg=float(tilt))
        uv_l, d_l, approach_in, row0_in = [], [], [], []
        for _, ep, row in eps:
            uv, d = _project_rows(ep, np.arange(row + 1), mount)
            ins = _inside(uv, d, mount)
            uv_l.append(uv[-1])
            d_l.append(d[-1])
            approach_in.append(float(ins.mean()))
            row0_in.append(bool(ins[0]))
        uv_l, d_l = np.asarray(uv_l), np.asarray(d_l)
        inside = _inside(uv_l, d_l, mount)
        m_px = edge_margin_px(uv_l, mount)
        m_mm = 1000.0 * m_px * d_l / float(mount.fx)
        rec = {
            "in_image_frac": float(inside.mean()),
            "u_p50": _pct(uv_l[:, 0], 50),
            "v_p50": _pct(uv_l[:, 1], 50),
            "depth_mm_p50": None if _pct(d_l, 50) is None else 1000.0 * _pct(d_l, 50),
            "margin_px_p5": _pct(m_px, 5),
            "margin_px_p50": _pct(m_px, 50),
            "margin_mm_p5": _pct(m_mm, 5),
            "margin_mm_p50": _pct(m_mm, 50),
            "margin_mm_min": None if not np.isfinite(m_mm).any() else float(np.nanmin(m_mm)),
            "approach_in_image_frac_mean": float(np.mean(approach_in)),
            "row0_in_image_frac": float(np.mean(row0_in)),
        }
        report["tilts"][f"{tilt:g}"] = rec

        def fmt(x, w=6):
            return f"{'—':>{w}}" if x is None else f"{x:{w}.1f}"

        print(f"{tilt:5.1f} {rec['in_image_frac']:7.3f} {fmt(rec['u_p50'])} {fmt(rec['v_p50'])} "
              f"{fmt(rec['depth_mm_p50'])} {fmt(rec['margin_px_p5'], 7)} {fmt(rec['margin_px_p50'])} "
              f"{fmt(rec['margin_mm_p5'], 7)} {fmt(rec['margin_mm_p50'])} {fmt(rec['margin_mm_min'], 7)} "
              f"{rec['approach_in_image_frac_mean']:8.3f} {rec['row0_in_image_frac']:8.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
