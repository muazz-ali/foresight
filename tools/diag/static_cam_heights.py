#!/usr/bin/env python3
"""Capture the same Mode-2 table from several static-camera heights.

One house, one object layout, arm at home. Only the static camera Z changes.
X/Y stay at the yaml pose (1.0, 0.0); tilt stays the yaml rotation.
Saves one PNG per height plus a labelled strip.

  python tools/diag/static_cam_heights.py --headless --enable_cameras --device cuda:0 \\
      -o data/diag/static_cam_heights
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HEIGHTS_M = (0.7, 0.5, 0.4, 0.3, 0.2, 0.1)


def _rgb_u8(img: np.ndarray) -> np.ndarray:
    """Drop alpha and force uint8 HxWx3 so PNG save is simple."""
    rgb = np.asarray(img)[..., :3]
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(rgb)) <= 1.0 else 1.0
        rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
    return rgb


def _hold_step(scene) -> None:
    """One control step with the arm held at the current pose."""
    ee, q = scene.get_ee_pose()
    scene.set_ee_target(ee, q, float(scene.get_gripper_open()))
    scene.step(kinematic_object=True, attach_object=False, freeze_object=False)


def _label_strip(paths: list[Path], heights: list[float], out_path: Path) -> None:
    """Glue the height frames left-to-right with a height caption on each."""
    from PIL import Image, ImageDraw, ImageFont

    tiles = [Image.open(p).convert("RGB") for p in paths]
    w, h = tiles[0].size
    bar = 36
    strip = Image.new("RGB", (w * len(tiles), h + bar), (20, 20, 20))
    draw = ImageDraw.Draw(strip)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, (tile, z) in enumerate(zip(tiles, heights)):
        strip.paste(tile, (i * w, bar))
        draw.text((i * w + 8, 8), f"Z = {z:.1f} m", fill=(255, 255, 255), font=font)
    strip.save(out_path)


def main() -> None:
    """Start Isaac, park one Mode-2 layout, snap static RGB at each height."""
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description="Static camera height sweep, same scene")
    p.add_argument("-c", "--sim_cfg_file", default=str(ROOT / "sim" / "mode2_cfg.yaml"))
    p.add_argument("-o", "--out", default=str(ROOT / "data" / "diag" / "static_cam_heights"))
    p.add_argument("--seed", type=int, default=41, help="episode seed (object layout)")
    p.add_argument("--asset-seed", type=int, default=41, help="house / mesh seed")
    p.add_argument("--warmup-steps", type=int, default=4)
    AppLauncher.add_app_launcher_args(p)
    args, _ = p.parse_known_args()
    args.enable_cameras = True
    AppLauncher(args)

    import torch
    from PIL import Image

    from sim.scene import Phase0Scene, load_cfg

    cfg = load_cfg(args.sim_cfg_file)
    if int(cfg.get("scene", {}).get("mode", 1)) != 2:
        raise RuntimeError(f"need Mode 2 cfg, got {args.sim_cfg_file}")
    # Same three objects on the table in every height shot.
    cfg["scene"]["mode2_n_on_table"] = [3, 3]
    if getattr(args, "device", None):
        cfg.setdefault("sim", {})["device"] = args.device

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    scene = Phase0Scene(cfg, enable_cameras=True, asset_seed=int(args.asset_seed))
    meta = scene.reset_episode(seed=int(args.seed), speed=0.0)
    for _ in range(int(args.warmup_steps)):
        _hold_step(scene)

    cam = scene.cameras["static_cam"]
    # Spawn used OpenGL convention; keep that tilt and only drop Z.
    quat0 = cam.data.quat_w_opengl[0].detach().clone()
    xy = cfg["static_camera"]["position"]
    cam_x, cam_y = float(xy[0]), float(xy[1])

    saved: list[Path] = []
    report = {
        "seed": int(args.seed),
        "asset_seed": int(args.asset_seed),
        "on_table": list(meta.get("on_table", [])),
        "target": meta.get("category") or meta.get("target"),
        "cam_xy": [cam_x, cam_y],
        "rotation_deg": list(cfg["static_camera"]["rotation_deg"]),
        "table_z": float(getattr(scene, "_table_z", 0.0)),
        "heights": [],
    }

    for z in HEIGHTS_M:
        pos = torch.tensor([[cam_x, cam_y, float(z)]], device=cam.device, dtype=torch.float32)
        cam.set_world_poses(positions=pos, orientations=quat0.unsqueeze(0), convention="opengl")
        for _ in range(int(args.warmup_steps)):
            _hold_step(scene)
        rgb = _rgb_u8(scene.get_images()["static_cam"])
        path = out / f"static_z{z:.1f}m.png"
        Image.fromarray(rgb).save(path)
        saved.append(path)
        read_z = float(cam.data.pos_w[0, 2].detach().cpu().item())
        report["heights"].append(
            {"z_m": float(z), "png": str(path), "read_z_m": read_z, "shape": list(rgb.shape)}
        )
        print(f"saved {path}  asked Z={z:.2f}  cam Z={read_z:.3f}  shape={rgb.shape}", flush=True)

    strip = out / "static_heights_strip.png"
    _label_strip(saved, list(HEIGHTS_M), strip)
    report["strip"] = str(strip)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("wrote", strip, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
