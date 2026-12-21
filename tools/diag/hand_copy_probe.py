#!/usr/bin/env python3
"""Does the action model copy its own hand? Offline probe on TEST-house demo frames (no Isaac).

2026-12-21: at v=0 the policy moved d_k ≈ +16 mm along the finger axis at the close while the
estimate was right (tools/diag/close_bias.py). Cause: with label_shift the rolled proprio is the
expert's previous command, so hand − p̂ ≈ d_0 (corr 1.00) and the model learned to repeat its hand;
in closed loop an offset then decays only by (1 − gain) per plan. Fix: --no-hand-xy-input.

Frames: static (v = 0) test episodes, the last ``--frames`` rows before the first close, Δ = 0.
Reports (mm, world frame, median over frames and slots 0..7):
  * open-loop d_k (label is 0 here: the expert commands the object at v = 0);
  * gains: change of d_k per 15 mm of hand X / Y and cond Y (−1 = target follows the object,
    0 = ignores it), cond Z −10 mm, wrist image ±20 px;
  * loop: hand put at object + e, e ← d_k(e) for ``--iters`` plans (the hand reaches each target;
    images stay the demo ones). A copycat keeps e far from 0; a fixed model lands on d_k at once.
The model reads what the runtime would: ``hand_to_model`` with the checkpoint's hand_xy_input.

Conda: dynamicVLA_training.
  python tools/diag/hand_copy_probe.py --checkpoint runs/pilot/action_v1/pretrained_model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.train_smolvla import _collate, _to_device, split_from_file  # noqa: E402
from policy.transforms import AugConfig, hand_to_model, load_frames  # noqa: E402
from tools.diag.pilot_offline_eval import EvalItems, episode_info  # noqa: E402

SLOTS = 8  # n_action_steps the eval executes per plan


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-root", default="runs/pilot/lerobot_v1")
    p.add_argument("--repo-id", default="pilot")
    p.add_argument("--split-file", default="runs/pilot/house_split.json")
    p.add_argument("--episodes", type=int, default=30, help="static test episodes")
    p.add_argument("--frames", type=int, default=15, help="rows before the first close (every 3rd)")
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--start-mm", type=float, default=15.0, help="loop start: hand at object + this in Y")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    root, ckpt = Path(a.dataset_root), Path(a.checkpoint)
    meta = LeRobotDataset(repo_id=a.repo_id, root=root, episodes=[0]).meta
    fps = float(meta.fps)
    _, _, split = split_from_file(root, int(meta.total_episodes), Path(a.split_file))
    src = {json.loads(x)["episode_index"]: json.loads(x) for x in
           (root / "meta" / "source_h5.jsonl").read_text().splitlines() if x.strip()}
    eps = [e for e in split["test_episodes_excluded"] if src[e]["speed_m_s"] == 0.0][: a.episodes]
    fr = load_frames(ckpt)
    hand_xy = fr.get("hand_xy_input", True)
    pol = SmolVLAPolicy.from_pretrained(str(ckpt)).to(a.device).eval()
    chunk = int(pol.config.chunk_size)
    aug = AugConfig(seed=0, pos_noise_std=0.0, vel_noise_std=0.0, ee_noise_std=0.0, chunk_size=chunk, dt=1 / fps,
                    cond_frame=fr["cond_frame"], action_frame=fr["action_frame"], label_shift=True,
                    delta_min=float(fr.get("delta_min", 0.0)), delta_max=float(fr.get("delta_max", 0.2)),
                    hand_xy_input=True)  # real hand in the batch; the probe masks like the runtime
    base = LeRobotDataset(repo_id=a.repo_id, root=root, episodes=list(range(max(eps) + 1)),
                          delta_timestamps={"action": [i / fps for i in range(chunk + aug.extra_action_steps())]},
                          video_backend="pyav")
    edi, info = base.episode_data_index, episode_info(root, eps)
    rows = [(int(edi["from"][e]) + j, 0) for e in eps if info[e]["close"]
            for j in range(max(0, info[e]["close"] - a.frames), info[e]["close"], 3)]
    loader = DataLoader(EvalItems(base, aug, rows), batch_size=10, shuffle=False, num_workers=6, collate_fn=_collate)
    gen = torch.Generator(device=a.device)

    def predict(b, noise, state=None, **img):
        st = b["observation.state"] if state is None else state
        vb = {k: v for k, v in b.items() if k.startswith("observation.") or k == "task"}
        vb.update(img)
        vb["observation.state"] = hand_to_model(st, hand_xy, b["free"])
        with torch.inference_mode():
            out = pol.predict_action_chunk(vb, noise=noise.clone())
        return out[:, :SLOTS, :3].float()

    def shifted(b, i, dv):
        s = b["observation.state"].clone()
        s[..., i] += dv
        return s

    res: dict[str, list] = {}
    for bi, b in enumerate(loader):
        b = _to_device(b, a.device)
        n = b["observation.state"].shape[0]
        gen.manual_seed(bi)
        noise = torch.randn((n, chunk, int(pol.config.max_action_dim)), generator=gen, device=a.device)
        wk = next(k for k in b if k.startswith("observation.images") and "wrist" in k)
        base_d = predict(b, noise)
        var = {
            "hand_x+15": predict(b, noise, shifted(b, 0, 0.015)), "hand_y+15": predict(b, noise, shifted(b, 1, 0.015)),
            "hand_y-15": predict(b, noise, shifted(b, 1, -0.015)), "cond_y+15": predict(b, noise, shifted(b, 9, 0.015)),
            "cond_z-10": predict(b, noise, shifted(b, 10, -0.010)),
            "wrist_u+20": predict(b, noise, **{wk: torch.roll(b[wk], 20, -1)}),
            "wrist_u-20": predict(b, noise, **{wk: torch.roll(b[wk], -20, -1)}),
        }
        res.setdefault("base", []).append(base_d.cpu().numpy())
        for k, v in var.items():
            res.setdefault(k, []).append((v - base_d).cpu().numpy())
        # Loop: hand XY = p̂ XY (cond 8:10, Δ = 0 → object now) + e; e ← mean over slots of d_k.
        e = torch.zeros(n, 2, device=a.device)
        e[:, 1] = a.start_mm / 1e3
        traj = [e[:, 1].clone()]
        for _ in range(a.iters):
            s = b["observation.state"].clone()
            s[..., 0:2] = s[..., 8:10] + e
            e = predict(b, noise, s)[:, :, 0:2].mean(1)
            traj.append(e[:, 1].clone())
        res.setdefault("loop_y", []).append(torch.stack(traj, 1).cpu().numpy())
    R = {k: np.concatenate(v) * 1e3 for k, v in res.items()}
    med = lambda x: np.round(np.median(x.reshape(-1, x.shape[-1]), 0), 2).tolist()  # noqa: E731
    out = {
        "checkpoint": str(ckpt), "hand_xy_input": hand_xy, "episodes": len(eps), "frames": int(len(R["base"])),
        "open_loop_d_k_mm": med(R["base"]),
        "change_mm": {k: med(R[k]) for k in res if k not in ("base", "loop_y")},
        "gain_hand_y": round(float(np.median(R["hand_y+15"][..., 1]) / 15.0), 3),
        "gain_hand_x": round(float(np.median(R["hand_x+15"][..., 0]) / 15.0), 3),
        "gain_cond_y": round(float(np.median(R["cond_y+15"][..., 1]) / 15.0), 3),
        "loop_y_mm": np.round(np.median(R["loop_y"], 0), 2).tolist(),
    }
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
