#!/usr/bin/env python3
"""Probe: per-frame latency of candidate fast-head networks (M1 timing gate).

Measures only model compute (batch 1, GPU-synchronised) on object crops the size the
static camera actually gives (35-62 px at 0.8-1.4 m; we test 64/96/128 px inputs).
Candidates:
  * mnv3s   MobileNetV3-Small trunk + 2-number head (object centre in the crop)
  * resnet18 ResNet-18 trunk + 2-number head
  * heatmap tiny conv encoder-decoder + soft-argmax (sub-pixel centre)
  * siam    heatmap net with a template crop stacked as 3 extra channels
            (template = the VLA's pointed box, refreshed each plan)
  * gru     the 10-frame memory that turns centres into velocity (runs per frame)

Gate: one frame = crop network + GRU must stay well under 33 ms.

  python tools/diag/bench_fast_head.py --device cuda --sizes 64 96 128
Writes JSON next to --out (default: data/diag/fast_head_latency.json).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn


def _trunk_head(trunk: nn.Module, feat: int) -> nn.Module:
    return nn.Sequential(trunk, nn.Flatten(), nn.Linear(feat, 2))


def build(name: str) -> nn.Module:
    if name == "mnv3s":
        from torchvision.models import mobilenet_v3_small

        m = mobilenet_v3_small(weights=None)
        return _trunk_head(nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1)), 576)
    if name == "resnet18":
        from torchvision.models import resnet18

        m = resnet18(weights=None)
        trunk = nn.Sequential(*list(m.children())[:-1])  # up to global pool
        return _trunk_head(trunk, 512)
    if name in ("heatmap", "siam"):
        c_in = 6 if name == "siam" else 3

        def blk(i: int, o: int, s: int) -> nn.Module:
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        enc = nn.Sequential(blk(c_in, 32, 2), blk(32, 64, 2), blk(64, 64, 1))
        dec = nn.Sequential(nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                            nn.Conv2d(64, 1, 1))

        class SoftArgmax(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = dec(enc(x))  # (B,1,H,W)
                b, _, hh, ww = h.shape
                p = torch.softmax(h.view(b, -1), dim=-1).view(b, hh, ww)
                ys = torch.linspace(0, 1, hh, device=x.device)
                xs = torch.linspace(0, 1, ww, device=x.device)
                return torch.stack([(p.sum(1) * xs).sum(-1), (p.sum(2) * ys).sum(-1)], -1)

        mod = SoftArgmax()
        mod.enc, mod.dec = enc, dec  # register submodules
        return mod
    raise ValueError(name)


@torch.inference_mode()
def time_model(model: nn.Module, x: torch.Tensor, n: int, warm: int, device: str) -> dict:
    for _ in range(warm):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"median_ms": statistics.median(ts), "p95_ms": ts[int(0.95 * (len(ts) - 1))],
            "max_ms": ts[-1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sizes", type=int, nargs="+", default=[64, 96, 128])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warm", type=int, default=50)
    ap.add_argument("--half", action="store_true", help="fp16 (CUDA only)")
    ap.add_argument("--out", default="data/diag/fast_head_latency.json")
    a = ap.parse_args()
    dt = torch.float16 if (a.half and a.device.startswith("cuda")) else torch.float32
    rows = []
    for name in ("mnv3s", "resnet18", "heatmap", "siam"):
        model = build(name).to(a.device, dt).eval()
        params = sum(p.numel() for p in model.parameters())
        for s in a.sizes:
            c = 6 if name == "siam" else 3
            x = torch.randn(1, c, s, s, device=a.device, dtype=dt)
            r = time_model(model, x, a.n, a.warm, a.device)
            rows.append({"net": name, "input_px": s, "params": params, **r})
            print(f"{name:9s} {s:4d}px  params {params/1e6:5.2f}M  "
                  f"median {r['median_ms']:6.2f} ms  p95 {r['p95_ms']:6.2f} ms")
    gru = nn.GRU(input_size=3, hidden_size=64, batch_first=True).to(a.device, dt).eval()
    lin = nn.Linear(64, 6).to(a.device, dt)

    class G(nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return lin(gru(z)[0][:, -1])

    r = time_model(G(), torch.randn(1, 10, 3, device=a.device, dtype=dt), a.n, a.warm, a.device)
    rows.append({"net": "gru10", "input_px": 0, "params": sum(p.numel() for p in gru.parameters()), **r})
    print(f"gru10     10 frames  median {r['median_ms']:6.2f} ms  p95 {r['p95_ms']:6.2f} ms")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"device": a.device, "dtype": str(dt),
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
            "torch": torch.__version__}
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
