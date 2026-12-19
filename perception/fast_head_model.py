"""PIPELINE STAGE: learned fast tracker — network definition + M1 crop helpers.

Moved verbatim from ``tools/diag/m1_fast_head.py`` (which now imports from here) so the
runtime wrapper ``perception/fast_head.py`` loads the SAME class and checkpoint keys.
torch is imported inside the functions: importing this module never needs torch.

Training facts the runtime must respect (read from m1_fast_head.train / to_tensor):
  * input = crop (3 ch) + template (3 ch), uint8 RGB / 255, NO mean subtraction;
  * pixels outside the image are zero (``crop`` pads with 0) — so "no information" = 0,
    and the runtime fills masked finger pixels with 0 too (same value the net has seen);
  * template = a crop of the SAME size around the seed pixel of frame 0 (context crop,
    not a tight object box);
  * output = soft-argmax of a full-resolution heatmap (encoder stride 4, ×4 upsample, so
    an S-px crop gives an S×S heatmap; cell j ↔ crop pixel j), in [0, 1]² over the crop;
    uv = crop origin + p · (S − 1).
"""

from __future__ import annotations

import numpy as np

ENCODER_STRIDE = 4  # enc: two stride-2 convs; dec upsamples ×4 back to the crop size


def crop(img: np.ndarray, cu: float, cv: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    """size×size crop centred near (cu, cv); zero padding outside. Returns crop, origin (x0, y0)."""
    x0, y0 = int(round(cu)) - size // 2, int(round(cv)) - size // 2
    pad = np.pad(img, ((size, size), (size, size), (0, 0)))
    out = pad[y0 + size: y0 + 2 * size, x0 + size: x0 + 2 * size]
    return out, np.array([x0, y0], dtype=np.float64)


def build_model():
    import torch
    from torch import nn

    def blk(i: int, o: int, s: int) -> nn.Module:
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Siam(nn.Module):
        """Crop (3) + template (3) channels → heatmap → soft-argmax centre in [0, 1]²."""

        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(blk(6, 32, 2), blk(32, 64, 2), blk(64, 64, 1))
            self.dec = nn.Sequential(nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                                     nn.Conv2d(64, 1, 1))

        def logits(self, x: torch.Tensor) -> torch.Tensor:
            """Raw heatmap (B, H, W) before the softmax (runtime confidence; no new weights)."""
            return self.dec(self.enc(x))[:, 0]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dec(self.enc(x))
            b, _, hh, ww = h.shape
            p = torch.softmax(h.view(b, -1), dim=-1).view(b, hh, ww)
            ys = torch.linspace(0, 1, hh, device=x.device)
            xs = torch.linspace(0, 1, ww, device=x.device)
            return torch.stack([(p.sum(1) * xs).sum(-1), (p.sum(2) * ys).sum(-1)], -1)

    return Siam()


def to_tensor(crops: np.ndarray, tmpl: np.ndarray, device: str):
    import torch

    x = np.concatenate([crops, tmpl], axis=-1).astype(np.float32) / 255.0  # (B,S,S,6)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
