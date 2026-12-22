"""Image + label augmentation for the pointing head (policy/train_pointing.py ``--aug-copies``).

Static cam: horizontal flip + scale about the image centre + shift (box label moved exactly
with the pixels), photometric jitter, and cutout patches that never touch the named object.
Wrist cam: light photometric jitter only (its tokens are not read by the head, but they are
part of the VLM prefix the static/language tokens attend to).

Pixel convention = OpenCV's: integer coordinates are pixel centres, so ``cv2.flip(img, 1)``
sends x → (W − 1) − x and the scale centre is ((W − 1) / 2, (H − 1) / 2).
"""

from __future__ import annotations

import cv2
import numpy as np

GEOM_TRIES = 10
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def apply_geometric_aug(img_u8: np.ndarray, box_px: np.ndarray, rng: np.random.Generator, *,
                        hflip_p: float = 0.5, scale_range: tuple[float, float] = (0.85, 1.15),
                        shift_frac: float = 0.10, margin_px: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Optional h-flip, then scale about the centre + shift; box [u, v, hw, hh] moved exactly.

    Up to ``GEOM_TRIES`` draws keep the box centre ≥ ``margin_px`` inside the image; otherwise
    (or for a non-finite box) the identity → (img copy, box as float32).
    """
    H, W = img_u8.shape[:2]
    box = np.asarray(box_px, dtype=np.float64)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    if np.isfinite(box).all():
        for _ in range(GEOM_TRIES):
            flip = rng.random() < hflip_p
            s = rng.uniform(*scale_range)
            tx = rng.uniform(-shift_frac * W, shift_frac * W)
            ty = rng.uniform(-shift_frac * H, shift_frac * H)
            u = (W - 1) - box[0] if flip else box[0]
            u2 = s * (u - cx) + cx + tx
            v2 = s * (box[1] - cy) + cy + ty
            if not (margin_px <= u2 <= W - 1 - margin_px and margin_px <= v2 <= H - 1 - margin_px):
                continue
            src = cv2.flip(img_u8, 1) if flip else np.ascontiguousarray(img_u8)
            M = np.array([[s, 0.0, (1 - s) * cx + tx], [0.0, s, (1 - s) * cy + ty]], np.float64)
            out = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            return out, np.array([u2, v2, s * box[2], s * box[3]], np.float32)
    return img_u8.copy(), np.asarray(box_px).astype(np.float32)


def apply_photometric_aug(img_u8: np.ndarray, rng: np.random.Generator, *, brightness: float = 0.35,
                          contrast: float = 0.35, saturation: float = 0.30, hue_deg: float = 6.0,
                          gamma_range: tuple[float, float] = (0.80, 1.25), noise_std: float = 6.0) -> np.ndarray:
    """Brightness, contrast, HSV saturation + small hue shift (colour names stay true), gamma
    (p = 0.5) and Gaussian noise (p = 0.5, std in uint8 levels). RGB uint8 in → RGB uint8 out."""
    x = img_u8.astype(np.float32) / 255.0
    x *= 1.0 + rng.uniform(-brightness, brightness)
    mean = float((x @ _LUMA).mean())
    x = np.clip((x - mean) * (1.0 + rng.uniform(-contrast, contrast)) + mean, 0.0, 1.0)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)  # float32: H in [0, 360), S, V in [0, 1]
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + rng.uniform(-saturation, saturation)), 0.0, 1.0)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue_deg, hue_deg)) % 360.0
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.5:
        lo, hi = gamma_range
        x = np.power(np.clip(x, 0.0, 1.0), float(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
    if rng.random() < 0.5:
        x = x + rng.normal(0.0, noise_std / 255.0, x.shape).astype(np.float32)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def apply_safe_cutout(img_u8: np.ndarray, box_px: np.ndarray, rng: np.random.Generator, *, p: float = 0.35,
                      n_patches: tuple[int, int] = (1, 2), pad_px: float = 6.0) -> np.ndarray:
    """With probability p, paint 1–2 flat-colour or noise rectangles (6–18 % of W / H per side);
    a rectangle touching the box grown by ``pad_px`` is skipped, never clipped or moved."""
    out = img_u8.copy()
    box = np.asarray(box_px, dtype=np.float64)
    if rng.random() >= p or not np.isfinite(box).all():
        return out
    H, W = out.shape[:2]
    u, v, hw, hh = box[:4]
    bx0, bx1, by0, by1 = u - hw - pad_px, u + hw + pad_px, v - hh - pad_px, v + hh + pad_px
    for _ in range(int(rng.integers(n_patches[0], n_patches[1] + 1))):
        w = max(1, int(round(rng.uniform(0.06, 0.18) * W)))
        h = max(1, int(round(rng.uniform(0.06, 0.18) * H)))
        x0, y0 = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        # pixels x0 … x0 + w − 1, each covering ± 0.5 px about its centre
        if x0 - 0.5 <= bx1 and x0 + w - 0.5 >= bx0 and y0 - 0.5 <= by1 and y0 + h - 0.5 >= by0:
            continue
        if rng.random() < 0.5:
            out[y0:y0 + h, x0:x0 + w] = rng.integers(0, 256, out.shape[2], dtype=np.uint8)
        else:
            out[y0:y0 + h, x0:x0 + w] = rng.integers(0, 256, (h, w, out.shape[2]), dtype=np.uint8)
    return out


def augment_pointing_sample(static_u8: np.ndarray, wrist_u8: np.ndarray, box_px: np.ndarray,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (static, wrist, box): static = geometric + photometric + safe cutout (box follows the
    geometry), wrist = light photometric jitter only."""
    static, box = apply_geometric_aug(static_u8, box_px, rng)
    static = apply_safe_cutout(apply_photometric_aug(static, rng), box, rng)
    wrist = apply_photometric_aug(wrist_u8, rng, brightness=0.25, contrast=0.25, saturation=0.20, hue_deg=4.0,
                                  noise_std=4.0)
    return static, wrist, box
