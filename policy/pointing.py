"""VLA pointing head (DESIGN_V3 §3 slow loop item 3, TASKS 5).

SmolVLA already runs its VLM over [static img | wrist img | language | state] each
step and throws the prefix hidden states away (only the action expert's output is
kept). This head reads those prefix states — image + language tokens only, never
the state token, so it cannot copy the 5 object numbers — and regresses the named
object's static_cam box ``[u, v, half_w, half_h]`` (px, 480×360) normalised to [0, 1].

No extra VLM forward in training: ``tap(policy)`` wraps ``model.embed_prefix`` (pad /
state masks) and hooks the VLM text model's final norm (the prefix output, called
once per policy forward — verified in lerobot 0.3.3 smolvlm_with_expert.forward).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from policy.features import IMG_H, IMG_W

_SCALE = (IMG_W, IMG_H, IMG_W, IMG_H)


def _token_grid(grid: int = 8, res: int = 512) -> torch.Tensor:
    """(grid², 2) normalised (u/W, v/H) centre of each static-cam token cell.

    Mirrors lerobot ``resize_with_pad(img, res, res)``: scale to fit, pad on the LEFT/TOP.
    Token order = row-major over the padded square (verified by the probe: median 9 px).
    """
    ratio = max(IMG_W / res, IMG_H / res)
    pad_w, pad_h = res - int(IMG_W / ratio), res - int(IMG_H / ratio)
    c = (torch.arange(grid) + 0.5) * (res / grid)
    gy, gx = torch.meshgrid(c, c, indexing="ij")
    u = (gx.reshape(-1) - pad_w) * ratio / IMG_W
    v = (gy.reshape(-1) - pad_h) * ratio / IMG_H
    return torch.stack([u, v], -1)


class PointingHead(nn.Module):
    """Language-conditioned score map over the static-cam tokens → soft-argmax box.

    query = attention-pooled language tokens; score_i = <key(static token i) + pos_i, query>;
    centre = Σ softmax(score)·cell centre + small learned offset; half box from the pooled
    feature. A generic 2-layer cross-attention decoder (tried first) fit train but did not
    transfer to unseen houses (25 px, language ignored); this one does (probe in the report).
    """

    def __init__(self, vlm_dim: int = 960, d: int = 256, grid: int = 8):
        super().__init__()
        self.kwargs = dict(vlm_dim=vlm_dim, d=d, grid=grid)
        self.grid = grid
        self.key = nn.Sequential(nn.Linear(vlm_dim, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(grid * grid, d) * 0.02)
        self.lang_score = nn.Linear(vlm_dim, 1)
        self.query = nn.Sequential(nn.Linear(vlm_dim, d), nn.GELU(), nn.Linear(d, d))
        self.offset = nn.Linear(d, 2)
        self.size = nn.Linear(d, 2)
        cells = _token_grid(grid)
        self.register_buffer("cells", cells, persistent=False)
        # Cells whose centre is in the top padding hold no image: never point there.
        self.register_buffer("cell_ok", ((cells >= 0) & (cells <= 1)).all(-1), persistent=False)

    def forward(self, tokens: torch.Tensor, keep: torch.Tensor, n_img: int) -> torch.Tensor:
        """tokens (B, P, vlm_dim) = [static | wrist | language | state] prefix states,
        keep (B, P) bool (False = pad / state), n_img = image tokens before language.
        → (B, 4) in [0, 1]: u/W, v/H, half_w/W, half_h/H."""
        n_cell = self.grid * self.grid
        if n_img < n_cell:
            raise ValueError(f"n_img={n_img} < {n_cell} static-cam tokens")
        x = tokens.to(self.pos.dtype)
        lang, lang_ok = x[:, n_img:], keep[:, n_img:]
        a = self.lang_score(lang).squeeze(-1).masked_fill(~lang_ok, float("-inf")).softmax(-1)
        q = self.query((a.unsqueeze(-1) * lang).sum(1))
        k = self.key(x[:, :n_cell]) + self.pos
        score = (k @ q.unsqueeze(-1)).squeeze(-1) / k.shape[-1] ** 0.5
        w = score.masked_fill(~self.cell_ok, float("-inf")).softmax(-1)
        feat = (w.unsqueeze(-1) * k).sum(1)
        centre = w @ self.cells + 0.1 * torch.tanh(self.offset(feat))
        return torch.cat([centre.clamp(0.0, 1.0), torch.sigmoid(self.size(feat))], -1).float()

    def save(self, path: str | Path) -> None:
        torch.save({"kwargs": self.kwargs, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> PointingHead:
        blob = torch.load(path, map_location=map_location)
        head = cls(**blob["kwargs"])
        head.load_state_dict(blob["state_dict"])
        return head


def to_px(box01: torch.Tensor) -> torch.Tensor:
    return box01 * box01.new_tensor(_SCALE[: box01.shape[-1]])


SNAP_PX = 45.0  # ≈ one token cell (60×45 px); chosen on val houses (35: 83.1 %, 45: 84.9 %, 60: 84.8 % seed hits)


def seed_args(box_px) -> tuple[np.ndarray, float, np.ndarray]:
    """Pixel box [u, v, hw, hh] → BlobTracker.start (uv0, r_px, seg): half-width disk, and for a
    tall box the upright axis shortened by r_px at each end (as StaticCamEstimator.start passes)."""
    u, v, hw, hh = (float(x) for x in box_px)
    r = max(min(hw, hh), 2.0)
    ext = max(hh - r, 0.0)
    return np.array([u, v]), r, np.array([[u, v - ext], [u, v + ext]])


def snap_to_blob(rgb: np.ndarray, box_px, radius: float = SNAP_PX) -> np.ndarray:
    """Move the predicted centre to the nearest object-sized blob within ``radius`` (else keep it).

    Tries the saturated colour mask first; if none matches (e.g. saturated wood table merging
    all pixels or pale egg on white table), falls back to local Lab foreground-vs-table contrast.
    """
    import cv2

    from perception.track import SIZE_OK, BlobTracker

    box = np.asarray(box_px, dtype=np.float64).copy()
    uv, r, seg = seed_args(box)
    disk = np.pi * r * r + 2 * r * float(np.linalg.norm(seg[1] - seg[0]))
    area_lo = max(SIZE_OK[0] * disk, 40.0)
    area_hi = SIZE_OK[1] * disk
    hit = BlobTracker()._nearest(rgb, "colour", uv, gate_px=radius, area_range=(area_lo, area_hi))
    if hit is not None:
        box[:2] = hit[0]
        return box
    # Fallback: local foreground-vs-table contrast in Lab space around uv.
    h, w = rgb.shape[:2]
    pad = int(np.ceil(radius + 30.0))
    x0, x1 = max(0, int(uv[0]) - pad), min(w, int(uv[0]) + pad + 1)
    y0, y1 = max(0, int(uv[1]) - pad), min(h, int(uv[1]) + pad + 1)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return box
    patch = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist_c = np.hypot(xx - uv[0], yy - uv[1])
    ring = (dist_c >= max(1.8 * r, 15.0)) & (dist_c <= radius + 25.0)
    if ring.sum() < 20:
        return box
    bg_med = np.median(lab[ring], axis=0)
    de = np.linalg.norm(lab - bg_med, axis=-1)
    fg = ((de > 16.0) & (dist_c <= radius + r)).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k3)
    n, _, stats, cents = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        c_global = cents[1:] + np.array([x0, y0], dtype=np.float64)
        dists = np.linalg.norm(c_global - uv, axis=1)
        ok = (areas >= area_lo) & (areas <= area_hi) & (dists < radius)
        if ok.any():
            j = int(np.argmin(np.where(ok, dists, np.inf)))
            box[:2] = c_global[j]
    return box


def label_valid(target_px: torch.Tensor) -> torch.Tensor:
    """Finite label with its centre inside the image (the tracker needs a visible target)."""
    ok = torch.isfinite(target_px).all(-1)
    u, v = target_px[..., 0], target_px[..., 1]
    return ok & (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)


def pointing_loss(pred01: torch.Tensor, target_px: torch.Tensor, beta: float = 0.01):
    """Smooth-L1 on the normalised box, invalid rows masked. → (loss, metrics dict of floats)."""
    if target_px.ndim == 3:  # LeRobot observation_delta_indices=[0] gives (B, 1, 4)
        target_px = target_px[:, -1]
    target_px = target_px.to(pred01.device, torch.float32)
    valid = label_valid(target_px)
    n = int(valid.sum())
    if n == 0:
        return pred01.sum() * 0.0, {"point_loss": 0.0, "point_px": float("nan"), "point_n": 0}
    tgt01 = torch.nan_to_num(target_px) / target_px.new_tensor(_SCALE)
    loss = F.smooth_l1_loss(pred01[valid], tgt01[valid], beta=beta)
    with torch.no_grad():
        err = (to_px(pred01[valid, :2]) - target_px[valid, :2]).norm(dim=-1).mean()
    return loss, {"point_loss": float(loss.detach()), "point_px": float(err), "point_n": n}


class _Tap:
    tokens: torch.Tensor | None = None  # (B, P, 960) VLM prefix output (after final norm)
    n_img: int = 0  # image tokens at the front of the prefix (2 cams × 64 for SmolVLA base)
    keep: torch.Tensor | None = None  # (B, P) True = image / language token (not pad, not state)
    detach: bool = True


def tap(policy) -> _Tap:
    """Attach (once) the prefix capture to a SmolVLAPolicy; returns the shared tap."""
    model = policy.model
    if policy.config.prefix_length > 0:  # tail padding would break the img|lang|state layout below
        raise ValueError("pointing tap needs SmolVLAConfig.prefix_length <= 0")
    if hasattr(model, "_pointing_tap"):
        return model._pointing_tap
    t = _Tap()
    # Frozen VLM: backprop into it reaches no trainable weight (state token is masked
    # from image/lang rows), so cut the graph and skip 16 layers of useless backward.
    t.detach = not any(p.requires_grad for p in model.vlm_with_expert.vlm.parameters())
    orig = model.embed_prefix

    def embed_prefix(*a, **k):
        embs, pad, att = orig(*a, **k)
        lang = a[2] if len(a) > 2 else k["lang_tokens"]
        t.keep = pad & ~att.bool()  # att=1 only on the state token(s) in the prefix
        t.n_img = embs.shape[1] - lang.shape[1] - int(att[0].sum())  # prefix = img | lang | state
        return embs, pad, att

    def on_norm(_m, _i, out):
        t.tokens = out.detach() if t.detach else out

    model.embed_prefix = embed_prefix  # instance attr shadows the method; not in state_dict
    model.vlm_with_expert.get_vlm_model().text_model.norm.register_forward_hook(on_norm)
    model._pointing_tap = t
    return t


def _head_input(policy):
    t = tap(policy)
    if t.tokens is None or t.keep is None or t.tokens.shape[:2] != t.keep.shape:
        raise RuntimeError("pointing tap empty or stale: run policy.forward / select_action first")
    return t.tokens, t.keep, t.n_img


def pointing_loss_from_batch(policy, head: PointingHead, batch: dict):
    """Call right after ``policy.forward(batch)`` (same autocast). Reuses its prefix states."""
    return pointing_loss(head(*_head_input(policy)), batch["observation.pointing"])


def last_box_px(policy, head: PointingHead) -> torch.Tensor:
    """(B, 4) px box from the prefix of the last policy call (free after select_action)."""
    return to_px(head(*_head_input(policy)))


@torch.no_grad()
def predict_box(policy, head: PointingHead, batch: dict) -> torch.Tensor:
    """Standalone eval: one prefix-only VLM pass (as sample_actions does) → (B, 4) px."""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    tap(policy)
    b = policy._prepare_batch(dict(batch))
    images, img_masks = policy.prepare_images(b)
    lang, lang_masks = policy.prepare_language(b)
    embs, pad, att = policy.model.embed_prefix(images, img_masks, lang, lang_masks, state=policy.prepare_state(b))
    policy.model.vlm_with_expert.forward(
        attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None, inputs_embeds=[embs, None], use_cache=False, fill_kv_cache=True,
    )
    return last_box_px(policy, head)
