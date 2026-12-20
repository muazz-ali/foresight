"""PIPELINE STAGE: learned fast tracker at runtime (camera pixels in, (uv, score) out).

Why this file exists (DESIGN_V3 §5–6, TASKS 13):
  The template-heatmap "siam" net (``perception/fast_head_model.py``, trained by
  ``tools/diag/m1_fast_head.py``) gave 0.68–1.02 mm pre-grasp RMSE vs HSV 2.2–2.6 mm in
  M1 — but only with GT aids (GT template seed, GT re-point every 7 frames, true object
  height, no confidence). This wrapper removes the runtime-side aids:
    * seed = the pointing box (after ``snap_to_blob``), never GT;
    * a per-frame CONFIDENCE from the heatmap shape (no retraining), so a lost track
      returns None and the caller falls back to HSV / coasts;
    * one template PER CAMERA instance (static and wrist never share a template);
    * scale-normalised crops so the wrist view (object area ×4 during descent) and the
      static view feed the same network objects of the size it was trained on.

Protocol (same as ``perception.wrist_measure`` trackers):
  ``start(rgb, uv, r_px, mask) -> bool``, ``track(rgb, uv_pred, r_px, mask) -> (uv, score) | None``.

Pure numpy here (tested in ``tests/test_fast_head_runtime.py``): crop geometry
(``crop_box`` / ``sample_crop`` / ``crop_to_image``), ``heatmap_to_uv_conf``. torch only
inside ``load_fast_head`` (lazy), so importing this module never needs torch.

Crop geometry. A crop box is ``(x0, y0, s)``: crop pixel (row i, col j) samples image
point (u, v) = (x0 + j·s, y0 + i·s) (pixel (row r, col c) has centre (u=c, v=r), the
convention of ``perception.camera`` / ``wrist_measure``). ``crop_box(uv, size, s)`` uses
x0 = round(u) − (size//2)·s, so s = 1 reproduces ``fast_head_model.crop`` (M1) exactly.
s > 1 (object bigger than the reference) is anti-aliased by s×s supersampling.

Masked pixels (finger mask, True = hidden) and pixels outside the image are 0: the
training code feeds uint8 / 255 with no mean subtraction and pads outside the image with
0, so 0 is the one "no information" value the net has seen (``fast_head_model`` doc).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Heatmap confidence defaults (PLACEHOLDERS until ``m1_fast_head.py --report-confidence``
# measures the threshold; see ``heatmap_to_uv_conf``).
PEAK_WIN = 6  # half-width (heatmap cells) of the peak window: 13×13 ≈ 3×3 encoder cells (stride 4)
MASS_FULL = 0.5  # peak-window softmax mass that counts as fully confident
PSR_FULL = 4.0  # peak-window mass / largest side-window mass that counts as fully confident
FLAT_EPS = 1e-6  # max − min logit below this: no peak at all → None


# ============================================================================ crop geometry
def crop_scale(r_px: float, ref_r_px: float | None, lo: float = 0.5, hi: float = 4.0) -> float:
    """Image px per crop px so an object of half-size ``r_px`` appears at ``ref_r_px`` in the crop.

    ``ref_r_px`` None / non-finite / ≤ 0, or ``r_px`` non-finite → 1 (native crop, M1 protocol).
    """
    if ref_r_px is None or not np.isfinite(ref_r_px) or ref_r_px <= 0 or not np.isfinite(r_px) or r_px <= 0:
        return 1.0
    return float(np.clip(float(r_px) / float(ref_r_px), lo, hi))


def crop_box(uv, size: int, scale: float = 1.0) -> tuple[float, float, float]:
    """``(x0, y0, s)`` of a ``size``-px crop centred near ``uv`` (see module doc)."""
    u, v = (float(x) for x in np.asarray(uv, dtype=np.float64).reshape(2))
    half = (int(size) // 2) * float(scale)
    return float(np.round(u)) - half, float(np.round(v)) - half, float(scale)


def crop_to_image(p_crop, box) -> np.ndarray:
    """Crop pixel coordinates (x = col, y = row; floats) → image (u, v)."""
    x0, y0, s = box
    p = np.asarray(p_crop, dtype=np.float64).reshape(2)
    return np.array([x0 + p[0] * s, y0 + p[1] * s])


def image_to_crop(uv, box) -> np.ndarray:
    """Inverse of ``crop_to_image``."""
    x0, y0, s = box
    u = np.asarray(uv, dtype=np.float64).reshape(2)
    return np.array([(u[0] - x0) / s, (u[1] - y0) / s])


def _bilinear_grid(pad: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Separable bilinear sample of a 1-px zero-bordered image at image coords (ys × xs)."""
    hp, wp = pad.shape[:2]
    yy = np.clip(ys + 1.0, 0.0, hp - 1.0)
    xx = np.clip(xs + 1.0, 0.0, wp - 1.0)
    y0 = np.minimum(np.floor(yy).astype(np.int64), hp - 2)
    x0 = np.minimum(np.floor(xx).astype(np.int64), wp - 2)
    wy = (yy - y0)[:, None, None]
    wx = (xx - x0)[None, :, None]
    rows = pad[y0] * (1.0 - wy) + pad[y0 + 1] * wy  # (Ny, Wp, C)
    return rows[:, x0] * (1.0 - wx) + rows[:, x0 + 1] * wx  # (Ny, Nx, C)


def sample_crop(img: np.ndarray, box, size: int, mask: np.ndarray | None = None) -> np.ndarray:
    """``size×size×C`` uint8 crop at ``box`` (bilinear; outside image / masked = 0).

    s = 1 with an integer origin returns exactly the M1 ``crop`` pixels. s > 1 averages
    ceil(s)² sub-samples per crop pixel (box anti-alias); s < 1 is plain bilinear.
    """
    a = np.asarray(img)
    if a.ndim == 2:
        a = a[..., None]
    a = a[..., :3]
    h, w = a.shape[:2]
    x0, y0, s = (float(x) for x in box)
    size = int(size)
    n = max(1, int(math.ceil(s - 1e-9))) if s > 1.0 else 1
    offs = ((np.arange(n) + 0.5) / n - 0.5) * s if n > 1 else np.zeros(1)
    base = np.arange(size, dtype=np.float64) * s
    xs = (x0 + base[:, None] + offs[None, :]).reshape(-1)
    ys = (y0 + base[:, None] + offs[None, :]).reshape(-1)
    # Only the rows/cols the crop touches (+1 px), zero-bordered.
    u_lo, u_hi = int(np.floor(xs.min())) - 1, int(np.ceil(xs.max())) + 2
    v_lo, v_hi = int(np.floor(ys.min())) - 1, int(np.ceil(ys.max())) + 2
    cu0, cu1, cv0, cv1 = max(u_lo, 0), min(u_hi, w), max(v_lo, 0), min(v_hi, h)
    pad = np.zeros((v_hi - v_lo + 2, u_hi - u_lo + 2, a.shape[2]), dtype=np.float32)
    if cu1 > cu0 and cv1 > cv0:
        sub = a[cv0:cv1, cu0:cu1].astype(np.float32)
        if mask is not None:
            sub = sub * (~np.asarray(mask, dtype=bool)[cv0:cv1, cu0:cu1])[..., None]
        pad[cv0 - v_lo + 1: cv1 - v_lo + 1, cu0 - u_lo + 1: cu1 - u_lo + 1] = sub
    out = _bilinear_grid(pad, ys - v_lo, xs - u_lo)  # pad has its own +1 border handled inside
    if n > 1:
        out = out.reshape(size, n, size, n, -1).mean(axis=(1, 3))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ============================================================================ heatmap → uv, confidence
def _box_sum(p: np.ndarray, w: int) -> np.ndarray:
    """Sum of ``p`` over the (2w+1)² window centred on each cell (clipped at the edges)."""
    hh, ww = p.shape
    c = np.zeros((hh + 1, ww + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    i = np.arange(hh)
    j = np.arange(ww)
    i0, i1 = np.clip(i - w, 0, hh), np.clip(i + w + 1, 0, hh)
    j0, j1 = np.clip(j - w, 0, ww), np.clip(j + w + 1, 0, ww)
    return c[i1][:, j1] - c[i0][:, j1] - c[i1][:, j0] + c[i0][:, j0]


def heatmap_to_uv_conf(
    heat: np.ndarray,
    crop_box: tuple[float, float, float],
    out_size: int,
    *,
    win: int = PEAK_WIN,
    mass_full: float = MASS_FULL,
    psr_full: float = PSR_FULL,
    refine: str = "local",
) -> tuple[np.ndarray, float, dict[str, float]] | None:
    """Raw heatmap logits (H, W) → ``(uv image px, score ∈ [0, 1], info)`` or None (flat / non-finite).

    p = softmax(heat) over all cells (the training softmax). Peak = argmax cell.
      mass = Σ p over the (2·win+1)² window at the peak.
      psr  = mass / (largest Σ p over any window whose centre is > 2·win cells from the
             peak, i.e. a non-overlapping side window). This is a peak-to-MAX-sidelobe
             ratio on the probability map, not MOSSE's (peak − mean)/std: on a 128² map a
             second, equal peak covers so little of the sidelobe area that mean/std barely
             moves, while this ratio drops to ~1.
      score = sqrt(min(mass / mass_full, 1) · clip((psr − 1) / (psr_full − 1), 0, 1)).
    Single sharp peak → ~1; two equal peaks → ~0 (psr ≈ 1); flat → None.
    Sub-cell centre: soft-argmax of p inside the peak window (``refine="local"``, robust to
    a second blob) or over the whole map (``"global"`` = ``Siam.forward``, the M1 number).
    Cell (i, j) of an H×W map is crop pixel (j·(S−1)/(W−1), i·(S−1)/(H−1)), S = ``out_size``
    (``torch.linspace(0, 1, W)`` in training), then ``crop_to_image`` with ``crop_box``.
    """
    h = np.asarray(heat, dtype=np.float64)
    if h.ndim == 3:
        h = h.reshape(h.shape[-2:])
    if h.ndim != 2 or h.size < 4 or not np.all(np.isfinite(h)):
        return None
    if float(h.max() - h.min()) < FLAT_EPS:
        return None
    hh, ww = h.shape
    p = np.exp(h - h.max())
    p /= p.sum()
    i_pk, j_pk = np.unravel_index(int(np.argmax(h)), h.shape)
    w = max(int(win), 0)
    S = _box_sum(p, w)
    mass = float(S[i_pk, j_pk])
    ii, jj = np.meshgrid(np.arange(hh), np.arange(ww), indexing="ij")
    side = np.maximum(np.abs(ii - i_pk), np.abs(jj - j_pk)) > 2 * w
    side_max = float(S[side].max()) if side.any() else 0.0
    psr = mass / side_max if side_max > 0 else float("inf")
    mass_n = min(mass / max(float(mass_full), 1e-9), 1.0)
    psr_n = 1.0 if not np.isfinite(psr) else float(np.clip((psr - 1.0) / max(float(psr_full) - 1.0, 1e-9), 0.0, 1.0))
    score = float(np.sqrt(mass_n * psr_n))
    if refine == "global":
        q = p
        ci, cj = float((q.sum(1) * np.arange(hh)).sum()), float((q.sum(0) * np.arange(ww)).sum())
    elif refine == "local":
        i0, i1 = max(i_pk - w, 0), min(i_pk + w + 1, hh)
        j0, j1 = max(j_pk - w, 0), min(j_pk + w + 1, ww)
        q = p[i0:i1, j0:j1]
        q = q / q.sum()
        ci = float((q.sum(1) * np.arange(i0, i1)).sum())
        cj = float((q.sum(0) * np.arange(j0, j1)).sum())
    else:
        raise ValueError(f"refine must be 'local' or 'global', got {refine!r}")
    S_ = float(out_size)
    px = cj * (S_ - 1.0) / max(ww - 1, 1)
    py = ci * (S_ - 1.0) / max(hh - 1, 1)
    uv = crop_to_image((px, py), crop_box)
    info = {"mass": mass, "psr": float(psr), "peak_i": float(i_pk), "peak_j": float(j_pk)}
    return uv, score, info


# ============================================================================ model loading (lazy torch)
_MODEL_CACHE: dict[tuple[str, str], tuple[Callable, dict]] = {}


def read_ckpt_meta(ckpt: str | Path) -> dict[str, Any]:
    """Sidecar ``<ckpt stem>.json`` written by m1_fast_head (crop size, scale ref); {} if absent."""
    p = Path(ckpt).with_suffix(".json")
    if p.is_file():
        try:
            return dict(json.loads(p.read_text()))
        except (OSError, ValueError):
            return {}
    return {}


def load_fast_head(ckpt: str | Path, device: str = "auto") -> tuple[Callable, dict]:
    """``(infer, meta)``; ``infer(crop_u8 (S,S,3), template_u8 (S,S,3)) -> logits (S,S) float64``.

    Loads ``perception.fast_head_model.build_model`` + the m1 ``siam.pt`` state dict once per
    (path, device) (cached: eval builds a TrackRuntime per episode). ``device="auto"`` →
    cuda if available. BatchNorm in eval mode; ``torch.inference_mode``.
    """
    import torch

    from perception.fast_head_model import build_model, to_tensor

    if device in (None, "", "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (str(Path(ckpt).resolve()), str(device))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    model = build_model().to(device)
    state = torch.load(str(ckpt), map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    def infer(crop_u8: np.ndarray, tmpl_u8: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            h = model.logits(to_tensor(crop_u8[None], tmpl_u8[None], device))[0]
        return h.float().cpu().numpy().astype(np.float64)

    meta = read_ckpt_meta(ckpt)
    meta.setdefault("ckpt", str(ckpt))
    meta["device"] = str(device)
    _MODEL_CACHE[key] = (infer, meta)
    return infer, meta


# ============================================================================ tracker
class LearnedTracker:
    """Template-heatmap tracker with heatmap confidence (protocol of ``wrist_measure`` trackers).

    ``infer``: ``(crop_u8, template_u8) -> logits (H, W)`` (``load_fast_head`` or a test stub).
    ``size``: network crop side (px; m1 ``--crop``, default 128).
    ``ref_r_px``: object half-size (px) the crop is normalised to. None → the r_px given to
      ``start`` (scale 1 at seed = the M1 native crop; later frames follow size changes).
      Set it for a camera whose object size differs from the training camera (wrist:
      the object's static-view half-size, or the m1 ``scale_ref_px`` the net was trained at).
    ``min_score``: below → ``track`` returns None (caller falls back). PLACEHOLDER: set it
      from ``m1_fast_head.py --report-confidence`` (``tau_keep95_good``).
    ``refresh_alpha`` > 0 enables template refresh: after ``refresh_k`` consecutive frames
      with score ≥ ``refresh_score`` that the CV fit ACCEPTED (``feedback(True)``), the
      template becomes (1 − α)·T + α·crop at the tracked uv. Default 0 = off (drift guard:
      never refresh from an unconfirmed frame, e.g. the hand entering the crop).
    """

    def __init__(
        self,
        infer: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        size: int = 128,
        ref_r_px: float | None = None,
        min_scale: float = 0.5,
        max_scale: float = 4.0,
        min_score: float = 0.3,
        win: int = PEAK_WIN,
        mass_full: float = MASS_FULL,
        psr_full: float = PSR_FULL,
        refine: str = "local",
        start_gate_r: float = 1.0,
        refresh_alpha: float = 0.0,
        refresh_score: float = 0.8,
        refresh_k: int = 5,
        name: str = "learned",
    ) -> None:
        self.infer = infer
        self.size = int(size)
        self.ref_r_px = ref_r_px
        self.min_scale, self.max_scale = float(min_scale), float(max_scale)
        self.min_score = float(min_score)
        self.conf_kw = {"win": int(win), "mass_full": float(mass_full), "psr_full": float(psr_full),
                        "refine": str(refine)}
        self.start_gate_r = float(start_gate_r)
        self.refresh_alpha = float(refresh_alpha)
        self.refresh_score = float(refresh_score)
        self.refresh_k = int(refresh_k)
        self.name = name
        self.template: np.ndarray | None = None
        self._r0 = float("nan")
        self.n_start = self.n_track = self.n_none = self.n_refresh = 0
        self._streak = 0
        self.last_score = float("nan")
        self.last_info: dict[str, float] = {}
        self.last_uv: np.ndarray | None = None
        self._last_frame: tuple | None = None

    # ------------------------------------------------------------------ helpers
    def scale(self, r_px: float) -> float:
        ref = self.ref_r_px if self.ref_r_px is not None else self._r0
        return crop_scale(r_px if np.isfinite(r_px) else self._r0, ref, self.min_scale, self.max_scale)

    def _run(self, rgb, uv, r_px, mask):
        box = crop_box(uv, self.size, self.scale(r_px))
        cr = sample_crop(rgb, box, self.size, mask)
        res = heatmap_to_uv_conf(self.infer(cr, self.template), box, self.size, **self.conf_kw)
        return res

    # ------------------------------------------------------------------ protocol
    def start(self, rgb, uv, r_px, mask) -> bool:
        """Store THIS camera's template at ``uv``; True if a self-check finds it again (score ≥ min)."""
        self.template = None
        self._streak = 0
        uv = np.asarray(uv, dtype=np.float64).reshape(-1)[:2]
        if not np.all(np.isfinite(uv)) or not (np.isfinite(r_px) and r_px > 0):
            return False
        self._r0 = float(r_px)
        box = crop_box(uv, self.size, self.scale(r_px))
        self.template = sample_crop(rgb, box, self.size, mask)
        self.n_start += 1
        hit = self.track(rgb, uv, r_px, mask)
        if hit is None or np.hypot(*(hit[0] - uv)) > max(self.start_gate_r * float(r_px), 3.0):
            self.template = None
            return False
        return True

    def track(self, rgb, uv_pred, r_px, mask):
        """(uv image px, score) or None (no template, flat heatmap, or score < ``min_score``)."""
        self.last_score, self.last_info, self.last_uv = float("nan"), {}, None
        if self.template is None or uv_pred is None or not np.all(np.isfinite(np.asarray(uv_pred, float))):
            return None
        self.n_track += 1
        res = self._run(rgb, np.asarray(uv_pred, np.float64).reshape(2), r_px, mask)
        if res is None:
            self.n_none += 1
            self._streak = 0
            return None
        uv, score, info = res
        self.last_score, self.last_info, self.last_uv = float(score), info, uv
        if score < self.min_score:
            self.n_none += 1
            self._streak = 0
            return None
        self._last_frame = (rgb, uv.copy(), float(r_px), mask)
        return uv, float(score)

    def feedback(self, accepted: bool) -> bool:
        """Caller says whether the CV fit accepted this frame's point. Returns True if refreshed."""
        if self.refresh_alpha <= 0 or self.template is None:
            return False
        ok = bool(accepted) and np.isfinite(self.last_score) and self.last_score >= self.refresh_score
        self._streak = self._streak + 1 if ok else 0
        if self._streak < self.refresh_k or self._last_frame is None:
            return False
        rgb, uv, r_px, mask = self._last_frame
        new = sample_crop(rgb, crop_box(uv, self.size, self.scale(r_px)), self.size, mask).astype(np.float32)
        a = self.refresh_alpha
        self.template = np.clip(np.rint((1 - a) * self.template.astype(np.float32) + a * new), 0, 255).astype(np.uint8)
        self.n_refresh += 1
        return True

    def stats(self) -> dict[str, int]:
        return {"n_start": self.n_start, "n_track": self.n_track, "n_none": self.n_none, "n_refresh": self.n_refresh}


def make_learned_tracker(ckpt: str | Path, device: str = "auto", **kw: Any) -> LearnedTracker:
    """LearnedTracker on a checkpoint (model shared via the cache; template is per instance).

    Crop size from the sidecar json (``crop``, default 128). ``ref_r_px`` defaults to the
    sidecar ``scale_ref_px`` when the net was trained on scale-normalised crops (> 0).
    """
    infer, meta = load_fast_head(ckpt, device)
    kw.setdefault("size", int(meta.get("crop", 128)))
    ref = float(meta.get("scale_ref_px", 0.0) or 0.0)
    if ref > 0:
        kw.setdefault("ref_r_px", ref)
    return LearnedTracker(infer, **kw)
