#!/usr/bin/env python3
"""M1 accuracy probe: can a tiny learned tracker replace the HSV blob + Kalman?

Trains the template-conditioned heatmap tracker ("siam", ~58k params) on a LeRobot
dataset (static_cam frames + observation.oracle_state) and scores it closed-loop on
held-out episodes against today's StaticCamEstimator (HSV blob + Kalman).

Labels: the object centre (oracle_state[0:3]) projected with the same pinhole model
G2a uses (perception.camera.PinholeCamera.from_cfg). No Isaac.

Tracking protocol (validation):
  * frame 0: the crop and the template come from the true pixel (stand-in for the
    VLA pointing once at plan time);
  * every later frame: the crop is centred on the tracker's OWN previous output
    (closed loop, so drift is measured, not hidden);
  * --reseed-every K: re-centre on the true pixel every K frames (VLA re-pointing).
    0 = never. Both are reported.
Velocity: constant-velocity least-squares fit over the last N lifted XY points.

Gate (M1, from the error model): per-frame position RMSE <= 6.1 mm (σ_v 2 cm/s) or
<= 9.1 mm (σ_v 3 cm/s); position error <= 1 cm; velocity RMSE <= 2-3 cm/s.

  python tools/diag/m1_fast_head.py --root <lerobot_root> --device cuda
Writes <out>/report.json and one overlay MP4 per validation episode
(green = truth, red = learned, blue = HSV+Kalman).

No-GT options (S5; defaults keep the protocol above bit-for-bit):
  --repoint-every 0          alias of --reseed-every: never re-point from GT
  --seed-from pointing_box   seed / re-point pixel = the logged pointing box (H5 point_box /
                             LeRobot observation.pointing, the VLA pointing label) + optional
                             --seed-noise-px, then policy.pointing.snap_to_blob like eval; the
                             HSV baseline is seeded the same way (start_from_box)
  --plane-z box              lift on perception.estimator.box_centre_z(seed box, table_z) — the
                             eval estimate — instead of the true object height
  --report-confidence        heatmap confidence per frame (perception.fast_head.heatmap_to_uv_conf);
                             RMSE per confidence bin + thresholds (tau_keep95_good,
                             tau_precision95) for LearnedTracker.min_score
  --camera wrist             wrist frames, labels point_box_wrist where point_wrist_valid and
                             |object − TCP| <= --wrist-max-gap; lift with the wrist pose rebuilt
                             from ee pose + mount (interfaces.wrist_cam); learned arms only
  --h5-dir DIR               read collect H5s (images, labels, poses, meta table_z / wrist tilt)
                             instead of --root
  --scale-ref-px R           train + eval on scale-normalised crops (object half-size → R px;
                             perception.fast_head.sample_crop); size from the label box of the
                             previous frame (a GT SIZE aid, logged). 0 = native crops (default)
A sidecar ``siam.json`` (crop, scale_ref_px, camera, label half-size) is written next to
``siam.pt``; perception.fast_head.make_learned_tracker reads it.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Model + crop helpers live in perception/fast_head_model.py (runtime loads the same class).
from perception.fast_head_model import build_model, crop, to_tensor  # noqa: E402,F401

# DESIGN_V3 §6, verbatim.
M1_GATE_QUOTE = ("M1 (fast tracker): pre-grasp position RMSE ≤ 6.1 mm (σ_v 2 cm/s) / ≤ 9.1 mm (3 cm/s), "
                 "p95 ≤ 10 mm, velocity RMSE ≤ 2–3 cm/s, at 0/10/20/30 cm/s with distractors, 3 seeds, "
                 "same frames as HSV; full per-frame path < 33 ms p95 with the VLA running.")
GOOD_MM = 2.0  # --report-confidence: a frame is "good" below this error (mm)


# --------------------------------------------------------------------------- data
def find_cam_dir(root: Path, cam: str = "static") -> Path | None:
    cands = sorted(p for p in glob.glob(str(root / "images" / "*")) if cam in os.path.basename(p))
    return Path(cands[0]) if cands else None


def find_static_dir(root: Path) -> Path:
    d = find_cam_dir(root, "static")
    if d is None:
        raise FileNotFoundError(f"no static_cam image folder under {root / 'images'}")
    return d


def episode_frames(static_dir: Path, ep: int) -> list[str]:
    for name in (f"episode_{ep:06d}", f"episode_{ep}"):
        d = static_dir / name
        if d.is_dir():
            return sorted(glob.glob(str(d / "*.png")))
    hits = sorted(glob.glob(str(static_dir / f"*{ep:06d}*")))
    if hits and Path(hits[0]).is_dir():
        return sorted(glob.glob(str(Path(hits[0]) / "*.png")))
    raise FileNotFoundError(f"no frames for episode {ep} in {static_dir}")


def video_frames(root: Path, cam: str, ep: int) -> np.ndarray:
    """LeRobot v2 videos/chunk-*/observation.images.<cam>*/episode_XXXXXX.mp4 → (T,H,W,3) RGB (cv2)."""
    hits = sorted(glob.glob(str(root / "videos" / "*" / f"*{cam}*" / f"episode_{ep:06d}.mp4")))
    if not hits:
        raise FileNotFoundError(f"no {cam} PNG folder under images/ and no video for episode {ep} under videos/")
    import cv2

    cap = cv2.VideoCapture(hits[0])
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(out)


def _col(df, name: str) -> np.ndarray | None:
    return np.stack(df[name].to_numpy()).astype(np.float64) if name in df.columns else None


def load_dataset(root: Path, camera: str = "static") -> list[dict]:
    import pandas as pd
    from PIL import Image

    cam_dir = find_static_dir(root) if camera == "static" else find_cam_dir(root, camera)
    eps = []
    for pq in sorted(glob.glob(str(root / "data" / "*" / "*.parquet"))):
        df = pd.read_parquet(pq).sort_values("frame_index")
        ep = int(df["episode_index"].iloc[0])
        oracle = np.stack(df["observation.oracle_state"].to_numpy()).astype(np.float64)
        if cam_dir is not None:
            frames = episode_frames(cam_dir, ep)
            if len(frames) != len(df):
                raise ValueError(f"episode {ep}: {len(frames)} frames vs {len(df)} rows")
            imgs = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in frames])
        else:
            imgs = video_frames(root, camera, ep)[: len(df)]
            if len(imgs) != len(df):
                raise ValueError(f"episode {ep}: {len(imgs)} video frames vs {len(df)} rows")
        # Gripper from observation.state last channel (1=open, 0=closed) — used for pre-grasp cut.
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
        e = {"ep": ep, "t": df["timestamp"].to_numpy(np.float64),
             "pos": oracle[:, 0:3], "vel": oracle[:, 3:6], "img": imgs,
             "gripper": state[:, -1]}
        # Optional (S5): proprio TCP pose (policy.convert_h5.pack_proprio order) + pointing labels.
        e["ee_pos"], e["ee_quat"] = state[:, 0:3], state[:, 3:7]
        e["point_box"] = _col(df, "observation.pointing")
        e["point_box_wrist"] = _col(df, "observation.pointing_wrist")
        wv = _col(df, "observation.pointing_wrist_valid")
        e["point_wrist_valid"] = None if wv is None else wv.reshape(-1) > 0.5
        eps.append(e)
    if not eps:
        raise FileNotFoundError(f"no parquet episodes under {root / 'data'}")
    return eps


def load_h5_dir(d: Path, camera: str = "static", max_eps: int | None = None) -> list[dict]:
    """Collect H5s (sim/collect.py): images of ``camera``, oracle pose, TCP pose, pointing labels.

    Episode id = index in sorted path order. ``table_z`` / wrist tilt from the sibling JSON meta.
    """
    import h5py

    paths = sorted(Path(d).rglob("*.h5"))[:max_eps]
    if not paths:
        raise FileNotFoundError(f"no .h5 under {d}")
    eps = []
    for i, p in enumerate(paths):
        meta = {}
        js = p.with_suffix(".json")
        if js.is_file():
            try:
                meta = json.loads(js.read_text())
            except ValueError:
                meta = {}
        with h5py.File(p, "r") as f:
            key = f"{camera}_cam_rgb"
            if key not in f:
                raise KeyError(f"{p.name}: no {key} (collect with save_images)")
            g = lambda k: np.asarray(f[k][:]) if k in f else None  # noqa: E731
            e = {"ep": i, "path": str(p), "t": g("timestamp").astype(np.float64),
                 "pos": g("object_pos").astype(np.float64), "vel": g("object_vel").astype(np.float64),
                 "img": np.asarray(f[key][:])[..., :3].astype(np.uint8),
                 "gripper": g("gripper").astype(np.float64).reshape(-1),
                 "ee_pos": g("ee_pos"), "ee_quat": g("ee_quat"),
                 "point_box": g("point_box"), "point_box_wrist": g("point_box_wrist"),
                 "point_wrist_valid": None if g("point_wrist_valid") is None else g("point_wrist_valid").astype(bool)}
        e["table_z"] = float(meta.get("table_z", np.nan))
        tilt = meta.get("calibration", {}).get("wrist_cam", {}).get("tilt_deg")
        e["wrist_tilt_deg"] = None if tilt is None else float(tilt)
        eps.append(e)
    return eps


def pre_grasp_mask(e: dict) -> np.ndarray:
    """True on frames before the gripper closes (object not yet picked).

    Prefer gripper channel when present; fall back to object-z lift if missing.
    """
    g = e.get("gripper")
    if g is not None and np.any(g < 0.5):
        first = int(np.argmax(g < 0.5))
        m = np.zeros(len(g), dtype=bool)
        m[:first] = True
        return m
    z = e["pos"][:, 2]
    return z <= z[0] + 0.01


def pick_eps(eps_sorted: list[dict], ids: list[int] | None) -> list[dict]:
    """Select episodes by id list; None means unused split."""
    if ids is None:
        return []
    by = {e["ep"]: e for e in eps_sorted}
    missing = [i for i in ids if i not in by]
    if missing:
        raise KeyError(f"episode ids not in dataset: {missing}")
    return [by[i] for i in ids]


def segments(valid: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of consecutive valid frames (static: one run = the whole episode)."""
    out, s = [], None
    for k, v in enumerate(np.asarray(valid, bool)):
        if v and s is None:
            s = k
        elif not v and s is not None:
            out.append((s, k))
            s = None
    if s is not None:
        out.append((s, len(valid)))
    return out


def _valid(e: dict) -> np.ndarray:
    v = e.get("valid")
    return np.ones(len(e["t"]), dtype=bool) if v is None else np.asarray(v, bool)


def make_crop(img: np.ndarray, c, size: int, scale: float = 1.0) -> tuple[np.ndarray, tuple[float, float, float]]:
    """(crop, box (x0, y0, s)). s == 1 → the M1 ``crop`` (bit-identical); else scale-normalised."""
    if scale == 1.0:
        cr, org = crop(img, c[0], c[1], size)
        return cr, (float(org[0]), float(org[1]), 1.0)
    from perception.fast_head import crop_box, sample_crop

    box = crop_box(c, size, scale)
    return sample_crop(img, box, size), box


def _uv_from(p: np.ndarray, box, size: int) -> np.ndarray:
    return np.array([box[0], box[1]]) + p * (size - 1) * box[2]


def open_loop_px(model, e: dict, uv_true: np.ndarray, size: int, device: str, pre: np.ndarray,
                 scales: np.ndarray | None = None) -> np.ndarray:
    """Teacher-forced pixel error on pre-grasp frames (crop from true prev UV).

    Use this to spot overfitting: low open-loop on train + high on val = memorization;
    high open-loop on both = model/label bug, not just closed-loop drift.
    """
    import torch

    model.eval()
    sc = (lambda k: 1.0) if scales is None else (lambda k: float(scales[k]))  # noqa: E731
    err = []
    with torch.inference_mode():
        for s0, s1 in segments(_valid(e)):
            tmpl = make_crop(e["img"][s0], uv_true[s0], size, sc(s0))[0]
            for k in np.where(pre[s0:s1])[0] + s0:
                c = uv_true[max(k - 1, s0)]
                cr, box = make_crop(e["img"][k], c, size, sc(k))
                p = model(to_tensor(cr[None], tmpl[None], device))[0].cpu().numpy()
                uv = _uv_from(p, box, size)
                err.append(float(np.linalg.norm(uv - uv_true[k])))
    return np.asarray(err, dtype=np.float64)


# ----------------------------------------------------------------- pure helpers
def cv_velocity(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Least-squares constant-velocity slope of xy (N,2) over times t (N,)."""
    tc = t - t.mean()
    den = float((tc * tc).sum())
    if den <= 0:
        return np.full(2, np.nan)
    return (tc[:, None] * (xy - xy.mean(0))).sum(0) / den


def err_stats(e: np.ndarray) -> dict:
    e = np.asarray(e, dtype=np.float64)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"n": 0}
    return {"n": int(e.size), "median": float(np.median(e)), "rmse": float(np.sqrt((e ** 2).mean())),
            "p95": float(np.percentile(e, 95)), "max": float(e.max())}


def confidence_report(score: np.ndarray, err_mm: np.ndarray, good_mm: float = GOOD_MM,
                      edges=tuple(np.round(np.linspace(0.0, 1.0, 11), 2))) -> dict:
    """Position error per confidence bin + the min_score thresholds (pure numpy).

    tau_keep95_good : 5th percentile of score over frames with err < good_mm — keeping
                      score ≥ τ keeps 95% of the good frames (recall view).
    tau_precision95 : smallest τ such that ≥ 95% of frames with score ≥ τ have err < good_mm
                      (precision view); None if no τ reaches it. ``kept_frac`` = share kept.
    """
    s = np.asarray(score, np.float64)
    e = np.asarray(err_mm, np.float64)
    ok = np.isfinite(s) & np.isfinite(e)
    s, e = s[ok], e[ok]
    out: dict = {"n": int(s.size), "good_mm": float(good_mm), "bins": []}
    if s.size == 0:
        return out
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & ((s < hi) if hi < edges[-1] else (s <= hi))
        out["bins"].append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                            "rmse_mm": float(np.sqrt((e[m] ** 2).mean())) if m.any() else None,
                            "frac_good": float((e[m] < good_mm).mean()) if m.any() else None})
    good = e < good_mm
    out["frac_good_all"] = float(good.mean())
    tk = float(np.percentile(s[good], 5)) if good.any() else None
    out["tau_keep95_good"] = tk
    out["tau_keep95_good_kept_frac"] = None if tk is None else float((s >= tk).mean())
    order = np.argsort(-s)
    prec = np.cumsum(good[order]) / np.arange(1, s.size + 1)
    # τ candidates = each frame's score (descending); the smallest τ with precision ≥ 0.95.
    hit = np.where(prec >= 0.95)[0]
    if hit.size:
        j = int(hit.max())
        out["tau_precision95"] = float(s[order][j])
        out["tau_precision95_kept_frac"] = float((j + 1) / s.size)
    else:
        out["tau_precision95"], out["tau_precision95_kept_frac"] = None, 0.0
    return out


def gate_check(block: dict, arms: tuple[str, ...]) -> dict:
    """Pre-grasp numbers next to the DESIGN_V3 §6 M1 gate (pos RMSE 6.1 / 9.1 mm, p95 10 mm, vel 2–3 cm/s)."""
    out = {"quote": M1_GATE_QUOTE}
    for k in arms:
        if k not in block:
            continue
        p, v = block[k]["pos_mm_pre"], block[k]["vel_cms_pre"]
        rm, p95, vr = p.get("rmse"), p.get("p95"), v.get("rmse")
        out[k] = {"pos_rmse_mm": rm, "pos_p95_mm": p95, "vel_rmse_cms": vr,
                  "pos_rmse_le_6.1": None if rm is None else bool(rm <= 6.1),
                  "pos_rmse_le_9.1": None if rm is None else bool(rm <= 9.1),
                  "pos_p95_le_10": None if p95 is None else bool(p95 <= 10.0),
                  "vel_rmse_le_2": None if vr is None else bool(vr <= 2.0),
                  "vel_rmse_le_3": None if vr is None else bool(vr <= 3.0)}
    return out


# --------------------------------------------------------------------- training
def train(model, eps: list[dict], uv: dict, size: int, a, rng: np.random.Generator,
          scales: dict | None = None) -> list[float]:
    import torch

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sc = (lambda i, k: 1.0) if scales is None else (lambda i, k: float(scales[eps[i]["ep"]][k]))  # noqa: E731
    # Valid frames only (static: all); template per run of valid frames (static: frame 0).
    index, start_of, tmpl = [], {}, {}
    for i, e in enumerate(eps):
        for s0, s1 in segments(_valid(e)):
            tmpl[(i, s0)] = make_crop(e["img"][s0], uv[e["ep"]][s0], size, sc(i, s0))[0]
            for k in range(s0, s1):
                index.append((i, k))
                start_of[(i, k)] = s0
    losses = []
    model.train()
    for epoch in range(a.epochs):
        order = rng.permutation(len(index))
        tot, nb = 0.0, 0
        for s in range(0, len(order), a.batch):
            ids = [index[j] for j in order[s: s + a.batch]]
            crops, temps, targets = [], [], []
            for i, k in ids:
                e = eps[i]
                s0 = start_of[(i, k)]
                c = uv[e["ep"]][max(k - 1, s0)] + rng.normal(0.0, a.jitter_px, 2)  # prev pos + error
                cr, box = make_crop(e["img"][k], c, size, sc(i, k))
                if a.color_jitter > 0:
                    g = 1.0 + rng.uniform(-a.color_jitter, a.color_jitter)
                    cr = np.clip(cr.astype(np.float32) * g, 0, 255).astype(np.uint8)
                crops.append(cr)
                temps.append(tmpl[(i, s0)])
                targets.append((uv[e["ep"]][k] - np.array(box[:2])) / ((size - 1) * box[2]))
            x = to_tensor(np.stack(crops), np.stack(temps), a.device)
            y = torch.tensor(np.stack(targets), dtype=torch.float32, device=a.device)
            loss = (model(x) - y).abs().mean() * (size - 1)  # L1 in pixels
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        losses.append(tot / max(nb, 1))
        print(f"epoch {epoch + 1:3d}/{a.epochs}  train L1 {losses[-1]:.3f} px", flush=True)
    return losses


# ------------------------------------------------------------------------- eval
def run_learned(model, e: dict, uv0: np.ndarray, uv_true: np.ndarray, size: int, reseed: int, device: str, *,
                seed_uv: np.ndarray | None = None, scales: np.ndarray | None = None, report_conf: bool = False):
    """Closed-loop learned track. Returns (uv (T,2), step ms list, score (T,) or None).

    Starts (and re-starts after invalid frames, wrist) at ``seed_uv[k]`` (default: truth);
    ``reseed`` K re-centres every K frames on the seed of the frame before (VLA re-point).
    ``report_conf``: heatmap confidence (fast_head.heatmap_to_uv_conf, global refine) per
    frame from ``Siam.logits``; the uv itself stays ``Siam.forward`` (the M1 number).
    """
    import torch

    model.eval()
    T = len(e["t"])
    valid = _valid(e)
    seeds = uv_true if seed_uv is None else seed_uv
    sc = (lambda k: 1.0) if scales is None else (lambda k: float(scales[k]))  # noqa: E731
    out = np.full((T, 2), np.nan)
    conf = np.full(T, np.nan) if report_conf else None
    ms = []
    tmpl, c = None, None
    if report_conf:
        from perception.fast_head import heatmap_to_uv_conf
    with torch.inference_mode():
        for k in range(T):
            if not valid[k]:
                tmpl = None
                continue
            if tmpl is None:  # run start: template + crop from the seed pixel (frame 0: uv0)
                c = np.asarray(uv0 if (k == 0 and seed_uv is None) else seeds[k], np.float64)
                if not np.all(np.isfinite(c)):
                    continue
                tmpl = make_crop(e["img"][k], c, size, sc(k))[0]
            if reseed and k % reseed == 0:
                prev = seeds[k - 1] if k > 0 else (uv0 if seed_uv is None else seeds[0])
                if k > 0 and valid[k - 1] and np.all(np.isfinite(prev)):
                    c = prev  # VLA re-points from the frame it saw
                elif k == 0:
                    c = prev
            cr, box = make_crop(e["img"][k], c, size, sc(k))
            t0 = time.perf_counter()
            x = to_tensor(cr[None], tmpl[None], device)
            p = model(x)[0].cpu().numpy()
            ms.append((time.perf_counter() - t0) * 1000.0)
            uv = _uv_from(p, box, size)
            out[k] = uv
            if report_conf:
                r = heatmap_to_uv_conf(model.logits(x)[0].float().cpu().numpy(), box, size, refine="global")
                conf[k] = 0.0 if r is None else r[1]
            c = uv
    return out, ms, conf


def run_baseline(cfg: dict, e: dict, *, seed_box: np.ndarray | None = None, table_z: float = 0.0,
                 plane_z: float | None = None):
    """HSV + Kalman. Default: GT spawn seed (start). ``seed_box``: pointing-box seed
    (start_from_box, plane_z = box_centre_z, like eval). ``plane_z`` overrides the height."""
    from perception.estimator import StaticCamEstimator

    est = StaticCamEstimator.from_cfg(cfg)
    if seed_box is not None:
        est.start_from_box(e["img"][0], seed_box, table_z)
    else:
        est.start(e["img"][0], e["pos"][0])
    if plane_z is not None:
        est.plane_z = float(plane_z)
    xy, vel = [], []
    for k in range(len(e["t"])):
        st = est.step(e["img"][k], float(e["t"][k]))
        if st is None:
            xy.append([np.nan, np.nan])
            vel.append([np.nan, np.nan])
        else:
            xy.append(st.position[:2])
            vel.append(st.velocity[:2])
    return np.asarray(xy, dtype=np.float64), np.asarray(vel, dtype=np.float64)


def corrupt_episode(e: dict, rng: np.random.Generator, *, noise_std: float, blur_k: int,
                    brightness: float) -> dict:
    """Eval-only image stress: Gaussian noise, optional blur, per-frame brightness.

    Does not touch labels. Call on a copy before tracking so train stays clean.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("cv2 required for --eval-blur-k / realism stress") from exc
    imgs = e["img"].copy()
    ksz = int(blur_k)
    if ksz > 0 and ksz % 2 == 0:
        ksz += 1  # GaussianBlur needs an odd kernel
    for i in range(len(imgs)):
        x = imgs[i].astype(np.float32)
        if brightness > 0:
            x *= 1.0 + float(rng.uniform(-brightness, brightness))
        if noise_std > 0:
            x += rng.normal(0.0, noise_std, size=x.shape)
        x = np.clip(x, 0, 255).astype(np.uint8)
        if ksz >= 3:
            x = cv2.GaussianBlur(x, (ksz, ksz), 0)
        imgs[i] = x
    out = dict(e)
    out["img"] = imgs
    return out


def score(cam, e: dict, uv_pred: np.ndarray, n_vel: int, pre_lift: np.ndarray, xy=None, vel=None,
          z: np.ndarray | None = None, lift=None) -> dict:
    """Errors vs oracle. Learned: lift pixels at the true centre height, then CV-fit velocity.

    ``z`` (T,) lift height (default: true centre height); ``lift(k, uv, z) -> xy`` replaces
    ``cam.lift`` (wrist: pose rebuilt from the TCP pose).
    """
    zz = e["pos"][:, 2] if z is None else np.asarray(z, np.float64)

    def _lift(k, u, zk):
        if not np.all(np.isfinite(u)):
            return [np.nan, np.nan]
        try:
            return cam.lift(u, float(zk)) if lift is None else lift(k, u, float(zk))
        except ValueError:
            return [np.nan, np.nan]

    if xy is None:
        xy = np.array([_lift(k, u, zk) for k, (u, zk) in enumerate(zip(uv_pred, zz))], dtype=np.float64)
    if vel is None:
        vel = np.full_like(xy, np.nan)
        for k in range(n_vel - 1, len(xy)):
            vel[k] = cv_velocity(e["t"][k - n_vel + 1: k + 1], xy[k - n_vel + 1: k + 1])
    pe = np.linalg.norm(xy - e["pos"][:, :2], axis=1) * 1000.0      # mm
    ve = np.linalg.norm(vel - e["vel"][:, :2], axis=1) * 100.0      # cm/s
    return {"pos_mm_all": pe, "vel_cms_all": ve, "pos_mm_pre": pe[pre_lift], "vel_cms_pre": ve[pre_lift]}


def write_video(path: Path, e: dict, uv_true, uv_learn, uv_base) -> None:
    try:
        import cv2
    except ImportError:
        print("cv2 missing: skip video", path)
        return
    h, w = e["img"].shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for k in range(len(e["t"])):
        fr = cv2.cvtColor(e["img"][k], cv2.COLOR_RGB2BGR)
        for uv, col in ((uv_true[k], (0, 200, 0)), (uv_learn[k], (0, 0, 255)), (uv_base[k], (255, 120, 0))):
            if np.all(np.isfinite(uv)):
                cv2.circle(fr, (int(round(uv[0])), int(round(uv[1]))), 4, col, 2)
        vw.write(fr)
    vw.release()


# --------------------------------------------------------------------- S5 helpers
def prepare_camera(eps: list[dict], cam, a) -> dict:
    """Labels uv (T,2) per episode + ``e["valid"]`` + ``e["box"]`` (seed boxes of this camera)."""
    uv = {}
    for e in eps:
        T = len(e["t"])
        if a.camera == "static":
            uv[e["ep"]] = np.stack([cam.project(p) for p in e["pos"]])
            e["valid"] = None  # every frame
            e["box"] = e.get("point_box")
        else:
            wb, wv = e.get("point_box_wrist"), e.get("point_wrist_valid")
            if wb is None or wv is None or e.get("ee_pos") is None:
                raise KeyError(f"episode {e['ep']}: --camera wrist needs point_box_wrist, point_wrist_valid, ee pose")
            gap = np.linalg.norm(e["pos"] - e["ee_pos"], axis=1)
            v = np.asarray(wv, bool) & np.isfinite(wb[:, :2]).all(1) & (gap <= a.wrist_max_gap)
            e["valid"] = v
            lab = np.full((T, 2), np.nan)
            lab[v] = wb[v, :2]
            uv[e["ep"]] = lab
            e["box"] = wb
    return uv


def label_r_px(eps: list[dict]) -> dict:
    """Half-size min(half_w, half_h) of this camera's label box over valid frames (choose --scale-ref-px)."""
    r = []
    for e in eps:
        b = e.get("box")
        if b is None:
            continue
        v = _valid(e) & np.isfinite(b).all(1)
        r.append(np.minimum(b[v, 2], b[v, 3]))
    r = np.concatenate(r) if r else np.array([])
    return err_stats(r) | ({"p5": float(np.percentile(r, 5))} if r.size else {})


def scale_series(e: dict, ref: float) -> np.ndarray | None:
    """Per-frame crop scale from the label box of the PREVIOUS frame (GT size aid; logged)."""
    if ref <= 0:
        return None
    from perception.fast_head import crop_scale

    b = e.get("box")
    if b is None:
        raise KeyError(f"episode {e['ep']}: --scale-ref-px needs the camera's pointing box")
    r = np.minimum(b[:, 2], b[:, 3])
    prev = np.r_[r[:1], r[:-1]]
    r_use = np.where(np.isfinite(prev), prev, r)  # run start: no previous label → this frame's
    return np.array([crop_scale(float(x), ref) for x in r_use])


def pointing_seeds(e: dict, a, rng: np.random.Generator) -> np.ndarray:
    """Seed pixel per frame = box centre (+ N(0, --seed-noise-px)) snapped like eval (no GT position)."""
    from policy.pointing import snap_to_blob

    b = e.get("box")
    if b is None:
        raise KeyError(f"episode {e['ep']}: --seed-from pointing_box needs point_box (H5) / observation.pointing")
    out = np.full((len(b), 2), np.nan)
    valid = _valid(e)
    for k in range(len(b)):
        if not np.all(np.isfinite(b[k])) or not valid[k]:
            continue
        bk = np.asarray(b[k], np.float64).copy()
        if a.seed_noise_px > 0:
            bk[:2] += rng.normal(0.0, a.seed_noise_px, 2)
        out[k] = snap_to_blob(e["img"][k], bk)[:2]
    return out


def box_plane_z(cam, e: dict, seed_uv0, table_z: float) -> float:
    """perception.estimator.box_centre_z of the static seed box (centre = snapped seed when the
    static camera is seeded from the box; wrist runs use the raw static box: no static image)."""
    from perception.estimator import box_centre_z

    b = e.get("point_box")
    if b is None:
        raise KeyError(f"episode {e['ep']}: --plane-z box needs the static point_box")
    b0 = np.asarray(b[0], np.float64).copy()
    if seed_uv0 is not None and np.all(np.isfinite(seed_uv0)):
        b0[:2] = seed_uv0
    return box_centre_z(cam, b0, table_z)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="LeRobot dataset root (meta/ data/ images/ or videos/)")
    src.add_argument("--h5-dir", help="collect H5 folder (static/wrist_cam_rgb, point_box*, ee pose)")
    ap.add_argument("--max-episodes", type=int, default=None, help="--h5-dir: first N files")
    ap.add_argument("--cfg", default=str(ROOT / "sim" / "phase0_cfg.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "diag" / "m1_fast_head"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--jitter-px", type=float, default=6.0, help="crop-centre error seen in training")
    ap.add_argument("--color-jitter", type=float, default=0.2)
    ap.add_argument("--val-episodes", type=int, default=4,
                    help="legacy: last N episodes as val (ignored if --train-eps set)")
    ap.add_argument("--train-eps", type=int, nargs="+", default=None,
                    help="explicit train episode ids (e.g. 0..11 16 17)")
    ap.add_argument("--val-eps", type=int, nargs="+", default=None,
                    help="explicit val episode ids")
    ap.add_argument("--test-eps", type=int, nargs="+", default=None,
                    help="explicit test episode ids (scored, not trained)")
    ap.add_argument("--n-vel", type=int, default=10, help="frames in the velocity fit")
    ap.add_argument("--reseed-every", "--repoint-every", dest="reseed_every", type=int, default=7,
                    help="VLA re-point period (frames); 0=never (no GT re-point)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", default=None,
                    help="load siam.pt and skip training (for eval-only stress / re-score)")
    # Eval-only realism stress (train images stay clean).
    ap.add_argument("--eval-noise-std", type=float, default=0.0,
                    help="Gaussian sensor noise σ in pixel units (0-255 scale) at eval")
    ap.add_argument("--eval-blur-k", type=int, default=0,
                    help="Gaussian blur kernel size at eval (0=off; odd, e.g. 5)")
    ap.add_argument("--eval-brightness", type=float, default=0.0,
                    help="Per-frame brightness jitter ±fraction at eval (e.g. 0.2)")
    # S5 no-GT options (defaults = the protocol above).
    ap.add_argument("--seed-from", choices=["gt", "pointing_box"], default="gt",
                    help="seed / re-point pixel: true projected centre, or pointing box + snap_to_blob")
    ap.add_argument("--seed-noise-px", type=float, default=0.0,
                    help="--seed-from pointing_box: N(0, σ) px added to the box centre before the snap "
                    "(VLA token grid lands ~11 px off)")
    ap.add_argument("--plane-z", choices=["gt", "box"], default="gt",
                    help="lift height: true object centre z, or box_centre_z(seed box, table_z)")
    ap.add_argument("--table-z", type=float, default=0.0, help="table height (H5 meta table_z wins)")
    ap.add_argument("--report-confidence", action="store_true",
                    help="heatmap confidence per frame; RMSE per confidence bin + min_score thresholds")
    ap.add_argument("--camera", choices=["static", "wrist"], default="static")
    ap.add_argument("--wrist-max-gap", type=float, default=0.20,
                    help="--camera wrist: frames with |object − TCP| <= this (m) and a valid label")
    ap.add_argument("--wrist-tilt", type=float, default=None,
                    help="--camera wrist: override wrist_camera.tilt_deg (default: H5 meta, else --cfg)")
    ap.add_argument("--scale-ref-px", type=float, default=0.0,
                    help="scale-normalised crops (object half-size → this many px); 0 = native (default)")
    a = ap.parse_args()

    import torch

    from interfaces.config import load_yaml
    from perception.camera import PinholeCamera

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    seed_rng = np.random.default_rng(a.seed + 1)  # separate stream: default rng sequence unchanged
    cfg = load_yaml(a.cfg)
    cam = PinholeCamera.from_cfg(cfg)
    eps = load_dataset(Path(a.root), a.camera) if a.root else load_h5_dir(Path(a.h5_dir), a.camera, a.max_episodes)
    uv = prepare_camera(eps, cam, a)
    r_stats = label_r_px(eps)
    scales = {e["ep"]: scale_series(e, a.scale_ref_px) for e in eps} if a.scale_ref_px > 0 else None
    wrist_lift = None
    if a.camera == "wrist":
        from interfaces.wrist_cam import WristMount
        from perception.wrist_measure import lift_wrist

        base_mount = WristMount.from_cfg(cfg)

        def wrist_lift(e):
            tilt = a.wrist_tilt if a.wrist_tilt is not None else e.get("wrist_tilt_deg")
            m = base_mount if tilt is None else dataclasses.replace(base_mount, tilt_deg=float(tilt))
            return lambda k, u, z: lift_wrist(u, z, e["ee_pos"][k], e["ee_quat"][k], m)
    eps_sorted = sorted(eps, key=lambda e: e["ep"])
    if a.train_eps is not None:
        tr = pick_eps(eps_sorted, a.train_eps)
        val = pick_eps(eps_sorted, a.val_eps)
        test = pick_eps(eps_sorted, a.test_eps)
        used = set(a.train_eps) | set(a.val_eps or []) | set(a.test_eps or [])
        leftover = [e["ep"] for e in eps_sorted if e["ep"] not in used]
        if leftover:
            print(f"warning: episodes not in any split: {leftover}")
    else:
        val, tr = eps_sorted[-a.val_episodes:], eps_sorted[:-a.val_episodes]
        test = []
    print(f"train {len(tr)} eps {[e['ep'] for e in tr]} / {sum(len(e['t']) for e in tr)} frames")
    print(f"val   {len(val)} eps {[e['ep'] for e in val]} / {sum(len(e['t']) for e in val)} frames")
    print(f"test  {len(test)} eps {[e['ep'] for e in test]} / {sum(len(e['t']) for e in test)} frames")
    if a.camera == "wrist":
        nv = sum(int(_valid(e).sum()) for e in eps)
        print(f"wrist: {nv} valid labelled frames (gap <= {a.wrist_max_gap} m)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model().to(a.device)
    if a.load:
        # Eval-only path: reuse a trained head (stress tests should not retrain).
        model.load_state_dict(torch.load(a.load, map_location=a.device, weights_only=True))
        losses = []
        print(f"loaded {a.load} (skip train)", flush=True)
    else:
        losses = train(model, tr, uv, a.crop, a, rng, scales=scales)
        torch.save(model.state_dict(), out / "siam.pt")
        # Sidecar for perception.fast_head.make_learned_tracker (siam.pt itself unchanged).
        (out / "siam.json").write_text(json.dumps({
            "crop": a.crop, "scale_ref_px": a.scale_ref_px, "camera": a.camera,
            "label_r_px": r_stats, "train_eps": [e["ep"] for e in tr]}, indent=2))

    static_hsv = a.camera == "static"
    trackers = ("learned_reseed", "learned_noreseed") + (("hsv_kalman", "hsv_cv") if static_hsv else ())

    def eval_split(name: str, split: list[dict], write_vid: bool) -> dict:
        """Closed-loop + open-loop scores on one split; pre = before gripper close."""
        if not split:
            return {}
        agg = {k: {"pos_mm_all": [], "vel_cms_all": [], "pos_mm_pre": [], "vel_cms_pre": []}
               for k in trackers}
        px_err_pre, ol_px, lat, per_ep = [], [], [], []
        conf_rows = {"learned_reseed": ([], []), "learned_noreseed": ([], [])}
        stress = a.eval_noise_std > 0 or a.eval_blur_k > 0 or a.eval_brightness > 0
        for e0 in split:
            # Eval-only corrupt; labels / oracle stay on the clean episode.
            e = (corrupt_episode(e0, rng, noise_std=a.eval_noise_std, blur_k=a.eval_blur_k,
                                 brightness=a.eval_brightness) if stress else e0)
            ut = uv[e["ep"]]
            pre = pre_grasp_mask(e0) & _valid(e0)
            sc_e = None if scales is None else scales[e["ep"]]
            seed_uv = pointing_seeds(e, a, seed_rng) if a.seed_from == "pointing_box" else None
            table_z = e0.get("table_z", np.nan)
            table_z = float(a.table_z) if not np.isfinite(table_z) else float(table_z)
            z = None
            if a.plane_z == "box":
                s0 = None if (seed_uv is None or a.camera != "static") else seed_uv[0]
                z = np.full(len(e0["t"]), box_plane_z(cam, e0, s0, table_z))
            u_rs, ms, c_rs = run_learned(model, e, ut[0], ut, a.crop, a.reseed_every, a.device,
                                         seed_uv=seed_uv, scales=sc_e, report_conf=a.report_confidence)
            u_nr, _, c_nr = run_learned(model, e, ut[0], ut, a.crop, 0, a.device,
                                        seed_uv=seed_uv, scales=sc_e, report_conf=a.report_confidence)
            lat += ms
            px_pre = np.linalg.norm(u_rs - ut, axis=1)[pre]
            px_err_pre.append(px_pre)
            ol = open_loop_px(model, e, ut, a.crop, a.device, pre, scales=sc_e)
            ol_px.append(ol)
            lift = None if wrist_lift is None else wrist_lift(e0)
            rows = {"learned_reseed": score(cam, e0, u_rs, a.n_vel, pre, z=z, lift=lift),
                    "learned_noreseed": score(cam, e0, u_nr, a.n_vel, pre, z=z, lift=lift)}
            bxy = None
            if static_hsv:
                seed_box = None
                if seed_uv is not None:
                    seed_box = np.asarray(e0["point_box"][0], np.float64).copy()
                    seed_box[:2] = seed_uv[0]
                # Same height as the learned arm: box z, or the true z (box seed would set box z).
                bz = z[0] if z is not None else (float(e0["pos"][0, 2]) if seed_box is not None else None)
                bxy, bvel = run_baseline(cfg, e, seed_box=seed_box, table_z=table_z, plane_z=bz)
                # hsv_cv: same CV window as learned — fair same-frame velocity comparison.
                rows["hsv_kalman"] = score(cam, e0, None, a.n_vel, pre, xy=bxy, vel=bvel)
                rows["hsv_cv"] = score(cam, e0, None, a.n_vel, pre, xy=bxy, vel=None)
            for k, r in rows.items():
                for f in agg[k]:
                    agg[k][f].append(r[f])
            if a.report_confidence:
                for k, cc in (("learned_reseed", c_rs), ("learned_noreseed", c_nr)):
                    conf_rows[k][0].append(cc[pre])
                    conf_rows[k][1].append(rows[k]["pos_mm_pre"])
            rec = {
                "ep": e["ep"], "n_pre": int(pre.sum()),
                "learned_reseed_pos_mm": err_stats(rows["learned_reseed"]["pos_mm_pre"]),
                "learned_reseed_vel_cms": err_stats(rows["learned_reseed"]["vel_cms_pre"]),
                "open_loop_px": err_stats(ol),
                "closed_loop_px_reseed": err_stats(px_pre),
            }
            if static_hsv:
                rec.update({"hsv_pos_mm": err_stats(rows["hsv_kalman"]["pos_mm_pre"]),
                            "hsv_kalman_vel_cms": err_stats(rows["hsv_kalman"]["vel_cms_pre"]),
                            "hsv_cv_vel_cms": err_stats(rows["hsv_cv"]["vel_cms_pre"])})
            if z is not None:
                rec["plane_z_box"], rec["plane_z_err_mm"] = float(z[0]), float((z[0] - e0["pos"][0, 2]) * 1e3)
            if seed_uv is not None:  # pointing seed (+ snap) vs the true pixel, all seeded frames
                rec["seed_err_px"] = err_stats(np.linalg.norm(seed_uv - ut, axis=1))
            per_ep.append(rec)
            if write_vid:
                ub = np.full_like(ut, np.nan)
                if bxy is not None:
                    zb = e0["pos"][:, 2] if z is None else z
                    ub = np.array([cam.project(np.r_[p, zz]) if np.all(np.isfinite(p)) else [np.nan, np.nan]
                                   for p, zz in zip(bxy, zb)])
                write_video(out / f"{name}_ep{e['ep']:03d}.mp4", e, ut, u_rs, ub)
        def _cat(vs: list) -> np.ndarray:
            return np.concatenate(vs) if vs else np.array([])

        block = {k: {f: err_stats(_cat(v)) for f, v in d.items()} for k, d in agg.items()}
        block["learned_px_err_reseed_pre"] = err_stats(_cat(px_err_pre))
        block["open_loop_px_pre"] = err_stats(_cat(ol_px))
        block["learned_step_ms_incl_host"] = err_stats(np.array(lat) if lat else np.array([]))
        block["per_episode"] = per_ep
        block["gate_check"] = gate_check(block, trackers)
        if a.report_confidence:
            block["confidence"] = {k: confidence_report(_cat(s), _cat(err)) for k, (s, err) in conf_rows.items()}
        return block

    report = {
        "data": {"root": a.root, "h5_dir": a.h5_dir, "camera": a.camera,
                 "train_eps": [e["ep"] for e in tr],
                 "val_eps": [e["ep"] for e in val], "test_eps": [e["ep"] for e in test],
                 "pre_grasp": "frames before gripper < 0.5 (object not yet picked)",
                 "speeds_note": "single speed per dataset; see oracle |v|",
                 "label_r_px": r_stats},
        "aids": {"seed": a.seed_from, "seed_noise_px": a.seed_noise_px, "repoint_every": a.reseed_every,
                 "repoint_source": "truth" if a.seed_from == "gt" else "pointing_box+snap",
                 "plane_z": a.plane_z, "scale_ref_px": a.scale_ref_px,
                 "scale_size_source": "label box of the previous frame (GT size)" if a.scale_ref_px > 0 else None},
        "train_l1_px": losses, "args": vars(a),
        "gate": {"pos_rmse_mm_for_2cms": 6.1, "pos_rmse_mm_for_3cms": 9.1,
                 "pos_max_mm": 10.0, "vel_rmse_cms": [2.0, 3.0]},
        # Train closed-loop: if this is also bad, bug; if train good / held-out bad, overfit.
        "split_train": eval_split("train", tr, write_vid=False),
        "split_val": eval_split("val", val, write_vid=True),
        "split_test": eval_split("test", test, write_vid=True) if test else {},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    def _print_split(label: str, block: dict) -> None:
        if not block:
            return
        ol = block.get("open_loop_px_pre", {})
        print(f"\n=== {label} (pre-grasp) ===")
        print(f"  open-loop px     RMSE {ol.get('rmse', float('nan')):6.2f}  median {ol.get('median', float('nan')):6.2f}")
        for k in trackers:
            if k not in block:
                continue
            r = block[k]
            print(f"  {k:17s} pos RMSE {r['pos_mm_pre'].get('rmse', float('nan')):6.2f} mm "
                  f"median {r['pos_mm_pre'].get('median', float('nan')):6.2f} "
                  f"p95 {r['pos_mm_pre'].get('p95', float('nan')):6.2f} | vel RMSE "
                  f"{r['vel_cms_pre'].get('rmse', float('nan')):6.2f} cm/s")
        print("  M1 gate (DESIGN_V3 §6): pos RMSE <= 6.1 mm (2 cm/s) / 9.1 mm (3 cm/s), p95 <= 10 mm, "
              "vel RMSE <= 2-3 cm/s")
        for k, g in block.get("gate_check", {}).items():
            if k == "quote":
                continue
            print(f"    {k:17s} rmse<=6.1 {g['pos_rmse_le_6.1']}  rmse<=9.1 {g['pos_rmse_le_9.1']}  "
                  f"p95<=10 {g['pos_p95_le_10']}  vel<=2 {g['vel_rmse_le_2']}  vel<=3 {g['vel_rmse_le_3']}")
        for k, c in block.get("confidence", {}).items():
            print(f"  confidence {k}: n {c['n']}  good(<{GOOD_MM} mm) {c.get('frac_good_all')}  "
                  f"tau_keep95_good {c.get('tau_keep95_good')} (keeps {c.get('tau_keep95_good_kept_frac')})  "
                  f"tau_precision95 {c.get('tau_precision95')} (keeps {c.get('tau_precision95_kept_frac')})")

    print(f"aids: seed={a.seed_from} repoint_every={a.reseed_every} plane_z={a.plane_z} camera={a.camera} "
          f"scale_ref_px={a.scale_ref_px}  label half-size px {r_stats}")
    _print_split("TRAIN", report["split_train"])
    _print_split("VAL", report["split_val"])
    _print_split("TEST", report["split_test"])
    print("wrote", out / "report.json")


if __name__ == "__main__":
    main()
