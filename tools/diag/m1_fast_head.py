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
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- data
def find_static_dir(root: Path) -> Path:
    cands = sorted(p for p in glob.glob(str(root / "images" / "*")) if "static" in os.path.basename(p))
    if not cands:
        raise FileNotFoundError(f"no static_cam image folder under {root / 'images'}")
    return Path(cands[0])


def episode_frames(static_dir: Path, ep: int) -> list[str]:
    for name in (f"episode_{ep:06d}", f"episode_{ep}"):
        d = static_dir / name
        if d.is_dir():
            return sorted(glob.glob(str(d / "*.png")))
    hits = sorted(glob.glob(str(static_dir / f"*{ep:06d}*")))
    if hits and Path(hits[0]).is_dir():
        return sorted(glob.glob(str(Path(hits[0]) / "*.png")))
    raise FileNotFoundError(f"no frames for episode {ep} in {static_dir}")


def load_dataset(root: Path) -> list[dict]:
    import pandas as pd
    from PIL import Image

    static_dir = find_static_dir(root)
    eps = []
    for pq in sorted(glob.glob(str(root / "data" / "*" / "*.parquet"))):
        df = pd.read_parquet(pq).sort_values("frame_index")
        ep = int(df["episode_index"].iloc[0])
        oracle = np.stack(df["observation.oracle_state"].to_numpy()).astype(np.float64)
        frames = episode_frames(static_dir, ep)
        if len(frames) != len(df):
            raise ValueError(f"episode {ep}: {len(frames)} frames vs {len(df)} rows")
        imgs = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in frames])
        eps.append({"ep": ep, "t": df["timestamp"].to_numpy(np.float64),
                    "pos": oracle[:, 0:3], "vel": oracle[:, 3:6], "img": imgs})
    if not eps:
        raise FileNotFoundError(f"no parquet episodes under {root / 'data'}")
    return eps


# ----------------------------------------------------------------- pure helpers
def crop(img: np.ndarray, cu: float, cv: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    """size×size crop centred near (cu, cv); zero padding outside. Returns crop, origin (x0, y0)."""
    x0, y0 = int(round(cu)) - size // 2, int(round(cv)) - size // 2
    pad = np.pad(img, ((size, size), (size, size), (0, 0)))
    out = pad[y0 + size: y0 + 2 * size, x0 + size: x0 + 2 * size]
    return out, np.array([x0, y0], dtype=np.float64)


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


# ----------------------------------------------------------------------- model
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


# --------------------------------------------------------------------- training
def train(model, eps: list[dict], uv: dict, size: int, a, rng: np.random.Generator) -> list[float]:
    import torch

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    index = [(i, k) for i, e in enumerate(eps) for k in range(len(e["t"]))]
    tmpl = {i: crop(e["img"][0], *uv[e["ep"]][0], size)[0] for i, e in enumerate(eps)}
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
                c = uv[e["ep"]][max(k - 1, 0)] + rng.normal(0.0, a.jitter_px, 2)  # prev pos + error
                cr, org = crop(e["img"][k], c[0], c[1], size)
                if a.color_jitter > 0:
                    g = 1.0 + rng.uniform(-a.color_jitter, a.color_jitter)
                    cr = np.clip(cr.astype(np.float32) * g, 0, 255).astype(np.uint8)
                crops.append(cr)
                temps.append(tmpl[i])
                targets.append((uv[e["ep"]][k] - org) / (size - 1))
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
def run_learned(model, e: dict, uv0: np.ndarray, uv_true: np.ndarray, size: int, reseed: int, device: str):
    import torch

    model.eval()
    tmpl = crop(e["img"][0], uv0[0], uv0[1], size)[0]
    out, ms = [], []
    c = uv0.copy()
    with torch.inference_mode():
        for k in range(len(e["t"])):
            if reseed and k % reseed == 0:
                c = uv_true[k - 1] if k > 0 else uv0  # VLA re-points from the frame it saw
            cr, org = crop(e["img"][k], c[0], c[1], size)
            t0 = time.perf_counter()
            p = model(to_tensor(cr[None], tmpl[None], device))[0].cpu().numpy()
            ms.append((time.perf_counter() - t0) * 1000.0)
            uv = org + p * (size - 1)
            out.append(uv)
            c = uv
    return np.stack(out), ms


def run_baseline(cfg: dict, e: dict):
    from perception.estimator import StaticCamEstimator

    est = StaticCamEstimator.from_cfg(cfg)
    est.start(e["img"][0], e["pos"][0])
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


def score(cam, e: dict, uv_pred: np.ndarray, n_vel: int, pre_lift: np.ndarray, xy=None, vel=None) -> dict:
    """Errors vs oracle. Learned: lift pixels at the true centre height, then CV-fit velocity."""
    if xy is None:
        xy = np.array([cam.lift(u, float(z)) if np.all(np.isfinite(u)) else [np.nan, np.nan]
                       for u, z in zip(uv_pred, e["pos"][:, 2])])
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="LeRobot dataset root (meta/ data/ images/)")
    ap.add_argument("--cfg", default=str(ROOT / "sim" / "phase0_cfg.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "diag" / "m1_fast_head"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--jitter-px", type=float, default=6.0, help="crop-centre error seen in training")
    ap.add_argument("--color-jitter", type=float, default=0.2)
    ap.add_argument("--val-episodes", type=int, default=4)
    ap.add_argument("--n-vel", type=int, default=10, help="frames in the velocity fit")
    ap.add_argument("--reseed-every", type=int, default=7, help="VLA re-point period (frames); 0=never")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch

    from interfaces.config import load_yaml
    from perception.camera import PinholeCamera

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = load_yaml(a.cfg)
    cam = PinholeCamera.from_cfg(cfg)
    eps = load_dataset(Path(a.root))
    uv = {e["ep"]: np.stack([cam.project(p) for p in e["pos"]]) for e in eps}
    eps_sorted = sorted(eps, key=lambda e: e["ep"])
    val, tr = eps_sorted[-a.val_episodes:], eps_sorted[:-a.val_episodes]
    print(f"train {len(tr)} eps / {sum(len(e['t']) for e in tr)} frames; "
          f"val {len(val)} eps / {sum(len(e['t']) for e in val)} frames")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model().to(a.device)
    losses = train(model, tr, uv, a.crop, a, rng)
    torch.save(model.state_dict(), out / "siam.pt")

    agg = {k: {"pos_mm_all": [], "vel_cms_all": [], "pos_mm_pre": [], "vel_cms_pre": []}
           for k in ("learned_reseed", "learned_noreseed", "hsv_kalman")}
    px_err, lat = [], []
    for e in val:
        ut = uv[e["ep"]]
        pre = e["pos"][:, 2] <= e["pos"][0, 2] + 0.01  # before the object is lifted
        u_rs, ms = run_learned(model, e, ut[0], ut, a.crop, a.reseed_every, a.device)
        u_nr, _ = run_learned(model, e, ut[0], ut, a.crop, 0, a.device)
        lat += ms
        px_err.append(np.linalg.norm(u_rs - ut, axis=1))
        bxy, bvel = run_baseline(cfg, e)
        rows = {"learned_reseed": score(cam, e, u_rs, a.n_vel, pre),
                "learned_noreseed": score(cam, e, u_nr, a.n_vel, pre),
                "hsv_kalman": score(cam, e, None, a.n_vel, pre, xy=bxy, vel=bvel)}
        for k, r in rows.items():
            for f in agg[k]:
                agg[k][f].append(r[f])
        ub = np.array([cam.project(np.r_[p, z]) if np.all(np.isfinite(p)) else [np.nan, np.nan]
                       for p, z in zip(bxy, e["pos"][:, 2])])
        write_video(out / f"val_ep{e['ep']:03d}.mp4", e, ut, u_rs, ub)

    report = {"data": {"root": a.root, "train_eps": [e["ep"] for e in tr], "val_eps": [e["ep"] for e in val],
                       "speeds_note": "single speed per dataset; see oracle |v|"},
              "speed_mps_median": float(np.median(np.concatenate(
                  [np.linalg.norm(e["vel"][:, :2], axis=1) for e in val]))),
              "train_l1_px": losses, "args": vars(a),
              "learned_px_err_reseed": err_stats(np.concatenate(px_err)),
              "learned_step_ms_incl_host": err_stats(np.array(lat)),
              "gate": {"pos_rmse_mm_for_2cms": 6.1, "pos_rmse_mm_for_3cms": 9.1,
                       "pos_max_mm": 10.0, "vel_rmse_cms": [2.0, 3.0]}}
    for k, d in agg.items():
        report[k] = {f: err_stats(np.concatenate(v)) for f, v in d.items()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    for k in ("learned_reseed", "learned_noreseed", "hsv_kalman"):
        r = report[k]
        print(f"{k:17s} pos pre-lift RMSE {r['pos_mm_pre'].get('rmse', float('nan')):6.2f} mm "
              f"median {r['pos_mm_pre'].get('median', float('nan')):6.2f} | vel pre-lift RMSE "
              f"{r['vel_cms_pre'].get('rmse', float('nan')):6.2f} cm/s")
    print("wrote", out / "report.json")


if __name__ == "__main__":
    main()
