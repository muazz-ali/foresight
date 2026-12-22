"""Train the VLA pointing head (DESIGN_V3 §3 slow loop item 3, TASKS 5 / claim C7).

The action policy trains with the VLM frozen (``train_expert_only``), so the prefix
states the head reads are the same in and out of the action loop: train the head
offline on cached frozen prefix tokens, one forward per (frame, instruction).

Samples per pre-grasp frame (N frames per demo, before ``holding``):
  * target     — the episode instruction, label = H5 ``point_box`` of that frame;
  * distractor — one per still on-table distractor: an instruction composed for that
    object (same generator as the dataset), label = its box projected from the json
    pose (Mode 2 pins distractors to that pose every substep, so it is exact).
Without the distractor samples the head ignores language (points at the target 53%
of the time when told to point at a distractor; chance 39%).

Usage (training env)::

    CUDA_VISIBLE_DEVICES=0 python -m policy.train_pointing \\
        --data data/mode2_smoke_20261219 --out runs/pointing/seen_v1 --frames 12 \\
        --split-file runs/pilot/house_split.json   # fit train, select on val, report test houses

``--aug-copies N`` adds N augmented copies (policy/pointing_aug.py) of every train sample;
val / test stay clean. ``--cache <tokens.pt>`` reuses an existing clean cache.

Writes ``<out>/tokens.pt`` (fp16 cache, reused on rerun with the same settings),
``<out>/tokens_aug.pt`` (augmented train cache, with ``--aug-copies``),
``<out>/pointing_head.pt`` (``PointingHead.load``) and ``<out>/report.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

from policy.features import default_language, object_key
from policy.pointing import PointingHead, label_valid, pointing_loss, seed_args, snap_to_blob, to_px

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
N_CELL = 64  # static-cam tokens (8×8) at the front of the prefix; only these + language are cached
PRE_GRASP_MARGIN = 10  # frames before the first ``holding`` frame: target still free on the table
ISAAC_PY = "/home/gpuadmin/anaconda3/envs/dynamicVLA_isaac/bin/python"  # has pxr; training env does not
GPU_CACHE_MAX_BYTES = 1_500_000_000  # train_head: bigger token caches stay on CPU (shared GPU), batches gathered


def resolve_h5(h5: str | Path, data_dirs: list[Path] | None = None) -> Path:
    """H5 path as stored in a cache row: absolute, relative to REPO, or under --data's tree (worktree-safe)."""
    p = Path(h5)
    if p.is_absolute() or (REPO / p).exists():
        return p if p.is_absolute() else REPO / p
    for d in data_dirs or ():
        d_res = Path(d).resolve()
        for base in (d_res, d_res.parent, d_res.parent.parent):
            cand = base / p
            if cand.exists():
                return cand
    return REPO / p


# ---------------------------------------------------------------- labels / samples
def usd_sizes(usds: list[str], usd_python: str = ISAAC_PY) -> dict[str, list[float]]:
    """Collision AABB size (m) per USD, same call the scene uses for the target box."""
    usds = sorted(set(usds))
    try:
        from sim.usd_bbox import usd_collision_size

        return {u: [float(x) for x in usd_collision_size(Path(u))] for u in usds}
    except ImportError:  # no pxr here: ask the sim env (read-only USD parse)
        code = (
            "import json,sys; from pathlib import Path; from sim.usd_bbox import usd_collision_size as s;"
            "print(json.dumps({u: [float(x) for x in s(Path(u))] for u in json.load(sys.stdin)}))"
        )
        out = subprocess.run([usd_python, "-c", code], input=json.dumps(usds), capture_output=True,
                             text=True, cwd=REPO, check=True)
        return json.loads(out.stdout.strip().splitlines()[-1])


def pre_grasp_frames(holding: np.ndarray, n: int) -> np.ndarray:
    """n frames spread over [0, first holding − margin]; empty if the free phase is too short."""
    hold = np.asarray(holding) > 0.5
    first = int(np.argmax(hold)) if hold.any() else len(hold)
    last = first - PRE_GRASP_MARGIN
    if last < n:
        return np.zeros(0, dtype=int)
    return np.unique(np.linspace(0, last, n).round().astype(int))


def episode_samples(meta: dict, point_box: np.ndarray, frames, cam, sizes: dict, rng: random.Random,
                    target_task: str) -> tuple[list[dict], dict]:
    """Samples for the given frames of one episode → (rows, skip counts).

    Row: frame, task, label (4 px), named (index into centres), centres (n_obj, 2), is_target.
    A frame is dropped if any on-table object centre is off-image (pick rate needs all of
    them); a distractor whose name equals another on-table object's is not asked for.
    """
    objs = [c for c in meta["cubes"] if c["on_table"]]
    tgt = [i for i, c in enumerate(objs) if c["is_target"]]
    if len(tgt) != 1:
        raise ValueError(f"seed {meta.get('seed')}: {len(tgt)} on-table targets")
    keys = [object_key(c["category"]) for c in objs]
    static_box = {i: cam.project_box(np.asarray(c["pos"]), np.asarray(sizes[c["usd"]]))
                  for i, c in enumerate(objs) if not c["is_target"]}
    rows, skip = [], defaultdict(int)
    for fr in frames:
        labels = np.stack([point_box[fr] if i == tgt[0] else static_box[i] for i in range(len(objs))])
        if not bool(label_valid(torch.from_numpy(labels)).all()):
            skip["object off image"] += 1
            continue
        centres = labels[:, :2].astype(np.float32)
        for i, c in enumerate(objs):
            if i != tgt[0] and keys.count(keys[i]) > 1:
                skip["ambiguous name"] += 1
                continue
            task = target_task if i == tgt[0] else default_language(
                c["category"], meta["container_category"], seed=rng.randrange(1 << 30))
            rows.append(dict(frame=int(fr), task=task, label=labels[i].astype(np.float32), named=i,
                             centres=centres, is_target=i == tgt[0], category=keys[i]))
    return rows, dict(skip)


def split_houses(episode_house: list[str], val_fraction: float, seed: int) -> set[str]:
    """Held-out houses, same rule as train_smolvla.split_by_house (whole houses, seeded
    shuffle, until val ≥ val_fraction of episodes; at least one house stays in train)."""
    houses = sorted(set(episode_house))
    random.Random(seed).shuffle(houses)
    val: set[str] = set()
    for h in houses[:-1]:
        if sum(e in val for e in episode_house) >= val_fraction * len(episode_house):
            break
        val.add(h)
    return val


# ---------------------------------------------------------------- frozen VLM encode
def build_policy(base: str, device: str):
    """Pretrained SmolVLA with the train_smolvla.build_policy config (images + language
    preprocessing are what matter; state width is irrelevant: image/lang rows never see it)."""
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from policy.features import make_features

    pf = dataset_to_policy_features(make_features(include_aux=False))
    cfg = SmolVLAConfig()
    cfg.device = "cuda" if device.startswith("cuda") else "cpu"
    cfg.input_features = {k: f for k, f in pf.items() if f.type is not FeatureType.ACTION}
    cfg.output_features = {k: f for k, f in pf.items() if f.type is FeatureType.ACTION}
    cfg.freeze_vision_encoder = True
    cfg.train_expert_only = True
    cfg.load_vlm_weights = False
    cfg.pretrained_path = base
    stats = {k: {"mean": torch.zeros(f.shape), "std": torch.ones(f.shape)}
             for k, f in pf.items() if f.type is not FeatureType.VISUAL}
    policy = SmolVLAPolicy.from_pretrained(pretrained_name_or_path=base, config=cfg, dataset_stats=stats)
    return policy.to(device).eval()


def base_identity(base: str) -> dict:
    """Which frozen VLM the head belongs to: resolved snapshot + sha256 of its weights."""
    p = Path(base)
    if not p.exists():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(base, local_files_only=True))
    w = p / "model.safetensors"
    h = hashlib.sha256()
    with w.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return {"base": base, "resolved": str(p.resolve()), "model_safetensors_sha256": h.hexdigest()}


class _NoHead(torch.nn.Module):
    def forward(self, tokens, keep, n_img):
        return tokens.new_zeros(tokens.shape[0], 4)


@torch.no_grad()
def encode(policy, static_u8: torch.Tensor, wrist_u8: torch.Tensor, tasks: list[str]):
    """(B, H, W, 3) uint8 frames + tasks → [static 64 | language] prefix states (fp16, cpu) + keep."""
    from policy.pointing import predict_box, tap

    dev = next(policy.parameters()).device
    batch = {
        "observation.images.static_cam": static_u8.to(dev).permute(0, 3, 1, 2).float() / 255,
        "observation.images.wrist_cam": wrist_u8.to(dev).permute(0, 3, 1, 2).float() / 255,
        "observation.state": torch.zeros(len(tasks), 8, device=dev),
        "task": list(tasks),
    }
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        predict_box(policy, _NoHead(), batch)  # same prefix-only pass the runtime uses
    t = tap(policy)
    sel = torch.cat([torch.arange(N_CELL), torch.arange(t.n_img, t.tokens.shape[1])]).to(dev)
    return t.tokens[:, sel].half().cpu(), t.keep[:, sel].cpu()


def _pad_cat(toks, keeps):
    P = max(t.shape[1] for t in toks)
    T = torch.cat([torch.nn.functional.pad(t, (0, 0, 0, P - t.shape[1])) for t in toks])
    K = torch.cat([torch.nn.functional.pad(k, (0, P - k.shape[1]), value=False) for k in keeps])
    return T, K


def build_cache(data_dirs: list[Path], n_frames: int, base: str, device: str, seed: int,
                batch: int = 48) -> dict:
    from interfaces.config import load_yaml
    from perception.camera import PinholeCamera
    from policy.convert_h5 import episode_language, list_success_episodes

    cam = PinholeCamera.from_cfg(load_yaml(REPO / "sim" / "mode2_cfg.yaml"))
    # max_speed=None: keep every speed here (its default 0.2 dropped the 0.30 m/s demos, leaving
    # test_unseen_speed empty); main() splits seen / unseen speed with --max-speed.
    pairs = [p for d in data_dirs for p in list_success_episodes(Path(d), max_speed=None)]
    metas = [json.loads(js.read_text()) for _, js in pairs]
    sizes = usd_sizes([c["usd"] for m in metas for c in m["cubes"] if c["on_table"]])
    policy = build_policy(base, device)
    rng = random.Random(seed)
    rows, toks, keeps, pending, skips = [], [], [], [], defaultdict(int)
    label_check_px = 0.0

    def flush():
        if pending:
            t, k = encode(policy, torch.stack([p[0] for p in pending]), torch.stack([p[1] for p in pending]),
                          [p[2]["task"] for p in pending])
            toks.append(t); keeps.append(k); rows.extend(p[2] for p in pending); pending.clear()

    t0 = time.time()
    for ei, ((h5p, _), meta) in enumerate(zip(pairs, metas)):
        with h5py.File(h5p, "r") as h:
            frames = pre_grasp_frames(h["holding"][:], n_frames)
            if len(frames) == 0:
                skips["short pre-grasp"] += 1
                continue
            pb = h["point_box"][:]
            tgt_usd = next(c["usd"] for c in meta["cubes"] if c["on_table"] and c["is_target"])
            # Self-check: our projection reproduces the logged target label exactly.
            redo = cam.project_box(h["object_pos"][frames[0]], np.asarray(sizes[tgt_usd]))
            label_check_px = max(label_check_px, float(np.abs(redo - pb[frames[0]]).max()))
            ep_rows, sk = episode_samples(meta, pb, frames, cam, sizes, rng, episode_language(meta))
            for k, v in sk.items():
                skips[k] += v
            st, wr = h["static_cam_rgb"], h["wrist_cam_rgb"]
            for r in ep_rows:
                r.update(ep=ei, house=str(meta["house_usd"]), speed=float(meta["speed_m_s"]), h5=str(h5p))
                pending.append((torch.from_numpy(st[r["frame"]]), torch.from_numpy(wr[r["frame"]]), r))
                if len(pending) >= batch:
                    flush()
        if ei % 100 == 0:
            logger.info("encode ep %d/%d samples %d skips %s (%.0fs)", ei, len(pairs), len(rows), dict(skips),
                        time.time() - t0)
    flush()
    if label_check_px > 0.5:
        raise RuntimeError(f"projected target box differs from point_box by {label_check_px:.2f} px")
    T, K = _pad_cat(toks, keeps)
    return {"T": T, "K": K, "rows": rows, "skips": dict(skips), "n_episodes": len(pairs),
            "label_check_max_px": label_check_px, "encode_s": time.time() - t0}


def build_aug_cache(rows: list[dict], tr_idx, aug_copies: int, base: str, device: str, seed: int,
                    batch: int = 48, data_dirs: list[Path] | None = None) -> dict:
    """``aug_copies`` augmented encodes of each train row (pointing_aug.augment_pointing_sample).

    Each H5 is opened once; copy c of row i uses rng seed + 100003·c + i, so the cache is
    reproducible and independent of batching. → {"T", "K", "Y", "n_samples", "encode_s"}.
    """
    from policy.pointing_aug import augment_pointing_sample

    policy = build_policy(base, device)
    by_h5 = defaultdict(list)
    for i in tr_idx:
        by_h5[rows[i]["h5"]].append(int(i))
    toks, keeps, labels, pending = [], [], [], []

    def flush():
        if pending:
            t, k = encode(policy, torch.stack([p[0] for p in pending]), torch.stack([p[1] for p in pending]),
                          [p[2] for p in pending])
            toks.append(t); keeps.append(k); labels.extend(p[3] for p in pending); pending.clear()

    t0 = time.time()
    for n, (h5p, ii) in enumerate(by_h5.items()):
        frames = sorted({rows[i]["frame"] for i in ii})
        with h5py.File(resolve_h5(h5p, data_dirs), "r") as h:
            st = {f: h["static_cam_rgb"][f] for f in frames}
            wr = {f: h["wrist_cam_rgb"][f] for f in frames}
        for i in ii:
            r = rows[i]
            for c in range(aug_copies):
                s, w, box = augment_pointing_sample(st[r["frame"]], wr[r["frame"]], r["label"],
                                                    np.random.default_rng(seed + 100003 * c + i))
                pending.append((torch.from_numpy(s), torch.from_numpy(w), r["task"], torch.from_numpy(box)))
                if len(pending) >= batch:
                    flush()
        if n % 100 == 0:
            logger.info("aug encode h5 %d/%d samples %d (%.0fs)", n, len(by_h5), len(labels), time.time() - t0)
    flush()
    T, K = _pad_cat(toks, keeps)
    Y = torch.stack(labels)
    return {"T": T, "K": K, "Y": Y, "n_samples": len(Y), "encode_s": time.time() - t0}


# ---------------------------------------------------------------- head train / eval
def load_split(path: Path) -> dict[str, str]:
    """house_usd → "train" | "val" | "test" from a shared split file (runs/pilot/house_split.json)."""
    s = json.loads(Path(path).read_text())
    out = {h: k for k in ("train", "val", "test") for h in s[k]}
    if len(out) != sum(len(s[k]) for k in ("train", "val", "test")):
        raise ValueError(f"{path}: a house is listed in more than one split")
    return out


def inside_box(uv: np.ndarray, box: np.ndarray) -> np.ndarray:
    """(…, 2) pixel inside the (…, 4) [u, v, half_w, half_h] box (edges count)."""
    return (np.abs(np.asarray(uv) - box[..., :2]) <= box[..., 2:4]).all(-1)


@torch.no_grad()
def predict_px(head, T, K, device: str, bs: int = 512) -> np.ndarray:
    return torch.cat([to_px(head(T[i:i + bs].to(device), K[i:i + bs].to(device), N_CELL)).cpu()
                      for i in range(0, T.shape[0], bs)]).numpy()


def train_head(T, K, Y, *, steps: int, bs: int, lr: float, seed: int, device: str, wd: float = 1e-2,
               drop: float = 0.0, d: int = 256, val=None, eval_every: int = 250):
    """→ (head, history). ``val`` = (T, K, Y) of the val houses: keep the step with the best
    val centre-inside-box %, never look at test. ``drop`` = dropout on the input tokens."""
    torch.manual_seed(seed)
    head = PointingHead(vlm_dim=T.shape[-1], d=d).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    # Small cache (~160 kB/sample fp16): whole thing on the GPU. Big (augmented) cache: keep it on
    # CPU and move one gathered batch per step, so it never OOMs a shared card.
    if T.nbytes <= GPU_CACHE_MAX_BYTES:
        T, K, Y = T.to(device), K.to(device), Y.to(device)
    hist, best, best_state = [], -1.0, None
    for s in range(steps):
        idx = torch.randint(0, T.shape[0], (bs,), device=T.device)
        tb, kb, yb = T[idx].to(device), K[idx].to(device), Y[idx].to(device)
        x = torch.nn.functional.dropout(tb.float(), drop) if drop > 0 else tb
        loss, m = pointing_loss(head(x, kb, N_CELL), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if val is not None and ((s + 1) % eval_every == 0 or s + 1 == steps):
            head.eval()
            score = 100 * float(inside_box(predict_px(head, val[0], val[1], device)[:, :2], val[2].numpy()).mean())
            head.train()
            hist.append({"step": s + 1, "train_loss": m["point_loss"], "val_inside_pct": score})
            if score > best:
                best, best_state = score, {k: v.detach().clone() for k, v in head.state_dict().items()}
        if (s + 1) % 500 == 0:
            logger.info("step %d loss %.4f train_px %.1f %s", s + 1, m["point_loss"], m["point_px"],
                        hist[-1] if hist else "")
    if best_state is not None:
        head.load_state_dict(best_state)
    return head.eval(), hist


def evaluate(P: np.ndarray, rows: list[dict], idx) -> dict:
    """Pick = the named object is the on-table object nearest the predicted centre;
    inside = the predicted centre lies in the named object's true box."""
    if len(idx) == 0:
        return {"n": 0}
    err, hit, chance, ins = [], [], [], []
    for i in idx:
        r = rows[i]
        d = np.linalg.norm(r["centres"] - P[i, :2], axis=1)
        err.append(d[r["named"]]); hit.append(int(np.argmin(d) == r["named"])); chance.append(1 / len(d))
        ins.append(bool(inside_box(P[i, :2], r["label"])))
    return {"n": len(idx), "pick_pct": 100 * float(np.mean(hit)), "inside_pct": 100 * float(np.mean(ins)),
            "chance_pct": 100 * float(np.mean(chance)), "median_px": float(np.median(err)),
            "mean_px": float(np.mean(err)), "p90_px": float(np.percentile(err, 90))}


def per_category(P: np.ndarray, rows: list[dict], idx) -> dict:
    cats = sorted({rows[i]["category"] for i in idx})
    return {c: evaluate(P, rows, [i for i in idx if rows[i]["category"] == c]) for c in cats}


def tracker_seed(P: np.ndarray, rows: list[dict], idx, snap: bool = False, data_dirs: list[Path] | None = None) -> dict:
    """Seed perception's BlobTracker on the real static frame at the predicted box, as
    StaticCamEstimator does (start, then step on the same frame with the seed as guess).
    Hit = the tracker pixel is inside the named object's true box and in no other object's box;
    wrong_object = inside another object's box only; background = in no box; overlap = in both.
    ``snap`` = refine the seed with pointing.snap_to_blob first."""
    from perception.track import BlobTracker

    boxes = defaultdict(list)  # (ep, frame) → every on-table object's true box (one row each)
    for r in rows:
        boxes[(r["ep"], r["frame"])].append(r["label"])
    by_h5 = defaultdict(list)
    for i in idx:
        by_h5[rows[i]["h5"]].append(i)
    res = []  # (category, outcome)
    for h5p, ii in by_h5.items():
        with h5py.File(resolve_h5(h5p, data_dirs), "r") as h:
            frames = {f: h["static_cam_rgb"][f] for f in sorted({rows[i]["frame"] for i in ii})}
        for i in ii:
            r = rows[i]
            rgb = frames[r["frame"]]
            uv0, rpx, seg = seed_args(snap_to_blob(rgb, P[i]) if snap else P[i])
            tr = BlobTracker()
            uv = tr.step(rgb, uv0) if tr.start(rgb, uv0, r_px=rpx, seg=seg) else None
            if uv is None:
                out = "no_lock"
            else:
                others = [b for b in boxes[(r["ep"], r["frame"])] if not np.array_equal(b, r["label"])]
                mine, other = bool(inside_box(uv, r["label"])), any(inside_box(uv, b) for b in others)
                out = {(True, False): "hit", (True, True): "overlap", (False, True): "wrong_object"}.get(
                    (mine, other), "background")
            res.append((r["category"], out))

    def pct(sel):
        sel = list(sel)
        return {"n": len(sel), **{f"{k}_pct": 100 * sum(o == k for o in sel) / max(len(sel), 1)
                                  for k in ("hit", "no_lock", "wrong_object", "background", "overlap")}}

    return {**pct(o for _, o in res),
            "per_category": {c: pct(o for cc, o in res if cc == c) for c in sorted({c for c, _ in res})}}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, action="append", required=True, help="raw H5+json dir (repeatable)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default="lerobot/smolvla_base", help="frozen VLM = the action policy's base")
    p.add_argument("--frames", type=int, default=6, help="pre-grasp frames per demo")
    p.add_argument("--split-file", type=Path, default=None,
                   help="house split json (train/val/test): fit train, select on val, report test")
    p.add_argument("--val-fraction", type=float, default=0.2, help="random house split, only without --split-file")
    p.add_argument("--max-speed", type=float, default=0.2, help="drop train/val episodes faster than this (m/s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    # wd/drop/d chosen on VAL houses (tracker-seed hits 65.3 % at the old 1e-2/0/256 → 72.5 %); test never seen.
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--drop", type=float, default=0.1, help="dropout on input tokens")
    p.add_argument("--d", type=int, default=128, help="head width")
    p.add_argument("--eval-every", type=int, default=250, help="val check for best-step selection")
    p.add_argument("--cache", type=Path, default=None,
                   help="existing clean tokens.pt to reuse (frames/base/seed must match) instead of <out>/tokens.pt")
    p.add_argument("--aug-copies", type=int, default=0,
                   help="augmented copies per train sample (seen-speed train houses only; val/test stay clean)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a.out.mkdir(parents=True, exist_ok=True)

    key = {"data": [str(d.resolve()) for d in a.data], "frames": a.frames, "base": a.base, "seed": a.seed}
    if a.cache is not None:
        cache_p = a.cache.expanduser().resolve()
        cache = torch.load(cache_p, weights_only=False)
        ck = cache.get("key", {})
        bad = [f"{k}={ck.get(k)!r} (want {key[k]!r})" for k in ("frames", "base", "seed") if ck.get(k) != key[k]]
        if bad:
            raise ValueError(f"--cache {cache_p} does not match: {', '.join(bad)}")
        if ck.get("data") != key["data"]:
            logger.warning("--cache %s was built from %s, not --data %s", cache_p, ck.get("data"), key["data"])
    else:
        cache_p = a.out / "tokens.pt"
        cache = torch.load(cache_p, weights_only=False) if cache_p.exists() else None
        if cache is None or cache["key"] != key:
            cache = build_cache(a.data, a.frames, a.base, a.device, a.seed)
            cache["key"] = key
            cache["vlm"] = base_identity(a.base)
            torch.save(cache, cache_p)
    T, K, rows = cache["T"], cache["K"], cache["rows"]
    Y = torch.from_numpy(np.stack([r["label"] for r in rows]))
    if not any(r["speed"] > a.max_speed + 1e-9 for r in rows):
        logger.warning("%s has no episode faster than --max-speed %.2f, test_unseen_speed is empty "
                       "(cache built before the max_speed=None fix? delete it to rebuild)", cache_p, a.max_speed)
    split_sha = file_sha256(a.split_file) if a.split_file else None

    if a.split_file:
        split = load_split(a.split_file)
        missing = {r["house"] for r in rows} - split.keys()
        if missing:
            raise ValueError(f"{len(missing)} houses not in {a.split_file}: {sorted(missing)[:3]}")
    else:  # old random house split, no test set
        val_h = split_houses([r["house"] for r in {r["ep"]: r for r in rows}.values()], a.val_fraction, a.seed)
        split = {r["house"]: "val" if r["house"] in val_h else "train" for r in rows}
    sp = np.array([split[r["house"]] for r in rows])
    seen = np.array([r["speed"] <= a.max_speed + 1e-9 for r in rows])
    tgt = np.array([r["is_target"] for r in rows])
    multi = np.array([len(r["centres"]) > 1 for r in rows])  # 1-object frames: target pick is free
    sets = {"train": (sp == "train") & seen, "val": (sp == "val") & seen,
            "test": (sp == "test") & seen, "test_unseen_speed": (sp == "test") & ~seen}

    tr_idx, va_idx = np.where(sets["train"])[0], np.where(sets["val"])[0]
    T_train, K_train, Y_train = T[tr_idx], K[tr_idx], Y[tr_idx]
    aug_encode_s = 0.0
    if a.aug_copies > 0 and len(tr_idx):
        aug_key = {"aug_copies": a.aug_copies, "max_speed": a.max_speed, "split_sha256": split_sha, "seed": a.seed,
                   "frames": a.frames, "base": a.base, "data": cache["key"]["data"], "aug_version": "v1",
                   # exact train rows (also covers --val-fraction when there is no split file)
                   "train_idx_sha256": hashlib.sha256(tr_idx.astype(np.int64).tobytes()).hexdigest()}
        aug_p = a.out / "tokens_aug.pt"
        aug = torch.load(aug_p, weights_only=False) if aug_p.exists() else None
        if aug is None or aug["key"] != aug_key:
            aug = build_aug_cache(rows, tr_idx, a.aug_copies, a.base, a.device, a.seed, data_dirs=a.data)
            aug["key"] = aug_key
            torch.save(aug, aug_p)
        aug_encode_s = aug["encode_s"]
        T_train, K_train = _pad_cat([T_train, aug["T"]], [K_train, aug["K"]])  # prefix lengths may differ
        Y_train = torch.cat([Y_train, aug["Y"]])
        logger.info("train samples: %d clean + %d augmented", len(tr_idx), aug["n_samples"])
    t0 = time.time()
    head, hist = train_head(T_train, K_train, Y_train, steps=a.steps, bs=a.bs, lr=a.lr, seed=a.seed,
                            device=a.device, wd=a.wd, drop=a.drop, d=a.d, eval_every=a.eval_every,
                            val=(T[va_idx], K[va_idx], Y[va_idx]) if len(va_idx) else None)
    train_s = time.time() - t0
    P = predict_px(head, T, K, a.device)
    metrics = {}
    for name, m in sets.items():
        for kind, sel in (("target", tgt), ("target_multi_object", tgt & multi), ("distractor", ~tgt)):
            metrics[f"{name}_{kind}"] = evaluate(P, rows, np.where(m & sel)[0])
    final = "test" if a.split_file else "val"  # numbers to quote: test houses, never tuned on
    ep_sets = {k: {r["ep"] for r, s in zip(rows, m) if s} for k, m in sets.items()}
    report = {
        "vlm": cache["vlm"], "args": {k: str(v) for k, v in vars(a).items()},
        "split_file": str(a.split_file) if a.split_file else None,
        "split_sha256": split_sha,
        "episodes": cache["n_episodes"], "samples": len(rows), "skips": cache["skips"],
        "label_check_max_px": cache["label_check_max_px"], "encode_s": cache["encode_s"], "train_s": train_s,
        "aug_copies": a.aug_copies, "aug_encode_s": aug_encode_s, "train_samples_total": int(T_train.shape[0]),
        "houses": {k: len({r["house"] for r, s in zip(rows, m) if s}) for k, m in sets.items()},
        "episodes_used": {k: len(v) for k, v in ep_sets.items()},
        "selection": {"best": max(hist, key=lambda h: h["val_inside_pct"]) if hist else None, "history": hist},
        "metrics": metrics,
        f"{final}_per_category": {kind: per_category(P, rows, np.where(sets[final] & sel)[0])
                                  for kind, sel in (("target", tgt), ("distractor", ~tgt))},
        f"{final}_half_box_err_px": [float(x) for x in np.abs(P[sets[final] & tgt, 2:]
                                                               - Y.numpy()[sets[final] & tgt, 2:]).mean(0)],
        "tracker_seed": {  # snapped = what the runtime should seed with (pointing.snap_to_blob)
            f"{final}_target_snapped": tracker_seed(P, rows, np.where(sets[final] & tgt)[0], snap=True, data_dirs=a.data),
            f"{final}_target_raw": tracker_seed(P, rows, np.where(sets[final] & tgt)[0], data_dirs=a.data),
            f"{final}_target_true_box": tracker_seed(Y.numpy(), rows, np.where(sets[final] & tgt)[0], data_dirs=a.data),
            "val_target_snapped": tracker_seed(P, rows, np.where(sets["val"] & tgt)[0], snap=True, data_dirs=a.data),
            f"{final}_distractor_snapped": tracker_seed(P, rows, np.where(sets[final] & ~tgt)[0], snap=True, data_dirs=a.data),
            "test_unseen_speed_target_snapped": tracker_seed(P, rows, np.where(sets["test_unseen_speed"] & tgt)[0],
                                                              snap=True, data_dirs=a.data),
        },
    }
    head.save(a.out / "pointing_head.pt")
    (a.out / "report.json").write_text(json.dumps(report, indent=2))
    for k in (f"{final}_target", f"{final}_target_multi_object", f"{final}_distractor"):
        logger.info("%s: %s", k, metrics[k])
    logger.info("tracker seed: %s", {k: v["hit_pct"] for k, v in report["tracker_seed"].items()})
    return report


if __name__ == "__main__":
    main()
