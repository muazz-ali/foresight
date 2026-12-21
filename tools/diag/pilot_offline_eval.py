#!/usr/bin/env python3
"""Pilot action model: offline tests on TEST houses (reviewer item D, in gate order).

  1. state-only   : both cameras zero
  2. image-only   : object numbers (state 8:13) zeroed / set to the train mean / shuffled
  3. instruction  : task text names the scene's distractor (+ a same-object rewording control)
  4. gripper      : close / open onset timing + accuracy steady vs transition window (±W frames)
  5. per phase    : approach / close / carry / place action error vs no-network baselines

Paired: every variant sees the same frames, the same Δ shift s, the same flow-matching
noise (loss) and the same sampling noise (actions). Actions are sampled with the runtime
path (``policy.predict_action_chunk(batch, noise=...)``, as scripts/eval_policy.py).
Labels are the training labels (PolicyDataset, no input noise): d_k = u − a_k in the
forecast frame, so an XYZ error in d is the same as the world-target error.

Baselines (no network):
  * zero_xy   : d_k XY = 0 (hand rides the object forecast); XY only.
  * copy_last : every slot = the last command the model reads as proprio
                (u = proprio XYZ, gripper = previous gripper command).

Conda: dynamicVLA_training. Writes JSON (default <checkpoint>/../offline_eval.json).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policy.features import default_language  # noqa: E402
from policy.train_smolvla import _collate, _to_device, split_from_file  # noqa: E402
from policy.transforms import AugConfig, PolicyDataset, hand_to_model, load_frames  # noqa: E402

PHASES = ("approach", "close", "carry", "place")


class _Fixed:
    """Map dataset that returns one pre-loaded raw item for any index."""

    def __init__(self, raw):
        self.raw = raw

    def __len__(self):
        return 1 << 30

    def __getitem__(self, _):
        return self.raw


class EvalItems(Dataset):
    """(frame, shift or None) → training-style item + abs action chunk + episode/frame ids."""

    def __init__(self, base, aug: AugConfig, rows: list[tuple[int, int | None]]):
        self.base, self.aug, self.rows = base, aug, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        f, s = self.rows[i]
        raw = self.base[f]
        aug = self.aug if s is None else dataclasses.replace(self.aug, delta_min=s * self.aug.dt, delta_max=s * self.aug.dt)
        # Real hand kept for the copy_last baseline; the model reads hand_to_model(state).
        item = PolicyDataset(_Fixed(raw), aug=dataclasses.replace(aug, hand_xy_input=True), apply_aug=False)[f]
        hand = item["observation.state"].reshape(-1)[0:3].clone()
        free = float(np.asarray(raw["observation.frames_to_latch"]).reshape(-1)[-1]) > 0  # before L
        item["observation.state"] = hand_to_model(item["observation.state"], self.aug.hand_xy_input, free)
        shift = int(round(float(item["observation.state"].reshape(-1)[13]) / aug.dt))
        n = int(aug.chunk_size)
        keep = {k: v for k, v in item.items() if k.startswith("observation.") or k in ("action", "actions_id_pad", "task")}
        keep["act_abs"] = torch.as_tensor(raw["action"], dtype=torch.float32)[shift : shift + n]
        keep["ep"] = torch.as_tensor(int(raw["episode_index"]))
        keep["t"] = torch.as_tensor(int(raw["frame_index"]))
        keep["s"] = torch.as_tensor(shift)
        keep["hand"] = hand
        keep["free"] = torch.as_tensor(free)
        return keep


def episode_info(root: Path, eps: list[int]) -> dict[int, dict]:
    """Per test episode: task words (json) + gripper / holding command rows (h5) → event rows."""
    rows = {}
    for line in (root / "meta" / "source_h5.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[int(r["episode_index"])] = r["h5"]
    out = {}
    for e in eps:
        h5 = Path(rows[e])
        meta = json.loads(h5.with_suffix(".json").read_text())
        with h5py.File(h5, "r") as f:
            grip = (np.asarray(f["gripper"][:]) > 0.5).astype(int)  # 1 open, 0 closed (command rows)
            held = np.flatnonzero(np.asarray(f["holding"][:]) > 0.5)
        flips = np.flatnonzero(np.diff(grip) != 0) + 1  # rows whose command differs from the row before
        closes = [int(r) for r in flips if grip[r] == 0]
        c = closes[0] if closes else None
        o = next((int(r) for r in flips if grip[r] == 1 and c is not None and r > c), None)
        h = int(held[0]) if held.size else None
        out[e] = {
            "category": meta["category"],
            "container": meta.get("container_category"),
            "distractor": meta.get("distractor_category"),
            "grip": grip,
            "flips": flips,
            "close": c,
            "hold": h,
            "open": o,
        }
    return out


def phase_of(info: dict, r: np.ndarray) -> np.ndarray:
    """Command row → phase index (approach < first close ≤ close < hold ≤ carry < open ≤ place)."""
    big = 1 << 30
    c = info["close"] if info["close"] is not None else big
    h = info["hold"] if info["hold"] is not None else big
    o = info["open"] if info["open"] is not None else big
    return np.select([r < c, r < max(h, c), r < o], [0, 1, 2], 3)


def run(policy, loader, variants_fn, device, seed: int, want_loss: bool) -> dict:
    """Paired loss + sampled chunks for every variant. Returns numpy arrays per field."""
    cfg = policy.config
    gen = torch.Generator(device=device)
    rec: dict[str, list] = {}
    loss_sum: dict[str, float] = {}
    nb = 0
    for bi, b in enumerate(loader):
        b = _to_device(b, device)
        B = b["observation.state"].shape[0]
        gen.manual_seed(seed * 100_003 + bi)
        shape = (B, int(cfg.chunk_size), int(cfg.max_action_dim))
        noise_s = torch.randn(shape, generator=gen, device=device)  # sampling noise
        noise_l = torch.randn(shape, generator=gen, device=device)  # loss noise
        beta = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
        torch.manual_seed(seed * 100_003 + bi)
        time = (beta.sample((B,)) * 0.999 + 0.001).to(device)  # = VLAFlowMatching.sample_time
        for k in ("action", "actions_id_pad", "act_abs", "ep", "t", "s", "hand", "observation.state"):
            rec.setdefault(k, []).append(b[k].detach().cpu().numpy())
        for name, vb in variants_fn(b).items():
            with torch.inference_mode():
                if want_loss:
                    loss, _ = policy.forward(dict(vb), noise=noise_l, time=time)
                    loss_sum[name] = loss_sum.get(name, 0.0) + float(loss)
                pred = policy.predict_action_chunk(
                    {k: v for k, v in vb.items() if k not in ("action", "actions_id_pad", "act_abs", "hand", "free")},
                    noise=noise_s.clone(),  # LeRobot 0.3.3 sample_actions denoises the noise tensor in place
                )
            rec.setdefault("pred:" + name, []).append(pred.float().cpu().numpy())
        nb += 1
        if bi % 20 == 0:
            print(f"  batch {bi}/{len(loader)}", flush=True)
    out = {k: np.concatenate(v) for k, v in rec.items()}
    out["loss"] = {k: v / max(nb, 1) for k, v in loss_sum.items()}
    return out


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "median": round(float(np.median(x)), 3), "mean": round(float(x.mean()), 3)}


def slot_errors(R: dict, name: str, slots: int) -> dict[str, np.ndarray]:
    """XY / XYZ error (mm) of the first ``slots`` valid slots, per (sample, slot)."""
    lab, pad = R["action"][:, :slots], R["actions_id_pad"][:, :slots]
    ok = ~pad
    if name == "zero_xy":
        e_xy = np.linalg.norm(lab[..., 0:2], axis=-1)
        return {"xy": 1e3 * e_xy[ok], "xyz": np.array([])}
    if name == "copy_last":
        anchors = R["act_abs"][:, :slots, 0:3] - lab[..., 0:3]
        pred = R["hand"][:, None, 0:3] - anchors  # u = proprio, in the d frame
    else:
        pred = R["pred:" + name][:, :slots, 0:3]
    d = pred - lab[..., 0:3]
    return {"xy": 1e3 * np.linalg.norm(d[..., 0:2], axis=-1)[ok], "xyz": 1e3 * np.linalg.norm(d, axis=-1)[ok]}


def change_mm(R: dict, a: str, b: str, slots: int) -> dict:
    ok = ~R["actions_id_pad"][:, :slots]
    d = np.linalg.norm(R["pred:" + a][:, :slots, 0:3] - R["pred:" + b][:, :slots, 0:3], axis=-1)
    return _stats(1e3 * d[ok])


def ablation_table(R: dict, names: list[str], slots: int) -> dict:
    base_loss = R["loss"]["base"]
    rows = {}
    for n in names:
        e = slot_errors(R, n, slots)
        rows[n] = {
            "loss": round(R["loss"][n], 5),
            "loss_ratio_vs_base": round(R["loss"][n] / base_loss, 3),
            "xy_err_mm": _stats(e["xy"]),
            "xyz_err_mm": _stats(e["xyz"]),
            "change_vs_base_mm": change_mm(R, n, "base", slots) if n != "base" else None,
        }
    for n in ("zero_xy", "copy_last"):
        e = slot_errors(R, n, slots)
        rows["baseline:" + n] = {"xy_err_mm": _stats(e["xy"]), "xyz_err_mm": _stats(e["xyz"])}
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--stride", type=int, default=4, help="every N-th test frame for tests 1–3 and 5")
    p.add_argument("--window", type=int, default=3, help="transition window ±frames (test 4)")
    p.add_argument("--onset-span", type=int, nargs=2, default=(12, 6), help="frames before/after each onset")
    p.add_argument("--onset-shifts", type=int, nargs="+", default=(0, 3), help="Δ ticks for test 4")
    p.add_argument("--slots", type=int, default=10, help="chunk slots scored (= n_action_steps executed)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-episodes", type=int, default=None, help="smoke cap on test episodes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    root, ckpt = Path(a.dataset_root), Path(a.checkpoint)
    out_path = Path(a.out) if a.out else ckpt.parent / "offline_eval.json"
    meta = LeRobotDataset(repo_id=a.repo_id, root=root, episodes=[0]).meta
    fps, n_ep = float(meta.fps), int(meta.total_episodes)
    _, _, split = split_from_file(root, n_ep, Path(a.split_file))
    test = split["test_episodes_excluded"][: a.max_episodes]
    fr = load_frames(ckpt)
    leak = sorted(set(test) & set(fr.get("stats_episodes", [])) | set(test) & set(fr.get("val_episodes", [])))
    if leak:
        raise SystemExit(f"test episodes used in training/stats: {leak[:5]}")

    policy = SmolVLAPolicy.from_pretrained(str(ckpt)).to(a.device).eval()
    chunk = int(policy.config.chunk_size)
    aug = AugConfig(
        seed=a.seed, pos_noise_std=0.0, vel_noise_std=0.0, ee_noise_std=0.0, chunk_size=chunk, dt=1.0 / fps,
        cond_frame=fr["cond_frame"], action_frame=fr["action_frame"],
        delta_min=float(fr.get("delta_min", 0.0)), delta_max=float(fr.get("delta_max", 0.2)),
        label_shift=bool(fr.get("label_shift", True)), hand_xy_input=fr.get("hand_xy_input", True),
    )
    n_load = chunk + aug.extra_action_steps()
    base = LeRobotDataset(
        repo_id=a.repo_id, root=root, episodes=list(range(max(test) + 1)),
        delta_timestamps={"action": [i / fps for i in range(n_load)]}, video_backend="pyav",
    )
    edi = base.episode_data_index
    info = episode_info(root, test)
    cond_mean = policy.normalize_inputs.buffer_observation_state.mean.detach()[8:13]

    def tasks_swap(b):
        return [default_language(info[int(e)]["distractor"], info[int(e)]["container"]) for e in b["ep"]]

    def tasks_reword(b):
        return [default_language(info[int(e)]["category"], info[int(e)]["container"]) for e in b["ep"]]

    def variants(b):
        st = b["observation.state"]
        roll = lambda x: torch.roll(x, 1, 0)  # noqa: E731
        v = {"base": b, "cameras_blank": {**b, **{k: torch.zeros_like(x) for k, x in b.items() if k.startswith("observation.images")}}}
        for name, fill in (("cond_zero", lambda s: torch.zeros_like(s)), ("cond_train_mean", lambda s: cond_mean.expand_as(s).to(s)), ("cond_shuffled", roll)):
            s2 = st.clone()
            s2[..., 8:13] = fill(st[..., 8:13])
            v[name] = {**b, "observation.state": s2}
        v["instruction_distractor"] = {**b, "task": tasks_swap(b)}
        v["instruction_reworded_same_object"] = {**b, "task": tasks_reword(b)}
        return v

    loader_kw = dict(batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, collate_fn=_collate)
    # ---- tests 1–3 + 5: strided test frames, Δ drawn as in training ----
    rows = [(f, None) for e in test for f in range(int(edi["from"][e]), int(edi["to"][e]), a.stride)]
    # Mixed order: cond_shuffled rolls the batch by one, which must hand over another episode's numbers.
    np.random.default_rng(a.seed).shuffle(rows)
    print(f"test episodes {len(test)}, strided frames {len(rows)}", flush=True)
    R = run(policy, DataLoader(EvalItems(base, aug, rows), **loader_kw), variants, a.device, a.seed, want_loss=True)

    res: dict = {
        "checkpoint": str(ckpt), "test_houses": split["test_houses_excluded"], "test_episodes": len(test),
        "frames": len(rows), "stride": a.stride, "slots_scored": a.slots,
        "frames_json": {k: fr.get(k) for k in ("cond_frame", "action_frame", "delta_min", "delta_max", "label_shift")},
        "distractor_differs_from_target": int(sum(info[e]["distractor"] != info[e]["category"] for e in test)),
    }
    res["1_state_only"] = ablation_table(R, ["base", "cameras_blank"], a.slots)
    res["2_image_only"] = ablation_table(R, ["base", "cond_zero", "cond_train_mean", "cond_shuffled"], a.slots)
    res["3_instruction_swap"] = ablation_table(R, ["base", "instruction_distractor", "instruction_reworded_same_object"], a.slots)

    # ---- test 5: per-phase error of slots (label row r = t + s + k + 1) ----
    slots = a.slots
    r_slot = R["t"][:, None] + R["s"][:, None] + np.arange(slots)[None] + 1
    ph = np.stack([phase_of(info[int(e)], r_slot[i]) for i, e in enumerate(R["ep"])])
    ok = ~R["actions_id_pad"][:, :slots]
    lab = R["action"][:, :slots]
    anchors = R["act_abs"][:, :slots, 0:3] - lab[..., 0:3]
    preds = {
        "model": R["pred:base"][:, :slots],
        "copy_last": np.concatenate(
            [np.broadcast_to(R["hand"][:, None, 0:3], anchors.shape) - anchors,
             np.broadcast_to(R["observation.state"][:, None, 3:8], lab[..., 3:8].shape)], -1),
        "zero_xy": np.concatenate([np.zeros_like(lab[..., 0:2]), lab[..., 2:]], -1),  # XY only is scored
    }
    table5 = {}
    for pi, pname in enumerate(PHASES):
        m = ok & (ph == pi)
        row = {"n_slots": int(m.sum())}
        for n, pr in preds.items():
            d = pr[..., 0:3] - lab[..., 0:3]
            row[n] = {"xy_err_mm": _stats(1e3 * np.linalg.norm(d[..., 0:2], axis=-1)[m])}
            if n != "zero_xy":
                row[n]["z_err_mm"] = _stats(1e3 * np.abs(d[..., 2])[m])
                row[n]["gripper_acc"] = round(float(((pr[..., 7] > 0.5) == (lab[..., 7] > 0.5))[m].mean()), 4) if m.any() else None
        table5[pname] = row
    res["5_per_phase"] = table5

    # ---- test 4: gripper transitions ----
    before, after = a.onset_span
    win_rows, meta_rows = [], []
    for e in test:
        lo, hi = int(edi["from"][e]), int(edi["to"][e])
        for kind in ("close", "open"):
            ev = info[e][kind]
            if ev is None:
                continue
            for s in a.onset_shifts:
                for r in range(ev - before, ev + after + 1):
                    t = r - s - 1  # slot 0 of the chunk planned at obs t (shift s) = command row r
                    if 0 <= t < hi - lo:
                        win_rows.append((lo + t, s))
                        meta_rows.append((e, kind, s, r))
    print(f"onset windows: {len(win_rows)} frames", flush=True)
    W = run(policy, DataLoader(EvalItems(base, aug, win_rows), **loader_kw), lambda b: {"base": b}, a.device, a.seed + 1, want_loss=False)
    g_pred = W["pred:base"][:, :, 7] > 0.5  # True = open
    g_lab = W["action"][:, :, 7] > 0.5
    g_prev = W["observation.state"][:, 7] > 0.5
    pad = W["actions_id_pad"]
    onset: dict = {}
    for kind in ("close", "open"):
        want_open = kind == "open"
        for s in a.onset_shifts:
            errs, miss, chunk_err = [], 0, {"lead_1_4": [], "lead_5_8": [], "lead_9_12": []}
            for e in test:
                idx = [i for i, (ee, kk, ss, _) in enumerate(meta_rows) if ee == e and kk == kind and ss == s]
                if not idx:
                    continue
                ev = info[e][kind]
                idx.sort(key=lambda i: meta_rows[i][3])
                hit = next((meta_rows[i][3] for i in idx if g_pred[i, 0] == want_open), None)
                if hit is None:
                    miss += 1
                else:
                    errs.append(hit - ev)
                for i in idx:  # one chunk planned `lead` rows before the onset: when does it switch?
                    lead = ev - meta_rows[i][3]
                    if 1 <= lead <= 12:
                        ks = np.flatnonzero((g_pred[i] == want_open) & ~pad[i])
                        k_err = (int(ks[0]) - lead) if ks.size else None
                        chunk_err["lead_1_4" if lead <= 4 else "lead_5_8" if lead <= 8 else "lead_9_12"].append(k_err)
            errs_a = np.array(errs, dtype=float)
            onset[f"{kind}_s{s}"] = {
                "episodes": len(errs) + miss, "missed_in_window": miss,
                "slot0_onset_err_frames": {
                    "median": float(np.median(errs_a)) if errs else None,
                    "mean_abs": round(float(np.abs(errs_a).mean()), 3) if errs else None,
                    "within_1": round(float((np.abs(errs_a) <= 1).mean()), 3) if errs else None,
                    "hist": {int(v): int(c) for v, c in zip(*np.unique(errs_a, return_counts=True))} if errs else {},
                },
                "chunk_onset_err_frames_by_lead": {
                    k: {"n": len(v), "never_in_chunk": sum(x is None for x in v),
                        "median": float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None,
                        "mean_abs": round(float(np.mean([abs(x) for x in v if x is not None])), 3) if any(x is not None for x in v) else None}
                    for k, v in chunk_err.items()
                },
                "copy_prev_baseline": "switches exactly 1 frame late in replay; in closed loop it never switches (it copies its own output)",
            }
    # Accuracy of slot 0, steady vs within ±window of any command flip (strided + window frames).
    def _acc_split(t_rows, eps, pred0, lab0, prev0):
        gap = np.array([np.min(np.abs(info[int(e)]["flips"] - r)) if len(info[int(e)]["flips"]) else 1 << 30
                        for e, r in zip(eps, t_rows)])
        near = gap <= a.window
        out = {}
        # at_flip_row = the command row that differs from the one before (copy_prev is wrong there by construction).
        for nm, m in (("overall", np.ones_like(near)), ("steady", ~near), (f"transition_pm{a.window}", near),
                      ("at_flip_row", gap == 0)):
            out[nm] = {"n": int(m.sum()),
                       "model": round(float((pred0 == lab0)[m].mean()), 4) if m.any() else None,
                       "copy_prev": round(float((prev0 == lab0)[m].mean()), 4) if m.any() else None}
        return out

    r0_strided = R["t"] + R["s"] + 1
    all_eps = np.concatenate([R["ep"], W["ep"]])
    all_rows = np.concatenate([r0_strided, W["t"] + W["s"] + 1])
    res["4_gripper"] = {
        "onset": onset,
        "slot0_accuracy": _acc_split(
            all_rows, all_eps,
            np.concatenate([R["pred:base"][:, 0, 7] > 0.5, g_pred[:, 0]]),
            np.concatenate([R["action"][:, 0, 7] > 0.5, g_lab[:, 0]]),
            np.concatenate([R["observation.state"][:, 7] > 0.5, g_prev]),
        ),
        "slot0_accuracy_strided_only": _acc_split(
            r0_strided, R["ep"], R["pred:base"][:, 0, 7] > 0.5, R["action"][:, 0, 7] > 0.5, R["observation.state"][:, 7] > 0.5),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
