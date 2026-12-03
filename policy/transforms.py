"""Training helpers: fixed look-ahead + sensor noise; pack 12-D policy state.

“Conditioning” = the 4 live future numbers (XY p̂, XY v̂):
  where the object will be (XY), and how fast it moves (XY).
“Oracle state” = perfect sim pose saved each frame (14-D; Δ rebuild uses it).
Δ defaults come from yaml (``policy_look_ahead_s`` / ``smolvla.yaml``).

Why this file exists:
  * The saved data has clean, perfect numbers. A real camera + filter gives
    slightly wrong ones. So at train time we rebuild the 4 numbers every time
    we read a frame and add a little random noise. This gives the model
    examples of small input errors during training.
  * We glue the 4 numbers onto the 8 robot numbers -> the 12-number state.
    Eval / deploy must build the same 12 numbers in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch.utils.data import Dataset

from interfaces.config import policy_aug_defaults
from interfaces.state import ObjectState, conditioning_vector
from policy.features import CONDITIONING_DIM, PROPRIO_DIM, STATE_DIM


class _SizedMapDataset(Protocol):
    """Map-style dataset: torch.utils.data.Dataset does not declare __len__."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Any: ...


# Default Δ and noise sizes come from policy/configs/smolvla.yaml.
# If the yaml cannot be read, use the same numbers as the yaml has today.
try:
    _AUG_YAML = policy_aug_defaults()
except OSError:
    _AUG_YAML = {
        "delta_min": 0.25,
        "delta_max": 0.25,
        "pos_noise_std": 0.015,
        "vel_noise_std": 0.03,
    }


@dataclass
class AugConfig:
    """Fixed Δ + sensor noise (values from ``smolvla.yaml``).

    Keep ``delta_min == delta_max`` while Δ is not packed — a spread only smears p̂.
    Widen / pack Δ as a 5th number when deploy latency varies.
    """

    # Look-ahead time in seconds: "where will the object be this far ahead?"
    delta_min: float = _AUG_YAML["delta_min"]
    delta_max: float = _AUG_YAML["delta_max"]
    # Noise size (std dev) added to the 4 numbers: meters, and meters/second.
    pos_noise_std: float = _AUG_YAML["pos_noise_std"]
    vel_noise_std: float = _AUG_YAML["vel_noise_std"]
    seed: int = 0  # makes the noise repeatable
    zero_conditioning: bool = False  # eval sanity: force zeros on the 4 cond dims
    # Frames (see POLICY_FRAMES): "abs" = world numbers as before.
    # cond_frame "rel": p̂ minus hand XY ("object will be 2 cm ahead of you").
    # action_frame "delta": hand XYZ targets minus hand XYZ at the obs frame.
    cond_frame: str = "abs"
    action_frame: str = "abs"
    # Noise (m) on the hand XYZ the model reads. Rel cond / delta action use the
    # clean hand, so this only stops "copy my hand + offset" shortcuts.
    ee_noise_std: float = 0.0
    # Claim labels (off = old behaviour). When on:
    #   * Δ is drawn ONCE per sample as a whole number of ticks (k_Δ·dt) and the
    #     SAME Δ builds the token and the labels;
    #   * the label chunk starts at t + Δ (the motion when it lands), so the
    #     dataset must load chunk_size + max_shift_steps actions;
    #   * proprio = last command before t+Δ (act[shift−1]); shift=0 keeps measured;
    #   * p̂z comes from the logged pack (collect-time Z latch), not the centre.
    label_shift: bool = False
    chunk_size: int = 25
    dt: float = 1.0 / 30.0

    def shift_steps_range(self) -> tuple[int, int]:
        """Δ range in whole control ticks (inclusive)."""
        lo = int(round(float(self.delta_min) / float(self.dt)))
        hi = int(round(float(self.delta_max) / float(self.dt)))
        return lo, max(lo, hi)

    def extra_action_steps(self) -> int:
        """Extra future actions the dataset must load for the Δ shift."""
        return self.shift_steps_range()[1] if self.label_shift else 0


POLICY_FRAMES = {
    "cond_frame": ("abs", "rel"),
    # forecast = d_k = target_k − p̂_k (claim Step 4).
    "action_frame": ("abs", "delta", "forecast"),
}
# Saved next to each checkpoint so eval rebuilds the same inputs / outputs.
FRAMES_FILE = "foresight_policy.json"


def cond_to_model(cond_abs: np.ndarray, ee_xyz: np.ndarray, cond_frame: str) -> np.ndarray:
    """World 4-number pack → what the model reads. Train and eval share this."""
    out = np.asarray(cond_abs, dtype=np.float64).copy()
    if cond_frame == "rel":
        out[0:2] -= np.asarray(ee_xyz, dtype=np.float64).reshape(-1)[0:2]
    elif cond_frame != "abs":
        raise ValueError(f"cond_frame must be abs|rel, got {cond_frame!r}")
    return out


def action_from_model(
    chunk: np.ndarray,
    ee_xyz: np.ndarray,
    action_frame: str,
    *,
    forecasts: np.ndarray | None = None,
) -> np.ndarray:
    """Model action chunk (T, 8) → world hand targets. Inverse of the train-side shift.

    Frames:
      * ``abs`` — world XYZ as predicted
      * ``delta`` — XYZ is offset from the planning-frame hand (``ee_xyz``)
      * ``forecast`` — XYZ is offset from per-slot object forecast ``p̂_k``
        (Step 4/5). Pass ``forecasts`` shape (T, 3).
    """
    out = np.asarray(chunk, dtype=np.float64).copy()
    if action_frame == "delta":
        out[..., 0:3] += np.asarray(ee_xyz, dtype=np.float64).reshape(-1)[0:3]
    elif action_frame == "forecast":
        if forecasts is None:
            raise ValueError("action_frame='forecast' needs forecasts (T, 3)")
        from policy.relabel import actions_from_forecast_rel

        out = actions_from_forecast_rel(out, forecasts)
    elif action_frame != "abs":
        raise ValueError(f"action_frame must be abs|delta|forecast, got {action_frame!r}")
    return out


def load_frames(checkpoint: str | Path) -> dict[str, Any]:
    """Frames a checkpoint was trained with. Old checkpoints (no file) = abs / abs."""
    import json

    p = Path(checkpoint) / FRAMES_FILE
    d = json.loads(p.read_text()) if p.is_file() else {}
    return {"cond_frame": d.get("cond_frame", "abs"), "action_frame": d.get("action_frame", "abs"), **d}


def oracle_flat_to_state(flat: np.ndarray | torch.Tensor) -> ObjectState:
    """Convert Oracle state to ObjectState."""
    # Slots: pos(0:3) vel(3:6) cov(6:12) time(12) valid(13). Same as ORACLE_NAMES.
    x = np.asarray(flat, dtype=np.float64).reshape(-1)
    assert x.shape[0] >= 14, x.shape
    return ObjectState(
        position=x[0:3],
        velocity=x[3:6],
        covariance=x[6:12],
        timestamp=float(x[12]),
        valid=bool(x[13] > 0.5),
    )


def augment_conditioning(
    oracle_flat: np.ndarray | torch.Tensor,
    *,
    rng: np.random.Generator,
    cfg: AugConfig,
    delta: float | None = None,
    p_hat_z: float | None = None,
) -> np.ndarray:
    """Rebuild the 5-D pack at Δ with Gaussian noise on p̂ / v̂.

    ``delta`` given → use it (claim labels share one Δ with the action labels);
    else draw from cfg. ``p_hat_z`` given → latched grasp height, as at eval.
    """
    # Eval-only switch (see AugConfig). Training never sets it.
    if cfg.zero_conditioning:
        return np.zeros(CONDITIONING_DIM, dtype=np.float64)

    state = oracle_flat_to_state(oracle_flat)
    if delta is None:
        delta = float(rng.uniform(cfg.delta_min, cfg.delta_max))
    # Same helper the filter path uses, so train and deploy build the 4 numbers alike.
    cond = conditioning_vector(state, delta=float(delta), p_hat_z=p_hat_z).astype(np.float64)
    # Layout: [p_hat_x, p_hat_y, p_hat_z, v_hat_x, v_hat_y]
    # Shake place (incl. z) and XY speed a bit, like a real tracker would.
    cond[0:3] += rng.normal(0.0, cfg.pos_noise_std, size=3)
    cond[3:5] += rng.normal(0.0, cfg.vel_noise_std, size=2)
    return cond


class PolicyDataset(Dataset):
    """Wrap LeRobotDataset: append aug conditioning to proprio → 12-D state.

    Each read: take the 8 robot numbers, make 4 fresh noisy object numbers,
    glue them (robot first, object last) -> 12 numbers. Drop the side data.
    """

    def __init__(
        self,
        base: _SizedMapDataset,
        *,
        aug: AugConfig | None = None,
        apply_aug: bool = True,
    ):
        self.base = base
        self.aug = aug or AugConfig()
        self.apply_aug = bool(apply_aug)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base[idx])
        state = item["observation.state"]
        if isinstance(state, torch.Tensor):
            state = state.detach().cpu().float()
        else:
            state = torch.as_tensor(state, dtype=torch.float32)
        # torch.initial_seed() differs per DataLoader worker and is redrawn each
        # epoch, so noise is fresh on every visit yet reproducible from --seed.
        # With num_workers=0 nothing varies it and the draw stays frozen.
        rng = np.random.default_rng(
            [self.aug.seed, int(idx), int(torch.initial_seed()) & 0xFFFFFFFF]
        )

        # LeRobot delta_timestamps may yield state as (T, D) — use last frame for proprio/cond.
        if state.ndim == 2:
            state_last = state[-1]
            state_seq = state
        else:
            state_last = state
            state_seq = None

        # Claim labels: one Δ (whole ticks) for token AND labels; p̂z from the log.
        shared_delta: float | None = None
        shift = 0
        p_hat_z: float | None = None
        if self.aug.label_shift:
            lo, hi = self.aug.shift_steps_range()
            shift = int(rng.integers(lo, hi + 1))
            shared_delta = shift * float(self.aug.dt)
            if "observation.conditioning" in item:
                logged = item["observation.conditioning"]
                if isinstance(logged, torch.Tensor):
                    logged = logged.detach().cpu().numpy()
                logged = np.asarray(logged, dtype=np.float64)
                if logged.ndim == 2:
                    logged = logged[-1]
                if np.isfinite(logged[2]):
                    p_hat_z = float(logged[2])

        if self.apply_aug and "observation.oracle_state" in item:
            oracle = item["observation.oracle_state"]
            if isinstance(oracle, torch.Tensor):
                oracle = oracle.detach().cpu().numpy()
            oracle = np.asarray(oracle)
            if oracle.ndim == 2:
                oracle = oracle[-1]
            cond = augment_conditioning(
                oracle, rng=rng, cfg=self.aug, delta=shared_delta, p_hat_z=p_hat_z
            )
        elif "observation.conditioning" in item:
            # No oracle to rebuild from: use the saved clean 4 numbers as they are.
            cond = item["observation.conditioning"]
            if isinstance(cond, torch.Tensor):
                cond = cond.detach().cpu().numpy()
            cond = np.asarray(cond)
            if cond.ndim == 2:
                cond = cond[-1]
            if self.aug.zero_conditioning:
                cond = np.zeros_like(cond)
        else:
            raise KeyError(
                "PolicyDataset needs observation.oracle_state or observation.conditioning"
            )
        if self.aug.label_shift and "action" in item:
            # Label chunk = motions from t+Δ on. Proprio = last command already
            # executed *before* t+Δ (same Δ as the token). Using act_all[shift]
            # would equal label[0] and let the net copy input → first output.
            # shift=0 (Δ < h/2): keep the measured state at t_c.
            n = int(self.aug.chunk_size)
            act_all = torch.as_tensor(item["action"], dtype=torch.float32)
            if act_all.shape[0] < shift + n:
                raise ValueError(
                    f"label_shift needs {shift + n} actions, dataset gave {act_all.shape[0]}; "
                    "load chunk_size + extra_action_steps() action timestamps"
                )
            if shift >= 1:
                rolled = act_all[shift - 1, :PROPRIO_DIM].clone()
                if state_seq is not None:
                    state_seq = state_seq.clone()
                    state_seq[..., :PROPRIO_DIM] = rolled
                    state_last = state_seq[-1]
                else:
                    state_last = state_last.clone()
                    state_last[:PROPRIO_DIM] = rolled
            item["action"] = act_all[shift : shift + n].clone()
            if "action_is_pad" in item:
                item["action_is_pad"] = torch.as_tensor(item["action_is_pad"])[shift : shift + n]
        # Frames: rel cond uses (possibly rolled) hand; action_frame chooses the subtract base.
        ee_clean = state_last[0:3].numpy().astype(np.float64)
        if not self.aug.zero_conditioning:
            cond = cond_to_model(cond, ee_clean, self.aug.cond_frame)
        if self.aug.action_frame != "abs" and "action" in item:
            act = torch.as_tensor(item["action"], dtype=torch.float32).clone()
            if self.aug.action_frame == "delta":
                # d = target − hand_now (old V2 path).
                act[..., 0:3] -= torch.as_tensor(ee_clean, dtype=torch.float32)
            elif self.aug.action_frame == "forecast":
                # d_k = target_k − p̂_k (claim Step 4). Needs oracle + Δ.
                if "observation.oracle_state" not in item:
                    raise KeyError(
                        "action_frame='forecast' needs observation.oracle_state"
                    )
                from interfaces.forecast import forecast_horizon
                from policy.relabel import actions_to_forecast_rel

                oracle = item["observation.oracle_state"]
                if isinstance(oracle, torch.Tensor):
                    oracle = oracle.detach().cpu().numpy()
                oracle = np.asarray(oracle)
                if oracle.ndim == 2:
                    oracle = oracle[-1]
                st = oracle_flat_to_state(oracle)
                if shared_delta is not None:
                    delta = shared_delta
                else:
                    delta = float(rng.uniform(self.aug.delta_min, self.aug.delta_max))
                act_np = act.detach().cpu().numpy()
                # Support (8,) single step or (T, 8) chunk.
                single = act_np.ndim == 1
                if single:
                    act_np = act_np.reshape(1, -1)
                forecasts = forecast_horizon(
                    st, delta, dt=float(self.aug.dt), n=act_np.shape[0], p_hat_z=p_hat_z
                )
                act_np = actions_to_forecast_rel(act_np, forecasts)
                if single:
                    act_np = act_np.reshape(-1)
                act = torch.as_tensor(act_np, dtype=torch.float32)
            else:
                raise ValueError(
                    f"action_frame must be abs|delta|forecast, got {self.aug.action_frame!r}"
                )
            item["action"] = act
        if self.apply_aug and self.aug.ee_noise_std > 0:
            # Noisy copy of the hand XYZ only in what the model reads.
            shake = torch.as_tensor(
                rng.normal(0.0, self.aug.ee_noise_std, size=3), dtype=torch.float32
            )
            if state_seq is not None:
                state_seq = state_seq.clone()
                state_seq[..., 0:3] += shake
            else:
                state_last = state_last.clone()
                state_last[0:3] += shake
        cond_t = torch.as_tensor(cond, dtype=torch.float32).reshape(CONDITIONING_DIM)
        # Glue: [8 robot | 4 object] -> 12. Order matters; infer must match.
        if state_seq is not None:
            # Broadcast same aug conditioning across obs history (usually T=1).
            cond_rep = cond_t.unsqueeze(0).expand(state_seq.shape[0], -1)
            item["observation.state"] = torch.cat(
                [state_seq.reshape(-1, PROPRIO_DIM), cond_rep], dim=-1
            )
        else:
            item["observation.state"] = torch.cat(
                [state_last.reshape(PROPRIO_DIM), cond_t], dim=-1
            )
        assert item["observation.state"].shape[-1] == STATE_DIM

        # Drop aux keys so Normalize / SmolVLA only see state + images + action.
        item.pop("observation.conditioning", None)
        item.pop("observation.oracle_state", None)
        return item


def policy_features_for_model(raw_features: dict) -> dict:
    """Shrink dataset meta features to what SmolVLA should consume.

    Tells the model: state is 12 wide, not 8. Side data is hidden.
    """
    out = {}
    for k, v in raw_features.items():
        if k in ("observation.conditioning", "observation.oracle_state"):
            continue
        if k.startswith("observation.") or k == "action" or k.startswith("observation.images"):
            out[k] = dict(v)
    st = dict(out["observation.state"])
    st["shape"] = (STATE_DIM,)
    st["names"] = list(st.get("names") or []) + [f"cond_{i}" for i in range(CONDITIONING_DIM)]
    out["observation.state"] = st
    return out


def expand_state_stats(stats: dict) -> dict:
    """Pad observation.state stats for concatenated proprio + conditioning dims.

    The model scales each input with saved min/max/mean/std. Saved stats only
    cover 8 robot numbers, so we add the 4 object numbers' stats to make 12.
    The same stats must be used at train and infer.
    """
    if "observation.state" not in stats:
        return {
            k: v
            for k, v in stats.items()
            if k not in ("observation.conditioning", "observation.oracle_state")
        }

    out = {
        k: v
        for k, v in stats.items()
        if k not in ("observation.conditioning", "observation.oracle_state")
    }
    st = {k: np.asarray(v) for k, v in stats["observation.state"].items()}
    cond = stats.get("observation.conditioning")
    if cond is None:
        # No saved stats for the 4 numbers: use a simple 0/1 fallback.
        zeros = np.zeros(CONDITIONING_DIM, dtype=np.float32)
        ones = np.ones(CONDITIONING_DIM, dtype=np.float32)
        cond_stats = {"min": zeros, "max": ones, "mean": zeros, "std": ones, "count": st.get("count")}
    else:
        cond_stats = {k: np.asarray(v) for k, v in cond.items()}

    merged = {}
    for key in ("min", "max", "mean", "std"):
        merged[key] = np.concatenate(
            [st[key].reshape(-1)[:PROPRIO_DIM], cond_stats[key].reshape(-1)[:CONDITIONING_DIM]]
        ).astype(np.float32)
    if "count" in st:
        merged["count"] = st["count"]
    out["observation.state"] = merged
    return out


def frame_stats(
    stats: dict,
    dataset_root: str | Path,
    *,
    cond_frame: str,
    action_frame: str,
    chunk_size: int,
    n_samples: int = 400_000,
    seed: int = 0,
    shift_steps_max: int = 0,
    dt: float = 1.0 / 30.0,
) -> dict:
    """Replace normalization stats for rel cond / delta action (abs frames: unchanged).

    ``stats`` is the 12-D output of ``expand_state_stats``. Reads only the number
    columns of the LeRobot parquet files (no images), so it takes seconds.
    Delta action = action[t+k] - hand[t], k in [0, chunk), clipped at episode end,
    the same pairing the chunked training samples use.
    """
    if cond_frame == "abs" and action_frame == "abs":
        return stats
    import pyarrow.parquet as pq

    files = sorted(Path(dataset_root).glob("data/*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet under {dataset_root}/data")
    states, conds, acts, ep_start, ep_len = [], [], [], [], []
    n = 0
    for f in files:
        t = pq.read_table(f, columns=["observation.state", "observation.conditioning", "action"])
        s = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False))
        states.append(s)
        conds.append(np.stack(t.column("observation.conditioning").to_numpy(zero_copy_only=False)))
        acts.append(np.stack(t.column("action").to_numpy(zero_copy_only=False)))
        ep_start.append(np.full(len(s), n))
        ep_len.append(np.full(len(s), len(s)))
        n += len(s)
    S, C, A = np.concatenate(states), np.concatenate(conds), np.concatenate(acts)
    start, length = np.concatenate(ep_start), np.concatenate(ep_len)

    def _summ(x: np.ndarray) -> dict:
        return {
            "min": x.min(0).astype(np.float32),
            "max": x.max(0).astype(np.float32),
            "mean": x.mean(0).astype(np.float32),
            "std": np.maximum(x.std(0), 1e-6).astype(np.float32),
        }

    out = dict(stats)
    st = {k: np.asarray(v).copy() for k, v in stats["observation.state"].items()}
    if cond_frame == "rel":
        rel = C.copy()
        rel[:, 0:2] -= S[:, 0:2]
        cs = _summ(rel)
        for k in ("min", "max", "mean", "std"):
            st[k][PROPRIO_DIM:] = cs[k]
    out["observation.state"] = st
    if action_frame == "delta":
        rng = np.random.default_rng(seed)
        t = rng.integers(0, len(S), size=min(n_samples, len(S)))
        k = rng.integers(0, chunk_size, size=len(t))
        j = np.minimum(t + k, start[t] + length[t] - 1)
        d = A[j].copy()
        d[:, 0:3] -= S[t, 0:3]
        a_old = {kk: np.asarray(v) for kk, v in stats["action"].items()}
        a_new = _summ(d)
        # Rotation / gripper columns keep their original stats (std 0 stays 0).
        for kk in ("min", "max", "mean", "std"):
            col = a_old[kk].astype(np.float32).copy()
            col[0:3] = a_new[kk][0:3]
            a_new[kk] = col
        if "count" in a_old:
            a_new["count"] = a_old["count"]
        out["action"] = a_new
    elif action_frame == "forecast":
        # d = action[t + s + k] − p̂_k, p̂_k = p_t + v_t·(s + k)·dt, Z = logged p̂z.
        O = np.concatenate(
            [
                np.stack(pq.read_table(f, columns=["observation.oracle_state"])
                         .column("observation.oracle_state").to_numpy(zero_copy_only=False))
                for f in files
            ]
        )
        rng = np.random.default_rng(seed)
        t = rng.integers(0, len(S), size=min(n_samples, len(S)))
        s_hi = max(0, int(shift_steps_max))
        s = rng.integers(0, s_hi + 1, size=len(t))
        k = rng.integers(0, chunk_size, size=len(t))
        j = np.minimum(t + s + k, start[t] + length[t] - 1)
        lead = (s + k) * float(dt)
        p_hat = O[t, 0:3] + O[t, 3:6] * lead[:, None]
        pz = C[t, 2]
        p_hat[:, 2] = np.where(np.isfinite(pz), pz, O[t, 2])
        d = A[j].copy()
        d[:, 0:3] -= p_hat
        a_old = {kk: np.asarray(v) for kk, v in stats["action"].items()}
        a_new = _summ(d)
        for kk in ("min", "max", "mean", "std"):
            col = a_old[kk].astype(np.float32).copy()
            col[0:3] = a_new[kk][0:3]
            a_new[kk] = col
        if "count" in a_old:
            a_new["count"] = a_old["count"]
        out["action"] = a_new
    return out
