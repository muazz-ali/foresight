"""Training helpers: per-sample Δ + sensor noise; pack the 14-D policy state.

State = [8 proprio | 5 cond (p̂x, p̂y, p̂z, v̂x, v̂y) | Δ_est] (policy/features.py).
Claim path (default) = DESIGN_V3 §4.1 items 4–8: one whole-tick shift s per sample
builds the cond, the roll-forward proprio, Δ_est and the label chunk. The cond /
anchor rule lives once in ``policy.relabel`` (eval imports the same functions).
“Oracle state” = perfect sim pose saved each frame (14-D; Δ rebuild uses it).
Δ default = 0–0.2 s, NOT the sim yaml ``policy_look_ahead_s``; noise from ``smolvla.yaml``.

Why this file exists:
  * The saved data has clean, perfect numbers. A real camera + filter gives
    slightly wrong ones. So at train time we rebuild the object numbers every time
    we read a frame and add a little random noise. This gives the model
    examples of small input errors during training.
  * We glue cond + Δ_est onto the 8 robot numbers -> the 14-number state.
    Eval / deploy must build the same 14 numbers in the same order.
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
from policy.features import CONDITIONING_DIM, DELTA_EST_NAME, HOLD_NEVER, PROPRIO_DIM, STATE_DIM
from policy.relabel import anchors_for_chunk, cond_for_sample


class _SizedMapDataset(Protocol):
    """Map-style dataset: torch.utils.data.Dataset does not declare __len__."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Any: ...


# Noise sizes (smolvla.yaml). No fallback: a missing yaml must raise. Its delta_*
# keys (sim policy_look_ahead_s = the expert's collect-time Δ) are NOT used here.
_AUG_YAML = policy_aug_defaults()
# Claim training Δ (§4.1 item 4): s ∈ {0..6} ticks = 0–200 ms, seen cells only.
TRAIN_DELTA_MIN_S = 0.0
TRAIN_DELTA_MAX_S = 0.2


@dataclass
class AugConfig:
    """Per-sample Δ (packed as Δ_est) + sensor noise (``smolvla.yaml``).

    Old fixed-Δ runs: ``label_shift=False, action_frame="abs", delta_min=delta_max=0.25``.
    """

    # Look-ahead time in seconds: "where will the object be this far ahead?"
    delta_min: float = TRAIN_DELTA_MIN_S
    delta_max: float = TRAIN_DELTA_MAX_S
    # Noise size (std dev) added to the cond inputs: meters, and meters/second.
    pos_noise_std: float = _AUG_YAML["pos_noise_std"]
    vel_noise_std: float = _AUG_YAML["vel_noise_std"]
    seed: int = 0  # makes the noise repeatable
    zero_conditioning: bool = False  # eval sanity: force zeros on the 5 cond dims
    # Frames (see POLICY_FRAMES): "abs" = world numbers as before.
    # cond_frame "rel": p̂ minus hand XY ("object will be 2 cm ahead of you").
    # action_frame "delta": hand XYZ targets minus hand XYZ at the obs frame.
    # action_frame "forecast": d_k = u_m − a_k with the §4.1 anchor rule.
    cond_frame: str = "abs"
    action_frame: str = "forecast"
    # Noise (m) on the hand XYZ the model reads. Rel cond / delta action use the
    # clean hand, so this only stops "copy my hand + offset" shortcuts.
    ee_noise_std: float = _AUG_YAML["ee_noise_std"]
    # Hand X, Y the model reads (``hand_to_model``): True/"all", False/"none" (zeroed), "grasped"
    # (zeroed while the gripper is open), "free" (zeroed while the object is free = before the
    # latch L). With label_shift the rolled proprio is the expert's previous command, so
    # hand − p̂ ≈ d_0 (corr 1.00): the model learns to repeat its own hand, and in closed loop an
    # offset decays slowly (2026-12-21: +15 mm closing-axis bias at close). "none" / "grasped" also
    # starve carry / place (+10 mm offline), where the hand position is needed.
    hand_xy_input: bool | str = True
    # Claim labels (§4.1; off = old behaviour). When on:
    #   * Δ is drawn ONCE per sample as whole ticks s and the SAME s builds the
    #     cond, Δ_est, the roll-forward proprio and the labels;
    #   * the label chunk starts at t + Δ (the motion when it lands), so the
    #     dataset must load chunk_size + max_shift_steps actions;
    #   * proprio = last command before t+Δ (act[shift−1]); shift=0 keeps measured;
    #   * cond / anchors = policy.relabel latch/hold rule; p̂z = object centre (not the expert latch).
    label_shift: bool = True
    chunk_size: int = 25
    dt: float = 1.0 / 30.0
    # Phase B Q1: coast forecast action anchors through L..H-1 and freeze at object pose at H.
    anchor_coast_to_hold: bool = False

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


def hand_to_model(state: torch.Tensor, hand_xy_input: bool | str, free=None) -> torch.Tensor:
    """State the model reads: hand X, Y (``state[..., 0:2]``) zeroed as the checkpoint was trained
    (``hand_xy_input`` in FRAMES_FILE; see AugConfig). "grasped": zeroed where the gripper slot
    (``state[..., 7]``, commanded open = 1) says open. "free": zeroed where ``free`` (bool, or one per
    leading index of ``state``) is True: train = capture before L, runtime = HoldLatch not latched.
    Train and eval share this."""
    mode = {True: "all", False: "none"}.get(hand_xy_input, hand_xy_input)
    if mode == "all":
        return state
    if mode == "none":
        hide = torch.ones_like(state[..., 0:1], dtype=torch.bool)
    elif mode == "grasped":
        hide = state[..., 7:8] >= 0.5
    elif mode == "free":
        if free is None:
            raise ValueError("hand_xy_input='free' needs the object-free flag")
        hide = torch.as_tensor(free, dtype=torch.bool, device=state.device)
        hide = hide.reshape(hide.shape + (1,) * (state.ndim - hide.ndim))
    else:
        raise ValueError(f"hand_xy_input must be all|none|grasped|free, got {hand_xy_input!r}")
    state = state.clone()
    state[..., 0:2] = torch.where(hide, torch.zeros_like(state[..., 0:2]), state[..., 0:2])
    return state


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


def _last_np(x: Any) -> np.ndarray:
    """Tensor / array → float64 numpy, last row if LeRobot gave an obs history (T, D)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    return x[-1] if x.ndim == 2 else x


# Side columns for train-time rebuilds; never model inputs. Pointing = the pointing
# head's label (wired separately), so it stays in the item but is not a state input.
AUX_KEYS = (
    "observation.conditioning",
    "observation.oracle_state",
    "observation.hold_anchor",
    "observation.latch_velocity",
    "observation.frames_to_latch",
    "observation.frames_to_hold",
)
NOT_MODEL_INPUTS = AUX_KEYS + (
    "observation.pointing",
    "observation.pointing_wrist",
    "observation.pointing_wrist_valid",
)


class PolicyDataset(Dataset):
    """Wrap LeRobotDataset: proprio + cond + Δ_est → 14-D state; shifted / relative labels.

    Each read (claim path, §4.1): draw s ticks; cond and anchors from the latch/hold rule
    (policy.relabel), noise on inputs only; proprio rolled to t+Δ; label chunk from
    t+Δ as d_k = u_m − a_k; padded slots flagged in ``actions_id_pad``.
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
        if self.aug.action_frame == "forecast" and not self.aug.label_shift:
            raise ValueError("action_frame='forecast' needs label_shift (the §4.1 shift + latch/hold rule)")
        # Precompute per-episode object position at hold frame H when anchor_coast_to_hold is enabled.
        self._hold_pos_by_ep: dict[int, np.ndarray] = {}
        if self.aug.anchor_coast_to_hold and hasattr(base, "hf_dataset") and hasattr(base, "episode_data_index"):
            hf = base.hf_dataset
            edi = base.episode_data_index
            if "observation.oracle_state" in hf.column_names and "observation.frames_to_hold" in hf.column_names:
                fth_col = hf["observation.frames_to_hold"]
                n_eps = len(edi["from"])
                for e in range(n_eps):
                    fr = int(edi["from"][e])
                    to = int(edi["to"][e])
                    fth0 = float(np.asarray(fth_col[fr], dtype=np.float64).reshape(-1)[0])
                    if fth0 < HOLD_NEVER * 0.5:
                        h_row = fr + int(round(fth0))
                        if fr <= h_row < to:
                            o_h = np.asarray(hf["observation.oracle_state"][h_row], dtype=np.float64).reshape(-1)
                            self._hold_pos_by_ep[e] = o_h[0:3].copy()
                            continue
                    self._hold_pos_by_ep[e] = np.full(3, np.nan, dtype=np.float64)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base[idx])
        aug = self.aug
        state = item["observation.state"]
        if isinstance(state, torch.Tensor):
            state = state.detach().cpu().float()
        else:
            state = torch.as_tensor(state, dtype=torch.float32)
        # torch.initial_seed() differs per DataLoader worker and is redrawn each
        # epoch, so noise is fresh on every visit yet reproducible from --seed.
        # With num_workers=0 nothing varies it and the draw stays frozen.
        rng = np.random.default_rng([aug.seed, int(idx), int(torch.initial_seed()) & 0xFFFFFFFF])

        # LeRobot delta_timestamps may yield state as (T, D) — use last frame for proprio/cond.
        if state.ndim == 2:
            state_last, state_seq = state[-1], state
        else:
            state_last, state_seq = state, None

        shift = 0
        free = None  # object free at capture (before the latch L); label_shift only
        if aug.label_shift:
            missing = [k for k in AUX_KEYS[1:] if k not in item]
            if missing:
                raise KeyError(f"label_shift needs {missing} (re-convert with policy/convert_h5.py)")
            lo, hi = aug.shift_steps_range()
            shift = int(rng.integers(lo, hi + 1))
            delta = shift * float(aug.dt)
            oracle = _last_np(item["observation.oracle_state"])
            p, v = oracle[0:3], oracle[3:6]
            hold = _last_np(item["observation.hold_anchor"])
            v_latch = _last_np(item["observation.latch_velocity"])
            ftl = float(_last_np(item["observation.frames_to_latch"]).reshape(-1)[0])
            fth = float(_last_np(item["observation.frames_to_hold"]).reshape(-1)[0])
            cond = cond_for_sample(p, v, hold, v_latch, ftl, fth, shift, aug.dt)
            free = ftl > 0  # the same rule cond_for_sample uses
            if self.apply_aug:
                cond[0:3] += rng.normal(0.0, aug.pos_noise_std, size=3)
                if fth > 0:  # after H the runtime v̂ is exactly 0
                    cond[3:5] += rng.normal(0.0, aug.vel_noise_std, size=2)
            if aug.zero_conditioning:
                cond = np.zeros(CONDITIONING_DIM, dtype=np.float64)
        else:
            # Old fixed-Δ path (reproduce pre-§4.1 runs): unshifted labels.
            delta = float(rng.uniform(aug.delta_min, aug.delta_max))
            if self.apply_aug and "observation.oracle_state" in item:
                cond = augment_conditioning(
                    _last_np(item["observation.oracle_state"]), rng=rng, cfg=aug, delta=delta
                )
            elif "observation.conditioning" in item:
                # No oracle to rebuild from: use the saved clean numbers as they are.
                cond = _last_np(item["observation.conditioning"])
                if aug.zero_conditioning:
                    cond = np.zeros_like(cond)
            else:
                raise KeyError("PolicyDataset needs observation.oracle_state or observation.conditioning")

        pad = item.get("action_is_pad")
        if aug.label_shift and "action" in item:
            # Label chunk = motions from t+Δ on. Proprio = last command already
            # executed *before* t+Δ (same Δ as the token). Using act_all[shift]
            # would equal label[0] and let the net copy input → first output.
            # shift=0 (Δ < h/2): keep the measured state at t_c.
            n = int(aug.chunk_size)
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
            if pad is not None:
                pad = torch.as_tensor(pad)[shift : shift + n]
                item["action_is_pad"] = pad
        if pad is not None:
            # SmolVLA (LeRobot 0.3.3) masks the loss with "actions_id_pad", not the
            # dataset's "action_is_pad": without this, padded slots train (§4.1 item 8).
            item["actions_id_pad"] = torch.as_tensor(pad, dtype=torch.bool)

        # Frames: rel cond uses (possibly rolled) hand; action_frame chooses the subtract base.
        ee_clean = state_last[0:3].numpy().astype(np.float64)
        if not aug.zero_conditioning:
            cond = cond_to_model(cond, ee_clean, aug.cond_frame)
        if aug.action_frame != "abs" and "action" in item:
            act = torch.as_tensor(item["action"], dtype=torch.float32).clone()
            if aug.action_frame == "delta":
                # d = target − hand_now (old V2 path).
                act[..., 0:3] -= torch.as_tensor(ee_clean, dtype=torch.float32)
            elif aug.action_frame == "forecast":
                # d_k = u_m − a_k (§4.1 item 6, clean oracle anchors).
                if aug.anchor_coast_to_hold:
                    hold_pos = None
                    ep_idx_raw = item.get("episode_index")
                    if ep_idx_raw is not None:
                        ep_i = int(ep_idx_raw.item() if isinstance(ep_idx_raw, torch.Tensor) else ep_idx_raw)
                        hold_pos = self._hold_pos_by_ep.get(ep_i)
                    if hold_pos is None and "observation.hold_pos" in item:
                        hold_pos = _last_np(item["observation.hold_pos"])[0:3]
                    if hold_pos is None:
                        o_raw = item["observation.oracle_state"]
                        o_arr = o_raw.detach().cpu().numpy() if isinstance(o_raw, torch.Tensor) else np.asarray(o_raw)
                        if o_arr.ndim == 2 and fth < HOLD_NEVER * 0.5:
                            h_rel = int(round(fth))
                            if 0 <= h_rel < o_arr.shape[0]:
                                hold_pos = np.asarray(o_arr[h_rel, 0:3], dtype=np.float64)
                    if hold_pos is None:
                        hold_pos = np.full(3, np.nan, dtype=np.float64) if fth >= shift + act.shape[0] else hold
                    anchors = anchors_for_chunk(
                        p, v, hold, ftl, shift + np.arange(act.shape[0]), aug.dt,
                        coast_to_hold=True, frames_to_hold=fth, hold_pos=hold_pos,
                    )
                else:
                    anchors = anchors_for_chunk(p, v, hold, ftl, shift + np.arange(act.shape[0]), aug.dt)
                act[:, 0:3] -= torch.as_tensor(anchors, dtype=torch.float32)
            else:
                raise ValueError(f"action_frame must be abs|delta|forecast, got {aug.action_frame!r}")
            item["action"] = act
        if self.apply_aug and aug.ee_noise_std > 0:
            # Noisy copy of the hand XYZ only in what the model reads.
            shake = torch.as_tensor(rng.normal(0.0, aug.ee_noise_std, size=3), dtype=torch.float32)
            if state_seq is not None:
                state_seq = state_seq.clone()
                state_seq[..., 0:3] += shake
            else:
                state_last = state_last.clone()
                state_last[0:3] += shake
        state_last = hand_to_model(state_last, aug.hand_xy_input, free)
        if state_seq is not None:
            state_seq = hand_to_model(state_seq, aug.hand_xy_input, free)
        # Glue: [8 robot | 5 object | Δ_est] -> 14. Order matters; infer must match.
        tail = torch.as_tensor(np.append(cond, delta), dtype=torch.float32).reshape(STATE_DIM - PROPRIO_DIM)
        if state_seq is not None:
            # Broadcast the same cond across obs history (usually T=1).
            tail_rep = tail.unsqueeze(0).expand(state_seq.shape[0], -1)
            item["observation.state"] = torch.cat([state_seq.reshape(-1, PROPRIO_DIM), tail_rep], dim=-1)
        else:
            item["observation.state"] = torch.cat([state_last.reshape(PROPRIO_DIM), tail], dim=-1)
        assert item["observation.state"].shape[-1] == STATE_DIM

        # Drop aux keys so Normalize / SmolVLA only see state + images + action.
        for k in AUX_KEYS:
            item.pop(k, None)
        return item


def policy_features_for_model(raw_features: dict) -> dict:
    """Shrink dataset meta features to what SmolVLA should consume.

    Tells the model: state is 14 wide (8 robot + 5 object + Δ_est). Side data is hidden.
    """
    out = {}
    for k, v in raw_features.items():
        if k in NOT_MODEL_INPUTS:
            continue
        if k.startswith("observation.") or k == "action" or k.startswith("observation.images"):
            out[k] = dict(v)
    st = dict(out["observation.state"])
    st["shape"] = (STATE_DIM,)
    st["names"] = (
        list(st.get("names") or []) + [f"cond_{i}" for i in range(CONDITIONING_DIM)] + [DELTA_EST_NAME]
    )
    out["observation.state"] = st
    return out


def _delta_est_stats(aug: AugConfig) -> dict:
    """Δ_est stats: discrete uniform over s ticks (claim) or continuous uniform (old path)."""
    if aug.label_shift:
        lo, hi = aug.shift_steps_range()
        n = hi - lo + 1
        mean, std = 0.5 * (lo + hi) * aug.dt, aug.dt * np.sqrt((n * n - 1) / 12.0)
        mn, mx = lo * aug.dt, hi * aug.dt
    else:
        mn, mx = float(aug.delta_min), float(aug.delta_max)
        mean, std = 0.5 * (mn + mx), (mx - mn) / np.sqrt(12.0)
    # Constant Δ_est (fixed-Δ run): unit std so an eval Δ change cannot blow the input up.
    return {k: np.float32(x) for k, x in
            {"min": mn, "max": mx, "mean": mean, "std": std if std > 0 else 1.0}.items()}


def expand_state_stats(stats: dict, aug: AugConfig | None = None) -> dict:
    """Pad observation.state stats for concatenated proprio + cond + Δ_est dims.

    The model scales each input with saved min/max/mean/std. Saved stats only
    cover 8 robot numbers, so we add the 5 object numbers (logged-pack stats;
    ``frame_stats`` replaces them with the §4.1 rule) and Δ_est to make 14.
    The same stats must be used at train and infer.
    """
    aug = aug or AugConfig()
    out = {k: v for k, v in stats.items() if k not in AUX_KEYS}
    if "observation.state" not in stats:
        return out
    st = {k: np.asarray(v) for k, v in stats["observation.state"].items()}
    cond = stats.get("observation.conditioning")
    if cond is None:
        # No saved stats for the object numbers: use a simple 0/1 fallback.
        zeros = np.zeros(CONDITIONING_DIM, dtype=np.float32)
        ones = np.ones(CONDITIONING_DIM, dtype=np.float32)
        cond_stats = {"min": zeros, "max": ones, "mean": zeros, "std": ones}
    else:
        cond_stats = {k: np.asarray(v) for k, v in cond.items()}
    dstats = _delta_est_stats(aug)

    merged = {}
    for key in ("min", "max", "mean", "std"):
        merged[key] = np.concatenate(
            [
                st[key].reshape(-1)[:PROPRIO_DIM],
                cond_stats[key].reshape(-1)[:CONDITIONING_DIM],
                [dstats[key]],
            ]
        ).astype(np.float32)
    if "count" in st:
        merged["count"] = st["count"]
    out["observation.state"] = merged
    return out


def frame_stats(
    stats: dict,
    dataset_root: str | Path,
    *,
    aug: AugConfig,
    episodes: list[int],
    n_samples: int = 400_000,
    seed: int = 0,
) -> dict:
    """Normalization stats from the TRAIN ``episodes`` only, as the training samples have them.

    SmolVLA (LeRobot 0.3.3) normalizes STATE and ACTION with MEAN_STD and leaves
    images IDENTITY, so every state / action stat is recomputed here from the
    parquet files of ``episodes`` (val / test houses must not leak in):
      * proprio 0:8 and action columns: all frames of those episodes;
      * cond 8:13: ``cond_for_sample`` (claim) or the logged pack, + rel frame;
      * Δ_est: analytic, from ``expand_state_stats``;
      * action XYZ: forecast ``u[t+s+k] − a_k`` / delta, skipping padded slots.
    ``stats`` is the 14-D output of ``expand_state_stats``. Reads only the number
    columns (no images), so it takes seconds.
    """
    import json

    import pyarrow.parquet as pq

    cond_frame, action_frame = aug.cond_frame, aug.action_frame
    root = Path(dataset_root)
    info_p = root / "meta" / "info.json"
    info = json.loads(info_p.read_text()) if info_p.is_file() else {}
    tmpl = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    chunk_n = int(info.get("chunks_size", 1000))
    eps = sorted({int(e) for e in episodes})
    if not eps:
        raise ValueError("frame_stats needs at least one train episode")
    files = [root / tmpl.format(episode_chunk=e // chunk_n, episode_index=e) for e in eps]
    missing = [f for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"no parquet for {len(missing)} train episodes, e.g. {missing[0]}")
    cols = ["observation.state", "observation.conditioning", "action"]
    if aug.label_shift:
        cols += list(AUX_KEYS[1:])
    data: dict[str, list] = {c: [] for c in cols}
    ep_start, ep_len = [], []
    n = 0
    for f in files:  # one parquet per episode (LeRobot v2.1)
        t = pq.read_table(f, columns=cols)
        for c in cols:
            data[c].append(np.stack(t.column(c).to_numpy(zero_copy_only=False)).astype(np.float64))
        m = len(data[cols[0]][-1])
        ep_start.append(np.full(m, n))
        ep_len.append(np.full(m, m))
        n += m
    D = {c: np.concatenate(v) for c, v in data.items()}
    S, C, A = D["observation.state"], D["observation.conditioning"], D["action"]
    ep_start_arr = np.concatenate(ep_start)
    end = ep_start_arr + np.concatenate(ep_len)  # one past the episode's last frame

    def _summ(x: np.ndarray, floor: float = 1e-6) -> dict:
        return {
            "min": x.min(0).astype(np.float32),
            "max": x.max(0).astype(np.float32),
            "mean": x.mean(0).astype(np.float32),
            "std": np.maximum(x.std(0), floor).astype(np.float32),
        }

    rng = np.random.default_rng(seed)
    t = rng.integers(0, len(S), size=min(n_samples, len(S)))
    lo, hi = aug.shift_steps_range() if aug.label_shift else (0, 0)
    s = rng.integers(lo, hi + 1, size=len(t))
    k = rng.integers(0, int(aug.chunk_size), size=len(t))
    if aug.label_shift:
        O, H, VL = D["observation.oracle_state"], D["observation.hold_anchor"], D["observation.latch_velocity"]
        FL = D["observation.frames_to_latch"].reshape(-1)
        FH = D["observation.frames_to_hold"].reshape(-1)
        cond = cond_for_sample(O[t, 0:3], O[t, 3:6], H[t], VL[t], FL[t], FH[t], s, aug.dt)
        # Rel frame subtracts the hand the model reads: rolled act[s−1] when s ≥ 1.
        hand = np.where((s >= 1)[:, None], A[np.minimum(t + s - 1, end[t] - 1), 0:2], S[t, 0:2])
    else:
        cond, hand = C[t].copy(), S[t, 0:2]
    if cond_frame == "rel":
        cond[:, 0:2] -= hand

    out = {kk: v for kk, v in stats.items() if kk not in ("observation.state", "action")}
    st = {kk: np.asarray(stats["observation.state"][kk], dtype=np.float32).copy()
          for kk in ("min", "max", "mean", "std")}
    # Constant proprio / action columns keep std 0, as LeRobot's own stats do.
    ps, cs = _summ(S[:, :PROPRIO_DIM], floor=0.0), _summ(cond)
    for kk in st:
        st[kk][:PROPRIO_DIM] = ps[kk]
        st[kk][PROPRIO_DIM : PROPRIO_DIM + CONDITIONING_DIM] = cs[kk]
    st["count"] = np.array([len(S)])
    out["observation.state"] = st

    a_new = _summ(A, floor=0.0)
    if action_frame != "abs":
        m = t + s + k
        ok = m < end[t]  # padded slots are masked out of the loss: keep them out of the stats
        if action_frame == "delta":
            base = np.where((s >= 1)[:, None], A[np.minimum(t + s - 1, end[t] - 1), 0:3], S[t, 0:3])
        elif action_frame == "forecast":
            if aug.anchor_coast_to_hold:
                h_idx = np.rint(t + FH[t]).astype(np.int64)
                has_hold = (FH[t] < HOLD_NEVER * 0.5) & (h_idx >= ep_start_arr[t]) & (h_idx < end[t])
                h_pos = np.where(has_hold[:, None], O[np.clip(h_idx, 0, len(O) - 1), 0:3], np.nan)
                base = anchors_for_chunk(
                    O[t, 0:3], O[t, 3:6], H[t], FL[t], (s + k)[:, None], aug.dt,
                    coast_to_hold=True, frames_to_hold=FH[t], hold_pos=h_pos,
                )[:, 0]
            else:
                base = anchors_for_chunk(O[t, 0:3], O[t, 3:6], H[t], FL[t], (s + k)[:, None], aug.dt)[:, 0]
        else:
            raise ValueError(f"action_frame must be abs|delta|forecast, got {action_frame!r}")
        d = A[m[ok]].copy()
        d[:, 0:3] -= base[ok]
        xyz = _summ(d[:, 0:3])
        for kk in ("min", "max", "mean", "std"):
            a_new[kk][0:3] = xyz[kk]
    a_new["count"] = np.array([len(A)])
    out["action"] = a_new
    return out
