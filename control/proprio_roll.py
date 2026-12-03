"""Roll robot proprio from arm targets that were actually sent.

Plain words: the cameras are from capture time ``t_c``. By the time the
plan's first move runs (``t_c + Δ_est``), the arm has already followed the
targets we commanded. Tell the net that rolled pose — not a stale measured
pose from the picture, and not the true applied delay.
"""

from __future__ import annotations

import numpy as np


def roll_proprio_from_targets(
    times: np.ndarray | list[float],
    targets: np.ndarray | list[np.ndarray],
    t_query: float,
    *,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Return the last commanded 8-D target already executed *before* ``t_query``.

    ``times[i]`` is when target ``targets[i]`` was sent (or became due).
    Callers use this for the proprio the policy reads at plan time:

        proprio = roll_proprio_from_targets(sent_t, sent_a, t_c + delta_est)

    Strictly before ``t_query`` so the command that becomes due *at* ``t_c + Δ``
    (label slot 0) is not fed back as input. Empty log → ``fallback`` (or zeros).
    Targets must be absolute EE pose + grip.
    """
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    if t.size == 0:
        if fallback is None:
            return np.zeros(8, dtype=np.float64)
        return np.asarray(fallback, dtype=np.float64).reshape(-1).copy()
    a = np.asarray(targets, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[0] != t.shape[0]:
        raise ValueError(f"times {t.shape} vs targets {a.shape}")
    if a.shape[1] < 8:
        raise ValueError(f"targets must be ≥8-D (got {a.shape[1]})")
    # Newest command with time < t_query (exclude the one that starts at t_query).
    i = int(np.searchsorted(t, float(t_query), side="left")) - 1
    if i < 0:
        if fallback is None:
            return a[0, :8].copy()
        return np.asarray(fallback, dtype=np.float64).reshape(-1)[:8].copy()
    return a[i, :8].copy()


def overwrite_batch_proprio(batch: dict, proprio: np.ndarray) -> None:
    """Replace the 8 robot numbers in ``observation.state``; keep the cond pack.

    Mutates ``batch`` in place. Use after rolling proprio so images + pack stay
    on capture time ``t_c`` while the hand numbers match ``t_c + Δ_est``.
    """
    import torch

    p = np.asarray(proprio, dtype=np.float32).reshape(-1)
    if p.size < 8:
        raise ValueError(f"proprio must be ≥8-D, got {p.shape}")
    key = "observation.state"
    st = batch[key]
    if not isinstance(st, torch.Tensor):
        raise TypeError(f"{key} must be a tensor, got {type(st)}")
    # Shape (B, D) or (D,); proprio occupies the leading 8 slots.
    if st.ndim == 1:
        st = st.clone()
        st[:8] = torch.as_tensor(p[:8], dtype=st.dtype, device=st.device)
        batch[key] = st
    elif st.ndim == 2:
        st = st.clone()
        st[:, :8] = torch.as_tensor(p[:8], dtype=st.dtype, device=st.device)
        batch[key] = st
    else:
        raise ValueError(f"{key} must be 1-D or 2-D, got {tuple(st.shape)}")
