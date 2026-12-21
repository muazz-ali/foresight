"""Step 4: relative actions to the forecast, and delay-aware demo relabel.

Plain words:
  * Absolute expert target at slot k is ``target_k`` (hand XYZ + quat + gripper).
  * Anchor at that slot is ``a_k`` (object place when the motion should land,
    or the frozen anchor once the gripper is closing on the object).
  * Relative label: ``d_k = target_k_xyz − a_k`` (orientation + gripper unchanged).
  * To play back: ``target_k_xyz = a_k + d_k``.

Contract (DESIGN_V3 §4.1, 2026-12-19): two events per episode,
  L = anchor latch (gripper starts closing on the object), H = hold confirmed.
``latch_hold_rows`` (item 3, training), ``HoldLatch`` (item 7, runtime),
``cond_for_sample`` (item 5) and ``anchors_for_chunk`` (item 6) are the one copy
of the rule; convert, training (transforms, frame_stats) and eval import them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from interfaces.forecast import DEFAULT_CHUNK, DEFAULT_DT_S
from policy.features import HOLD_NEVER

ACTION_DIM = 8  # ee_xyz(3) + quat_wxyz(4) + gripper(1)
HOLD_MAX_DIST_M = 0.04  # runtime hold check: tracked object this near the TCP (§4.1 item 7)


def latch_hold_rows(gripper: np.ndarray, holding: np.ndarray) -> tuple[int | None, int | None]:
    """Raw-H5 rows of the two events (§4.1 item 3). Never held → (None, None).

    H = first row with holding > 0.5 (stays held: release does not unlatch).
    L = first row of the closed-gripper command run that contains H. Row r's
    command runs in step r and obs row r is captured after that step, so obs row L
    is the first capture after the first closed command of the run was sent —
    the capture where the runtime ``HoldLatch`` latches. Anchor = object at row L.
    """
    held = np.flatnonzero(np.asarray(holding, dtype=np.float64) > 0.5)
    if held.size == 0:
        return None, None
    closed = np.asarray(gripper, dtype=np.float64) < 0.5
    h = int(held[0])
    if not closed[h]:
        raise ValueError(f"first held row {h} has an open gripper command")
    latch = h
    while latch > 0 and closed[latch - 1]:
        latch -= 1
    return latch, h


def episode_latch(episode: dict[str, Any]) -> dict[str, Any]:
    """L, H rows + hold anchor (object at L) + latched XY velocity (object at L)."""
    latch, hold = latch_hold_rows(episode["gripper"], episode.get("holding", np.zeros(len(episode["gripper"]))))
    if latch is None:
        return {"L": None, "H": None, "anchor": np.full(3, np.nan), "v_latch": np.full(2, np.nan)}
    return {
        "L": latch,
        "H": hold,
        "anchor": np.asarray(episode["object_pos"][latch], dtype=np.float64).reshape(3),
        "v_latch": np.asarray(episode["object_vel"][latch], dtype=np.float64).reshape(3)[:2],
    }


class HoldLatch:
    """Runtime two-event latch without the sim attach flag (§4.1 item 7).

    ``sent(t, grip_open)`` books every gripper command when it is sent;
    ``update(t, p, v, tcp)`` runs once per capture with the tracked object.
      L: first capture after a closed command was sent → anchor = tracked p,
         v_latch = tracked v XY (both frozen).
      H: the newest closed command was sent ≥ close time after the first one of
         the run (the pads were commanded shut for the whole close time before the
         latest step) and the tracked object is ≤ ``max_dist_m`` from the TCP.
         In sim this lands on the attach row i_h.
      Reopen before H (a miss) → unlatch: anchor and v̂ go back to live tracking.
      After H nothing unlatches.
    """

    def __init__(self, close_time_s: float, max_dist_m: float = HOLD_MAX_DIST_M) -> None:
        self.close_time_s = float(close_time_s)
        self.max_dist_m = float(max_dist_m)
        self.close_t0: float | None = None  # send time of the first closed command in this run
        self.last_closed_t: float | None = None  # send time of the newest closed command
        self.anchor: np.ndarray | None = None
        self.hold_H_anchor: np.ndarray | None = None
        self.v_latch: np.ndarray | None = None
        self.t_latch: float | None = None
        self.t_hold: float | None = None

    @property
    def latched(self) -> bool:
        return self.anchor is not None

    @property
    def held(self) -> bool:
        return self.t_hold is not None

    def sent(self, t: float, grip_open: float) -> None:
        if float(grip_open) >= 0.5:
            self.close_t0 = self.last_closed_t = None
            if not self.held:
                self.anchor = self.hold_H_anchor = self.v_latch = self.t_latch = None
            return
        if self.close_t0 is None:
            self.close_t0 = float(t)
        self.last_closed_t = float(t)

    def update(
        self,
        t: float,
        p_obj: np.ndarray | None,
        v_obj: np.ndarray | None,
        tcp: np.ndarray,
        finger_gap_m: float | None = None,
    ) -> bool:
        """``p_obj``/``v_obj`` = tracked object at ``t`` (None = no estimate: no event). Returns held."""
        if self.held or self.close_t0 is None:
            return self.held
        if self.anchor is None:
            if p_obj is None:
                return self.held
            p = np.asarray(p_obj, dtype=np.float64).reshape(3)
            self.anchor = p.copy()
            v = np.zeros(3) if v_obj is None else np.asarray(v_obj, dtype=np.float64).reshape(3)
            self.v_latch = v[:2].copy()
            self.t_latch = float(t)
        closed_long = self.last_closed_t - self.close_t0 >= self.close_time_s - 1e-9
        tcp_arr = np.asarray(tcp, dtype=np.float64).reshape(3)
        dt_l = max(float(t) - float(self.t_latch), 0.0) if self.t_latch is not None else 0.0
        seg_vec = np.r_[self.v_latch, 0.0] * dt_l if self.v_latch is not None else np.zeros(3)
        seg_len2 = float(np.dot(seg_vec, seg_vec))
        if seg_len2 > 1e-12:
            alpha = float(np.clip(np.dot(tcp_arr - self.anchor, seg_vec) / seg_len2, 0.0, 1.0))
            closest = self.anchor + alpha * seg_vec
        else:
            closest = self.anchor
        d_min = float(np.linalg.norm(closest - tcp_arr))
        if p_obj is not None:
            d_live = float(np.linalg.norm(np.asarray(p_obj, dtype=np.float64).reshape(3) - tcp_arr))
            if d_live < d_min:
                d_min = d_live
        dist_ok = d_min <= self.max_dist_m
        gap_ok = (
            True
            if (finger_gap_m is None or not np.isfinite(float(finger_gap_m)))
            else (0.010 < float(finger_gap_m) < 0.075)
        )
        if closed_long and dist_ok and gap_ok:
            self.t_hold = float(t)
            if p_obj is not None:
                self.hold_H_anchor = np.asarray(p_obj, dtype=np.float64).reshape(3).copy()
            elif self.anchor is not None:
                self.hold_H_anchor = self.anchor + seg_vec
        return self.held

    def cond(self) -> np.ndarray | None:
        """5-number pack while latched: (anchor, v_latch) before H, (anchor, 0) after. None = free."""
        if not self.latched:
            return None
        return np.r_[self.anchor, np.zeros(2) if self.held else self.v_latch]

    def ff_velocity(self, live: np.ndarray) -> np.ndarray:
        """Arm velocity feed-forward: live v̂ while free, latched v̂ until H, zero after H."""
        if self.held:
            return np.zeros(3)
        if self.latched:
            return np.r_[self.v_latch, 0.0]
        return np.asarray(live, dtype=np.float64).reshape(3)


def anchors_for_chunk(
    p: np.ndarray,
    v: np.ndarray,
    hold_anchor: np.ndarray,
    frames_to_latch: np.ndarray | float,
    ticks: np.ndarray,
    dt: float = DEFAULT_DT_S,
    *,
    coast_to_hold: bool = False,
    frames_to_hold: np.ndarray | float | None = None,
    hold_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Anchor ``a_k`` for label slots (§4.1 item 6). Broadcasts over leading dims.

    ``p, v`` = object position / velocity at capture frame j (..., 3);
    ``hold_anchor`` (..., 3) = object position at the latch frame L (NaN if never
    held); ``frames_to_latch`` (...) = L − j (HOLD_NEVER if never held);
    ``ticks`` (..., n) = s + k, so slot k lands at frame m = j + s + k.

      free at capture and m < L (ticks < frames_to_latch):
          a_k = p + v·ticks·dt in XY, a_k,z = p_z (vz is never coasted)
      otherwise (latched at capture, or the slot lands at/after L):
          a_k = hold_anchor

    Returns (..., n, 3). Label: ``d_k = u_m − a_k``.
    """
    p = np.asarray(p, dtype=np.float64)[..., None, :]
    v = np.asarray(v, dtype=np.float64)[..., None, :]
    frozen_src = hold_pos if (coast_to_hold and hold_pos is not None) else hold_anchor
    cutoff_src = frames_to_hold if (coast_to_hold and frames_to_hold is not None) else frames_to_latch
    hold = np.asarray(frozen_src, dtype=np.float64)[..., None, :]
    cutoff = np.asarray(cutoff_src, dtype=np.float64)[..., None]
    ticks = np.asarray(ticks, dtype=np.float64)
    lead = ticks * float(dt)
    xy = p[..., 0:2] + v[..., 0:2] * lead[..., None]
    free = np.concatenate([xy, np.broadcast_to(p[..., 2:3], xy.shape[:-1] + (1,))], axis=-1)
    return np.where((ticks < cutoff)[..., None], free, hold)


def cond_for_sample(
    p: np.ndarray,
    v: np.ndarray,
    hold_anchor: np.ndarray,
    latch_velocity: np.ndarray,
    frames_to_latch: np.ndarray | float,
    frames_to_hold: np.ndarray | float,
    shift: np.ndarray | int,
    dt: float = DEFAULT_DT_S,
) -> np.ndarray:
    """Clean 5-number pack ``[p̂x, p̂y, p̂z, v̂x, v̂y]`` at Δ = shift·dt (§4.1 item 5).

    capture < L (frames_to_latch > 0): p̂ = p + v·Δ (XY), p̂z = p_z, v̂ = v_xy.
    L ≤ capture < H: p̂ = hold_anchor, v̂ = latch_velocity (frozen at L).
    capture ≥ H (frames_to_hold ≤ 0): p̂ = hold_anchor, v̂ = 0.
    Broadcasts over leading dims; noise is added by the caller (inputs only).
    """
    p = np.asarray(p, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    hold = np.asarray(hold_anchor, dtype=np.float64)
    vl = np.asarray(latch_velocity, dtype=np.float64)
    lead_shape = p.shape[:-1]
    ftl = np.asarray(frames_to_latch, dtype=np.float64).reshape(lead_shape)
    fth = np.asarray(frames_to_hold, dtype=np.float64).reshape(lead_shape)
    lead = (np.asarray(shift, dtype=np.float64) * float(dt)).reshape(lead_shape)
    free = np.concatenate([p[..., 0:2] + v[..., 0:2] * lead[..., None], p[..., 2:3], v[..., 0:2]], -1)
    latched = np.concatenate([hold, np.where((fth > 0)[..., None], vl, 0.0)], -1)
    return np.where((ftl > 0)[..., None], free, latched)


def actions_to_forecast_rel(
    targets: np.ndarray,
    forecasts: np.ndarray,
) -> np.ndarray:
    """Absolute chunk (T, 8) → relative to object forecast (T, 8).

    Only XYZ becomes ``target − p̂``. Quat + gripper stay as-is.
    """
    targets = np.asarray(targets, dtype=np.float64)
    forecasts = np.asarray(forecasts, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != ACTION_DIM:
        raise ValueError(f"targets must be (T, {ACTION_DIM}), got {targets.shape}")
    if forecasts.shape != (targets.shape[0], 3):
        raise ValueError(
            f"forecasts must be (T, 3) matching targets T, got {forecasts.shape}"
        )
    out = targets.copy()
    out[:, 0:3] = targets[:, 0:3] - forecasts
    return out


def actions_from_forecast_rel(
    rel: np.ndarray,
    forecasts: np.ndarray,
) -> np.ndarray:
    """Inverse of ``actions_to_forecast_rel``: relative chunk → world hand targets."""
    rel = np.asarray(rel, dtype=np.float64)
    forecasts = np.asarray(forecasts, dtype=np.float64)
    if rel.ndim != 2 or rel.shape[1] != ACTION_DIM:
        raise ValueError(f"rel must be (T, {ACTION_DIM}), got {rel.shape}")
    if forecasts.shape != (rel.shape[0], 3):
        raise ValueError(
            f"forecasts must be (T, 3) matching rel T, got {forecasts.shape}"
        )
    out = rel.copy()
    out[:, 0:3] = rel[:, 0:3] + forecasts
    return out


def relabel_frame(
    episode: dict[str, Any],
    frame_i: int,
    *,
    delta_s: float,
    dt: float = DEFAULT_DT_S,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Relabel one raw-H5 demo frame for Δ (rounded to whole ticks s), §4.1 items 1, 3, 6.

    Alignment: frame j's label is H5 command row j+1, so slot k = row j+1+s+k.
    Returns ``delta_s`` (= s·dt), ``forecasts`` (the anchors a_k, (chunk, 3)),
    ``action_abs`` / ``action_rel`` (chunk, 8). Raises if not enough future rows.
    """
    T = len(episode["timestamp"])
    shift = int(round(float(delta_s) / float(dt)))
    start = int(frame_i) + 1 + shift
    if start + chunk > T:
        raise ValueError(f"need {chunk} actions from row {start}, episode length {T}")
    ev = episode_latch(episode)
    ftl = HOLD_NEVER if ev["L"] is None else ev["L"] - int(frame_i)
    anchors = anchors_for_chunk(
        episode["object_pos"][frame_i], episode["object_vel"][frame_i], ev["anchor"], ftl,
        shift + np.arange(chunk), dt,
    )
    pos = np.asarray(episode["action_pos"][start : start + chunk], dtype=np.float64)
    quat = np.asarray(episode["action_quat"][start : start + chunk], dtype=np.float64)
    grip = np.asarray(episode["gripper"][start : start + chunk], dtype=np.float64).reshape(chunk, 1)
    action_abs = np.concatenate([pos, quat, grip], axis=1)
    return {
        "delta_s": shift * float(dt),
        "forecasts": anchors,
        "action_abs": action_abs,
        "action_rel": actions_to_forecast_rel(action_abs, anchors),
        "frame_i": int(frame_i),
        "action_start": int(start),
    }


def relabel_frame_random_delta(
    episode: dict[str, Any],
    frame_i: int,
    rng: np.random.Generator,
    *,
    delta_min_s: float = 0.0,
    delta_max_s: float = 0.200,
    dt: float = DEFAULT_DT_S,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Same as ``relabel_frame`` but Δ drawn uniformly in [min, max]."""
    delta = float(rng.uniform(float(delta_min_s), float(delta_max_s)))
    return relabel_frame(episode, frame_i, delta_s=delta, dt=dt, chunk=chunk)
