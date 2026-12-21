"""PolicyDataset claim path = DESIGN_V3 §4.1 items 3–8 (shift, cond, latch/hold anchors, Δ_est, padding)."""

import numpy as np
import pytest
import torch

from policy.features import HOLD_NEVER, STATE_DIM
from policy.relabel import latch_hold_rows, relabel_frame
from policy.transforms import AugConfig, PolicyDataset, expand_state_stats, frame_stats

DT = 1.0 / 30.0
CHUNK = 25
P = np.array([0.55, -0.04, 0.03])  # object centre at capture (oracle)
V = np.array([0.20, 0.10, 0.0])
PZ_LOGGED = 0.0123  # expert's grasp latch in the logged pack: must NOT reach the model
HOLD = np.array([0.60, 0.01, 0.05])  # anchor = object at the latch L
V_LATCH = np.array([0.18, 0.12])  # object XY velocity at L
ORACLE = np.concatenate([P, V, np.zeros(6), [0.0], [1.0]])
EXTRA = 6  # round(0.2 / dt)
# Distinct target per step so the slice start is readable from the labels.
ACT = np.array([[0.40 + 0.001 * i, 0.02, 0.05, 0, 1, 0, 0, 1] for i in range(CHUNK + EXTRA)])
# Measured hand at capture (shift=0 keeps this; must differ from ACT[0]).
MEASURED = np.array([0.48, 0.05, 0.10, 0, 1, 0, 0, 1], dtype=np.float64)
N_PAD = 4  # last action slots past the episode end


class _Base:
    def __init__(self, frames_to_latch=HOLD_NEVER, frames_to_hold=HOLD_NEVER, hold=HOLD):
        self.ftl, self.fth, self.hold = frames_to_latch, frames_to_hold, hold

    def __len__(self):
        return 1000

    def __getitem__(self, i):
        pad = torch.zeros(CHUNK + EXTRA, dtype=torch.bool)
        pad[-N_PAD:] = True
        return {
            "observation.state": torch.tensor(MEASURED, dtype=torch.float32)[None],
            "action": torch.tensor(ACT, dtype=torch.float32),
            "action_is_pad": pad,
            "observation.oracle_state": torch.tensor(ORACLE, dtype=torch.float32)[None],
            "observation.conditioning": torch.tensor([0, 0, PZ_LOGGED, 0, 0], dtype=torch.float32),
            "observation.hold_anchor": torch.tensor(self.hold, dtype=torch.float32)[None],
            "observation.latch_velocity": torch.tensor(V_LATCH, dtype=torch.float32)[None],
            "observation.frames_to_latch": torch.tensor([[self.ftl]], dtype=torch.float32),
            "observation.frames_to_hold": torch.tensor([[self.fth]], dtype=torch.float32),
        }


def _ds(action_frame="forecast", noise=0.0, **base_kw):
    cfg = AugConfig(
        pos_noise_std=noise, vel_noise_std=noise, ee_noise_std=0.0,
        delta_min=0.0, delta_max=0.2, label_shift=True, chunk_size=CHUNK, dt=DT,
        action_frame=action_frame,
    )
    assert cfg.extra_action_steps() == EXTRA
    return PolicyDataset(_Base(**base_kw), aug=cfg, apply_aug=True)


def _shift(st):
    s = float(st[-1]) / DT  # Δ_est = s·dt, last state slot
    assert abs(s - round(s)) < 1e-4
    return int(round(s))


def test_defaults_are_claim_path():
    cfg = AugConfig()
    assert cfg.label_shift and cfg.action_frame == "forecast"
    assert (cfg.delta_min, cfg.delta_max) == (0.0, 0.2)  # not the sim yaml 0.25
    assert cfg.shift_steps_range() == (0, 6)


def test_one_shift_builds_cond_delta_est_proprio_and_slice():
    ds, shifts = _ds("abs"), set()
    for i in range(300):
        it = ds[i]
        st = it["observation.state"].numpy().reshape(-1).astype(np.float64)
        assert st.shape == (STATE_DIM,)
        s = _shift(st)
        shifts.add(s)
        # Cond: p̂ = p + v·Δ in XY, p̂z = object centre (not the logged latch), v̂ = v.
        np.testing.assert_allclose(st[8:13], [*(P[:2] + V[:2] * s * DT), P[2], *V[:2]], atol=1e-6)
        np.testing.assert_allclose(it["action"].numpy(), ACT[s: s + CHUNK], atol=1e-6)
        # Proprio = last command before t+Δ (s−1); s=0 → measured at t_c; never = label[0].
        np.testing.assert_allclose(st[:8], MEASURED if s == 0 else ACT[s - 1], atol=1e-6)
        assert not np.allclose(st[:8], it["action"].numpy()[0], atol=1e-6)
    assert shifts == set(range(EXTRA + 1))


def test_free_anchors_coast_with_centre_z():
    ds = _ds()
    for i in range(100):
        it = ds[i]
        s = _shift(it["observation.state"].reshape(-1))
        lead = (s + np.arange(CHUNK))[:, None] * DT
        a = np.concatenate([P[:2] + V[:2] * lead, np.full((CHUNK, 1), P[2])], axis=1)
        d = it["action"].numpy().astype(np.float64)
        np.testing.assert_allclose(d[:, :3] + a, ACT[s: s + CHUNK, :3], atol=1e-5)
        np.testing.assert_allclose(d[:, 3:], ACT[s: s + CHUNK, 3:], atol=1e-6)


def test_slots_from_latch_on_use_hold_anchor():
    ftl, fth = 3, 9  # gripper starts closing 3 frames after capture, hold confirmed at 9
    ds = _ds(frames_to_latch=ftl, frames_to_hold=fth)
    for i in range(100):
        it = ds[i]
        st = it["observation.state"].numpy().reshape(-1).astype(np.float64)
        s = _shift(st)
        # Free at capture → cond still coasts (runtime cannot know the latch is coming).
        np.testing.assert_allclose(st[8:13], [*(P[:2] + V[:2] * s * DT), P[2], *V[:2]], atol=1e-6)
        d = it["action"].numpy().astype(np.float64)
        u = ACT[s: s + CHUNK, :3]
        for k in range(CHUNK):
            a = np.array([*(P[:2] + V[:2] * (s + k) * DT), P[2]]) if s + k < ftl else HOLD
            np.testing.assert_allclose(d[k, :3], u[k] - a, atol=1e-5)


def test_between_latch_and_hold_cond_keeps_latched_velocity():
    ds = _ds(frames_to_latch=-2, frames_to_hold=4)  # L ≤ capture < H
    for i in range(50):
        it = ds[i]
        st = it["observation.state"].numpy().reshape(-1).astype(np.float64)
        s = _shift(st)
        np.testing.assert_allclose(st[8:13], [*HOLD, *V_LATCH], atol=1e-6)  # (anchor, v̂ frozen at L)
        np.testing.assert_allclose(it["action"].numpy()[:, :3], ACT[s: s + CHUNK, :3] - HOLD, atol=1e-5)


def test_held_at_capture_cond_is_anchor_zero_velocity_even_with_noise():
    ds = _ds(frames_to_latch=-11, frames_to_hold=-5, noise=0.01)
    for i in range(50):
        it = ds[i]
        st = it["observation.state"].numpy().reshape(-1).astype(np.float64)
        s = _shift(st)
        assert np.abs(st[8:11] - HOLD).max() < 0.06  # anchor + position noise
        np.testing.assert_array_equal(st[11:13], 0.0)  # runtime v̂ = 0 exactly after H
        np.testing.assert_allclose(it["action"].numpy()[:, :3], ACT[s: s + CHUNK, :3] - HOLD, atol=1e-5)


def test_latch_is_the_closed_run_that_leads_to_the_hold():
    grip = np.ones(40)
    grip[5:8] = 0.0  # aborted first close
    grip[20:] = 0.0  # second close → hold at 26
    holding = (np.arange(40) >= 26).astype(float)
    assert latch_hold_rows(grip, holding) == (20, 26)
    assert latch_hold_rows(grip, np.zeros(40)) == (None, None)
    with pytest.raises(ValueError):
        latch_hold_rows(np.ones(40), holding)  # held with an open command: corrupt log


def test_actions_id_pad_follows_the_shifted_slice():
    ds = _ds()
    for i in range(50):
        it = ds[i]
        s = _shift(it["observation.state"].reshape(-1))
        pad = it["actions_id_pad"]
        assert pad.dtype == torch.bool and pad.shape == (CHUNK,)
        want = np.zeros(CHUNK + EXTRA, dtype=bool)
        want[-N_PAD:] = True
        np.testing.assert_array_equal(pad.numpy(), want[s: s + CHUNK])
    assert "observation.hold_anchor" not in it and "observation.frames_to_hold" not in it


def test_missing_hold_columns_raise():
    class _Old(_Base):
        def __getitem__(self, i):
            it = super().__getitem__(i)
            it.pop("observation.frames_to_latch")
            return it

    cfg = AugConfig(label_shift=True, chunk_size=CHUNK, dt=DT)
    with pytest.raises(KeyError):
        PolicyDataset(_Old(), aug=cfg)[0]
    with pytest.raises(ValueError):
        PolicyDataset(_Base(), aug=AugConfig(label_shift=False, action_frame="forecast"))


def _raw_episode(T=60, i_h=30, n_close=6):
    """Raw-H5-like episode: CV object until the latch L = i_h − n_close, then the closing
    fingers pop it (not CV) and from i_h it rides the hand (lifts).

    Like sim/collect.py, command row r is planned from obs row r−1: the expert aims
    5 cm above the object while free and 5 cm above the latch anchor from L on.
    """
    L = i_h - n_close
    t = np.arange(T) * DT
    obj = P + V * t[:, None]
    obj[L + 1:] = obj[L] + np.array([0.004, 0.001, 0.002]) * np.arange(1, T - L)[:, None]
    seen = obj[np.maximum(np.arange(T) - 1, 0)].copy()
    seen[np.arange(T) - 1 >= L] = obj[L]
    act = np.concatenate([seen + [0.0, 0.0, 0.05], np.tile([0, 1, 0, 0], (T, 1)), np.ones((T, 1))], 1)
    act[L:, 7] = 0.0  # closed-gripper run starts at command row L
    return {
        "timestamp": t, "object_pos": obj, "object_vel": np.tile(V, (T, 1)),
        "action_pos": act[:, :3], "action_quat": act[:, 3:7], "gripper": act[:, 7],
        "holding": (np.arange(T) >= i_h).astype(float), "ee_pos": act[:, :3],
    }


def test_dataset_matches_raw_relabel_after_alignment():
    """Convert alignment (label of frame j = H5 row j+1) + PolicyDataset == relabel_frame."""
    ep, j, i_h = _raw_episode(), 18, 30
    L = i_h - 6
    n_load = CHUNK + EXTRA

    class _Conv:
        def __len__(self):
            return 1

        def __getitem__(self, _):
            rows = np.minimum(np.arange(j + 1, j + 1 + n_load), len(ep["timestamp"]) - 1)
            act = np.concatenate([ep["action_pos"][rows], ep["action_quat"][rows], ep["gripper"][rows, None]], 1)
            orc = np.concatenate([ep["object_pos"][j], ep["object_vel"][j], np.zeros(6), [0.0, 1.0]])
            return {
                "observation.state": torch.zeros(1, 8),
                "action": torch.tensor(act, dtype=torch.float32),
                "observation.oracle_state": torch.tensor(orc, dtype=torch.float32)[None],
                "observation.hold_anchor": torch.tensor(ep["object_pos"][L], dtype=torch.float32)[None],
                "observation.latch_velocity": torch.tensor(ep["object_vel"][L, :2], dtype=torch.float32)[None],
                "observation.frames_to_latch": torch.tensor([[L - j]], dtype=torch.float32),
                "observation.frames_to_hold": torch.tensor([[i_h - j]], dtype=torch.float32),
            }

    cfg = AugConfig(pos_noise_std=0, vel_noise_std=0, ee_noise_std=0, chunk_size=CHUNK, dt=DT)
    ds = PolicyDataset(_Conv(), aug=cfg)
    seen = set()
    for seed in range(40):
        ds.aug.seed = seed
        it = ds[0]
        s = _shift(it["observation.state"].reshape(-1))
        seen.add(s)
        ref = relabel_frame(ep, j, delta_s=s * DT, dt=DT, chunk=CHUNK)
        np.testing.assert_allclose(it["action"].numpy(), ref["action_rel"], atol=1e-5)
        # This expert rides p + 5 cm, so the clean label is exactly (0, 0, 0.05) on every slot.
        np.testing.assert_allclose(ref["action_rel"][:, :3], np.tile([0, 0, 0.05], (CHUNK, 1)), atol=1e-9)
    assert len(seen) > 3


def _write_parquet(root, ep, ep_idx=0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    T = len(ep["timestamp"]) - 1  # aligned frames
    L, i_h = latch_hold_rows(ep["gripper"], ep["holding"])
    act = np.concatenate([ep["action_pos"], ep["action_quat"], ep["gripper"][:, None]], 1)
    cols = {
        "observation.state": act[:T],
        "action": act[1: T + 1],
        "observation.conditioning": np.tile([0, 0, PZ_LOGGED, 0, 0], (T, 1)),
        "observation.oracle_state": np.concatenate(
            [ep["object_pos"][:T], ep["object_vel"][:T], np.zeros((T, 6)), np.tile([0, 1], (T, 1))], 1),
        "observation.hold_anchor": np.tile(ep["object_pos"][L], (T, 1)),
        "observation.latch_velocity": np.tile(ep["object_vel"][L, :2], (T, 1)),
        "observation.frames_to_latch": (L - np.arange(T))[:, None].astype(float),
        "observation.frames_to_hold": (i_h - np.arange(T))[:, None].astype(float),
    }
    d = root / "data" / "chunk-000"
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: list(v.astype(np.float32)) for k, v in cols.items()}),
                   d / f"episode_{ep_idx:06d}.parquet")


def test_frame_stats_use_the_same_anchor_rule(tmp_path):
    _write_parquet(tmp_path, _raw_episode())
    cfg = AugConfig(chunk_size=CHUNK, dt=DT)
    ones8 = {k: np.ones(8, np.float32) for k in ("min", "max", "mean", "std")}
    stats = expand_state_stats({"observation.state": ones8, "action": dict(ones8)}, cfg)
    st = stats["observation.state"]
    assert st["mean"].shape == (STATE_DIM,)
    np.testing.assert_allclose([st["min"][-1], st["max"][-1], st["mean"][-1], st["std"][-1]],
                               [0.0, 0.2, 0.1, 2 * DT], atol=1e-6)  # s ∈ {0..6}: std = 2 ticks
    out = frame_stats(stats, tmp_path, aug=cfg, episodes=[0], n_samples=5000)
    # Same rule as the labels → every forecast-relative target is (0, 0, 0.05).
    np.testing.assert_allclose(out["action"]["mean"][:3], [0, 0, 0.05], atol=1e-5)
    assert out["action"]["std"][:3].max() < 1e-5
    # Cond p̂z = object centre (0.03 ... lifted), never the logged latch 0.0123.
    assert out["observation.state"]["min"][10] >= P[2] - 1e-6
    assert out["observation.state"]["std"][11:13].min() > 0  # v̂ = 0 after H, 0.2/0.1 before


def test_frame_stats_ignore_val_episodes(tmp_path):
    """Every stat SmolVLA normalizes (state + action MEAN_STD) comes from the train list only."""
    _write_parquet(tmp_path, _raw_episode(), ep_idx=0)
    far = _raw_episode()
    for key in ("object_pos", "action_pos", "ee_pos"):
        far[key] = far[key] + [3.0, -2.0, 1.0]  # a "val house" with very different numbers
    _write_parquet(tmp_path, far, ep_idx=1)
    cfg = AugConfig(chunk_size=CHUNK, dt=DT)
    junk = {k: np.full(8, 99.0, np.float32) for k in ("min", "max", "mean", "std")}  # all-episode meta
    stats = expand_state_stats({"observation.state": junk, "action": dict(junk)}, cfg)
    train_only = frame_stats(stats, tmp_path, aug=cfg, episodes=[0], n_samples=5000)
    alone = _raw_episode()
    for key in ("observation.state", "action"):
        for kk in ("mean", "std"):
            assert not np.any(train_only[key][kk] == 99.0), (key, kk)  # nothing left from meta stats
    # Proprio stats = exactly the train episode's frames; the val episode moved nothing.
    np.testing.assert_allclose(train_only["observation.state"]["mean"][:3], alone["action_pos"][:59].mean(0), atol=1e-5)
    np.testing.assert_allclose(train_only["action"]["mean"][3:], np.r_[0, 1, 0, 0, alone["gripper"][1:].mean()], atol=1e-5)
    both = frame_stats(stats, tmp_path, aug=cfg, episodes=[0, 1], n_samples=5000)
    assert abs(both["observation.state"]["mean"][0] - train_only["observation.state"]["mean"][0]) > 1.0
    assert abs(both["observation.state"]["mean"][8] - train_only["observation.state"]["mean"][8]) > 1.0
    with pytest.raises(FileNotFoundError):
        frame_stats(stats, tmp_path, aug=cfg, episodes=[0, 2])


def test_anchor_at_leads_newest_state_and_latches_z():
    from interfaces.forecast import anchor_at
    from interfaces.state import ObjectState

    st = ObjectState(P, V, np.zeros(6), 1.0, True)
    np.testing.assert_allclose(anchor_at(st, 1.2), P + V * 0.2)
    np.testing.assert_allclose(anchor_at(st, 0.9), P)  # never leads backwards
    assert anchor_at(st, 1.2, p_hat_z=PZ_LOGGED)[2] == PZ_LOGGED


def test_velocity_ff_is_object_xy_until_held():
    from interfaces.forecast import object_velocity_ff
    from interfaces.state import ObjectState

    st = ObjectState(P, np.array([0.2, 0.1, -0.3]), np.zeros(6), 1.0, True)
    np.testing.assert_allclose(object_velocity_ff(st, holding=False), [0.2, 0.1, 0.0])
    np.testing.assert_allclose(object_velocity_ff(st, holding=True), 0.0)
    np.testing.assert_allclose(object_velocity_ff(None, holding=False), 0.0)
    bad = ObjectState(P, V, np.zeros(6), 1.0, False)
    np.testing.assert_allclose(object_velocity_ff(bad, holding=False), 0.0)


def test_hand_xy_input_off_zeroes_only_hand_xy():
    """--no-hand-xy-input: the model reads hand X, Y = 0 (no 'repeat my last command' shortcut);
    hand Z, quat, gripper, cond, Δ_est and the labels are unchanged for the same draw."""
    from policy.transforms import hand_to_model

    on, off = _ds(), _ds()
    off.aug.hand_xy_input = False
    for seed in range(10):
        on.aug.seed = off.aug.seed = seed
        a, b = on[0], off[0]
        sa, sb = a["observation.state"].reshape(-1), b["observation.state"].reshape(-1)
        assert torch.all(sb[0:2] == 0) and torch.all(sa[0:2] != 0)
        torch.testing.assert_close(sb[2:], sa[2:])
        torch.testing.assert_close(b["action"], a["action"])
        torch.testing.assert_close(hand_to_model(a["observation.state"], False), b["observation.state"])
    x = torch.ones(2, 3, STATE_DIM)
    assert hand_to_model(x, True) is x  # default: untouched (old checkpoints)
    y = hand_to_model(x, False)
    assert torch.all(y[..., 0:2] == 0) and torch.all(y[..., 2:] == 1) and torch.all(x == 1)


def test_hand_xy_input_grasped_zeroes_only_while_open():
    """"grasped": hand X, Y zeroed where the gripper slot says open (1), kept where closed (0)."""
    from policy.transforms import hand_to_model

    x = torch.ones(4, STATE_DIM)
    x[:, 7] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    y = hand_to_model(x, "grasped")
    assert torch.all(y[[0, 2], 0:2] == 0) and torch.all(y[[1, 3], 0:2] == 1)
    torch.testing.assert_close(y[:, 2:], x[:, 2:])
    assert torch.all(x == x.clone()) and x[0, 0] == 1  # input untouched
    torch.testing.assert_close(hand_to_model(x, "none"), hand_to_model(x, False))
    assert hand_to_model(x, "all") is x
    with pytest.raises(ValueError):
        hand_to_model(x, "sometimes")


def test_hand_xy_input_free_zeroes_only_before_the_latch():
    """"free": hand X, Y zeroed while the object is free at capture (frames_to_latch > 0, the cond
    rule), kept once latched/held (carry, place); the rest of the state and the labels unchanged."""
    from policy.transforms import hand_to_model

    for ftl, hidden in ((HOLD_NEVER, True), (5.0, True), (0.0, False), (-3.0, False)):
        on, fr = _ds(frames_to_latch=ftl), _ds(frames_to_latch=ftl)
        fr.aug.hand_xy_input = "free"
        for seed in range(5):
            on.aug.seed = fr.aug.seed = seed
            a, b = on[0], fr[0]
            sa, sb = a["observation.state"].reshape(-1), b["observation.state"].reshape(-1)
            if hidden:
                assert torch.all(sb[0:2] == 0) and torch.all(sa[0:2] != 0)
            else:
                torch.testing.assert_close(sb, sa)
            torch.testing.assert_close(sb[2:], sa[2:])
            torch.testing.assert_close(b["action"], a["action"])
    x = torch.ones(3, 2, STATE_DIM)
    y = hand_to_model(x, "free", torch.tensor([True, False, True]))  # one flag per batch row
    assert torch.all(y[[0, 2], :, 0:2] == 0) and torch.all(y[1] == 1) and torch.all(y[..., 2:] == 1)
    assert torch.all(hand_to_model(x, "free", False) == x)
    with pytest.raises(ValueError):
        hand_to_model(x, "free")  # flag missing
