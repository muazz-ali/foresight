"""Isaac-free: convert pairs obs row j with command row j+1, drops non-B1 demos, writes latch/hold columns."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from policy import convert_h5
from policy.features import HOLD_NEVER
from sim.state_machine import STAGE_APPROACH, STAGE_CLOSE, STAGE_LIFT, STAGE_OPEN

T = 60
I_H = 12  # first held row


def _write_episode(
    path, *, slip: bool = False, held: bool = True, close_from: int | None = None, speed: float | None = 0.1
) -> None:
    """Approach 0-9, close 10-14, lift 15-54 (> 1 s), open 55-59; ends low near the container."""
    stage = np.full(T, STAGE_APPROACH)
    stage[10:15], stage[15:55], stage[55:] = STAGE_CLOSE, STAGE_LIFT, STAGE_OPEN
    obj = np.tile([0.5, 0.0, 0.025], (T, 1))
    z = np.r_[np.full(15, 0.025), np.linspace(0.025, 0.12, 25), np.full(15, 0.12), np.linspace(0.12, 0.05, 5)]
    obj[:, 2] = z
    obj[15:, 0] += np.linspace(0.0, 0.1, T - 15)  # carry toward the container
    ee = obj + [0.0, 0.0, 0.002]
    if slip:
        ee[15:, 2] += np.linspace(0.0, 0.05, T - 15)  # hand climbs away from the object
    rows = np.arange(T, dtype=np.float64)
    with h5py.File(path, "w") as f:
        f["stage"] = stage
        f["object_pos"] = obj
        f["object_vel"] = np.tile(rows[:, None], (1, 3)) * 0.01  # row id encoded in the velocity
        f["ee_pos"] = ee
        f["ee_quat"] = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
        f["action_pos"] = np.stack([rows, rows + 0.5, rows + 0.25], axis=1)  # row id encoded in the command
        f["action_quat"] = np.tile([0.0, 1.0, 0.0, 0.0], (T, 1))
        # Alternates so a one-row shift is visible; ``close_from``: open, then closed from that row.
        f["gripper"] = (rows % 2).astype(np.float64) if close_from is None else (rows < close_from).astype(np.float64)
        f["holding"] = ((rows >= I_H) if held else np.zeros(T)).astype(np.float64)
        f["container_pos"] = np.tile([0.6, 0.0, 0.03], (T, 1))
        f["conditioning"] = np.tile(rows[:, None], (1, 5))
        f["oracle_state"] = np.tile(rows[:, None], (1, 14))
        f["point_box"] = np.tile(rows[:, None], (1, 4))
        f["timestamp"] = (rows + 1) / 30.0
        f["static_cam_rgb"] = np.zeros((T, 4, 4, 3), np.uint8)
        f["wrist_cam_rgb"] = np.zeros((T, 4, 4, 3), np.uint8)
    meta = {"success": True, "table_z": 0.0, "language": "pick"}
    if speed is not None:
        meta["speed_m_s"] = speed
    path.with_suffix(".json").write_text(json.dumps(meta))


class _FakeDataset:
    """Records add_frame calls instead of encoding video."""

    last = None

    def __init__(self):
        self.episodes, self.frames = [], []
        self.meta = type("M", (), {"total_episodes": 0, "total_frames": 0})()

    @classmethod
    def create(cls, **_kw):
        cls.last = cls()
        return cls.last

    def add_frame(self, frame, task):
        self.frames.append(frame)

    def save_episode(self):
        self.episodes.append(self.frames)
        self.frames = []


@pytest.fixture
def fake_lerobot(monkeypatch):
    import lerobot.datasets.lerobot_dataset as lds

    monkeypatch.setattr(lds, "LeRobotDataset", _FakeDataset)
    return _FakeDataset


def test_b1_filter_drops_slipping_success(tmp_path):
    _write_episode(tmp_path / "good.h5")
    _write_episode(tmp_path / "slip.h5", slip=True)
    kept = [p.name for p, _ in convert_h5.list_success_episodes(tmp_path)]
    assert kept == ["good.h5"]
    kept_all = [p.name for p, _ in convert_h5.list_success_episodes(tmp_path, b1_filter=False)]
    assert kept_all == ["good.h5", "slip.h5"]


def test_max_speed_keeps_seen_speeds_only(tmp_path):
    """GATES §3: train on v <= 0.2 m/s; 0.3 (unseen) and unknown speed are dropped."""
    for name, v in (("a", 0.0), ("b", 0.2), ("c", 0.3), ("d", None)):
        _write_episode(tmp_path / f"{name}.h5", speed=v)
    kept = [p.stem for p, _ in convert_h5.list_success_episodes(tmp_path, b1_filter=False)]
    assert kept == ["a", "b"]
    no_cap = convert_h5.list_success_episodes(tmp_path, b1_filter=False, max_speed=None)
    assert [p.stem for p, _ in no_cap] == ["a", "b", "c", "d"]


def test_frames_pair_obs_j_with_command_j_plus_1(tmp_path, fake_lerobot):
    _write_episode(tmp_path / "a.h5")
    _write_episode(tmp_path / "b.h5", held=False)
    pairs = convert_h5.list_success_episodes(tmp_path, b1_filter=False)
    convert_h5.convert_episodes(pairs, repo_id="t/t", root=tmp_path / "out")
    held_ep, never_ep = fake_lerobot.last.episodes
    assert len(held_ep) == len(never_ep) == T - 1  # last row has no label
    for j, fr in enumerate(held_ep):
        np.testing.assert_allclose(fr["action"][:3], [j + 1, j + 1.5, j + 1.25])
        assert fr["action"][7] == float((j + 1) % 2)
        assert fr["observation.state"][7] == float(j % 2)  # proprio gripper = gripper[j] ≠ label
        assert fr["observation.conditioning"][0] == j  # side data stays on obs row j
        assert fr["observation.oracle_state"][0] == j
        assert fr["observation.pointing"][0] == j
        assert fr["observation.frames_to_hold"][0] == I_H - j
        assert fr["observation.frames_to_latch"][0] == I_H - j  # closed run = row 12 alone (alternating)
    with h5py.File(tmp_path / "a.h5", "r") as f:
        anchor = f["object_pos"][I_H]
    np.testing.assert_allclose(held_ep[3]["observation.latch_velocity"], [0.12, 0.12], rtol=1e-6)
    np.testing.assert_allclose(held_ep[0]["observation.hold_anchor"], anchor, rtol=1e-6)
    np.testing.assert_allclose(held_ep[-1]["observation.hold_anchor"], anchor, rtol=1e-6)
    assert all(np.isnan(fr["observation.hold_anchor"]).all() for fr in never_ep)
    assert all(fr["observation.frames_to_hold"][0] == HOLD_NEVER for fr in never_ep)
    assert all(fr["observation.frames_to_latch"][0] == HOLD_NEVER for fr in never_ep)
    assert all(np.isnan(fr["observation.latch_velocity"]).all() for fr in never_ep)


def test_latch_columns_start_at_the_closed_run(tmp_path, fake_lerobot):
    """L = first row of the closed-gripper run that leads to the hold (§4.1 item 3)."""
    _write_episode(tmp_path / "a.h5", close_from=I_H - 6)
    convert_h5.convert_episodes(convert_h5.list_success_episodes(tmp_path, b1_filter=False),
                                repo_id="t/t", root=tmp_path / "out")
    (frames,) = fake_lerobot.last.episodes
    with h5py.File(tmp_path / "a.h5", "r") as f:
        anchor, v = f["object_pos"][I_H - 6], f["object_vel"][I_H - 6, :2]
    for j, fr in enumerate(frames):
        assert fr["observation.frames_to_latch"][0] == I_H - 6 - j
        assert fr["observation.frames_to_hold"][0] == I_H - j
        np.testing.assert_allclose(fr["observation.hold_anchor"], anchor, rtol=1e-6)
        np.testing.assert_allclose(fr["observation.latch_velocity"], v, rtol=1e-6)
