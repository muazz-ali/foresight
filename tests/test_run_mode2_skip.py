"""Mode 2 launcher: a seed with no catchable layout is skipped, not scored (smoke 2026-12-13)."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import sim.collect
from sim.mode2_layout import NoClearPath
from sim.state_machine import PickPlaceStateMachine
from interfaces.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_run_mode2():
    spec = importlib.util.spec_from_file_location("run_mode2", ROOT / "scripts" / "run_mode2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_clear_path_is_skipped_not_failed(tmp_path, monkeypatch):
    cfg = load_yaml(ROOT / "sim" / "mode2_cfg.yaml")
    sm = PickPlaceStateMachine(cfg, dt=float(cfg["sim"]["dt"]))

    def fake_run_episode(scene, sm, *, seed, speed, **kw):
        if speed >= 0.3:
            raise NoClearPath("no clear path")
        raise RuntimeError("some real crash")  # still scored as a failure

    monkeypatch.setattr(sim.collect, "run_episode", fake_run_episode)
    args = types.SimpleNamespace(
        output_dir=str(tmp_path), n_simulations=4, seed=100, speeds=[0.0, 0.3],
        save_images=False, debug=False, delta=None, save=False,
    )
    summary = _load_run_mode2().run(args, scene=types.SimpleNamespace(cfg={}), sm=sm)

    assert summary["attempts"] == 2 and summary["skipped"] == 2 and summary["successes"] == 0
    assert summary["by_speed"]["0.30"] == {"attempts": 0, "successes": 0, "skipped": 2}
    assert summary["by_speed"]["0.00"]["attempts"] == 2
    metrics = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in metrics] == [100, 102]  # exp_report counts every line
    skipped = [json.loads(x) for x in (tmp_path / "skipped.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in skipped] == [101, 103]
