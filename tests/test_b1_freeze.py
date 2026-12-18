"""Lock freeze must reload outside the repo's sim/ folder (split cfg uses includes)."""

from pathlib import Path

from eval.run_b1_grid import DEFAULT_CFG, freeze_config
from interfaces.config import load_yaml


def test_frozen_snapshot_loads_and_matches_live(tmp_path: Path):
    freeze_config(tmp_path, Path(DEFAULT_CFG))
    snap = load_yaml(tmp_path / "phase0_cfg_snapshot.yaml")
    assert "include" not in (tmp_path / "phase0_cfg_snapshot.yaml").read_text().split("\n", 1)[0]
    assert snap == load_yaml(DEFAULT_CFG)
