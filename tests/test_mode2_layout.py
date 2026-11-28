"""Isaac-free checks for Mode 2 layout + language keys."""

from __future__ import annotations

import numpy as np

from policy.features import default_language, object_key
from sim.mode2_layout import CUBE_COLORS, HOUSEHOLD, MODE2_CATEGORIES, randomize


def test_mode2_layout_places_two_random():
    """Only n_on_table objects get poses; target is one of them."""
    half_heights = {c: 0.03 for c in MODE2_CATEGORIES}
    out = randomize(
        seed=41,
        xy_bounds=((0.35, 0.85), (-0.30, 0.30)),
        table_z=0.0,
        half_heights=half_heights,
        spawn_pad=0.03,
        container_xy=np.array([0.35, 0.42]),
        n_on_table=2,
        min_separation_m=0.12,
        container_clearance_m=0.15,
        max_tries=160,
    )
    assert len(out["on_table"]) == 2
    assert set(out["poses"]) == set(out["on_table"])
    assert out["target_color"] in out["on_table"]
    a, b = out["poses"].values()
    assert float(np.linalg.norm(a[:2] - b[:2])) >= 0.12 - 1e-9


def test_mode2_layout_must_include_forced_target():
    """--force-target stays on the table and is the grasp target."""
    out = randomize(
        seed=9,
        xy_bounds=((0.35, 0.85), (-0.30, 0.30)),
        table_z=0.0,
        half_heights=0.03,
        spawn_pad=0.03,
        container_xy=np.array([0.35, 0.42]),
        n_on_table=2,
        must_include="beer",
    )
    assert "beer" in out["on_table"]
    assert out["target_color"] == "beer"
    assert len(out["on_table"]) == 2


def test_mode2_layout_repeatable():
    """Same seed → same target and poses."""
    kw = dict(
        xy_bounds=((0.35, 0.85), (-0.30, 0.30)),
        table_z=0.0,
        half_heights=0.03,
        spawn_pad=0.03,
        container_xy=np.array([0.35, 0.42]),
        n_on_table=2,
        min_separation_m=0.12,
        max_tries=160,
    )
    a = randomize(seed=7, **kw)
    b = randomize(seed=7, **kw)
    assert a["target_color"] == b["target_color"]
    assert a["on_table"] == b["on_table"]
    for c in a["on_table"]:
        assert np.allclose(a["poses"][c], b["poses"][c])


def test_mode2_language_keys():
    """Household + cube stems map to the right templates."""
    assert object_key("beer") == "beer"
    assert object_key("bottle") == "bottle"
    assert object_key("cube_red") == "cube_red"
    assert object_key("Grasp the beer bottle and put it in the bowl.") == "beer"
    assert object_key("Grasp the red cube and put it in the bowl.") == "cube_red"
    text = default_language("beer", "box", seed=0)
    assert "beer" in text.lower()
    cube = default_language("cube_yellow", "bowl", seed=0)
    assert "yellow" in cube.lower()
    assert set(HOUSEHOLD) | set(CUBE_COLORS) == set(MODE2_CATEGORIES)
    assert "can" not in HOUSEHOLD and "cup" not in HOUSEHOLD
