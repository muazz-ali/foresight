"""Isaac-free checks for Mode 2 layout + language keys."""

from __future__ import annotations

import numpy as np

from policy.features import default_language, object_key
from sim.mode2_layout import (
    CUBE_COLORS,
    HOUSEHOLD,
    LOW_FRUIT,
    MODE2_CATEGORIES,
    family,
    pick_heading,
    randomize,
)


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
        must_include="lemon",
    )
    assert "lemon" in out["on_table"]
    assert out["target_color"] == "lemon"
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
    assert "beer" not in MODE2_CATEGORIES and "bottle" not in MODE2_CATEGORIES
    assert set(LOW_FRUIT) == {"egg", "kiwi", "lemon", "lime", "onion"}


BOUNDS = ((0.35, 0.85), (-0.30, 0.30))


def test_look_alike_distractors_share_the_target_family():
    for seed in range(40):
        out = randomize(seed=seed, xy_bounds=BOUNDS, table_z=0.0, half_heights=0.03,
                        spawn_pad=0.03, container_xy=None, n_on_table=3, look_alike=True,
                        min_separation_m=0.10)
        fam = family(out["target_color"])
        assert all(family(c) == fam for c in out["on_table"])
        assert out["target_color"] == out["on_table"][0]


def test_pick_heading_keeps_path_on_table_and_clear_of_distractors():
    rng = np.random.default_rng(0)
    start = np.array([0.60, 0.0])
    obs = [np.array([0.60, 0.15])]
    for _ in range(50):
        u = pick_heading(rng, start_xy=start, speed=0.2, horizon_s=1.0, xy_bounds=BOUNDS,
                         obstacles_xy=obs, clearance_m=0.10)
        assert u is not None and abs(np.linalg.norm(u) - 1.0) < 1e-9
        path = start + u * 0.2 * np.linspace(0, 1.0, 50)[:, None]
        assert np.all(path[:, 0] >= 0.38 - 1e-9) and np.all(path[:, 0] <= 0.82 + 1e-9)
        assert np.all(path[:, 1] >= -0.27 - 1e-9) and np.all(path[:, 1] <= 0.27 + 1e-9)
        assert np.min(np.linalg.norm(path - obs[0], axis=1)) >= 0.10 - 1e-3


def test_pick_heading_zero_speed_and_impossible_path():
    rng = np.random.default_rng(1)
    assert np.all(pick_heading(rng, start_xy=[0.6, 0.0], speed=0.0, horizon_s=1.0,
                               xy_bounds=BOUNDS) == 0.0)
    # 30 cm/s for 3 s = 90 cm: longer than the 44 x 54 cm usable band in any direction.
    assert pick_heading(rng, start_xy=[0.6, 0.0], speed=0.3, horizon_s=3.0,
                        xy_bounds=BOUNDS) is None


def test_pick_heading_reach_window():
    """Smoke 2026-12-13: target must be inside the catch box from entry_s to the horizon."""
    band = ((0.40, 1.30), (-0.14, 0.14))  # long table: play band runs to the rim
    reach = ((0.40, 0.75), (-0.14, 0.14))
    kw = dict(horizon_s=1.5, xy_bounds=band, edge_pad_m=0.03, reach_bounds=reach, reach_from_s=0.5)
    rng = np.random.default_rng(0)
    # Static beyond reach → redraw; static inside → zeros.
    assert pick_heading(rng, start_xy=[1.0, 0.0], speed=0.0, **kw) is None
    assert np.all(pick_heading(rng, start_xy=[0.6, 0.0], speed=0.0, **kw) == 0.0)
    # 0.3 m/s from 0.88 m: only coming in fits; every τ in [0.5, 1.5] s is inside reach.
    for _ in range(20):
        u = pick_heading(rng, start_xy=[0.88, 0.0], speed=0.3, **kw)
        assert u is not None and u[0] < 0
        late = np.array([0.88, 0.0]) + u * 0.3 * np.linspace(0.5, 1.5, 30)[:, None]
        assert np.all(late[:, 0] <= 0.75 + 1e-9) and np.all(late[:, 0] >= 0.40 - 1e-9)
    # Too far to come in by 0.5 s (0.95 − 0.15 = 0.80 > 0.75).
    assert pick_heading(rng, start_xy=[0.95, 0.0], speed=0.3, **kw) is None
