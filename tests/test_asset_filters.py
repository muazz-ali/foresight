"""Isaac-free: object / container size gates."""

from pathlib import Path

import numpy as np
import pytest

from sim.asset_filters import (
    container_can_hold,
    container_matches_min_xy,
    horizontal_width_m,
    merge_exclude_names,
    object_fits_gripper,
    place_bbox_size_m,
    stem_or_category_banned,
)


def test_gripper_width_gate():
    assert object_fits_gripper([0.05, 0.04, 0.06], 0.075)
    assert not object_fits_gripper([0.085, 0.08, 0.08], 0.075)  # tomato-sized
    assert horizontal_width_m([0.03, 0.09, 0.05]) == 0.09


def test_container_hold_gate():
    fruit = np.array([0.05, 0.05, 0.06])
    bowl = np.array([0.12, 0.12, 0.08])
    plate = np.array([0.20, 0.20, 0.02])
    assert container_can_hold(fruit, bowl)
    assert not container_can_hold(fruit, plate)  # too shallow
    tiny = np.array([0.04, 0.04, 0.08])
    assert not container_can_hold(fruit, tiny)  # too narrow
    # Open bowl: fruit may stick above the rim — XY only.
    shallow_bowl = np.array([0.15, 0.15, 0.042])
    tall_fruit = np.array([0.061, 0.060, 0.070])
    assert not container_can_hold(tall_fruit, shallow_bowl, min_clearance_m=0.01)
    assert container_can_hold(
        tall_fruit, shallow_bowl, min_clearance_m=0.01, open_top=True
    )
    assert not container_can_hold(
        tall_fruit, tiny, min_clearance_m=0.01, open_top=True
    )  # still too narrow


def test_container_needs_finger_room_across_y():
    """Closed fingers span the object + two pads along world Y."""
    potato = np.array([0.066, 0.066, 0.090])
    lime = np.array([0.061, 0.056, 0.065])
    narrow_box = np.array([0.242, 0.122, 0.120])
    wide_box = np.array([0.236, 0.167, 0.101])
    assert container_can_hold(potato, narrow_box)  # old rule: object alone fits
    assert not container_can_hold(potato, narrow_box, finger_clearance_m=0.06)
    assert container_can_hold(lime, narrow_box, finger_clearance_m=0.06)
    assert container_can_hold(potato, wide_box, finger_clearance_m=0.06)


def test_container_matches_24x12_family():
    """Long beer/bottle boxes: keep ~24×12 cm meshes, drop shorter/wider ones."""
    assert container_matches_min_xy([0.242, 0.122, 0.12], [0.24, 0.12])
    assert not container_matches_min_xy([0.236, 0.167, 0.101], [0.24, 0.12])
    assert not container_matches_min_xy([0.193, 0.129, 0.09], [0.24, 0.12])


def test_place_bbox_tipped_uses_length_times_diameter():
    beer = np.array([0.058, 0.058, 0.235])
    place = place_bbox_size_m(beer, tipped=True)
    assert place[0] == pytest.approx(0.235)
    assert place[1] == pytest.approx(0.058)
    assert place[2] == pytest.approx(0.058)
    assert np.allclose(place_bbox_size_m(beer, tipped=False), beer)


def test_tipped_beer_fits_long_box_not_bowl():
    """Tipped beer (~23 cm long) needs a long box; a 15 cm bowl is too small."""
    beer_upright = np.array([0.058, 0.058, 0.235])
    place = place_bbox_size_m(beer_upright, tipped=True)
    bowl = np.array([0.15, 0.15, 0.042])
    long_box = np.array([0.242, 0.122, 0.120])
    assert not container_can_hold(place, bowl, open_top=True, finger_clearance_m=0.06)
    # Longest boxes are only ~7 mm longer than a beer — thin XY pad.
    assert container_can_hold(
        place,
        long_box,
        open_top=False,
        finger_clearance_m=0.06,
        min_xy_margin_m=0.005,
    )
    assert not container_can_hold(
        place,
        long_box,
        open_top=False,
        finger_clearance_m=0.06,
        min_xy_margin_m=0.01,
    )


def test_mode2_worst_place_fits_24x12_open_box():
    """Mode-2 pool max place (beer length × bottle diam) vs box00.

    Closed-top + 6 cm finger pad rejects every 24×12 mesh; Mode 2 uses open box
    + 3 cm finger pad (see mode2_cfg.yaml).
    """
    sizes = [
        place_bbox_size_m([0.064, 0.064, 0.225], tipped=True),  # beer
        place_bbox_size_m([0.072, 0.072, 0.192], tipped=True),  # bottle
        place_bbox_size_m([0.047, 0.047, 0.047], tipped=False),  # cube
    ]
    worst = np.max(np.stack(sizes, axis=0), axis=0)
    long_box = np.array([0.242, 0.122, 0.120])
    assert not container_can_hold(
        worst, long_box, open_top=False, finger_clearance_m=0.06, min_xy_margin_m=0.005
    )
    assert container_can_hold(
        worst, long_box, open_top=True, finger_clearance_m=0.03, min_xy_margin_m=0.005
    )


def test_exclude_prefix_and_category():
    ban = merge_exclude_names(["tomato", "plate"], {"beer"})
    assert "tomato" in ban and "plate" in ban and "beer" in ban
    assert stem_or_category_banned(Path("/o/tomato/tomato03.usd"), ban)
    assert stem_or_category_banned(Path("/o/plate/plate02.usd"), ban)
    assert not stem_or_category_banned(Path("/o/apple/apple00.usd"), ban)
