"""Size gates for pickable objects and placeable containers.

Pure numpy / pathlib. No Isaac. Used when building the USD catalog so too-wide
fruit and flat plates never enter a run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def horizontal_width_m(size_m: np.ndarray) -> float:
    """Widest horizontal side of an axis-aligned bbox (metres)."""
    s = np.asarray(size_m, dtype=np.float64).reshape(-1)
    if s.size < 2:
        return float(s[0]) if s.size else 0.0
    return float(max(s[0], s[1]))


def object_fits_gripper(size_m: np.ndarray, max_width_m: float) -> bool:
    """True if the object is narrow enough for the open gripper."""
    return horizontal_width_m(size_m) <= float(max_width_m)


def place_bbox_size_m(size_xyz, *, tipped: bool) -> np.ndarray:
    """Object AABB used for 'will it fit in the bowl/box' (metres).

    Upright: same as mesh size. Tipped on its side (Mode-2 beer/bottle/can):
    upright height becomes a horizontal side, so the container needs room for
    length x diameter, and sit height is the diameter.
    """
    s = np.asarray(size_xyz, dtype=np.float64).reshape(3)
    if not tipped:
        return s.copy()
    diam = float(min(abs(s[0]), abs(s[1])))
    length = float(abs(s[2]))
    return np.array([length, diam, diam], dtype=np.float64)


def container_can_hold(
    object_size_m: np.ndarray,
    container_size_m: np.ndarray,
    *,
    min_clearance_m: float = 0.01,
    min_xy_margin_m: float = 0.01,
    open_top: bool = False,
    finger_clearance_m: float = 0.0,
) -> bool:
    """True if the container can take this object.

    Closed boxes need height + XY margins. Open bowls only need XY room — the
    fruit may sit above the rim. Plates stay out via ``exclude_usd_containers``.

    XY sides are compared after sorting longest-to-shortest so a long tipped
    bottle can align with the box's long side.

    ``finger_clearance_m``: closed fingers need room across the short object
    side (diameter for a bottle; fruit width otherwise).
    """
    obj = np.asarray(object_size_m, dtype=np.float64).reshape(-1)
    ctr = np.asarray(container_size_m, dtype=np.float64).reshape(-1)
    if obj.size < 3 or ctr.size < 3:
        return False
    if not open_top:
        if float(ctr[2]) < float(obj[2]) + float(min_clearance_m):
            return False
    # Align long-to-long so a 24×12 cm box can take a 23 cm tipped bottle.
    obj_xy = sorted((abs(float(obj[0])), abs(float(obj[1]))), reverse=True)
    ctr_xy = sorted((abs(float(ctr[0])), abs(float(ctr[1]))), reverse=True)
    margin = float(min_xy_margin_m)
    if ctr_xy[0] < obj_xy[0] + margin:
        return False
    if ctr_xy[1] < obj_xy[1] + margin:
        return False
    # Fingers span the short horizontal side + pads (not the long bottle length).
    grip_w = float(min(abs(obj[0]), abs(obj[1])))
    if float(min(ctr_xy)) < grip_w + float(finger_clearance_m):
        return False
    return True


def stem_or_category_banned(path: Path, ban: set[str]) -> bool:
    """Match exact stem, category folder, or stem prefix (tomato → tomato03)."""
    stem = path.stem.lower()
    cat = path.parent.name.lower()
    if stem in ban or cat in ban:
        return True
    for b in ban:
        if b and stem.startswith(b):
            return True
    return False


def merge_exclude_names(*groups: list | set | None) -> set[str]:
    """Flatten yaml exclude lists into lower-case stems / category names."""
    out: set[str] = set()
    for g in groups:
        if not g:
            continue
        for x in g:
            out.add(str(x).lower().removesuffix(".usd"))
    return out


def container_matches_min_xy(size_m: np.ndarray, min_xy_m) -> bool:
    """True if container XY (sorted long→short) meets ``min_xy_m`` (metres).

    Use for the ~24×12 cm box family: ``min_xy_m=(0.24, 0.12)``.
    """
    s = np.asarray(size_m, dtype=np.float64).reshape(-1)
    m = np.asarray(min_xy_m, dtype=np.float64).reshape(-1)
    if s.size < 2 or m.size < 2:
        return False
    ctr_xy = sorted((abs(float(s[0])), abs(float(s[1]))), reverse=True)
    need = sorted((abs(float(m[0])), abs(float(m[1]))), reverse=True)
    return ctr_xy[0] + 1e-9 >= need[0] and ctr_xy[1] + 1e-9 >= need[1]
