"""Mode 2 table layout: a few static objects, one language target.

Call ``randomize`` once per episode reset. Pure numpy — no Isaac.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

# Category folder names under object_dir (must match mode2_cfg).
CUBE_COLORS: tuple[str, ...] = (
    "cube_blue",
    "cube_red",
    "cube_green",
    "cube_yellow",
)
# Claim scope (DESIGN_V3 §7): low fruit only; tall / tip-prone beer and bottle are out.
LOW_FRUIT: tuple[str, ...] = ("egg", "kiwi", "lemon", "lime", "onion")
HOUSEHOLD: tuple[str, ...] = LOW_FRUIT  # back-compat name
MODE2_CATEGORIES: tuple[str, ...] = LOW_FRUIT + CUBE_COLORS


def family(category: str) -> str:
    """Look-alike family: all cubes look alike; all low fruit look alike."""
    return "cube" if str(category).startswith("cube_") else "fruit"


def randomize(
    *,
    seed: int,
    xy_bounds: tuple[tuple[float, float], tuple[float, float]],
    table_z: float,
    half_heights: Mapping[str, float] | float,
    spawn_pad: float,
    container_xy: np.ndarray | None,
    colors: tuple[str, ...] | list[str] = MODE2_CATEGORIES,
    n_on_table: int = 2,
    must_include: str | None = None,
    min_separation_m: float = 0.12,
    container_clearance_m: float = 0.15,
    max_tries: int = 160,
    look_alike: bool = False,
) -> dict[str, Any]:
    """Pick ``n_on_table`` categories, place them, choose one language target.

    Why only a few: packing every mesh every episode crowds the play band and
    the policy only needs one target + one distractor for language grounding.

    ``must_include`` (smoke / ``--force-target``) is always one of the placed
    objects; the rest are drawn at random from the pool.

    Returns
    -------
    dict with ``target_color``, ``on_table`` (list), and ``poses`` (only the
    placed categories → (3,) xyz).
    """
    rng = np.random.default_rng(int(seed))
    pool = tuple(str(c) for c in colors)
    if not pool:
        raise ValueError("mode2_layout.randomize needs at least one color")

    n_want = max(1, min(int(n_on_table), len(pool)))
    chosen: list[str] = []
    if must_include is not None:
        must = str(must_include)
        if must not in pool:
            raise KeyError(f"must_include {must!r} not in Mode-2 pool {pool}")
        chosen.append(must)
    if look_alike:
        # Target first, then distractors from the same family (cube ↔ cube,
        # fruit ↔ fruit) so only language + vision can tell them apart.
        if not chosen:
            chosen.append(str(pool[int(rng.integers(len(pool)))]))
        same = [c for c in pool if c not in chosen and family(c) == family(chosen[0])]
        other = [c for c in pool if c not in chosen and family(c) != family(chosen[0])]
        rng.shuffle(same)
        rng.shuffle(other)
        rest = other + same  # pop() takes same-family first
    else:
        rest = [c for c in pool if c not in chosen]
        rng.shuffle(rest)
    while len(chosen) < n_want and rest:
        chosen.append(rest.pop())
    cols = tuple(chosen)

    # Target is one of the objects actually on the table.
    if look_alike or must_include is not None:
        # Forced / look-alike: the first chosen object is the target.
        target = str(cols[0])
    else:
        target = str(cols[int(rng.integers(len(cols)))])

    if isinstance(half_heights, Mapping):
        hh_map = {str(k): float(v) for k, v in half_heights.items()}
    else:
        shared = float(half_heights)
        hh_map = {c: shared for c in pool}
    for c in cols:
        if c not in hh_map:
            raise KeyError(f"mode2_layout missing half_height for {c!r}")

    (xmin, xmax), (ymin, ymax) = xy_bounds
    lo_x = float(xmin) + float(spawn_pad)
    hi_x = float(xmax) - float(spawn_pad)
    lo_y = float(ymin) + float(spawn_pad)
    hi_y = float(ymax) - float(spawn_pad)
    if hi_x <= lo_x or hi_y <= lo_y:
        raise RuntimeError(
            f"mode2 play band empty after pad: x[{lo_x},{hi_x}] y[{lo_y},{hi_y}]"
        )

    ctr = None
    if container_xy is not None:
        ctr = np.asarray(container_xy, dtype=np.float64).reshape(-1)[:2]

    poses: dict[str, np.ndarray] = {}
    for color in cols:
        placed = False
        z = float(table_z) + float(hh_map[color])
        for _ in range(int(max_tries)):
            xy = np.array(
                [float(rng.uniform(lo_x, hi_x)), float(rng.uniform(lo_y, hi_y))],
                dtype=np.float64,
            )
            if ctr is not None and float(np.linalg.norm(xy - ctr)) < float(
                container_clearance_m
            ):
                continue
            if any(
                float(np.linalg.norm(xy - p[:2])) < float(min_separation_m)
                for p in poses.values()
            ):
                continue
            poses[color] = np.array([xy[0], xy[1], z], dtype=np.float64)
            placed = True
            break
        if not placed:
            raise RuntimeError(
                f"mode2_layout failed to place {color} after {max_tries} tries "
                f"(seed={seed}). Widen play band or lower min_separation."
            )

    return {
        "target_color": target,
        "on_table": list(cols),
        "poses": poses,
    }


def off_table_stash_xyz(
    category_index: int,
    *,
    table_z: float = 0.0,
) -> np.ndarray:
    """Park unused Mode-2 meshes below the floor, spaced so they do not overlap.

    Callers use this for categories that are not on the table this episode.
    """
    return np.array(
        [-2.0, 0.2 * float(category_index), float(table_z) - 1.0],
        dtype=np.float64,
    )


class NoClearPath(RuntimeError):
    """No layout could host a catchable path at this speed: skip the seed, not a failure."""


def pick_heading(
    rng: np.random.Generator,
    *,
    start_xy: np.ndarray,
    speed: float,
    horizon_s: float,
    xy_bounds: tuple[tuple[float, float], tuple[float, float]],
    obstacles_xy: list[np.ndarray] | tuple[np.ndarray, ...] = (),
    clearance_m: float = 0.10,
    container_xy: np.ndarray | None = None,
    container_clearance_m: float = 0.15,
    edge_pad_m: float = 0.03,
    reach_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    reach_from_s: float = 0.0,
    tries: int = 64,
    n_check: int = 20,
) -> np.ndarray | None:
    """Unit XY heading for the moving target, or None if no clear path exists.

    The straight path ``start + heading·speed·τ`` for τ in [0, horizon_s] must stay
    inside the play band (minus ``edge_pad_m``), at least ``clearance_m`` from every
    still distractor, and ``container_clearance_m`` from the bowl. Speed 0 → zeros.

    ``reach_bounds``: the arm's catch box. For τ in [reach_from_s, horizon_s] the
    path must also sit inside it (a static target must start inside it). The start
    may lie beyond reach only if the target is coming in — smoke 2026-12-13: starts
    past ~0.78 m that stayed out never engaged, and targets leaving reach went off-table.
    """
    p0 = np.asarray(start_xy, dtype=np.float64).reshape(-1)[:2]
    if reach_bounds is not None:
        (rx0, rx1), (ry0, ry1) = reach_bounds
        r_lo = np.array([rx0, ry0], dtype=np.float64)
        r_hi = np.array([rx1, ry1], dtype=np.float64)
    if float(speed) <= 0.0:
        if reach_bounds is not None and (np.any(p0 < r_lo) or np.any(p0 > r_hi)):
            return None
        return np.zeros(2, dtype=np.float64)
    (xmin, xmax), (ymin, ymax) = xy_bounds
    lo = np.array([xmin, ymin], dtype=np.float64) + float(edge_pad_m)
    hi = np.array([xmax, ymax], dtype=np.float64) - float(edge_pad_m)
    obs = [np.asarray(o, dtype=np.float64).reshape(-1)[:2] for o in obstacles_xy]
    ctr = None if container_xy is None else np.asarray(container_xy, dtype=np.float64).reshape(-1)[:2]
    # Exact window start in the grid: path is a line and the box convex, so its ends decide.
    taus = np.union1d(
        np.linspace(0.0, float(horizon_s), int(n_check)),
        [min(max(float(reach_from_s), 0.0), float(horizon_s))],
    )
    late = taus >= float(reach_from_s)
    for _ in range(int(tries)):
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        u = np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
        path = p0[None, :] + u[None, :] * float(speed) * taus[:, None]
        if np.any(path < lo) or np.any(path > hi):
            continue
        if reach_bounds is not None and (np.any(path[late] < r_lo) or np.any(path[late] > r_hi)):
            continue
        if any(np.min(np.linalg.norm(path - o, axis=1)) < float(clearance_m) for o in obs):
            continue
        if ctr is not None and np.min(np.linalg.norm(path - ctr, axis=1)) < float(container_clearance_m):
            continue
        return u
    return None
