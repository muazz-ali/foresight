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
HOUSEHOLD: tuple[str, ...] = (
    "beer",
    "bottle",
)
MODE2_CATEGORIES: tuple[str, ...] = HOUSEHOLD + CUBE_COLORS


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
    rest = [c for c in pool if c not in chosen]
    rng.shuffle(rest)
    while len(chosen) < n_want and rest:
        chosen.append(rest.pop())
    cols = tuple(chosen)

    # Target is one of the objects actually on the table.
    target = str(cols[int(rng.integers(len(cols)))])
    if must_include is not None:
        # Smoke: always grasp the forced mesh; distractor is the other one.
        target = str(must_include)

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
