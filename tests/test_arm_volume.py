"""Table anchors must keep the arm's work volume clear (smoke 2026-12-14, cube_yellow lamp)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from sim.house_layout import _arm_volume_box, _ranges_overlap

# Robot facing house +Y (90° yaw), mounted at a 0.96 m table top.
ANCHOR = {"pos": np.array([2.0, 3.0, 0.96]), "quat": np.array([0.7071068, 0.0, 0.0, 0.7071068])}
R = Rotation.from_quat([0.0, 0.0, 0.7071068, 0.7071068]).as_matrix()  # xyzw


def _house_box(lo_robot, hi_robot):
    c = np.array([[x, y, z] for x in (lo_robot[0], hi_robot[0])
                  for y in (lo_robot[1], hi_robot[1]) for z in (lo_robot[2], hi_robot[2])])
    w = c @ R.T + ANCHOR["pos"]
    return w.min(0), w.max(0)


def _blocks(lo_robot, hi_robot) -> bool:
    return _ranges_overlap(*_house_box(lo_robot, hi_robot), *_arm_volume_box(ANCHOR))


def test_low_lamp_over_the_table_blocks():
    # Lighting_00010 over Table_00014, robot frame: bottom 0.62 m above the top.
    assert _blocks([0.30, -0.24, 0.62], [0.75, 0.20, 1.67])


def test_high_lamp_and_tucked_chairs_do_not_block():
    assert not _blocks([0.12, 0.06, 0.99], [0.82, 0.59, 1.84])    # onion's lamp, 0.99 m up
    assert not _blocks([0.83, 0.05, -0.75], [1.40, 0.66, 0.03])   # kiwi's chair under far rim
    assert not _blocks([1.10, -0.5, 0.0], [1.5, 0.5, 1.5])        # beyond the far edge


def test_volume_follows_the_anchor_yaw():
    # A sofa beside the robot (robot +y side) blocks; house-frame AABB must rotate with the anchor.
    lo, hi = _arm_volume_box(ANCHOR)
    assert np.isclose(hi[1] - lo[1], 0.86 + 0.26) and np.isclose(hi[0] - lo[0], 2 * 0.62)  # robot x → house y
    assert _blocks([0.42, 0.40, -0.35], [2.44, 1.97, 0.57])
