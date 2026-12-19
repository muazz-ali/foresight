"""Hand-occlusion gate (no Isaac): the hand hull over the object blocks the measurement.

The blob of a half-hidden object is its uncovered part, so its centre slides away
from the hand. With ``step(hand=...)`` the estimator skips such frames and the
filter coasts at constant velocity; ``valid`` still follows ``max_coast_s``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from interfaces.config import load_yaml
from perception.camera import PinholeCamera
from perception.estimator import StaticCamEstimator
from perception.kalman import CVKalman

CFG = load_yaml(Path(__file__).resolve().parents[1] / "sim" / "mode2_cfg.yaml")
DT = 1.0 / 30.0
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # TCP quat wxyz: gripper pointing down (sim init pose)


def _frame(uv, cover_rows: int = 0):
    """Yellow disk on a grey table; the top ``cover_rows`` rows of the disk painted grey (hand)."""
    img = np.full((360, 480, 3), 40, dtype=np.uint8)
    c = (int(round(uv[0] * 16)), int(round(uv[1] * 16)))
    cv2.circle(img, c, 9 * 16, (230, 180, 20), -1, lineType=cv2.LINE_AA, shift=4)
    if cover_rows:
        top = int(round(uv[1])) - 10
        img[top : top + 10 + cover_rows - 9, int(uv[0]) - 15 : int(uv[0]) + 16] = 200
    return img


def test_hand_over_object_gates_and_far_hand_does_not():
    est = StaticCamEstimator.from_cfg(CFG, uv_bias_px=(0.0, 0.0))
    cam: PinholeCamera = est.camera
    p = np.array([0.55, 0.0, 0.03])
    assert est.start(_frame(cam.project(p)), p)
    uv = cam.project(p)
    assert est.hand_occludes(uv, (p + [0.0, 0.0, 0.05], DOWN))  # fingertips just above it
    assert not est.hand_occludes(uv, (p + [-0.25, 0.25, 0.30], DOWN))  # hand far away


def test_gated_frames_coast_straight_instead_of_following_the_cut_blob():
    v = np.array([0.0, 0.10, 0.0])
    p0 = np.array([0.55, -0.10, 0.03])
    runs = {}
    for gate in (False, True):
        est = StaticCamEstimator.from_cfg(CFG, uv_bias_px=(0.0, 0.0))
        cam = est.camera
        assert est.start(_frame(cam.project(p0)), p0)
        for k in range(30):  # clean approach: filter learns p and v
            p = p0 + v * k * DT
            est.step(_frame(cam.project(p)), k * DT)
        for k in range(30, 42):  # hand covers more of the top each frame (centre slides down)
            p = p0 + v * k * DT
            hand = (p + [0.0, 0.0, 0.06], DOWN) if gate else None
            s = est.step(_frame(cam.project(p), cover_rows=k - 28), k * DT, hand=hand)
            assert est.last_gated == gate
        runs[gate] = float(np.linalg.norm(s.position[:2] - p[:2]))
    assert runs[True] < 0.003 < runs[False]  # coast stays on the object; the cut blob does not


def test_known_occlusion_coast_keeps_velocity_but_turns_invalid():
    for keep in (False, True):
        kf = CVKalman(max_coast_s=0.5)
        for k in range(10):
            kf.step(k * DT, np.array([0.6 + 0.2 * k * DT, 0.0]))
        kf.step(9 * DT + 0.6, None, keep_velocity=keep)
        s = kf.state(0.03)
        assert not s.valid  # no fresh points for > max_coast_s, whatever the reason
        assert (abs(s.velocity[0] - 0.2) < 0.02) if keep else np.allclose(s.velocity, 0.0)
