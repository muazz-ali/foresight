"""policy/train_pointing.py sample building + house split (CPU, no VLM)."""

import json
import random
import sys
import types

import cv2
import h5py
import numpy as np
import pytest

from interfaces.config import load_yaml
from perception.camera import PinholeCamera
from policy.features import object_key
from policy.pointing_aug import apply_geometric_aug, apply_photometric_aug, apply_safe_cutout, augment_pointing_sample
from policy.train_pointing import (PRE_GRASP_MARGIN, episode_samples, evaluate, inside_box, load_split,
                                   pre_grasp_frames, split_houses, tracker_seed)
from policy.train_pointing import build_cache

CAM = PinholeCamera.from_cfg(load_yaml("sim/mode2_cfg.yaml"))
SIZES = {"red.usd": [0.047] * 3, "kiwi.usd": [0.05, 0.06, 0.07], "blue.usd": [0.047] * 3, "egg.usd": [0.04] * 3}


def _cube(cat, usd, pos, target=False, on=True):
    return {"category": cat, "usd": usd, "pos": pos, "on_table": on, "is_target": target}


def _meta(*cubes):
    return {"seed": 1, "container_category": "bowl", "cubes": list(cubes)}


def _target_boxes(n=40, start=(0.55, 0.05, 0.0235)):
    """point_box as sim/collect.py logs it: project_box(object pos, collision size)."""
    pos = np.array(start) + np.arange(n)[:, None] * np.array([0.0, -0.003, 0.0])
    return np.stack([CAM.project_box(p, np.array(SIZES["red.usd"])) for p in pos]), pos


def test_pre_grasp_frames():
    hold = np.zeros(60); hold[40:] = 1
    fr = pre_grasp_frames(hold, 6)
    assert fr[0] == 0 and fr[-1] == 40 - PRE_GRASP_MARGIN and len(fr) == 6
    assert len(pre_grasp_frames(np.r_[np.zeros(12), np.ones(5)], 6)) == 0


def test_target_and_distractor_samples():
    pb, _ = _target_boxes()
    meta = _meta(_cube("cube_red", "red.usd", [9, 9, 9], target=True),
                 _cube("kiwi", "kiwi.usd", [0.62, -0.12, 0.035]),
                 _cube("cube_blue", "blue.usd", [0.50, 0.15, 0.0235]),
                 _cube("egg", "egg.usd", [-2.0, 0.0, -1.0], on=False))
    rows, skip = episode_samples(meta, pb, [0, 10, 20], CAM, SIZES, random.Random(0), "pick the red block")
    assert skip == {} and len(rows) == 9  # 3 frames × (target + 2 on-table distractors); egg is off table
    for r in rows:
        obj = meta["cubes"][r["named"]]
        assert object_key(r["task"]) == object_key(obj["category"])  # instruction names that object
        np.testing.assert_allclose(r["centres"][r["named"]], r["label"][:2])
        if r["is_target"]:
            assert r["task"] == "pick the red block"
            np.testing.assert_allclose(r["label"], pb[r["frame"]], atol=1e-4)
        else:
            want = CAM.project_box(np.array(obj["pos"]), np.array(SIZES[obj["usd"]]))
            np.testing.assert_allclose(r["label"], want, atol=1e-4)
            assert "bowl" in r["task"].lower()


def test_distractor_projection_matches_point_box():
    """The json-pose path (distractors) gives the logged point_box for the same object/pose."""
    pb, pos = _target_boxes()
    meta = _meta(_cube("kiwi", "kiwi.usd", [0.62, -0.12, 0.035], target=True),
                 _cube("cube_red", "red.usd", list(pos[7])))
    rows, _ = episode_samples(meta, np.full_like(pb, 100.0), [7], CAM, SIZES, random.Random(0), "kiwi")
    (d,) = [r for r in rows if not r["is_target"]]
    np.testing.assert_allclose(d["label"], pb[7], atol=1e-4)


def test_skips_off_image_frame_and_ambiguous_name():
    pb, _ = _target_boxes()
    pb[5, 0] = 900.0  # target off-image on frame 5
    meta = _meta(_cube("cube_red", "red.usd", [9, 9, 9], target=True),
                 _cube("kiwi", "kiwi.usd", [0.62, -0.12, 0.035]),
                 _cube("kiwi", "kiwi.usd", [0.50, 0.15, 0.035]))
    rows, skip = episode_samples(meta, pb, [0, 5], CAM, SIZES, random.Random(0), "red")
    assert skip == {"object off image": 1, "ambiguous name": 2}
    assert [r["is_target"] for r in rows] == [True]


def test_split_houses_disjoint():
    eps = [f"h{i % 7}" for i in range(70)]
    val = split_houses(eps, 0.2, seed=0)
    train = set(eps) - val
    assert val and train and not (val & train)
    assert sum(e in val for e in eps) >= 0.2 * len(eps)
    assert val == split_houses(eps, 0.2, seed=0)


def test_load_split_and_duplicate(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"train": ["a", "b"], "val": ["c"], "test": ["d"]}))
    assert load_split(f) == {"a": "train", "b": "train", "c": "val", "d": "test"}
    f.write_text(json.dumps({"train": ["a"], "val": ["a"], "test": []}))
    with pytest.raises(ValueError):
        load_split(f)


def _scene(tmp_path):
    """Grey frame, red square (target) at (200, 200) and blue square (distractor) at (320, 220)."""
    img = np.full((1, 360, 480, 3), 120, np.uint8)
    img[0, 190:211, 190:211] = (220, 30, 30)
    img[0, 210:231, 310:331] = (30, 30, 220)
    h5p = tmp_path / "ep.h5"
    with h5py.File(h5p, "w") as h:
        h["static_cam_rgb"] = img
    boxes = np.array([[200, 200, 10.5, 10.5], [320, 220, 10.5, 10.5]], np.float32)
    rows = [dict(ep=0, frame=0, h5=str(h5p), label=boxes[i], named=i, centres=boxes[:, :2], category=c,
                 is_target=i == 0) for i, c in enumerate(["cube_red", "cube_blue"])]
    return rows, boxes


def test_evaluate_inside_vs_pick(tmp_path):
    rows, boxes = _scene(tmp_path)
    P = np.array([[214.0, 200, 10, 10], [320.0, 220, 10, 10]])  # row 0: nearest = target, but 14 px > half box
    e = evaluate(P, rows, [0, 1])
    assert e["pick_pct"] == 100.0 and e["inside_pct"] == 50.0
    assert inside_box(np.array([210.5, 200.0]), boxes[0]) and not inside_box(np.array([211.0, 200.0]), boxes[0])


def test_tracker_seed_outcomes(tmp_path):
    rows, boxes = _scene(tmp_path)
    P = np.array([[213.0, 205, 10, 10],  # off the box but near: the tracker blob lands on the target
                  [200.0, 200, 10, 10]])  # told "blue", points at red → locks on the wrong object
    out = tracker_seed(P, rows, [0, 1])
    assert out["n"] == 2 and out["hit_pct"] == 50.0 and out["wrong_object_pct"] == 50.0
    assert out["per_category"]["cube_red"]["hit_pct"] == 100.0
    far = np.array([[100.0, 100, 10, 10], [320.0, 220, 10, 10]])  # plain grey: nothing to lock on
    out = tracker_seed(far, rows, [0, 1])
    assert out["no_lock_pct"] == 50.0 and out["hit_pct"] == 50.0
    # 40 px off: beyond the tracker gate (25 px) raw, inside the snap radius (45 px).
    off = np.array([[240.0, 200, 10, 10]])
    assert tracker_seed(off, rows, [0])["hit_pct"] == 0.0
    assert tracker_seed(off, rows, [0], snap=True)["hit_pct"] == 100.0


# ---------------------------------------------------------------- augmentation (policy/pointing_aug.py)
def _bright_rect(rng):
    """Black 360×480 frame, white rectangle away from the borders (reflected border never copies it)
    → (img, box [u, v, hw, hh] in the pixel-centre convention: pixels u0…u1 ↔ u=(u0+u1)/2, hw=(u1−u0+1)/2)."""
    u0, v0 = int(rng.integers(120, 300)), int(rng.integers(95, 200))
    u1, v1 = u0 + int(rng.integers(20, 50)) - 1, v0 + int(rng.integers(20, 50)) - 1
    img = np.zeros((360, 480, 3), np.uint8)
    img[v0:v1 + 1, u0:u1 + 1] = 255
    return img, np.array([(u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0 + 1) / 2, (v1 - v0 + 1) / 2], np.float32)


def test_geometric_aug_moves_box_with_pixels():
    yy, xx = np.mgrid[:360, :480]
    for seed in range(20):
        img, box = _bright_rect(np.random.default_rng(1000 + seed))
        out, b = apply_geometric_aug(img, box, np.random.default_rng(seed))
        assert out.shape == img.shape and out.dtype == np.uint8 and b.dtype == np.float32
        w = out[..., 0].astype(np.float64)
        np.testing.assert_allclose([(w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()], b[:2], atol=1.5)
        bright = out[..., 0] > 127
        np.testing.assert_allclose([bright.any(0).sum() / 2, bright.any(1).sum() / 2], b[2:], atol=2.0)
    # pure flip: cv2.flip(img, 1) pixel mapping, u → (W − 1) − u
    img, box = _bright_rect(np.random.default_rng(0))
    out, b = apply_geometric_aug(img, box, np.random.default_rng(0), hflip_p=1.0, scale_range=(1.0, 1.0),
                                 shift_frac=0.0)
    np.testing.assert_allclose(b, [479 - box[0], *box[1:]], atol=1e-4)
    assert np.abs(out.astype(int) - cv2.flip(img, 1)).max() <= 1


def test_safe_cutout_never_touches_object():
    img = np.random.default_rng(0).integers(0, 256, (360, 480, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:360, :480]
    changed = 0
    for seed in range(30):
        r = np.random.default_rng(500 + seed)
        box = np.array([r.uniform(60, 420), r.uniform(50, 310), r.uniform(8, 40), r.uniform(8, 40)], np.float32)
        obj = (np.abs(xx - box[0]) <= box[2]) & (np.abs(yy - box[1]) <= box[3])
        out = apply_safe_cutout(img, box, np.random.default_rng(seed), p=1.0)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert np.array_equal(out[obj], img[obj])
        changed += not np.array_equal(out, img)
    assert changed > 0  # real patches were drawn


def test_photometric_aug_and_sample_shapes():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    out = apply_photometric_aug(img, rng)
    assert out.shape == (360, 480, 3) and out.dtype == np.uint8
    for seed in range(5):
        s, w, box = augment_pointing_sample(img, img.copy(), np.array([200, 150, 12, 15], np.float32),
                                            np.random.default_rng(seed))
        assert s.shape == w.shape == (360, 480, 3) and s.dtype == w.dtype == np.uint8
        assert box.shape == (4,) and box.dtype == np.float32 and np.isfinite(box).all()
        assert 0 <= box[0] < 480 and 0 <= box[1] < 360


def test_build_cache_keeps_all_speeds(monkeypatch, tmp_path):
    """build_cache must not let list_success_episodes drop fast (unseen-speed) demos."""
    calls = []

    class _Stop(Exception):
        pass

    def fake_list(d, **kw):
        calls.append((d, kw))
        raise _Stop  # stop before any USD / VLM work

    fake = types.ModuleType("policy.convert_h5")
    fake.list_success_episodes, fake.episode_language = fake_list, lambda meta: ""
    monkeypatch.setitem(sys.modules, "policy.convert_h5", fake)
    with pytest.raises(_Stop):
        build_cache([tmp_path], 6, "unused", "cpu", 0)
    assert calls == [(tmp_path, {"max_speed": None})]
