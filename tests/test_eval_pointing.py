"""Isaac-free: filter arm seeded by the pointing head, blind robot, C7 swap + went_to scoring."""

from __future__ import annotations

import glob
import json

import numpy as np
import pytest

from interfaces.config import load_yaml
from interfaces.state import oracle_from_gt
from perception.camera import PinholeCamera
from perception.estimator import StaticCamEstimator, box_centre_z
from test_eval_overlays import ROOT, ep  # shared Isaac-free loader

CFG = load_yaml(ROOT / "sim" / "mode2_cfg.yaml")
CAM = PinholeCamera.from_cfg(CFG)


@pytest.mark.parametrize("xy", [(0.40, -0.15), (0.55, 0.0), (0.70, 0.18)])
@pytest.mark.parametrize("half", [0.024, 0.0275, 0.034])
def test_box_centre_z_from_box_and_table(xy, half):
    table_z = 0.0
    c = np.array([*xy, table_z + half])
    box = CAM.project_box(c, np.full(3, 2 * half))
    z = box_centre_z(CAM, box, table_z)
    assert z > table_z
    assert abs(z - c[2]) < 1e-3  # exact for a cube; smoke demos |e| max 0.68 cm


def test_start_from_box_seeds_tracker_without_truth():
    est = StaticCamEstimator.from_cfg(CFG)
    c = np.array([0.55, 0.0, 0.0275])
    box = CAM.project_box(c, np.full(3, 0.055))
    img = np.full((CAM.height, CAM.width, 3), 90, np.uint8)
    import cv2

    cv2.circle(img, (int(box[0]), int(box[1])), int(min(box[2], box[3])), (230, 40, 40), -1)
    assert est.start_from_box(img, box, 0.0)
    assert est.plane_z == pytest.approx(box_centre_z(CAM, box, 0.0))
    np.testing.assert_allclose(est._uv_last, box[:2])
    st = est.step(img, 0.0)
    assert st is not None and np.linalg.norm(st.position[:2] - c[:2]) < 0.015


class _NoTruthScene:
    """Warmup scene whose object truth raises: the pointing path must never read it."""

    def __init__(self):
        self.cfg = CFG
        self.last_capture_t0 = 0.0
        self.rng = np.random.default_rng(0)

    def get_object_state(self):
        raise AssertionError("pointing warmup read sim object truth")

    def get_ee_pose(self):
        return np.array([0.45, 0.0, 0.4]), np.array([0.0, 1.0, 0.0, 0.0])

    def get_gripper_open(self):
        return 1.0

    def set_ee_target(self, *a, **k):
        pass

    def step(self, **k):
        self.last_capture_t0 += 1.0 / 30.0

    def get_images(self):
        h, w = CAM.height, CAM.width
        return {"static_cam": self.rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
                "wrist_cam": self.rng.integers(0, 255, (h, w, 3), dtype=np.uint8)}


class _RecEst:
    plane_z = 0.03

    def __init__(self):
        self.frames, self.starts = [], []

    def start_from_box(self, rgb, box, table_z):
        self.starts.append((rgb.copy(), np.asarray(box), table_z))
        return True

    def step(self, rgb, t, hand=None):
        self.frames.append(rgb.copy())


@pytest.mark.parametrize("blank", ["none", "static", "wrist", "both"])
def test_warmup_pointing_no_truth_and_blank_reaches_tracker_and_head(blank):
    scene, est, seen, log = _NoTruthScene(), _RecEst(), [], {}

    def point_fn(imgs):
        seen.append(imgs)
        return [240.0, 200.0, 10.0, 12.0]

    n = ep.warm_filter(scene, est, point_fn=point_fn, table_z=0.0, blank=blank, log=log)
    assert n == 2 and len(est.frames) == 3 and len(seen) == 1
    gray_static = blank in ("static", "both")
    assert all(bool((f == 128).all()) == gray_static for f in est.frames)  # tracker blind too
    assert bool((est.starts[0][0] == 128).all()) == gray_static
    assert bool((seen[0]["static_cam"] == 128).all()) == gray_static  # pointing head sees the same
    assert bool((seen[0]["wrist_cam"] == 128).all()) == (blank in ("wrist", "both"))
    assert log["box_px_raw"] == [240.0, 200.0, 10.0, 12.0] and log["start_ok"]
    assert np.allclose(log["box_px"][2:], [10.0, 12.0]) and np.allclose(est.starts[0][1], log["box_px"])  # snapped box seeds


def test_filter_arm_pack_never_carries_truth():
    from test_eval_runtime_contract import _StateScene

    poison = oracle_from_gt([123.0, -77.0, 9.0], [5.0, 5.0, 0.0], timestamp=0.0)
    est = oracle_from_gt([0.6, 0.1, 0.05], [0.0, 0.0, 0.0], timestamp=0.0)
    kw = dict(delta=0.0, language="pick", device="cpu", zero_conditioning=False, cond_source="filter",
              oracle_state=poison, sanity={"_pack_delta": 0.0}, delta_est_slot=0.0)
    for f in (est, None):
        batch, aux = ep.build_obs_batch(_StateScene(), filter_state=f, **kw)
        st = batch["observation.state"][0].numpy()
        assert not np.isin(np.round(st, 3), [123.0, -77.0, 9.0, 5.0]).any()
        np.testing.assert_allclose(st[8:13], [0.6, 0.1, 0.05, 0, 0] if f is not None else np.zeros(5), atol=1e-6)
        np.testing.assert_allclose(aux["truth"][:2], [123.0, -77.0])  # truth kept for logs only


def test_instruction_swap_names_distractor_with_collect_composer():
    from policy.features import default_language

    meta = {"category": "kiwi", "container_category": "box", "on_table": ["kiwi", "lime", "egg"]}
    named, text = ep.instruction_for(meta, "distractor", seed=7)
    assert named == "lime" and text == default_language("lime", "box", seed=7)
    assert ep.instruction_for(meta, "distractor:1", seed=7)[0] == "egg"
    assert ep.instruction_for(meta, "target", seed=7) == ("kiwi", default_language("kiwi", "box", seed=7))
    with pytest.raises(ValueError):
        ep.instruction_for(meta, "distractor:2", seed=7)
    with pytest.raises(ValueError):
        ep.instruction_for({**meta, "on_table": ["kiwi"]}, "distractor", seed=7)


def test_replay_wording_matches_collect_json():
    js = sorted(glob.glob(str(ROOT / "data/mode2_smoke_20261219/*/h*/m2_*.json")))[:20]
    if not js:
        pytest.skip("smoke data not present")
    for p in js:
        m = json.loads(open(p).read())
        assert ep.instruction_for(m, "target", seed=int(m["seed"]))[1] == m["language"], p


def _episode(T=20, close_at=10, ee_to=(0.5, 0.1, 0.03), hold=False):
    obj = np.tile([0.6, 0.0, 0.03], (T, 1)).astype(float)
    ee = np.tile([0.45, 0.0, 0.3], (T, 1)).astype(float)
    ee[close_at:] = ee_to
    grip = np.ones(T)
    grip[close_at:] = 0.0
    return {"object_pos": obj, "ee_pos": ee, "gripper": grip,
            "holding": np.r_[np.zeros(close_at), np.full(T - close_at, float(hold))],
            "est_pos": np.tile([0.5, 0.1, 0.03], (T, 1))}


META = {"category": "kiwi", "cubes": [
    {"category": "kiwi", "pos": [0.6, 0.0, 0.03], "on_table": True, "is_target": True},
    {"category": "lime", "pos": [0.5, 0.1, 0.03], "on_table": True, "is_target": False},
    {"category": "egg", "pos": [-2.0, 0.0, -1.0], "on_table": False, "is_target": False}]}


def test_went_to_scores_nearest_object_at_first_close():
    w = ep.went_to(_episode(ee_to=(0.505, 0.1, 0.035)), META)
    assert w["went_to"] == "lime" and w["first_close_frame"] == 10 and w["held"] is None
    assert ep.went_to(_episode(ee_to=(0.6, 0.0, 0.03), hold=True), META)["held"] == "kiwi"
    assert ep.went_to(_episode(ee_to=(0.3, -0.3, 0.2)), META)["went_to"] == "none"  # closed in the air
    ep_open = _episode()
    ep_open["gripper"][:] = 1.0
    assert ep.went_to(ep_open, META)["went_to"] == "none"
    assert ep.tracker_on(_episode(), META)["start"] == "lime"
    recs = [{"named_object": "lime", "went_to": {"went_to": "lime"}},
            {"named_object": "lime", "went_to": {"went_to": "kiwi"}}]
    assert ep.c7_summary(recs)["went_to_named"] == 1


def test_policy_b1_needs_close_lift_hold_and_place():
    T, dt = 120, 1.0 / 30.0
    e = _episode(T=T, close_at=20, ee_to=(0.6, 0.0, 0.03), hold=True)
    meta = {"dt": dt, "table_z": 0.0, "overlays": {"gripper_close_time_s": 0.2}}
    lift = np.linspace(0.0, 0.15, T - 30)
    e["ee_pos"][30:, 2] += lift
    e["object_pos"][30:, 2] += lift
    e["container_pos"] = np.tile([0.3, 0.5, 0.05], (T, 1))
    assert ep.policy_b1(e, meta) == (False, "not_placed")
    e["object_pos"][-1] = [0.3, 0.5, 0.06]
    assert ep.policy_b1(e, meta) == (True, None)
    e2 = _episode()
    e2["gripper"][:] = 1.0
    assert ep.policy_b1(e2, meta) == (False, "never_closed")


def test_replay_refuses_non_test_house(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test": ["/h/test.usd"]}))
    ok = tmp_path / "a.json"
    ok.write_text(json.dumps({"seed": 5, "asset_seed": 1, "speed_m_s": 0.1, "category": "kiwi",
                              "init_pos": [0, 0, 0], "on_table": ["kiwi"], "house_usd": "/h/test.usd"}))
    assert ep.load_replay([str(ok)], str(split))[5]["category"] == "kiwi"
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps({"seed": 6, "asset_seed": 1, "speed_m_s": 0.1, "category": "kiwi",
                               "house_usd": "/h/train.usd"}))
    with pytest.raises(SystemExit):
        ep.load_replay([str(bad)], str(split))
