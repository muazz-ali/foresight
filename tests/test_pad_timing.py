"""Isaac-free: tools/diag/pad_timing.py on a synthetic episode with known answers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # TCP pointing down (robot.init_pose)


def _tool():
    spec = importlib.util.spec_from_file_location("pad_timing", ROOT / "tools" / "diag" / "pad_timing.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(d: Path, *, close_at=45, T=60, seed=7, speed=0.1, cat="onion", hh=0.02, static_off=30,
           track=(20, 35), size=(0.05, 0.05, 0.04)):
    """Object still at (0.5, 0, 0.02). TCP slides in x from 0.60 to 0.50 over frames 0–30
    (−3.33 mm/frame) at z 0.12, then descends 5 mm/frame to z 0.02 (frame 50)."""
    t = np.arange(T) / 30.0
    obj = np.tile([0.5, 0.0, 0.02], (T, 1))
    x = np.where(np.arange(T) <= 30, 0.60 - 0.10 * np.arange(T) / 30, 0.50)
    z = np.where(np.arange(T) <= 30, 0.12, np.maximum(0.12 - 0.005 * (np.arange(T) - 30), 0.02))
    ee = np.c_[x, np.zeros(T), z]
    grip = np.ones(T)
    if close_at is not None:
        grip[close_at:] = 0.0
    box = np.tile([240.0, 300.0, 20.0, 20.0], (T, 1))
    box[:10] = np.nan
    ho = np.zeros(T)
    ho[track[0]:track[1]] = 2.0
    p = d / f"eval_model_v{speed:.2f}_s{seed}_cond.h5"
    with h5py.File(p, "w") as h:
        h["object_pos"], h["ee_pos"], h["ee_quat"], h["gripper"] = obj, ee, np.tile(DOWN, (T, 1)), grip
        h["timestamp"] = t
        h["point_box_wrist"], h["point_wrist_valid"] = box, np.isfinite(box[:, 0])
        h["trk_static_meas_valid"] = (np.arange(T) < static_off).astype(float)
        h["trk_handoff_state"] = ho
        h["trk_finger_depth_m"] = np.full(T, 0.09)
        h["speed_m_s"], h["seed"], h["success"] = [speed], [seed], [1]
    p.with_suffix(".json").write_text(json.dumps({
        "seed": seed, "speed_m_s": speed, "success": True, "category": cat,
        "object_half_height": hh, "object_size_m": list(size)}))
    return p


def test_track_code_matches_the_runtime_table():
    from control.track_runtime import HANDOFF_CODES

    assert _tool().TRACK_CODE == float(HANDOFF_CODES["TRACK"])


def test_tcp_frame_axes_for_the_down_pose():
    """DOWN = 180° about x: TCP x = world x, TCP y = −world y, TCP z = −world z (approach)."""
    pt = _tool()
    rel = pt.tcp_frame_offsets(np.array([[0.51, 0.02, 0.0]]), np.array([[0.5, 0.0, 0.1]]), DOWN[None])
    np.testing.assert_allclose(rel[0], [0.01, -0.02, 0.1], atol=1e-12)


def test_episode_timing_known_answers(tmp_path):
    pt = _tool()
    r = pt.episode(_write(tmp_path), tol_mm=11.0)
    H = 1 / 30
    # centred (≤ 11 mm, off the exact 10 mm frame boundary): x offset 0.10 − 0.00333·k → k ≥ 27.
    assert r["centred_first"]["t"] == pytest.approx(27 * H, abs=1e-4)
    assert r["t_close"] == pytest.approx(45 * H, abs=1e-4)
    assert r["centred_first"]["lead_s"] == pytest.approx(18 * H, abs=1e-4)
    assert r["centred_settled"]["t"] == pytest.approx(27 * H, abs=1e-4) and r["centred_at_close"]
    # between = centred + pinch line inside the object (|z_tcp − 0.02| ≤ 0.02 → z ≤ 0.04, k ≥ 46)
    # + fits the open pads. The close at 45 comes one frame too early: never between before it.
    assert r["between_first"] == {} and r["between_at_close"] is False
    assert r["at_close"]["rel_z_mm"] == pytest.approx(25.0, abs=1e-6)  # TCP 25 mm above the centre
    # Cameras at the centred moment: static still had a point (off from 30), wrist label in image,
    # margin = 360 − 300 = 60 px, tracker in TRACK (20–34).
    c = r["centred_first"]
    assert c["static_meas"] is True and c["wrist_label_in_image"] is True
    assert c["wrist_label_margin_px"] == pytest.approx(60.0) and c["wrist_tracking"] is True
    assert r["at_close"]["wrist_tracking"] is False and r["wrist_track_last_t"] == pytest.approx(34 * H, abs=1e-4)
    assert r["static_blind_s"] == pytest.approx((45 - 29) * H, abs=1e-4)
    assert r["wrist_label_first"]["t"] == pytest.approx(10 * H, abs=1e-4)
    assert r["category"] == "onion" and r["finger_depth_at_close_m"] == pytest.approx(0.09)
    json.dumps(r)


def test_later_close_is_between_and_no_close_is_reported(tmp_path):
    pt = _tool()
    r = pt.episode(_write(tmp_path, close_at=50), tol_mm=11.0)
    assert r["between_first"]["t"] == pytest.approx(46 / 30, abs=1e-4) and r["between_at_close"]
    assert r["between_first"]["lead_s"] == pytest.approx(4 / 30, abs=1e-4)
    # An object wider than the open pads never "fits".
    r = pt.episode(_write(tmp_path, close_at=50, size=(0.09, 0.09, 0.04)))
    assert r["between_first"] == {} and r["centred_at_close"]
    r = pt.episode(_write(tmp_path, close_at=None))
    assert r["closed"] is False and r["t_close"] is None and r["centred_first"]["lead_s"] is None


def test_main_groups_by_category_and_speed(tmp_path, capsys):
    pt = _tool()
    a, b = tmp_path / "onion" / "hsv_cv", tmp_path / "kiwi" / "hsv_cv"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    _write(a, seed=1)
    _write(a, seed=2, close_at=50)
    _write(b, seed=1, cat="kiwi", speed=0.2)
    (a / "eval_model_v0.10_s3_cond.h5").write_bytes(b"not an h5")
    out = pt.main([str(a), str(b), "--tol-mm", "11", "--json", str(tmp_path / "o.json")])
    g = out["groups"]
    assert g["onion v=0.1"]["n"] == 2 and g["kiwi v=0.2"]["n"] == 1 and g["ALL"]["n"] == 3
    assert g["onion v=0.1"]["between_at_close_rate"] == 0.5
    assert g["onion v=0.1"]["centred_lead_first_med_s"] == pytest.approx((18 + 23) / 2 / 30, abs=1e-3)
    assert len(out["errors"]) == 1 and "s3" in out["errors"][0]["file"]
    printed = capsys.readouterr()
    assert "onion v=0.1" in printed.out and "skipped" in printed.err
    assert json.loads((tmp_path / "o.json").read_text())["groups"]["ALL"]["n"] == 3


def test_eval_policy_force_target_and_sidecar_geometry():
    src = (ROOT / "scripts" / "eval_policy.py").read_text()
    i = src.index('"--force-target"')
    assert "default=None" in src[i:i + 80]
    assert "scene._mode2_force_target = str(args.force_target)" in src
    for k in ('"category": meta.get("category")', '"object_half_height": meta.get("object_half_height")',
              '"object_size_m": meta.get("object_size_m")', 'meta["object_size_m"]'):
        assert k in src, k
