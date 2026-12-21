"""Isaac-free: tools/diag/close_bias.py splits ee − obj into its terms (synthetic, known answers)."""

from __future__ import annotations

import h5py
import numpy as np

from tools.diag import close_bias

DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # TCP pointing down: TCP y = −world y, TCP x = world x


def _write(d, *, T=40, close_at=30, ff=False):
    t = np.arange(T) / 30.0
    obj = np.tile([0.5, 0.0, 0.02], (T, 1))
    est = obj + [0.0, 0.001, 0.0]        # estimate error  +1 mm world y
    anchor = est + [0.0, 0.002, 0.0]     # anchor shift    +2 mm
    d_k = np.tile([0.0, 0.010, 0.0], (T, 1))  # policy move +10 mm
    d_k[:5] = np.nan                     # no policy move yet
    target = anchor + np.nan_to_num(d_k) + [0.0, 0.004, 0.0]  # overlay +4 mm
    ee = target + [0.0, -0.003, 0.0]     # arm lag −3 mm
    grip = np.ones(T)
    grip[close_at:] = 0.0
    p = d / "eval_model_v0.00_s1_cond.h5"
    with h5py.File(p, "w") as h:
        for k, v in dict(object_pos=obj, est_pos=est, anchor=anchor, d_k=d_k, action_pos=target, ee_pos=ee,
                         ee_quat=np.tile(DOWN, (T, 1)), gripper=grip, timestamp=t).items():
            h[k] = v
        h["speed_m_s"], h["success"] = [0.0], [1]
        if ff:  # estimate valid (and feed-forward on) until 3 frames before the close
            valid = (np.arange(T) < close_at - 3).astype(float)
            h["est_valid"], h["v_ff"] = valid, valid[:, None] * [0.2, 0.0, 0.0]
    return p


def test_terms_add_up_in_the_tcp_frame(tmp_path):
    r = close_bias.episode(_write(tmp_path))
    want_world_y = {"est_err": 1, "anchor_shift": 2, "d_k": 10, "overlay": 4, "track": -3, "total": 14}
    for where in ("at_close", "window"):
        for n, wy in want_world_y.items():
            np.testing.assert_allclose(r[where][n], [0.0, -wy, 0.0], atol=1e-6)  # TCP y = −world y
    parts = sum(np.asarray(r["at_close"][n]) for n in close_bias.TERMS[:-1])
    np.testing.assert_allclose(parts, r["at_close"]["total"], atol=1e-6)


def test_no_close_is_skipped_and_main_groups(tmp_path):
    p = _write(tmp_path, close_at=40)  # gripper never closes
    assert close_bias.episode(p) is None
    _write(tmp_path)
    out = close_bias.main([str(tmp_path)])
    assert out["groups"][f"{tmp_path.name} v=0.00"]["n"] == 1


def test_ff_and_valid_columns(tmp_path):
    r = close_bias.episode(_write(tmp_path, ff=True))
    assert r["ff_on_at_close"] is False and r["est_valid_at_close"] is False
    assert abs(r["ff_on_window"] - 12 / 16) < 1e-9  # window = frames 15..30; 27..30 off
    out = close_bias.main([str(tmp_path)])
    g = out["groups"][f"{tmp_path.name} v=0.00"]
    assert g["ff_on_at_close"] == 0.0 and g["est_valid_at_close"] == 0.0


def test_old_h5_without_ff_still_works(tmp_path):
    r = close_bias.episode(_write(tmp_path))
    assert "ff_on_at_close" not in r
    assert close_bias.main([str(tmp_path)])["groups"][f"{tmp_path.name} v=0.00"]["ff_on_at_close"] is None
