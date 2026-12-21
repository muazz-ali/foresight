"""Isaac-free: tools/diag/close_bias.py splits ee − obj into its terms (synthetic, known answers)."""

from __future__ import annotations

import h5py
import numpy as np

from tools.diag import close_bias

DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # TCP pointing down: TCP y = −world y, TCP x = world x


def _write(d, *, T=40, close_at=30):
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
