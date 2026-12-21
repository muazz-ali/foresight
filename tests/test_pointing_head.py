"""PointingHead + pointing_loss (CPU, no SmolVLA weights)."""

import math

import pytest

torch = pytest.importorskip("torch")

from policy.pointing import PointingHead, label_valid, pointing_loss, to_px  # noqa: E402


N_IMG = 128  # 2 cams × 64 tokens, then language, then 1 state token


def _tokens(b=3, p=142, dim=960):
    keep = torch.ones(b, p, dtype=torch.bool)
    keep[:, -1] = False  # state token
    keep[0, -6:] = False  # language padding
    return torch.randn(b, p, dim), keep


def test_head_shape_and_bounds():
    head = PointingHead(d=64)
    tok, keep = _tokens()
    out = head(tok * 100, keep, N_IMG)
    assert out.shape == (3, 4)
    assert torch.all((out >= 0) & (out <= 1))
    px = to_px(out)
    assert torch.all(px[:, 0] <= 480) and torch.all(px[:, 1] <= 360)


def test_masked_tokens_do_not_matter():
    head = PointingHead(d=64).eval()
    tok, keep = _tokens()
    a = head(tok, keep, N_IMG)
    tok2 = tok.clone()
    tok2[~keep] = 1e3  # state token / pads changed → same box (no state shortcut)
    assert torch.allclose(a, head(tok2, keep, N_IMG), atol=1e-5)


def test_loss_masks_nan_and_out_of_image():
    pred = torch.full((4, 4), 0.5, requires_grad=True)
    tgt = torch.tensor([
        [240.0, 180.0, 10.0, 10.0],  # valid, exact centre → zero centre error
        [float("nan")] * 4,  # missing label
        [-5.0, 100.0, 10.0, 10.0],  # left of image
        [100.0, 360.0, 10.0, 10.0],  # below image (v == H)
    ])
    assert label_valid(tgt).tolist() == [True, False, False, False]
    loss, m = pointing_loss(pred, tgt)
    assert m["point_n"] == 1 and m["point_px"] == pytest.approx(0.0, abs=1e-4)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.all(pred.grad[1:] == 0)  # invalid rows contribute nothing


def test_loss_all_invalid_is_zero_and_backprops():
    pred = torch.full((2, 4), 0.3, requires_grad=True)
    tgt = torch.full((2, 1, 4), float("nan"))  # (B, 1, 4) as LeRobot delivers it
    loss, m = pointing_loss(pred, tgt)
    assert float(loss) == 0.0 and m["point_n"] == 0 and math.isnan(m["point_px"])
    loss.backward()
    assert torch.all(pred.grad == 0)


def test_gradient_reaches_head_params():
    head = PointingHead(d=64)
    tok, keep = _tokens()
    tgt = torch.tensor([[100.0, 50.0, 8.0, 8.0]] * 3)
    loss, _ = pointing_loss(head(tok, keep, N_IMG), tgt)
    loss.backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    assert head.pos.grad.abs().sum() > 0 and head.size.weight.grad.abs().sum() > 0


def test_never_points_into_top_padding():
    from policy.pointing import _token_grid

    cells = _token_grid()
    # 480x360 -> 512x384 + 128 px pad on top: the first 2 of 8 token rows are padding.
    assert cells.shape == (64, 2) and (cells[:16, 1] < 0).all() and (cells[16:, 1] > 0).all()
    assert PointingHead().cell_ok.sum() == 48


def test_save_load_roundtrip(tmp_path):
    head = PointingHead(d=64).eval()
    tok, keep = _tokens()
    head.save(tmp_path / "pointing_head.pt")
    head2 = PointingHead.load(tmp_path / "pointing_head.pt").eval()
    assert torch.allclose(head(tok, keep, N_IMG), head2(tok, keep, N_IMG))


def test_snap_to_blob():
    import numpy as np

    from policy.pointing import seed_args, snap_to_blob

    img = np.full((360, 480, 3), 120, np.uint8)
    img[190:211, 190:211] = (220, 30, 30)  # 21 px red square centred at (200, 200)
    out = snap_to_blob(img, [220.0, 208.0, 10.0, 10.0])
    assert np.allclose(out, [200, 200, 10, 10], atol=0.6)
    far = [300.0, 300.0, 10.0, 10.0]  # nothing within the radius: unchanged
    assert np.allclose(snap_to_blob(img, far), far)
    uv, r, seg = seed_args([100.0, 50.0, 6.0, 20.0])  # tall box: disk r = half-width, axis 2 × (20 − 6)
    assert r == 6.0 and np.allclose(seg, [[100, 36], [100, 64]]) and np.allclose(uv, [100, 50])
