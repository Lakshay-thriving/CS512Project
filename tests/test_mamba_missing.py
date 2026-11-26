import torch
from src.missing_frames import make_mask, apply_mask
from src.mamba_ef import MambaEF


def test_masks_and_fill():
    x = torch.arange(8).float().reshape(1, 8, 1, 1)
    mask = torch.tensor([1, 0, 0, 1, 1, 1, 1, 1], dtype=torch.bool)
    y, indices = apply_mask(x, mask)
    assert indices.tolist() == [0, 3, 4, 5, 6, 7]
    assert y.shape[1] == 6
    assert torch.equal(apply_mask(x, mask, "interpolate")[0], x)
    assert apply_mask(x, mask, "repeat")[0][0, 2] == 0
    assert make_mask(32, .75).sum() == 8
    assert torch.equal(make_mask(32, .25, seed=5), make_mask(32, .25, seed=5))


def test_missing_pixels_and_removed_frames_agree():
    torch.manual_seed(0)
    model = MambaEF(width=16, state_size=4, depth=1).eval()
    video = torch.randn(1, 3, 4, 32, 32)
    mask = torch.tensor([[1, 0, 1, 1]], dtype=torch.bool)
    first = model(video, mask)
    altered = video.clone()
    altered[:, :, 1] = 1000
    assert torch.allclose(first, model(altered, mask))
    removed, times = apply_mask(video[0], mask[0])
    assert torch.allclose(first, model(removed[None], times=times[None]), atol=1e-5)
    loss = (first - 50).square().mean()
    loss.backward()
    assert model.blocks[0].log_a.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
