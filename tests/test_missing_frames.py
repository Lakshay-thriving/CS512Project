"""Tests for src.missing_frames.simulate_missing_frames."""

import copy
import pytest
import torch
import numpy as np

from src.missing_frames import simulate_missing_frames


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clip(T: int = 32, C: int = 3, H: int = 8, W: int = 8) -> torch.Tensor:
    """Return a random clip of shape (C, T, H, W) with values in [0, 1]."""
    return torch.rand(C, T, H, W)


def _expected_num_missing(T: int, pct: float) -> int:
    """Mirror the implementation's rounding rule."""
    n = int(round(T * pct / 100.0))
    return max(0, min(n, T))


# ---------------------------------------------------------------------------
# 1. 0% missing — clip unchanged, mask all ones
# ---------------------------------------------------------------------------

class TestZeroPercentMissing:
    def test_clip_unchanged(self):
        clip = _make_clip()
        clip_out, mask = simulate_missing_frames(clip, 0.0, seed=0)
        assert torch.equal(clip, clip_out)

    def test_mask_all_ones(self):
        clip = _make_clip()
        _, mask = simulate_missing_frames(clip, 0.0, seed=0)
        assert mask.shape == (32,)
        assert mask.sum().item() == 32
        assert (mask == 1).all()


# ---------------------------------------------------------------------------
# 2. Various missing percentages — verify frame counts
# ---------------------------------------------------------------------------

class TestMissingPercentages:
    @pytest.mark.parametrize("pct", [10.0, 25.0, 50.0, 75.0])
    def test_num_missing_frames(self, pct):
        T = 32
        clip = _make_clip(T=T)
        clip_out, mask = simulate_missing_frames(clip, pct, seed=42)
        expected = _expected_num_missing(T, pct)
        actual_missing = (mask == 0).sum().item()
        assert actual_missing == expected, (
            f"pct={pct}: expected {expected} missing frames, got {actual_missing}"
        )

    @pytest.mark.parametrize("pct", [10.0, 25.0, 50.0, 75.0])
    def test_output_shape_preserved(self, pct):
        clip = _make_clip()
        clip_out, mask = simulate_missing_frames(clip, pct, seed=42)
        assert clip_out.shape == clip.shape
        assert mask.shape == (clip.shape[1],)


# ---------------------------------------------------------------------------
# 3. 100% missing — all frames zeroed, mask all zeros
# ---------------------------------------------------------------------------

class TestFullyMissing:
    def test_clip_all_zeros(self):
        clip = _make_clip()
        clip_out, mask = simulate_missing_frames(clip, 100.0, seed=0)
        assert (clip_out == 0).all()

    def test_mask_all_zeros(self):
        clip = _make_clip()
        _, mask = simulate_missing_frames(clip, 100.0, seed=0)
        assert mask.shape == (32,)
        assert mask.sum().item() == 0
        assert (mask == 0).all()


# ---------------------------------------------------------------------------
# 4. Mask correctness — zeroed frames match mask==0 positions
# ---------------------------------------------------------------------------

class TestMaskCorrectness:
    @pytest.mark.parametrize("pct", [10.0, 25.0, 50.0, 75.0])
    def test_zero_frames_match_mask(self, pct):
        clip = _make_clip()
        # Use a clip with all-positive values so zero-fill is detectable
        clip = clip.abs() + 1.0
        clip_out, mask = simulate_missing_frames(clip, pct, seed=7)
        T = clip.shape[1]
        for t in range(T):
            frame_is_zero = (clip_out[:, t, :, :] == 0).all().item()
            if mask[t].item() == 0:
                assert frame_is_zero, f"Frame {t} has mask=0 but is not zeroed"
            else:
                assert not frame_is_zero, f"Frame {t} has mask=1 but is zeroed"


# ---------------------------------------------------------------------------
# 5. Reproducibility — same seed produces same result
# ---------------------------------------------------------------------------

class TestReproducibility:
    def test_same_seed_same_output(self):
        clip = _make_clip()
        out1, mask1 = simulate_missing_frames(clip, 50.0, seed=123)
        out2, mask2 = simulate_missing_frames(clip, 50.0, seed=123)
        assert torch.equal(out1, out2)
        assert torch.equal(mask1, mask2)

    def test_different_seed_different_output(self):
        clip = _make_clip()
        _, mask1 = simulate_missing_frames(clip, 50.0, seed=1)
        _, mask2 = simulate_missing_frames(clip, 50.0, seed=999)
        # With 50% of 32 frames, different seeds should almost certainly
        # select different indices (probability of identical ≈ 1/C(32,16))
        assert not torch.equal(mask1, mask2)


# ---------------------------------------------------------------------------
# 6. Input preservation — original tensor must not be modified
# ---------------------------------------------------------------------------

class TestInputPreservation:
    def test_original_clip_untouched(self):
        clip = _make_clip()
        original = clip.clone()
        simulate_missing_frames(clip, 50.0, seed=0)
        assert torch.equal(clip, original), "Original clip was modified in-place"


# ---------------------------------------------------------------------------
# 7. Invalid inputs
# ---------------------------------------------------------------------------

class TestInvalidInputs:
    def test_non_tensor_raises_type_error(self):
        with pytest.raises(TypeError):
            simulate_missing_frames(np.zeros((3, 32, 8, 8)), 25.0)

    def test_wrong_dimensions_raises_value_error(self):
        with pytest.raises(ValueError):
            simulate_missing_frames(torch.rand(3, 32, 8), 25.0)  # 3-D

    def test_5d_tensor_raises_value_error(self):
        with pytest.raises(ValueError):
            simulate_missing_frames(torch.rand(1, 3, 32, 8, 8), 25.0)  # 5-D

    def test_zero_temporal_length_raises_value_error(self):
        with pytest.raises(ValueError):
            simulate_missing_frames(torch.rand(3, 0, 8, 8), 25.0)

    def test_negative_percentage_raises_value_error(self):
        clip = _make_clip()
        with pytest.raises(ValueError):
            simulate_missing_frames(clip, -1.0)

    def test_over_100_percentage_raises_value_error(self):
        clip = _make_clip()
        with pytest.raises(ValueError):
            simulate_missing_frames(clip, 101.0)
