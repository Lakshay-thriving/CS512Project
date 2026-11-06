import torch
import numpy as np
from typing import Tuple, Optional

def simulate_missing_frames(
    clip: torch.Tensor,
    missing_percentage: float,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate missing frames in a video clip.

    Parameters
    ----------
    clip : torch.Tensor
        Tensor of shape ``(C, T, H, W)`` where ``T`` is the temporal length
        (expected to be 32 for the EchoNet‑Dynamic pipeline).
    missing_percentage : float
        Percentage of frames to mark as missing. Must be between 0 and 100
        inclusive. The number of missing frames is computed as ``round(T *
        missing_percentage / 100)``.
    seed : int | None, optional
        Random seed for reproducible selection. If ``None`` a new random
        generator is used.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(clip_out, mask)`` where ``clip_out`` has the same shape as the input
        and missing frames are replaced by all‑zero tensors, and ``mask`` is a
        1‑D integer tensor of length ``T`` containing ``1`` for available frames
        and ``0`` for missing frames.
    """
    if not isinstance(clip, torch.Tensor):
        raise TypeError("clip must be a torch.Tensor")
    if clip.ndim != 4:
        raise ValueError(f"clip must have 4 dimensions (C, T, H, W); got shape {clip.shape}")
    C, T, H, W = clip.shape
    if T == 0:
        raise ValueError("Temporal dimension T of clip is zero")
    if not (0.0 <= missing_percentage <= 100.0):
        raise ValueError("missing_percentage must be between 0 and 100")

    # Number of frames to remove, rounded to nearest integer
    num_missing = int(round(T * missing_percentage / 100.0))
    # Clamp to valid range
    num_missing = max(0, min(num_missing, T))

    # Initialise mask with ones (available)
    mask = torch.ones(T, dtype=torch.int8, device=clip.device)
    if num_missing == 0:
        return clip.clone(), mask
    if num_missing == T:
        mask.zero_()
        return torch.zeros_like(clip), mask

    rng = np.random.default_rng(seed)
    missing_indices = rng.choice(T, size=num_missing, replace=False)
    mask[missing_indices] = 0
    # Create output clip by zero‑filling the selected frames
    clip_out = clip.clone()
    # Set missing frames to zero across all channels, height, width
    clip_out[:, missing_indices, :, :] = 0.0
    return clip_out, mask
