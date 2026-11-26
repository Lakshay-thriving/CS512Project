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


def make_mask(length, ratio, pattern="random", seed=0, center=None):
    """True = observed. ratio is 0..1; center is an index in the sampled clip."""
    if length < 1 or not 0 <= ratio < 1:
        raise ValueError("Need length >= 1 and 0 <= ratio < 1")
    count = min(round(length * ratio), length - 1)
    rng = np.random.default_rng(seed)
    mask = torch.ones(length, dtype=torch.bool)
    if pattern == "random":
        indices = rng.choice(length, count, replace=False)
    elif pattern == "block":
        if center is not None and not 0 <= center < length:
            raise ValueError("center must be within the sampled clip")
        start = (int(rng.integers(length - count + 1)) if center is None
                 else max(0, min(length - count, round(center) - count // 2)))
        indices = np.arange(start, start + count)
    else:
        raise ValueError("pattern must be random or block")
    mask[indices] = False
    return mask


def apply_mask(clip, mask, mode="remove"):
    """Apply to raw float pixels BEFORE normalization. Return clip and original indices.

    clip: C,T,H,W. For fixed-length modes the mask remains valid; for removal,
    pass an all-True mask and returned original indices to the temporal model.
    Leading repetition gaps use the first observed frame. Interpolation clamps
    to the nearest observed frame at either endpoint.
    """
    mask = torch.as_tensor(mask, device=clip.device, dtype=torch.bool)
    if clip.ndim != 4 or mask.shape != (clip.shape[1],) or not mask.any():
        raise ValueError("Expected C,T,H,W clip and matching mask with an observed frame")
    indices = torch.arange(len(mask), device=clip.device)
    observed = indices[mask]
    if mode == "remove":
        return clip[:, mask].clone(), observed
    result = clip.clone()
    if mode == "zero":
        result[:, ~mask] = 0
    elif mode in ("repeat", "interpolate"):
        if not clip.is_floating_point():
            raise ValueError("Use floating point pixels for filling")
        for t in indices[~mask].tolist():
            left = observed[observed <= t]
            right = observed[observed >= t]
            a = int(left[-1]) if len(left) else int(observed[0])
            b = int(right[0]) if len(right) else int(observed[-1])
            alpha = (t - a) / (b - a) if b != a and mode == "interpolate" else 0
            result[:, t] = (1 - alpha) * clip[:, a] + alpha * clip[:, b]
    else:
        raise ValueError("mode must be remove, zero, repeat or interpolate")
    return result, indices


def save_masks(path, clip_ids, length=32, seed=0):
    """Persist identical random/block test masks for both models. IDs identify clips,
    not just videos: include the clip start/stride when constructing each ID.
    """
    import hashlib
    import json
    masks = {}
    for clip_id in clip_ids:
        masks[clip_id] = {}
        for pattern in ("random", "block"):
            for ratio in (0, .1, .25, .5, .75):
                key = f"{pattern}:{ratio}"
                digest = hashlib.sha256(f"{seed}:{clip_id}:{key}".encode()).digest()
                local_seed = int.from_bytes(digest[:8], "little")
                masks[clip_id][key] = make_mask(length, ratio, pattern, local_seed).tolist()
    with open(path, "w") as stream:
        json.dump({"length": length, "seed": seed, "masks": masks}, stream, indent=2)


def position_mask(length, ratio, position, ed, es):
    """ED/ES are positions within the sampled clip, supplied from tracings.

    Requires a clip spanning ED then ES. Diastole is defined here as the
    midpoint between ES and the clip end (not an inferred next ED).
    Clips that cannot include both traced phases must be reported/excluded.
    """
    if not 0 <= ed < es < length:
        raise ValueError("Need an ED-before-ES clip containing both traced positions")
    centers = {"ed": ed, "es": es, "systole": (ed + es) / 2,
               "diastole": (es + length - 1) / 2}
    if position not in centers:
        raise ValueError("position must be ed, es, systole or diastole")
    if position == "diastole" and es == length - 1:
        raise ValueError("No post-ES frames in this clip")
    return make_mask(length, ratio, "block", center=centers[position])
