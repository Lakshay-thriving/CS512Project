# Missing frames and EF Mamba

`src/missing_frames.py` provides `make_mask`, `position_mask`, `apply_mask`, and
`save_masks`. The existing percentage-based helper is retained for compatibility.
New masks use ratios 0..1 and True for observed frames. At 32 frames, 10% means
3 missing frames (actual ratio 9.375%). An entirely missing input is rejected.

Use removal as the main comparison: both the frozen video baseline and Mamba
receive exactly the same shortened clip. Group examples by retained length to
batch them, or evaluate each clip separately. Do not give padding frames to the
baseline as if they were real observations. The Mamba forward method also accepts
padded batches with a boolean observation mask and original clip positions.

```python
import torch
from src.missing_frames import make_mask, apply_mask
from src.mamba_ef import MambaEF

# raw_clip: C,T,H,W float pixels, before dataset normalization
mask = make_mask(raw_clip.shape[1], .25, pattern="block", seed=42)
short_clip, times = apply_mask(raw_clip, mask, mode="remove")
# Apply the same saved training-set normalization to both models here.
model = MambaEF(pretrained=True).to(short_clip.device)
ef = model(short_clip[None], times=times[None])  # one EF value
loss = torch.nn.functional.mse_loss(ef, target_ef.reshape(1))
loss.backward()
```

Pretrained=True downloads ImageNet ResNet-18 weights; default False works offline.
The model consumes consistently normalized RGB clips. It uses PyTorch operations
only, so no mamba-ssm/CUDA extension installation is required. The Python scan is
intended for short 32-frame clips; it is not an optimized fused Mamba kernel.

The temporal block is a Mamba-style selective SSM: input-dependent B, C and step
size, negative diagonal A, causal depthwise convolution, output gating and a
residual path. The proposed modification multiplies state decay time by the gap
between observed frames and learns a gap-dependent gate on the incoming write.
This is a research hypothesis, not an established performance improvement.
`MambaEF(gap_aware=False)` provides an ablation of both gap modifications.
Missing frames are excluded before encoding, convolution, and pooling. Thus the
mask-aware model intentionally ignores filled pixels; compare the filling modes
with an additional no-mask ablation if studying dependence on synthetic pixels.

For fair evaluation save masks once with `save_masks`, reuse the JSON for both
models, and persist the same source-video clip start and stride alongside each
clip ID. Use exactly those clips for complete and incomplete predictions.
Position experiments require ED/ES indices mapped into that sampled clip. Never
pass raw video frame numbers as clip indices. `position_mask` checks ED-before-ES
ordering; clips lacking both traced phases must be excluded and counted. Its
post-ES diastole center is explicitly halfway from ES to the clip end. Centered
blocks shift inward near boundaries to preserve the requested number of frames.

Training should mix complete clips and random/block masks at the specified
ratios, using the official TRAIN split; select checkpoints on VAL only. This
change implements the corruption and model components, not a trained Mamba
checkpoint or an experiment result. Baseline training is not restarted.

Architecture reference: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py
