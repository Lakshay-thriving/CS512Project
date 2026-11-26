"""Small pure-PyTorch Mamba-style selective SSM for EF regression.

Research variant, not the official fused Mamba implementation. Input-dependent
B, C, delta, causal depthwise convolution, gating, and a diagonal state scan.
Innovation to evaluate: elapsed-time decay + learned gap-dependent write gate.
Missing tokens are removed internally so synthetic pixels cannot update the state.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torchvision.models import resnet18, ResNet18_Weights


class GapMambaBlock(nn.Module):
    def __init__(self, width=128, state_size=16, gap_aware=True, identity_unit_gap=False):
        super().__init__()
        self.gap_aware = gap_aware
        self.identity_unit_gap = identity_unit_gap
        self.norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, 2 * width)
        self.conv = nn.Conv1d(width, width, 3, padding=2, groups=width)
        self.select = nn.Linear(width, width + 2 * state_size)
        self.log_a = nn.Parameter(torch.arange(1, state_size + 1).float().log().repeat(width, 1))
        self.skip = nn.Parameter(torch.ones(width))
        self.gap_gate = nn.Linear(1, width)
        self.output = nn.Linear(width, width)
        self.state_size = state_size
        with torch.no_grad():
            self.select.bias[:width].fill_(-3)

    def forward(self, x, gaps, valid):
        u, gate = self.input(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2))
        delta, b, c = torch.split(self.select(u), [x.shape[-1], self.state_size, self.state_size], dim=-1)
        delta = F.softplus(delta)
        state = u.new_zeros(x.shape[0], x.shape[2], self.state_size)
        a = -self.log_a.exp()
        outputs = []
        for t in range(x.shape[1]):
            gap = gaps[:, t:t+1] if self.gap_aware else torch.ones_like(gaps[:, t:t+1])
            # Extra elapsed time decays the state but does not invent extra observations.
            decay = torch.exp(delta[:, t, :, None] * gap[..., None] * a)
            trust = (torch.sigmoid(self.gap_gate(torch.log(gap)))
                     if self.gap_aware else 1.0)
            if self.gap_aware and self.identity_unit_gap:
                trust = torch.where(gap <= 1, torch.ones_like(trust), trust)
            write = delta[:, t, :, None] * b[:, t, None, :] * u[:, t, :, None]
            candidate = decay * state + write * (trust[..., None] if self.gap_aware else trust)
            state = torch.where(valid[:, t, None, None], candidate, state)
            y = (state * c[:, t, None, :]).sum(-1) + self.skip * u[:, t]
            outputs.append(y * F.silu(gate[:, t]))
        y = x + self.output(torch.stack(outputs, dim=1))
        return y * valid[..., None]


class MambaEF(nn.Module):
    def __init__(self, width=128, state_size=16, depth=2, pretrained=False,
                 gap_aware=True, identity_unit_gap=False):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Linear(512, width)
        self.blocks = nn.ModuleList([GapMambaBlock(width, state_size, gap_aware,
                                                   identity_unit_gap) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(.2), nn.Linear(width, 1))
        nn.init.constant_(self.head[-1].bias, 55.6)

    def forward(self, video, mask=None, times=None):
        """video B,C,T,H,W; mask B,T; times B,T in original CLIP steps.

        Use times=[0,1,4,5] for observations with two omitted clip positions.
        Normalize pixels consistently for both models outside this function.
        Returns EF in percentage points, shape B. All-missing clips are rejected.
        """
        batch, channels, length, height, width = video.shape
        if mask is None:
            mask = torch.ones(batch, length, dtype=torch.bool, device=video.device)
        mask = mask.to(device=video.device, dtype=torch.bool)
        if mask.shape != (batch, length) or not mask.any(dim=1).all():
            raise ValueError("Each clip needs at least one observed frame")
        if times is None:
            times = torch.arange(length, device=video.device).expand(batch, -1)
        times = times.to(device=video.device, dtype=video.dtype)
        if times.shape != mask.shape:
            raise ValueError("times must have shape B,T")
        frames = video.permute(0, 2, 1, 3, 4)[mask]
        features = self.encoder(frames)
        sizes = mask.sum(1).tolist()
        x = pad_sequence(features.split(sizes), batch_first=True)
        time_lists = [times[i, mask[i]] for i in range(batch)]
        if any((t[1:] <= t[:-1]).any() for t in time_lists):
            raise ValueError("Observed times must be strictly increasing")
        gaps = pad_sequence([torch.cat((t.new_ones(1), t[1:] - t[:-1])) for t in time_lists],
                            batch_first=True, padding_value=1)
        valid = torch.arange(x.shape[1], device=x.device)[None] < mask.sum(1)[:, None]
        for block in self.blocks:
            x = block(x, gaps, valid)
        pooled = x.sum(1) / mask.sum(1, keepdim=True)
        return self.head(pooled).squeeze(-1)
