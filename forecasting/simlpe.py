"""siMLPe forecaster adapted to this project's joint layouts and window lengths.

Port of "Back to MLP: A Simple Baseline for Human Motion Prediction" (Guo et al., WACV 2023;
https://github.com/dulucas/siMLPe, MIT licence). It keeps the published structure:

1. flatten each frame to D = joints * 3 coordinates and take a DCT over the observed frames;
2. a spatial fully connected layer (D -> D);
3. `layers` blocks, each a temporal fully connected layer (T -> T) followed by a LayerNorm over
   the D channels, wrapped in a residual connection; there are no activation functions;
4. a spatial fully connected layer (D -> D), the inverse DCT, and the first `future` frames are
   added to the last observed pose, so the network predicts offsets from that pose.

The output layer and every block start with near-zero weights (xavier gain 1e-8), so the
untrained model reproduces the zero-velocity baseline. Training uses the published loss:
mean joint position error plus mean joint velocity error.

Differences from the upstream AMASS recipe are deliberate: inputs keep global orientation and the
subject's own body shape, every source is resampled to 30 Hz, and checkpoints are selected on a
validation split. The temporal blocks are tied to `past`, the two spatial layers to `joints`;
keep `past` fixed if those blocks are to be reused when fine-tuning on another joint layout.
"""
import math

import numpy as np
import torch
from torch import nn


def dct_matrices(n):
    """Orthonormal DCT-II matrix and its inverse (transpose), shape (n, n)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.sqrt(2 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] /= np.sqrt(2)
    m = torch.tensor(m, dtype=torch.float32)
    return m, m.t().contiguous()


class ChannelNorm(nn.Module):
    """LayerNorm over the channel axis of (batch, channels, time), as upstream `LN`."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.alpha + self.beta


class TemporalBlock(nn.Module):
    def __init__(self, channels, frames):
        super().__init__()
        self.fc = nn.Linear(frames, frames)
        self.norm = ChannelNorm(channels)
        nn.init.xavier_uniform_(self.fc.weight, gain=1e-8)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return x + self.norm(self.fc(x))


class SiMLPe(nn.Module):
    """Input (batch, past, joints, 3) -> output (batch, future, joints, 3), root-relative meters."""

    def __init__(self, past=30, future=15, joints=14, layers=48):
        super().__init__()
        if future > past:
            raise ValueError('siMLPe needs past >= future: outputs are read from the input-length DCT')
        self.past, self.future, self.joints, self.layers = past, future, joints, layers
        channels = joints * 3
        dct, idct = dct_matrices(past)
        self.register_buffer('dct', dct)
        self.register_buffer('idct', idct)
        self.fc_in = nn.Linear(channels, channels)
        self.blocks = nn.Sequential(*[TemporalBlock(channels, past) for _ in range(layers)])
        self.fc_out = nn.Linear(channels, channels)
        nn.init.xavier_uniform_(self.fc_out.weight, gain=1e-8)
        nn.init.zeros_(self.fc_out.bias)

    def config(self):
        return dict(architecture='simlpe', past=self.past, future=self.future,
                    joints=self.joints, layers=self.layers)

    def forward(self, x):
        b = x.shape[0]
        if x.shape[1:] != (self.past, self.joints, 3):
            raise ValueError(f'Expected (batch, {self.past}, {self.joints}, 3), got {tuple(x.shape)}')
        flat = x.reshape(b, self.past, -1)
        h = self.fc_in(torch.matmul(self.dct, flat))          # (b, T, D)
        h = self.blocks(h.transpose(1, 2)).transpose(1, 2)     # temporal mixing on (b, D, T)
        h = torch.matmul(self.idct, self.fc_out(h))            # back to time, (b, T, D)
        out = h[:, :self.future] + flat[:, -1:]
        return out.reshape(b, self.future, self.joints, 3)


def simlpe_loss(pred, target):
    """Upstream loss: mean per-joint position error + mean per-joint velocity error (meters)."""
    position = (pred - target).norm(dim=-1).mean()
    velocity = ((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])).norm(dim=-1).mean()
    return position + velocity


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def lr_at(step, total, base=3e-4, final=1e-5, drop_fraction=100 / 115):
    """Upstream AMASS schedule: base rate, then the final rate after 100k of 115k iterations."""
    return base if step < math.floor(total * drop_fraction) else final
