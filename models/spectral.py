"""Encoder-only spectral attenuation prior for RGB images in [0, 1]."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpectralAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * channels, channels // 4), nn.GELU(),
            nn.Linear(channels // 4, channels),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    @staticmethod
    def reliability(rgb):
        """Use the observed channel before subtracting brightness.

        A missing channel can have a large chroma variance (C = -M). Require
        spatial energy surviving a 3x3 mean, relative to both raw energy and
        a noise floor that grows with the brightness contrast.
        """
        raw = rgb.var((2, 3), unbiased=False)
        smooth = F.avg_pool2d(rgb, 3, stride=1, padding=1, count_include_pad=False)
        structure = smooth.var((2, 3), unbiased=False)
        brightness = rgb.mean(1, keepdim=True).var((2, 3), unbiased=False)
        return structure.minimum(raw) / (raw + (2 / 255) ** 2 + 0.01 * brightness)

    def forward(self, x, features, padding=None):
        # Discard codec padding and any partial 2x2 cells for the statistics.
        # A black frame would give even a nonzero constant channel variance.
        left, right, top, bottom = padding or (0, 0, 0, 0)
        h, w = x.shape[-2] - bottom, x.shape[-1] - right
        y0, x0 = (top + 1) // 2, (left + 1) // 2
        if h // 2 <= y0 or w // 2 <= x0:
            return features
        mu = x[:, :, top:h, left:w].mean((2, 3))
        strongest = mu.amax(1, keepdim=True)
        prior = (strongest - mu) / (strongest + 1e-6)
        rgb = F.avg_pool2d(x[:, :, 2*y0:h, 2*x0:w], 2)
        chroma = (rgb - rgb.mean(1, keepdim=True)).flatten(2)
        f = features[:, :, y0:h//2, x0:w//2].flatten(2)
        gap = f.mean(2, keepdim=True)
        # RMS floors independent of the number of pixels. In particular,
        # tiny chromatic fluctuations must not be scaled to unit evidence.
        root_n = math.sqrt(f.size(2))
        f = F.normalize(f - gap, dim=2, eps=root_n * 1e-5)
        c = F.normalize(chroma - chroma.mean(2, keepdim=True), dim=2, eps=root_n / 255)
        correlation = torch.bmm(f, c.transpose(1, 2)).abs().clamp_max(1)
        score = torch.bmm(correlation, (prior * self.reliability(rgb)).unsqueeze(2)).squeeze(2)
        gate = self.gate(torch.cat([gap.squeeze(2), score], dim=1)).tanh()
        gain = 1 + 0.5 * (score / 3) * gate
        return features * gain[:, :, None, None]
