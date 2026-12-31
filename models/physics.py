"""Local and global optical proxies computed from decoded hyperprior features."""

import torch
from torch import nn


def optical_fields(distance, water):
    """B×1×H×W relative distance and B×6 normalized image-level conditions."""
    attenuation, ambient = water[:, :, None, None].chunk(2, dim=1)
    transmission = torch.exp(-(0.25 + 2.25 * attenuation) * distance)
    backscatter = ambient * (1 - torch.exp(-1.5 * distance))
    return dict(distance=distance, water=water, transmission=transmission, backscatter=backscatter)


class PhysicsHead(nn.Module):
    """Predict once per image, independently of y slices, depth files and RGB."""

    def __init__(self, in_channels, hidden=48):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1),
            nn.GroupNorm(6, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.local = nn.Conv2d(hidden, 1, 1)
        self.global_water = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(hidden, 6))

    def forward(self, hyper):
        features = self.features(hyper)
        distance = self.local(features).sigmoid()
        water = self.global_water(features).sigmoid()
        return optical_fields(distance, water)


class QueryFiLM(nn.Module):
    """Bounded residual gain and bias for each projected dictionary query."""

    def __init__(self, channels):
        super().__init__()
        self.affine = nn.Conv2d(1 + 3 + 3 + 6, 2 * channels, 1)
        # Identity at initialization. No second zero gate blocking the first update.
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, fields):
        d = fields["distance"]
        water = fields["water"][:, :, None, None].expand(-1, -1, *d.shape[-2:])
        condition = torch.cat([d, fields["transmission"], fields["backscatter"], water], dim=1)
        residual = 0.25 * self.affine(2 * condition - 1).tanh()
        return residual.chunk(2, dim=1)


class DictionaryFiLM(nn.Module):
    """Image-wise K gain, V gain and V bias, shared across dictionary atoms."""

    def __init__(self, channels):
        super().__init__()
        self.affine = nn.Linear(6, 3 * channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, water):
        # [B, 1, C] per term. A common key bias would cancel in softmax.
        residual = 0.25 * self.affine(2 * water - 1).tanh()
        return residual.unsqueeze(1).chunk(3, dim=-1)
