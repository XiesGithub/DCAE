"""Synthetic CPU checks for the S05 encoder gate, independent of any checkpoint."""

import torch
from torch.nn import functional as F

from models.spectral import SpectralAttention


def check_spectral():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        attention = SpectralAttention(4)
        noise = (2 * torch.rand(16, 16) - 1) / 255

    # G and B tie for the strongest channel, so only R can drive the gate.
    ramp = torch.linspace(-1, 1, 16).expand(16, -1)
    bright = 0.5 + 0.25 * ramp
    flat = torch.full_like(ramp, 0.125)
    zero = torch.zeros_like(flat)
    red = torch.stack([zero, flat, flat + noise, flat + 0.1 * ramp, bright, zero])
    green = bright.repeat(len(red), 1, 1)
    green[-1].zero_()
    rgb = torch.stack([red, green, green], dim=1)
    x = F.interpolate(rgb, scale_factor=2, mode="nearest").requires_grad_()
    f = 1 + 0.5 * torch.stack([ramp, -ramp, ramp.T, ramp])
    f = f.repeat(len(red), 1, 1, 1).requires_grad_()
    chroma = red[1] - rgb[1].mean(0)
    naive = F.cosine_similarity((chroma - chroma.mean()).flatten(), ramp.flatten(), dim=0).abs()
    if naive < 0.99:
        raise ValueError("The flat red channel should induce a strong spurious correlation")

    with torch.no_grad():
        torch.testing.assert_close(attention(x, f), f, atol=0, rtol=0)
        # Force an active gate, including one negative gain adjustment.
        attention.gate[-1].bias.copy_(torch.tensor([8., 8., 8., -8.]))
    out = attention(x, f)
    delta = (out / f - 1).detach()
    torch.testing.assert_close(delta[[0, 1, 4, 5]], torch.zeros_like(delta[[0, 1, 4, 5]]),
                               atol=0, rtol=0)
    a, b, orthogonal, negative = delta[3, :, 0, 0]
    if not (a > 0.05 and abs(a - b) < 1e-6 and abs(orthogonal) < 1e-6 and negative < -0.05):
        raise ValueError("Unexpected spatial association or gate direction")
    if delta[2].abs().max() > 0.002 or delta.abs().max() > 0.5 / 3:
        raise ValueError("Excessive response to noise or unbounded gain")
    with torch.no_grad():
        pad, half = (4, 2, 2, 4), (2, 1, 1, 2)
        padded = attention(F.pad(x, pad), F.pad(f, half), pad)
        torch.testing.assert_close(padded, F.pad(out, half))

    out.square().mean().backward()
    if not all(t.grad is not None and torch.isfinite(t.grad).all()
               for t in (x, f, *attention.parameters())):
        raise FloatingPointError("Invalid spectral gradients")
    return dict(initial_identity=True, padding_invariant=True, gradients_finite=True,
                flat_naive_correlation=naive.item(), flat_gain_delta=delta[1].abs().max().item(),
                noise_gain_delta=delta[2].abs().max().item(), texture_gain_delta=a.item(),
                orthogonal_gain_delta=orthogonal.item())
