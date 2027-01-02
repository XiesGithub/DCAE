"""E01 full-frame likelihood selection and disk-backed DCAE rANS measurements."""

import csv
import hashlib
import math
import time
from contextlib import contextmanager

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision.transforms.functional import to_pil_image, to_tensor

from usod.codec import codec, load_model
from usod.records import read, sha256, write_json


HEADER_BYTES = 12
CHANNELS = ("psnr_r", "psnr_g", "psnr_b")
METRICS = ("bpp", "y_bpp", "z_bpp", "psnr", *CHANNELS, "ms_ssim", "mse", "rd")


@contextmanager
def _codec_mode():
    # The historical bitstreams use the non-cuDNN FP32 inference path.
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_tf32
    try:
        matmul.allow_tf32 = False
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
            yield
    finally:
        matmul.allow_tf32 = previous


def _input(path, device):
    with Image.open(path) as image:
        x = to_tensor(image.convert("RGB"))[None].to(device)
    return x, *codec.pad(x, 128)


def _rgb8(decoded, padding, x):
    cropped = codec.crop(decoded, padding)
    if cropped.shape != x.shape or not torch.isfinite(decoded).all():
        raise ValueError("Invalid full-frame reconstruction")
    # Match S01/S06 truncation to uint8 before any quality metric.
    return to_tensor(to_pil_image(cropped[0].clamp(0, 1).cpu()))[None].to(x.device)


def _mean(rows, keys):
    if not rows:
        raise ValueError("Empty evaluation manifest")
    result = {k: math.fsum(float(r[k]) for r in rows) / len(rows) for k in keys}
    for k, value in result.items():
        if k in CHANNELS and value == math.inf:
            result[k] = None
        elif not math.isfinite(value):
            raise FloatingPointError(f"Invalid evaluation metrics {result}")
    return dict(count=len(rows), **result)


def _estimate_image(model, x, padded, padding, cfg):
    pred = model(padded, padding=padding)
    y = _rgb8(pred["x_hat"], padding, x)
    mse = (x - y).square().mean().item()
    pixels = x.size(-2) * x.size(-1)
    y_bpp, z_bpp = (-pred["likelihoods"][k].log2().sum(dtype=torch.float64).item() / pixels
                    for k in ("y", "z"))
    bpp = y_bpp + z_bpp + 8 * HEADER_BYTES / pixels
    return pred["x_hat"].clamp(0, 1), dict(
        y_bpp=y_bpp, z_bpp=z_bpp, bpp=bpp, mse=mse, loss=bpp + cfg["lmbda"] * 255**2 * mse
    )


def estimate(model, paths, cfg):
    """Score each padded image individually, normalizing by its original area."""
    rows = []
    modes = [(module, module.training) for module in model.modules()]
    try:
        with _codec_mode():
            model.eval()
            for i, path in enumerate(paths, 1):
                _, row = _estimate_image(model, *_input(path, model.dt.device), cfg)
                rows.append(row)
                if i % 100 == 0:
                    print(f"Full-frame likelihood {i}/{len(paths)}")
    finally:
        for module, mode in modes:
            module.training = mode
    return _mean(rows, ("loss", "bpp", "y_bpp", "z_bpp", "mse"))


def _load(checkpoint, device):
    model = load_model(checkpoint).to(device).eval()
    model.update(force=True)
    return model


def _encode(model, padded, padding, hw, path, out):
    encoded = model.compress(padded, padding=padding)
    codec.save_bin(encoded["strings"], hw, path.name, out)
    stream = out / "bin" / path.with_suffix(".bin").name
    strings, shape, saved_pad = codec.read_bin(stream)
    y, z = (len(s[0]) for s in strings)
    if (strings != encoded["strings"] or tuple(shape) != tuple(encoded["shape"])
            or padding != saved_pad or min(y, z) <= 0 or stream.stat().st_size != HEADER_BYTES + y + z):
        raise ValueError(f"File and encoder disagree for {path}")
    return stream, strings, shape, saved_pad, y, z


def _round_trip(encoder, decoder, path, out, cfg, *, verify=False):
    x, padded, padding = _input(path, encoder.dt.device)
    h, w = x.shape[-2:]
    stream, strings, shape, pad, y_bytes, z_bytes = _encode(
        encoder, padded, padding, (h, w), path, out
    )
    decoded = decoder.decompress(strings, shape)["x_hat"]
    y = _rgb8(decoded, pad, x)
    mse = (x - y).square().mean().item()
    size = stream.stat().st_size
    bpp = 8 * size / (h * w)
    rd = bpp + cfg["lmbda"] * 255**2 * mse
    if verify:
        other = _encode(decoder, padded, padding, (h, w), path, out / "repeat")[0]
        if stream.read_bytes() != other.read_bytes():
            raise ValueError(f"Independent encoders disagree for {path}")
        pred, estimate_row = _estimate_image(encoder, x, padded, padding, cfg)
        if (not torch.equal(decoded.contiguous().view(torch.uint8), pred.contiguous().view(torch.uint8))
                or mse != estimate_row["mse"]):
            raise ValueError(f"Forward and independent rANS reconstruction disagree for {path}")
        return dict(image=path.name, exact_decode=True, identical_bytes=True, y_bytes=y_bytes,
                    z_bytes=z_bytes, stream_sha256=sha256(stream), estimate=estimate_row, rd=rd)

    # The historical channel scores are computed from exact uint8 squared errors.
    error = (x * 255).round() - (y * 255).round()
    channel_sse = error.square().sum((0, 2, 3), dtype=torch.float64).tolist()
    # Preserve an exact channel as CSV 'inf' and JSON null for its mean.
    r, g, b = (10 * math.log10(255**2 * h * w / s) if s else "inf" for s in channel_sse)
    return dict(image=path.name, width=w, height=h, bitstream_bytes=size, bpp=bpp,
                y_bpp=8 * y_bytes / (h * w), z_bpp=8 * z_bytes / (h * w),
                psnr=-10 * math.log10(mse), psnr_r=r, psnr_g=g, psnr_b=b,
                ms_ssim=ms_ssim(x, y, data_range=1).item(), mse=mse, rd=rd)


def verify_codec(checkpoint, path, out, cfg, *, device="cuda"):
    """Decode from disk with a second strict load and compare raw float bits."""
    with _codec_mode():
        return _round_trip(_load(checkpoint, device), _load(checkpoint, device),
                           path, out, cfg, verify=True)


def evaluate(checkpoint, paths, out, cfg, *, device="cuda"):
    """Measure a fixed checkpoint in manifest order. Resume verified complete chunks."""
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.json"
    names = [p.name for p in paths]
    if not names or len(set(names)) != len(names):
        raise ValueError("Empty or duplicate evaluation images")
    identity = dict(checkpoint_sha256=sha256(checkpoint), lmbda=cfg["lmbda"],
                    manifest_sha256=hashlib.sha256("".join(n + "\n" for n in names).encode()).hexdigest())
    state = read(progress) if progress.exists() else dict(identity=identity, rows=[], hashes=[])
    rows, hashes = state["rows"], state["hashes"]
    if (state["identity"] != identity or len(rows) != len(hashes)
            or [r["image"] for r in rows] != names[:len(rows)]):
        raise ValueError(f"Incompatible evaluation in {out}")
    for path, digest in zip(paths, hashes):
        if sha256(out / "bin" / path.with_suffix(".bin").name) != digest:
            raise ValueError(f"Changed stream for {path} in {out}")
    if len(rows) < len(paths):
        start = time.monotonic()
        with _codec_mode():
            encoder, decoder = _load(checkpoint, device), _load(checkpoint, device)
            for path in paths[len(rows):]:
                rows.append(_round_trip(encoder, decoder, path, out, cfg))
                hashes.append(sha256(out / "bin" / path.with_suffix(".bin").name))
                if len(rows) == 1 or len(rows) % 50 == 0 or len(rows) == len(paths):
                    write_json(progress, state)
                    print(f"{out} {len(rows)}/{len(paths)} elapsed={time.monotonic()-start:.1f}s")
    summary = dict(**identity, **_mean(rows, METRICS), bpp_type="actual_file", checkpoint=str(checkpoint))
    report = out / "metrics_per_image.csv"
    tmp = report.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("image", "width", "height", "bitstream_bytes", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(report)
    write_json(out / "metrics_summary.json", summary)
    print(summary)
    return summary
