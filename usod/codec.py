"""File-based USOD evaluation with the original DCAE bitstream format."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision.transforms.functional import to_pil_image, to_tensor

import compress_and_decompress as codec
from models import DCAE
from usod.records import sha256, write_json

METRICS = ("bpp", "psnr", "ms_ssim")


def images(cfg, split):
    folder = Path(cfg["dataset"]).expanduser() / split / "images"
    paths = sorted(folder.glob("*.png"))
    if len(paths) != cfg[split + "_count"]:
        raise ValueError(f"Unexpected image count in {folder}: {len(paths)}")
    return paths


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    weights = state["state_dict"]
    model = DCAE.from_state_dict(weights)
    print(
        f"Strict load {path}, epoch={state.get('epoch')}, keys={len(weights)}, "
        f"parameters={sum(p.numel() for p in model.parameters())}"
    )
    return model


@torch.no_grad()
def round_trip(model, path, out, *, timed=False):
    with Image.open(path) as image:
        x = to_tensor(image.convert("RGB")).unsqueeze(0).cuda()
    h, w = x.shape[-2:]
    padded, padding = codec.pad(x, 128)
    timings = {}
    if timed:
        torch.cuda.synchronize()
        start = time.perf_counter()
    encoded = model.compress(padded, padding=padding)
    if timed:
        torch.cuda.synchronize()
        timings["encode_ms"] = 1000 * (time.perf_counter() - start)
    codec.save_bin(encoded["strings"], (h, w), path.name, out)
    stream = out / "bin" / path.with_suffix(".bin").name
    strings, shape, decoded_padding = codec.read_bin(stream)
    size = stream.stat().st_size
    if (
        strings != encoded["strings"]
        or tuple(shape) != tuple(encoded["shape"])
        or decoded_padding != padding
        or size != 12 + sum(len(s[0]) for s in strings)
    ):
        raise ValueError(f"Invalid bitstream round trip for {path}")
    if timed:
        torch.cuda.synchronize()
        start = time.perf_counter()
    decoded = model.decompress(strings, shape)["x_hat"]
    if timed:
        torch.cuda.synchronize()
        timings["decode_ms"] = 1000 * (time.perf_counter() - start)
    decoded = codec.crop(decoded, decoded_padding)
    if decoded.shape != x.shape or not torch.isfinite(decoded).all():
        raise ValueError(f"Invalid decoded RGB for {path}")
    # Match the existing USOD records: uint8 truncation before RGB metrics.
    rgb = to_pil_image(decoded[0].clamp(0, 1).cpu())
    rgb.save(out / "reconstructed_images" / path.name, compress_level=1)
    y = to_tensor(rgb).unsqueeze(0).cuda()
    mse = (x - y).square().mean().item()
    return dict(
        image=path.name,
        width=w,
        height=h,
        bitstream_bytes=size,
        bpp=8 * size / (h * w),
        psnr=-10 * math.log10(mse),
        ms_ssim=ms_ssim(x, y, data_range=1).item(),
        **timings,
    )


def evaluate(cfg, checkpoint, out, *, pretrained, timed=False):
    paths = images(cfg, "valid")
    digest = sha256(checkpoint)
    if pretrained and digest != cfg["checkpoint_sha256"]:
        raise ValueError("Pretrained checkpoint SHA-256 mismatch")
    summary_path = out / "metrics_summary.json"
    if summary_path.exists():
        # Reuse an interrupted run's complete evaluation only for the same weights.
        summary = json.loads(summary_path.read_text())
        if (summary["checkpoint_sha256"] == digest and summary["successful"] == len(paths)
                and (not timed or {"encode_ms", "decode_ms", "parameters"} <= summary.keys())):
            return summary
        raise FileExistsError(f"Choose a new output directory for {checkpoint}")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(checkpoint).cuda().eval()
    model.update(force=not pretrained)
    (out / "reconstructed_images").mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    totals = dict.fromkeys(METRICS, 0.0)
    if timed:
        totals.update(encode_ms=0., decode_ms=0.)
    with (out / "metrics_per_image.csv").open("w", newline="") as f:
        for i, path in enumerate(paths, start=1):
            row = round_trip(model, path, out, timed=timed)
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                print(row)
            for key in totals:
                if not math.isfinite(row[key]):
                    raise ValueError(f"Invalid {key} for {path}")
                totals[key] += row[key]
            writer.writerow(row)
            if i == 1 or i % 50 == 0 or i == len(paths):
                f.flush()
                print(f"{out} {i}/{len(paths)} elapsed={time.monotonic() - start:.1f}s")
    summary = dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=digest,
        bpp_type="actual_file",
        successful=len(paths),
        gpu=torch.cuda.get_device_name(),
        elapsed_seconds=time.monotonic() - start,
        **{k: v / len(paths) for k, v in totals.items()},
    )
    if timed:
        summary["parameters"] = sum(p.numel() for p in model.parameters())
    write_json(summary_path, summary)
    print(summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a fine-tuned checkpoint")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    evaluate(
        config, args.checkpoint or config["checkpoint"], args.output, pretrained=args.checkpoint is None
    )
