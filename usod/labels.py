"""Offline USOD teacher. Only the S01 training manifest is eligible for labels."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image


def relative_distance(raw):
    # USOD's 16-bit DPT maps are bright near the camera. Normalize BEFORE cropping.
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError("Expected a single-channel uint16 inverse depth map")
    lo, hi = np.percentile(raw, [2, 98])
    if hi <= lo:
        return None
    return np.clip((hi - raw.astype(np.float32)) / (hi - lo), 0, 1)


def water_targets(rgb, distance):
    """Fit a dimensionless RGB attenuation and a separate RGB veiling light.

    Within each distance bin, approximate the spread of scene radiance as
    constant. Backscatter cancels in the interquantile range. Fit the slope
    of log spread, then fit the dark envelope with the known transmission.
    These are regularized image statistics, not calibrated optical parameters.
    """
    # Subsample spatially for the global fit only. Keep the local map full size.
    d = distance[::4, ::4]
    colors = rgb[::4, ::4] / 255.0
    bins = np.minimum((8 * d).astype(int), 7)
    centers, dark, spread = [], [], []
    for i in range(8):
        mask = bins == i
        if mask.sum() < 64:
            continue
        low, high = np.percentile(colors[mask], [5, 95], axis=0)
        centers.append(d[mask].mean())
        dark.append(low)
        spread.append(np.maximum(high - low, 1 / 255))
    if len(centers) < 2:
        return None
    z = np.array(centers)
    centered = z - z.mean()
    # Ridge prior beta_D = 1. Return normalized coefficients for balanced MSE.
    beta = (0.2 - centered @ np.log(spread)) / (0.2 + centered @ centered)
    beta = np.clip(beta, 0.25, 2.5)
    veil = 1 - np.exp(-1.5 * z)
    ambient = []
    for c in range(3):
        design = np.stack([np.exp(-beta[c] * z), veil], axis=1)
        _, light = np.linalg.lstsq(design, np.array(dark)[:, c], rcond=None)[0]
        ambient.append(np.clip(light, 0, 1))
    return np.concatenate([(beta - 0.25) / 2.25, ambient]).astype(np.float32)


def prepare_one(path, cache, read_only=False):
    depth = path.parent.parent / "depths" / path.name
    label = cache / (path.stem + ".npz")
    digest = hashlib.sha256(path.read_bytes() + depth.read_bytes()).hexdigest()
    if label.exists():
        with np.load(label) as data:
            if data["source"].item() != digest:
                raise ValueError(f"Source changed for {label}")
            return None if "invalid_depth" in data else data["water"]
    if read_only:
        raise FileNotFoundError(label)
    with Image.open(depth) as image:
        distance = relative_distance(np.asarray(image))
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if distance is not None and rgb.shape[:2] != distance.shape:
        raise ValueError(f"Unaligned depth map for {path}")
    water = water_targets(rgb, distance) if distance is not None else None
    tmp = label.with_suffix(".tmp.npz")
    if water is None:
        # Keep this RGB sample for RD, but exclude it from all teacher losses.
        np.savez(tmp, invalid_depth=True, source=digest)
    else:
        np.savez(tmp, distance=np.rint(255 * distance).astype(np.uint8), water=water, source=digest)
    tmp.replace(label)
    return water


def prepare(paths, cache, workers, *, read_only=False):
    if not read_only:
        cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "manifest.json"
    identity = dict(
        recipe="USOD-DPT-v1", count=len(paths),
        filenames_sha256=hashlib.sha256("".join(f"{p.name}\n" for p in paths).encode()).hexdigest(),
        distance="uint8 / 255, near=0, far=1",
        water=["beta_R_norm", "beta_G_norm", "beta_B_norm", "A_R", "A_G", "A_B"],
    )
    if read_only or manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError("Incompatible pseudo-label cache")
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        targets, invalid = [], []
        process = partial(prepare_one, cache=cache, read_only=read_only)
        for i, water in enumerate(pool.map(process, paths, chunksize=8), 1):
            if water is None:
                invalid.append(paths[i - 1].name)
            else:
                targets.append(water)
            if i == 1 or i % 500 == 0 or i == len(paths):
                print(f"Offline labels {i}/{len(paths)}")
    identity.update(invalid_depth=invalid, mean=np.mean(targets, axis=0).tolist(),
                    std=np.std(targets, axis=0).tolist())
    if read_only:
        if saved != identity:
            raise ValueError("Pseudo-label statistics changed")
        print("Verified read-only cache", identity)
        return
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(manifest)
    print(identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s02.json"))
    parser.add_argument("--cache", type=Path, default=Path("runs/usod_0067/S02/labels"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    names = Path(cfg["checkpoint"]).with_name("train.txt").read_text(encoding="utf-8").splitlines()
    if len(set(names)) != len(names) or len(names) != cfg["train_count"] - cfg["selection_count"]:
        raise ValueError("Unexpected S01 training manifest")
    folder = Path(cfg["dataset"]).expanduser() / "train/images"
    prepare([folder / name for name in names], args.cache, cfg["workers"])
