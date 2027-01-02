"""Pinned S01 splits, read-only S02 labels and paired E01 training crops."""

import hashlib
import io
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from usod.labels import prepare as check_labels
from usod.records import read, sha256, write_json


SPLITS = {
    "train": "4562f7377d13575d86e713bc4791279237563eb61fd6f70edf614e5b028c6d34",
    "selection": "93aa6ee471c65856133adb5bec6cd6a08af8a1eae3c9f10f980e192d2dfccf91",
    "valid": "becfe56f1785760009e134140601dcdc4d60ea40bf370234638dc98b37e017cd",
}
S02_MANIFEST = "53675f06fa41752b363367d3fa7788138a8ab39f68e1bd00c83068d823515e43"


def prepare(cfg, out):
    """Only the training partition is eligible for depth and label inspection."""
    dataset = Path(cfg["dataset"]).expanduser()
    s01 = Path(cfg["checkpoint"]).parent
    cache = Path(cfg["label_cache"])
    counts = dict(train=cfg["train_count"] - cfg["selection_count"],
                  selection=cfg["selection_count"], valid=cfg["valid_count"])
    groups = {}
    out.mkdir(parents=True, exist_ok=True)
    for split, checksum in SPLITS.items():
        manifest = s01 / f"{split}.txt"
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"S01 manifest changed: {manifest}")
        names = raw.decode("utf-8").splitlines()
        if len(names) != counts[split] or len(set(names)) != len(names):
            raise ValueError(f"Incorrect split count: {manifest}")
        folder = dataset / ("valid" if split == "valid" else "train") / "images"
        groups[split] = [folder / name for name in names]
        target = out / manifest.name
        if target.exists():
            if target.read_bytes() != raw:
                raise ValueError(f"Split changed on resume: {target}")
        else:
            target.write_bytes(raw)
    for split, paths in (("train", groups["train"] + groups["selection"]), ("valid", groups["valid"])):
        files = {p for p in (dataset / split / "images").glob("*.png") if p.is_file()}
        if set(paths) != files or len(files) != len(paths):
            raise ValueError(f"USOD {split} files disagree with S01")

    manifest = cache / "manifest.json"
    if sha256(manifest) != S02_MANIFEST:
        raise ValueError("S02 label manifest changed")
    # Verify every RGB/depth source SHA-256, invalid mask and full-image water statistics.
    check_labels(groups["train"], cache, cfg["workers"], read_only=True)
    sizes = Counter()
    digest = hashlib.sha256()
    for path in groups["train"]:
        with Image.open(path) as image:
            w, h = image.size
        sizes[f"{h}x{w}"] += 1
        data = (cache / (path.stem + ".npz")).read_bytes()
        digest.update(hashlib.sha256(data).digest())
        with np.load(io.BytesIO(data)) as label:
            if "invalid_depth" in label:
                if label["invalid_depth"].item() is not True:
                    raise ValueError(f"Invalid depth marker: {path}")
                continue
            d, water = label["distance"], label["water"]
            if d.dtype != np.uint8 or d.shape != (h, w):
                raise ValueError(f"Unaligned or invalid distance: {path}")
            if (water.dtype != np.float32 or water.shape != (6,)
                    or not ((water >= 0) & (water <= 1)).all()):
                raise ValueError(f"Invalid water vector: {path}")
    info = dict(counts=counts, split_sha256=SPLITS, train_sizes_hw=sizes,
                label_manifest_sha256=S02_MANIFEST, labels_sha256=digest.hexdigest(),
                invalid_depth=read(manifest)["invalid_depth"])
    record = out / "data.json"
    if record.exists() and read(record) != info:
        raise ValueError("E01 data changed on resume")
    write_json(record, info)
    return groups


class PairedCrops:
    """Map-style dataset. Delay torch/torchvision imports until after GPU selection."""

    def __init__(self, paths, crop, seed, epoch, cache=None):
        self.paths = paths
        self.height, self.width = crop
        self.seed, self.epoch = seed, epoch
        self.cache = cache

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        from torchvision.transforms.functional import to_tensor

        path = self.paths[index]
        # No dependence on worker assignment, microbatch size or model RNG state.
        rng = random.Random(f"{self.seed}/{self.epoch}/{path.name}")
        with Image.open(path) as image:
            w, h = image.size
            x = rng.randint(0, w - self.width) if w >= self.width else -((self.width - w) // 2)
            y = rng.randint(0, h - self.height) if h >= self.height else -((self.height - h) // 2)
            box = x, y, x + self.width, y + self.height
            # PIL fills out-of-bounds pixels with zeros in both RGB and distance.
            rgb = to_tensor(image.convert("RGB").crop(box))
        if self.cache is None:
            return rgb
        with np.load(self.cache / (path.stem + ".npz")) as label:
            if "invalid_depth" in label:
                return rgb, torch.zeros(1, self.height, self.width), torch.zeros(6), False
            distance = Image.fromarray(label["distance"])
            if distance.size != (w, h):
                raise ValueError(f"Unaligned distance for {path}")
            return rgb, to_tensor(distance.crop(box)), torch.from_numpy(label["water"]), True


def training_loader(paths, cfg, tri, epoch):
    import torch
    from torch.utils.data import DataLoader

    cache = Path(cfg["label_cache"]) if tri else None
    data = PairedCrops(paths, cfg["crop"], cfg["seed"], epoch, cache)
    generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
    return DataLoader(data, batch_size=cfg["batch_size"], shuffle=True, generator=generator,
                      num_workers=cfg["workers"], pin_memory=torch.cuda.is_available())
