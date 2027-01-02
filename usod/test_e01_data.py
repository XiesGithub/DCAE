"""CPU checks for crop pairing, padding and the invalid-depth mask."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from usod.e01_data import training_loader


class PairedCropsTest(unittest.TestCase):
    def setUp(self):
        out = Path("runs/usod_0067/E01")
        out.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=out, prefix="data_test")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(crop=[8, 12], seed=0, label_cache=str(self.root), workers=0, batch_size=2)
        self.water = np.linspace(0, 1, 6, dtype=np.float32)

    def sample(self, name, shape, invalid=False):
        path = self.root / f"{name}.png"
        distance = np.arange(1, 1 + np.prod(shape), dtype=np.uint8).reshape(shape)
        Image.fromarray(distance).convert("RGB").save(path)
        label = dict(invalid_depth=True) if invalid else dict(distance=distance, water=self.water)
        np.savez(path.with_suffix(".npz"), **label)
        return path

    def test_paired(self):
        paths = [self.sample(i, (11 + i, 15)) for i in range(5)]
        control = torch.cat(list(training_loader(paths, self.cfg, False, 1)))
        tri = list(training_loader(paths, dict(self.cfg, batch_size=3), True, 1))
        rgb, d, water, valid = [torch.cat(t) for t in zip(*tri)]
        self.assertTrue(torch.equal(control, rgb))
        self.assertTrue(torch.equal(d, rgb[:, :1]))
        self.assertTrue(torch.equal(water, torch.from_numpy(self.water).expand(len(paths), -1)))
        self.assertTrue(valid.all())
        repeated = torch.cat(list(training_loader(paths, self.cfg, False, 1)))
        changed = torch.cat(list(training_loader(paths, self.cfg, False, 2)))
        self.assertTrue(torch.equal(control, repeated))
        self.assertFalse(torch.equal(control, changed))

    def test_safe_padding_and_invalid_depth(self):
        paths = [self.sample("small", (3, 5)), self.sample("invalid", (3, 5), invalid=True)]
        rgb, d, water, valid = next(iter(training_loader(paths, self.cfg, True, 1)))
        self.assertEqual(rgb.shape, (2, 3, 8, 12))
        self.assertEqual(valid.sum().item(), 1)
        self.assertTrue(torch.equal(rgb[valid, :1], d[valid]))
        self.assertEqual(rgb[~valid, 0, 2:5, 3:8].count_nonzero().item(), 15)
        self.assertEqual(rgb[:, 0].count_nonzero().item(), 30)
        self.assertEqual(d[~valid].count_nonzero().item(), 0)
        self.assertEqual(water[~valid].count_nonzero().item(), 0)
