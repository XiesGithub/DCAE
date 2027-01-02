"""CPU tests of paired optimizer schedules, GPU ranking and real-RD selection."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from usod.e01 import choose, lock_best
from usod.e01_train import Updates, steps_per_epoch
from usod.records import read, sha256


class Tiny(torch.nn.Module):
    def __init__(self, tri):
        super().__init__()
        self.g_a = torch.nn.Linear(1, 1)
        self.entropy_bottleneck = torch.nn.Module()
        self.entropy_bottleneck.quantiles = torch.nn.Parameter(torch.ones(1))
        if tri:
            self.physics_head = torch.nn.Linear(1, 1)


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.cfg = read(Path(__file__).with_name("e01.json"))

    def test_rates_and_resume(self):
        self.assertEqual(steps_per_epoch(self.cfg), 974)
        self.cfg.update(train_count=16, selection_count=0)
        curves = []
        for tri in [False, True]:
            model = Tiny(tri)
            updates = Updates(model, self.cfg)
            rates = []
            for i in range(40):
                if tri and i in (2, 4, 8, 36):
                    updates = Updates(model, self.cfg, dict(epoch=i // 2, **updates.state()))
                rates.append(updates.rates())
                for p in model.parameters():
                    p.grad = torch.ones_like(p)
                updates.advance()
            self.assertEqual(set(updates.audit().values()), {40})
            curves.append([r["backbone"] for r in rates])
        self.assertEqual(*curves)
        self.assertEqual(curves[0][0], 1e-6)
        self.assertAlmostEqual(curves[0][3], 1e-5)
        self.assertEqual(curves[0][4], 1e-5)
        self.assertEqual(curves[0][-1], 5e-7)
        self.assertEqual([r["modules"] for r in rates[:4]], [3e-4]*4)
        self.assertEqual(rates[4]["modules"], 1e-4)
        self.assertEqual(rates[-1]["modules"], 5e-6)
        self.assertTrue(all(r["aux"] == 1e-3 for r in rates))

    def test_devices(self):
        def gpu(i, free, util):
            return dict(index=i, free_mib=free, utilization=util, temp_c=80)
        samples = [[gpu(0, 32000, 99), gpu(1, 28000, 30)] for _ in range(4)]
        self.assertEqual(choose(samples, "auto", 24576)["index"], 1)
        samples[0][1]["free_mib"] = 24575
        self.assertEqual(choose(samples, "auto", 24576)["index"], 0)
        self.assertIsNone(choose(samples, "1", 24576))

    def test_holdout_only(self):
        root = Path("runs/usod_0067/E01")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            history = []
            for epoch, loss in enumerate([.23, .21, .22, .24], 1):
                path = folder / f"epoch_{epoch:02}.pth"
                path.write_bytes(bytes([epoch]))
                history.append(dict(epoch=epoch, selection=dict(loss=loss, mse=.01),
                                    checkpoint_sha256=sha256(path)))

            def actual(checkpoint, paths, out, cfg):
                self.assertEqual(paths, ["holdout"])
                epoch = checkpoint.read_bytes()[0]
                self.assertIn(epoch, (2, 3, 1))
                return dict(mse=.01, count=1, rd={2: .22, 3: .20, 1: .23}[epoch],
                            checkpoint_sha256=sha256(checkpoint))

            with patch("usod.e01_eval.evaluate", side_effect=actual) as evaluate:
                choice = lock_best(dict(self.cfg, epochs=4, selection_count=1), folder, history, ["holdout"])
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(choice["best_epoch"], 3)
            self.assertEqual((folder / "best.pth").read_bytes(), bytes([3]))

    def test_distinct_gpus(self):
        from usod.e01 import select_gpu
        devices = [dict(index=i, free_mib=32768, utilization=10, temp_c=65) for i in (0, 1)]
        with patch("usod.e01.survey", return_value=devices), patch("usod.e01.time.sleep"), \
                patch("usod.e01.write_json"), patch.dict("os.environ", CUDA_VISIBLE_DEVICES="0"):
            with self.assertRaisesRegex(ValueError, "distinct devices"):
                select_gpu(Path(), self.cfg, False, exclude="0")
            with patch.dict("os.environ", CUDA_VISIBLE_DEVICES="auto") as env:
                select_gpu(Path(), self.cfg, False, exclude="0")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")

    def test_parallel_barrier(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from usod.e01 import study
        from usod.e01_train import ARMS

        root = Path("runs/usod_0067/E01")
        root.mkdir(parents=True, exist_ok=True)
        barrier = Barrier(2, timeout=10)
        groups = dict(train=["train"], selection=["holdout"], valid=["valid"])
        valid = []

        def train(cfg, out, arm, train, selection, log, send=None):
            self.assertEqual((train, selection), (["train"], ["holdout"]))
            self.assertFalse((out / "choices.json").exists())
            barrier.wait()
            return [dict(steps=974, total_steps=974, adam_steps={"backbone": 974},
                         lr_sha256="paired")], dict(best_epoch=1)

        def measure(cfg, out, paths, checkpoints, log):
            self.assertEqual(set(read(out / "choices.json")), set(ARMS))
            self.assertEqual(paths, ["valid"])
            barrier.wait()
            valid.extend(k for k, _ in checkpoints)

        pair = {"delta": {"rd": 0.0}, "ci95": {"rd": [-.001, .001]}}
        result = {"comparisons": {"E01_tri_v1 - E01_control": pair}}
        with tempfile.TemporaryDirectory(dir=root) as tmp, ThreadPoolExecutor(max_workers=1) as pool, \
                patch("usod.e01.train_arm", side_effect=train), \
                patch("usod.e01.valid_models", side_effect=measure), \
                patch("usod.e01_report.generate", return_value=result):
            study(dict(self.cfg, epochs=1), Path(tmp), groups, lambda *args: None, pool)
            self.assertCountEqual(valid, ["S01", "S06_e14", *ARMS])
            self.assertEqual(read(Path(tmp) / "status.json")["stage"], "complete")
