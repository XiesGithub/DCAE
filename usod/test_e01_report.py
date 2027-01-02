"""CPU-only checks using tiny synthetic tables and length-prefixed streams."""

import csv
import math
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from usod.e01_report import CONTROL, METRICS, MODELS, TRI, generate
from usod.records import read, write_json


class ReportTest(unittest.TestCase):
    def setUp(self):
        root = Path("runs/usod_0067/E01")
        root.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        out = self.out = Path(temp.name)
        cfg = self.cfg = read(Path(__file__).with_name("e01.json"))
        cfg.update(valid_count=3, checkpoint_sha256="S01", s06_sha256="S06_e14")
        names = ["a.png", "b.png", "c.png"]
        (out / "valid.txt").write_text("\n".join(names) + "\n")
        for arm in (CONTROL, TRI):
            (out / arm).mkdir()
            rates = dict(backbone=1e-5, modules=1e-4, aux=1e-3)
            history = [dict(epoch=i, selection=dict(count=cfg["selection_count"], loss=i / 10),
                            lr=rates, lr_end=rates, lr_sha256=str(i), steps=974, total_steps=i * 974,
                            checkpoint_sha256=arm + str(i), peak_gib=1.) for i in range(1, cfg["epochs"] + 1)]
            real = [dict(epoch=i, estimated_rd=i / 10, rd=0.2 / i, bpp=0.02, checkpoint_sha256=arm + str(i))
                    for i in (1, 2, 3)]
            write_json(out / arm / "history.json", history)
            write_json(out / arm / "selection.json", dict(best_epoch=3, best_sha256=arm + "3", candidates=real))

        for index, model in enumerate(MODELS):
            folder = out / "valid" / model
            (folder / "bin").mkdir(parents=True)
            rows = []
            # Shared per-image variation cancels only with paired sampling.
            for j, name in enumerate(names):
                y, z = 4 + index + 11 * j, 4
                payload = struct.pack(">HHI", 128, 128, y) + bytes(y) + struct.pack(">I", z) + bytes(z)
                (folder / "bin" / Path(name).with_suffix(".bin")).write_bytes(payload)
                bpp = len(payload) / 2048
                mse = (j + 1) / 255**2
                psnr = -10 * math.log10(mse)
                rows.append(dict(image=name, height=128, width=128, bitstream_bytes=len(payload),
                                 bpp=bpp, y_bpp=y / 2048, z_bpp=z / 2048, mse=mse, psnr=psnr,
                                 psnr_r=psnr, psnr_g=psnr, psnr_b=psnr, ms_ssim=0.95,
                                 rd=bpp + cfg["lmbda"] * 255**2 * mse))
            with (folder / "metrics_per_image.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            means = {k: sum(r[k] for r in rows) / len(rows) for k in METRICS if k != "header_bpp"}
            digest = model + "3" if model in (CONTROL, TRI) else model
            write_json(folder / "metrics_summary.json", dict(
                means, count=len(rows), checkpoint_sha256=digest, bpp_type="actual_file"))

    def test_paired_report(self):
        write_json(self.out / "preflight.json", dict(
            tri=dict(teacher=dict(head_norm=1., weighted_loss=0.001, non_head_connected=0))))
        result = generate(self.out, self.cfg)
        self.assertEqual(result, read(self.out / "comparison.json"))
        self.assertEqual(len(result["comparisons"]), 6)
        comparison = result["comparisons"][f"{TRI} - {CONTROL}"]
        self.assertEqual(comparison["ci95"]["rd"], [1 / 2048, 1 / 2048])
        self.assertEqual(comparison["ci95"]["z_bpp"], [0., 0.])
        self.assertEqual(result["summaries"][TRI]["epoch"], 3)
        self.assertIn("10,000", (self.out / "results.md").read_text())

    def test_wrong_selection(self):
        path = self.out / TRI / "selection.json"
        write_json(path, dict(read(path), best_epoch=1, best_sha256=TRI + "1"))
        with self.assertRaisesRegex(ValueError, "real selection RD"):
            generate(self.out, self.cfg)

    def test_misaligned_records(self):
        (self.out / "valid.txt").write_text("c.png\nb.png\na.png\n")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            generate(self.out, self.cfg)

    def test_missing_rows(self):
        (self.out / "valid.txt").write_text("a.png\nb.png\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            generate(self.out, self.cfg)
