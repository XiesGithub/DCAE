"""Fast CPU checks of E01 selection and measurement conventions."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from usod.e01_eval import estimate, evaluate, verify_codec


class _Codec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("dt", torch.tensor([1.1, -0.1, 0.5]).view(1, 3, 1, 1))

    def forward(self, x, padding):
        if (self.training or torch.is_grad_enabled() or torch.backends.cudnn.enabled
                or torch.backends.cuda.matmul.allow_tf32):
            raise AssertionError("Expected discrete FP32 inference")
        if padding != (16, 17, 32, 33) or x.shape != (1, 3, 256, 256):
            raise AssertionError("Expected centered padding")
        return dict(x_hat=self.dt.expand_as(x),
                    likelihoods=dict(y=torch.full((8,), 0.5), z=torch.full((8,), 0.25)))

    def compress(self, x, padding):
        return dict(strings=[[b"Y"], [b"ZZ"]], shape=(4, 4))

    def decompress(self, strings, shape):
        return dict(x_hat=self.dt.clamp(0, 1).expand(1, 3, 256, 256))


class TestFullFrames(unittest.TestCase):
    def test_estimate_and_disk(self):
        cfg = dict(lmbda=0.0067)
        root = Path("runs/usod_0067/E01")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp)
            image, weights = out / "rgb.png", out / "model"
            weights.write_text("sample", encoding="utf-8")
            Image.new("RGB", (223, 191), (255, 4, 128)).save(image)
            model = _Codec()
            modes = torch.backends.cudnn.enabled, torch.backends.cuda.matmul.allow_tf32
            score = estimate(model, [image], cfg)
            self.assertTrue(model.training)
            self.assertEqual(modes, (torch.backends.cudnn.enabled, torch.backends.cuda.matmul.allow_tf32))
            self.assertAlmostEqual(score["mse"], (4**2 + 1) / (3 * 255**2))
            self.assertAlmostEqual(score["bpp"], 8 * (1 + 2 + 12) / (223 * 191))
            with patch("usod.e01_eval._load", side_effect=lambda *_: _Codec().eval()):
                check = verify_codec(weights, image, out / "check", cfg, device="cpu")
                self.assertTrue(check["exact_decode"] and check["identical_bytes"])
                actual = evaluate(weights, [image], out, cfg, device="cpu")
            self.assertIsNone(actual["psnr_r"])
            self.assertAlmostEqual(score["loss"], actual["rd"])
            self.assertEqual(actual, evaluate(weights, [image], out, cfg, device="cpu"))
            (out / "bin/rgb.bin").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Changed stream"):
                evaluate(weights, [image], out, cfg, device="cpu")
