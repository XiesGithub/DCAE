"""Train from S01 and compare the selected checkpoint with its actual-file baseline."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch

from usod.codec import evaluate, sha256, write_json
from usod.compare import compare
from usod.distill import fit
from usod.finetune import split_train
from usod.labels import prepare
from usod.run import environment, verify_evaluation


def status(out, stage):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(out / "status.json", dict(stage=stage, updated=now, pid=os.getpid()))
    print(now, stage)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(out, result):
    before, after, delta = (result[k] for k in ("before", "after", "delta"))
    sizes = result["bytes"]
    best = result["best"]
    text = f"""# S02 真实编解码结果

第 {best['epoch']} 轮的留出集 RD 最低，为 {best['selection']['loss']:.8f}。
以下为 {after['successful']} 张独立验证图逐图等权平均，差值按 S02 减 S01 计算。

| 权重 | 实际 bpp | RGB PSNR (dB) | MS-SSIM |
| --- | ---: | ---: | ---: |
| S01 | {before['bpp']:.8f} | {before['psnr']:.6f} | {before['ms_ssim']:.8f} |
| S02 | {after['bpp']:.8f} | {after['psnr']:.6f} | {after['ms_ssim']:.8f} |
| 差值 | {delta['bpp']:+.8f} | {delta['psnr']:+.6f} | {delta['ms_ssim']:+.8f} |

平均 bpp 相对变化 {result['bpp_change_percent']:+.4f}%。
主潜变量由 {sizes['before']['y']} 变为 {sizes['after']['y']} 字节。
超先验逐图逐字节一致，共 {sizes['after']['z']} 字节。文件头共 {sizes['after']['header']} 字节。
这是 λ=0.0067 单工作点结果，无法据此计算 BD-rate。
"""
    (out / "results.md").write_text(text, encoding="utf-8")


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = read(args.config)
    cache = args.cache or out / "labels"
    baseline = Path(cfg["checkpoint"]).parent
    config_path = out / "config.json"
    if config_path.exists():
        if not args.resume or read(config_path) != cfg:
            raise ValueError("Use an empty run directory or --resume with the original config")
        if (out / "comparison.json").exists():
            print("Comparison already complete")
            return
    else:
        write_json(config_path, cfg)

    stage = "preflight"
    try:
        status(out, stage)
        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one CUDA device")
        if sha256(cfg["checkpoint"]) != cfg["checkpoint_sha256"]:
            raise ValueError("S01 checkpoint SHA-256 mismatch")
        original = read(baseline / "config.json")
        for key in ("lmbda", "seed", "crop", "batch_size", "train_count", "selection_count", "valid_count"):
            if cfg[key] != original[key]:
                raise ValueError(f"S01 protocol changed: {key}")
        env = environment()
        env["cache"] = str(cache)
        write_json(out / "environment.json", env)
        groups = split_train(cfg, out)
        for split in groups:
            if (out / f"{split}.txt").read_bytes() != (baseline / f"{split}.txt").read_bytes():
                raise ValueError(f"S01 split mismatch: {split}")
        before = verify_evaluation(cfg["checkpoint_sha256"], baseline / "after", groups["valid"])
        write_json(out / "baseline.json", before)

        stage = "labels"
        status(out, stage)
        prepare(groups["train"], cache, cfg["workers"])

        stage = "training"
        status(out, stage)
        best = fit(cfg, out, groups, cache)
        stage = "after"
        status(out, stage)
        torch.cuda.empty_cache()
        evaluate(cfg, out / "best.pth", out / "after", pretrained=False)
        after = verify_evaluation(sha256(out / "best.pth"), out / "after", groups["valid"])
        result = compare(baseline / "after", out / "after", before, after, best)
        report(out, result)
        write_json(out / "comparison.json", result)
        print(result)
        status(out, "complete")
    except Exception:
        status(out, "failed_" + stage)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s02.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/usod_0067/S02"))
    parser.add_argument("--cache", type=Path, help="Reuse an existing offline label directory")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
