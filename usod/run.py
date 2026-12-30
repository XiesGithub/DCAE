"""Run the official codec, fine-tune, then evaluate the best checkpoint."""

import argparse
import csv
import json
import math
import os
import platform
import subprocess
from datetime import datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from usod.codec import METRICS, evaluate, sha256, write_json
from usod.finetune import fit, split_train
from usod.notify import notify


def verify_evaluation(digest, folder, paths, reference=None):
    summary = json.loads((folder / "metrics_summary.json").read_text())
    with (folder / "metrics_per_image.csv").open() as source:
        rows = list(csv.DictReader(source))
    if (
        summary["checkpoint_sha256"] != digest
        or summary["bpp_type"] != "actual_file"
        or summary["successful"] != len(paths)
        or [r["image"] for r in rows] != [p.name for p in paths]
    ):
        raise ValueError("Incomplete or incompatible codec evaluation")
    for row, path in zip(rows, paths):
        stream = folder / "bin" / path.with_suffix(".bin").name
        size = stream.stat().st_size
        pixels = int(row["width"]) * int(row["height"])
        if size != int(row["bitstream_bytes"]) or 8 * size / pixels != float(row["bpp"]):
            raise ValueError(f"Invalid saved bitstream size for {path}")
    for key in METRICS:
        avg = math.fsum(float(r[key]) for r in rows) / len(rows)
        if not math.isclose(avg, summary[key], rel_tol=1e-10):
            raise ValueError(f"Invalid {key} summary")
    if reference:
        old = json.loads((reference / "metrics_summary.json").read_text())
        if (
            old["checkpoint_sha256"] != summary["checkpoint_sha256"]
            or old["bpp_type"] != summary["bpp_type"]
            or old["successful"] != len(paths)
        ):
            raise ValueError("Historical evaluation differs from S01")
        with (reference / "metrics_per_image.csv").open() as source:
            original = {r["image"]: r for r in csv.DictReader(source)}
        delta = {k: summary[k] - old[k] for k in METRICS}
        matched = sum(
            all(r[k] == original[r["image"]][k] for k in ("bitstream_bytes", *METRICS)) for r in rows
        )
        check = dict(reference=str(reference), identical_rows=matched, delta=delta)
        print("Historical reproduction", check)
        write_json(folder / "reference_check.json", check)
        if any(abs(delta[k]) > eps for k, eps in zip(METRICS, (1e-6, 1e-4, 1e-6))):
            raise ValueError("Investigate historical metric mismatch before training")
    return summary


def record(out, cfg, stage, before=None, best=None, after=None):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json(out / "status.json", dict(stage=stage, updated=now, pid=os.getpid()))
    print(now, stage)
    text = f"""---
id: {cfg['name']}
stage: {stage}
updated: {now}
---

# DCAE 水下图像微调基线

原始 DCAE 全参数 FP32 微调。官方检查点仅加载模型，重新初始化 Adam、辅助 Adam 和学习率调度器。
损失为 y、z 估计 bpp 之和加 {cfg['lmbda']} × 255² × RGB MSE。
训练集按文件名排序后用种子 {cfg['seed']} 洗牌，留出 {cfg['selection_count']} 张中心裁剪选模。
其余 {cfg['train_count'] - cfg['selection_count']} 张随机裁剪 {cfg['crop']}×{cfg['crop']}，批量 {cfg['batch_size']}。
以每轮留出集平均率失真损失最低的检查点为准。逐轮估计量保存在 history.json。
独立 valid 共 {cfg['valid_count']} 张，仅做前后全图实测。三个文件清单见 train.txt、selection.txt 和 valid.txt。

用官方编解码器居中补零到 128 倍数，写入并读回 .bin 文件。实际 bpp 为文件字节数（含 12 字节头）乘 8 再除以原图像素数。
裁去补边后按 torchvision 转 8 位 RGB，逐图计算 PSNR 及原始 MS-SSIM，三项均逐图等权平均。
逐图数据、码流和重建图保存在 before 和 after，差值按微调后减微调前计算。

| 权重 | 实际 bpp | RGB PSNR (dB) | MS-SSIM |
| --- | ---: | ---: | ---: |
"""
    if before:
        text += f"| 官方 | {before['bpp']:.8f} | {before['psnr']:.6f} | {before['ms_ssim']:.8f} |\n"
    if after:
        text += f"| 最佳 | {after['bpp']:.8f} | {after['psnr']:.6f} | {after['ms_ssim']:.8f} |\n"
        diff = {k: after[k] - before[k] for k in METRICS}
        text += f"| 差值 | {diff['bpp']:+.8f} | {diff['psnr']:+.6f} | {diff['ms_ssim']:+.8f} |\n"
        write_json(out / "comparison.json", dict(before=before, after=after, delta=diff, best=best))
    if best:
        text += f"\n最佳轮次为第 {best['epoch']} 轮，留出集 RD 为 {best['selection']['loss']:.8f}。\n"
    text += """
## 接手与复现

从仓库根目录执行，完整复现请指定空目录。启动脚本激活 DCAE 环境，默认选 GPU 0。
S01 首次前测在 dcae_s01_before 会话中单独运行，进度保存在 before.log。
后续训练和后测由 dcae_s01 会话执行，日志保存在 run.log。
检查会话和 run.log 后再恢复。恢复时复用完整的前测，从 latest.pth 之后的下一轮开始。
best.pth 仅保存模型和选模信息。config.json 和 environment.json 记录参数和环境。
Bark 在首步成功与最佳权重评测结束后发送，服务端接收情况见 bark.jsonl。

```bash
tmux has-session -t '=dcae_s01'
tail -n 30 runs/usod_0067/S01/run.log
tmux new-session -d -s dcae_s01 -c "$PWD" 'bash usod/run.sh --resume --bark --reference ../result/DCAE/mse_0.0067'
tmux new-session -d -s dcae_repro -c "$PWD" 'bash usod/run.sh --out runs/usod_0067/repro --reference ../result/DCAE/mse_0.0067'
```
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def finish(send, before, best, after):
    send(
        "finish",
        "训练及实测完成",
        f"最佳第 {best['epoch']} 轮。微调前后 "
        f"bpp {before['bpp']:.6f} → {after['bpp']:.6f}，"
        f"RGB PSNR {before['psnr']:.4f} → {after['psnr']:.4f} dB，"
        f"MS-SSIM {before['ms_ssim']:.6f} → {after['ms_ssim']:.6f}。",
    )


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    config_file = out / "config.json"
    if config_file.exists():
        if not args.resume or cfg != json.loads(config_file.read_text()):
            raise ValueError("Use a new directory or --resume with the original configuration")
    else:
        write_json(config_file, cfg)
    send = partial(notify, out) if args.bark else lambda *args: None
    if (out / "comparison.json").exists():
        result = json.loads((out / "comparison.json").read_text())
        finish(send, result["before"], result["best"], result["after"])
        print("Comparison already complete")
        return

    before = best = None
    stage = "preflight"
    try:
        record(out, cfg, stage)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one GPU using CUDA_VISIBLE_DEVICES")
        if sha256(cfg["checkpoint"]) != cfg["checkpoint_sha256"]:
            raise ValueError("Official weights differ from S01")
        env = dict(
            python=platform.python_version(),
            numpy=np.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
            packages={
                p: version(p)
                for p in ("torch", "torchvision", "compressai", "pytorch-msssim", "timm", "Pillow")
            },
            git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            sources={
                str(p): sha256(p)
                for p in [
                    *sorted(Path("usod").glob("*.py")),
                    Path("usod/run.sh"),
                    Path("models/dcae.py"),
                    Path("train.py"),
                    Path("compress_and_decompress.py"),
                ]
            },
        )
        write_json(out / "environment.json", env)
        groups = split_train(cfg, out)
        stage = "before"
        record(out, cfg, stage)
        evaluate(cfg, cfg["checkpoint"], out / "before", pretrained=True)
        before = verify_evaluation(
            cfg["checkpoint_sha256"], out / "before", groups["valid"], args.reference
        )

        stage = "training"
        record(out, cfg, stage, before)
        torch.cuda.empty_cache()
        best = fit(cfg, out, groups, send)
        stage = "after"
        record(out, cfg, stage, before, best)
        torch.cuda.empty_cache()
        evaluate(cfg, out / "best.pth", out / "after", pretrained=False)
        after = verify_evaluation(sha256(out / "best.pth"), out / "after", groups["valid"])
        record(out, cfg, "complete", before, best, after)
        finish(send, before, best, after)
    except Exception as exc:
        record(out, cfg, "failed_" + stage, before, best)
        send("failed_" + stage, "实验中断", f"{stage} 阶段出现 {type(exc).__name__}，请检查 run.log。")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s01.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/usod_0067/S01"))
    parser.add_argument("--reference", type=Path, help="Prior actual-file evaluation directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bark", action="store_true")
    run(parser.parse_args())
