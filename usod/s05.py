"""S05 encoder-only experiment. Historical stages are read-only references."""

import argparse
import os
from functools import partial
from pathlib import Path

import torch

from usod.check_s05 import audit_best, preflight
from usod.codec import evaluate, sha256, write_json
from usod.compare_s05 import compare_s05
from usod.finetune import split_train
from usod.notify import notify
from usod.run import environment, verify_evaluation
from usod.s02 import read, status
from usod.spectral import fit


def references(cfg, out, groups):
    checkpoint = Path(cfg["checkpoint"])
    if sha256(checkpoint) != cfg["checkpoint_sha256"]:
        raise ValueError("S01 checkpoint SHA-256 mismatch")
    summaries = {}
    for name, digest in {"S01": cfg["checkpoint_sha256"], **cfg["reference_sha256"]}.items():
        folder = checkpoint.parent if name == "S01" else checkpoint.parent.parent / name
        source = read(folder / "config.json")
        for key in ("seed", "lmbda", "crop", "train_count", "selection_count", "valid_count"):
            if cfg[key] != source[key]:
                raise ValueError(f"Different {name} protocol for {key}")
        if name != "S01" and source["checkpoint_sha256"] != cfg["checkpoint_sha256"]:
            raise ValueError(f"{name} used a different baseline")
        for split in groups:
            manifest = f"{split}.txt"
            if (out / manifest).read_bytes() != (folder / manifest).read_bytes():
                raise ValueError(f"Different {name} split for {split}")
        summaries[name] = verify_evaluation(digest, folder / "after", groups["valid"])
    write_json(out / "baseline.json", summaries)
    return summaries


def finish(send, result):
    scores = result["summaries"]["S05"]
    delta = result["comparisons"]["S05 - S01"]["delta"]
    send("finish", "训练和全图评测完成",
         f"最佳第 {result['best']['epoch']} 轮，{scores['successful']} 张，"
         f"{scores['bpp']:.8f} bpp，PSNR {scores['psnr']:.5f} dB，MS-SSIM {scores['ms_ssim']:.8f}。"
         f"相对 S01 Δbpp {delta['bpp']:+.8f}，ΔRD {delta['rd']:+.8f}，"
         f"弱通道 MAE 变化 {delta['weak_mae']:+.5f}。详见 S05/results.md。")


def run(args):
    cfg, out = read(args.config), args.out
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists():
        if not args.resume or read(config) != cfg:
            raise ValueError("Use a fresh output directory or --resume with the original config")
    else:
        write_json(config, cfg)
    send = partial(notify, out, stage="S05") if args.bark else lambda *args: None
    result_path = out / "comparison.json"
    if result_path.exists():
        finish(send, read(result_path))
        status(out, "complete")
        return

    def on_start(steps):
        send("start", "编码器光谱注意力训练已启动",
             f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}，{torch.cuda.get_device_name()}。"
             f"S01 码流兼容性和首步优化通过。计划 {cfg['epochs']} 轮，每轮 {steps} 步。")

    stage = "preflight"
    try:
        status(out, stage)
        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one GPU")
        env = environment()
        write_json(out / "environment.json", env)
        groups = split_train(cfg, out)
        summaries = references(cfg, out, groups)
        report = out / "preflight.json"
        signature = {k: v for k, v in env.items() if k != "git_head"}
        if args.check_only or not report.exists() or read(report)["environment"] != signature:
            checks = preflight(cfg, groups, out)
            print("S05 checks passed", checks)
            write_json(report, dict(environment=signature, **checks))
        else:
            print("Reusing S05 preflight for matching sources, environment and configuration")
        if args.check_only:
            status(out, "checked")
            return
        torch.cuda.empty_cache()
        stage = "training"
        status(out, stage)
        best = fit(cfg, out, groups, on_start)
        torch.cuda.empty_cache()
        stage = "audit"
        status(out, stage)
        check = audit_best(cfg, out, groups, best)
        stage = "codec"
        status(out, stage)
        evaluate(cfg, out / "best.pth", out / "after", pretrained=False)
        summaries["S05"] = verify_evaluation(check["checkpoint_sha256"], out / "after", groups["valid"])
        stage = "comparison"
        status(out, stage)
        result = compare_s05(cfg, out, groups, summaries, best)
        result["selection_on_minus_off"] = check["selection_on_minus_off"]
        write_json(result_path, result)
        print(result["comparisons"])
        finish(send, result)
        status(out, "complete")
    except Exception as exc:
        status(out, "failed_" + stage)
        send("failed_" + stage, "实验中断", f"{stage} 出现 {type(exc).__name__}，请查看 S05/run.log。")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s05.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/usod_0067/S05"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bark", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
