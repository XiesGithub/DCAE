"""Train S02 or S03 from S01 and compare selected models on actual files."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch

from usod.codec import evaluate, sha256, write_json
from usod.compare import compare, compare_s03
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


def verify_references(cfg, out, groups):
    references = {"S01": cfg}
    if "s02_reference" in cfg:
        if cfg["query_film"] or not cfg["dictionary_film"]:
            raise ValueError("S03 requires dictionary FiLM alone")
        references["S02"] = cfg["s02_reference"]
    folders, summaries = {}, {}
    for name, ref in references.items():
        folder = Path(ref["checkpoint"]).parent
        if sha256(ref["checkpoint"]) != ref["checkpoint_sha256"]:
            raise ValueError(f"{name} checkpoint SHA-256 mismatch")
        original = read(folder / "config.json")
        for key in ("lmbda", "seed", "crop", "batch_size", "train_count", "selection_count", "valid_count"):
            if cfg[key] != original[key]:
                raise ValueError(f"{name} protocol changed: {key}")
        if name == "S02" and original["checkpoint_sha256"] != cfg["checkpoint_sha256"]:
            raise ValueError("S02 did not start from the same S01 checkpoint")
        for split in groups:
            manifest = f"{split}.txt"
            if (out / manifest).read_bytes() != (folder / manifest).read_bytes():
                raise ValueError(f"{name} split mismatch: {split}")
        folders[name] = folder / "after"
        summaries[name] = verify_evaluation(ref["checkpoint_sha256"], folders[name], groups["valid"])
    return folders, summaries


def verify_s03_checkpoint(cfg, out, best):
    """Audit the selected on-disk model before the full codec evaluation."""
    options = dict(map_location="cpu", weights_only=True, mmap=True)
    base = torch.load(cfg["checkpoint"], **options)["state_dict"]
    checkpoint = torch.load(out / "best.pth", **options)
    if checkpoint["epoch"] != best["epoch"] or checkpoint["loss"] != best["selection"]["loss"]:
        raise ValueError("Best checkpoint and selection history disagree")
    weights = checkpoint["state_dict"]
    for name, original in base.items():
        if not torch.equal(original, weights[name]):
            raise ValueError(f"Changed S01 tensor: {name}")
    extra = weights.keys() - base.keys()
    if any(not k.startswith(("physics_head.", "dictionary_film.")) for k in extra):
        raise ValueError("Unexpected parameters in S03 checkpoint")
    head = torch.load(out / "physics_head.pth", **options)
    if any(not torch.equal(v, weights["physics_head." + k]) for k, v in head.items()):
        raise ValueError("Saved physics head differs from the selected checkpoint")
    gains = [weights[k] for k in extra if k.startswith("dictionary_film.") and k.endswith(".weight")]
    if not gains or any(not part.count_nonzero() for w in gains for part in w.chunk(3)):
        raise ValueError("Inactive dictionary modulation in selected checkpoint")
    write_json(out / "frozen_check.json", dict(
        epoch=checkpoint["epoch"], identical_s01_tensors=len(base), identical_head_tensors=len(head),
        dictionary_slices=len(gains), added_parameters=sum(weights[k].numel() for k in extra),
    ))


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
        env = environment()
        env["cache"] = str(cache)
        write_json(out / "environment.json", env)
        groups = split_train(cfg, out)
        folders, summaries = verify_references(cfg, out, groups)
        s03 = "S02" in summaries
        write_json(out / "baseline.json", summaries if s03 else summaries["S01"])

        stage = "labels"
        status(out, stage)
        prepare(groups["train"], cache, cfg["workers"], read_only=s03 and args.cache is not None)

        stage = "training"
        status(out, stage)
        best = fit(cfg, out, groups, cache)
        stage = "after"
        status(out, stage)
        torch.cuda.empty_cache()
        if s03:
            verify_s03_checkpoint(cfg, out, best)
        evaluate(cfg, out / "best.pth", out / "after", pretrained=False)
        after = verify_evaluation(sha256(out / "best.pth"), out / "after", groups["valid"])
        if s03:
            result = compare_s03(out, folders, {**summaries, "S03": after}, best)
        else:
            result = compare(folders["S01"], out / "after", summaries["S01"], after, best)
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
