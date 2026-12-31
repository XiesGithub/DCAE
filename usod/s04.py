"""Run S04 and the matched entropy-only control, then compare with S01-S03."""

import argparse
import os
from functools import partial
from pathlib import Path

import torch

from usod.check_s04 import check_codec, check_training
from usod.codec import evaluate, load_model, sha256, write_json
from usod.compare_s04 import compare_s04
from usod.finetune import save, split_train
from usod.joint import fit, measure_slices, parameter_group, read_checkpoint, training_mode
from usod.labels import prepare
from usod.notify import notify
from usod.run import environment, verify_evaluation
from usod.s02 import read, status


def references(cfg, out, groups):
    folders, summaries = {}, {}
    for name, ref in (("S01", cfg), ("S02", cfg["s02_reference"]), ("S03", cfg["s03_reference"])):
        folder = Path(ref["checkpoint"]).parent
        if sha256(ref["checkpoint"]) != ref["checkpoint_sha256"]:
            raise ValueError(f"Changed {name} checkpoint")
        source = read(folder / "config.json")
        for key in ("seed", "lmbda", "batch_size", "crop", "train_count", "selection_count",
                    "valid_count", "epochs", "milestones", "gamma", "clip_max_norm", "workers"):
            if source[key] != cfg[key]:
                raise ValueError(f"Different protocol for {name}: {key}")
        if name != "S01" and source["checkpoint_sha256"] != cfg["checkpoint_sha256"]:
            raise ValueError(f"{name} used a different S01 checkpoint")
        for split in groups:
            manifest = f"{split}.txt"
            if (out / manifest).read_bytes() != (folder / manifest).read_bytes():
                raise ValueError(f"{name} split mismatch: {split}")
        folders[name] = folder / "after"
        summaries[name] = verify_evaluation(ref["checkpoint_sha256"], folders[name], groups["valid"])
    return folders, summaries


def preflight(cfg, out, groups, folders):
    report = check_training(cfg, groups, out / "checks", folders)
    write_json(out / "preflight.json", report)
    print("S04 GPU checks passed")


def slice_diagnostics(cfg, out, groups, checkpoints):
    training_mode()
    record = out / "slices.json"
    estimates = {}
    for name, path in checkpoints.items():
        digest = sha256(path)
        if name != "S04" and record.exists():
            saved = read(record).get(name)
            if saved and saved["checkpoint_sha256"] == digest:
                estimates[name] = saved
                continue
        model = load_model(path).cuda()
        estimates[name] = measure_slices(model, cfg, groups["selection"])
        estimates[name]["checkpoint_sha256"] = digest
        print("Selection", name, estimates[name])
        if name == "S04":
            for mode, switches in (("off", (False, False)), ("local", (True, False)),
                                   ("global", (False, True))):
                model.use_query_film, model.use_dictionary_film = switches
                model.use_physics_head = any(switches)
                estimates[mode] = measure_slices(model, cfg, groups["selection"])
                print("Selection", mode, estimates[mode])
        del model
    write_json(record, estimates)
    return estimates


def audit_best(cfg, folder, arm, best, image):
    """Check the selected disk artifact before reusing it for the entire valid set."""
    state = read_checkpoint(folder / "best.pth")
    if (state["epoch"], state["loss"]) != (best["epoch"], best["selection"]["loss"]):
        raise ValueError("Checkpoint and selection history disagree")
    base = read_checkpoint(cfg["checkpoint"])["state_dict"]
    frozen, changed = 0, set()
    for name, original in base.items():
        group = parameter_group(name)
        if group == "aux":
            group = "bottleneck"
        if group is None or group not in best["lr"]:
            if not torch.equal(original, state["state_dict"][name]):
                raise ValueError(f"Frozen tensor changed: {name}")
            frozen += 1
        elif not torch.equal(original, state["state_dict"][name]):
            changed.add(group)
    model = load_model(folder / "best.pth")
    if dict(query_film=model.use_query_film, dictionary_film=model.use_dictionary_film) != cfg["arms"][arm]:
        raise ValueError("Selected model switches differ from the training configuration")
    if model.use_physics_head:
        save(folder / "physics_head.pth", model.physics_head.state_dict())
    check = check_codec(model.cuda().eval(), image, folder / "checks" / "best")
    check.update(epoch=best["epoch"], frozen_tensors=frozen, changed_base_groups=sorted(changed),
                 checkpoint_sha256=sha256(folder / "best.pth"))
    write_json(folder / "best_check.json", check)


def finish(send, result):
    scores = result["summaries"]
    delta = result["comparisons"]["S04 - control"]["delta"]
    send("finish", "训练及全图评测完成",
         f"S04 最佳第 {result['best']['S04']['epoch']} 轮，"
         f"{scores['S04']['bpp']:.8f} bpp，PSNR {scores['S04']['psnr']:.5f} dB，"
         f"MS-SSIM {scores['S04']['ms_ssim']:.8f}。"
         f"相对无物理对照 Δbpp {delta['bpp']:+.8f}，ΔRD {delta['rd']:+.8f}。"
         "完整对比见 S04/results.md。")


def run(args):
    cfg, out = read(args.config), args.out
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists():
        if not args.resume or read(config) != cfg:
            raise ValueError("Use a fresh directory or --resume with the original config")
    else:
        write_json(config, cfg)
    send = partial(notify, out, stage="S04") if args.bark else lambda *args: None
    result_path = out / "comparison.json"
    if result_path.exists():
        finish(send, read(result_path))
        status(out, "complete")
        return

    def on_start(steps):
        send("start", "联合训练已启动",
             f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}，{torch.cuda.get_device_name()}。"
             f"编解码预检与首步更新通过，联合组和无物理对照各 {cfg['epochs']} 轮，每轮 {steps} 步。")

    stage = "preflight"
    try:
        status(out, stage)
        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one CUDA device")
        env = environment()
        cache = Path(cfg["label_cache"])
        env["labels_sha256"] = sha256(cache / "manifest.json")
        write_json(out / "environment.json", env)
        groups = split_train(cfg, out)
        folders, summaries = references(cfg, out, groups)
        write_json(out / "baseline.json", summaries)
        preflight(cfg, out, groups, folders)
        if args.check_only:
            status(out, "checked")
            return
        torch.cuda.empty_cache()
        stage = "labels"
        status(out, stage)
        prepare(groups["train"], cache, cfg["workers"], read_only=True)
        best = {}
        for arm, folder in (("S04", out), ("control", out / "control")):
            stage = f"training_{arm}"
            status(out, stage)
            best[arm] = fit(cfg, folder, groups, arm, on_start)
            stage = f"codec_{arm}"
            status(out, stage)
            torch.cuda.empty_cache()
            audit_best(cfg, folder, arm, best[arm], groups["valid"][0])
            path = folder / "best.pth"
            folders[arm] = folder / "after"
            evaluate(cfg, path, folders[arm], pretrained=False)
            summaries[arm] = verify_evaluation(sha256(path), folders[arm], groups["valid"])
        stage = "slices"
        status(out, stage)
        paths = {k: v.parent / "best.pth" for k, v in folders.items()}
        slices = slice_diagnostics(cfg, out, groups, paths)
        stage = "comparison"
        status(out, stage)
        histories = {k: read(folders[k].parent / "history.json") for k in best}
        result = compare_s04(out, folders, summaries, best, slices, histories=histories)
        write_json(result_path, result)
        print(result["comparisons"])
        finish(send, result)
        status(out, "complete")
    except Exception as exc:
        status(out, "failed_" + stage)
        send("failed_" + stage, "实验中断", f"{stage} 出现 {type(exc).__name__}，请查看 S04/run.log。")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s04.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/usod_0067/S04"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bark", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
