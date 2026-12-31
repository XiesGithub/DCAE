"""Wait for S05, integrate its encoder into S04 and run the paired full-model study."""

import argparse
import os
import subprocess
import time
from functools import partial
from pathlib import Path

from usod.notify import notify
from usod.records import read, sha256, status, write_json


def upstream(cfg):
    return {"S05": Path(cfg["encoder_patch"]).parent, "S04": Path(cfg["checkpoint"]).parent}


def wait_for_evaluations(cfg, out, wait):
    """No torch import, CUDA context or training while upstream jobs are running."""
    while True:
        records = {name: read(folder / "status.json") for name, folder in upstream(cfg).items()}
        stages = {name: info["stage"] for name, info in records.items()}
        if all(stage == "complete" for stage in stages.values()):
            return
        if not wait or any(stage.startswith("failed") for stage in stages.values()):
            raise RuntimeError(f"Upstream evaluation incomplete: {stages}")
        for name, record in records.items():
            if record["stage"] != "complete" and not Path(f"/proc/{record['pid']}").exists():
                # The worker may have exited between reading status and checking its PID.
                if read(upstream(cfg)[name] / "status.json") == record:
                    raise RuntimeError(f"{name} worker exited without completing evaluation")
        print("Waiting for evaluations", stages)
        status(out, "waiting_" + "_".join(k for k, v in stages.items() if v != "complete"))
        time.sleep(60)


def select_gpu(cfg, out, wait):
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "auto")
    while True:
        rows = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ], text=True).splitlines()
        devices = [dict(zip(("index", "free_mib", "utilization", "temp_c"), map(int, r.split(","))))
                   for r in rows]
        eligible = [d for d in devices if requested in ("auto", str(d["index"]))
                    and d["free_mib"] >= cfg["gpu_min_free_mib"]]
        print("GPU survey", devices)
        if eligible:
            chosen = min(eligible, key=lambda d: (d["utilization"], -d["free_mib"], d["temp_c"]))
            os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen["index"])
            write_json(out / "gpu.json", dict(devices=devices, selected=chosen))
            return
        if not wait or (requested != "auto" and requested not in {str(d["index"]) for d in devices}):
            raise RuntimeError(f"No suitable GPU for {requested}")
        status(out, "waiting_gpu")
        time.sleep(60)


def references(cfg, out, groups):
    """Only read historical records. Verify identities, manifests, payloads and selection."""
    from usod.fusion import check_patch
    from usod.joint import read_checkpoint
    from usod.run import verify_evaluation

    root = Path(cfg["checkpoint"]).parent.parent
    sources = {name: root / name for name in ("S01", "S02", "S03")}
    sources.update(upstream(cfg))
    folders = {"official": sources["S01"] / "before"}
    folders.update({name: folder / "after" for name, folder in sources.items()})
    folders["S04_control"] = sources["S04"] / "control" / "after"
    baselines = {k: read(v / "config.json") for k, v in sources.items()}
    summaries, epochs = {}, {}
    for name, folder in folders.items():
        stage = name.split("_")[0] if name != "official" else "S01"
        source = sources[stage]
        if read(source / "status.json")["stage"] != "complete":
            raise ValueError(f"Incomplete {stage}")
        for key in ("lmbda", "seed", "batch_size", "crop", "train_count", "selection_count", "valid_count"):
            if baselines[stage][key] != cfg[key]:
                raise ValueError(f"Different {stage} protocol for {key}")
        for split in groups:
            manifest = f"{split}.txt"
            if (source / manifest).read_bytes() != (out / manifest).read_bytes():
                raise ValueError(f"Different {stage} split for {split}")
        checkpoint = Path(baselines["S01"]["checkpoint"]) if name == "official" else folder.parent / "best.pth"
        digest = sha256(checkpoint)
        summaries[name] = verify_evaluation(digest, folder, groups["valid"])
        if Path(summaries[name]["checkpoint"]).resolve() != checkpoint.resolve():
            raise ValueError(f"Unmatched checkpoint path for {name}")
        if name != "official":
            history = read(folder.parent / "history.json")
            best = min(history, key=lambda r: r["selection"]["loss"])
            state = read_checkpoint(checkpoint)
            if (len(history) != baselines[stage]["epochs"]
                    or (state["epoch"], state["loss"]) != (best["epoch"], best["selection"]["loss"])):
                raise ValueError(f"Invalid selection record for {name}")
            epochs[name] = state["epoch"]
        print("Verified saved evaluation", name, summaries[name])
    for name, spec in baselines.items():
        reference = "official" if name == "S01" else "S01"
        if spec["checkpoint_sha256"] != summaries[reference]["checkpoint_sha256"]:
            raise ValueError(f"Different initialization for {name}")
    if summaries["S04"]["checkpoint_sha256"] != cfg["checkpoint_sha256"]:
        raise ValueError("Unexpected S04 initialization")
    merge = check_patch(cfg, summaries)
    identity = dict(merge=merge, best_epochs=epochs, labels_sha256=sha256(Path(cfg["label_cache"]) / "manifest.json"),
                    checkpoints={k: s["checkpoint_sha256"] for k, s in summaries.items()})
    if (out / "inputs.json").exists() and read(out / "inputs.json") != identity:
        raise ValueError("S06 inputs changed on resume")
    write_json(out / "inputs.json", identity)
    write_json(out / "baseline.json", summaries)
    return folders, summaries


def finish(send, result):
    scores = result["summaries"]["S06"]
    delta = result["comparisons"]["S06 - S06_control"]["delta"]
    send("finish", "全模型微调及对照评测完成",
         f"最佳第 {result['best']['S06']['epoch']} 轮，{scores['successful']} 张，"
         f"{scores['bpp']:.8f} bpp，PSNR {scores['psnr']:.5f} dB，MS-SSIM {scores['ms_ssim']:.8f}。"
         f"相对同程对照 Δbpp {delta['bpp']:+.8f}，ΔRD {delta['rd']:+.8f}。详见 S06/results.md。")


def run(args):
    cfg, out = read(args.config), args.out
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists() and (not args.resume or read(config) != cfg):
        raise ValueError("Use a fresh directory or --resume with the original config")
    write_json(config, cfg)
    send = partial(notify, out, stage="S06") if args.bark else lambda *args: None
    result_path = out / "comparison.json"
    if result_path.exists():
        finish(send, read(result_path))
        status(out, "complete")
        return

    def on_start(steps):
        send("start", "全模型联合微调已启动",
             f"GPU {os.environ['CUDA_VISIBLE_DEVICES']}，{torch.cuda.get_device_name()}。"
             f"S05 全图评测、合入、8 种码流检查和首步过渡更新通过。"
             f"联合组与等步数对照各 {cfg['epochs']} 轮，每轮 {steps} 步。")

    stage = "prerequisites"
    try:
        wait_for_evaluations(cfg, out, args.wait)
        stage = "gpu"
        select_gpu(cfg, out, args.wait)
        stage = "inputs"
        status(out, stage)
        import torch
        from usod.codec import evaluate
        from usod.compare_s06 import compare_s06
        from usod.finetune import split_train
        from usod.fusion import audit_best, build, preflight, switches, transition
        from usod.joint import fit
        from usod.labels import prepare
        from usod.run import environment, verify_evaluation

        torch.set_num_threads(1)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible GPU")
        env = environment()
        write_json(out / "environment.json", env)
        groups = split_train(cfg, out)
        folders, summaries = references(cfg, out, groups)
        prepare(groups["train"], Path(cfg["label_cache"]), cfg["workers"], read_only=True)
        stage = "preflight"
        status(out, stage)
        report = preflight(cfg, groups, out / "checks", folders)
        write_json(out / "preflight.json", report)
        if args.check_only:
            status(out, "checked")
            return
        best = {}
        for arm, key, folder in (("S06", "S06", out), ("control", "S06_control", out / "control")):
            stage = "training_" + key
            status(out, stage)
            torch.cuda.empty_cache()
            best[key] = fit(cfg, folder, groups, arm, on_start, initialize=build, transition=transition)
            stage = "codec_" + key
            status(out, stage)
            torch.cuda.empty_cache()
            check = audit_best(folder, best[key], groups["valid"][0], **cfg["arms"][arm])
            folders[key] = folder / "after"
            evaluate(cfg, folder / "best.pth", folders[key], pretrained=False, timed=True)
            summaries[key] = verify_evaluation(check["checkpoint_sha256"], folders[key], groups["valid"])

        stage = "switches"
        status(out, stage)
        diagnostics = switches(cfg, out, groups)
        stage = "comparison"
        status(out, stage)
        torch.cuda.empty_cache()
        result = compare_s06(cfg, out, groups, folders, summaries, best,
                             switches=diagnostics, profile=report["merged"])
        write_json(result_path, result)
        finish(send, result)
        status(out, "complete")
    except Exception as exc:
        status(out, "failed_" + stage)
        send("failed_" + stage, "实验中断", f"{stage} 出现 {type(exc).__name__}，请查看 S06/run.log。")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s06.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/usod_0067/S06"))
    parser.add_argument("--wait", action="store_true", help="Wait for S05, S04 control and available GPU memory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bark", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
