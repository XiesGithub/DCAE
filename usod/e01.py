"""E01 paired fine-tuning. Lock both holdout winners before any valid inference."""

import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from usod.notify import notify
from usod.records import read, sha256, status, write_json

OUT = Path("runs/usod_0067/E01")


def survey():
    lines = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    return [dict(zip(("index", "free_mib", "utilization", "temp_c"), map(int, s.split(","))))
            for s in lines]


def choose(samples, requested, min_free):
    eligible = []
    for gpu in samples[-1]:
        index = gpu["index"]
        rows = [d for snap in samples for d in snap if d["index"] == index]
        free = min(d["free_mib"] for d in rows)
        if requested in ("auto", str(index)) and len(rows) == len(samples) and free >= min_free:
            util = sum(d["utilization"] for d in rows) / len(rows)
            eligible.append(dict(gpu, free_mib=free, utilization=util))
    # Small utilization fluctuations on a saturated pair should not outweigh
    # several GiB of memory headroom.
    if eligible:
        best = min(d["utilization"] for d in eligible)
        return min((d for d in eligible if d["utilization"] <= best + 5),
                   key=lambda d: (-d["free_mib"], d["temp_c"], d["utilization"]))


def select_gpu(out, cfg, wait, exclude=None):
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "auto")
    while True:
        samples = [survey()]
        indexes = {str(d["index"]) for d in samples[0]}
        if exclude is not None and (exclude not in indexes or exclude == requested or len(indexes) < 2):
            raise ValueError("Need two distinct devices for --tri-gpu")
        if requested != "auto" and requested not in indexes:
            raise ValueError(f"Unknown device {requested}")
        for _ in range(4):
            time.sleep(1)
            samples.append(survey())
        available = [[d for d in row if str(d["index"]) != exclude] for row in samples]
        selected = choose(available, requested, cfg["gpu_min_free_mib"])
        print("GPU survey", samples[-1], "selected", selected)
        if selected:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(selected["index"])
            write_json(out / "gpu.json", dict(samples=samples, selected=selected))
            return
        if not wait:
            raise RuntimeError("No GPU with sufficient headroom")
        status(out, "waiting_gpu")
        time.sleep(60)


def lock_best(cfg, folder, history, paths):
    from usod.e01_eval import evaluate
    from usod.e01_train import top_epochs

    if len(history) != cfg["epochs"] or len(paths) != cfg["selection_count"]:
        raise ValueError("Incomplete E01 selection")
    candidates = []
    for row in top_epochs(history, cfg["top_k"]):
        epoch = row["epoch"]
        path = folder / f"epoch_{epoch:02}.pth"
        if sha256(path) != row["checkpoint_sha256"]:
            raise ValueError(f"Changed candidate {path}")
        actual = evaluate(path, paths, folder / "selection" / f"e{epoch:02}", cfg)
        if (actual["count"] != len(paths) or actual["checkpoint_sha256"] != row["checkpoint_sha256"]
                or actual["mse"] != row["selection"]["mse"]):
            raise ValueError(f"Selection data or 8-bit distortion mismatch for {path}")
        candidates.append(dict(epoch=epoch, estimated_rd=row["selection"]["loss"], **actual))

    winner = min(candidates, key=lambda c: (c["rd"], c["epoch"]))
    choice = dict(best_epoch=winner["epoch"], best_sha256=winner["checkpoint_sha256"],
                  candidates=candidates)
    lock = folder / "selection.json"
    if lock.exists() and read(lock) != choice:
        raise ValueError("Selection changed on resume")
    best = folder / "best.pth"
    if not best.exists():
        tmp = best.with_suffix(".tmp")
        shutil.copyfile(folder / f"epoch_{winner['epoch']:02}.pth", tmp)
        tmp.replace(best)
    if sha256(best) != choice["best_sha256"]:
        raise ValueError("Unexpected best.pth")
    write_json(lock, choice)
    print(folder.name, "locked selection", winner)
    return choice


def verify_pair(cfg, histories):
    from usod.e01_train import ARMS, steps_per_epoch

    a, b = (histories[arm] for arm in ARMS)
    steps = steps_per_epoch(cfg)
    if not len(a) == len(b) == cfg["epochs"]:
        raise ValueError("Unequal training budget")
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x["lr_sha256"] != y["lr_sha256"]:
            raise ValueError(f"Different backbone/aux rates at epoch {i}")
        for row in (x, y):
            if (row["steps"] != steps or row["total_steps"] != i * steps
                    or set(row["adam_steps"].values()) != {i * steps}):
                raise ValueError("Adam counts do not match the E01 budget")


def setup_device(folder, cfg):
    import torch
    from usod.run import environment

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each E01 process needs exactly one visible GPU")
    limit = cfg["allocator_limit_gib"] * 2**30
    torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory)
    target = folder / "environment.json"
    write_json(folder / "resume_environment.json" if target.exists() else target, environment())


def prepare_worker(folder, cfg, train, selection, device, wait):
    """Spawned before importing torch in this process. Never share CUDA contexts."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    status(folder, "gpu")
    select_gpu(folder, cfg, wait)
    setup_device(folder, cfg)
    from usod.check_e01 import preflight

    status(folder, "preflight")
    _, checks = preflight(cfg, train, selection, folder / "checks", fixed=True)
    write_json(folder / "preflight.json", checks)
    status(folder, "checked")
    return checks["tri"]["initial"]


def train_arm(cfg, out, arm, train, selection, log, send=None):
    import torch
    from usod.e01_train import ARMS, fit

    def on_start(arm, steps):
        if arm == ARMS[0]:
            send("start", "等预算微调已启动",
                 f"GPU {os.environ['CUDA_VISIBLE_DEVICES']}，两组梯度与独立码流预检通过，"
                 f"对照首步成功。每组 {cfg['epochs']} 轮，每轮 {steps} 步，"
                 f"批量 {cfg['batch_size']} × 累积 {cfg['grad_accum']}。")

    status(log, "training_" + arm)
    torch.cuda.empty_cache()
    history = fit(cfg, out / arm, arm, train, selection, on_start)
    torch.cuda.empty_cache()
    status(log, "selection_" + arm)
    choice = lock_best(cfg, out / arm, history, selection)
    torch.cuda.empty_cache()
    status(log, "locked_" + arm)
    return history, choice


def valid_models(cfg, out, paths, checkpoints, log):
    import torch
    from usod.e01_eval import evaluate

    if not (out / "choices.json").is_file():
        raise ValueError("Missing paired selection lock")
    for key, checkpoint in checkpoints:
        status(log, "valid_" + key)
        torch.cuda.empty_cache()
        evaluate(checkpoint, paths, out / "valid" / key, cfg)
    torch.cuda.empty_cache()
    status(log, "valid_complete")


def study(cfg, out, groups, send, pool=None):
    from usod.e01_train import ARMS
    from usod.e01_report import generate

    histories, choices = {}, {}
    control, tri = ARMS
    worker = out / "worker_tri"
    paths = groups["train"], groups["selection"]
    if pool:
        other = pool.submit(train_arm, cfg, out, tri, *paths, worker)
    histories[control], choices[control] = train_arm(cfg, out, control, *paths, out, send)
    if pool:
        status(out, "waiting_" + tri)
        histories[tri], choices[tri] = other.result()
    else:
        histories[tri], choices[tri] = train_arm(cfg, out, tri, *paths, out)
    verify_pair(cfg, histories)
    lock = out / "choices.json"
    if lock.exists() and read(lock) != choices:
        raise ValueError("Locked selections differ")
    write_json(lock, choices)

    first = [("S01", Path(cfg["checkpoint"])), (control, out / control / "best.pth")]
    second = [("S06_e14", Path(cfg["s06_checkpoint"])), (tri, out / tri / "best.pth")]
    if pool:
        other = pool.submit(valid_models, cfg, out, groups["valid"], second, worker)
        valid_models(cfg, out, groups["valid"], first, out)
        status(out, "waiting_valid_worker")
        other.result()
    else:
        valid_models(cfg, out, groups["valid"], first + second, out)
    status(out, "comparison")
    report = generate(out, cfg)
    diff = report["comparisons"]["E01_tri_v1 - E01_control"]
    lo, hi = diff["ci95"]["rd"]
    send("finish", "训练与四组真实码流评测完成",
         f"每组 {cfg['valid_count']} 张。对照第 {choices[ARMS[0]]['best_epoch']} 轮，"
         f"三模块第 {choices[ARMS[1]]['best_epoch']} 轮。"
         f"三模块减对照 ΔRD {diff['delta']['rd']:+.8f}，95% 区间 [{lo:+.8f}, {hi:+.8f}]。"
         "详见 E01/results.md。")
    status(out, "complete")


def run(args):
    out = args.out
    if out.resolve() != Path.cwd() / OUT or any(p.is_symlink() for p in out.rglob("*")):
        raise ValueError("E01 requires a dedicated, non-symlink output tree")
    out.mkdir(parents=True, exist_ok=True)
    cfg = read(Path("usod/e01.json"))
    plan = out / "plan.json"
    if plan.exists() and (not args.resume or read(plan) != cfg):
        raise ValueError("Use --resume with the original E01 plan")
    write_json(plan, cfg)
    send = partial(notify, out, stage="E01") if args.bark else lambda *args: None
    try:
        status(out, "inputs")
        if (sha256(cfg["checkpoint"]) != cfg["checkpoint_sha256"]
                or sha256(cfg["s06_checkpoint"]) != cfg["s06_sha256"]):
            raise ValueError("Unexpected S01 or S06 e14 weights")
        # Dataset checks are CPU-only. Survey the cards just before CUDA initialization.
        from usod.e01_data import prepare
        groups = prepare(cfg, out)
        status(out, "gpu")
        select_gpu(out, cfg, args.wait, exclude=args.tri_gpu)
        setup_device(out, cfg)
        from usod.check_e01 import preflight
        status(out, "preflight")
        config = out / "config.json"
        fixed = config.exists()
        if fixed:
            saved = read(config)
            if (saved != dict(cfg, batch_size=saved["batch_size"], grad_accum=saved["grad_accum"])
                    or saved["batch_size"] * saved["grad_accum"] != cfg["batch_size"] * cfg["grad_accum"]):
                raise ValueError("Changed E01 configuration")
            cfg = saved
        cfg, checks = preflight(cfg, groups["train"], groups["selection"], out / "checks", fixed=fixed)
        write_json(config, cfg)
        write_json(out / "preflight.json", checks)
        # One coordinator owns run.lock and the only transition to valid.
        with (ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
              if args.tri_gpu is not None else nullcontext()) as pool:
            if pool:
                status(out, "worker_preflight")
                probe = pool.submit(prepare_worker, out / "worker_tri", cfg, groups["train"],
                                    groups["selection"], args.tri_gpu, args.wait)
                if probe.result() != checks["control"]["initial"]:
                    raise ValueError("Different initial full-frame scores across GPUs")
            if args.check_only:
                status(out, "checked")
                return
            study(cfg, out, groups, send, pool)
    except Exception as exc:
        stage = read(out / "status.json")["stage"]
        status(out, "failed_" + stage)
        send("failed_" + stage, "实验中断", f"{stage} 出现 {type(exc).__name__}，请查看 E01/run.log。")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--tri-gpu", help="Separate GPU index for E01_tri_v1 and its valid pair")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--bark", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
