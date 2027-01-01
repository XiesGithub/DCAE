"""Paired S04 and S06 continuations at the original terminal learning rates."""

import argparse
import csv
import os
from functools import partial
from pathlib import Path

from usod.notify import notify
from usod.records import read, sha256, status, write_json
from usod.s06 import select_gpu

ROOT = Path("runs/usod_0067")
START, END = 10, 15
STAGES = ("S06", "S04")


def selected(cfg, history):
    return min(history[cfg.get("select_from", 1) - 1:], key=lambda r: r["selection"]["loss"])


def historical_curves(out, groups):
    """Only the training holdout is used to choose checkpoints, including on extension."""
    rows = []
    for i in range(1, 7):
        stage = f"S{i:02d}"
        src = ROOT / stage
        cfg = read(src / "config.json")
        if (cfg != read(Path("usod") / f"{stage.lower()}.json") or cfg["epochs"] != START
                or read(src / "status.json")["stage"] != "complete"):
            raise ValueError(f"Incompatible source run {stage}")
        for split in groups:
            manifest = f"{split}.txt"
            if (src / manifest).read_bytes() != (out / manifest).read_bytes():
                raise ValueError(f"Different split for {stage}/{manifest}")
        for suffix in (("", "control") if stage in STAGES else ("",)):
            history = read(src / suffix / "history.json")
            if [r["epoch"] for r in history] != list(range(1, START + 1)):
                raise ValueError(f"Incomplete history in {src / suffix}")
            values = [r["selection"]["loss"] for r in history]
            best = selected(cfg, history)
            rows.append([stage + ("_control" if suffix else ""), best["epoch"],
                         best["selection"]["loss"], *values, values[9] - values[7],
                         values[9] - best["selection"]["loss"]])
    with (out / "history_10.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "best_epoch", "best_estimated_rd", *[f"e{i}" for i in range(1, 11)],
                    "delta_10_8", "delta_10_best"])
        w.writerows(rows)


def audit(src, cfg, arm):
    """Check model identity, full history, both Adam step counts and selection."""
    import torch
    from usod.joint import read_checkpoint

    state = read_checkpoint(src / "latest.pth")
    best = read_checkpoint(src / "best.pth")
    history = state["history"]
    n = cfg["epochs"]
    if (state["arm"] != arm or state["config"] != cfg or state["epoch"] != n
            or history != read(src / "history.json") or state["loss"] != history[-1]["selection"]["loss"]
            or [r["epoch"] for r in history] != list(range(1, n + 1))):
        raise ValueError(f"Incompatible checkpoint or history in {src}")
    choice = selected(cfg, history)
    if (best["epoch"], best["loss"]) != (choice["epoch"], choice["selection"]["loss"]):
        raise ValueError(f"Wrong selected checkpoint in {src}")
    if best["epoch"] == n and any(not torch.equal(w, best["state_dict"][k])
                                  for k, w in state["state_dict"].items()):
        raise ValueError(f"Selected and final weights differ at the same epoch in {src}")
    steps = (cfg["train_count"] - cfg["selection_count"] + cfg["batch_size"] - 1) // cfg["batch_size"]
    counts = {}
    for key in ("optimizer", "aux_optimizer"):
        opt = state[key]
        for group in opt["param_groups"]:
            name = group.get("name", "aux")
            start = cfg["groups"]["bottleneck" if name == "aux" else name]["start"]
            lr = cfg["aux_learning_rate"] if name == "aux" else history[START - 1]["lr"][name]
            expected = (n - start + 1) * steps
            actual = {opt["state"][p]["step"].item() for p in group["params"]}
            if actual != {expected} or lr != group["lr"]:
                raise ValueError(f"Unexpected {name} Adam steps or LR in {src}")
            counts[name] = expected
    if set(counts) != set(history[-1]["lr"]) | {"aux"}:
        raise ValueError(f"Incomplete optimizer in {src}")
    return dict(steps=counts, best_epoch=best["epoch"], best_sha256=sha256(src / "best.pth"),
                latest_sha256=sha256(src / "latest.pth"))


def train(out, cfg, groups, name, arm, src, original, on_start):
    from usod.joint import fit

    folder = out / name
    status(out, "train_" + name)
    continued = dict(cfg, epochs=END)
    best = fit(continued, folder, groups, arm, on_start, extend_from=src)
    checked = audit(folder, continued, arm)
    history = read(folder / "history.json")
    if (history[:START] != read(src / "history.json") or best["epoch"] != checked["best_epoch"]
            or any(row["lr"] != history[START - 1]["lr"] or row["trainable"] != history[START - 1]["trainable"]
                   for row in history[START:])):
        raise ValueError(f"Continuation changed history, rates or trainable parameters in {name}")
    if best["epoch"] <= START and checked["best_sha256"] != original["best_sha256"]:
        raise ValueError(f"Changed original best weights in {name}")
    write_json(folder / "audit.json", checked)
    return dict(history=history, old_epoch=original["best_epoch"], best_epoch=best["epoch"])


def evaluate_trial(out, cfg, groups, name, src, trial):
    """Evaluate each distinct new endpoint once. Never recompute a source evaluation."""
    import torch
    from usod.codec import evaluate
    from usod.run import verify_evaluation

    folder = out / name
    paths = {trial["old_epoch"]: src / "best.pth"}
    paths.setdefault(trial["best_epoch"], folder / "best.pth")
    paths.setdefault(START, src / "latest.pth")
    paths.setdefault(END, folder / "latest.pth")
    evaluations = {}
    for epoch, checkpoint in sorted(paths.items()):
        if epoch == trial["old_epoch"]:
            dest = src / "after"
        else:
            status(out, f"codec_{name}_e{epoch}")
            dest = folder / f"e{epoch}"
            torch.cuda.empty_cache()
            evaluate(cfg, checkpoint, dest, pretrained=False, timed=True)
        verify_evaluation(sha256(checkpoint), dest, groups["valid"])
        evaluations[epoch] = dest
    trial["evaluations"] = evaluations


def run(args, send):
    out = args.out
    configs = {k: read(ROOT / k / "config.json") for k in STAGES}
    config = dict(start=START, end=END, source_configs=configs, root=str(ROOT))
    cfg = configs["S06"]
    status(out, "gpu")
    select_gpu(cfg, out, args.wait)

    import torch
    from usod.finetune import split_train
    from usod.labels import prepare
    from usod.run import environment, verify_evaluation

    torch.set_num_threads(1)
    status(out, "inputs")
    groups = split_train(cfg, out)
    historical_curves(out, groups)
    jobs = {}
    inputs = {}
    for stage, spec in configs.items():
        for arm in (stage, "control"):
            name = stage if arm == stage else stage + "_control"
            src = ROOT / stage / ("" if arm == stage else arm)
            jobs[name] = (spec, arm, src)
            inputs[name] = audit(src, spec, arm)
            verify_evaluation(inputs[name]["best_sha256"], src / "after", groups["valid"])
            print(name, inputs[name])
    config["inputs"] = inputs
    if (out / "config.json").exists() and read(out / "config.json") != config:
        raise ValueError("Changed source checkpoint or configuration")
    write_json(out / "config.json", config)
    write_json(out / ("resume_environment.json" if args.resume else "environment.json"), environment())
    prepare(groups["train"], Path(cfg["label_cache"]), cfg["workers"], read_only=True)

    def on_start(steps):
        send("start", "轮次对照续训已启动",
             f"GPU {os.environ['CUDA_VISIBLE_DEVICES']}，首步成功。S04、S06 及各自对照从第 {START} 轮"
             f"续至第 {END} 轮，每轮 {steps} 步，保留主辅 Adam 和末段学习率。")

    trials = {}
    for name, (spec, arm, src) in jobs.items():
        torch.cuda.empty_cache()
        trials[name] = train(out, spec, groups, name, arm, src, inputs[name], on_start)
    # Lock all choices before accessing any new valid scores.
    write_json(out / "choices.json", {k: {e: t[e] for e in ("old_epoch", "best_epoch")}
                                      for k, t in trials.items()})
    for name, (spec, _, src) in jobs.items():
        evaluate_trial(out, spec, groups, name, src, trials[name])

    status(out, "comparison")
    from usod.compare_epochs import compare_epochs
    result = compare_epochs(out, groups, trials)
    write_json(out / "comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "S06/epochs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--bark", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() == ROOT.resolve() or (out / "latest.pth").exists():
        raise ValueError("Keep the study separate from the original training directories")
    if (out / "config.json").exists():
        saved = read(out / "config.json")
        if not args.resume or (saved.get("start"), saved.get("end")) != (START, END):
            raise ValueError("Choose a fresh output or --resume the same study")
    send = partial(notify, out, stage="S06") if args.bark else lambda *args: None
    try:
        path = out / "comparison.json"
        result = read(path) if path.exists() else run(args, send)
        delta = result["fixed"]
        send("finish", "轮次对照训练及实测完成",
             f"第 {END} 轮减第 {START} 轮实际 RD，"
             + "，".join(f"{k} {v['delta']['rd']:+.8f}" for k, v in delta.items())
             + "。详见 S06/epochs/results.md。")
        status(out, "complete")
    except Exception as exc:
        status(out, "failed")
        send("failed", "轮次对照中断", f"{type(exc).__name__}，请查看 S06/epochs/run.log。")
        raise


if __name__ == "__main__":
    main()
