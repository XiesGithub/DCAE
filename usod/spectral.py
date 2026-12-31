"""Train just the S05 attention and its two adjacent analysis blocks."""

import math
import random
import time

import numpy as np
import torch

from models import DCAE
from train import RateDistortionLoss
from usod.codec import load_model, write_json
from usod.finetune import loader, save, validate
from usod.joint import read_checkpoint, training_mode


def build(cfg, state=None):
    torch.manual_seed(cfg["seed"])
    if state is None:
        model = load_model(cfg["checkpoint"])
        model.add_spectral_attention()
    else:
        model = DCAE.from_state_dict(state["state_dict"])
    if not model.use_spectral_attention or any(
        m is not None for m in (model.physics_head, model.query_film, model.dictionary_film)
    ):
        raise ValueError("S05 requires only the encoder adapter")
    model.requires_grad_(False).cuda()
    if set(cfg["groups"]) != {"spectral_attention", "g_a.0", "g_a.1"}:
        raise ValueError("Unexpected S05 trainable groups")
    optimizer = torch.optim.Adam([
        dict(name=name, params=model.get_submodule(name).parameters(), lr=spec["lr"])
        for name, spec in cfg["groups"].items()
    ])
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
    return model, optimizer


def begin_epoch(model, optimizer, cfg, epoch):
    # The two likelihood models need additive noise for a rate gradient to
    # the encoder. Decoded latents still use the original straight-through round.
    model.eval()
    model.gaussian_conditional.train()
    model.entropy_bottleneck.train()
    factor = cfg["gamma"] ** sum(epoch > m for m in cfg["milestones"])
    rates = {}
    for group in optimizer.param_groups:
        name = group["name"]
        spec = cfg["groups"][name]
        active = epoch >= spec["start"]
        model.get_submodule(name).requires_grad_(active).train(active)
        if active:
            rates[name] = group["lr"] = spec["lr"] * factor
    return rates


def step(model, x, criterion, optimizer, cfg):
    optimizer.zero_grad(set_to_none=True)
    terms = criterion(model(x), x)
    terms["loss"].backward()
    terms["grad_norm"] = torch.nn.utils.clip_grad_norm_(
        (p for group in optimizer.param_groups for p in group["params"]),
        cfg["clip_max_norm"], error_if_nonfinite=True,
    )
    stats = {k: t.item() for k, t in terms.items()}
    if not all(math.isfinite(v) for v in stats.values()):
        raise FloatingPointError(f"Invalid training step {stats}")
    optimizer.step()
    return stats


def fit(cfg, out, groups, on_start):
    training_mode()
    latest, best = out / "latest.pth", out / "best.pth"
    state = read_checkpoint(latest) if latest.exists() else None
    if state and state["config"] != cfg:
        raise ValueError("Different S05 resume configuration")
    model, optimizer = build(cfg, state)
    history = state["history"] if state else []
    best_loss = math.inf
    if history:
        selected = min(history, key=lambda r: r["selection"]["loss"])
        best_loss = selected["selection"]["loss"]
        # Recover if interrupted after writing latest and before updating best.
        if not best.exists() or read_checkpoint(best)["epoch"] != selected["epoch"]:
            if state["epoch"] != selected["epoch"]:
                raise ValueError("Missing earlier best checkpoint")
            save(best, {k: state[k] for k in ("epoch", "loss", "state_dict")})
        write_json(out / "history.json", history)
    del state
    training = loader(cfg, groups["train"], True)
    selection = loader(cfg, groups["selection"], False)
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        seed = cfg["seed"] + epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        rates = begin_epoch(model, optimizer, cfg, epoch)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"S05 epoch={epoch} trainable={count} lr={rates}")
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        sums = {}
        for i, batch in enumerate(training, 1):
            stats = step(model, batch.cuda(non_blocking=True), criterion, optimizer, cfg)
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.) + v * len(batch)
            if i <= 2 or i % 50 == 0 or i == len(training):
                print(f"epoch={epoch} batch={i}/{len(training)} elapsed={time.monotonic()-start:.1f}s "
                      f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} {stats}")
            if i == 1 and epoch == 1:
                torch.cuda.synchronize()
                on_start(len(training))
        metrics = validate(model, criterion, selection)
        record = dict(
            epoch=epoch, lr=rates, trainable=count, seconds=time.monotonic()-start,
            train={k: v / len(training.dataset) for k, v in sums.items()}, selection=metrics,
        )
        history.append(record)
        print("S05", record)
        weights = dict(epoch=epoch, loss=metrics["loss"], state_dict=model.state_dict())
        save(latest, dict(**weights, config=cfg, history=history, optimizer=optimizer.state_dict()))
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            save(best, weights)
        write_json(out / "history.json", history)
    return min(history, key=lambda r: r["selection"]["loss"])
