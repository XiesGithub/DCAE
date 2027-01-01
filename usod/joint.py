"""Paired progressive training for the entropy model (S04) and full codec (S06)."""

import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models import DCAE
from train import RateDistortionLoss
from usod.codec import write_json
from usod.distill import LabeledCrops, losses
from usod.finetune import loader, save, validate


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def build(cfg, *, query_film, dictionary_film):
    """Use one shared decoder-side head. A single enabled branch restores its own head."""
    base = read_checkpoint(cfg["checkpoint"])["state_dict"]
    weights = dict(base)
    for enabled, ref, branch in (
        (query_film, "s02_reference", "query_film."),
        (dictionary_film, "s03_reference", "dictionary_film."),
    ):
        if not enabled:
            continue
        donor = read_checkpoint(cfg[ref]["checkpoint"])["state_dict"]
        if any(not torch.equal(donor[k], v) for k, v in base.items()):
            raise ValueError(f"{ref} has a different S01 backbone")
        # Query uses the local and the global output. Keep its complete, co-trained
        # head and take only projected K/V adapters from S03 when both are active.
        prefixes = (branch,) if query_film and branch == "dictionary_film." else (branch, "physics_head.")
        weights.update((k, v) for k, v in donor.items() if k.startswith(prefixes))
    model = DCAE.from_state_dict(weights)
    if (model.use_query_film, model.use_dictionary_film) != (query_film, dictionary_film):
        raise ValueError("Missing requested modulation weights")
    return model


def parameter_group(name, *, full=False):
    root = name.split(".")[0]
    if full and root in ("g_a", "g_s", "lrp_transforms", "spectral_attention"):
        return root
    if root in ("g_a", "g_s", "lrp_transforms", "gaussian_conditional"):
        return None
    if root in ("physics_head", "query_film", "dictionary_film"):
        return root
    if root == "dt":
        return "retrieval"
    if root == "dt_cross_attention":
        return "retrieval" if name.split(".")[2] in ("q_trans", "k") else "attention"
    if root in ("cc_mean_transforms", "cc_scale_transforms"):
        return "conditional"
    if root in ("h_z_s1", "h_z_s2"):
        return "hyper_decoder"
    if root == "h_a":
        return "hyper_encoder"
    if root == "entropy_bottleneck":
        return "aux" if name.endswith(".quantiles") else "bottleneck"
    raise ValueError(f"Unclassified parameter {name}")


def optimizers(model, cfg):
    params = {}
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        group = parameter_group(name, full=cfg.get("full_model", False))
        if group:
            params.setdefault(group, []).append(p)
        elif cfg.get("full_model"):
            raise ValueError(f"Missing optimizer group for {name}")
    aux = torch.optim.Adam(params.pop("aux"), lr=cfg["aux_learning_rate"])
    main = torch.optim.Adam([
        dict(name=k, params=ps, lr=cfg["groups"][k]["lr"]) for k, ps in params.items()
    ])
    return main, aux


def begin_epoch(model, main, cfg, epoch):
    # Frozen transforms still backpropagate the distortion through g_s and LRP.
    model.eval()
    model.gaussian_conditional.train()
    factor = cfg["gamma"] ** sum(epoch > m for m in cfg["milestones"])
    rates = {}
    for group in main.param_groups:
        key = group["name"]
        spec = cfg["groups"][key]
        active = epoch >= spec["start"]
        for p in group["params"]:
            p.requires_grad_(active)
        if active:
            rates[key] = group["lr"] = spec["lr"] * factor
    # Noise gives a z-rate gradient to h_a. The decoded context still uses STE.
    model.entropy_bottleneck.train("hyper_encoder" in rates or "bottleneck" in rates)
    model.entropy_bottleneck.quantiles.requires_grad_("bottleneck" in rates)
    if cfg.get("full_model") and epoch >= cfg["select_from"]:
        model.train()
        if not all(p.requires_grad for p in model.parameters()):
            raise ValueError("Full-model selection requested while parameters are still frozen")
    return rates


def step(model, batch, criterion, main, aux, cfg):
    main.zero_grad(set_to_none=True)
    aux.zero_grad(set_to_none=True)
    if model.use_physics_head:
        terms = losses(model, batch, criterion, cfg["physics_weight"])
    else:
        terms = criterion(model(batch), batch)
        terms["objective"] = terms["loss"]
    terms["objective"].backward()
    terms["grad_norm"] = torch.nn.utils.clip_grad_norm_(
        (p for g in main.param_groups for p in g["params"]),
        cfg["clip_max_norm"], error_if_nonfinite=True,
    )
    quantiles = model.entropy_bottleneck.quantiles
    if quantiles.requires_grad:
        # Only the entropy bottleneck's auxiliary objective updates quantiles.
        aux.zero_grad(set_to_none=True)
        terms["aux"] = model.aux_loss()
        terms["aux"].backward()
        if not torch.isfinite(quantiles.grad).all():
            raise FloatingPointError("Non-finite quantile gradient")
    stats = {k: v.item() for k, v in terms.items()}
    if not all(math.isfinite(v) for v in stats.values()):
        raise FloatingPointError(f"Non-finite objective {stats}")
    main.step()
    if quantiles.requires_grad:
        aux.step()
    return stats


def training_mode():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def fit(cfg, out, groups, arm, on_start, *, initialize=build, transition=None, extend_from=None):
    training_mode()
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pth"
    switches = cfg["arms"][arm]
    state = read_checkpoint(latest) if latest.exists() else None
    extending = state is None and extend_from is not None
    if extending:
        # Import a completed run once. Future resumes use only the local state.
        state = read_checkpoint(extend_from / "latest.pth")
        end = state["epoch"]
        if (not 0 < end < cfg["epochs"] or len(state["history"]) != end
                or state["config"] != dict(cfg, epochs=end) or state["arm"] != arm):
            raise ValueError("Only the epoch budget can change for a continuation")
        tmp = out / "best.tmp"
        shutil.copyfile(extend_from / "best.pth", tmp)
        tmp.replace(out / "best.pth")
    elif state and (state["config"] != cfg or state["arm"] != arm):
        raise ValueError("Different run or configuration")
    model = (DCAE.from_state_dict(state["state_dict"]) if state else initialize(cfg, **switches)).cuda()
    main, aux = optimizers(model, cfg)
    history = []
    select_from = cfg.get("select_from", 1)
    if not 1 <= select_from <= cfg["epochs"]:
        raise ValueError("Invalid first selection epoch")
    if state:
        if [g["name"] for g in main.param_groups] != [g["name"] for g in state["optimizer"]["param_groups"]]:
            raise ValueError("Checkpoint optimizer group order differs from model")
        main.load_state_dict(state["optimizer"])
        aux.load_state_dict(state["aux_optimizer"])
        history = state["history"]
        write_json(out / "history.json", history)
    eligible = history[select_from - 1:]
    if eligible:
        # latest is written first. Recover a best-file write interrupted by a restart.
        selected = min(eligible, key=lambda r: r["selection"]["loss"])
        best_path = out / "best.pth"
        if not best_path.exists() or read_checkpoint(best_path)["epoch"] != selected["epoch"]:
            if state["epoch"] != selected["epoch"]:
                raise ValueError("Missing earlier best checkpoint")
            save(best_path, {k: state[k] for k in ("epoch", "loss", "state_dict")})
    del state
    best_loss = min((r["selection"]["loss"] for r in eligible), default=math.inf)
    if model.use_physics_head:
        training = DataLoader(
            LabeledCrops(groups["train"], Path(cfg["label_cache"]), cfg["crop"]),
            batch_size=cfg["batch_size"], num_workers=cfg["workers"], pin_memory=True, shuffle=True,
        )
    else:
        training = loader(cfg, groups["train"], True)
    selection = loader(cfg, groups["selection"], False)
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    first_epoch = len(history) + 1
    for epoch in range(first_epoch, cfg["epochs"] + 1):
        seed = cfg["seed"] + epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        rates = begin_epoch(model, main, cfg, epoch)
        # Interpolate frozen donor weights in epoch one only. Never overwrite
        # trained weights when restoring an epoch-boundary checkpoint.
        ramp = transition(cfg, model) if epoch == 1 and transition else None
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{arm} epoch={epoch} trainable={count} lr={rates}")
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        sums = {}
        for i, batch in enumerate(training, 1):
            if ramp:
                ramp((i - 1) / (len(training) - 1) if len(training) > 1 else 1.)
            if model.use_physics_head:
                batch = [v.cuda(non_blocking=True) for v in batch]
                size = len(batch[0])
            else:
                batch = batch.cuda(non_blocking=True)
                size = len(batch)
            stats = step(model, batch, criterion, main, aux, cfg)
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + size * v
            if i <= 2 or i % 50 == 0 or i == len(training):
                print(f"{arm} epoch={epoch} batch={i}/{len(training)} "
                      f"elapsed={time.monotonic()-start:.1f}s "
                      f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} {stats}")
            if i == 1 and epoch == first_epoch and (extending or epoch == 1) and arm != "control":
                torch.cuda.synchronize()
                on_start(len(training))
        metrics = validate(model, criterion, selection)
        record = dict(
            epoch=epoch, lr=rates, trainable=count, seconds=time.monotonic()-start,
            train={k: v / len(training.dataset) for k, v in sums.items()}, selection=metrics,
        )
        history.append(record)
        print(arm, record)
        weights = dict(epoch=epoch, loss=metrics["loss"], state_dict=model.state_dict())
        save(latest, dict(**weights, arm=arm, config=cfg, history=history,
                          optimizer=main.state_dict(), aux_optimizer=aux.state_dict()))
        if epoch >= select_from and metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            save(out / "best.pth", weights)
        write_json(out / "history.json", history)
    return min(history[select_from - 1:], key=lambda r: r["selection"]["loss"])


@torch.no_grad()
def measure_slices(model, cfg, paths):
    """Per-slice entropy estimates on selection crops, never attributed rANS bytes."""
    model.eval()
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    totals = torch.zeros(model.num_slices + 2, dtype=torch.float64, device="cuda")
    for x in loader(cfg, paths, False):
        x = x.cuda(non_blocking=True)
        output = model(x)
        likelihoods = output["likelihoods"]
        parts = (*likelihoods["y"].chunk(model.num_slices, 1), likelihoods["z"])
        pixels = x.shape[-2] * x.shape[-1]
        totals[:-1] += torch.stack([-p.log2().sum() / pixels for p in parts])
        totals[-1] += criterion(output, x)["loss"].double() * len(x)
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Non-finite selection slice statistics")
    values = (totals / len(paths)).tolist()
    return dict(y=values[:-2], z=values[-2], loss=values[-1])
