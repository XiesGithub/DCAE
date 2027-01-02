"""Full-codec paired updates and epoch-boundary recovery for E01."""

import hashlib
import math
import struct
import time

import torch

from models import DCAE
from train import RateDistortionLoss
from usod.distill import losses
from usod.finetune import save
from usod.joint import read_checkpoint, training_mode
from usod.records import sha256, write_json

ARMS = ("E01_control", "E01_tri_v1")
MODULES = ("physics_head", "query_film", "dictionary_film", "spectral_attention")
TEACHER = ("distance", "water", "transmission", "backscatter")
GIB = 2 ** 30


def steps_per_epoch(cfg):
    steps, extra = divmod(cfg["train_count"] - cfg["selection_count"],
                          cfg["batch_size"] * cfg["grad_accum"])
    if extra or not steps:
        raise ValueError("E01 requires complete effective batches")
    return steps


def build(cfg, arm, state=None):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(cfg["seed"])
    tri = arm == ARMS[1]
    if state is None:
        base = read_checkpoint(cfg["checkpoint"])
        model = DCAE.from_state_dict(base["state_dict"])
        if base["epoch"] != 9 or any(getattr(model, k) is not None for k in MODULES):
            raise ValueError("Need the original unmodified S01 e9")
        if tri:
            model.add_physics(query_film=True, dictionary_film=True)
            model.add_spectral_attention()
    else:
        if state["arm"] != arm or state["config"] != cfg:
            raise ValueError("E01 checkpoint configuration mismatch")
        model = DCAE.from_state_dict(state["state_dict"])
    if any(getattr(model, "use_" + k) != tri for k in MODULES):
        raise ValueError("Unexpected E01 architecture")
    return model.cuda().train()


class Updates:
    """One update of each Adam per effective batch, with identical backbone rates."""

    def __init__(self, model, cfg, state=None):
        self.cfg = cfg
        self.warm = steps_per_epoch(cfg) * cfg["warmup_epochs"]
        self.total = steps_per_epoch(cfg) * cfg["epochs"]
        params = {"backbone": [], "aux": [], "modules": []}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                raise ValueError(f"Unexpected frozen parameter {name}")
            kind = "modules" if name.split(".")[0] in MODULES else "backbone"
            params["aux" if name.endswith(".quantiles") else kind].append(p)
        if len(params["aux"]) != 1 or params["aux"][0] is not model.entropy_bottleneck.quantiles:
            raise ValueError("Unexpected auxiliary parameters")
        peak = dict(backbone=cfg["learning_rate"], modules=cfg["module_lr"],
                    aux=cfg["aux_learning_rate"])
        low = dict(backbone=cfg["min_lr"], modules=cfg["module_min_lr"])
        self.opts = {k: torch.optim.Adam(ps, lr=peak[k], fused=True)
                     for k, ps in params.items() if ps}
        self.cosine = {
            k: torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=self.total - self.warm - 1, eta_min=low[k]
            ) for k, opt in self.opts.items() if k != "aux"
        }
        self.done = 0
        if state:
            self.done = state["epoch"] * steps_per_epoch(cfg)
            for k, opt in self.opts.items():
                opt.load_state_dict(state["optimizers"][k])
            for k, scheduler in self.cosine.items():
                scheduler.load_state_dict(state["schedulers"][k])
            self.audit()

    def rates(self):
        if self.done >= self.total:
            raise ValueError("Training budget exhausted")
        if self.done <= self.warm:
            # Restore both cosine bases once, before the very first cosine update.
            lr = self.cfg["learning_rate"]
            if self.done < self.warm:
                start = self.cfg["warmup_lr"]
                lr = start + (lr - start) * self.done / (self.warm - 1)
            self.opts["backbone"].param_groups[0]["lr"] = lr
            if "modules" in self.opts:
                key = "module_warmup_lr" if self.done < self.warm else "module_lr"
                self.opts["modules"].param_groups[0]["lr"] = self.cfg[key]
        return {k: opt.param_groups[0]["lr"] for k, opt in self.opts.items()}

    def advance(self):
        for opt in self.opts.values():
            opt.step()
        self.done += 1
        if self.warm < self.done < self.total:
            for scheduler in self.cosine.values():
                scheduler.step()

    def audit(self):
        phase = min(max(self.done - self.warm, 0), self.total - self.warm - 1)
        if any(s.last_epoch != phase for s in self.cosine.values()):
            raise ValueError("Cosine phase mismatch")
        for name, opt in self.opts.items():
            counts = torch.stack([opt.state[p]["step"] for p in opt.param_groups[0]["params"]])
            if not (counts == self.done).all():
                raise ValueError(f"Unexpected Adam update count in {name}")
        return {k: self.done for k in self.opts}

    def state(self):
        return dict(optimizers={k: v.state_dict() for k, v in self.opts.items()},
                    schedulers={k: v.state_dict() for k, v in self.cosine.items()})


def update(model, updates, criterion, batches):
    cfg = updates.cfg
    tri = model.use_physics_head
    for opt in updates.opts.values():
        opt.zero_grad(set_to_none=True)
    n = cfg["grad_accum"]
    if len(batches) != n:
        raise ValueError("Incomplete accumulation")
    # Mask invalid depth across the whole effective batch, including an
    # all-invalid microbatch. Every RGB sample still contributes to RD.
    counts = [int(b[3].sum()) for b in batches] if tri else [0] * n
    total = max(sum(counts), 1)
    stats = {}
    for batch, valid in zip(batches, counts):
        if tri:
            batch = [v.cuda(non_blocking=True) for v in batch]
            terms = losses(model, batch, criterion, cfg["physics_weight"] * n * valid / total)
        else:
            x = batch.cuda(non_blocking=True)
            terms = criterion(model(x), x)
            terms["objective"] = terms["loss"]
        (terms["objective"] / n).backward()
        for k, v in terms.items():
            weight = valid / total if k in TEACHER else 1 / n
            stats[k] = stats.get(k, 0.) + v.detach() * weight
        del terms

    # A joint clip would let a large teacher gradient rescale the backbone.
    for k in updates.cosine:
        stats["norm_" + k] = torch.nn.utils.clip_grad_norm_(
            updates.opts[k].param_groups[0]["params"], cfg["clip_max_norm"], error_if_nonfinite=True
        )
    updates.opts["aux"].zero_grad(set_to_none=True)
    aux = model.aux_loss()
    aux.backward()
    stats["aux"] = aux.detach()
    stats["norm_aux"] = model.entropy_bottleneck.quantiles.grad.norm()
    metrics = dict(zip(stats, torch.stack(list(stats.values())).tolist()))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError(f"Nonfinite training update {metrics}")
    updates.advance()
    return metrics


def top_epochs(history, k):
    return sorted(history, key=lambda r: (r["selection"]["loss"], r["epoch"]))[:k]


def fit(cfg, folder, arm, train_paths, selection_paths, on_start):
    from usod.e01_data import training_loader
    from usod.e01_eval import estimate

    training_mode()
    steps = steps_per_epoch(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pth"
    state = read_checkpoint(latest) if latest.exists() else None
    model = build(cfg, arm, state)
    updates = Updates(model, cfg, state)
    history = state["history"] if state else []
    if state and [h["epoch"] for h in history] != list(range(1, state["epoch"] + 1)):
        raise ValueError("Incomplete epoch history")
    del state
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        model.train()
        torch.manual_seed(cfg["seed"] + epoch)
        training = training_loader(train_paths, cfg, model.use_physics_head, epoch)
        if len(training) != steps * cfg["grad_accum"]:
            raise ValueError("E01 epoch length mismatch")
        batches = iter(training)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        totals = {}
        trace = hashlib.sha256()
        for i in range(1, steps + 1):
            rates = updates.rates()
            trace.update(struct.pack(">dd", rates["backbone"], rates["aux"]))
            stats = update(model, updates, criterion, [next(batches) for _ in range(cfg["grad_accum"])])
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.) + v
            if i == 1:
                initial = rates
                torch.cuda.synchronize()
                if epoch == 1:
                    on_start(arm, steps)
            if i <= 2 or i % 50 == 0 or i == steps:
                print(f"{arm} epoch={epoch} step={i}/{steps} lr={rates} "
                      f"elapsed={time.monotonic()-start:.1f}s "
                      f"peak_GiB={torch.cuda.max_memory_allocated()/GIB:.2f} "
                      f"reserved_GiB={torch.cuda.max_memory_reserved()/GIB:.2f} {stats}")
        del batches
        for opt in updates.opts.values():
            opt.zero_grad(set_to_none=True)
        counts = updates.audit()
        metrics = estimate(model, selection_paths, cfg)
        if metrics["count"] != cfg["selection_count"] or not math.isfinite(metrics["loss"]):
            raise ValueError("Invalid selection estimate")
        row = dict(epoch=epoch, steps=steps, total_steps=updates.done, adam_steps=counts,
                   lr=initial, lr_end=rates, lr_sha256=trace.hexdigest(),
                   train={k: v / steps for k, v in totals.items()}, selection=metrics,
                   peak_gib=torch.cuda.max_memory_allocated()/GIB,
                   reserved_gib=torch.cuda.max_memory_reserved()/GIB, seconds=time.monotonic()-start)
        history.append(row)
        print(arm, row)
        # Save a contender before committing the epoch. Prune only superseded
        # contenders after the new recovery point has been atomically published.
        weights = dict(epoch=epoch, arm=arm, estimated_rd=metrics["loss"], state_dict=model.state_dict())
        keep = {r["epoch"] for r in top_epochs(history, cfg["top_k"])}
        if epoch in keep:
            path = folder / f"epoch_{epoch:02}.pth"
            save(path, weights)
            row["checkpoint_sha256"] = sha256(path)
        save(latest, dict(**weights, config=cfg, history=history, **updates.state()))
        for old in top_epochs(history[:-1], cfg["top_k"]):
            if old["epoch"] not in keep:
                (folder / f"epoch_{old['epoch']:02}.pth").unlink(missing_ok=True)
        write_json(folder / "history.json", history)
    write_json(folder / "history.json", history)
    if updates.done != updates.total:
        raise ValueError("Incomplete training budget")
    return history
