"""Disposable E01 GPU integration checks. Only train/selection data are used."""

import gc
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from train import RateDistortionLoss
from usod.distill import losses
from usod.e01_data import training_loader
from usod.e01_eval import estimate, verify_codec
from usod.e01_train import ARMS, GIB, MODULES, TEACHER, Updates, build, update
from usod.finetune import save
from usod.joint import training_mode


def process_mib():
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"
    ], text=True)
    return sum(int(mib) for pid, mib in (row.split(",") for row in apps.splitlines())
               if int(pid) == os.getpid())


def teacher_gradients(model, batch, criterion, cfg):
    # Request gradients of the four teacher errors alone. A numerical zero is
    # weaker than no computational path, so require None for every non-head tensor.
    batch = [x[:1].cuda() for x in batch]
    if not batch[3].all():
        raise ValueError("Need a valid preflight teacher target")
    terms = losses(model, batch, criterion, cfg["physics_weight"])
    physics = sum(terms[k] for k in TEACHER) * (cfg["physics_weight"] / len(TEACHER))
    names, params = zip(*model.named_parameters())
    grads = torch.autograd.grad(physics, params, allow_unused=True)
    affected = {name for name, g in zip(names, grads) if g is not None}
    if affected != {name for name in names if name.startswith("physics_head.")}:
        raise ValueError("Teacher gradients escaped PhysicsHead or failed to reach it")
    norm = torch.stack([g.norm() for g in grads if g is not None]).norm()
    if not (norm.isfinite() and norm > 0):
        raise ValueError("Missing physics gradient")
    return dict(weighted_loss=physics.item(), head_norm=norm.item(), head_tensors=len(affected),
                h_a_connected=False, h_z_s1_connected=False, h_z_s2_connected=False,
                non_head_connected=0)


def gradients(model):
    roots = ["g_a", "g_s", "h_a", "h_z_s1", "h_z_s2", "entropy_bottleneck",
             "dt_cross_attention", "cc_mean_transforms", "cc_scale_transforms", "lrp_transforms"]
    if model.use_physics_head:
        roots.extend(MODULES)
        for film in [*model.query_film, *model.dictionary_film]:
            if not film.affine.weight.grad.abs().max() > 0:
                raise ValueError("Inactive FiLM slice")
    norms = {"dt": model.dt.grad.norm().item(),
             "aux": model.entropy_bottleneck.quantiles.grad.norm().item()}
    for k in roots:
        ps = [p for name, p in model.get_submodule(k).named_parameters() if name != "quantiles"]
        norms[k] = torch.stack([p.grad.norm() for p in ps]).norm().item()
    if not all(v > 0 for v in norms.values()):
        raise ValueError(f"Missing RD / module gradients {norms}")
    return norms


def trial(cfg, arm, microbatches, image, out):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    training_mode()
    model = build(cfg, arm)
    updates = Updates(model, cfg)
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    report = dict(parameters=sum(p.numel() for p in model.parameters()))
    if model.use_physics_head:
        report["teacher"] = teacher_gradients(model, microbatches[0], criterion, cfg)
    rng = torch.cuda.get_rng_state()
    report["initial"] = estimate(model, [image], cfg)
    if not torch.equal(rng, torch.cuda.get_rng_state()):
        raise ValueError("Unexpected CUDA randomness in discrete selection")
    # The second step includes the full Adam states in its peak.
    torch.manual_seed(cfg["seed"] + 1)
    for step in (1, 2):
        rates = updates.rates()
        stats = update(model, updates, criterion, microbatches)
        report[f"step{step}"] = dict(lr=rates, stats=stats, norms=gradients(model))
        print(arm, f"preflight step {step}", report[f"step{step}"])
    report.update(adam_steps=updates.audit(), peak_gib=torch.cuda.max_memory_allocated()/GIB,
                  reserved_gib=torch.cuda.max_memory_reserved()/GIB, process_mib=process_mib())
    if not 0 < report["process_mib"] <= cfg["gpu_limit_gib"] * 1024:
        raise RuntimeError("Unexpected process GPU memory usage")
    print(arm, "allocated / reserved / process MiB", report["peak_gib"] * 1024,
          report["reserved_gib"] * 1024, report["process_mib"])
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "updated.pth"
        save(path, dict(state_dict=model.state_dict()))
        del updates, model
        torch.cuda.empty_cache()
        report["codec"] = verify_codec(path, image, out / arm, cfg)
    print(arm, "independent codec", report["codec"])
    return report


def preflight(cfg, train_paths, selection_paths, out, *, fixed=False):
    out.mkdir(parents=True, exist_ok=True)
    while True:
        print("Checking microbatch", cfg["batch_size"], "accumulation", cfg["grad_accum"])
        pairs = []
        for tri in (False, True):
            loader = iter(training_loader(train_paths, dict(cfg, workers=0), tri, 1))
            pairs.append([next(loader) for _ in range(cfg["grad_accum"])])
        if any(not torch.equal(x, labeled[0]) or list(x.shape[-2:]) != cfg["crop"]
               for x, labeled in zip(*pairs)):
            raise ValueError("Mismatched paired RGB crops")
        try:
            # Test the heavier model first. These probes never enter training.
            tri = trial(cfg, ARMS[1], pairs[1], selection_paths[0], out)
            control = trial(cfg, ARMS[0], pairs[0], selection_paths[0], out)
            if control["initial"] != tri["initial"]:
                raise ValueError("Non-identity initialization of the three modules")
            return cfg, dict(batch_size=cfg["batch_size"], grad_accum=cfg["grad_accum"],
                             paired_crops=True, identity=True, control=control, tri=tri)
        except torch.cuda.OutOfMemoryError:
            if fixed or cfg["batch_size"] <= 1:
                raise
            print("Allocator budget reached during probe, reducing both microbatches")
        gc.collect()
        torch.cuda.empty_cache()
        cfg = dict(cfg, batch_size=cfg["batch_size"] // 2, grad_accum=cfg["grad_accum"] * 2)
