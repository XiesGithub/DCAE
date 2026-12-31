"""Strict S04/S05 merge, alignment and checks for the full S06 codec."""

import itertools
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models import DCAE
from train import RateDistortionLoss
from usod.check_s04 import check_codec
from usod.codec import load_model, sha256, write_json
from usod.distill import LabeledCrops
from usod.joint import (begin_epoch, measure_slices, optimizers, read_checkpoint, step,
                        training_mode)
from usod.records import read


def check_patch(cfg, summaries):
    """Accept only the exact delta exported from the selected S05 on the common S01."""
    path = Path(cfg["encoder_patch"])
    patch = read_checkpoint(path)
    audit = read(path.with_name("best_check.json"))
    donor = read_checkpoint(path.with_name("best.pth"))
    base = read_checkpoint(summaries["S01"]["checkpoint"])["state_dict"]
    target = read_checkpoint(cfg["checkpoint"])["state_dict"]
    if not (patch["base_sha256"] == summaries["S01"]["checkpoint_sha256"]
            and patch["best_sha256"] == audit["checkpoint_sha256"] == summaries["S05"]["checkpoint_sha256"]
            and patch["epoch"] == audit["epoch"] == donor["epoch"]):
        raise ValueError("S05 patch identity mismatch")
    if any(not torch.equal(w, target[k]) for k, w in base.items() if k.startswith("g_a.")):
        raise ValueError("S04 analysis transform no longer matches S01")
    source = donor["state_dict"]
    changed = {k for k, w in base.items() if not torch.equal(w, source[k])}
    added = source.keys() - base.keys()
    if (not added or added & target.keys() or added != set(audit["new"])
            or changed != set(audit["changed"]) or patch["state_dict"].keys() != added | changed
            or any(not k.startswith("spectral_attention.") for k in added)
            or any(not k.startswith(("g_a.0.", "g_a.1.")) for k in changed)):
        raise ValueError("Unexpected S05 changes outside the encoder patch")
    for k, w in patch["state_dict"].items():
        if w.dtype != source[k].dtype or not torch.equal(w, source[k]) or not torch.isfinite(w).all():
            raise ValueError(f"Invalid S05 patch tensor {k}")
    return dict(s05_epoch=patch["epoch"], patch_sha256=sha256(path),
                new=sorted(added), changed=sorted(changed), retained_s04=len(target) - len(changed))


def build(cfg, *, spectral_attention):
    base = read_checkpoint(cfg["checkpoint"])["state_dict"]
    weights = dict(base)
    if spectral_attention:
        patch = read_checkpoint(cfg["encoder_patch"])["state_dict"]
        if any(not k.startswith(("spectral_attention.", "g_a.0.", "g_a.1.")) for k in patch):
            raise ValueError("Refusing to overwrite S04 entropy or synthesis weights")
        weights.update(patch)
    model = DCAE.from_state_dict(weights)
    if not (model.use_physics_head and model.use_query_film and model.use_dictionary_film
            and model.use_spectral_attention == spectral_attention):
        raise ValueError("Incorrect S06 module configuration")
    for k, w in model.state_dict().items():
        if not torch.equal(w, weights[k]):
            raise ValueError(f"Incorrect restore for {k}")
    return model


def transition(cfg, model):
    """Leave the gate's hidden layer intact. A zero output projection gives identity."""
    if not model.use_spectral_attention:
        return None
    base = read_checkpoint(cfg["checkpoint"])["state_dict"]
    entries = []
    for name, p in model.named_parameters():
        if name.startswith("spectral_attention.gate.2."):
            start = torch.zeros_like(p)
        elif name.startswith(("g_a.0.", "g_a.1.")):
            start = base[name].to(p.device, copy=True)
        else:
            continue
        if p.requires_grad:
            raise ValueError(f"Cannot interpolate an active parameter: {name}")
        entries.append((p, start, p.detach().clone()))

    @torch.no_grad()
    def apply(alpha):
        for p, start, end in entries:
            if alpha == 0 or alpha == 1:
                p.copy_(end if alpha else start)
            else:
                torch.lerp(start, end, alpha, out=p)
    return apply


def check_gradients(model, main, rates):
    norms = {}
    for group in main.param_groups:
        name = group["name"]
        grads = [p.grad for p in group["params"] if p.grad is not None]
        if name not in rates:
            if grads:
                raise ValueError(f"Unexpected gradient in {name}")
            continue
        norm = torch.stack([g.norm() for g in grads]).norm().item() if grads else 0.
        if not norm > 0:
            raise ValueError(f"No gradient in {name}")
        norms[name] = norm
    for film in [*model.query_film, *model.dictionary_film]:
        if not film.affine.weight.grad.abs().max() > 0:
            raise ValueError("Inactive FiLM adapter")
    if "bottleneck" in rates and not model.entropy_bottleneck.quantiles.grad.abs().max() > 0:
        raise ValueError("Missing auxiliary gradient")
    return norms


def preflight(cfg, groups, out, folders):
    """One file across switches, one training batch, one post-update file."""
    training_mode()
    torch.manual_seed(cfg["seed"])
    model = build(cfg, spectral_attention=True).cuda().eval()
    main, aux = optimizers(model, cfg)
    ramp = transition(cfg, model)
    image = groups["valid"][0]
    # Check the same linear projection kernels as the deployed checkpoint.
    model.requires_grad_(True)
    ramp(0.)
    report = dict(identity=check_codec(model, image, out / "identity"))
    stream = Path("bin") / image.with_suffix(".bin").name
    if (out / "identity" / "joint" / stream).read_bytes() != (folders["S04"] / stream).read_bytes():
        raise ValueError("Alignment start differs from the archived S04 stream")
    ramp(1.)
    weights = model.state_dict()
    for name, w in read_checkpoint(cfg["encoder_patch"])["state_dict"].items():
        if not torch.equal(w, weights[name].cpu()):
            raise ValueError(f"Incomplete alignment endpoint for {name}")
    report["merged"] = check_codec(model, image, out / "merged", all_switches=True)
    print("S04 byte identity and all eight independent codec modes passed")
    model.requires_grad_(False)
    data = LabeledCrops(groups["train"], Path(cfg["label_cache"]), cfg["crop"])
    batch = next(iter(DataLoader(data, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)))
    batch = [x.cuda() for x in batch]
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    torch.cuda.reset_peak_memory_stats()
    report["steps"] = []
    for epoch, alpha in ((1, .5), (cfg["select_from"], 1.)):
        ramp(alpha)
        rates = begin_epoch(model, main, cfg, epoch)
        stats = step(model, batch, criterion, main, aux, cfg)
        norms = check_gradients(model, main, rates)
        result = dict(epoch=epoch, alpha=alpha, rates=rates, gradients=norms, step=stats,
                      trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        print("Disposable step", result)
        report["steps"].append(result)
    del weights, main, aux, ramp
    report["updated"] = check_codec(model, image, out / "updated")
    return report


def audit_best(folder, best, image, *, spectral_attention):
    path = folder / "best.pth"
    saved = read_checkpoint(path)
    if (saved["epoch"], saved["loss"]) != (best["epoch"], best["selection"]["loss"]):
        raise ValueError("Selected weights disagree with full-model selection history")
    model = load_model(path)
    if not (model.use_spectral_attention == spectral_attention and model.use_query_film
            and model.use_dictionary_film and model.use_physics_head
            and best["trainable"] == sum(p.numel() for p in model.parameters())):
        raise ValueError("Incorrect modules or incomplete full-model training")
    check = check_codec(model.cuda().eval(), image, folder / "checks" / "best")
    check.update(epoch=best["epoch"], checkpoint_sha256=sha256(path))
    write_json(folder / "best_check.json", check)
    return check


def switches(cfg, out, groups):
    """Fixed S06 weights. The three bits mean encoder, local Query, global K/V."""
    training_mode()
    model = load_model(out / "best.pth").cuda()
    result = {}
    for s, q, d in itertools.product((False, True), repeat=3):
        key = f"{int(s)}{int(q)}{int(d)}"
        model.use_spectral_attention = s
        model.use_physics_head = q or d
        model.use_query_film, model.use_dictionary_film = q, d
        result[key] = measure_slices(model, cfg, groups["selection"])
        print("S06 selection", key, result[key])
    write_json(out / "switches.json", result)
    return result
