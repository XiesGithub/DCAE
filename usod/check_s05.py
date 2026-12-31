"""Check S05 updates and decode its files with an unchanged S01 model."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from train import RateDistortionLoss
from usod.check_spectral import check_spectral
from usod.codec import codec, load_model, sha256, write_json
from usod.finetune import loader, save, validate
from usod.joint import read_checkpoint, training_mode
from usod.spectral import begin_epoch, build, step


@torch.no_grad()
def check_codec(cfg, model, path, folder, *, initial=False):
    with Image.open(path) as image:
        rgb = to_tensor(image.convert("RGB"))[None].cuda()
    x, padding = codec.pad(rgb, 128)
    decoder = load_model(cfg["checkpoint"]).cuda().eval()
    model.update(force=True)
    decoder.update(force=True)
    calls = []

    def capture(module, args, output):
        calls.append((output, (output - args[1]).abs().max().item()))

    with torch.backends.cudnn.flags(enabled=False), model.spectral_attention.register_forward_hook(capture):
        # Keep the caller's training switches (including likelihood noise)
        # for the forward pass. Use inference mode for the actual bitstream.
        pred = model(x, padding=padding)
        encoded = model.eval().compress(x, padding=padding)
        if "physics" in pred or len(calls) != 2 or (calls[0][1] == 0) != initial:
            raise ValueError("Unexpected S05 attention or physics activity")
        torch.testing.assert_close(calls[0][0], calls[1][0], atol=0, rtol=0)
        codec.save_bin(encoded["strings"], rgb.shape[-2:], path.name, folder)
        stream = folder / "bin" / path.with_suffix(".bin").name
        strings, shape, pad = codec.read_bin(stream)
        y, z = (len(s[0]) for s in strings)
        if (strings != encoded["strings"] or tuple(shape) != tuple(encoded["shape"])
                or pad != padding or min(y, z) == 0 or stream.stat().st_size != 12 + y + z):
            raise ValueError("Invalid S05 bitstream")
        if initial:
            original = Path(cfg["checkpoint"]).parent / "after" / "bin" / stream.name
            if stream.read_bytes() != original.read_bytes():
                raise ValueError("Zero-init S05 failed to reproduce the S01 stream")
        decoded = decoder.decompress(strings, shape)["x_hat"]
        torch.testing.assert_close(decoded, pred["x_hat"].clamp(0, 1), atol=0, rtol=0)
    return dict(image=path.name, y_bytes=y, z_bytes=z, exact_s01_decode=True,
                attention_max_change=calls[0][1], matched_s01_file=True if initial else None)


def preflight(cfg, groups, out):
    training_mode()
    report = dict(synthetic=check_spectral())
    model, optimizer = build(cfg)
    manifest = {}
    for name, spec in cfg["groups"].items():
        params = {k: p.numel() for k, p in model.named_parameters() if k.startswith(name + ".")}
        manifest[name] = dict(**spec, total=sum(params.values()), parameters=params)
    write_json(out / "parameters.json", manifest)
    folder = out / "checks"
    report["identity"] = check_codec(cfg, model.eval(), groups["valid"][0], folder / "initial",
                                     initial=True)
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    torch.manual_seed(cfg["seed"] + 1)
    x = next(iter(loader(cfg, groups["train"], True))).cuda()
    report["steps"] = []
    torch.cuda.reset_peak_memory_stats()
    for epoch in sorted({spec["start"] for spec in cfg["groups"].values()}):
        rates = begin_epoch(model, optimizer, cfg, epoch)
        stats = step(model, x, criterion, optimizer, cfg)
        norms = {}
        for name in rates:
            grads = [p.grad.norm() for p in model.get_submodule(name).parameters() if p.grad is not None]
            if not grads or not (torch.stack(grads).norm() > 0):
                raise ValueError(f"No gradient in {name}")
            norms[name] = torch.stack(grads).norm().item()
        for k, p in model.named_parameters():
            active = any(k.startswith(name + ".") for name in rates)
            if active != p.requires_grad or (not active and p.grad is not None):
                raise ValueError(f"Incorrect freeze schedule for {k}")
        record = dict(epoch=epoch, lr=rates, gradients=norms, step=stats,
                      peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        print("S05 disposable step", record)
        report["steps"].append(record)
    report["updated"] = check_codec(cfg, model, groups["train"][0], folder / "updated")
    return report


def audit_best(cfg, out, groups, best):
    """Export only new/changed tensors, guarding the future merge with S04."""
    path = out / "best.pth"
    state = read_checkpoint(path)
    if (state["epoch"], state["loss"]) != (best["epoch"], best["selection"]["loss"]):
        raise ValueError("Best checkpoint and selection history disagree")
    base = read_checkpoint(cfg["checkpoint"])["state_dict"]
    weights = state["state_dict"]
    changed = [k for k in base if not torch.equal(base[k], weights[k])]
    new = sorted(weights.keys() - base.keys())
    allowed = tuple(k + "." for k in best["lr"] if k.startswith("g_a."))
    if not new or any(not k.startswith("spectral_attention.") for k in new) or any(
        not k.startswith(allowed) for k in changed
    ):
        raise ValueError("Unexpected tensors in encoder patch")
    digest = sha256(path)
    patch = {k: weights[k] for k in new + changed}
    save(out / "encoder_patch.pth", dict(state_dict=patch, base_sha256=cfg["checkpoint_sha256"],
                                         best_sha256=digest, epoch=best["epoch"]))
    training_mode()
    model = load_model(path).cuda().eval()
    check = dict(epoch=best["epoch"], checkpoint_sha256=digest, new=new, changed=changed,
                 frozen_base_tensors=len(base) - len(changed))
    # Holding all trained weights fixed estimates dependence on the gate.
    # Before any unfreezing, switching it off yields exactly S01. Reuse its RD.
    if changed:
        model.use_spectral_attention = False
        off = validate(model, RateDistortionLoss(lmbda=cfg["lmbda"]).cuda(),
                       loader(cfg, groups["selection"], False))
        model.use_spectral_attention = True
        off_loss = off["loss"]
    else:
        off_loss = read_checkpoint(cfg["checkpoint"])["loss"]
    check["selection_off_loss"] = off_loss
    check["selection_on_minus_off"] = state["loss"] - off_loss
    check["codec"] = check_codec(cfg, model, groups["valid"][0], out / "checks" / "best")
    write_json(out / "best_check.json", check)
    return check
