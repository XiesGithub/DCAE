"""GPU integration checks on S01 weights and real, aligned training crops."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor

from models import DCAE
from train import RateDistortionLoss
from usod.codec import codec, load_model, sha256
from usod.distill import LabeledCrops, build, losses, step, train_adapters


def check(cfg, cache):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = Path(cfg["checkpoint"])
    assert sha256(checkpoint) == cfg["checkpoint_sha256"]
    root = Path(cfg["dataset"]).expanduser()
    names = checkpoint.with_name("train.txt").read_text(encoding="utf-8").splitlines()
    files = [root / "train/images" / n for n in names[:cfg["batch_size"]]]
    data = LabeledCrops(files, cache, cfg["crop"])
    batch = [v.cuda() for v in next(iter(DataLoader(data, batch_size=len(files))))]
    x = batch[0][:1]
    model, optimizer = build(cfg, "cuda")
    baseline = load_model(checkpoint).cuda().eval()
    model.eval()
    for net in (baseline, model):
        net.update(force=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("physics_head.", "query_film.")) for n in trainable)
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == {
        id(p) for p in model.parameters() if p.requires_grad
    }
    with torch.no_grad():
        original, initial = baseline(x), model(x)
        assert torch.equal(original["x_hat"], initial["x_hat"])
        for key in ("y", "z"):
            assert torch.equal(original["likelihoods"][key], initial["likelihoods"][key])
        # Reproduce one historical S01 file byte-for-byte before the first update.
        name = checkpoint.with_name("valid.txt").read_text(encoding="utf-8").splitlines()[0]
        with Image.open(root / "valid/images" / name) as im:
            full, _ = codec.pad(to_tensor(im.convert("RGB"))[None].cuda(), 128)
        saved, _, _ = codec.read_bin(checkpoint.parent / "after/bin" / Path(name).with_suffix(".bin"))
        assert model.compress(full)["strings"] == saved
        print("Identity at initialization and historical S01 y/z bytes verified", name)

    criterion = RateDistortionLoss(lmbda=cfg["lmbda"], type="mse")
    train_adapters(model)
    stats = step(model, batch, criterion, optimizer, cfg)
    for module in [model.physics_head, *model.query_film]:
        assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
        assert any(p.grad.abs().max() > 0 for p in module.parameters())
    print("First joint step", stats)
    optimizer.zero_grad(set_to_none=True)
    terms = losses(model, batch, criterion, cfg["physics_weight"])
    terms["loss"].backward()  # isolate the RD path after the zero-initialized layer opens
    for module in (model.physics_head.local, model.physics_head.global_water):
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
                   for p in module.parameters())
    print("RD-only head gradient norm", model.physics_head.local.weight.grad.norm().item())
    for name, param in model.named_parameters():
        if name not in trainable:
            assert param.grad is None and torch.equal(param, baseline.get_parameter(name)), name

    with torch.no_grad():
        model.eval()
        reloaded = DCAE.from_state_dict(model.state_dict()).cuda().eval()
        calls = []
        def trace(module, inputs, output):
            calls.append(output)
        model.physics_head.register_forward_hook(trace)
        reloaded.physics_head.register_forward_hook(trace)
        y = model(x)
        enc = model.compress(x)
        assert len(enc["strings"]) == 2 and enc["strings"][1] == baseline.compress(x)["strings"][1]
        dec = reloaded.decompress(enc["strings"], enc["shape"])
        assert len(calls) == 3
        assert all(torch.equal(calls[0][k], f[k]) for f in calls[1:] for k in f)
        assert not torch.equal(y["para"]["means"], original["para"]["means"])
        assert torch.equal(y["x_hat"].clamp(0, 1), dec["x_hat"])
        reloaded.use_query_film = False
        head_only = reloaded(x)
        assert "physics" in head_only and torch.equal(head_only["x_hat"], original["x_hat"])
        reloaded.use_physics_head = False
        disabled = reloaded(x)
        assert "physics" not in disabled and torch.equal(disabled["x_hat"], original["x_hat"])
        print("Frozen base, active modulation, head-only mode, exact independent decode verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s02.json"))
    parser.add_argument("--cache", type=Path, default=Path("runs/usod_0067/S02/labels"))
    args = parser.parse_args()
    check(json.loads(args.config.read_text(encoding="utf-8")), args.cache)
