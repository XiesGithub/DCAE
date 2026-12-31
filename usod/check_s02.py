"""GPU integration checks for S02 or S03 on S01 weights and aligned crops."""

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


@torch.no_grad()
def check_dictionary(model, rgb):
    # Hold both queries and the base dictionary fixed while changing image 2's water.
    water = model(rgb[:2])["physics"]["water"]
    assert len(water) == 2 and not torch.equal(water[0], water[1])
    attention = model.dt_cross_attention[0]
    features = torch.randn(1, attention.x_trans.in_features, 8, 8, device=rgb.device).repeat(2, 1, 1, 1)
    atoms = model.dt.repeat(2, 1, 1)
    film = model.dictionary_film[0]
    same = film(water[:1].repeat(2, 1))
    different = film(water)
    assert all(term.shape == (2, 1, atoms.size(-1)) for term in different)
    probs = []
    hook = attention.softmax.register_forward_hook(lambda m, x, p: probs.append(p))
    reference = attention(features, atoms, dictionary_modulation=same)
    key_only = attention(features, atoms, dictionary_modulation=(different[0], *same[1:]))
    both = attention(features, atoms, dictionary_modulation=different)
    hook.remove()
    assert torch.equal(reference[0], key_only[0]) and torch.equal(reference[0], both[0])
    assert not torch.equal(probs[0][1], probs[1][1]) and not torch.equal(reference[1], key_only[1])
    assert torch.equal(probs[1], probs[2]) and not torch.equal(key_only[1], both[1])
    print("Water intervention, max softmax change", (probs[0] - probs[1]).abs().max().item(),
          "max V-only output change", (key_only - both).abs().max().item())


@torch.no_grad()
def check_switches(model, cfg, x, full, filename):
    # Only this compatibility check uses S02 parameters. Never train on them.
    checkpoint = Path(cfg["s02_reference"]["checkpoint"])
    local = load_model(checkpoint).cuda().eval()
    local.update(force=True)
    saved, _, _ = codec.read_bin(checkpoint.parent / "after/bin" / Path(filename).with_suffix(".bin"))
    assert local.use_query_film and local.dictionary_film is None
    assert local.compress(full)["strings"] == saved
    weights = local.state_dict()
    weights.update({k: v for k, v in model.state_dict().items() if k.startswith("dictionary_film.")})
    joint = DCAE.from_state_dict(weights).cuda().eval()
    assert joint.use_query_film and joint.use_dictionary_film
    joint.use_dictionary_film = False
    assert torch.equal(joint(x)["x_hat"], local(x)["x_hat"])
    joint.use_dictionary_film = True
    both = joint(x)["x_hat"]
    assert not torch.equal(both, local(x)["x_hat"])
    joint.use_query_film = False
    assert not torch.equal(joint(x)["x_hat"], both)
    joint.physics_head.load_state_dict(model.physics_head.state_dict())
    assert torch.equal(joint(x)["x_hat"], model(x)["x_hat"])
    print("Historical S02 bytes and independent switches on a joint model verified")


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
    dictionary = cfg.get("dictionary_film", False)
    assert model.use_dictionary_film == dictionary and model.use_query_film == cfg["query_film"]
    if dictionary:
        assert model.query_film is None and len(model.dictionary_film) == model.num_slices
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    branch = "dictionary_film." if dictionary else "query_film."
    assert trainable and all(n.startswith(("physics_head.", branch)) for n in trainable)
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == {
        id(p) for p in model.parameters() if p.requires_grad
    }
    with torch.no_grad():
        original, initial = baseline(x), model(x)
        assert torch.equal(original["x_hat"], initial["x_hat"])
        for key in ("y", "z"):
            assert torch.equal(original["likelihoods"][key], initial["likelihoods"][key])
        # Reproduce one historical S01 file byte-for-byte before the first update.
        filename = checkpoint.with_name("valid.txt").read_text(encoding="utf-8").splitlines()[0]
        with Image.open(root / "valid/images" / filename) as im:
            full, _ = codec.pad(to_tensor(im.convert("RGB"))[None].cuda(), 128)
        saved, _, _ = codec.read_bin(checkpoint.parent / "after/bin" / Path(filename).with_suffix(".bin"))
        assert model.compress(full)["strings"] == saved
        print("Identity at initialization and historical S01 y/z bytes verified", filename)

    criterion = RateDistortionLoss(lmbda=cfg["lmbda"], type="mse")
    train_adapters(model)
    stats = step(model, batch, criterion, optimizer, cfg)
    films = model.dictionary_film if dictionary else model.query_film
    for module in [model.physics_head, *films]:
        assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
        assert any(p.grad.abs().max() > 0 for p in module.parameters())
    if dictionary:
        for film in films:
            assert all(g.abs().max() > 0 for g in film.affine.weight.grad.chunk(3))
    print("First joint step", stats)
    optimizer.zero_grad(set_to_none=True)
    terms = losses(model, batch, criterion, cfg["physics_weight"])
    terms["loss"].backward()  # isolate the RD path after the zero-initialized layer opens
    heads = [model.physics_head.global_water]
    if dictionary:
        assert all(p.grad is None for p in model.physics_head.local.parameters())
    else:
        heads.append(model.physics_head.local)
    for module in heads:
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
                   for p in module.parameters())
    print("RD-only global head gradient norm", model.physics_head.global_water[-1].weight.grad.norm().item())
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
        reloaded.use_dictionary_film = False
        head_only = reloaded(x)
        assert "physics" in head_only and torch.equal(head_only["x_hat"], original["x_hat"])
        reloaded.use_physics_head = False
        disabled = reloaded(x)
        assert "physics" not in disabled and torch.equal(disabled["x_hat"], original["x_hat"])
        print("Frozen base, active modulation, head-only mode, exact independent decode verified")
        if dictionary:
            check_dictionary(model, batch[0])
            check_switches(model, cfg, x, full, filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("usod/s02.json"))
    parser.add_argument("--cache", type=Path, default=Path("runs/usod_0067/S02/labels"))
    args = parser.parse_args()
    check(json.loads(args.config.read_text(encoding="utf-8")), args.cache)
