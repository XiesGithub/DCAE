"""Verify S04 routing and real bitstreams with a separately loaded decoder."""

from contextlib import ExitStack

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from models import DCAE
from usod.codec import codec


def _trace(net, stack, calls):
    def capture(name):
        def hook(module, inputs, output):
            if name in calls:
                raise RuntimeError(f"Repeated call to {name}")
            calls[name] = output
        return hook

    for name, module in net.named_modules():
        if name == "physics_head" or (
            name.startswith(("query_film.", "dictionary_film.")) and name.count(".") == 1
        ):
            stack.callback(module.register_forward_hook(capture(name)).remove)


@torch.no_grad()
def check_codec(model, path, out, *, references=None):
    """Run the current setting, or all four switches on the merged initial weights."""
    with Image.open(path) as image:
        rgb = to_tensor(image.convert("RGB"))[None].to(model.dt.device)
    padded, padding = codec.pad(rgb, 128)
    filename = path.with_suffix(".bin").name
    flags = ("use_physics_head", "use_query_film", "use_dictionary_film")
    current = tuple(getattr(model, key) for key in flags)
    modes = {"joint" if current[0] else "control": current}
    if references is not None:
        if not all(current):
            raise ValueError("Expected both adapters on the merged model")
        modes.update({
            "off": (False, False, False),
            "local": (True, True, False),
            "global": (True, False, True),
        })
        baseline_z = codec.read_bin(references["S01"] / "bin" / filename)[0][1]

    results, means = {}, {}
    with ExitStack() as stack:
        stack.enter_context(torch.backends.cudnn.flags(enabled=False))
        matmul = torch.backends.cuda.matmul
        stack.callback(setattr, matmul, "allow_tf32", matmul.allow_tf32)
        matmul.allow_tf32 = False
        for key, value in zip(flags, current):
            stack.callback(setattr, model, key, value)
        for module in model.modules():
            stack.callback(setattr, module, "training", module.training)
        decoder = DCAE.from_state_dict(model.state_dict()).to(model.dt.device)
        calls = {}
        for net in (model, decoder):
            net.eval()
            net.update(force=True)
            _trace(net, stack, calls)

        for mode, setting in modes.items():
            for net in (model, decoder):
                for key, value in zip(flags, setting):
                    setattr(net, key, value)
            head, query, dictionary = setting
            expected = {"physics_head"} if head else set()
            for i in range(model.num_slices):
                if query:
                    expected.add(f"query_film.{i}")
                if dictionary:
                    expected.add(f"dictionary_film.{i}")
            pred = model(padded)
            if calls.keys() != expected:
                raise RuntimeError(f"Incorrect adapter calls in {mode}: {calls.keys()}")
            trace = calls.copy()
            calls.clear()
            encoded = model.compress(padded)
            torch.testing.assert_close(calls, trace, atol=0, rtol=0)
            calls.clear()
            folder = out / mode
            codec.save_bin(encoded["strings"], rgb.shape[-2:], path.name, folder)
            stream = folder / "bin" / filename
            strings, shape, pad = codec.read_bin(stream)
            sizes = [len(s[0]) for s in strings]
            if (strings != encoded["strings"] or tuple(shape) != tuple(encoded["shape"])
                    or pad != padding or min(sizes) == 0 or stream.stat().st_size != 12 + sum(sizes)):
                raise ValueError(f"Invalid y/z round trip for {stream}")
            decoded = decoder.decompress(strings, shape)["x_hat"]
            torch.testing.assert_close(calls, trace, atol=0, rtol=0)
            calls.clear()
            torch.testing.assert_close(decoded, pred["x_hat"].clamp(0, 1), atol=0, rtol=0)
            record = dict(y_bytes=sizes[0], z_bytes=sizes[1], exact_decode=True,
                          identical_calls_per_path=sorted(trace))
            if references is not None:
                if strings[1] != baseline_z:
                    raise ValueError(f"Initial z differs from S01 in {mode}")
                ref = {"off": "S01", "local": "S02"}.get(mode)
                if ref and stream.read_bytes() != (references[ref] / "bin" / filename).read_bytes():
                    raise ValueError(f"Cannot reproduce {ref} bytes in {mode}")
                record.update(identical_z_to_s01=True, identical_file_to=ref)
                mu = pred["para"]["means"]
                if any(torch.equal(mu, previous) for previous in means.values()):
                    raise ValueError(f"Inactive modulation in {mode}")
                means[mode] = mu
            results[mode] = record
    return dict(image=path.name, modes=results)


def check_training(cfg, groups, out, references):
    """Disposable GPU steps. Check the real codec before any optimizer update."""
    from pathlib import Path

    from torch.utils.data import DataLoader

    from train import RateDistortionLoss
    from usod.distill import LabeledCrops
    from usod.finetune import loader
    from usod.joint import begin_epoch, build, optimizers, read_checkpoint, step, training_mode

    training_mode()
    torch.manual_seed(cfg["seed"])
    model = build(cfg, **cfg["arms"]["S04"]).cuda()
    result = check_codec(model, groups["valid"][0], out, references=references)
    print("Verified initial codec", result)
    main, aux = optimizers(model, cfg)
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"]).cuda()
    data = LabeledCrops(groups["train"], Path(cfg["label_cache"]), cfg["crop"])
    torch.manual_seed(cfg["seed"] + 1)
    batch = next(iter(DataLoader(data, batch_size=cfg["batch_size"], shuffle=True,
                                 num_workers=cfg["workers"])))
    torch.manual_seed(cfg["seed"] + 1)
    if not torch.equal(batch[0], next(iter(loader(cfg, groups["train"], True)))):
        raise ValueError("Control and joint crops disagree")
    batch = [t.cuda() for t in batch]
    torch.cuda.reset_peak_memory_stats()
    checks = []
    for epoch in sorted({group["start"] for group in cfg["groups"].values()}):
        rates = begin_epoch(model, main, cfg, epoch)
        stats = step(model, batch, criterion, main, aux, cfg)
        norms = {}
        for group in main.param_groups:
            name = group["name"]
            grads = [p.grad for p in group["params"] if p.grad is not None]
            if name not in rates:
                if grads:
                    raise ValueError(f"Unexpected gradients in frozen group {name}")
                continue
            norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item()
            if not norm > 0:
                raise ValueError(f"Missing gradient in {name}")
            norms[name] = norm
        for film in [*model.query_film, *model.dictionary_film]:
            if not film.affine.weight.grad.abs().max() > 0:
                raise ValueError("Inactive slice adapter")
        if "bottleneck" in rates and not model.entropy_bottleneck.quantiles.grad.abs().max() > 0:
            raise ValueError("Missing quantile gradient")
        checks.append(dict(epoch=epoch, rates=rates, step=stats, gradients=norms,
                           peak_gib=torch.cuda.max_memory_allocated()/2**30))
        print("Verified training step", checks[-1])
    base = read_checkpoint(cfg["checkpoint"])["state_dict"]
    for name, p in model.named_parameters():
        if name.startswith(("g_a.", "g_s.", "lrp_transforms.")):
            if p.requires_grad or p.grad is not None or not torch.equal(p.cpu(), base[name]):
                raise ValueError(f"Frozen path changed at {name}")
    result["steps"] = checks
    result["updated_codec"] = check_codec(model, groups["train"][0], out / "updated")
    del main, aux, model
    control = build(cfg, **cfg["arms"]["control"]).cuda()
    if control.use_physics_head:
        raise ValueError("Control has an active physics head")
    main, aux = optimizers(control, cfg)
    begin_epoch(control, main, cfg, cfg["epochs"])
    result["control_step"] = step(control, batch[0], criterion, main, aux, cfg)
    result["control_codec"] = check_codec(control, groups["train"][0], out / "control")
    return result
