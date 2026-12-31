"""Verify S04 routing and real bitstreams with a separately loaded decoder."""

from contextlib import ExitStack

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from models import DCAE
from models.dcae import MutiScaleDictionaryCrossAttentionGLU, WMSA
from models.spectral import SpectralAttention
from usod.codec import codec


def _forward_macs(model, padded, padding):
    """Count dense products during a required forward check, excluding pointwise ops."""
    total = 0

    def count(module, args, output):
        nonlocal total
        if isinstance(module, torch.nn.Conv2d):
            total += output.numel() * module.weight[0].numel()
        elif isinstance(module, torch.nn.ConvTranspose2d):
            total += args[0].numel() * module.weight[0].numel()
        elif isinstance(module, torch.nn.Linear):
            total += output.numel() * module.in_features
        elif isinstance(module, WMSA):
            total += 2 * args[0].numel() * module.window_size ** 2
        elif isinstance(module, MutiScaleDictionaryCrossAttentionGLU):
            b, _, h, w = args[0].shape
            total += 2 * b * h * w * module.k.out_features * args[1].shape[1]
        elif isinstance(module, SpectralAttention):
            left, right, top, bottom = padding
            h = (padded.size(-2) - bottom) // 2 - (top + 1) // 2
            w = (padded.size(-1) - right) // 2 - (left + 1) // 2
            total += output.size(0) * output.size(1) * 3 * (h * w + 1)

    with ExitStack() as stack:
        for layer in model.modules():
            stack.callback(layer.register_forward_hook(count).remove)
        pred = model(padded, padding=padding)
    return pred, total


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
def check_codec(model, path, out, *, references=None, all_switches=False):
    """Test one setting, the four S04 routes or the eight S06 routes on one file."""
    with Image.open(path) as image:
        rgb = to_tensor(image.convert("RGB"))[None].to(model.dt.device)
    padded, padding = codec.pad(rgb, 128)
    filename = path.with_suffix(".bin").name
    flags = ("use_physics_head", "use_query_film", "use_dictionary_film")
    spectral = model.use_spectral_attention
    current = tuple(getattr(model, key) for key in flags)
    modes = {"joint" if current[0] else "control": current}
    if all_switches:
        if not (spectral and all(current)) or references is not None:
            raise ValueError("Expected a complete three-module model")
        modes = {f"{i:03b}": (bool(i & 3), bool(i & 2), bool(i & 1)) for i in range(8)}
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
        stack.callback(setattr, model, "use_spectral_attention", spectral)
        for module in model.modules():
            stack.callback(setattr, module, "training", module.training)
        decoder = DCAE.from_state_dict(model.state_dict()).to(model.dt.device)
        decoder.use_spectral_attention = False
        calls = {}
        attention = []
        for net in (model, decoder):
            net.eval()
            net.update(force=True)
            _trace(net, stack, calls)
            if net.spectral_attention is not None:
                stack.callback(net.spectral_attention.register_forward_hook(
                    lambda module, args, output: attention.append(output)
                ).remove)

        for mode, setting in modes.items():
            if all_switches:
                model.use_spectral_attention = mode[0] == "1"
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
            if all_switches:
                pred, macs = _forward_macs(model, padded, padding)
            else:
                pred = model(padded, padding=padding)
            if calls.keys() != expected:
                raise RuntimeError(f"Incorrect adapter calls in {mode}: {calls.keys()}")
            trace = calls.copy()
            calls.clear()
            encoded = model.compress(padded, padding=padding)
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
            if len(attention) != 2 * int(model.use_spectral_attention):
                raise ValueError(f"Incorrect encoder-only attention calls in {mode}")
            if attention:
                torch.testing.assert_close(attention[0], attention[1], atol=0, rtol=0)
                attention.clear()
            torch.testing.assert_close(calls, trace, atol=0, rtol=0)
            calls.clear()
            torch.testing.assert_close(decoded, pred["x_hat"].clamp(0, 1), atol=0, rtol=0)
            record = dict(y_bytes=sizes[0], z_bytes=sizes[1], exact_decode=True,
                          identical_calls_per_path=sorted(trace))
            if all_switches:
                record.update(macs=macs, padded_hw=list(padded.shape[-2:]))
                if mode.endswith("00"):
                    z_string = strings[1]
                    means.clear()
                if strings[1] != z_string or any(
                    torch.equal(pred["para"]["means"], previous) for previous in means.values()
                ):
                    raise ValueError(f"Unexpected FiLM effect on z or conditional means in {mode}")
                means[mode] = pred["para"]["means"]
                if mode == "011":
                    off_y = pred["para"]["y"]
                if mode == "111" and torch.equal(off_y, pred["para"]["y"]):
                    raise ValueError("Spectral attention has no effect on the analysis latent")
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
