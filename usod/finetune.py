"""Single-GPU fine-tuning with DCAE's original MSE loss and Adam parameter groups."""

import math
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from compressai.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms

from train import RateDistortionLoss, configure_optimizers
from usod.codec import images, load_model, write_json


def split_train(cfg, out):
    files = images(cfg, "train")
    random.Random(cfg["seed"]).shuffle(files)
    n = cfg["selection_count"]
    if not 0 < n < len(files):
        raise ValueError("Need disjoint training and checkpoint selection sets")
    groups = {"train": sorted(files[n:]), "selection": sorted(files[:n]), "valid": images(cfg, "valid")}
    for name, paths in groups.items():
        manifest = out / f"{name}.txt"
        data = "".join(f"{p.name}\n" for p in paths)
        if manifest.exists() and manifest.read_text() != data:
            raise ValueError(f"Changed data split: {manifest}")
        manifest.write_text(data)
    return groups


def loader(cfg, files, training):
    crop = transforms.RandomCrop if training else transforms.CenterCrop
    transform = transforms.Compose([crop(cfg["crop"]), transforms.ToTensor()])
    dataset = ImageFolder(files[0].parent, split=".", transform=transform)
    dataset.samples = files
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        num_workers=cfg["workers"],
        pin_memory=True,
        shuffle=training,
    )


def step(model, criterion, batch, optimizer, aux_optimizer, clip):
    optimizer.zero_grad(set_to_none=True)
    aux_optimizer.zero_grad(set_to_none=True)
    terms = criterion(model(batch), batch)
    terms["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    aux = model.aux_loss()
    aux.backward()
    if not torch.isfinite(aux) or not torch.isfinite(model.entropy_bottleneck.quantiles.grad).all():
        raise FloatingPointError("Non-finite auxiliary loss or gradient")
    aux_optimizer.step()
    return {k: v.item() for k, v in dict(terms, aux=aux, grad_norm=norm).items()}


@torch.no_grad()
def validate(model, criterion, batches):
    model.eval()
    sums = dict.fromkeys(("loss", "bpp_loss", "mse_loss"), 0.0)
    for x in batches:
        x = x.cuda(non_blocking=True)
        terms = criterion(model(x), x)
        for key in sums:
            sums[key] += terms[key].item() * len(x)
    if not all(math.isfinite(value) for value in sums.values()):
        raise FloatingPointError("Non-finite selection loss")
    return {k: v / len(batches.dataset) for k, v in sums.items()}


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(cfg, out, groups, notify):
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    training = loader(cfg, groups["train"], True)
    selection = loader(cfg, groups["selection"], False)
    latest = out / "latest.pth"
    best = out / "best.pth"
    model = load_model(latest if latest.exists() else cfg["checkpoint"]).cuda()
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"], type="mse").cuda()
    optimizer, aux_optimizer = configure_optimizers(model, SimpleNamespace(**cfg))
    schedule = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=cfg["milestones"], gamma=cfg["gamma"]
    )
    history = []
    best_loss = math.inf
    if latest.exists():
        # Restore optimizer state only from this run, never from the official checkpoint.
        saved = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if saved["config"] != cfg:
            raise ValueError("Checkpoint configuration mismatch")
        optimizer.load_state_dict(saved["optimizer"])
        aux_optimizer.load_state_dict(saved["aux_optimizer"])
        schedule.load_state_dict(saved["lr_scheduler"])
        history, best_loss = saved["history"], saved["best_loss"]
        del saved
        write_json(out / "history.json", history)
        print(f"Resuming at epoch {len(history) + 1}")

    print(
        f"Epochs={cfg['epochs']} steps/epoch={len(training)} "
        f"train={len(training.dataset)} selection={len(selection.dataset)}"
    )
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        # Reseed before worker creation so an epoch-boundary resume repeats the sequence.
        seed = cfg["seed"] + epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        sums = dict.fromkeys(("loss", "bpp_loss", "mse_loss", "aux"), 0.0)
        for i, x in enumerate(training, 1):
            stats = step(
                model,
                criterion,
                x.cuda(non_blocking=True),
                optimizer,
                aux_optimizer,
                cfg["clip_max_norm"],
            )
            if not all(math.isfinite(v) for v in stats.values()):
                raise FloatingPointError(f"Non-finite training step {epoch}/{i}")
            for key in sums:
                sums[key] += stats[key] * len(x)
            if i in (1, 2) or i % 50 == 0 or i == len(training):
                print(
                    f"epoch={epoch} batch={i}/{len(training)} lr={lr:g} "
                    f"elapsed={time.monotonic() - start:.1f}s "
                    f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} {stats}"
                )
            if epoch == 1 and i == 1:
                notify(
                    "start",
                    "微调已启动",
                    f"首步主辅优化成功，GPU {torch.cuda.get_device_name()}，"
                    f"计划 {cfg['epochs']} 轮，每轮 {len(training)} 步。",
                )

        selection_stats = validate(model, criterion, selection)
        schedule.step()
        score = selection_stats["loss"]
        record = dict(
            epoch=epoch,
            lr=lr,
            seconds=time.monotonic() - start,
            train={k: v / len(training.dataset) for k, v in sums.items()},
            selection=selection_stats,
        )
        history.append(record)
        print(record)
        state = dict(epoch=epoch, state_dict=model.state_dict(), loss=score)
        if score < best_loss:
            best_loss = score
            save(best, state)
            print(f"Best selection RD={score:.8f} at epoch {epoch}")
        save(
            latest,
            dict(
                **state,
                config=cfg,
                history=history,
                best_loss=best_loss,
                optimizer=optimizer.state_dict(),
                aux_optimizer=aux_optimizer.state_dict(),
                lr_scheduler=schedule.state_dict(),
            ),
        )
        write_json(out / "history.json", history)
    return min(history, key=lambda r: r["selection"]["loss"])
