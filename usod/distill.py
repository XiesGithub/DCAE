"""Fit only the hyperprior physics head and the enabled FiLM adapters."""

import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import RandomCrop
from torchvision.transforms.functional import crop, to_tensor

from models.physics import optical_fields
from train import RateDistortionLoss
from usod.codec import load_model, write_json
from usod.finetune import loader, save, validate


class LabeledCrops(Dataset):
    def __init__(self, paths, cache, size):
        self.paths = paths
        self.cache = cache
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            box = RandomCrop.get_params(image, (self.size, self.size))
            rgb = to_tensor(crop(image.convert("RGB"), *box))
            w, h = image.size
        with np.load(self.cache / (path.stem + ".npz")) as label:
            if "invalid_depth" in label:
                return rgb, torch.zeros(1, self.size, self.size), torch.zeros(6), False
            distance = torch.from_numpy(label["distance"]).unsqueeze(0)
            if distance.shape[-2:] != (h, w):
                raise ValueError(f"Unaligned distance for {path}")
            distance = crop(distance, *box).float() / 255
            water = torch.from_numpy(label["water"])
        return rgb, distance, water, True


def build(cfg, device):
    model = load_model(cfg["checkpoint"])
    if not cfg["physics_head"] or model.physics_head is not None:
        raise ValueError("Distillation requires a new physics head on an unmodified baseline")
    model.requires_grad_(False)
    model.add_physics(query_film=cfg["query_film"], dictionary_film=cfg.get("dictionary_film", False))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters={sum(p.numel() for p in params)}, "
          f"Query FiLM={model.use_query_film}, dictionary FiLM={model.use_dictionary_film}")
    return model, torch.optim.Adam(params, lr=cfg["learning_rate"])


def adapters(model):
    return {name: module for name, module in model.named_children()
            if name in ("physics_head", "query_film", "dictionary_film")}


def train_adapters(model):
    model.eval()
    for module in adapters(model).values():
        module.train()
    # Preserve S01's noisy y likelihood for differentiable mean estimation.
    # z and decoded y context remain rounded. No entropy parameters are trained.
    model.gaussian_conditional.train()


def losses(model, batch, criterion, weight):
    rgb, distance, water, valid = batch
    output = model(rgb)
    terms = criterion(output, rgb)
    pred = output["physics"]
    pooled = F.adaptive_avg_pool2d(distance, pred["distance"].shape[-2:])
    target = optical_fields(pooled, water)
    errors = {}
    for key, value in target.items():
        per_image = (pred[key] - value).square().flatten(1).mean(1)
        errors[key] = (valid * per_image).sum() / valid.sum().clamp_min(1)
    terms.update(errors)
    terms["objective"] = terms["loss"] + weight * sum(errors.values()) / len(errors)
    return terms


def step(model, batch, criterion, optimizer, cfg):
    optimizer.zero_grad(set_to_none=True)
    terms = losses(model, batch, criterion, cfg["physics_weight"])
    terms["objective"].backward()
    terms["grad_norm"] = torch.nn.utils.clip_grad_norm_(
        optimizer.param_groups[0]["params"], cfg["clip_max_norm"], error_if_nonfinite=True
    )
    stats = {k: v.item() for k, v in terms.items()}
    if not all(math.isfinite(v) for v in stats.values()):
        raise FloatingPointError(f"Non-finite training step {stats}")
    optimizer.step()
    return stats


def fit(cfg, out, groups, cache):
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(cfg["seed"])
    training = DataLoader(
        LabeledCrops(groups["train"], cache, cfg["crop"]), batch_size=cfg["batch_size"],
        num_workers=cfg["workers"], pin_memory=True, shuffle=True,
    )
    selection = loader(cfg, groups["selection"], False)
    model, optimizer = build(cfg, "cuda")
    criterion = RateDistortionLoss(lmbda=cfg["lmbda"], type="mse").cuda()
    schedule = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=cfg["milestones"], gamma=cfg["gamma"]
    )
    latest = out / "latest.pth"
    history = []
    best_loss = math.inf
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != cfg:
            raise ValueError("Configuration changed on resume")
        for name, module in adapters(model).items():
            module.load_state_dict(state[name])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["lr_scheduler"])
        history, best_loss = state["history"], state["best_loss"]
        del state
        write_json(out / "history.json", history)
        print(f"Resuming at epoch {len(history) + 1}")

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        seed = cfg["seed"] + epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        train_adapters(model)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        sums = {}
        for i, batch in enumerate(training, 1):
            batch = [t.cuda(non_blocking=True) for t in batch]
            stats = step(model, batch, criterion, optimizer, cfg)
            for key, value in stats.items():
                sums[key] = sums.get(key, 0.0) + value * len(batch[0])
            if i <= 2 or i % 50 == 0 or i == len(training):
                print(
                    f"epoch={epoch} batch={i}/{len(training)} lr={lr:g} "
                    f"elapsed={time.monotonic() - start:.1f}s "
                    f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} {stats}"
                )

        # Select only by the original RD loss. No labels on selection or valid.
        metrics = validate(model, criterion, selection)
        schedule.step()
        record = dict(
            epoch=epoch, lr=lr, seconds=time.monotonic() - start,
            train={k: v / len(training.dataset) for k, v in sums.items()}, selection=metrics,
        )
        history.append(record)
        print(record)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            save(out / "best.pth", dict(epoch=epoch, state_dict=model.state_dict(), loss=best_loss))
            save(out / "physics_head.pth", model.physics_head.state_dict())
            print(f"Best selection RD={best_loss:.8f} at epoch {epoch}")
        save(latest, dict(
            config=cfg, history=history, best_loss=best_loss, optimizer=optimizer.state_dict(),
            lr_scheduler=schedule.state_dict(),
            **{name: module.state_dict() for name, module in adapters(model).items()},
        ))
        write_json(out / "history.json", history)
    return min(history, key=lambda r: r["selection"]["loss"])
