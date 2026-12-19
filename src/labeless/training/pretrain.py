"""MAE pretraining: LR schedule, parameter groups, checkpointing and resumable training loop."""

import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from labeless.dataset.cifar10 import load_splits
from labeless.models.mae import MAE

NO_DECAY_TOKENS = {"encoder.cls_token", "mask_token"}
LOG_FIELDS = ["epoch", "loss", "lr", "seconds"]
N_VIZ_IMAGES = 8


def lr_at(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    """Linear warmup from 0 to peak_lr, then half-cosine decay to min_lr."""
    if step < warmup_steps:
        return peak_lr * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on matrices only; none on biases, norms and learned tokens."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or name in NO_DECAY_TOKENS else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def save_checkpoint(state: dict, path: Path) -> None:
    """Write to a temp file first, so a crash mid-write never corrupts `path`."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _rng_state(device: torch.device) -> dict:
    cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
    return {"cpu": torch.get_rng_state(), "cuda": cuda}


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if state["cuda"] and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write_log(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _append_log(path: Path, row: dict) -> None:
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def _save_viz_indices(out_dir: Path) -> None:
    """Fixed val images (seed 0) for reconstruction plots; written once per run."""
    path = out_dir / "viz_indices.json"
    if not path.exists():
        chosen = np.random.default_rng(0).choice(load_splits()["val"], N_VIZ_IMAGES, replace=False)
        path.write_text(json.dumps(sorted(int(i) for i in chosen)) + "\n")


def _resume(path: Path, model, optimizer, scaler, cfg: DictConfig, log_path: Path) -> tuple[int, int]:
    ckpt = load_checkpoint(path)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    _set_rng_state(ckpt["rng"])

    current = OmegaConf.to_container(cfg, resolve=True)
    changed = sorted(k for k in current.keys() | ckpt["config"].keys() if current.get(k) != ckpt["config"].get(k))
    if changed:
        print(f"Config differs from the checkpoint in: {', '.join(changed)} (using the new values)")

    # Drop log rows for epochs the checkpoint does not contain (crash between log and save).
    _write_log(log_path, [r for r in _read_log(log_path) if int(r["epoch"]) <= ckpt["epoch"]])
    print(f"Resumed from {path} at epoch {ckpt['epoch']}, step {ckpt['step']}")
    return ckpt["epoch"], ckpt["step"]


def train(cfg: DictConfig, loader: DataLoader, device: str | torch.device) -> MAE:
    """Pretrain an MAE; resumes automatically from out_dir/last.pt if it exists.

    Raises FloatingPointError if the loss becomes NaN/inf; last.pt then still holds
    the last good epoch.
    """
    device = torch.device(device)
    if cfg.amp and device.type != "cuda":
        raise ValueError("amp=true needs --device cuda; pass amp=false to train on CPU.")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path, log_path = out_dir / "last.pt", out_dir / "pretrain_log.csv"

    torch.manual_seed(cfg.seed)
    model = MAE(**cfg.model, mask_ratio=cfg.mask_ratio).to(device)
    peak_lr = cfg.blr * cfg.batch_size / 256
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=peak_lr, betas=tuple(cfg.betas))
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp)

    steps_per_epoch = len(loader)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch

    start_epoch, step = 0, 0
    if last_path.exists():
        start_epoch, step = _resume(last_path, model, optimizer, scaler, cfg, log_path)
    _save_viz_indices(out_dir)

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        if loader.generator is not None:
            loader.generator.manual_seed(cfg.seed + epoch)  # same data order whether resumed or not
        start, loss_sum = time.time(), 0.0

        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            lr = lr_at(step, total_steps, warmup_steps, peak_lr, cfg.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            with torch.autocast(device.type, dtype=torch.float16, enabled=cfg.amp):
                loss, _, _ = model(imgs)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(
                    f"loss is {loss_value} at epoch {epoch + 1}, step {step}; "
                    f"{last_path} still holds epoch {epoch}."
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss_value
            step += 1

        done = epoch + 1
        row = {"epoch": done, "loss": loss_sum / steps_per_epoch, "lr": lr, "seconds": time.time() - start}
        _append_log(log_path, row)
        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": done,
                "step": step,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "rng": _rng_state(device),
            },
            last_path,
        )
        if done % cfg.save_every == 0:
            shutil.copyfile(last_path, out_dir / f"epoch_{done:03d}.pt")
        print(f"epoch {done:3d}/{cfg.epochs}  loss {row['loss']:.4f}  lr {lr:.2e}  {row['seconds']:.1f}s", flush=True)

    return model
