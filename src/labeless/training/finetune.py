import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from labeless.evaluation.accuracy import evaluate
from labeless.training.pretrain import lr_at, param_groups


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str | torch.device,
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> tuple[int, float]:
    """Train for one epoch with a per-step LR schedule; return (updated step, mean batch loss)."""
    model.train()
    loss_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        lr = lr_at(step, total_steps, warmup_steps, peak_lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        step += 1

    return step, loss_sum / len(loader)


def finetune(
    model: nn.Module,
    loaders: tuple[DataLoader, DataLoader, DataLoader],
    device: str | torch.device,
    epochs: int,
    warmup_epochs: int,
    peak_lr: float,
    min_lr: float = 1e-6,
    weight_decay: float = 0.05,
    save_path: str | Path | None = None,
) -> tuple[float, float]:
    """Train on (train, val, test) loaders; return (best val accuracy, test accuracy).

    The test set is evaluated once, with the weights of the best validation epoch,
    which are also left in `model`. Freeze the encoder beforehand for a linear probe.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}.")
    train_loader, val_loader, test_loader = loaders
    model.to(device)
    optimizer = torch.optim.AdamW(param_groups(model, weight_decay), lr=peak_lr)
    total_steps = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)

    step, best_val, best_state = 0, -1.0, None
    for epoch in range(epochs):
        step, loss = train_one_epoch(
            model, train_loader, optimizer, device, step,
            total_steps, warmup_steps, peak_lr, min_lr,
        )
        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val:
            best_val, best_state = val_acc, copy.deepcopy(model.state_dict())
        print(f"epoch {epoch + 1:3d}/{epochs}  loss {loss:.4f}  val {val_acc:.4f}", flush=True)

    model.load_state_dict(best_state)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)
    return best_val, evaluate(model, test_loader, device)
