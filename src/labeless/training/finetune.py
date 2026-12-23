import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from labeless.evaluation.accuracy import evaluate
from labeless.training.pretrain import NO_DECAY_TOKENS, lr_at, param_groups


def layer_id(name: str, depth: int) -> int:
    """Depth of a classifier parameter: 0 = embeddings, 1..depth = blocks, depth + 1 = norm and head."""
    rest = name.removeprefix("encoder.") if name.startswith("encoder.") else None
    if rest is None or rest.startswith(("norm", "head")):
        return depth + 1
    if rest.startswith("blocks."):
        return int(rest.split(".")[1]) + 1
    return 0  # cls_token, patch_embed


def layerwise_param_groups(model: nn.Module, weight_decay: float, layer_decay: float) -> list[dict]:
    """Optimizer groups for layer-wise LR decay; each carries `lr_scale` = layer_decay ** (distance from the head).

    The norm and head get scale 1, the last block layer_decay, and so on down to the embeddings.
    The weight-decay rule is the same as in `param_groups`. Frozen parameters are skipped.
    """
    if not 0 < layer_decay <= 1:
        raise ValueError(f"layer_decay must be in (0, 1], got {layer_decay}.")
    depth = len(model.encoder.blocks)
    groups: dict[tuple[int, bool], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decays = not (p.ndim < 2 or name in NO_DECAY_TOKENS)
        groups.setdefault((layer_id(name, depth), decays), []).append(p)
    return [
        {
            "params": params,
            "weight_decay": weight_decay if decays else 0.0,
            "lr_scale": layer_decay ** (depth + 1 - layer),
        }
        for (layer, decays), params in sorted(groups.items())
    ]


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
            group["lr"] = lr * group.get("lr_scale", 1.0)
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
    layer_decay: float | None = None,
) -> tuple[float, float]:
    """Train on (train, val, test) loaders; return (best val accuracy, test accuracy).

    The test set is evaluated once, with the weights of the best validation epoch,
    which are also left in `model`. Freeze the encoder beforehand for a linear probe.
    With `layer_decay`, earlier layers get a smaller peak LR (layer-wise LR decay, needs a Classifier);
    without it, one peak LR is used for every parameter.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}.")
    train_loader, val_loader, test_loader = loaders
    model.to(device)
    groups = (
        param_groups(model, weight_decay) if layer_decay is None
        else layerwise_param_groups(model, weight_decay, layer_decay)
    )
    optimizer = torch.optim.AdamW(groups, lr=peak_lr)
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
