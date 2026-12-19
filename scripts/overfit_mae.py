"""Sanity check: the MAE should drive its loss down on 8 fixed CIFAR-10 images.

Usage: python scripts/overfit_mae.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.dataset.cifar10 import CIFAR_DIR, build_transform, load_norm_stats, load_splits  # noqa: E402
from labeless.models.mae import MAE  # noqa: E402

N_IMAGES, STEPS, LR, LOG_EVERY, SEED = 8, 300, 1e-3, 50, 0


def load_fixed_batch() -> torch.Tensor:
    """N_IMAGES train images chosen with a fixed seed, without augmentation."""
    indices = np.random.default_rng(SEED).choice(load_splits()["train"], N_IMAGES, replace=False)
    mean, std = load_norm_stats()
    dataset = CIFAR10(CIFAR_DIR, train=True, transform=build_transform(mean, std, train=False))
    return torch.stack([dataset[int(i)][0] for i in indices])  # (N_IMAGES, 3, 32, 32)


def main() -> None:
    torch.manual_seed(SEED)
    imgs = load_fixed_batch()
    model = MAE()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for step in range(STEPS + 1):
        loss, _, _ = model(imgs)
        if step % LOG_EVERY == 0:
            print(f"step {step:3d}  loss {loss.item():.4f}")
        if step == STEPS:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    main()
