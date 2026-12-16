"""CIFAR-10 transforms and data loaders built on the fixed splits in data/splits/."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2

DATA_ROOT = Path(__file__).resolve().parents[3] / "data"
CIFAR_DIR = DATA_ROOT / "cifar10"
SPLITS_FILE = DATA_ROOT / "splits" / "cifar10_splits.npz"
STATS_FILE = DATA_ROOT / "splits" / "norm_stats.json"

FRACTION_TO_SPLIT = {0.01: "sub_1", 0.1: "sub_10", 1.0: "train"}


def build_transform(mean: list[float], std: list[float], train: bool) -> v2.Compose:
    augment = [v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()] if train else []
    return v2.Compose([
        *augment,
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])


def _require(path: Path, script: str = "scripts/make_splits.py") -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run {script} first.")
    return path


def load_splits() -> dict[str, np.ndarray]:
    with np.load(_require(SPLITS_FILE)) as f:
        return {name: f[name] for name in f.files}


def load_norm_stats() -> tuple[list[float], list[float]]:
    stats = json.loads(_require(STATS_FILE).read_text())
    return stats["mean"], stats["std"]


class UnlabeledDataset(Dataset):
    """Wraps a labeled dataset and returns only the image."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.dataset[i][0]


def _cifar(train: bool, transform: v2.Compose) -> CIFAR10:
    _require(CIFAR_DIR / CIFAR10.base_folder, script="scripts/download_data.py")
    return CIFAR10(root=CIFAR_DIR, train=train, transform=transform, download=False)


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool = False,
    seed: int | None = None,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def get_loaders(
    label_fraction: float, batch_size: int, seed: int, num_workers: int = 2
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """(train, val, test) loaders; train uses `label_fraction` of the labels."""
    if label_fraction not in FRACTION_TO_SPLIT:
        raise ValueError(f"label_fraction must be one of {list(FRACTION_TO_SPLIT)}, got {label_fraction}.")
    splits = load_splits()
    mean, std = load_norm_stats()
    train_tf = build_transform(mean, std, train=True)
    eval_tf = build_transform(mean, std, train=False)

    train_set = Subset(_cifar(True, train_tf), splits[FRACTION_TO_SPLIT[label_fraction]])
    val_set = Subset(_cifar(True, eval_tf), splits["val"])
    test_set = _cifar(False, eval_tf)

    return (
        _make_loader(train_set, batch_size, num_workers, shuffle=True, seed=seed),
        _make_loader(val_set, batch_size, num_workers),
        _make_loader(test_set, batch_size, num_workers),
    )


def get_unlabeled_loader(batch_size: int, seed: int, num_workers: int = 2) -> DataLoader:
    """Augmented images (no labels) from the 45k train split, for MAE pretraining."""
    splits = load_splits()
    mean, std = load_norm_stats()
    dataset = UnlabeledDataset(Subset(_cifar(True, build_transform(mean, std, train=True)), splits["train"]))
    return _make_loader(dataset, batch_size, num_workers, shuffle=True, seed=seed, drop_last=True)
