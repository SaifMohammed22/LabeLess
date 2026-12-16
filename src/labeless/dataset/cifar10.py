"""CIFAR-10 preprocessing transforms and normalization stats."""

import json
from pathlib import Path

import torch
from torchvision.transforms import v2

DATA_ROOT = Path(__file__).resolve().parents[3] / "data"
STATS_FILE = DATA_ROOT / "splits" / "norm_stats.json"


def build_transform(mean: list[float], std: list[float], train: bool) -> v2.Compose:
    augment = [v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()] if train else []
    return v2.Compose([
        *augment,
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ])


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/make_splits.py first.")
    return path


def load_norm_stats() -> tuple[list[float], list[float]]:
    stats = json.loads(_require(STATS_FILE).read_text())
    return stats["mean"], stats["std"]
