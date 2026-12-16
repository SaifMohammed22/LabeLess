"""Stratified CIFAR-10 train/val split, nested label subsets, and normalization stats."""

import numpy as np

VAL_PER_CLASS = 500
SUBSET_PER_CLASS = {"sub_1": 45, "sub_10": 450}


def make_splits(labels: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    """Return sorted int64 index arrays: "train", "val", "sub_1", "sub_10".

    sub_1 is a subset of sub_10, which is a subset of train; every split is
    balanced across classes.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)

    val, train_per_class = [], []
    for c in classes:
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val.append(idx[:VAL_PER_CLASS])
        train_per_class.append(idx[VAL_PER_CLASS:])

    subsets = {name: [] for name in SUBSET_PER_CLASS}
    for idx in train_per_class:
        idx = idx.copy()
        rng.shuffle(idx)
        for name, n in SUBSET_PER_CLASS.items():
            subsets[name].append(idx[:n])

    splits = {"train": train_per_class, "val": val, **subsets}
    return {name: np.sort(np.concatenate(parts)).astype(np.int64) for name, parts in splits.items()}


def compute_norm_stats(images: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of uint8 (N, H, W, C) images, on the [0, 1] scale."""
    mean, std = [], []
    for c in range(images.shape[-1]):
        channel = images[..., c].astype(np.float64) / 255.0
        mean.append(float(channel.mean()))
        std.append(float(channel.std()))
    return mean, std
