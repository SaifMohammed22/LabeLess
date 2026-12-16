import numpy as np
import pytest
import torch
from PIL import Image

from labeless.dataset.cifar10 import build_transform
from labeless.dataset.splits import make_splits

LABELS = np.repeat(np.arange(10), 5000)


@pytest.fixture(scope="module")
def splits() -> dict[str, np.ndarray]:
    return make_splits(LABELS, seed=0)


def test_sizes(splits):
    sizes = {name: len(idx) for name, idx in splits.items()}
    assert sizes == {"train": 45_000, "val": 5_000, "sub_1": 450, "sub_10": 4_500}


@pytest.mark.parametrize("name, per_class", [("val", 500), ("sub_1", 45), ("sub_10", 450)])
def test_per_class_counts(splits, name, per_class):
    counts = np.bincount(LABELS[splits[name]], minlength=10)
    assert (counts == per_class).all()


def test_train_val_disjoint_and_cover_everything(splits):
    assert np.intersect1d(splits["train"], splits["val"]).size == 0
    assert np.array_equal(np.union1d(splits["train"], splits["val"]), np.arange(50_000))


def test_subsets_are_nested(splits):
    assert np.isin(splits["sub_1"], splits["sub_10"]).all()
    assert np.isin(splits["sub_10"], splits["train"]).all()


def test_arrays_are_sorted_int64(splits):
    for idx in splits.values():
        assert idx.dtype == np.int64
        assert (np.diff(idx) > 0).all()


def test_same_seed_is_identical_different_seed_differs(splits):
    again = make_splits(LABELS, seed=0)
    assert all(np.array_equal(splits[k], again[k]) for k in splits)
    assert not np.array_equal(splits["val"], make_splits(LABELS, seed=1)["val"])


def _pil_image() -> Image.Image:
    """A fixed random 32x32 RGB image, in the PIL format CIFAR10 returns."""
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8))


def test_eval_transform_is_deterministic():
    image = _pil_image()
    tf = build_transform(mean=[0.5] * 3, std=[0.25] * 3, train=False)

    first, second = tf(image), tf(image)
    assert first.shape == (3, 32, 32) and first.dtype == torch.float32
    assert torch.equal(first, second)


def test_train_transform_is_random():
    image = _pil_image()
    tf = build_transform(mean=[0.5] * 3, std=[0.25] * 3, train=True)

    torch.manual_seed(0)
    outputs = [tf(image) for _ in range(10)]
    assert not all(torch.equal(outputs[0], out) for out in outputs[1:])
