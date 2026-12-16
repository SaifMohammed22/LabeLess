import pytest
import torch

from labeless.models.patch import patchify, unpatchify


@pytest.fixture
def imgs() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(5, 3, 32, 32)


def test_patchify_shape(imgs):
    assert patchify(imgs, 4).shape == (5, 64, 48)


def test_round_trip(imgs):
    assert torch.equal(unpatchify(patchify(imgs, 4), 4), imgs)


def test_known_patch_layout(imgs):
    # Patch 9 = row 1, col 1 on the 8x8 grid -> pixels [4:8, 4:8], flattened as (ph, pw, C).
    expected = imgs[:, :, 4:8, 4:8].permute(0, 2, 3, 1).reshape(5, 48)
    assert torch.equal(patchify(imgs, 4)[:, 9], expected)


def test_non_divisible_size_raises():
    with pytest.raises(ValueError, match="not divisible"):
        patchify(torch.randn(2, 3, 30, 30), 4)


def test_non_square_raises():
    with pytest.raises(ValueError, match="square"):
        patchify(torch.randn(2, 3, 32, 28), 4)
