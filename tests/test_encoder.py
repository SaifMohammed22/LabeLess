import pytest
import torch

from labeless.models.encoder import ViTEncoder


@pytest.fixture
def encoder() -> ViTEncoder:
    torch.manual_seed(0)
    return ViTEncoder().eval()


@pytest.fixture
def imgs() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(4, 3, 32, 32)


@pytest.fixture
def ids_keep() -> torch.Tensor:
    torch.manual_seed(2)
    return torch.rand(4, 64).argsort(dim=1)[:, :16]


def test_output_shape_without_masking(encoder, imgs):
    assert encoder(imgs).shape == (4, 65, 192)


def test_output_shape_with_ids_keep(encoder, imgs, ids_keep):
    assert encoder(imgs, ids_keep).shape == (4, 17, 192)


def test_trainable_param_count(encoder):
    n = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    assert n == 5_348_352


def test_pos_embed_is_buffer_not_parameter(encoder):
    assert "pos_embed" in encoder.state_dict()
    assert "pos_embed" not in dict(encoder.named_parameters())


@torch.no_grad()
def test_permuting_ids_keep_permutes_outputs(encoder, imgs, ids_keep):
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(3))

    out = encoder(imgs, ids_keep)
    out_perm = encoder(imgs, ids_keep[:, perm])

    torch.testing.assert_close(out_perm[:, 1:], out[:, 1:][:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_perm[:, 0], out[:, 0], atol=1e-5, rtol=1e-5)
