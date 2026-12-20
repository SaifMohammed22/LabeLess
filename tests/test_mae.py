import pytest
import torch

from labeless.models.mae import PATCH_NORM_EPS, MAE, normalize_patches, random_masking

B, L, N_KEEP = 4, 64, 16


# --- masking -----------------------------------------------------------------

@pytest.fixture
def masking():
    torch.manual_seed(0)
    return random_masking(B, L, 0.75, "cpu")


def test_masking_shapes(masking):
    ids_keep, ids_restore, mask = masking
    assert ids_keep.shape == (B, N_KEEP)
    assert ids_restore.shape == (B, L)
    assert mask.shape == (B, L) and mask.dtype == torch.float32


def test_kept_ids_are_unique_per_row(masking):
    ids_keep, _, _ = masking
    assert all(row.unique().numel() == N_KEEP for row in ids_keep)


def test_mask_hides_exactly_the_patches_not_kept(masking):
    ids_keep, _, mask = masking
    assert (mask.sum(dim=1) == L - N_KEEP).all()
    assert (mask.gather(1, ids_keep) == 0).all()


def test_ids_restore_inverts_the_shuffle(masking):
    ids_keep, ids_restore, _ = masking
    ids_shuffle = ids_restore.argsort(dim=1)
    assert torch.equal(ids_shuffle.gather(1, ids_restore), torch.arange(L).expand(B, L))
    assert torch.equal(ids_shuffle[:, :N_KEEP], ids_keep)


def test_masking_is_random(masking):
    _, _, mask = masking
    _, _, other = random_masking(B, L, 0.75, "cpu")
    assert not torch.equal(mask, other)



def test_same_generator_seed_gives_the_same_mask():
    first = random_masking(B, L, 0.75, "cpu", generator=torch.Generator().manual_seed(0))
    again = random_masking(B, L, 0.75, "cpu", generator=torch.Generator().manual_seed(0))
    other = random_masking(B, L, 0.75, "cpu", generator=torch.Generator().manual_seed(1))
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert not torch.equal(first[2], other[2])


def test_normalize_patches_round_trip():
    target = torch.randn(B, L, 48, generator=torch.Generator().manual_seed(0)) * 3 + 1
    normed, mean, var = normalize_patches(target)
    assert mean.shape == var.shape == (B, L, 1)
    torch.testing.assert_close(normed * (var + PATCH_NORM_EPS) ** 0.5 + mean, target)


# --- MAE ---------------------------------------------------------------------

@pytest.fixture
def mae() -> MAE:
    torch.manual_seed(0)
    return MAE()


@pytest.fixture
def imgs() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(B, 3, 32, 32)


@torch.no_grad()
def test_unshuffle_puts_every_token_back_at_its_patch(mae, masking):
    ids_keep, ids_restore, mask = masking
    D = mae.mask_token.shape[-1]
    tokens = ids_keep.float().unsqueeze(-1).expand(-1, -1, D)  # token value = its patch id
    mae.mask_token.fill_(-1.0)

    out = mae._unshuffle(tokens, ids_restore)[..., 0]  # (B, L)

    expected = torch.where(mask == 0, torch.arange(L).float().expand(B, L), torch.tensor(-1.0))
    assert torch.equal(out, expected)


def test_forward_shapes_and_finite_loss(mae, imgs):
    loss, pred, mask = mae(imgs)
    assert pred.shape == (B, L, 48)
    assert mask.shape == (B, L)
    assert loss.ndim == 0 and torch.isfinite(loss)


@torch.no_grad()
def test_visible_patches_do_not_affect_loss(mae, imgs):
    _, pred, mask = mae(imgs)
    noisy = pred + torch.randn_like(pred) * (1 - mask).unsqueeze(-1)

    assert torch.equal(mae.forward_loss(imgs, pred, mask), mae.forward_loss(imgs, noisy, mask))


def test_all_parameters_get_gradients(mae, imgs):
    loss, _, _ = mae(imgs)
    loss.backward()

    no_grad = [name for name, p in mae.named_parameters() if p.grad is None or not p.grad.any()]
    assert no_grad == []


def test_decoder_param_count(mae):
    n = sum(p.numel() for name, p in mae.named_parameters() if not name.startswith("encoder."))
    assert n == 824_368
