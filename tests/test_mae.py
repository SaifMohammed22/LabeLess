import pytest
import torch

from labeless.models.mae import random_masking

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

