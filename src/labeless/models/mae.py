"""Masked autoencoder (MAE) on top of the ViT-Tiny encoder."""

import torch


def random_masking(
    B: int, L: int, mask_ratio: float, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick a random subset of patches to keep, independently per image.

    Returns ids_keep (B, n_keep), ids_restore (B, L) and mask (B, L) with 1 = hidden,
    where n_keep = int(L * (1 - mask_ratio)).
    """
    n_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(B, L, device=device)
    ids_shuffle = noise.argsort(dim=1)  # (B, L) random permutation per row
    ids_restore = ids_shuffle.argsort(dim=1)  # (B, L) its inverse
    ids_keep = ids_shuffle[:, :n_keep]  # (B, n_keep)

    mask = torch.ones(B, L, device=device)
    mask[:, :n_keep] = 0  # (B, L) in shuffled order
    mask = mask.gather(1, ids_restore)  # (B, L) in patch order
    return ids_keep, ids_restore, mask

