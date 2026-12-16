"""Convert images to sequences of flattened patches and back.

Conventions (other modules depend on these):
    * Patches are ordered row-major: patch k = row * grid + col, k=0 is top-left.
    * Values inside a patch are ordered (ph, pw, C), as in the official MAE code.
"""

import math

import torch


def _check_image_shape(height: int, width: int, patch_size: int) -> None:
    if height != width:
        raise ValueError(f"Expected a square image, got H={height}, W={width}.")
    if height % patch_size != 0:
        raise ValueError(
            f"Image size {height} is not divisible by patch size {patch_size}."
        )


def _grid_size(num_patches: int) -> int:
    grid = math.isqrt(num_patches)
    if grid * grid != num_patches:
        raise ValueError(
            f"Number of patches {num_patches} is not a perfect square."
        )
    return grid


def patchify(imgs: torch.Tensor, p: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, (H/p)*(W/p), p*p*C)."""
    B, C, H, W = imgs.shape
    _check_image_shape(H, W, p)
    grid = H // p

    x = imgs.reshape(B, C, grid, p, grid, p)  # (B, C, h, ph, w, pw)
    x = x.permute(0, 2, 4, 3, 5, 1)  # (B, h, w, ph, pw, C)
    return x.reshape(B, grid * grid, p * p * C)  # (B, h*w, ph*pw*C)


def unpatchify(x: torch.Tensor, p: int, C: int = 3) -> torch.Tensor:
    """(B, L, p*p*C) -> (B, C, H, W). Exact inverse of patchify."""
    B, L, D = x.shape
    if D != p * p * C:
        raise ValueError(f"Expected patch dim p*p*C={p * p * C}, got {D}.")
    grid = _grid_size(L)

    x = x.reshape(B, grid, grid, p, p, C)  # (B, h, w, ph, pw, C)
    x = x.permute(0, 5, 1, 3, 2, 4)  # (B, C, h, ph, w, pw)
    return x.reshape(B, C, grid * p, grid * p)  # (B, C, H, W)
