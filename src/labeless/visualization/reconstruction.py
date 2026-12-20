"""Turn MAE predictions back into viewable images."""

import torch

from labeless.models.mae import MAE, PATCH_NORM_EPS, normalize_patches
from labeless.models.patch import patchify, unpatchify

MASK_GREY = 0.5


@torch.no_grad()
def reconstruct(model: MAE, imgs: torch.Tensor, ids_keep: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
    """Raw decoder output for a given mask: (B, L, p*p*C)."""
    return model.forward_decoder(model.encoder(imgs, ids_keep), ids_restore)


def fill_reconstruction(
    pred: torch.Tensor, imgs: torch.Tensor, mask: torch.Tensor, patch_size: int, norm_pix: bool
) -> torch.Tensor:
    """Predicted hidden patches + real visible patches, as images (B, C, H, W).

    With norm_pix, pred is in per-patch normalized units, so it is rescaled with the
    true patch mean/var. The output stays in dataset-normalized space.
    """
    target = patchify(imgs, patch_size)  # (B, L, p*p*C)
    if norm_pix:
        _, mean, var = normalize_patches(target)
        pred = pred * (var + PATCH_NORM_EPS) ** 0.5 + mean
    visible = (mask == 0).unsqueeze(-1)  # (B, L, 1)
    patches = torch.where(visible, target, pred)
    return unpatchify(patches, patch_size, C=imgs.shape[1])


def to_pixels(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    """Undo the dataset normalization and clip to [0, 1]."""
    mean_t = torch.tensor(mean, dtype=x.dtype).view(1, -1, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(1, -1, 1, 1)
    return (x * std_t + mean_t).clamp(0, 1)


def grey_out_hidden(pixels: torch.Tensor, mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Images in [0, 1] with the hidden patches replaced by mid-grey."""
    B, C = pixels.shape[:2]
    hidden = mask.unsqueeze(-1).expand(-1, -1, patch_size * patch_size * C)  # (B, L, p*p*C)
    hidden = unpatchify(hidden, patch_size, C=C).bool()  # (B, C, H, W)
    return pixels.masked_fill(hidden, MASK_GREY)
