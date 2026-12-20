"""Masked autoencoder (MAE) on top of the ViT-Tiny encoder."""

import torch
from torch import nn

from labeless.models.encoder import Block, ViTEncoder, sincos_2d_pos_embed
from labeless.models.patch import patchify

PATCH_NORM_EPS = 1e-6


def normalize_patches(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize each patch by its own mean and (unbiased) variance.

    target (B, L, D) -> (normed (B, L, D), mean (B, L, 1), var (B, L, 1)).
    Invert with normed * sqrt(var + PATCH_NORM_EPS) + mean.
    """
    mean = target.mean(dim=-1, keepdim=True)
    var = target.var(dim=-1, keepdim=True)
    return (target - mean) / (var + PATCH_NORM_EPS) ** 0.5, mean, var


def random_masking(
    B: int,
    L: int,
    mask_ratio: float,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick a random subset of patches to keep, independently per image.

    Returns ids_keep (B, n_keep), ids_restore (B, L) and mask (B, L) with 1 = hidden,
    where n_keep = int(L * (1 - mask_ratio)). Pass `generator` for a reproducible mask.
    """
    n_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(B, L, device=device, generator=generator)
    ids_shuffle = noise.argsort(dim=1)  # (B, L) random permutation per row
    ids_restore = ids_shuffle.argsort(dim=1)  # (B, L) its inverse
    ids_keep = ids_shuffle[:, :n_keep]  # (B, n_keep)

    mask = torch.ones(B, L, device=device)
    mask[:, :n_keep] = 0  # (B, L) in shuffled order
    mask = mask.gather(1, ids_restore)  # (B, L) in patch order
    return ids_keep, ids_restore, mask


class MAE(nn.Module):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        decoder_dim: int = 128,
        decoder_depth: int = 4,
        decoder_heads: int = 4,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.75,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        grid = img_size // patch_size
        self.num_patches = grid * grid

        self.encoder = ViTEncoder(img_size, patch_size, in_chans, dim, depth, heads, mlp_ratio)

        self.decoder_embed = nn.Linear(dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.register_buffer("decoder_pos_embed", sincos_2d_pos_embed(decoder_dim, grid))
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_dim, decoder_heads, mlp_ratio) for _ in range(decoder_depth)]
        )
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, patch_size * patch_size * in_chans)

        for module in (self.decoder_embed, self.decoder_blocks, self.decoder_norm, self.decoder_pred):
            module.apply(ViTEncoder._init_weights)
        nn.init.normal_(self.mask_token, std=0.02)

    def _unshuffle(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """Kept tokens (B, n_keep, D) in ids_keep order -> full sequence (B, L, D) in patch order."""
        B, n_keep, D = x.shape
        mask_tokens = self.mask_token.expand(B, ids_restore.shape[1] - n_keep, -1)  # (B, L - n_keep, D)
        x = torch.cat([x, mask_tokens], dim=1)  # (B, L, D) shuffled order
        return x.gather(1, ids_restore.unsqueeze(-1).expand(-1, -1, D))  # (B, L, D) patch order

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """Encoder output (B, 1 + n_keep, dim) -> pixel predictions (B, L, p*p*C)."""
        x = self.decoder_embed(x)  # (B, 1 + n_keep, D)
        cls, x = x[:, :1], x[:, 1:]  # (B, 1, D), (B, n_keep, D)
        x = self._unshuffle(x, ids_restore) + self.decoder_pos_embed  # (B, L, D)
        x = torch.cat([cls, x], dim=1)  # (B, 1 + L, D)

        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_pred(self.decoder_norm(x))  # (B, 1 + L, p*p*C)
        return x[:, 1:]  # (B, L, p*p*C)

    def forward_loss(self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean squared error over the hidden patches only, always in fp32."""
        pred = pred.float()
        target = patchify(imgs, self.patch_size)  # (B, L, p*p*C)
        if self.norm_pix_loss:
            target, _, _ = normalize_patches(target)

        loss = ((pred - target) ** 2).mean(dim=-1)  # (B, L) per-patch MSE
        return (loss * mask).sum() / mask.sum()

    def forward(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """imgs (B, C, H, W) -> (loss, pred (B, L, p*p*C), mask (B, L))."""
        ids_keep, ids_restore, mask = random_masking(
            imgs.shape[0], self.num_patches, self.mask_ratio, imgs.device
        )
        latent = self.encoder(imgs, ids_keep)
        pred = self.forward_decoder(latent, ids_restore)
        return self.forward_loss(imgs, pred, mask), pred, mask
