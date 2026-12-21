from pathlib import Path

import torch
import torch.nn as nn

from .encoder import ViTEncoder


ENCODER_KEYS = ("img_size", "patch_size", "in_chans",
                "dim", "depth", "heads", "mlp_ratio")


def _parse_checkpoint(ckpt):
    if isinstance(ckpt.get("encoder"), dict):
        return ckpt["encoder"], {k: v for k, v in ckpt.get("config", {}).items() if k in ENCODER_KEYS}
    state = ckpt.get("model", ckpt)
    enc = {k.removeprefix("encoder."): v for k,
           v in state.items() if k.startswith("encoder.")}
    model_cfg = ckpt.get("config", {}).get("model", {})
    return enc, {k: v for k, v in model_cfg.items() if k in ENCODER_KEYS}


class Classifier(nn.Module):
    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        num_classes: int = 10,
        freeze: bool = False
    ):
        super().__init__()
        state, cfg = None, {}
        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu",
                              weights_only=True)
            state, cfg = _parse_checkpoint(ckpt)
        self.encoder = ViTEncoder(**cfg)
        if freeze:
            self.encoder.requires_grad_(False)
        if state is not None:
            self.encoder.load_state_dict(state, strict=True)
        self.embed_dim = self.encoder.cls_token.shape[-1]
        self.head_norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, num_classes)

    def forward(self, x):
        x = self.encoder(x)
        cls = x[:, 0]
        return self.head(self.head_norm(cls))
