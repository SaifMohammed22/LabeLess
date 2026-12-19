"""Extract the pretrained encoder from an MAE checkpoint for fine-tuning."""

from pathlib import Path

import torch

from labeless.dataset.cifar10 import load_norm_stats
from labeless.training.pretrain import load_checkpoint

ENCODER_CONFIG_KEYS = ("img_size", "patch_size", "dim", "depth", "heads", "mlp_ratio")


def export_encoder(ckpt_path: Path, out_path: Path) -> dict:
    """Write {encoder, config, norm_stats, epoch}; config rebuilds it as ViTEncoder(**config)."""
    ckpt = load_checkpoint(ckpt_path)
    prefix = "encoder."
    encoder = {k[len(prefix):]: v for k, v in ckpt["model"].items() if k.startswith(prefix)}
    model_cfg = ckpt["config"]["model"]
    mean, std = load_norm_stats()

    exported = {
        "encoder": encoder,
        "config": {k: model_cfg[k] for k in ENCODER_CONFIG_KEYS},
        "norm_stats": {"mean": mean, "std": std},
        "epoch": ckpt["epoch"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, out_path)
    return exported
