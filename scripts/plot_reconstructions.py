"""Show MAE reconstructions of fixed val images for several checkpoints.

Usage:
    python scripts/plot_reconstructions.py --ckpts A.pt B.pt C.pt \\
        --labels "epoch 100" "epoch 400" "epoch 800" --viz viz_indices.json --out OUT_PNG

Rows: original, masked input (hidden patches grey), then one reconstruction per checkpoint.
Every checkpoint sees the same mask. Writes OUT_PNG (300 dpi) and a PDF next to it.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import torch
from torchvision.datasets import CIFAR10

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.dataset.cifar10 import CIFAR_DIR, build_transform, load_norm_stats  # noqa: E402
from labeless.models.mae import MAE, random_masking  # noqa: E402
from labeless.training.pretrain import load_checkpoint  # noqa: E402
from labeless.visualization.reconstruction import (  # noqa: E402
    fill_reconstruction,
    grey_out_hidden,
    reconstruct,
    to_pixels,
)

MASK_SEED = 0


def load_images(indices: list[int], mean: list[float], std: list[float]) -> torch.Tensor:
    """Val images by index (val indices point into the CIFAR-10 train set), no augmentation."""
    dataset = CIFAR10(CIFAR_DIR, train=True, transform=build_transform(mean, std, train=False))
    return torch.stack([dataset[i][0] for i in indices])  # (N, 3, 32, 32)


def load_model(path: Path) -> tuple[MAE, dict]:
    ckpt = load_checkpoint(path)
    cfg = ckpt["config"]
    model = MAE(**cfg["model"], mask_ratio=cfg["mask_ratio"])
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


def plot_grid(rows: list[torch.Tensor], labels: list[str], out: Path) -> None:
    n_cols = rows[0].shape[0]
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(1.1 * n_cols + 1.0, 1.1 * len(rows)), squeeze=False)
    for r, (images, label) in enumerate(zip(rows, labels)):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(images[c].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MAE reconstructions")
    parser.add_argument("--ckpts", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--viz", type=Path, required=True, help="viz_indices.json from the pretraining run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.ckpts) != len(args.labels):
        parser.error(f"got {len(args.ckpts)} checkpoints but {len(args.labels)} labels")

    mean, std = load_norm_stats()
    imgs = load_images(json.loads(args.viz.read_text()), mean, std)

    models = [load_model(path) for path in args.ckpts]
    first_model, first_cfg = models[0]
    ids_keep, ids_restore, mask = random_masking(
        imgs.shape[0], first_model.num_patches, first_cfg["mask_ratio"], "cpu",
        generator=torch.Generator().manual_seed(MASK_SEED),
    )

    original = to_pixels(imgs, mean, std)
    rows = [original, grey_out_hidden(original, mask, first_model.patch_size)]
    for model, cfg in models:
        pred = reconstruct(model, imgs, ids_keep, ids_restore)
        filled = fill_reconstruction(pred, imgs, mask, model.patch_size, norm_pix=cfg["model"]["norm_pix_loss"])
        rows.append(to_pixels(filled, mean, std))

    plot_grid(rows, ["original", "masked", *args.labels], args.out)
    print(f"Wrote {args.out} and {args.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
