"""Pretrain the MAE on the 45k unlabeled CIFAR-10 train images.

Usage:
    python scripts/pretrain_mae.py --device cuda [key=value ...]
    python scripts/pretrain_mae.py --device cuda epochs=200 out_dir=/kaggle/working/pretrain

Rerunning with the same out_dir resumes from out_dir/last.pt.
"""

import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.dataset.cifar10 import get_unlabeled_loader  # noqa: E402
from labeless.training.pretrain import train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="MAE pretraining")
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--config", default=ROOT / "configs" / "pretrain.yaml", type=Path)
    parser.add_argument("overrides", nargs="*", help="config overrides as key=value, e.g. epochs=200")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda was given but no CUDA GPU is available.")

    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    if cfg.amp and args.device != "cuda":
        sys.exit("amp=true needs --device cuda; pass amp=false to train on CPU.")
    print(OmegaConf.to_yaml(cfg))

    loader = get_unlabeled_loader(cfg.batch_size, cfg.seed, cfg.num_workers)
    try:
        train(cfg, loader, args.device)
    except FloatingPointError as e:
        sys.exit(f"Stopped: {e}")


if __name__ == "__main__":
    main()
