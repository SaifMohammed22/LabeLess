"""Run sweep: 2 inits x 2 protocols x 3 label fractions x 3 seeds = 36 runs.

Usage:
    python scripts/run_sweep.py --device cuda --ckpt CKPT --out outputs/results.csv
    python scripts/run_sweep.py --device cpu --inits random --protocols probe \\
        --fractions 0.01 --seeds 0 --epochs 1 --out outputs/smoke.csv

Each run is appended to the CSV as soon as it finishes. Rerunning with the same
--out skips the runs already in it.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.settings import EXTENSION_PROTOCOLS  # noqa: E402
from labeless.training.sweep import FRACTIONS, INITS, PROTOCOLS, SEEDS, run_sweep  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 2 experiment sweep")
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--out", type=Path, required=True, help="results CSV")
    parser.add_argument("--ckpt", type=Path, help="pretrained MAE checkpoint, needed for the mae init")
    parser.add_argument("--inits", nargs="+", choices=INITS, default=INITS)
    parser.add_argument("--protocols", nargs="+", choices=[*PROTOCOLS, *EXTENSION_PROTOCOLS],
                        default=PROTOCOLS, help="finetune_lld = fine-tuning with layer-wise LR decay (extension)")
    parser.add_argument("--fractions", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, help="override the epoch budget, e.g. for a smoke test")
    parser.add_argument("--peak-lr", type=float, help="override the peak learning rate (for tuning)")
    parser.add_argument("--batch-size", type=int, help="override the batch size (for tuning)")
    parser.add_argument("--layer-decay", type=float, help="layer-wise LR decay factor, for finetune_lld (for tuning)")
    parser.add_argument("--save-dir", type=Path,
                        help="save each run's best-validation weights here as {init}_{protocol}_{fraction}_s{seed}.pt "
                             "(about 22 MB each; off by default)")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda was given but no CUDA GPU is available.")
    try:
        run_sweep(
            args.out, args.device, args.ckpt, args.inits, args.protocols, args.fractions, args.seeds,
            args.epochs, args.peak_lr, args.batch_size, args.num_workers, args.layer_decay, args.save_dir,
        )
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
