"""Create the fixed CIFAR-10 splits and normalization stats under data/splits/.

Usage: python scripts/make_splits.py [--seed 0] [--force]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.dataset.splits import compute_norm_stats, make_splits  # noqa: E402

DATA_DIR = ROOT / "data" / "cifar10"
SPLITS_DIR = ROOT / "data" / "splits"
SPLITS_FILE = SPLITS_DIR / "cifar10_splits.npz"
STATS_FILE = SPLITS_DIR / "norm_stats.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args()

    existing = [p for p in (SPLITS_FILE, STATS_FILE) if p.exists()]
    if existing and not args.force:
        names = ", ".join(str(p.relative_to(ROOT)) for p in existing)
        sys.exit(f"Refusing to overwrite {names}. Every result depends on these files; pass --force to regenerate.")

    dataset = CIFAR10(root=DATA_DIR, train=True, download=True)
    labels = np.asarray(dataset.targets)
    splits = make_splits(labels, seed=args.seed)
    mean, std = compute_norm_stats(dataset.data[splits["train"]])

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(SPLITS_FILE, **splits)
    STATS_FILE.write_text(json.dumps({"mean": mean, "std": std, "seed": args.seed}, indent=2) + "\n")

    for name, idx in splits.items():
        print(f"{name:>6}: {len(idx)}")
    print(f"mean: {[round(m, 4) for m in mean]}")
    print(f"std:  {[round(s, 4) for s in std]}")


if __name__ == "__main__":
    main()
