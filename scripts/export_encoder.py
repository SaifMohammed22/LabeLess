"""Export the encoder from an MAE pretraining checkpoint.

Usage: python scripts/export_encoder.py CKPT OUT
   e.g. python scripts/export_encoder.py outputs/pretrain/last.pt outputs/encoder.pt
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.training.export import export_encoder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the MAE encoder")
    parser.add_argument("ckpt", type=Path, help="MAE checkpoint, e.g. outputs/pretrain/last.pt")
    parser.add_argument("out", type=Path, help="where to write the encoder")
    args = parser.parse_args()

    exported = export_encoder(args.ckpt, args.out)
    print(f"Wrote {args.out}: encoder from epoch {exported['epoch']}, config {exported['config']}")


if __name__ == "__main__":
    main()
