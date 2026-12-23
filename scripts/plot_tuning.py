"""Plot the learning-rate tuning: validation accuracy against peak learning rate.

Usage: python scripts/plot_tuning.py results/tuning/*.csv results/tuning/tuning.png \
           [--chosen probe=0.01 finetune=0.0002]
The chosen learning rate of each protocol is circled (default: the highest validation accuracy).
Reads the CSVs written by run_sweep.py (one run each) and writes OUT_PNG (300 dpi) plus a PDF.
Only validation accuracy is plotted: the learning rate must be chosen on validation, not test.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.analysis.plots import parse_chosen, plot_tuning, read_tuning  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot learning-rate tuning results")
    parser.add_argument("csvs", nargs="+", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--chosen", nargs="+", default=[], metavar="PROTOCOL=LR",
                        help="learning rate to circle per protocol, e.g. probe=0.01 finetune=0.0002")
    args = parser.parse_args(argv)

    try:
        points = read_tuning(args.csvs)
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        plot_tuning(points, args.out_png, parse_chosen(args.chosen))
    except ValueError as error:
        parser.error(str(error))
    for protocol, rows in points.items():
        print(protocol, ", ".join(f"{lr:g}: {100 * acc:.2f}" for lr, acc in rows))


if __name__ == "__main__":
    main()
