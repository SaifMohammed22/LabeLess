"""Plot the learning-rate tuning: validation accuracy against peak learning rate.

Usage: python scripts/plot_tuning.py results/tuning/*.csv results/tuning/tuning.png \
           [--chosen probe=0.01 finetune=0.0002]
       python scripts/plot_tuning.py results/tuning/lld/*.csv results/tuning/tuning_lld.png \
           --layer-decay-grid [--chosen lr=0.002 decay=0.75] [--baseline-val 0.8134]
The chosen learning rate of each protocol is circled (default: the highest validation accuracy).
Reads the CSVs written by run_sweep.py (one run each) and writes OUT_PNG (300 dpi) plus a PDF.
Only validation accuracy is plotted: the learning rate must be chosen on validation, not test.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.analysis.plots import (  # noqa: E402
    parse_chosen,
    plot_lld_tuning,
    plot_tuning,
    read_lld_tuning,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot learning-rate tuning results")
    parser.add_argument("csvs", nargs="+", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--chosen", nargs="+", default=[], metavar="PROTOCOL=LR",
                        help="learning rate to circle per protocol, e.g. probe=0.01 finetune=0.0002")
    parser.add_argument("--layer-decay-grid", action="store_true",
                        help="CSVs are finetune_lld tuning runs: draw the peak LR x decay heatmap")
    parser.add_argument("--baseline-val", type=float,
                        help="best single-LR validation accuracy (0-1), quoted under the heatmap")
    args = parser.parse_args(argv)

    if args.layer_decay_grid:
        try:
            grid = read_lld_tuning(args.csvs)
            chosen = None
            if args.chosen:
                values = dict(item.partition("=")[::2] for item in args.chosen)
                chosen = (float(values["lr"]), float(values["decay"]))
            args.out_png.parent.mkdir(parents=True, exist_ok=True)
            plot_lld_tuning(grid, args.out_png, chosen, args.baseline_val)
        except (ValueError, KeyError) as error:
            parser.error(f"--chosen for the grid needs lr=... decay=...: {error!r}"
                         if isinstance(error, KeyError) else str(error))
        for (lr, decay), acc in sorted(grid.items()):
            print(f"lr {lr:g} decay {decay:g}: {100 * acc:.2f}")
        return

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
