"""Plot the learning-rate tuning: validation accuracy against peak learning rate.

Usage: python scripts/plot_tuning.py outputs/tune/*.csv outputs/results/tuning.png \
           [--chosen probe=0.01 finetune=0.0002]
The chosen learning rate of each protocol is circled (default: the highest validation accuracy).
Reads the CSVs written by run_sweep.py (one run each) and writes OUT_PNG (300 dpi) plus a PDF.
Only validation accuracy is plotted: the learning rate must be chosen on validation, not test.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROTOCOLS = ("probe", "finetune")
LABELS = {"probe": "linear probe", "finetune": "fine-tune"}
COLORS = {"probe": "#c0602b", "finetune": "#1f4e79"}


def read_tuning(paths: list[Path]) -> dict[str, list[tuple[float, float]]]:
    """(peak_lr, best_val_acc) points per protocol, sorted by learning rate."""
    points: dict[str, dict[float, float]] = {}
    for path in paths:
        with Path(path).open(newline="") as f:
            for row in csv.DictReader(f):
                lr = float(row["peak_lr"])
                by_lr = points.setdefault(row["protocol"], {})
                if lr in by_lr:
                    raise ValueError(f"two runs for {row['protocol']} at lr={lr} (second copy in {path})")
                by_lr[lr] = float(row["best_val_acc"])
    return {protocol: sorted(by_lr.items()) for protocol, by_lr in points.items()}


def plot_tuning(
    points: dict[str, list[tuple[float, float]]], out_png: Path, chosen: dict[str, float] | None = None
) -> None:
    """Plot validation accuracy per learning rate; circle `chosen[protocol]` (default: the best)."""
    chosen = chosen or {}
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for protocol in PROTOCOLS:
        if protocol not in points:
            continue
        lrs, accs = zip(*points[protocol])
        ax.plot(lrs, [100 * a for a in accs], marker="o", color=COLORS[protocol],
                linewidth=1.5, markersize=5, label=LABELS[protocol])
        if protocol in chosen:
            matches = [p for p in points[protocol] if p[0] == chosen[protocol]]
            if not matches:
                raise ValueError(f"no {protocol} run at lr={chosen[protocol]:g}")
            best_lr, best_acc = matches[0]
        else:
            best_lr, best_acc = max(points[protocol], key=lambda p: p[1])
        ax.scatter([best_lr], [100 * best_acc], s=150, facecolors="none",
                   edgecolors=COLORS[protocol], linewidths=1.6, zorder=3)
        ax.annotate(f"{best_lr:g}", (best_lr, 100 * best_acc), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=COLORS[protocol])
    ax.set_xscale("log")
    ax.margins(y=0.12)
    ax.set_xlabel("Peak learning rate")
    ax.set_ylabel("Validation accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot learning-rate tuning results")
    parser.add_argument("csvs", nargs="+", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--chosen", nargs="+", default=[], metavar="PROTOCOL=LR",
                        help="learning rate to circle per protocol, e.g. probe=0.01 finetune=0.0002")
    args = parser.parse_args(argv)

    points = read_tuning(args.csvs)
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for item in args.chosen:
        protocol, _, lr = item.partition("=")
        if protocol not in PROTOCOLS or not lr:
            parser.error(f"--chosen expects PROTOCOL=LR with PROTOCOL in {PROTOCOLS}, got {item!r}")
        chosen[protocol] = float(lr)
    try:
        plot_tuning(points, args.out_png, chosen)
    except ValueError as error:
        parser.error(str(error))
    for protocol, rows in points.items():
        print(protocol, ", ".join(f"{lr:g}: {100 * acc:.2f}" for lr, acc in rows))


if __name__ == "__main__":
    main()
