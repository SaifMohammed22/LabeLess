"""Plot the MAE pretraining loss (and learning rate) per epoch.

Usage: python scripts/plot_pretrain_loss.py LOG_CSV OUT_PNG [--warmup-epochs 40]
Writes OUT_PNG (300 dpi) and the same figure as a PDF next to it.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Y_LIMITS = (0.35, 0.8)
LOSS_COLOR, LR_COLOR = "#1f4e79", "#9db9d9"


def read_log(path: Path) -> tuple[list[int], list[float], list[float]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(r["epoch"]) for r in rows], [float(r["loss"]) for r in rows], [float(r["lr"]) for r in rows]


def off_scale_note(epochs: list[int], losses: list[float]) -> str | None:
    """Describe the epochs whose loss falls outside Y_LIMITS."""
    low, high = Y_LIMITS
    above = [e for e, loss in zip(epochs, losses) if loss > high]
    below = [e for e, loss in zip(epochs, losses) if loss < low]
    parts = []
    if above:
        span = f"epoch {above[0]}" if len(above) == 1 else f"epochs {above[0]}–{above[-1]}"
        parts.append(f"{span} above {high} not shown (epoch {epochs[0]} = {losses[0]:.2f})")
    if below:
        parts.append(f"{len(below)} epochs below {low} not shown")
    return "; ".join(parts) or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MAE pretraining loss")
    parser.add_argument("log_csv", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--warmup-epochs", type=int, default=40)
    args = parser.parse_args()

    epochs, losses, lrs = read_log(args.log_csv)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(epochs, losses, color=LOSS_COLOR, linewidth=1.4, label="reconstruction loss")
    ax.set(xlabel="epoch", ylabel="loss (hidden patches)", ylim=Y_LIMITS, xlim=(epochs[0], epochs[-1]))
    ax.axvline(args.warmup_epochs, color="0.3", linestyle=":", linewidth=1.2)
    ax.text(args.warmup_epochs, Y_LIMITS[1], " end of warmup", va="top", ha="left", fontsize=8, color="0.3")

    ax_lr = ax.twinx()
    ax_lr.plot(epochs, lrs, color=LR_COLOR, linewidth=1.0, label="learning rate")
    ax_lr.set_ylabel("learning rate", color=LR_COLOR)
    ax_lr.tick_params(axis="y", colors=LR_COLOR)
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_lr.set_ylim(bottom=0)

    handles = ax.get_legend_handles_labels()[0] + ax_lr.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8)

    note = off_scale_note(epochs, losses)
    if note:
        fig.text(0.01, 0.01, f"Note: {note}.", fontsize=7, color="0.35", ha="left", va="bottom")

    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=300)
    fig.savefig(args.out_png.with_suffix(".pdf"))
    print(f"Wrote {args.out_png} and {args.out_png.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
