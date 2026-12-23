"""Figures: accuracy against label fraction, and the learning-rate tuning curve."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from labeless.analysis.results import LABELS  # noqa: E402
from labeless.settings import INITS, PROTOCOLS  # noqa: E402

COLORS = {"random": "#c0602b", "mae": "#1f4e79"}
LINESTYLES = {"probe": "--", "finetune": "-"}
MARKERS = {"probe": "s", "finetune": "o"}
TUNING_LABELS = {"probe": "linear probe", "finetune": "fine-tune"}
TUNING_COLORS = {"probe": "#c0602b", "finetune": "#1f4e79"}


def plot_accuracy(summary: dict[tuple, dict], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for init in INITS:
        for protocol in PROTOCOLS:
            fractions = sorted(k[2] for k in summary if k[:2] == (init, protocol))
            if not fractions:
                continue
            stats = [summary[(init, protocol, f)] for f in fractions]
            ax.errorbar(
                [100 * f for f in fractions],
                [100 * s["test_mean"] for s in stats],
                yerr=[0 if math.isnan(s["test_std"]) else 100 * s["test_std"] for s in stats],
                color=COLORS[init], linestyle=LINESTYLES[protocol], marker=MARKERS[protocol],
                linewidth=1.5, markersize=5, capsize=3, label=LABELS[(init, protocol)],
            )
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100], ["1%\n(450)", "10%\n(4,500)", "100%\n(45,000)"])
    ax.minorticks_off()
    ax.set_xlabel("Labeled training data")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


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
        ax.plot(lrs, [100 * a for a in accs], marker="o", color=TUNING_COLORS[protocol],
                linewidth=1.5, markersize=5, label=TUNING_LABELS[protocol])
        if protocol in chosen:
            matches = [p for p in points[protocol] if p[0] == chosen[protocol]]
            if not matches:
                raise ValueError(f"no {protocol} run at lr={chosen[protocol]:g}")
            best_lr, best_acc = matches[0]
        else:
            best_lr, best_acc = max(points[protocol], key=lambda p: p[1])
        ax.scatter([best_lr], [100 * best_acc], s=150, facecolors="none",
                   edgecolors=TUNING_COLORS[protocol], linewidths=1.6, zorder=3)
        ax.annotate(f"{best_lr:g}", (best_lr, 100 * best_acc), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=TUNING_COLORS[protocol])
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


def parse_chosen(items: list[str]) -> dict[str, float]:
    """Turn ["probe=0.01", "finetune=0.0002"] into {"probe": 0.01, "finetune": 0.0002}."""
    chosen = {}
    for item in items:
        protocol, _, lr = item.partition("=")
        if protocol not in PROTOCOLS or not lr:
            raise ValueError(f"expected PROTOCOL=LR with PROTOCOL in {PROTOCOLS}, got {item!r}")
        chosen[protocol] = float(lr)
    return chosen


def read_lld_tuning(paths: list[Path]) -> dict[tuple[float, float], float]:
    """Validation accuracy per (peak_lr, layer_decay) from finetune_lld tuning CSVs."""
    grid: dict[tuple[float, float], float] = {}
    for path in paths:
        with Path(path).open(newline="") as f:
            for row in csv.DictReader(f):
                if row["protocol"] != "finetune_lld":
                    raise ValueError(f"{path}: expected finetune_lld runs, got {row['protocol']}")
                key = (float(row["peak_lr"]), float(row["layer_decay"]))
                if key in grid:
                    raise ValueError(f"two runs for lr={key[0]:g}, decay={key[1]:g} (second copy in {path})")
                grid[key] = float(row["best_val_acc"])
    return grid


def plot_lld_tuning(
    grid: dict[tuple[float, float], float],
    out_png: Path,
    chosen: tuple[float, float] | None = None,
    baseline_val: float | None = None,
) -> None:
    """Heatmap of validation accuracy over peak LR (rows) and decay (columns).

    The chosen (peak_lr, decay) cell is outlined, by default the best one. `baseline_val` (the best
    single-LR validation accuracy) is quoted in the caption line under the plot.
    """
    lrs = sorted({lr for lr, _ in grid})
    decays = sorted({d for _, d in grid})
    values = [[100 * grid[(lr, d)] if (lr, d) in grid else math.nan for d in decays] for lr in lrs]
    if chosen is None:
        chosen = max(grid, key=grid.get)
    elif chosen not in grid:
        raise ValueError(f"no run at lr={chosen[0]:g}, decay={chosen[1]:g}")

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    image = ax.imshow(values, cmap="Blues", aspect="auto", origin="lower")
    for i, lr in enumerate(lrs):
        for j, d in enumerate(decays):
            if (lr, d) in grid:
                ax.text(j, i, f"{values[i][j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if values[i][j] > (100 * min(grid.values()) + 100 * max(grid.values())) / 2 else "black")
    ax.add_patch(plt.Rectangle((decays.index(chosen[1]) - 0.5, lrs.index(chosen[0]) - 0.5), 1, 1,
                               fill=False, edgecolor="#c0602b", linewidth=2.2))
    ax.set_xticks(range(len(decays)), [f"{d:g}" for d in decays])
    ax.set_yticks(range(len(lrs)), [f"{lr:g}" for lr in lrs])
    ax.set_xlabel("Layer decay (per layer toward the embeddings)")
    ax.set_ylabel("Peak learning rate (head)")
    fig.colorbar(image, ax=ax, label="Validation accuracy (%)")
    if baseline_val is not None:
        fig.text(0.5, 0.01, f"Best single-LR fine-tune (same setup): {100 * baseline_val:.2f}%",
                 ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1) if baseline_val is not None else None)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def plot_layer_decay_comparison(rows: list[dict], out_png: Path) -> None:
    """Test accuracy of MAE fine-tuning with a single LR and with layer-wise LR decay, per label fraction.

    `rows` comes from `labeless.analysis.extension.compare_layer_decay`.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    fractions = [100 * r["fraction"] for r in rows]
    for key, label, color, marker in [
        ("baseline", f"single LR ({rows[0]['baseline_peak_lr']:g})", "#1f4e79", "o"),
        ("extension", f"layer-wise decay ({rows[0]['peak_lr']:g}, x{rows[0]['layer_decay']:g})", "#c0602b", "s"),
    ]:
        ax.errorbar(
            fractions,
            [100 * r[f"{key}_mean"] for r in rows],
            yerr=[0 if math.isnan(r[f"{key}_std"]) else 100 * r[f"{key}_std"] for r in rows],
            color=color, marker=marker, linewidth=1.5, markersize=5, capsize=3, label=label,
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100], ["1%\n(450)", "10%\n(4,500)", "100%\n(45,000)"])
    ax.minorticks_off()
    ax.set_xlabel("Labeled training data")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, title="MAE init, full fine-tuning", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
