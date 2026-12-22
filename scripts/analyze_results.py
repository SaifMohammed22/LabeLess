"""Merge the sweep CSVs, then write the summary table, the main figure and the labels analysis.

Usage: python scripts/analyze_results.py outputs/results_s*_*.csv --out-dir outputs/results
Writes into --out-dir: summary.csv, summary.md, accuracy_vs_labels.png/.pdf, labels_analysis.md.

The sweep is checked before anything is written: every (init, protocol, fraction, seed) run must be
present exactly once, and both inits must share one budget per (protocol, fraction). Pass
--allow-partial to skip the completeness check (e.g. while the sweep is still running).
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INITS = ("random", "mae")
PROTOCOLS = ("probe", "finetune")
FRACTIONS = (0.01, 0.1, 1.0)
SEEDS = (0, 1, 2)
BUDGET_FIELDS = ("epochs", "warmup_epochs", "batch_size", "peak_lr")

LABELS = {
    ("random", "probe"): "random init, linear probe",
    ("random", "finetune"): "random init, fine-tune",
    ("mae", "probe"): "MAE init, linear probe",
    ("mae", "finetune"): "MAE init, fine-tune",
}
COLORS = {"random": "#c0602b", "mae": "#1f4e79"}
LINESTYLES = {"probe": "--", "finetune": "-"}
MARKERS = {"probe": "s", "finetune": "o"}


def load_results(paths: list[Path], allow_partial: bool = False) -> list[dict]:
    """Read and validate sweep CSVs; return one dict per run (numbers parsed)."""
    runs: dict[tuple, dict] = {}
    for path in paths:
        with Path(path).open(newline="") as f:
            for row in csv.DictReader(f):
                key = (row["init"], row["protocol"], float(row["fraction"]), int(row["seed"]))
                if key in runs:
                    raise ValueError(f"duplicate run {key} (second copy in {path})")
                runs[key] = {
                    "init": key[0], "protocol": key[1], "fraction": key[2], "seed": key[3],
                    **{field: float(row[field]) for field in BUDGET_FIELDS},
                    "best_val_acc": float(row["best_val_acc"]),
                    "test_acc": float(row["test_acc"]),
                }

    if not allow_partial:
        expected = {(i, p, f, s) for i in INITS for p in PROTOCOLS for f in FRACTIONS for s in SEEDS}
        missing = sorted(expected - runs.keys())
        if missing:
            raise ValueError(f"{len(missing)} of {len(expected)} runs missing, first: {missing[:3]}")

    budgets: dict[tuple, tuple] = {}
    for (init, protocol, fraction, seed), run in runs.items():
        budget = tuple(run[field] for field in BUDGET_FIELDS)
        if budgets.setdefault((protocol, fraction), budget) != budget:
            raise ValueError(
                f"runs for protocol={protocol} fraction={fraction} do not share one budget "
                f"(see init={init} seed={seed})"
            )
    return list(runs.values())


def summarize(runs: list[dict]) -> dict[tuple, dict]:
    """Mean and sample std (over seeds) of test and validation accuracy per setting."""
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        groups.setdefault((run["init"], run["protocol"], run["fraction"]), []).append(run)
    summary = {}
    for key, group in groups.items():
        test = [r["test_acc"] for r in group]
        val = [r["best_val_acc"] for r in group]
        summary[key] = {
            "n": len(group),
            "test_mean": statistics.fmean(test),
            "test_std": statistics.stdev(test) if len(test) > 1 else math.nan,
            "val_mean": statistics.fmean(val),
        }
    return summary


def _pct(x: float) -> str:
    return f"{100 * x:.2f}"


def write_table(summary: dict[tuple, dict], csv_path: Path, md_path: Path) -> None:
    keys = sorted(summary, key=lambda k: (INITS.index(k[0]), PROTOCOLS.index(k[1]), k[2]))
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["init", "protocol", "fraction", "n_seeds", "test_mean", "test_std", "val_mean"])
        for key in keys:
            s = summary[key]
            writer.writerow([*key, s["n"], f"{s['test_mean']:.6f}", f"{s['test_std']:.6f}", f"{s['val_mean']:.6f}"])

    fractions = sorted({k[2] for k in summary})
    header = "| Setting | " + " | ".join(f"{100 * f:g}% labels" for f in fractions) + " |"
    lines = [header, "|---|" + "---|" * len(fractions)]
    for init in INITS:
        for protocol in PROTOCOLS:
            cells = []
            for fraction in fractions:
                s = summary.get((init, protocol, fraction))
                if s is None:
                    cells.append("–")
                elif math.isnan(s["test_std"]):
                    cells.append(_pct(s["test_mean"]))
                else:
                    cells.append(f"{_pct(s['test_mean'])} ± {_pct(s['test_std'])}")
            lines.append(f"| {LABELS[(init, protocol)]} | " + " | ".join(cells) + " |")
    n_seeds = sorted({s["n"] for s in summary.values()})
    lines.append("")
    lines.append(f"Test accuracy in %, mean ± sample std over seeds (n = {', '.join(map(str, n_seeds))}).")
    md_path.write_text("\n".join(lines) + "\n")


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


def fraction_to_match(curve: dict[float, float], target: float) -> tuple[float | None, str]:
    """Label fraction at which `curve` (fraction -> accuracy) reaches `target`.

    Linear interpolation of accuracy against log10(fraction). Returns (fraction, note); the fraction
    is None when the target lies outside the measured range.
    """
    points = sorted(curve.items())
    if target < points[0][1]:
        return None, f"already reached at the smallest budget ({100 * points[0][0]:g}%)"
    if target > points[-1][1]:
        return None, f"not reached even with {100 * points[-1][0]:g}% of the labels"
    for (f0, a0), (f1, a1) in zip(points, points[1:]):
        if a0 <= target <= a1:
            if a1 == a0:
                return f0, ""
            t = (target - a0) / (a1 - a0)
            return 10 ** (math.log10(f0) + t * (math.log10(f1) - math.log10(f0))), ""
    return points[-1][0], ""


def write_labels_analysis(summary: dict[tuple, dict], path: Path) -> None:
    """Accuracy gap per label budget, and the random-init budget that matches each MAE result."""
    fractions = sorted({k[2] for k in summary})
    lines = [
        "# Accuracy at fixed label budgets: MAE init vs random init",
        "",
        "Gap = MAE test accuracy − random-init test accuracy (percentage points), same protocol and budget.",
        "",
        "| Protocol | " + " | ".join(f"{100 * f:g}% labels" for f in fractions) + " |",
        "|---|" + "---|" * len(fractions),
    ]
    for protocol in PROTOCOLS:
        cells = []
        for f in fractions:
            m, r = summary.get(("mae", protocol, f)), summary.get(("random", protocol, f))
            cells.append("–" if m is None or r is None else f"{100 * (m['test_mean'] - r['test_mean']):+.2f}")
        lines.append(f"| {protocol} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Random-init label budget that matches the MAE result",
        "",
        "Interpolated linearly in log(label fraction) on the random-init curve, so treat it as a rough",
        "reading from three points. It compares accuracy at label budgets; it is not a measure of",
        "annotation cost.",
        "",
    ]
    for protocol in PROTOCOLS:
        random_curve = {f: summary[("random", protocol, f)]["test_mean"]
                        for f in fractions if ("random", protocol, f) in summary}
        if len(random_curve) < 2:
            continue
        for f in fractions:
            if ("mae", protocol, f) not in summary:
                continue
            target = summary[("mae", protocol, f)]["test_mean"]
            match, note = fraction_to_match(random_curve, target)
            if match is not None:
                text = f"random init needs about {100 * match:.3g}% of the labels"
            else:
                text = f"random init: {note}"
            lines.append(
                f"- {protocol}, MAE at {100 * f:g}% labels ({_pct(target)}%): {text}."
            )
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarise and plot the Stage 2 sweep")
    parser.add_argument("csvs", nargs="+", type=Path, help="results CSVs written by run_sweep.py")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    parser.add_argument("--allow-partial", action="store_true", help="do not require all 36 runs")
    args = parser.parse_args(argv)

    try:
        runs = load_results(args.csvs, allow_partial=args.allow_partial)
    except ValueError as error:
        sys.exit(f"error: {error}")

    summary = summarize(runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(summary, args.out_dir / "summary.csv", args.out_dir / "summary.md")
    plot_accuracy(summary, args.out_dir / "accuracy_vs_labels.png")
    write_labels_analysis(summary, args.out_dir / "labels_analysis.md")
    print(f"{len(runs)} runs -> {args.out_dir}")
    print((args.out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
