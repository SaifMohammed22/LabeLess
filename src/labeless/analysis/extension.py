"""Layer-wise LR decay (extension) against the single-LR fine-tuning baseline."""

import math
import statistics
from pathlib import Path

BASELINE, EXTENSION = "finetune", "finetune_lld"


def compare_layer_decay(runs: list[dict], init: str = "mae") -> list[dict]:
    """Per label fraction: test accuracy of both protocols and the paired per-seed difference.

    Only seeds present for both protocols are used, so every difference is a like-for-like pair.
    Returns one dict per fraction that has runs of both protocols, sorted by fraction.
    """
    by_key = {(r["protocol"], r["fraction"], r["seed"]): r for r in runs if r["init"] == init}
    fractions = sorted({f for (p, f, _) in by_key if p == EXTENSION})
    rows = []
    for fraction in fractions:
        seeds = sorted(
            s for (p, f, s) in by_key
            if p == EXTENSION and f == fraction and (BASELINE, fraction, s) in by_key
        )
        if not seeds:
            continue
        base = [by_key[(BASELINE, fraction, s)]["test_acc"] for s in seeds]
        ext = [by_key[(EXTENSION, fraction, s)]["test_acc"] for s in seeds]
        diff = [e - b for e, b in zip(ext, base)]
        rows.append({
            "fraction": fraction,
            "n": len(seeds),
            "baseline_mean": statistics.fmean(base),
            "baseline_std": statistics.stdev(base) if len(base) > 1 else math.nan,
            "extension_mean": statistics.fmean(ext),
            "extension_std": statistics.stdev(ext) if len(ext) > 1 else math.nan,
            "diff_mean": statistics.fmean(diff),
            "diff_std": statistics.stdev(diff) if len(diff) > 1 else math.nan,
            "wins": sum(d > 0 for d in diff),
            "peak_lr": by_key[(EXTENSION, fraction, seeds[0])]["peak_lr"],
            "layer_decay": by_key[(EXTENSION, fraction, seeds[0])]["layer_decay"],
            "baseline_peak_lr": by_key[(BASELINE, fraction, seeds[0])]["peak_lr"],
        })
    return rows


def _pm(mean: float, std: float) -> str:
    return f"{100 * mean:.2f}" if math.isnan(std) else f"{100 * mean:.2f} ± {100 * std:.2f}"


def write_layer_decay_comparison(rows: list[dict], path: Path) -> None:
    """Markdown table of the comparison, with the settings and a plain reading of the paired result."""
    if not rows:
        raise ValueError("no layer-decay runs to compare")
    first = rows[0]
    lines = [
        "# Layer-wise LR decay vs single learning rate (MAE init, full fine-tuning)",
        "",
        f"Single LR: peak LR {first['baseline_peak_lr']:g} for every parameter. "
        f"Layer-wise decay: head LR {first['peak_lr']:g}, factor {first['layer_decay']:g} per layer "
        "toward the embeddings. Same budget (epochs, warmup, batch size) and seeds for both.",
        "",
        "| Labels | Single LR | Layer-wise decay | Difference (points) | Seeds where decay is better |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        diff = f"{100 * r['diff_mean']:+.2f}" if math.isnan(r["diff_std"]) \
            else f"{100 * r['diff_mean']:+.2f} ± {100 * r['diff_std']:.2f}"
        lines.append(
            f"| {100 * r['fraction']:g}% | {_pm(r['baseline_mean'], r['baseline_std'])} | "
            f"{_pm(r['extension_mean'], r['extension_std'])} | {diff} | {r['wins']}/{r['n']} |"
        )
    lines += [
        "",
        "Test accuracy in %, mean ± sample std over seeds. The difference is paired by seed "
        "(decay minus single LR), with its sample std over seeds. With three seeds, a difference "
        "smaller than its std is not distinguishable from noise.",
        "",
    ]
    path.write_text("\n".join(lines))
