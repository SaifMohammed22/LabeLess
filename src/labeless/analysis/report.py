"""Write the full Stage 2 report from the sweep CSVs. Entry point: scripts/analyze_results.py.

If the CSVs also hold finetune_lld runs (the layer-wise LR decay extension), the comparison against
single-LR fine-tuning is written as well; the core outputs do not change.
"""

from pathlib import Path

from labeless.analysis.extension import compare_layer_decay, write_layer_decay_comparison
from labeless.analysis.plots import plot_accuracy, plot_layer_decay_comparison
from labeless.analysis.results import load_results, summarize, write_labels_analysis, write_table


def write_report(csvs: list[Path], out_dir: Path, allow_partial: bool = False) -> int:
    """Validate and merge the CSVs, then write summary.csv/.md, the figure and labels_analysis.md.

    Returns the number of runs (extension runs included). Raises ValueError if the sweep is incomplete (unless allow_partial),
    has duplicate runs, or the inits do not share one budget.
    """
    runs = load_results(csvs, allow_partial=allow_partial)
    summary = summarize(runs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(summary, out_dir / "summary.csv", out_dir / "summary.md")
    plot_accuracy(summary, out_dir / "accuracy_vs_labels.png")
    write_labels_analysis(summary, out_dir / "labels_analysis.md")
    comparison = compare_layer_decay(runs)
    if comparison:  # only when layer-wise-decay runs are among the CSVs
        write_layer_decay_comparison(comparison, out_dir / "layer_decay_comparison.md")
        plot_layer_decay_comparison(comparison, out_dir / "layer_decay_comparison.png")
    return len(runs)
