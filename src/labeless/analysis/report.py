"""Write the full Stage 2 report from the sweep CSVs. Entry point: scripts/analyze_results.py."""

from pathlib import Path

from labeless.analysis.plots import plot_accuracy
from labeless.analysis.results import load_results, summarize, write_labels_analysis, write_table


def write_report(csvs: list[Path], out_dir: Path, allow_partial: bool = False) -> int:
    """Validate and merge the CSVs, then write summary.csv/.md, the figure and labels_analysis.md.

    Returns the number of runs. Raises ValueError if the sweep is incomplete (unless allow_partial),
    has duplicate runs, or the inits do not share one budget.
    """
    runs = load_results(csvs, allow_partial=allow_partial)
    summary = summarize(runs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(summary, out_dir / "summary.csv", out_dir / "summary.md")
    plot_accuracy(summary, out_dir / "accuracy_vs_labels.png")
    write_labels_analysis(summary, out_dir / "labels_analysis.md")
    return len(runs)
