"""Merge the sweep CSVs, then write the summary table, the main figure and the labels analysis.

Usage: python scripts/analyze_results.py results/raw/*.csv --out-dir results
Writes into --out-dir: summary.csv, summary.md, accuracy_vs_labels.png/.pdf, labels_analysis.md.

The sweep is checked before anything is written: every (init, protocol, fraction, seed) run must be
present exactly once, and both inits must share one budget per (protocol, fraction). Pass
--allow-partial to skip the completeness check (e.g. while the sweep is still running).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.analysis.report import write_report  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarise and plot the Stage 2 sweep")
    parser.add_argument("csvs", nargs="+", type=Path, help="results CSVs written by run_sweep.py")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--allow-partial", action="store_true", help="do not require all 36 runs")
    args = parser.parse_args(argv)

    try:
        n_runs = write_report(args.csvs, args.out_dir, args.allow_partial)
    except ValueError as error:
        sys.exit(f"error: {error}")
    print(f"{n_runs} runs -> {args.out_dir}")
    print((args.out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
