import csv
import math

import pytest

from labeless.analysis import extension, report, results
from labeless.settings import FRACTIONS, INITS, PROTOCOLS, SEEDS

FIELDS = ["init", "protocol", "fraction", "seed", "epochs", "warmup_epochs", "batch_size",
          "peak_lr", "layer_decay", "best_val_acc", "test_acc"]


def row(init, protocol, fraction, seed, acc, peak_lr=2e-4, layer_decay=""):
    return {"init": init, "protocol": protocol, "fraction": fraction, "seed": seed,
            "epochs": 10, "warmup_epochs": 1, "batch_size": 64, "peak_lr": peak_lr,
            "layer_decay": layer_decay, "best_val_acc": acc - 0.01, "test_acc": acc}


def core_rows():
    return [row(i, p, f, s, 0.5 + 0.1 * k + 0.01 * s)
            for i in INITS for p in PROTOCOLS for k, f in enumerate(FRACTIONS) for s in SEEDS]


def lld_rows(gain=(0.02, 0.02, -0.01)):
    """finetune_lld for the MAE init: baseline accuracy plus a per-seed gain."""
    return [row("mae", "finetune_lld", f, s, 0.5 + 0.1 * k + 0.01 * s + gain[s],
                peak_lr=1e-3, layer_decay=0.75)
            for k, f in enumerate(FRACTIONS) for s in SEEDS]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_paired_comparison(tmp_path):
    runs = results.load_results([write_csv(tmp_path / "a.csv", core_rows() + lld_rows())])
    comparison = extension.compare_layer_decay(runs)

    assert [r["fraction"] for r in comparison] == list(FRACTIONS)
    first = comparison[0]
    assert first["n"] == 3 and first["wins"] == 2
    assert first["diff_mean"] == pytest.approx(0.01)  # (0.02 + 0.02 - 0.01) / 3
    assert first["peak_lr"] == 1e-3 and first["layer_decay"] == 0.75 and first["baseline_peak_lr"] == 2e-4


def test_only_seeds_present_for_both_protocols_are_paired(tmp_path):
    lld = [r for r in lld_rows() if r["seed"] != 2]
    runs = results.load_results([write_csv(tmp_path / "a.csv", core_rows() + lld)])
    assert {r["n"] for r in extension.compare_layer_decay(runs)} == {2}


def test_no_extension_runs_means_no_comparison(tmp_path):
    runs = results.load_results([write_csv(tmp_path / "a.csv", core_rows())])
    assert extension.compare_layer_decay(runs) == []
    with pytest.raises(ValueError):
        extension.write_layer_decay_comparison([], tmp_path / "x.md")


def test_core_summary_ignores_extension_runs_but_the_report_adds_the_comparison(tmp_path):
    core = write_csv(tmp_path / "core.csv", core_rows())
    both = [core, write_csv(tmp_path / "lld.csv", lld_rows())]

    report.write_report([core], tmp_path / "core_out")
    report.write_report(both, tmp_path / "both_out")

    assert not (tmp_path / "core_out" / "layer_decay_comparison.md").exists()
    for name in ["summary.csv", "summary.md", "labels_analysis.md"]:
        assert (tmp_path / "core_out" / name).read_text() == (tmp_path / "both_out" / name).read_text()
    text = (tmp_path / "both_out" / "layer_decay_comparison.md").read_text()
    assert "Seeds where decay is better" in text and "2/3" in text and "+1.00" in text


def test_extension_budget_must_match_per_fraction(tmp_path):
    bad = lld_rows()
    bad[0]["peak_lr"] = 5e-3  # one seed with another peak LR than its siblings
    with pytest.raises(ValueError, match="do not share one budget"):
        results.load_results([write_csv(tmp_path / "a.csv", core_rows() + bad)])


def test_old_csvs_without_a_layer_decay_column_still_load(tmp_path):
    path = tmp_path / "old.csv"
    old_fields = [f for f in FIELDS if f != "layer_decay"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=old_fields)
        writer.writeheader()
        writer.writerows({k: v for k, v in r.items() if k != "layer_decay"} for r in core_rows())
    runs = results.load_results([path])
    assert len(runs) == 36 and all(r["layer_decay"] is None for r in runs)
    assert not math.isnan(results.summarize(runs)[("mae", "finetune", 0.1)]["test_mean"])


def test_report_also_draws_the_comparison_figure(tmp_path):
    csvs = [write_csv(tmp_path / "core.csv", core_rows()), write_csv(tmp_path / "lld.csv", lld_rows())]
    report.write_report(csvs, tmp_path / "out")
    assert (tmp_path / "out" / "layer_decay_comparison.png").stat().st_size > 0
    assert (tmp_path / "out" / "layer_decay_comparison.pdf").stat().st_size > 0
