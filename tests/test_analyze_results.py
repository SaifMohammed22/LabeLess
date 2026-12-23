import csv
import math
import types

import pytest

from labeless.analysis import report, results
from labeless.settings import FRACTIONS, INITS, PROTOCOLS, SEEDS

FIELDS = ["init", "protocol", "fraction", "seed", "epochs", "warmup_epochs", "batch_size",
          "peak_lr", "best_val_acc", "test_acc"]


@pytest.fixture
def an():
    """The results API plus the grid constants, under one name."""
    return types.SimpleNamespace(
        INITS=INITS, PROTOCOLS=PROTOCOLS, FRACTIONS=FRACTIONS, SEEDS=SEEDS,
        load_results=results.load_results, summarize=results.summarize,
        fraction_to_match=results.fraction_to_match,
        write_labels_analysis=results.write_labels_analysis,
        write_report=report.write_report,
    )


def fake_rows(an, drop=None, peak_lr=1e-3):
    """All 36 runs with accuracy depending on init/fraction and a small seed offset."""
    base = {"random": 0.30, "mae": 0.60}
    rows = []
    for init in an.INITS:
        for protocol in an.PROTOCOLS:
            for i, fraction in enumerate(an.FRACTIONS):
                for seed in an.SEEDS:
                    acc = base[init] + 0.1 * i + 0.01 * seed
                    rows.append({
                        "init": init, "protocol": protocol, "fraction": fraction, "seed": seed,
                        "epochs": 10, "warmup_epochs": 1, "batch_size": 64, "peak_lr": peak_lr,
                        "best_val_acc": acc - 0.01, "test_acc": acc,
                    })
    if drop is not None:
        rows = [r for r in rows if not drop(r)]
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_loads_and_summarizes_all_runs(an, tmp_path):
    runs = an.load_results([write_csv(tmp_path / "a.csv", fake_rows(an))])
    assert len(runs) == 36
    summary = an.summarize(runs)
    stats = summary[("mae", "finetune", 0.1)]
    assert stats["n"] == 3
    assert stats["test_mean"] == pytest.approx(0.71)
    assert stats["test_std"] == pytest.approx(0.01)  # sample std of 0.70, 0.71, 0.72


def test_merges_several_csvs(an, tmp_path):
    rows = fake_rows(an)
    paths = [write_csv(tmp_path / f"{i}.csv", rows[i::3]) for i in range(3)]
    assert len(an.load_results(paths)) == 36


def test_missing_runs_are_refused_unless_partial(an, tmp_path):
    path = write_csv(tmp_path / "a.csv", fake_rows(an, drop=lambda r: r["seed"] == 2))
    with pytest.raises(ValueError, match="12 of 36 runs missing"):
        an.load_results([path])
    assert len(an.load_results([path], allow_partial=True)) == 24


def test_duplicate_runs_are_refused(an, tmp_path):
    rows = fake_rows(an)
    paths = [write_csv(tmp_path / "a.csv", rows), write_csv(tmp_path / "b.csv", rows[:1])]
    with pytest.raises(ValueError, match="duplicate"):
        an.load_results(paths)


def test_inits_must_share_one_budget(an, tmp_path):
    rows = fake_rows(an)
    for row in rows:
        if row["init"] == "mae" and row["protocol"] == "probe":
            row["peak_lr"] = 5e-3
    with pytest.raises(ValueError, match="do not share one budget"):
        an.load_results([write_csv(tmp_path / "a.csv", rows)])


def test_outputs_are_written(an, tmp_path):
    csv_path = write_csv(tmp_path / "a.csv", fake_rows(an))
    out = tmp_path / "out"
    assert an.write_report([csv_path], out) == 36
    for name in ["summary.csv", "summary.md", "accuracy_vs_labels.png",
                 "accuracy_vs_labels.pdf", "labels_analysis.md"]:
        assert (out / name).stat().st_size > 0
    table = (out / "summary.md").read_text()
    assert "MAE init, fine-tune" in table and "±" in table


def test_incomplete_sweep_writes_nothing(an, tmp_path):
    path = write_csv(tmp_path / "a.csv", fake_rows(an, drop=lambda r: r["seed"] == 2))
    with pytest.raises(ValueError, match="runs missing"):
        an.write_report([path], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_fraction_to_match_interpolates_in_log_fraction(an):
    curve = {0.01: 0.4, 0.1: 0.6, 1.0: 0.8}
    fraction, _ = an.fraction_to_match(curve, 0.5)
    assert fraction == pytest.approx(10 ** -1.5)
    assert an.fraction_to_match(curve, 0.6)[0] == pytest.approx(0.1)


def test_fraction_to_match_outside_the_measured_range(an):
    curve = {0.01: 0.4, 0.1: 0.6, 1.0: 0.8}
    above, note_above = an.fraction_to_match(curve, 0.9)
    below, note_below = an.fraction_to_match(curve, 0.3)
    assert above is None and "not reached" in note_above
    assert below is None and "already reached" in note_below


def test_labels_analysis_reports_unreached_targets(an, tmp_path):
    summary = an.summarize(an.load_results([write_csv(tmp_path / "a.csv", fake_rows(an))]))
    path = tmp_path / "labels.md"
    an.write_labels_analysis(summary, path)
    text = path.read_text()
    assert "+30.00" in text  # MAE - random gap at every fraction
    assert "not reached even with 100% of the labels" in text  # MAE 100% beats random 100%
    assert not math.isnan(summary[("mae", "probe", 1.0)]["test_mean"])
