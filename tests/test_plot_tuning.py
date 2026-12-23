import csv

import pytest

from labeless.analysis import plots
FIELDS = ["init", "protocol", "fraction", "seed", "epochs", "warmup_epochs", "batch_size",
          "peak_lr", "best_val_acc", "test_acc"]


@pytest.fixture
def pt():
    return plots


def write_run(path, protocol, lr, val):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({"init": "mae", "protocol": protocol, "fraction": 0.1, "seed": 0,
                         "epochs": 100, "warmup_epochs": 10, "batch_size": 256,
                         "peak_lr": lr, "best_val_acc": val, "test_acc": 0.0})
    return path


def test_reads_points_sorted_by_learning_rate(pt, tmp_path):
    paths = [
        write_run(tmp_path / "a.csv", "probe", 0.01, 0.72),
        write_run(tmp_path / "b.csv", "probe", 0.001, 0.70),
        write_run(tmp_path / "c.csv", "finetune", 0.0002, 0.81),
    ]
    points = pt.read_tuning(paths)
    assert points["probe"] == [(0.001, 0.70), (0.01, 0.72)]
    assert points["finetune"] == [(0.0002, 0.81)]


def test_same_setting_twice_is_refused(pt, tmp_path):
    paths = [write_run(tmp_path / "a.csv", "probe", 0.01, 0.72),
             write_run(tmp_path / "b.csv", "probe", 0.01, 0.73)]
    with pytest.raises(ValueError, match="two runs"):
        pt.read_tuning(paths)


def test_writes_png_and_pdf(pt, tmp_path):
    paths = [write_run(tmp_path / "a.csv", "probe", 0.01, 0.72),
             write_run(tmp_path / "b.csv", "finetune", 0.0002, 0.81)]
    out = tmp_path / "tuning.png"
    pt.plot_tuning(pt.read_tuning(paths), out)
    assert out.stat().st_size > 0 and out.with_suffix(".pdf").stat().st_size > 0


def test_chosen_learning_rate_must_have_a_run(pt, tmp_path):
    points = pt.read_tuning([write_run(tmp_path / "a.csv", "probe", 0.01, 0.72)])
    with pytest.raises(ValueError, match="no probe run"):
        pt.plot_tuning(points, tmp_path / "t.png", {"probe": 0.5})
    pt.plot_tuning(points, tmp_path / "t.png", {"probe": 0.01})
    assert (tmp_path / "t.png").stat().st_size > 0


def test_parse_chosen(pt):
    assert pt.parse_chosen(["probe=0.01", "finetune=2e-4"]) == {"probe": 0.01, "finetune": 2e-4}
    with pytest.raises(ValueError):
        pt.parse_chosen(["linear=0.01"])
