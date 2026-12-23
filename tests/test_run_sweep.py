import pytest

from labeless.training import sweep as sweep_module


@pytest.fixture
def sweep():
    return sweep_module


@pytest.fixture
def calls(sweep, monkeypatch):
    """Replace training with a stub that records which runs were started."""
    started = []

    def fake_run_one(init, protocol, fraction, seed, ckpt_path, device, budget, num_workers):
        started.append((init, protocol, fraction, seed))
        return {
            "init": init, "protocol": protocol, "fraction": fraction, "seed": seed,
            **budget, "best_val_acc": 0.5, "test_acc": 0.4,
        }

    monkeypatch.setattr(sweep, "run_one", fake_run_one)
    return started


@pytest.fixture
def args(tmp_path):
    ckpt = tmp_path / "encoder.pt"
    ckpt.touch()
    return {"device": "cpu", "ckpt": ckpt, "out": tmp_path / "results.csv"}


def test_full_sweep_runs_36_settings_once(sweep, calls, args, tmp_path):
    sweep.run_sweep(**args)

    assert len(calls) == len(set(calls)) == 36
    assert len(sweep.read_results(tmp_path / "results.csv")) == 36


def test_rerun_only_does_the_missing_runs(sweep, calls, args):
    sweep.run_sweep(**args, seeds=[0])
    calls.clear()

    sweep.run_sweep(**args)

    assert len(calls) == 24
    assert {seed for *_, seed in calls} == {1, 2}


def test_refuses_to_mix_budgets_in_one_csv(sweep, calls, args):
    sweep.run_sweep(**args, epochs=1)
    calls.clear()

    with pytest.raises(ValueError, match="different budget"):
        sweep.run_sweep(**args)
    assert calls == []


def test_budget_is_the_same_for_both_inits(sweep, calls, args, tmp_path):
    sweep.run_sweep(**args)

    rows = sweep.read_results(tmp_path / "results.csv")
    for (init, *rest), row in rows.items():
        other = rows[("mae" if init == "random" else "random", *rest)]
        assert all(row[f] == other[f] for f in sweep.BUDGET_FIELDS)


def test_mae_init_needs_a_checkpoint(sweep, calls, tmp_path):
    with pytest.raises(ValueError, match="--ckpt"):
        sweep.run_sweep(tmp_path / "results.csv", "cpu")
    assert calls == []


def test_peak_lr_and_batch_size_overrides(sweep):
    default = sweep.budget_for("finetune", 0.1)
    tuned = sweep.budget_for("finetune", 0.1, peak_lr=2e-4, batch_size=128)
    assert tuned["peak_lr"] == 2e-4 and tuned["batch_size"] == 128
    assert tuned["epochs"] == default["epochs"]
    assert default["peak_lr"] == sweep.PEAK_LR["finetune"]


def test_refuses_to_mix_learning_rates_in_one_csv(sweep, calls, args):
    sweep.run_sweep(**args, peak_lr=0.0002)
    calls.clear()

    with pytest.raises(ValueError, match="different budget"):
        sweep.run_sweep(**args, peak_lr=0.001)
    assert calls == []
