import pytest

from labeless.training import sweep as sweep_module


@pytest.fixture
def sweep():
    return sweep_module


@pytest.fixture
def calls(sweep, monkeypatch):
    """Replace training with a stub that records which runs were started."""
    started = []

    def fake_run_one(init, protocol, fraction, seed, ckpt_path, device, budget, num_workers, save_path=None):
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


def test_layer_decay_protocol_is_not_part_of_the_default_36_runs(sweep, calls, args):
    sweep.run_sweep(**args)
    assert {protocol for _, protocol, *_ in calls} == {"probe", "finetune"}


def test_layer_decay_budget_matches_finetune_except_for_the_decay(sweep):
    plain = sweep.budget_for("finetune", 0.1)
    lld = sweep.budget_for("finetune_lld", 0.1)
    assert "layer_decay" not in plain
    assert lld["layer_decay"] == sweep.LAYER_DECAY
    assert {k: lld[k] for k in ("epochs", "warmup_epochs", "batch_size")} == {
        k: plain[k] for k in ("epochs", "warmup_epochs", "batch_size")
    }
    assert sweep.budget_for("finetune_lld", 0.1, layer_decay=0.6)["layer_decay"] == 0.6


def test_layer_decay_runs_are_written_with_their_decay(sweep, calls, args):
    sweep.run_sweep(**args, inits=["mae"], protocols=["finetune_lld"], seeds=[0], layer_decay=0.8)
    rows = sweep.read_results(args["out"])
    assert len(rows) == 3
    assert {row["layer_decay"] for row in rows.values()} == {"0.8"}


def test_refuses_to_mix_layer_decays_in_one_csv(sweep, calls, args):
    kwargs = {**args, "inits": ["mae"], "protocols": ["finetune_lld"], "seeds": [0]}
    sweep.run_sweep(**kwargs, layer_decay=0.8)
    calls.clear()
    with pytest.raises(ValueError, match="different budget"):
        sweep.run_sweep(**kwargs, layer_decay=0.7)
    assert calls == []


def test_layer_decay_must_be_valid_and_protocol_known(sweep, calls, args):
    with pytest.raises(ValueError, match="layer-decay"):
        sweep.run_sweep(**args, layer_decay=1.5)
    with pytest.raises(ValueError, match="unknown protocols"):
        sweep.run_sweep(**args, protocols=["nonsense"])


def test_run_one_passes_the_layer_decay_to_finetune(sweep, monkeypatch, tmp_path):
    seen = {}

    def fake_finetune(model, loaders, device, **kwargs):
        seen.update(kwargs, trainable=all(p.requires_grad for p in model.encoder.parameters()))
        return 0.5, 0.4

    monkeypatch.setattr(sweep, "finetune", fake_finetune)
    monkeypatch.setattr(sweep, "get_loaders", lambda *a, **k: None)
    budget = sweep.budget_for("finetune_lld", 0.01, layer_decay=0.6)
    sweep.run_one("random", "finetune_lld", 0.01, 0, None, "cpu", budget)
    assert seen["layer_decay"] == 0.6 and seen["trainable"]

    seen.clear()
    sweep.run_one("random", "finetune", 0.01, 0, None, "cpu", sweep.budget_for("finetune", 0.01))
    assert seen["layer_decay"] is None


def test_save_dir_gives_each_run_its_own_weights_file(sweep, monkeypatch, args, tmp_path):
    paths = []

    def fake_run_one(init, protocol, fraction, seed, ckpt_path, device, budget, num_workers, save_path=None):
        paths.append(save_path)
        return {
            "init": init, "protocol": protocol, "fraction": fraction, "seed": seed,
            **budget, "best_val_acc": 0.5, "test_acc": 0.4,
        }

    monkeypatch.setattr(sweep, "run_one", fake_run_one)
    sweep.run_sweep(**args, inits=["mae"], protocols=["finetune"], fractions=[0.1], seeds=[0, 1],
                    save_dir=tmp_path / "weights")
    assert paths == [tmp_path / "weights" / "mae_finetune_0.1_s0.pt", tmp_path / "weights" / "mae_finetune_0.1_s1.pt"]

    paths.clear()
    sweep.run_sweep(**{**args, "out": tmp_path / "other.csv"}, inits=["mae"], protocols=["finetune"],
                    fractions=[0.1], seeds=[0])
    assert paths == [None]  # off by default


def test_run_one_saves_the_trained_classifier(sweep, monkeypatch, tmp_path):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    data = TensorDataset(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,)))
    monkeypatch.setattr(sweep, "get_loaders", lambda *a, **k: tuple(DataLoader(data, batch_size=4) for _ in range(3)))
    path = tmp_path / "w" / "run.pt"
    budget = sweep.budget_for("probe", 0.01, epochs=1)
    sweep.run_one("random", "probe", 0.01, 0, None, "cpu", budget, 0, path)
    state = torch.load(path)
    assert any(k.startswith("encoder.") for k in state) and any(k.startswith("head.") for k in state)
