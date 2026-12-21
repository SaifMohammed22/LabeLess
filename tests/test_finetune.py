import pytest
import torch
from torch import nn

from labeless.training import finetune as ft


def _batch(n):
    return torch.randn(n, 3, 2, 2), torch.randint(0, 10, (n,))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(12, 10))


@pytest.fixture
def loaders():
    """(train, val, test) as plain lists of batches."""
    torch.manual_seed(1)
    return [_batch(4), _batch(2)], [_batch(4)], [_batch(3)]


def test_train_one_epoch_counts_steps_and_updates_weights(model, loaders):
    optimizer = torch.optim.AdamW(model.parameters())
    before = model[1].weight.detach().clone()

    step, loss = ft.train_one_epoch(
        model, loaders[0], optimizer, "cpu", step=5,
        total_steps=20, warmup_steps=2, peak_lr=1e-2, min_lr=1e-6,
    )

    assert step == 7
    assert loss > 0
    assert not torch.equal(model[1].weight, before)


def test_finetune_tests_the_best_validation_weights_once(model, loaders, monkeypatch):
    _, val_loader, test_loader = loaders
    val_scores = iter([0.2, 0.9, 0.5])  # the middle epoch is the best one
    seen_val, seen_test = [], []

    def fake_evaluate(m, loader, device):
        weight = m[1].weight.detach().clone()
        if loader is val_loader:
            seen_val.append(weight)
            return next(val_scores)
        assert loader is test_loader
        seen_test.append(weight)
        return 0.7

    monkeypatch.setattr(ft, "evaluate", fake_evaluate)

    result = ft.finetune(model, loaders, "cpu", epochs=3, warmup_epochs=1, peak_lr=1e-2)

    assert result == (0.9, 0.7)
    assert len(seen_test) == 1
    assert torch.equal(seen_test[0], seen_val[1])
    assert not torch.equal(seen_val[1], seen_val[2])  # training did move on
    assert torch.equal(model[1].weight, seen_val[1])


def test_finetune_leaves_frozen_weights_unchanged(model, loaders):
    model[1].bias.requires_grad_(False)
    bias = model[1].bias.detach().clone()

    ft.finetune(model, loaders, "cpu", epochs=2, warmup_epochs=0, peak_lr=1e-2)

    assert torch.equal(model[1].bias, bias)


def test_finetune_rejects_zero_epochs(model, loaders):
    with pytest.raises(ValueError):
        ft.finetune(model, loaders, "cpu", epochs=0, warmup_epochs=0, peak_lr=1e-2)
