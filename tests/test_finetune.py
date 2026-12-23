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


# ---- layer-wise LR decay ----

def _classifier(depth=3):
    from labeless.models.classifier import Classifier
    torch.manual_seed(0)
    model = Classifier()
    model.encoder.blocks = model.encoder.blocks[:depth]  # a small encoder is enough
    return model


def test_layer_ids_run_from_embeddings_to_head():
    assert ft.layer_id("encoder.cls_token", 3) == 0
    assert ft.layer_id("encoder.patch_embed.weight", 3) == 0
    assert ft.layer_id("encoder.blocks.0.attn.qkv.weight", 3) == 1
    assert ft.layer_id("encoder.blocks.2.mlp.fc1.bias", 3) == 3
    assert ft.layer_id("encoder.norm.weight", 3) == 4
    assert ft.layer_id("head_norm.weight", 3) == 4
    assert ft.layer_id("head.bias", 3) == 4


def test_lr_scale_shrinks_towards_the_embeddings():
    model = _classifier(depth=3)
    groups = ft.layerwise_param_groups(model, weight_decay=0.05, layer_decay=0.5)
    scales = {}
    for g in groups:
        for name, p in model.named_parameters():
            if any(p is q for q in g["params"]):
                scales[name] = g["lr_scale"]
    assert scales["head.weight"] == scales["head_norm.weight"] == scales["encoder.norm.weight"] == 1.0
    assert scales["encoder.blocks.2.mlp.fc1.weight"] == 0.5
    assert scales["encoder.blocks.1.mlp.fc1.weight"] == 0.25
    assert scales["encoder.blocks.0.mlp.fc1.weight"] == 0.125
    assert scales["encoder.patch_embed.weight"] == scales["encoder.cls_token"] == 0.0625


def test_layerwise_groups_cover_every_trainable_parameter_once():
    model = _classifier()
    groups = ft.layerwise_param_groups(model, 0.05, 0.75)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len([p for p in model.parameters() if p.requires_grad])


def test_layerwise_weight_decay_only_on_matrices():
    model = _classifier()
    for g in ft.layerwise_param_groups(model, 0.05, 0.75):
        for p in g["params"]:
            if p is not model.encoder.cls_token:  # a 3-D tensor, but excluded by name
                assert g["weight_decay"] == (0.05 if p.ndim >= 2 else 0.0)
    cls_group = next(g for g in ft.layerwise_param_groups(model, 0.05, 0.75)
                     if any(p is model.encoder.cls_token for p in g["params"]))
    assert cls_group["weight_decay"] == 0.0


def test_layerwise_groups_skip_frozen_parameters():
    model = _classifier()
    model.encoder.requires_grad_(False)
    groups = ft.layerwise_param_groups(model, 0.05, 0.75)
    assert {id(p) for g in groups for p in g["params"]} == {
        id(p) for m in (model.head_norm, model.head) for p in m.parameters()
    }


def test_layer_decay_must_be_in_range():
    model = _classifier()
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            ft.layerwise_param_groups(model, 0.05, bad)


def test_train_one_epoch_applies_the_lr_scale():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.AdamW([
        {"params": [model.weight], "lr_scale": 0.1},
        {"params": [model.bias]},  # no scale -> 1.0
    ])
    loader = [(torch.randn(2, 4), torch.randint(0, 2, (2,)))]
    ft.train_one_epoch(model, loader, optimizer, "cpu", step=0, total_steps=10,
                       warmup_steps=0, peak_lr=1e-2, min_lr=0.0)
    lr = ft.lr_at(0, 10, 0, 1e-2, 0.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * lr)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(lr)


def test_deeper_layers_move_more_than_earlier_ones():
    """With a strong decay, the head changes much more than the first block under one step."""
    model = _classifier(depth=2)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(ft.layerwise_param_groups(model, 0.0, 0.1))
    loader = [(torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,)))]
    ft.train_one_epoch(model, loader, optimizer, "cpu", step=0, total_steps=10,
                       warmup_steps=0, peak_lr=1e-3, min_lr=1e-3)
    moved = {n: (p - before[n]).abs().max().item() for n, p in model.named_parameters()}
    assert moved["head.weight"] > 5 * moved["encoder.blocks.0.mlp.fc1.weight"] > 0
