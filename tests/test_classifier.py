import pytest
import torch
from torch import nn

from labeless.models.classifier import Classifier
from labeless.models.encoder import ViTEncoder
from labeless.models.mae import MAE

B = 4
TINY_ENCODER = dict(
    img_size=32, patch_size=4, in_chans=3,
    dim=32, depth=1, heads=2, mlp_ratio=2.0,
)
TINY_MAE = dict(
    **TINY_ENCODER, decoder_dim=16, decoder_depth=1, decoder_heads=2,
    norm_pix_loss=True,
)


@pytest.fixture
def imgs() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(B, 3, 32, 32)


@torch.no_grad()
def test_output_shape_is_num_classes(imgs):
    torch.manual_seed(0)
    model = Classifier().eval()
    assert model(imgs).shape == (B, 10)


@torch.no_grad()
def test_custom_num_classes(imgs):
    torch.manual_seed(0)
    model = Classifier(num_classes=7).eval()
    assert model(imgs).shape == (B, 7)


def test_head_is_layernorm_and_linear_over_10_classes():
    model = Classifier()
    assert isinstance(model.head_norm, nn.LayerNorm)
    assert isinstance(model.head, nn.Linear)
    assert model.head.out_features == 10


def test_random_init_when_no_checkpoint():
    torch.manual_seed(0)
    a = Classifier()
    torch.manual_seed(1)
    b = Classifier()
    assert any(
        not torch.equal(pa, pb) for pa, pb in zip(a.parameters(), b.parameters())
    )


def test_loads_exported_encoder_checkpoint(tmp_path):
    encoder = ViTEncoder(**TINY_ENCODER)
    path = tmp_path / "encoder.pt"
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "config": {k: TINY_ENCODER[k] for k in TINY_ENCODER if k != "in_chans"},
            "norm_stats": {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
            "epoch": 3,
        },
        path,
    )

    model = Classifier(ckpt_path=path)
    for name, tensor in encoder.state_dict().items():
        assert torch.equal(model.encoder.state_dict()[name], tensor)


def test_loads_raw_mae_checkpoint(tmp_path):
    mae = MAE(**TINY_MAE)
    path = tmp_path / "last.pt"
    torch.save(
        {
            "model": mae.state_dict(),
            "optimizer": {},
            "scaler": {},
            "epoch": 1,
            "step": 4,
            "config": {"model": TINY_MAE},
        },
        path,
    )

    model = Classifier(ckpt_path=path)
    for name, tensor in mae.encoder.state_dict().items():
        assert torch.equal(model.encoder.state_dict()[name], tensor)


def test_incomplete_checkpoint_raises(tmp_path):
    path = tmp_path / "broken.pt"
    torch.save(
        {
            "encoder": {"decoder_pred.weight": torch.zeros(1)},
            "config": TINY_ENCODER,
        },
        path,
    )
    with pytest.raises(RuntimeError):
        Classifier(ckpt_path=path)

def _one_step(tmp_path, imgs, freeze):
    """Train a tiny classifier for one step; return it with its weights from before."""
    torch.manual_seed(0)
    path = tmp_path / "encoder.pt"
    torch.save(
        {"encoder": ViTEncoder(**TINY_ENCODER).state_dict(), "config": TINY_ENCODER},
        path,
    )
    model = Classifier(ckpt_path=path, freeze=freeze)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    # All parameters on purpose: freezing must hold even if the optimizer gets them.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    labels = torch.arange(len(imgs))
    nn.functional.cross_entropy(model(imgs), labels).backward()
    optimizer.step()
    return model, before


def _changed(model, before, prefix):
    return [
        not torch.equal(p, before[name])
        for name, p in model.named_parameters()
        if name.startswith(prefix)
    ]


def test_frozen_encoder_does_not_train(tmp_path, imgs):
    model, before = _one_step(tmp_path, imgs, freeze=True)

    assert all(p.grad is None for p in model.encoder.parameters())
    assert not any(_changed(model, before, "encoder."))
    assert all(_changed(model, before, "head."))
    assert all(_changed(model, before, "head_norm."))


def test_unfrozen_encoder_trains(tmp_path, imgs):
    model, before = _one_step(tmp_path, imgs, freeze=False)

    assert any(_changed(model, before, "encoder."))
    assert all(_changed(model, before, "head."))
