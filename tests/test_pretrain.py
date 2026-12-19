import json
import shutil

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from labeless.models.encoder import ViTEncoder
from labeless.models.mae import MAE
from labeless.training.export import export_encoder
from labeless.training.pretrain import NO_DECAY_TOKENS, load_checkpoint, lr_at, param_groups, train

TINY_MODEL = dict(
    img_size=32, patch_size=4, dim=32, depth=1, heads=2,
    decoder_dim=16, decoder_depth=1, decoder_heads=2, mlp_ratio=2.0, norm_pix_loss=True,
)
N_IMAGES, BATCH = 32, 8  # 4 steps per epoch


def tiny_cfg(out_dir, epochs):
    return OmegaConf.create({
        "epochs": epochs, "warmup_epochs": 1, "batch_size": BATCH, "blr": 1.5e-4, "min_lr": 1e-6,
        "weight_decay": 0.05, "betas": [0.9, 0.95], "mask_ratio": 0.75, "amp": False,
        "num_workers": 0, "seed": 0, "out_dir": str(out_dir), "save_every": 2, "model": TINY_MODEL,
    })


def fake_loader():
    images = torch.randn(N_IMAGES, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    return DataLoader(images, batch_size=BATCH, shuffle=True, generator=torch.Generator())


# --- LR schedule ---------------------------------------------------------------

TOTAL, WARMUP, PEAK, MIN = 1000, 100, 1e-3, 1e-6


def test_lr_starts_at_zero_and_peaks_after_warmup():
    assert lr_at(0, TOTAL, WARMUP, PEAK, MIN) == 0.0
    assert lr_at(WARMUP, TOTAL, WARMUP, PEAK, MIN) == pytest.approx(PEAK)


def test_lr_ends_at_min_lr():
    assert lr_at(TOTAL - 1, TOTAL, WARMUP, PEAK, MIN) == pytest.approx(MIN, abs=1e-8)


def test_lr_rises_during_warmup_and_never_rises_after():
    lrs = [lr_at(s, TOTAL, WARMUP, PEAK, MIN) for s in range(TOTAL)]
    assert all(a < b for a, b in zip(lrs[:WARMUP], lrs[1:WARMUP + 1]))
    assert all(a >= b for a, b in zip(lrs[WARMUP:], lrs[WARMUP + 1:]))


# --- parameter groups ------------------------------------------------------------

def test_no_1d_tensor_or_token_is_decayed():
    model = MAE(**TINY_MODEL)
    decay, no_decay = param_groups(model, 0.05)
    names = {id(p): n for n, p in model.named_parameters()}
    decayed = {names[id(p)] for p in decay["params"]}
    not_decayed = {names[id(p)] for p in no_decay["params"]}

    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    assert decayed | not_decayed == set(names.values()) and not decayed & not_decayed
    assert not any(p.ndim < 2 for p in decay["params"])
    assert NO_DECAY_TOKENS <= not_decayed


# --- training, resume, export ----------------------------------------------------------

def test_resume_continues_the_run(tmp_path):
    train(tiny_cfg(tmp_path, epochs=2), fake_loader(), "cpu")
    train(tiny_cfg(tmp_path, epochs=3), fake_loader(), "cpu")

    ckpt = load_checkpoint(tmp_path / "last.pt")
    assert (ckpt["epoch"], ckpt["step"]) == (3, 12)
    log = (tmp_path / "pretrain_log.csv").read_text().splitlines()
    assert [row.split(",")[0] for row in log[1:]] == ["1", "2", "3"]
    assert (tmp_path / "epoch_002.pt").exists()
    assert len(json.loads((tmp_path / "viz_indices.json").read_text())) == 8


def test_resume_matches_an_uninterrupted_run(tmp_path):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train(tiny_cfg(full, epochs=3), fake_loader(), "cpu")

    resumed.mkdir()
    shutil.copyfile(full / "epoch_002.pt", resumed / "last.pt")  # as if the run stopped after epoch 2
    train(tiny_cfg(resumed, epochs=3), fake_loader(), "cpu")

    a, b = load_checkpoint(full / "last.pt")["model"], load_checkpoint(resumed / "last.pt")["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_exported_encoder_loads_strictly(tmp_path):
    train(tiny_cfg(tmp_path, epochs=1), fake_loader(), "cpu")
    export_encoder(tmp_path / "last.pt", tmp_path / "encoder.pt")

    exported = torch.load(tmp_path / "encoder.pt", weights_only=True)
    ViTEncoder(**exported["config"]).load_state_dict(exported["encoder"], strict=True)
    assert exported["epoch"] == 1
    assert set(exported["norm_stats"]) == {"mean", "std"}


def test_amp_on_cpu_is_rejected(tmp_path):
    cfg = tiny_cfg(tmp_path, epochs=1)
    cfg.amp = True
    with pytest.raises(ValueError, match="--device cuda"):
        train(cfg, fake_loader(), "cpu")
