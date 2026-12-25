"""The Stage 2 sweep: 2 inits x 2 protocols x 3 label fractions x 3 seeds = 36 runs.

Each finished run is appended to a results CSV, so an interrupted sweep resumes where it stopped.
Command-line entry point: scripts/run_sweep.py.
"""

import csv
import itertools
from collections.abc import Sequence
from pathlib import Path

import torch

from labeless.dataset.cifar10 import get_loaders
from labeless.models.classifier import Classifier
from labeless.settings import (
    BUDGET_FIELDS,
    EXTENSION_PROTOCOLS,
    FRACTIONS,
    INITS,
    KEY_FIELDS,
    PROTOCOLS,
    SEEDS,
)
from labeless.training.finetune import finetune

# Training budget, identical for both inits. Epochs, warmup and batch size are untuned.
BUDGET = {
    0.01: {"epochs": 100, "warmup_epochs": 10, "batch_size": 64},
    0.1: {"epochs": 100, "warmup_epochs": 10, "batch_size": 256},
    1.0: {"epochs": 50, "warmup_epochs": 5, "batch_size": 256},
}
# Tuned on validation accuracy only: MAE init, 10% labels, seed 0, grid 5e-5..1e-3 (finetune)
# and 3e-4..3e-2 (probe). Used unchanged for every fraction, seed and init.
PEAK_LR = {"probe": 1e-2, "finetune": 2e-4}

# Extension: fine-tuning with layer-wise LR decay ("finetune_lld"). Same budget as "finetune"; the
# peak LR (of the head) and the decay are tuned separately, on validation accuracy only.
# Tuned on validation accuracy only (scripts/cluster/tune_lld.bash): MAE init, 10% labels, seed 0,
# grid 5e-4..2e-3 x decay 0.65..0.85. The best peak LR is the edge of that grid.
PEAK_LR["finetune_lld"] = 2e-3
LAYER_DECAY = 0.75

FIELDS = [*KEY_FIELDS, *BUDGET_FIELDS, "layer_decay", "best_val_acc", "test_acc"]


def budget_for(
    protocol: str,
    fraction: float,
    epochs: int | None = None,
    peak_lr: float | None = None,
    batch_size: int | None = None,
    layer_decay: float | None = None,
) -> dict:
    """Hyperparameters of a run; the optional arguments override the defaults
    (`epochs` for smoke tests, `peak_lr`, `batch_size` and `layer_decay` for tuning).

    Only the finetune_lld protocol has a `layer_decay` entry.
    """
    budget = {**BUDGET[fraction], "peak_lr": PEAK_LR[protocol] if peak_lr is None else peak_lr}
    if protocol == "finetune_lld":
        budget["layer_decay"] = LAYER_DECAY if layer_decay is None else layer_decay
    if batch_size is not None:
        budget["batch_size"] = batch_size
    if epochs is not None:
        budget["epochs"] = epochs
        budget["warmup_epochs"] = min(budget["warmup_epochs"], epochs - 1)
    return budget


def run_one(
    init: str,
    protocol: str,
    fraction: float,
    seed: int,
    ckpt_path: Path | None,
    device: str,
    budget: dict,
    num_workers: int = 2,
    save_path: Path | None = None,
) -> dict:
    """Train and test one setting; return a CSV row with the FIELDS keys.

    If `save_path` is given, the best-validation weights of the whole classifier are saved there.
    """
    torch.manual_seed(seed)  # before the model, so its random weights follow the seed
    model = Classifier(ckpt_path if init == "mae" else None, freeze=protocol == "probe")
    loaders = get_loaders(fraction, budget["batch_size"], seed, num_workers)
    best_val, test_acc = finetune(
        model, loaders, device,
        epochs=budget["epochs"],
        warmup_epochs=budget["warmup_epochs"],
        peak_lr=budget["peak_lr"],
        layer_decay=budget.get("layer_decay"),
        save_path=save_path,
    )
    return {
        "init": init, "protocol": protocol, "fraction": fraction, "seed": seed,
        **budget, "best_val_acc": best_val, "test_acc": test_acc,
    }


def _key(row: dict) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in KEY_FIELDS)


def read_results(path: Path) -> dict[tuple[str, ...], dict]:
    """Finished runs in the CSV, by (init, protocol, fraction, seed)."""
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {_key(row): row for row in csv.DictReader(f)}


def append_result(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_sweep(
    out: Path,
    device: str,
    ckpt: Path | None = None,
    inits: Sequence[str] = INITS,
    protocols: Sequence[str] = PROTOCOLS,
    fractions: Sequence[float] = FRACTIONS,
    seeds: Sequence[int] = SEEDS,
    epochs: int | None = None,
    peak_lr: float | None = None,
    batch_size: int | None = None,
    num_workers: int = 2,
    layer_decay: float | None = None,
    save_dir: Path | None = None,
) -> None:
    """Run the requested settings, appending each result to `out` and skipping finished ones.

    `epochs`, `peak_lr`, `batch_size` and `layer_decay` override the budget (smoke tests, tuning);
    `layer_decay` only matters for the finetune_lld protocol. Raises ValueError
    before training anything if the arguments are invalid or `out` holds runs with another budget.
    With `save_dir`, each run's best-validation weights are saved as
    `{init}_{protocol}_{fraction}_s{seed}.pt` (state dict of the whole classifier).
    """
    if "mae" in inits and (ckpt is None or not Path(ckpt).is_file()):
        raise ValueError(f"The mae init needs --ckpt pointing to a checkpoint file, got {ckpt}.")
    if epochs is not None and epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if peak_lr is not None and peak_lr <= 0:
        raise ValueError("--peak-lr must be positive.")
    if batch_size is not None and batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if layer_decay is not None and not 0 < layer_decay <= 1:
        raise ValueError("--layer-decay must be in (0, 1].")
    unknown = set(protocols) - {*PROTOCOLS, *EXTENSION_PROTOCOLS}
    if unknown:
        raise ValueError(f"unknown protocols: {sorted(unknown)}")
    overrides = {"epochs": epochs, "peak_lr": peak_lr, "batch_size": batch_size, "layer_decay": layer_decay}

    out = Path(out)
    done = read_results(out)
    runs = list(itertools.product(inits, protocols, fractions, seeds))

    # Check before training anything: one CSV must never mix two budgets.
    for init, protocol, fraction, seed in runs:
        row = done.get((init, protocol, str(fraction), str(seed)))
        budget = budget_for(protocol, fraction, **overrides)
        if row and any(row.get(field) != str(budget[field]) for field in budget):
            raise ValueError(f"{out} holds runs with a different budget; use another --out.")

    for i, (init, protocol, fraction, seed) in enumerate(runs, start=1):
        name = f"[{i}/{len(runs)}] {init} {protocol} fraction={fraction} seed={seed}"
        if (init, protocol, str(fraction), str(seed)) in done:
            print(f"{name}: already done, skipping")
            continue
        print(name, flush=True)
        save_path = None if save_dir is None else Path(save_dir) / f"{init}_{protocol}_{fraction}_s{seed}.pt"
        row = run_one(
            init, protocol, fraction, seed, ckpt, device,
            budget_for(protocol, fraction, **overrides), num_workers, save_path,
        )
        append_result(out, row)
        print(f"  val {row['best_val_acc']:.4f}  test {row['test_acc']:.4f}")
