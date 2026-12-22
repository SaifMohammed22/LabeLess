"""Run sweep: 2 inits x 2 protocols x 3 label fractions x 3 seeds = 36 runs.

Usage:
    python scripts/run_sweep.py --device cuda --ckpt CKPT --out outputs/results.csv
    python scripts/run_sweep.py --device cpu --inits random --protocols probe \\
        --fractions 0.01 --seeds 0 --epochs 1 --out outputs/smoke.csv

Each run is appended to the CSV as soon as it finishes. Rerunning with the same
--out skips the runs already in it.
"""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labeless.dataset.cifar10 import get_loaders 
from labeless.models.classifier import Classifier 
from labeless.training.finetune import finetune 

INITS = ("random", "mae")
PROTOCOLS = ("probe", "finetune")
FRACTIONS = (0.01, 0.1, 1.0)
SEEDS = (0, 1, 2)

# Training budget, identical for both inits. Epochs, warmup and batch size are untuned.
BUDGET = {
    0.01: {"epochs": 100, "warmup_epochs": 10, "batch_size": 64},
    0.1: {"epochs": 100, "warmup_epochs": 10, "batch_size": 256},
    1.0: {"epochs": 50, "warmup_epochs": 5, "batch_size": 256},
}
# Tuned on validation accuracy only: MAE init, 10% labels, seed 0, grid 5e-5..1e-3 (finetune)
# and 3e-4..3e-2 (probe). Used unchanged for every fraction, seed and init.
PEAK_LR = {"probe": 1e-2, "finetune": 2e-4}

KEY_FIELDS = ["init", "protocol", "fraction", "seed"]
BUDGET_FIELDS = ["epochs", "warmup_epochs", "batch_size", "peak_lr"]
FIELDS = [*KEY_FIELDS, *BUDGET_FIELDS, "best_val_acc", "test_acc"]


def budget_for(
    protocol: str,
    fraction: float,
    epochs: int | None = None,
    peak_lr: float | None = None,
    batch_size: int | None = None,
) -> dict:
    """Hyperparameters of a run; the optional arguments override the defaults
    (`epochs` for smoke tests, `peak_lr` and `batch_size` for tuning)."""
    budget = {**BUDGET[fraction], "peak_lr": PEAK_LR[protocol] if peak_lr is None else peak_lr}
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
) -> dict:
    """Train and test one setting; return a CSV row with the FIELDS keys."""
    torch.manual_seed(seed)  # before the model, so its random weights follow the seed
    model = Classifier(ckpt_path if init == "mae" else None, freeze=protocol == "probe")
    loaders = get_loaders(fraction, budget["batch_size"], seed, num_workers)
    best_val, test_acc = finetune(
        model, loaders, device,
        epochs=budget["epochs"],
        warmup_epochs=budget["warmup_epochs"],
        peak_lr=budget["peak_lr"],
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 2 experiment sweep")
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--out", type=Path, required=True, help="results CSV")
    parser.add_argument("--ckpt", type=Path, help="pretrained MAE checkpoint, needed for the mae init")
    parser.add_argument("--inits", nargs="+", choices=INITS, default=INITS)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=PROTOCOLS)
    parser.add_argument("--fractions", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, help="override the epoch budget, e.g. for a smoke test")
    parser.add_argument("--peak-lr", type=float, help="override the peak learning rate (for tuning)")
    parser.add_argument("--batch-size", type=int, help="override the batch size (for tuning)")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda was given but no CUDA GPU is available.")
    if "mae" in args.inits and (args.ckpt is None or not args.ckpt.is_file()):
        sys.exit(f"The mae init needs --ckpt pointing to a checkpoint file, got {args.ckpt}.")
    if args.epochs is not None and args.epochs < 1:
        sys.exit("--epochs must be at least 1.")
    if args.peak_lr is not None and args.peak_lr <= 0:
        sys.exit("--peak-lr must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        sys.exit("--batch-size must be at least 1.")
    overrides = {"epochs": args.epochs, "peak_lr": args.peak_lr, "batch_size": args.batch_size}

    done = read_results(args.out)
    runs = list(itertools.product(args.inits, args.protocols, args.fractions, args.seeds))

    # Check before training anything: one CSV must never mix two budgets.
    for init, protocol, fraction, seed in runs:
        row = done.get((init, protocol, str(fraction), str(seed)))
        budget = budget_for(protocol, fraction, **overrides)
        if row and any(row[field] != str(budget[field]) for field in BUDGET_FIELDS):
            sys.exit(f"{args.out} holds runs with a different budget; use another --out.")

    for i, (init, protocol, fraction, seed) in enumerate(runs, start=1):
        name = f"[{i}/{len(runs)}] {init} {protocol} fraction={fraction} seed={seed}"
        if (init, protocol, str(fraction), str(seed)) in done:
            print(f"{name}: already done, skipping")
            continue
        print(name, flush=True)
        row = run_one(
            init, protocol, fraction, seed, args.ckpt, args.device,
            budget_for(protocol, fraction, **overrides), args.num_workers,
        )
        append_result(args.out, row)
        print(f"  val {row['best_val_acc']:.4f}  test {row['test_acc']:.4f}")


if __name__ == "__main__":
    main()
