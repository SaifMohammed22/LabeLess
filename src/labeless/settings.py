"""The Stage 2 experiment grid, shared by the sweep runner and the analysis code."""

INITS = ("random", "mae")
PROTOCOLS = ("probe", "finetune")
FRACTIONS = (0.01, 0.1, 1.0)
SEEDS = (0, 1, 2)

KEY_FIELDS = ["init", "protocol", "fraction", "seed"]
BUDGET_FIELDS = ["epochs", "warmup_epochs", "batch_size", "peak_lr"]
