# Stage 2 results

Final classification results of the sweep: 2 inits (random, MAE) x 2 protocols (linear probe,
fine-tune) x 3 label fractions (1%, 10%, 100%) x 3 seeds = 36 runs.

| Path | What it is |
|---|---|
| `raw/results_s{seed}_{init}.csv` | The 36 runs as written by `scripts/run_sweep.py`: epochs, warmup, batch size, peak learning rate, best validation accuracy, test accuracy. One CSV per seed and init. |
| `summary.csv`, `summary.md` | Test accuracy as mean and sample std over 3 seeds, per setting. |
| `accuracy_vs_labels.png/.pdf` | Test accuracy against label fraction, error bars over seeds. |
| `labels_analysis.md` | MAE-minus-random accuracy gap per label budget, and the random-init label budget that matches each MAE result. |
| `tuning/tuning.png` | Validation accuracy against peak learning rate, the basis for the chosen values. |
| `raw/results_s{seed}_mae_lld.csv` | The 9 layer-wise LR decay runs (extension), same columns plus `layer_decay`. |
| `layer_decay_comparison.md/.png/.pdf` | Layer-wise LR decay against single-LR fine-tuning, paired by seed. |
| `tuning/tuning_lld.png` | Validation accuracy over the peak LR x decay grid of the extension. |

## Extension: layer-wise LR decay

`finetune_lld` runs (MAE init, 3 fractions x 3 seeds) are written by `scripts/cluster/sweep_lld.bash`
and compared with single-LR fine-tuning in `layer_decay_comparison.md`. The comparison uses the same
budget and seeds for both. The peak LR (2e-3) and decay (0.75) were tuned on validation accuracy only
(`scripts/cluster/tune_lld.bash`: MAE init, 10% labels, seed 0, 9 settings against 5 for the
single-LR baseline). The tuned peak LR was the top of its grid, and a second tuning round was not run.

## Protocol

- **Splits:** 45,000 train / 5,000 validation / 10,000 test. The 1% and 10% subsets are stratified
  subsets of the training split (450 and 4,500 images).
- **Model selection:** each run keeps the epoch with the best validation accuracy, and the test set
  is evaluated once with those weights.
- **Learning rates:** tuned on validation accuracy only, with the MAE init, 10% labels and seed 0:
  fine-tune 2e-4 (grid 5e-5 to 1e-3) and linear probe 1e-2 (grid 3e-4 to 3e-2). The same values are
  used for every fraction, seed and init. The probe's accuracy was flat above 3e-3, so 1e-2 was
  chosen on the plateau instead of the nominal best, 3e-2. Epochs, warmup and batch size were not
  tuned (see `BUDGET` in `src/labeless/training/sweep.py`).
- **Same budget for both inits:** `analyze_results.py` refuses to run if the two inits differ in any
  budget field for the same protocol and fraction.

## Reproduce

```bash
python scripts/analyze_results.py results/raw/*.csv --out-dir results
python scripts/plot_tuning.py <tuning CSVs> results/tuning/tuning.png --chosen probe=0.01 finetune=0.0002
```

The tuning CSVs (one run each, written by `scripts/cluster/tune.bash` to `outputs/tune/`) are not
in this folder, only the plot is. Copy them to `results/tuning/` to make the plot reproducible too.

## Compute

The sweep ran as two Slurm array tasks (`scripts/cluster/sweep.bash`), each on one NVIDIA GeForce
RTX 5060 Ti (nodes gpu-02 and gpu-09) with 8 CPU workers for data loading. The tasks took 1 h 23 min
and 1 h 25 min and ran at the same time, so the whole sweep finished in about 1 h 25 min of wall-clock
time, or about 2 h 49 min of GPU time.

## Caveats

- Three seeds give a rough standard deviation only.
- The learning rates were tuned with the MAE init and reused for random init, which may favor MAE.
- The labels analysis compares accuracy at label budgets from three points; it is not a measure of
  annotation cost.
