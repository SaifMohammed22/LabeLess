# Accuracy at fixed label budgets: MAE init vs random init

Gap = MAE test accuracy − random-init test accuracy (percentage points), same protocol and budget.

| Protocol | 1% labels | 10% labels | 100% labels |
|---|---|---|---|
| probe | +37.83 | +39.28 | +38.36 |
| finetune | +31.95 | +28.75 | +14.22 |

## Random-init label budget that matches the MAE result

Interpolated linearly in log(label fraction) on the random-init curve, so treat it as a rough
reading from three points. It compares accuracy at label budgets; it is not a measure of
annotation cost.

- probe, MAE at 1% labels (64.60%): random init: not reached even with 100% of the labels.
- probe, MAE at 10% labels (73.38%): random init: not reached even with 100% of the labels.
- probe, MAE at 100% labels (75.55%): random init: not reached even with 100% of the labels.
- finetune, MAE at 1% labels (64.53%): random init needs about 30% of the labels.
- finetune, MAE at 10% labels (81.38%): random init: not reached even with 100% of the labels.
- finetune, MAE at 100% labels (91.79%): random init: not reached even with 100% of the labels.
