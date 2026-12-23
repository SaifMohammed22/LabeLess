# Layer-wise LR decay vs single learning rate (MAE init, full fine-tuning)

Single LR: peak LR 0.0002 for every parameter. Layer-wise decay: head LR 0.002, factor 0.75 per layer toward the embeddings. Same budget (epochs, warmup, batch size) and seeds for both.

| Labels | Single LR | Layer-wise decay | Difference (points) | Seeds where decay is better |
|---|---|---|---|---|
| 1% | 64.53 ± 1.33 | 66.88 ± 1.22 | +2.35 ± 2.46 | 3/3 |
| 10% | 81.38 ± 0.13 | 82.49 ± 0.29 | +1.11 ± 0.22 | 3/3 |
| 100% | 91.79 ± 0.21 | 92.69 ± 0.26 | +0.90 ± 0.36 | 3/3 |

Test accuracy in %, mean ± sample std over seeds. The difference is paired by seed (decay minus single LR), with its sample std over seeds. With three seeds, a difference smaller than its std is not distinguishable from noise.
