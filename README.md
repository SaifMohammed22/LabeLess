<div align="center">

# LabeLess

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://hydra.cc/"><img alt="Config: Hydra" src="https://img.shields.io/badge/Config-Hydra-89b8cd"></a>

</div>

## Problem Definition
We address image classification on CIFAR-10 using a Vision Transformer (ViT) when only a few labeled images are available. Instead of training the ViT only on labeled data, we first pretrain it without labels using a Masked Autoencoder (MAE), where most patches of each image are hidden, and the model learns to reconstruct them. We then fine-tune the pretrained encoder for classification using only 1%, 10%, or 100% of the training labels and compare it with an identical ViT trained from scratch. The central question is how much self-supervised pretraining reduces the number of labels a ViT needs.

## Why is it important?
In many real applications, images are plentiful, but labels and annotations are expensive because they require expert time: radiologists for medical scans, analysts for satellite imagery, or inspectors for industrial defects.

Vision Transformers now dominate computer vision, yet they are **data-hungry** and perform poorly when trained from scratch on small labeled datasets. Showing that self-supervised pretraining lets a ViT reach good accuracy with a small fraction of the labels directly lowers the cost of deploying modern vision models in label-scarce domains.

## Dataset
We're mainly using [CIFAR10](https://cave.cs.toronto.edu/kriz/cifar.html): a dataset consists of 60000 32x32 colour images in 10 classes, with 6000 images per class. There are 50000 training images and 10000 test images.

## Project Scheme

![Overview of the data pipeline, MAE pretraining (Stage 1) and classification (Stage 2)](assets/image.png)

## How to run

Run all commands from the repository root. Python 3.10 or newer is required.

### Setup

```bash
pip install -e ".[dev]"
python scripts/download_data.py
```

The data splits and normalization stats are already in `data/splits/`.

### Stage 1: MAE pretraining

```bash
python scripts/pretrain_mae.py --device cuda epochs=800 warmup_epochs=40
```

These are the settings of our 800-epoch checkpoint; the other values are the defaults in `configs/pretrain.yaml`, and any of them can be overridden the same way. Checkpoints and the loss log go to `outputs/pretrain/`. Rerunning the command resumes from `last.pt`.

To keep only the encoder:

```bash
python scripts/export_encoder.py outputs/pretrain/last.pt outputs/encoder.pt
```

### Stage 2: classification

The sweep covers 2 initializations (random, MAE) x 2 protocols (linear probe, full fine-tuning) x 3 label fractions (1%, 10%, 100%) x 3 seeds:

```bash
python scripts/run_sweep.py --device cuda --ckpt outputs/encoder.pt --out outputs/results.csv
```

Add `--save-dir outputs/weights` to also keep each run's best-validation weights as `{init}_{protocol}_{fraction}_s{seed}.pt`. It is off by default, and the folder is ignored by git because `outputs/` is.

On a Slurm cluster, `scripts/cluster/sweep.bash` runs the same sweep as two array tasks, and `scripts/cluster/tune.bash` runs the learning-rate search. Edit the environment line and GPU request for your cluster, then `mkdir -p outputs/logs && sbatch scripts/cluster/sweep.bash`.

`--ckpt` accepts an exported encoder or a full pretraining checkpoint. Results are appended run by run, and rerunning the command skips finished runs.

A quick check on CPU, without a checkpoint:

```bash
python scripts/run_sweep.py --device cpu --inits random --protocols probe --fractions 0.01 --seeds 0 --epochs 1 --out outputs/smoke.csv
```

The cluster script writes one CSV per seed and init to `outputs/results_s{seed}_{init}.csv`, and the learning-rate search writes to `outputs/tune/`. Copy the sweep CSVs to `results/raw/` and the tuning CSVs to `results/tuning/`, then summarize the finished sweep (table, figure, labels analysis) and plot the learning-rate tuning:

```bash
python scripts/analyze_results.py results/raw/*.csv --out-dir results
python scripts/plot_tuning.py results/tuning/*.csv results/tuning/tuning.png --chosen probe=0.01 finetune=0.0002
```

`analyze_results.py` refuses to run unless all 36 runs are present and both inits share one budget. See [results/README.md](results/README.md) for what each file in `results/` is.

### Extension: layer-wise learning-rate decay

Full fine-tuning can also use layer-wise LR decay: the head trains with the peak learning rate, and each block toward the embeddings gets it multiplied by one more factor of the decay. It is the protocol `finetune_lld`, which is not part of the 36-run sweep above. Tune the peak LR and decay on validation accuracy, then run the extension with the same budget and seeds as single-LR fine-tuning:

```bash
sbatch scripts/cluster/tune_lld.bash   # 3 peak LRs x 3 decays, MAE init, 10% labels, seed 0
python scripts/run_sweep.py --device cuda --ckpt outputs/last.zip --inits mae --protocols finetune_lld --out outputs/results_lld.csv
```

On the cluster, set `PEAK_LR["finetune_lld"]` and `LAYER_DECAY` in `src/labeless/training/sweep.py` to the tuned values and commit, then `sbatch scripts/cluster/sweep_lld.bash`. Copy the CSVs next to the others in `results/raw/`; `analyze_results.py` then also writes `layer_decay_comparison.md`, a per-seed paired comparison against single-LR fine-tuning. The core table, figure and labels analysis do not change.

### Tests

```bash
pytest
```


## Pretraining results

The MAE was pretrained for 800 epochs on the 45,000 unlabeled training images. The loss is the mean squared error on the hidden patches, with each target patch normalized by its own mean and variance.

![MAE reconstruction loss and learning rate over 800 epochs](assets/pretrain_loss.png)

Reconstructions of validation images with 75% of the patches hidden, using the same mask for every checkpoint:

![Original, masked and reconstructed validation images at epochs 100, 400 and 800](assets/reconstructions.png)

Visible patches are copied from the original. Because the model predicts normalized patches, each predicted patch is rescaled with the true mean and variance of that patch, so these images show the predicted structure, not predicted brightness or color.


## Classification results

Top-1 test accuracy on the 10,000 CIFAR-10 test images, mean ± std over 3 seeds. Every run is trained with the same budget for both initializations; the learning rates were tuned on validation accuracy only.

| Setting | 1% labels | 10% labels | 100% labels |
|---|---|---|---|
| random init, linear probe | 26.77 ± 1.47 | 34.10 ± 0.86 | 37.19 ± 1.37 |
| random init, fine-tune | 32.58 ± 0.74 | 52.63 ± 0.62 | 77.58 ± 0.62 |
| MAE init, linear probe | 64.60 ± 0.27 | 73.38 ± 0.12 | 75.55 ± 0.06 |
| MAE init, fine-tune | 64.53 ± 1.33 | 81.38 ± 0.13 | 91.79 ± 0.21 |

![Test accuracy against the fraction of labels used](results/accuracy_vs_labels.png)

- MAE initialization is better than random initialization at every label budget and for both protocols.
- With 1% of the labels (450 images), the MAE linear probe and the MAE fine-tune reach the same accuracy within noise (64.60 vs 64.53).
- Read off the random-init fine-tune curve, the MAE fine-tune result at 1% labels (64.5%) corresponds to roughly 30% of the labels. This compares accuracy at label budgets; it is not a measure of annotation cost, and it is interpolated from three points ([details](results/labels_analysis.md)).

Caveats: three seeds give only a rough standard deviation. The learning rates were tuned with the MAE initialization (10% labels, one seed) and reused for random init, which may favor MAE. Epochs, warmup and batch size were not tuned.

### Extension: layer-wise learning-rate decay

Full fine-tuning with layer-wise learning-rate decay (head at the peak learning rate, each block toward the embeddings scaled by a further factor of 0.75), compared with single-LR fine-tuning. Both start from the MAE checkpoint and use the same budget and seeds. Test accuracy, mean ± std over 3 seeds:

| Labels | Single LR | Layer-wise decay | Difference (points) | Seeds where decay is better |
|---|---|---|---|---|
| 1% | 64.53 ± 1.33 | 66.88 ± 1.22 | +2.35 ± 2.46 | 3/3 |
| 10% | 81.38 ± 0.13 | 82.49 ± 0.29 | +1.11 ± 0.22 | 3/3 |
| 100% | 91.79 ± 0.21 | 92.69 ± 0.26 | +0.90 ± 0.36 | 3/3 |

![Single-LR fine-tuning against layer-wise LR decay](results/layer_decay_comparison.png)

- Layer-wise decay is better in every seed at every label fraction. The gains at 10% and 100% (about 1 point) are several times their paired standard deviation. At 1% the gain is larger (+2.35) but so is its spread (2.46), so with three seeds it is not clearly separated from noise.
- Peak learning rate (2e-3) and decay (0.75) were tuned on validation accuracy only, with the MAE init, 10% labels and one seed ([tuning grid](results/tuning/tuning_lld.png)). The best peak learning rate was the largest in the grid, so a better setting may exist, and the extension had 9 tuning settings against 5 for the single-LR baseline.
- Only the MAE init was run with layer-wise decay. The full table is in [results/layer_decay_comparison.md](results/layer_decay_comparison.md).

## Pretrained checkpoint

The 800-epoch checkpoint is not stored in git. [Download it from Google Drive](https://drive.google.com/file/d/16xcLm0neA5vzFndDO-GuncKccOyYNInC/view?usp=sharing), save it as `outputs/last.zip` without unzipping it, and pass it to the sweep with `--ckpt outputs/last.zip`.

To train it yourself instead, use the Stage 1 command above and pass `outputs/pretrain/last.pt` or the exported encoder to `--ckpt`.

## Project Structure

```text
LabeLess/
├── assets/                  # figures used in this README
├── configs/
│   ├── pretrain.yaml        # MAE pretraining hyperparameters
│   └── dataset.yaml         # CIFAR-10 class names
├── data/
│   ├── cifar10/             # downloaded dataset (not in git)
│   └── splits/              # fixed split indices and normalization stats
├── scripts/
│   ├── download_data.py     # download CIFAR-10
│   ├── make_splits.py       # create the splits and stats
│   ├── overfit_mae.py       # MAE sanity check on 8 images
│   ├── pretrain_mae.py      # Stage 1: pretraining
│   ├── export_encoder.py    # save the encoder without the decoder
│   ├── plot_pretrain_loss.py
│   ├── plot_reconstructions.py
│   ├── run_sweep.py         # Stage 2: the 36 classification runs
│   ├── analyze_results.py   # Stage 2: merge CSVs, summary table, figure, labels analysis
│   ├── plot_tuning.py       # Stage 2: learning-rate tuning plot
│   └── cluster/             # Slurm scripts: sweep, tune, and the layer-decay extension
├── src/labeless/
│   ├── dataset/             # splits, transforms, data loaders
│   ├── models/              # patchify, ViT-Tiny encoder, MAE, classifier
│   ├── training/            # pretraining, encoder export, fine-tuning, the sweep
│   ├── evaluation/          # top-1 accuracy
│   ├── analysis/            # results merging and validation, summary table, figures
│   ├── visualization/       # MAE reconstructions
│   └── settings.py          # the experiment grid (inits, protocols, fractions, seeds)
├── results/                 # final Stage 2 results (in git), see results/README.md
├── tests/                   # pytest suite
├── outputs/                 # checkpoints and logs (not in git)
└── pyproject.toml
```

## References

- K. He, X. Chen, S. Xie, Y. Li, P. Dollár and R. Girshick. *Masked Autoencoders Are Scalable Vision Learners.* CVPR, 2022.
- A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR, 2021.
- A. Krizhevsky and G. Hinton. *Learning Multiple Layers of Features from Tiny Images.* Technical report, University of Toronto, 2009.

## Team
- [Saif Mohammed](https://github.com/SaifMohammed22)
- [Mennat Allah Khalifa](https://github.com/Menna1812)

## Acknowledgement
Some parts of this project are adapted from or inspired by [Boyuan Chen](https://github.com/buoyancy99/research-template.git) ML research template under MIT License.
```
@article{chen2025diffusion,
  title={Diffusion forcing: Next-token prediction meets full-sequence diffusion},
  author={Chen, Boyuan and Mart{\'\i} Mons{\'o}, Diego and Du, Yilun and Simchowitz, Max and Tedrake, Russ and Sitzmann, Vincent},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={24081--24125},
  year={2025}
}