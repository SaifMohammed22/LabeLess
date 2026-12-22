#!/bin/bash
# Learning-rate tuning: MAE init, 10% labels, seed 0, one array task per (protocol, lr).
# Choose the best lr by best_val_acc ONLY (never test_acc).
# Submit from the repo root, after `mkdir -p outputs/logs`:  sbatch scripts/cluster/tune.bash
#SBATCH --job-name=labeless-tune
#SBATCH --gres=gpu:rtx5060ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-5%3
#SBATCH --output=outputs/logs/tune_%A_%a.out

set -euo pipefail

source /data/asem.a.abdelaziz/gp-2027a/myenv/bin/activate

export PYTHONPATH=src

# task id -> (protocol, lr)
PROTOCOLS=(probe probe probe finetune finetune finetune)
LRS=(3e-4 1e-3 3e-3 2e-4 5e-4 1e-3)
PROTOCOL=${PROTOCOLS[$SLURM_ARRAY_TASK_ID]}
LR=${LRS[$SLURM_ARRAY_TASK_ID]}

echo "node: $(hostname)  protocol: ${PROTOCOL}  lr: ${LR}"
nvidia-smi --query-gpu=name --format=csv,noheader

python scripts/run_sweep.py \
    --device cuda \
    --ckpt outputs/last.zip \
    --inits mae \
    --protocols "${PROTOCOL}" \
    --fractions 0.1 \
    --seeds 0 \
    --peak-lr "${LR}" \
    --num-workers "${SLURM_CPUS_PER_TASK}" \
    --out "outputs/tune/${PROTOCOL}_lr${LR}.csv"
