#!/bin/bash
# Tuning for the layer-wise LR decay extension: MAE init, 10% labels, seed 0, protocol finetune_lld.
# Grid: peak LR (of the head) x decay, 9 runs split over 2 array tasks (2 jobs per user allowed).
# Choose by best_val_acc ONLY (never test_acc).
# Submit from the repo root, after `mkdir -p outputs/logs`:  sbatch scripts/cluster/tune_lld.bash
#SBATCH --job-name=labeless-lld-tune
#SBATCH --gres=gpu:rtx5060ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=outputs/logs/tune_lld_%A_%a.out

set -euo pipefail

source /data/asem.a.abdelaziz/gp-2027a/myenv/bin/activate

export PYTHONPATH=src

LRS=(5e-4 1e-3 2e-3)
DECAYS=(0.65 0.75 0.85)

echo "node: $(hostname)  task: ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name --format=csv,noheader

i=0
for LR in "${LRS[@]}"; do
    for DECAY in "${DECAYS[@]}"; do
        if [ $((i % 2)) -eq "$SLURM_ARRAY_TASK_ID" ]; then
            python scripts/run_sweep.py \
                --device cuda \
                --ckpt outputs/last.zip \
                --inits mae \
                --protocols finetune_lld \
                --fractions 0.1 \
                --seeds 0 \
                --peak-lr "${LR}" \
                --layer-decay "${DECAY}" \
                --num-workers "${SLURM_CPUS_PER_TASK}" \
                --out "outputs/tune_lld/lr${LR}_decay${DECAY}.csv"
        fi
        i=$((i + 1))
    done
done
