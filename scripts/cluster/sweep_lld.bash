#!/bin/bash
# Extension sweep: fine-tuning with layer-wise LR decay (protocol finetune_lld), MAE init,
# 3 fractions x 3 seeds = 9 runs, over 2 array tasks (2 jobs per user allowed).
# Uses PEAK_LR["finetune_lld"] and LAYER_DECAY from src/labeless/training/sweep.py: set them to the
# values tuned with scripts/cluster/tune_lld.bash (validation accuracy only) and commit BEFORE submitting.
# Submit from the repo root, after `mkdir -p outputs/logs`:  sbatch scripts/cluster/sweep_lld.bash
#SBATCH --job-name=labeless-lld
#SBATCH --gres=gpu:rtx5060ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=outputs/logs/sweep_lld_%A_%a.out

set -euo pipefail

source /data/asem.a.abdelaziz/gp-2027a/myenv/bin/activate

export PYTHONPATH=src

# task 0: seeds 0 and 1, task 1: seed 2
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    SEEDS=(0 1)
else
    SEEDS=(2)
fi

echo "node: $(hostname)  task: ${SLURM_ARRAY_TASK_ID}  seeds: ${SEEDS[*]}"
nvidia-smi --query-gpu=name --format=csv,noheader

for SEED in "${SEEDS[@]}"; do
    python scripts/run_sweep.py \
        --device cuda \
        --ckpt outputs/last.zip \
        --inits mae \
        --protocols finetune_lld \
        --seeds "${SEED}" \
        --num-workers "${SLURM_CPUS_PER_TASK}" \
        --out "outputs/results_s${SEED}_mae_lld.csv"
done
