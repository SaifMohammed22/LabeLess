#!/bin/bash
# Stage 2 sweep: one array task per seed (3 seeds -> 3 CSVs).
# Submit from the repo root, after `mkdir -p outputs/logs`:  sbatch scripts/sweep.sbatch
#SBATCH --job-name=labeless
#SBATCH --gres=gpu:rtx5060ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=outputs/logs/sweep_%A_%a.out

set -euo pipefail

source /data/asem.a.abdelaziz/gp-2027a/myenv/bin/activate

export PYTHONPATH=src

echo "node: $(hostname)  seed: ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name --format=csv,noheader

python scripts/run_sweep.py \
    --device cuda \
    --ckpt outputs/last.zip \
    --seeds "${SLURM_ARRAY_TASK_ID}" \
    --num-workers "${SLURM_CPUS_PER_TASK}" \
    --out "outputs/results_seed${SLURM_ARRAY_TASK_ID}.csv"
