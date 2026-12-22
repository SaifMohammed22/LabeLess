#!/bin/bash
# Stage 2 sweep: 36 runs split over 2 array tasks (the cluster allows 2 jobs per user),
# about 18 runs each. One CSV per (seed, init); finished runs are skipped on resubmit.
# Submit from the repo root, after `mkdir -p outputs/logs`:  sbatch scripts/cluster/sweep.bash
#SBATCH --job-name=labeless
#SBATCH --gres=gpu:rtx5060ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=outputs/logs/sweep_%A_%a.out

set -euo pipefail

source /data/asem.a.abdelaziz/gp-2027a/myenv/bin/activate

export PYTHONPATH=src

# task id -> "seed:init" pairs, balanced (each pair is 6 runs, about 30 min)
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    JOBS=(0:random 0:mae 2:random)
else
    JOBS=(1:random 1:mae 2:mae)
fi

echo "node: $(hostname)  task: ${SLURM_ARRAY_TASK_ID}  jobs: ${JOBS[*]}"
nvidia-smi --query-gpu=name --format=csv,noheader

for JOB in "${JOBS[@]}"; do
    SEED=${JOB%%:*}
    INIT=${JOB##*:}
    python scripts/run_sweep.py \
        --device cuda \
        --ckpt outputs/last.zip \
        --seeds "${SEED}" \
        --inits "${INIT}" \
        --num-workers "${SLURM_CPUS_PER_TASK}" \
        --out "outputs/results_s${SEED}_${INIT}.csv"
done
