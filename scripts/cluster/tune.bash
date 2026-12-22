#!/bin/bash
# Learning-rate tuning: MAE init, 10% labels, seed 0.
# 2 array tasks (the cluster allows 2 jobs per user): task 0 = finetune, task 1 = probe;
# each task tries 3 learning rates one after another. Choose lr by best_val_acc ONLY.
# Submit from the repo root, after `mkdir -p outputs/logs`:  sbatch scripts/cluster/tune.bash
#SBATCH --job-name=labeless-tune
#SBATCH --gres=gpu:rtx5060ti:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --array=0-1
#SBATCH --output=outputs/logs/tune_%A_%a.out

set -euo pipefail

source /data/asem.a.abdelaziz/gp-2027a/myenv/bin/activate

export PYTHONPATH=src

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    PROTOCOL=finetune
    LRS=(5e-5 1e-4)   # round 2: round 1 (2e-4 5e-4 1e-3) was best at 2e-4, the lowest
else
    PROTOCOL=probe
    LRS=(1e-2 3e-2)   # round 2: round 1 (3e-4 1e-3 3e-3) was best at 3e-3, the highest
fi

echo "node: $(hostname)  protocol: ${PROTOCOL}"
nvidia-smi --query-gpu=name --format=csv,noheader

for LR in "${LRS[@]}"; do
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
done
