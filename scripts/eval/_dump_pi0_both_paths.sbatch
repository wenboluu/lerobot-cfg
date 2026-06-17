#!/bin/bash
#SBATCH --job-name=pi0-dump-batches
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200"
#SBATCH --mem=64G

# Run both dump scripts in one job: lerobot-eval path + vla-harness path.
# Each produces a pickle of pi0's first-call batch dict. Then we diff.
set -eo pipefail
echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"

echo
echo "============================================"
echo "  PASS 1: lerobot-eval batch dump"
echo "============================================"
bash /scratch/wl2707/research/robotics/lerobot/scripts/eval/_dump_lerobot_eval_batch.sh || \
  echo "[note] lerobot-eval pass exited non-zero (expected after first dump)"

echo
echo "============================================"
echo "  PASS 2: vla-harness batch dump"
echo "============================================"
bash /scratch/wl2707/research/robotics/lerobot/scripts/eval/_dump_vla_harness_batch.sh || \
  echo "[note] vla-harness pass exited non-zero (expected)"

echo
echo "[summary] dumps:"
ls -lh /scratch/wl2707/research/robotics/lerobot/outputs/analysis/pi0_batch_dump/ 2>/dev/null
