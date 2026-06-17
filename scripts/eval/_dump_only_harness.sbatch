#!/bin/bash
#SBATCH --job-name=pi0-dump-harness
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200"
#SBATCH --mem=64G
set -eo pipefail
echo "[info] node=$(hostname)"
bash /scratch/wl2707/research/robotics/lerobot/scripts/eval/_dump_vla_harness_batch.sh \
  || echo "[note] expected: server killed after dump"
echo
echo "[summary]"
ls -lh /scratch/wl2707/research/robotics/lerobot/outputs/analysis/pi0_batch_dump/
