#!/bin/bash
#SBATCH --job-name=pi05-libero-plus-sic-cotrain-resume
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=3:30:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G

# Resume pi05_libero_plus_sic_cotrain from its 10k checkpoint to finish
# the remaining 10k steps (target=20000). The original run (job 7084729)
# died from walltime at step ~19.8k, before the 20k save fired, so the
# most-recent checkpoint is at step 10000.

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

RUN_DIR="outputs/train/2026-04-25_0414_pi05_libero_plus_sic_cotrain"
CONFIG_PATH="${RUN_DIR}/checkpoints/last/pretrained_model/train_config.json"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

echo "Resuming from: ${CONFIG_PATH}"

lerobot-train \
  --config_path=${CONFIG_PATH} \
  --resume=true
