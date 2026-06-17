#!/bin/bash
#SBATCH --job-name=pi0fast-libero-with-state-resume
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200|l40s"
#SBATCH --mem=64G

# Resume pi0_fast with-state continue-FT from step 15000 (the last saved
# ckpt before the 7h walltime hit). Trains the remaining 5000 steps.
# Walltime 4h: A100 ~1.4h, L40S ~2h, with buffer for queue/init.
set -eo pipefail

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

CKPT_DIR=outputs/train/pi0fast_libero_with_state_from_v044_2026-05-23_2311/checkpoints/last/pretrained_model
[[ -d "$CKPT_DIR" ]] || { echo "[fatal] $CKPT_DIR not found"; exit 1; }

lerobot-train \
  --config_path="$CKPT_DIR/train_config.json" \
  --resume=true
