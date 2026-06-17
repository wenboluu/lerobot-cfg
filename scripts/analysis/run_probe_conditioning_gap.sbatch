#!/bin/bash
#SBATCH --job-name=probe-cond-gap
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=0:45:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=48G

# Conditioning-gap probe on the base 8-way CFG checkpoint.
# Runs offline (frozen ckpt, no training) and writes per-(obs, τ, branch) MSE.

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export HF_HOME=/scratch/wl2707/.cache/huggingface
export TOKENIZERS_PARALLELISM=true
export MUJOCO_GL=egl

python scripts/analysis/probe_conditioning_gap.py \
  --n_obs 1024 \
  --n_tau 100 \
  --obs_batch 16 \
  --tau_batch 1 \
  --seed 0 \
  --output outputs/analysis/cond_gap/cond_gap_8way_libero.npz
