#!/bin/bash
#SBATCH --job-name=probe-x0-libero-baseline
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=0:30:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=64G

# Apples-to-apples baseline for the x0-evolution probe:
# pi05_libero_finetuned on libero observations, same probe code path
# (probe_noise_seed_diversity.py with K=1 seed). Output MSE per element so
# we can compare directly with /scratch/wl2707/noise_diversity_pi05_base_droid.npz.

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export TOKENIZERS_PARALLELISM=true
export HF_HOME=/scratch/wl2707/.cache/huggingface

python scripts/analysis/probe_noise_seed_diversity.py \
  --checkpoint lerobot/pi05_libero_finetuned \
  --dataset HuggingFaceVLA/libero \
  --remap_keys none \
  --n_obs 64 \
  --n_seeds 1 \
  --obs_batch 4 \
  --num_inference_steps 10 \
  --seed 0 \
  --output outputs/analysis/x0_evolution/pi05_libero_libero.npz
