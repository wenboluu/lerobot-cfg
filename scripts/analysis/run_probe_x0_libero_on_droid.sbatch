#!/bin/bash
#SBATCH --job-name=probe-x0-libero-on-droid
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=0:30:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=64G

# Cross-control: pi05_libero_finetuned probed on droid_100 obs.
# Same OOD shift as pi05_base/droid run, but with a fine-tuned model.
# Isolates whether single-step collapse follows the model (fine-tuning) or
# the data distribution (libero in-dist obs vs droid-like obs).

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export TOKENIZERS_PARALLELISM=true
export HF_HOME=/scratch/wl2707/.cache/huggingface

python scripts/analysis/probe_noise_seed_diversity.py \
  --checkpoint lerobot/pi05_libero_finetuned \
  --dataset lerobot/droid_100 \
  --remap_keys droid_to_pi05_libero \
  --n_obs 64 \
  --n_seeds 1 \
  --obs_batch 4 \
  --num_inference_steps 10 \
  --seed 0 \
  --output outputs/analysis/x0_evolution/pi05_libero_droid.npz
