#!/bin/bash
#SBATCH --job-name=probe-noise-diversity
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=1:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=64G

# Offline noise-seed diversity probe: pi05_base on droid_100 obs.
# Tests whether pi05_base produces multimodal action distributions across
# noise seeds (vs the unimodal collapse seen on libero-fine-tuned).
#
# Override at submit time:
#   N_OBS=64 N_SEEDS=16 sbatch scripts/analysis/run_probe_noise_seed_diversity.sbatch

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export TOKENIZERS_PARALLELISM=true
# bashrc sets HF_HOME=/scratch/wl2707/.huggingface but the real cache (with
# paligemma + pi05_libero + pi05_base) lives at /scratch/wl2707/.cache/huggingface.
# Override explicitly.
export HF_HOME=/scratch/wl2707/.cache/huggingface

: "${N_OBS:=64}"
: "${N_SEEDS:=1}"
: "${OBS_BATCH:=4}"
: "${OUTPUT:=outputs/analysis/x0_evolution/pi05_base_droid.npz}"

python scripts/analysis/probe_noise_seed_diversity.py \
  --checkpoint lerobot/pi05_base \
  --dataset lerobot/droid_100 \
  --n_obs ${N_OBS} \
  --n_seeds ${N_SEEDS} \
  --obs_batch ${OBS_BATCH} \
  --num_inference_steps 10 \
  --seed 0 \
  --output ${OUTPUT}
