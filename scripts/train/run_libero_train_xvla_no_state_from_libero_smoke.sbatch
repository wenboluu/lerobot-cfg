#!/bin/bash
#SBATCH --job-name=xvla-no-state-smoke
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200|l40s"
#SBATCH --mem=64G

# Smoke for xvla NO-STATE (200 steps). Local ckpt has use_proprio=false
# baked into config.json; modeling_xvla.py from_pretrained patch overlays
# this onto the model's saved architecture. batch=8 (smolvla/L40S OOM at 16).

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="xvla_libero_no_state_smoke"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=xvla \
  --policy.pretrained_path=/scratch/wl2707/research/robotics/lerobot/outputs/eval_ckpts/xvla_libero_no_state \
  --policy.push_to_hub=false \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --optimizer.lr=2.5e-5 \
  --steps=200 \
  --batch_size=8 \
  --num_workers=8 \
  --eval_freq=201 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=20 \
  --save_freq=200 \
  --eval_before_train=false
