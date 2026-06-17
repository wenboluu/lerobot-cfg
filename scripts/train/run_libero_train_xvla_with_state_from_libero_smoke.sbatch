#!/bin/bash
#SBATCH --job-name=xvla-with-state-smoke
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

# Smoke for xvla WITH-STATE (200 steps) using Workaround A:
# minimal --policy.* overrides so draccus does not reconstruct XVLAConfig
# and drop the nested florence_config (vision_config/text_config) loaded
# from the ckpt. Optimizer / batch / data live at top level.
#
# If THIS fails with `vision_config is required`, fall through to
# Workaround B (clone ckpt locally, patch config.json).

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="xvla_libero_with_state_smoke"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

# Workaround B: point at a LOCAL ckpt where config.json already has
# use_proprio=true and the full florence_config (vision_config + text_config)
# baked in.  Do NOT pass --policy.use_proprio — let it load from config.json
# so draccus does not reconstruct XVLAConfig and drop florence_config.
lerobot-train \
  --policy.type=xvla \
  --policy.pretrained_path=/scratch/wl2707/research/robotics/lerobot/outputs/eval_ckpts/xvla_libero_with_state \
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
