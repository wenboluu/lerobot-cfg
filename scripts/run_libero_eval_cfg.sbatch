#!/bin/bash
#SBATCH --job-name=pi05-libero-cfg-eval
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --cpus-per-task=10
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

CFG_scale=${1:-1.0}
JOB_NAME="pi05-libero-cfg${CFG_scale}"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
DIR1="./outputs/eval/${RUN_ID}/spatial_object"
DIR2="./outputs/eval/${RUN_ID}/10_goal"
# DIR3="./outputs/eval/${RUN_ID}/libero90"

# 4-way CFG model (vision / prompt / interaction scales)
W_CFG_PATH="/scratch/wl2707/research/robotics/lerobot/outputs/train/pi05_libero_4way_cfg_2026-02-26_0141/checkpoints/last/pretrained_model"

lerobot-eval \
  --env.task=libero_spatial,libero_object \
  --env.type=libero \
  --eval.batch_size=2 \
  --eval.n_episodes=10 \
  --output_dir=${DIR1} \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.cfg_enabled_inference=true \
  --policy.cfg_guidance_scale_vision=${CFG_scale} \
  --policy.cfg_guidance_scale_prompt=${CFG_scale} \
  --policy.cfg_guidance_scale_interaction=2.0 \
  --policy.device=cuda \
  --policy.path=${W_CFG_PATH}

lerobot-eval \
  --env.task=libero_10,libero_goal \
  --env.type=libero \
  --eval.batch_size=2 \
  --eval.n_episodes=10 \
  --output_dir=${DIR2} \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.cfg_enabled_inference=true \
  --policy.cfg_guidance_scale_vision=${CFG_scale} \
  --policy.cfg_guidance_scale_prompt=${CFG_scale} \
  --policy.cfg_guidance_scale_interaction=2.0 \
  --policy.device=cuda \
  --policy.path=${W_CFG_PATH}

# lerobot-eval \
#   --env.task=libero_90 \
#   --env.type=libero \
#   --eval.batch_size=1 \
#   --eval.n_episodes=10 \
#   --output_dir=${DIR3} \
#   --policy.compile_model=false \
#   --policy.n_action_steps=10 \
#   --policy.cfg_enabled_inference=true \
#   --policy.cfg_guidance_scale_vision=${CFG_scale} \
#   --policy.cfg_guidance_scale_prompt=${CFG_scale} \
#   --policy.cfg_guidance_scale_interaction=${CFG_scale} \
#   --policy.device=cuda \
#   --policy.path=${W_CFG_PATH}
  
python scripts/summarize_libero_eval.py \
  --title "${JOB_NAME}" \
  --eval_dir ${DIR1} \
  --eval_dir ${DIR2} \
  --output ./outputs/eval/${RUN_ID}/eval_summary.txt
