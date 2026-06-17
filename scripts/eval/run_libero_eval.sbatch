#!/bin/bash
#SBATCH --job-name=pi05-libero-eval
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_63_general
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

JOB_NAME="pi05-libero-eval"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
DIR1="./outputs/eval/${RUN_ID}/spatial_object"
DIR2="./outputs/eval/${RUN_ID}/10_goal"

WO_CFG_PATH="outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model"

lerobot-eval \
  --env.task=libero_spatial,libero_object \
  --env.type=libero \
  --eval.batch_size=2 \
  --eval.n_episodes=10 \
  --output_dir=${DIR1} \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.device=cuda \
  --policy.path=${WO_CFG_PATH}

lerobot-eval \
  --env.task=libero_10,libero_goal \
  --env.type=libero \
  --eval.batch_size=2 \
  --eval.n_episodes=10 \
  --output_dir=${DIR2} \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.device=cuda \
  --policy.path=${WO_CFG_PATH}


python scripts/analysis/summarize_libero_eval.py \
  --title "${JOB_NAME}" \
  --eval_dir ${DIR1} \
  --eval_dir ${DIR2} \
  --output ./outputs/eval/${RUN_ID}/eval_summary.txt
