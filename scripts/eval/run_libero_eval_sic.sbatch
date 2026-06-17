#!/bin/bash
#SBATCH --job-name=pi05-libero-sic-eval
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --cpus-per-task=10
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G

# Evaluate a scale-in-chunk (variant B1 co-trained) PI0.5 checkpoint on all
# four Libero suites, matching the env/eval params of run_libero_eval_cfg.sbatch
# exactly: n_action_steps=10, eval.batch_size=2, eval.n_episodes=10,
# MUJOCO_GL=egl.
#
# The learned scale head provides (s_state, s_vision, s_prompt) dynamically;
# the fixed cfg_guidance_scale_* args are therefore ignored at runtime but we
# still pass cfg_enabled_inference=true to route through the CFG path.
#
# Usage:
#   sbatch --export=ALL,STEP=010000 scripts/eval/run_libero_eval_sic.sbatch
#   sbatch --export=ALL,STEP=020000 scripts/eval/run_libero_eval_sic.sbatch

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

STEP=${STEP:-020000}
RUN_DIR=${RUN_DIR:-outputs/train/2026-04-22_2140_pi05_libero_all_sic_cotrain}
CKPT_PATH="${RUN_DIR}/checkpoints/${STEP}/pretrained_model"

JOB_NAME="pi05-libero-sic-eval_step${STEP}"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
DIR1="./outputs/eval/${RUN_ID}/spatial_object"
DIR2="./outputs/eval/${RUN_ID}/10_goal"

echo "Checkpoint: ${CKPT_PATH}"

lerobot-eval \
  --env.task=libero_spatial,libero_object \
  --env.type=libero \
  --eval.batch_size=2 \
  --eval.n_episodes=10 \
  --output_dir=${DIR1} \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.path=${CKPT_PATH}

lerobot-eval \
  --env.task=libero_10,libero_goal \
  --env.type=libero \
  --eval.batch_size=2 \
  --eval.n_episodes=10 \
  --output_dir=${DIR2} \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.path=${CKPT_PATH}

python scripts/analysis/summarize_libero_eval.py \
  --title "${JOB_NAME}" \
  --eval_dir ${DIR1} \
  --eval_dir ${DIR2} \
  --output ./outputs/eval/${RUN_ID}/eval_summary.txt
