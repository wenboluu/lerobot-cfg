#!/bin/bash
#SBATCH --job-name=pi05-sic-phase2-scalefine
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=80G

# Scale-as-adapter study — Phase 2: start from the Phase-1 checkpoint (cotrained
# 8 branches on [spatial, object]), freeze the backbone + 8 branches, and train
# ONLY the 3 scale query tokens on [object, goal] for 5k steps. Goal here is
# adaptation to libero_goal using just ~6K params.
#
# Override the PHASE1_CKPT env var if you want to point at a different Phase-1
# run (default: the scripts' expected output path).

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

PHASE1_CKPT="${PHASE1_CKPT:?set PHASE1_CKPT to the Phase-1 ckpt dir (pretrained_model path)}"

JOB_NAME="pi05_sic_phase2_object_goal"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

EPISODES=$(python scripts/analysis/libero_suite_episodes.py object goal)
echo "Phase-2 scale-only finetune: libero_object + libero_goal"
echo "Starting from Phase-1 ckpt: ${PHASE1_CKPT}"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=${PHASE1_CKPT} \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --dataset.episodes="${EPISODES}" \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.scale_in_chunk_enabled=true \
  --policy.scale_in_chunk_per_branch_loss_weight=0.0 \
  --policy.train_scale_head_only=true \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=5000 \
  --batch_size=16 \
  --num_workers=8 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=2500
