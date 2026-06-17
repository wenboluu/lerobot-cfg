#!/bin/bash
# 20-step smoke of Phase-1 cotrain on the pre-built [spatial, object] subset.
# Purpose: confirm memory-mapped Dataset.from_parquet path works on GPU node
# and doesn't OOM (the previous --dataset.episodes=[886] path did).

set -exo pipefail
source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

SUBSET_ROOT=/scratch/wl2707/.cache/huggingface/lerobot/HuggingFaceVLA/libero-spatial-object
RUN_ID="smoke_phase1_subset_$(date +%H%M%S)"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=smoke_phase1_subset \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero-spatial-object \
  --dataset.root=${SUBSET_ROOT} \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.scale_in_chunk_enabled=true \
  --policy.scale_in_chunk_per_branch_loss_weight=1.0 \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=20 \
  --batch_size=8 \
  --num_workers=4 \
  --wandb.enable=false \
  --log_freq=5 \
  --save_freq=1000000

echo "SMOKE OK"
