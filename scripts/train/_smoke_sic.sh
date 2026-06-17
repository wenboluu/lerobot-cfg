#!/bin/bash
# Smoke test variant A: 20 steps of scale-in-chunk retrofit training.
# Verifies forward/backward through the new scale tokens + mask extension.

set -exo pipefail
source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

EPISODES=$(python scripts/analysis/libero_suite_episodes.py spatial)
RUN_ID="smoke_sic_$(date +%H%M%S)"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=smoke_sic \
  --policy.pretrained_path=outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model \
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
  --steps=20 \
  --batch_size=8 \
  --num_workers=4 \
  --wandb.enable=false \
  --log_freq=5 \
  --save_freq=1000000

echo "SMOKE OK"
