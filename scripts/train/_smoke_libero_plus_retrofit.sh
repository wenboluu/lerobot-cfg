#!/bin/bash
# Full-config 20-step smoke of libero-plus retrofit before submitting the
# real 5000-step job. Verifies: quantile stats are read, dataloader streams,
# scale_in_chunk freeze works, forward/backward/ckpt save all run.
set -exo pipefail
source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

COTRAIN_CKPT="outputs/train/2026-04-22_2140_pi05_libero_all_sic_cotrain/checkpoints/020000/pretrained_model"
RUN_ID="smoke_libero_plus_retrofit_$(date +%H%M%S)"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=smoke_libero_plus_retrofit \
  --policy.pretrained_path=${COTRAIN_CKPT} \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=Sylvest/libero_plus_lerobot \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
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
