#!/bin/bash
source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=test0 \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/test0 \
  --job_name=test0 \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --steps=100000 \
  --batch_size=32 \
  --eval_freq=200 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --policy.device=cuda \
  --wandb.enable=true \
  --log_freq=100

