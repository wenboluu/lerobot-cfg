#!/usr/bin/env bash

cd /scratch/wl2707/research/robotics/lerobot

eval "$(/scratch/wl2707/miniforge3/bin/mamba shell hook --shell bash)"
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=false

lerobot-eval \
  --env.max_parallel_tasks=1 \
  --env.task=libero_10 \
  --env.type=libero \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --output_dir=./outputs/eval \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.path=lerobot/pi05_libero_finetuned
