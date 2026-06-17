#!/bin/bash
# Smoke test for run_libero_plus_shapley_head.sbatch — run this directly on a
# GPU node (via ssh after `sbatch --wrap 'sleep infinity'`). Uses tiny episode
# subset and few steps to verify config parsing, checkpoint load, dataloader,
# and one gradient update. DO NOT use for real training — eval off, no wandb.

set -e
source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

# Tiny subset: 5 eps/task × 40 tasks = 200 eps
EPISODES=$(python scripts/analysis/libero_plus_episodes.py 5)
echo "Smoke episodes: $(echo ${EPISODES} | python -c 'import ast,sys; e=ast.literal_eval(sys.stdin.read()); print(f"{len(e)} eps")')"

RUN_ID="smoke_libero_plus_$(date +%H%M%S)"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=smoke_libero_plus \
  --policy.pretrained_path=outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=Sylvest/libero_plus_lerobot \
  --dataset.revision=main \
  --dataset.episodes="${EPISODES}" \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.cfg_scale_head_enabled=true \
  --policy.train_scale_head_only=true \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=30 \
  --batch_size=16 \
  --num_workers=4 \
  --wandb.enable=false \
  --log_freq=5 \
  --save_freq=1000000

echo "SMOKE OK"
