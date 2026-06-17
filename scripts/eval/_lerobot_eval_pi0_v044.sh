#!/usr/bin/env bash
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

OUT=/scratch/wl2707/research/robotics/lerobot/outputs/eval/pi0_v044_lerobot_eval
rm -rf "$OUT"; mkdir -p "$OUT"

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] running lerobot-eval — pi0 v044 — libero_spatial — 10 ep"

lerobot-eval \
  --policy.path=lerobot/pi0_libero_finetuned_v044 \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.n_episodes=10 \
  --eval.batch_size=1 \
  --output_dir="$OUT" 2>&1 | tee "$OUT/run.log"

echo
echo "[info] tally"
ls "$OUT"
