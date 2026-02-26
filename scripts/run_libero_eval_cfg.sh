#!/usr/bin/env bash
# Eval a PI0.5 checkpoint trained with CFG, using classifier-free guidance at inference.
# Set POLICY_PATH to your CFG checkpoint (e.g. from run_libero_train_cfg.sbatch).
#
# Example:
#   ./scripts/run_libero_eval_cfg.sh
#   POLICY_PATH=outputs/train/pi05_libero_cfg_2026-02-22_1952/checkpoints/050000/pretrained_model ./scripts/run_libero_eval_cfg.sh

cd /scratch/wl2707/research/robotics/lerobot

eval "$(/scratch/wl2707/miniforge3/bin/mamba shell hook --shell bash)"
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=false

# CFG checkpoint: local path or hub (e.g. lerobot/pi05_libero_cfg)
POLICY_PATH="${POLICY_PATH:-outputs/train/pi05_libero_cfg_2026-02-22_1952/checkpoints/050000/pretrained_model}"

lerobot-eval \
  --env.max_parallel_tasks=1 \
  --env.task=libero_spatial \
  --env.type=libero \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --output_dir=./outputs/eval_cfg \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.path="${POLICY_PATH}" \
  --policy.cfg_enabled_inference=true \
  --policy.cfg_guidance_scale=2.0
