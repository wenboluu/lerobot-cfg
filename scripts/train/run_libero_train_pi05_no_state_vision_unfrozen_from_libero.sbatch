#!/bin/bash
#SBATCH --job-name=pi05-libero-no-state-vision-unfrozen
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G

# Pi0.5 no-state, VISION UNFROZEN continue-FT from lerobot/pi05_libero_finetuned.
# Mirrors the pi0 vision-unfrozen run (shared PaliGemma + Gemma-expert backbone,
# so the same memory/throughput config applies):
#   - freeze_vision_encoder=false + train_expert_only=false → full VLA unfreeze
#   - gradient_checkpointing=false (if pi05's extra text-state tokens push VRAM
#     past 80 GB this is the first knob to flip back on)
#   - batch=8, num_workers=8, no --env.type, 30k steps, lr=2.5e-5
# State-ablation patch lives in
#   lerobot-no-state-pi05/src/lerobot/policies/pi05/processor_pi05.py
# (prompt emits "Task: {task};\nAction: " — state text dropped).

source ~/.bashrc
mamba activate lerobot

export LEROBOT_NOSTATE_PI05_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state-pi05
export PYTHONPATH="${LEROBOT_NOSTATE_PI05_ROOT}/src:${PYTHONPATH:-}"
cd "$LEROBOT_NOSTATE_PI05_ROOT"

JOB_NAME="pi05_libero_no_state_vision_unfrozen_from_libero"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=30000 \
  --batch_size=8 \
  --num_workers=8 \
  --eval_freq=30001 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=5000 \
  --eval_before_train=false
# In-process LIBERO eval SIGABRTs on this conda env — skip in-loop eval and
# evaluate the saved checkpoint afterward via the vla-eval harness.
