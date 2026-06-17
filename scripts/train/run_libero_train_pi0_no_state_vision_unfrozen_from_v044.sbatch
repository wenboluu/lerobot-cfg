#!/bin/bash
#SBATCH --job-name=pi0-libero-no-state-vision-unfrozen
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G

# Pi0 no-state, VISION UNFROZEN continue-FT from lerobot/pi0_libero_finetuned_v044.
# Difference vs run_libero_train_pi0_no_state_from_v044.sbatch:
#   - freeze_vision_encoder=false + train_expert_only=false → full VLA unfreeze
#     (~3.5B trainable params vs ~300M expert-only)
#   - gradient_checkpointing=false (smoke v5: 0.275 s/step, 96% GPU util,
#     44 GB / 80 GB VRAM — fits, ~36% faster than grad-ckpt on)
#   - batch=8 (saturates the H100; smoke confirmed), num_workers=8
#   - no --env.type (training needs no sim env; saves ~5 GB RAM at init)
#   - 30k steps ("slightly more" than the 20k frozen-vision baseline)
# Model-side state-ablation lives in
#   lerobot-no-state/src/lerobot/policies/pi0/modeling_pi0.py
# (PI0Pytorch.embed_suffix has the state-token block commented out).

source ~/.bashrc
mamba activate lerobot

export LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
cd "$LEROBOT_NOSTATE_ROOT"

JOB_NAME="pi0_libero_no_state_vision_unfrozen_from_v044"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi0 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi0_libero_finetuned_v044 \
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
