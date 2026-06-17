#!/bin/bash
#SBATCH --job-name=pi0-libero-no-state
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=3:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G

# Train Pi0 on LIBERO with proprioceptive-state conditioning REMOVED.
# Counterpart to scripts/train/run_libero_train.sbatch (which trains Pi0.5).
# The only model-side change lives in the `lerobot-no-state` worktree's
# src/lerobot/policies/pi0/modeling_pi0.py (PI0FlowMatching.embed_suffix has
# the state-token block commented out).  We point PYTHONPATH at that worktree
# so `lerobot-train` picks up the edited file rather than the conda env's
# installed lerobot package.

source ~/.bashrc
mamba activate lerobot

# Use the pi0-no-state worktree's src, not the conda-env-installed lerobot.
export LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
cd "$LEROBOT_NOSTATE_ROOT"

JOB_NAME="pi0_libero_no_state"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi0 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi0_base \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=20000 \
  --batch_size=16 \
  --num_workers=8 \
  --eval_freq=20001 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=5000 \
  --eval_before_train=false
# NOTE: In-process LIBERO eval (env.reset/step + CUDA in same process) SIGABRTs
# on this conda env — see smoke job 9123075.  We skip in-loop eval entirely
# (eval_freq > steps, eval_before_train=false) and evaluate the saved
# checkpoint afterward using the vla-eval harness (Apptainer-isolated env).
