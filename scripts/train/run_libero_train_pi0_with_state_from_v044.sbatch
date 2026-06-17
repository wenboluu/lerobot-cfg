#!/bin/bash
#SBATCH --job-name=pi0-libero-with-state-from-v044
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

# Control run for the state-ablation experiment.  Continue-finetune Pi0 from
# `lerobot/pi0_libero_finetuned_v044` with state-token INTACT, using the same
# 20k-step / batch=16 / lr=2.5e-5 / freeze_vision_encoder + train_expert_only
# recipe as run_libero_train_pi0_no_state_from_v044.sbatch.
#
# The only difference vs the no-state run is that we DO NOT set PYTHONPATH
# to lerobot-no-state — we use the conda-env-installed lerobot (= main
# `lerobot` worktree, modeling_pi0.py with state token intact).

source ~/.bashrc
mamba activate lerobot

# Use the main lerobot worktree (state intact in modeling_pi0.py).
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi0_libero_with_state_from_v044"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi0 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi0_libero_finetuned_v044 \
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
# In-process LIBERO eval SIGABRTs on this conda env (see history) — skip
# in-loop eval, evaluate the saved checkpoint afterward via vla-eval harness.
