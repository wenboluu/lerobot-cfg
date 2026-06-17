#!/bin/bash
#SBATCH --job-name=xvla-libero-no-state-from-libero
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=3:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200|l40s"
#SBATCH --mem=64G

# xvla state-ablation: continue-finetune from `lerobot/xvla-libero` with the
# proprioceptive-state projection DISABLED (use_proprio=false).  Apples-to-
# apples comparison vs the with-state run, using the same data + recipe.
#
# xvla supports the no-state path natively via the use_proprio flag, so no
# worktree patch is needed (use the main lerobot worktree).
#
# Per user instruction, leave xvla freeze flags at their config defaults
# (freeze_vision_encoder=False, freeze_language_encoder=False,
#  train_policy_transformer=True, train_soft_prompts=True).

source ~/.bashrc
mamba activate lerobot

cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="xvla_libero_no_state_from_libero"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

# Workaround for xvla draccus/from_pretrained quirk: local ckpt with
# use_proprio=false + full florence_config baked into config.json.
# modeling_xvla.py was patched to layer the CLI config onto the ckpt
# config so the architecture matches.
lerobot-train \
  --policy.type=xvla \
  --policy.pretrained_path=/scratch/wl2707/research/robotics/lerobot/outputs/eval_ckpts/xvla_libero_no_state \
  --policy.push_to_hub=false \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --optimizer.lr=2.5e-5 \
  --steps=20000 \
  --batch_size=8 \
  --num_workers=8 \
  --eval_freq=20001 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=5000 \
  --eval_before_train=false
# In-process LIBERO eval SIGABRTs on this conda env — skip in-loop eval and
# evaluate the saved checkpoint afterward via the vla-eval harness.
