#!/bin/bash
#SBATCH --job-name=xvla-libero-with-state-from-libero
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

# Control run for the xvla state-ablation experiment.  Continue-finetune xvla
# from `lerobot/xvla-libero` with the proprioceptive-state projection ENABLED
# (use_proprio=true), using the same 20k-step / batch=16 / lr=2.5e-5 /
# bfloat16 recipe as the matching no-state run.
#
# xvla state injection is a continuous projection at the action head; the
# ablation is handled purely by the --policy.use_proprio flag, so no worktree
# patch is needed (use the main lerobot worktree).
#
# Per user instruction, leave xvla freeze flags at their config defaults
# (freeze_vision_encoder=False, freeze_language_encoder=False,
#  train_policy_transformer=True, train_soft_prompts=True).

source ~/.bashrc
mamba activate lerobot

cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="xvla_libero_with_state_from_libero"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

# Workaround for xvla draccus/from_pretrained quirk: point at a LOCAL ckpt
# where config.json has use_proprio=true AND the full florence_config baked
# in. modeling_xvla.py from_pretrained was patched to layer the CLI config's
# (use_proprio, input_features, output_features) onto the ckpt's saved
# config (so the architecture matches and only the ablation knob changes).
# Pass MINIMAL --policy.* flags to avoid CLI-driven draccus reconstruction.
lerobot-train \
  --policy.type=xvla \
  --policy.pretrained_path=/scratch/wl2707/research/robotics/lerobot/outputs/eval_ckpts/xvla_libero_with_state \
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
