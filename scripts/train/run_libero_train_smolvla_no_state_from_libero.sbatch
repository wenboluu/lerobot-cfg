#!/bin/bash
#SBATCH --job-name=smolvla-libero-no-state-from-libero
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

# smolvla state-ablation: continue-finetune from `lerobot/smolvla_libero`
# with the continuous proprio-state embedding DROPPED from the VLM prefix.
# Apples-to-apples comparison vs the public smolvla_libero (which appends
# state_proj(state) to the prefix), using the same data + recipe.
#
# State-ablation patch lives in
#   lerobot-no-state-smolvla/src/lerobot/policies/smolvla/modeling_smolvla.py
# (line 686 skips `embs.append(state_emb)` + matching attn-mask entries).

source ~/.bashrc
mamba activate lerobot

# Use the smolvla-no-state worktree's src, not the conda-env-installed lerobot.
export LEROBOT_NOSTATE_SMOLVLA_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state-smolvla
export PYTHONPATH="${LEROBOT_NOSTATE_SMOLVLA_ROOT}/src:${PYTHONPATH:-}"
cd "$LEROBOT_NOSTATE_SMOLVLA_ROOT"

JOB_NAME="smolvla_libero_no_state_from_libero"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=smolvla \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/smolvla_libero \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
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
# In-process LIBERO eval SIGABRTs on this conda env — skip in-loop eval and
# evaluate the saved checkpoint afterward via the vla-eval harness.
