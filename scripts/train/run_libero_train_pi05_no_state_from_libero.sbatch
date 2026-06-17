#!/bin/bash
#SBATCH --job-name=pi05-libero-no-state-from-libero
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

# Pi0.5 state-ablation: continue-finetune from `lerobot/pi05_libero_finetuned`
# (already libero-finetuned Pi0.5) with the state-token text DROPPED from the
# prompt.  Apples-to-apples comparison vs the public `lerobot/pi05_libero_finetuned`
# (which keeps state in the prompt), using the same data + recipe.
#
# Recipe mirrors run_libero_train_pi0_no_state_from_v044.sbatch
#   (20k steps, lr=2.5e-5, batch=16, freeze_vision_encoder=true,
#   train_expert_only=true, bfloat16).
#
# State-ablation patch lives in
#   lerobot-no-state-pi05/src/lerobot/policies/pi05/processor_pi05.py
# (Pi05PrepareStateTokenizerProcessorStep emits
#   "Task: {task};\nAction: "  instead of
#   "Task: {task}, State: {state_str};\nAction: ")

source ~/.bashrc
mamba activate lerobot

# Use the pi05-no-state worktree's src, not the conda-env-installed lerobot.
export LEROBOT_NOSTATE_PI05_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state-pi05
export PYTHONPATH="${LEROBOT_NOSTATE_PI05_ROOT}/src:${PYTHONPATH:-}"
cd "$LEROBOT_NOSTATE_PI05_ROOT"

JOB_NAME="pi05_libero_no_state_from_libero"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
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
# NOTE: In-process LIBERO eval SIGABRTs on this conda env — skip in-loop eval
# (eval_freq > steps, eval_before_train=false) and evaluate the saved
# checkpoint afterward via the vla-eval harness (Apptainer-isolated env).
