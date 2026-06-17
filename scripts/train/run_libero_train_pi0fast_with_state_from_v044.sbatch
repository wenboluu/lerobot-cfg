#!/bin/bash
#SBATCH --job-name=pi0fast-libero-with-state-from-v044
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=7:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200|l40s"
#SBATCH --mem=64G

# Control run for the pi0_fast state-ablation experiment.  Continue-finetune
# pi0_fast from `lerobot/pi0fast-libero-v044` with the state-token text INTACT
# in the prompt (", State: <ints>"), using the same 20k-step / batch=16 /
# lr=2.5e-5 / bfloat16 recipe as the matching no-state run.
#
# pi0_fast does NOT expose freeze_vision_encoder / train_expert_only flags in
# its config — defaults are used.
#
# Use the main lerobot worktree (state intact in processor_pi0_fast.py).

source ~/.bashrc
mamba activate lerobot

cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi0fast_libero_with_state_from_v044"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi0_fast \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi0fast-libero-v044 \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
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
