#!/bin/bash
#SBATCH --job-name=smolvla-with-state-smoke
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200|l40s"
#SBATCH --mem=64G

# Smoke test for smolvla with-state continue-FT (200 steps). Validates:
#   - num2words install reaches the policy
#   - config parse succeeds with the trimmed CLI args (no compile_model/
#     gradient_checkpointing/dtype which smolvla doesn't accept)
#   - first forward + backward + optim step works
#   - checkpoint save at step 200 exercises the postprocessor save path
# Promotes to the real 20k run iff: reaches step 200, writes a ckpt,
# loss finite, grad norm < 100.

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="smolvla_libero_with_state_smoke"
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
  --steps=200 \
  --batch_size=16 \
  --num_workers=8 \
  --eval_freq=201 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=20 \
  --save_freq=200 \
  --eval_before_train=false
