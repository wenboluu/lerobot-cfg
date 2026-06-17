#!/bin/bash
#SBATCH --job-name=pi05-sic-phase1-cotrain
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=20:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G

# Scale-as-adapter study — Phase 1: cotrain 8 branches + scale_in_chunk from the
# official libero finetune on a 2-suite subset (spatial + object). Phase 2 will
# freeze these 8 branches and train only the 3 scale query tokens on a
# different suite pair (object + goal) to test whether scale-tokens can serve
# as a cheap post-hoc adaptation layer for transferring to new suites.

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_sic_phase1_spatial_object"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

SUBSET_ROOT=/scratch/wl2707/.cache/huggingface/lerobot/HuggingFaceVLA/libero-spatial-object
echo "Phase-1 training: pre-built subset at ${SUBSET_ROOT}"
echo "  (memory-mapped via --dataset.root, no episodes filter → avoids pyarrow to_table OOM)"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero-spatial-object \
  --dataset.root=${SUBSET_ROOT} \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.scale_in_chunk_enabled=true \
  --policy.scale_in_chunk_per_branch_loss_weight=1.0 \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=20000 \
  --batch_size=16 \
  --num_workers=8 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=10000
