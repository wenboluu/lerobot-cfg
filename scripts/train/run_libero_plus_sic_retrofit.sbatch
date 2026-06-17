#!/bin/bash
#SBATCH --job-name=pi05-libero-plus-sic-retrofit
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=80G

# Retrofit the scale-in-chunk head on LIBERO-plus starting from our
# libero-cotrained checkpoint. 8 CFG branches are FROZEN (they already learned
# their per-modality velocity structure on libero); only the 6K-param scale
# head retrains on perturbed observations.
#
# Purpose: test the "cheap OOD adaptation" hypothesis — if we ship cotrain 20k
# and face distribution shift (libero-plus's 7 perturbation axes), can a tiny
# head refit recover the lost success rate? The later eval compares:
#   (a) cotrain 20k, scale=1.0 on libero-plus      [lower bound — no adaptation]
#   (b) cotrain 20k, learned head on libero-plus   [libero-trained scales, OOD transfer]
#   (c) this retrofit                              [scales refit on libero-plus]
#
# Eval disabled during training (libero-plus sim integration not on this branch).

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_plus_sic_retrofit"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

# Start from the clean 8-way CFG base (NO scale head weights yet — scale_in_chunk
# will be initialized from scratch by from_pretrained's missing-key handler).
COTRAIN_CKPT="outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model"
echo "Retrofit base: ${COTRAIN_CKPT}  (clean 8-way CFG ckpt, no scale head)"
echo "Dataset: Sylvest/libero_plus_lerobot  (from HF_LEROBOT_HOME cache, v3.0)"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=${COTRAIN_CKPT} \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=Sylvest/libero_plus_lerobot \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.scale_in_chunk_enabled=true \
  --policy.scale_in_chunk_per_branch_loss_weight=0.0 \
  --policy.train_scale_head_only=true \
  --policy.cfg_enabled_inference=true \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=10000 \
  --batch_size=16 \
  --num_workers=8 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=2500
