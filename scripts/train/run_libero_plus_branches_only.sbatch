#!/bin/bash
#SBATCH --job-name=pi05-libero-plus-branches-only
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=5:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G

# Variant A on Sylvest/libero_plus_lerobot: co-train the 8 CFG branches ONLY
# from lerobot/pi05_libero_finetuned. NO scale_in_chunk head; loss is the
# per-branch flow-matching MSE averaged over 8 branches (no composition loss).
#
# Pairs with run_libero_plus_sic_cotrain.sbatch (Variant B). Identical
# pretrained_path, dataset, lr, batch, steps, freeze settings, save_freq —
# the only change is scale_in_chunk_enabled=false.
#
# Purpose: clean ablation for "what does the scale_in_chunk head add?" given
# identical base + branch training on libero-plus's perturbation-rich data.

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_plus_branches_only"
RUN_ID="$(date +%Y-%m-%d_%H%M)_${JOB_NAME}"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

echo "Dataset: Sylvest/libero_plus_lerobot  (from HF_LEROBOT_HOME cache)"
echo "Run: ${RUN_ID}"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=Sylvest/libero_plus_lerobot \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.scale_in_chunk_enabled=false \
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
