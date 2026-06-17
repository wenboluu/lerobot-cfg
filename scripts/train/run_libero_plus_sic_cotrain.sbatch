#!/bin/bash
#SBATCH --job-name=pi05-libero-plus-sic-cotrain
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

# Variant B1 on Sylvest/libero_plus_lerobot: co-train 8 CFG branches + scale
# in chunk from lerobot/pi05_libero_finetuned, with all 7 perturbation axes
# (camera / lighting / textures / sensor noise / paraphrased instructions /
# robot init state / object layout) baked into the rendered observations.
#
# Eval is DISABLED during training — the PR that adds libero-plus simulator
# integration (huggingface/lerobot#3313) is not on this branch, and we only
# care about whether scale head learns observation-dependent modulation on
# perturbed inputs. Eval can be done post-hoc on the final ckpt.
#
# The dataset has been pre-converted from v2.1 to v3.0 locally at
# /scratch/wl2707/datasets/libero_plus. See scripts/analysis/_convert_libero_plus.sh
# for that pipeline (idempotent, skips if already converted).
#
# Override at submit time:
#   sbatch --export=ALL,PER_BRANCH_W=1.0 scripts/train/run_libero_plus_sic_cotrain.sbatch

PER_BRANCH_W=${PER_BRANCH_W:-1.0}

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_plus_sic_cotrain"
RUN_ID="$(date +%Y-%m-%d_%H%M)_${JOB_NAME}"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

echo "Dataset: Sylvest/libero_plus_lerobot  (from HF_LEROBOT_HOME cache)"
echo "per_branch_loss_weight=${PER_BRANCH_W}"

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
  --policy.scale_in_chunk_enabled=true \
  --policy.scale_in_chunk_per_branch_loss_weight=${PER_BRANCH_W} \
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
