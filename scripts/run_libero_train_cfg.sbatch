#!/bin/bash
#SBATCH --job-name=pi05-libero-cfg
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G

# Train PI0.5 on LIBERO with classifier-free guidance (CFG):
# - cfg_enabled: joint cond+uncond prediction every step (attention-mask based)
# - cfg_enabled_inference: use CFG at eval (v = uncond + scale * (cond - uncond))
# - cfg_guidance_scale: inference guidance strength (default 2.0)

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_4way_cfg"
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
  --policy.cfg_enabled=true \
  --policy.cfg_enabled_inference=true \
  --policy.cfg_guidance_scale_vision=1.0 \
  --policy.cfg_guidance_scale_prompt=1.0 \
  --policy.cfg_guidance_scale_interaction=1.0 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=100000 \
  --batch_size=16 \
  --num_workers=8 \
  --eval_freq=10000 \
  --eval.batch_size=5 \
  --eval.n_episodes=10 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=100000 \
  --eval_before_train=true