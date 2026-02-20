#!/bin/bash
#SBATCH --job-name=pi05-libero-cfg
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=32G

# Train PI0.5 on LIBERO with classifier-free guidance (CFG):
# - cfg_enabled: joint cond+uncond prediction every step (attention-mask based)
# - cfg_enabled_inference: use CFG at eval (v = uncond + scale * (cond - uncond))
# - cfg_guidance_scale: inference guidance strength (default 1.5)

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=pi05_libero_cfg \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir=./outputs/train/pi05_libero_cfg \
  --job_name=pi05_libero_cfg \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.cfg_enabled_inference=true \
  --policy.cfg_guidance_scale=1.5 \
  --steps=100000 \
  --batch_size=16 \
  --eval_freq=2000 \
  --eval.batch_size=5 \
  --eval.n_episodes=5 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --wandb.enable=true
