#!/bin/bash
#SBATCH --job-name=pi05-libero-plus-shapley-head
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G

# Train the learned CFG scale head on top of the 8-way CFG checkpoint using
# the Sylvest/libero_plus_lerobot dataset. LIBERO-plus bakes 7 perturbation
# axes (camera, lighting, textures, robot init state, sensor noise, object
# layout, paraphrased instructions) directly into rendered observations,
# giving the head a training signal to differentiate modality reliability.
#
# Eval is DISABLED during training — we only care whether scale statistics
# diverge from the degenerate "three correlated outputs" pattern we saw on
# in-distribution libero suites. Eval will be run separately afterwards.
#
# Override sample budget at submit time:
#   sbatch --export=ALL,N_PER_TASK=200 scripts/train/run_libero_plus_shapley_head.sbatch

N_PER_TASK=${N_PER_TASK:-100}

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_plus_shapley_head"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

EPISODES=$(python scripts/analysis/libero_plus_episodes.py ${N_PER_TASK})
echo "Dataset: Sylvest/libero_plus_lerobot"
echo "Episodes: $(echo ${EPISODES} | python -c 'import ast,sys; e=ast.literal_eval(sys.stdin.read()); print(f"{len(e)} episodes")')"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=Sylvest/libero_plus_lerobot \
  --dataset.revision=main \
  --dataset.episodes="${EPISODES}" \
  --output_dir=./outputs/train/${RUN_ID} \
  --job_name=${RUN_ID} \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.cfg_enabled=true \
  --policy.cfg_scale_head_enabled=true \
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
  --save_freq=10000
