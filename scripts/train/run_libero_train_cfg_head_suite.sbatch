#!/bin/bash
#SBATCH --job-name=pi05-libero-cfg-head-suite
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=2:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G

# Train PI0.5 + learned CFG scale head on a SINGLE Libero suite.
#
# Libero has 4 suites in `HuggingFaceVLA/libero`, each testing a different
# capability. Filter to just one by selecting the corresponding episode range:
#   object   — language following (pick up [different objects] in a fixed scene)
#   spatial  — spatial reasoning (pick up black bowl [various spatial refs])
#   goal     — goal understanding (put X on Y, single-step)
#   10       — long-horizon compound tasks (do A and do B)
#
# Override at submit time:
#   sbatch --export=ALL,SUITE=spatial scripts/run_libero_train_cfg_head_suite.sbatch

SUITE=${SUITE:-object}   # default: libero_object (language following)

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_${SUITE}_cfg_head"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

EPISODES=$(python scripts/analysis/libero_suite_episodes.py ${SUITE})
echo "Suite: libero_${SUITE}"
echo "Episodes: $(echo ${EPISODES} | python -c 'import ast,sys; e=ast.literal_eval(sys.stdin.read()); print(f"{len(e)} episodes, range [{e[0]}, {e[-1]}]")')"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=outputs/train/2026-03-06_0327_pi05_libero_4way_math_cfg/checkpoints/020000/pretrained_model \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --dataset.episodes="${EPISODES}" \
  --env.type=libero \
  --env.task=libero_${SUITE} \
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
  --steps=5000 \
  --batch_size=16 \
  --num_workers=8 \
  --eval_freq=2500 \
  --eval.batch_size=5 \
  --eval.n_episodes=10 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=5000 \
  --eval_before_train=true
