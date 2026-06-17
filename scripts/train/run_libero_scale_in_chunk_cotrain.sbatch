#!/bin/bash
#SBATCH --job-name=pi05-libero-sic-cotrain
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=20:00:00
#SBATCH --account=torch_pr_981_tandon_advanced
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=80G

# Variant B1: scale-in-chunk co-trained with 8-way CFG branches.
# Starts from the plain Libero-finetuned PI0.5 (pre-CFG) and jointly trains:
#   - the 8 CFG branches (via per-branch flow-matching MSE over all branches)
#   - the scale-in-chunk head (via composition MSE through Shapley combination)
#
# Loss = composition_mse + per_branch_w * mean_per_branch_mse
#
# Same attention design as variant A for scale tokens:
#   - scales see prefix + other scales; cannot see action suffix
#   - action suffix cannot see scale tokens (velocities unaffected)
#
# Longer budget than retrofit because the whole model trains from scratch
# into the 8-way CFG + Shapley structure.
#
# Pick suite via SUITE={spatial,object,goal,10}:
#   sbatch --export=ALL,SUITE=spatial scripts/train/run_libero_scale_in_chunk_cotrain.sbatch

# Default: train on the FULL 4-suite dataset (all 1693 episodes).
# Use SUITE=spatial|object|goal|10 to restrict to a single suite.
# Eval is always done on a single suite; pick via EVAL_SUITE (default spatial).
SUITE=${SUITE:-all}
EVAL_SUITE=${EVAL_SUITE:-spatial}
PER_BRANCH_W=${PER_BRANCH_W:-1.0}

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_${SUITE}_sic_cotrain"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

if [ "${SUITE}" = "all" ]; then
  EPISODES_FLAG=""
  echo "Dataset: full HuggingFaceVLA/libero (all 4 suites)"
else
  EPISODES=$(python scripts/analysis/libero_suite_episodes.py ${SUITE})
  EPISODES_FLAG="--dataset.episodes=${EPISODES}"
  echo "Suite: libero_${SUITE}"
  echo "Episodes: $(echo ${EPISODES} | python -c 'import ast,sys; e=ast.literal_eval(sys.stdin.read()); print(f"{len(e)} episodes, range [{e[0]}, {e[-1]}]")')"
fi
echo "Eval suite: libero_${EVAL_SUITE}"
echo "per_branch_loss_weight=${PER_BRANCH_W}"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=lerobot/pi05_libero_finetuned \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  ${EPISODES_FLAG} \
  --env.type=libero \
  --env.task=libero_${EVAL_SUITE} \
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
  --eval_freq=5000 \
  --eval.batch_size=5 \
  --eval.n_episodes=10 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --log_freq=100 \
  --save_freq=10000 \
  --eval_before_train=false
