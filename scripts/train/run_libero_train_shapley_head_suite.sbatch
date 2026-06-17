#!/bin/bash
#SBATCH --job-name=pi05-libero-shapley-head-suite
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

# Train the learned CFG scale head on top of the 8-way CFG checkpoint using
# Shapley composition (order-invariant per-modality guidance). Run on a single
# Libero suite at a time — pick via the SUITE env var:
#   object   — language following (pick up [different objects] in a fixed scene)
#   spatial  — spatial reasoning (pick up black bowl [various spatial refs])
#   goal     — goal understanding (put X on Y, single-step)
#   10       — long-horizon compound tasks (do A and do B)
#
# Shapley CFG is the branch's default (no extra config flag needed): the
# composition is v = v_o + s_state·φ_state + s_vision·φ_vision + s_prompt·φ_prompt
# over 8 branches, each φ_M a fixed Shapley linear combination of the branches.
# 8-way forward is ~2× the per-step cost of 4-way — budget accordingly.
#
# Override at submit time:
#   sbatch --export=ALL,SUITE=spatial scripts/train/run_libero_train_shapley_head_suite.sbatch

SUITE=${SUITE:-spatial}   # default: libero_object (language following)

source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

JOB_NAME="pi05_libero_${SUITE}_shapley_head"
RUN_ID="${JOB_NAME}_$(date +%Y-%m-%d_%H%M)"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

EPISODES=$(python scripts/analysis/libero_suite_episodes.py ${SUITE})
echo "Suite: libero_${SUITE}"
echo "Episodes: $(echo ${EPISODES} | python -c 'import ast,sys; e=ast.literal_eval(sys.stdin.read()); print(f"{len(e)} episodes, range [{e[0]}, {e[-1]}]")')"

lerobot-train \
  --policy.type=pi05 \
  --policy.repo_id=${JOB_NAME} \
  --policy.pretrained_path=outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model \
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
