#!/usr/bin/env bash
# Smoke test: pi0 (no-state worktree) vision-unfrozen continue-FT from v044.
# Runs ~300 steps + monitors GPU utilization in background.
# Sized per first principles for an H100 80GB:
#   bs=8 + grad_ckpt + bf16 + train all VLA + state-removed suffix
# If under-utilised → bump batch on next attempt.
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

OUT=/scratch/wl2707/research/robotics/lerobot/outputs/train/_smoke_pi0_nostate_vision_unfrozen
# Do NOT pre-create OUT — lerobot-train errors if its output dir already exists.
SIDE=/scratch/wl2707/research/logs/_smoke_pi0_vision_unfreeze
mkdir -p "$SIDE"
GPU_LOG="$SIDE/gpu_util.tsv"

# Background GPU sampler — 1 Hz
( nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total \
            --format=csv,noheader,nounits -l 1 > "$GPU_LOG" ) &
GPID=$!
trap 'kill $GPID 2>/dev/null || true' EXIT

# Use the no-state worktree's modeling_pi0.py (state token removed from suffix).
export PYTHONPATH=/scratch/wl2707/research/robotics/lerobot-no-state/src

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] PYTHONPATH=$PYTHONPATH"
echo "[info] output dir = $OUT"
echo "[info] starting smoke training"

t0=$(date +%s)
lerobot-train \
  --policy.type=pi0 \
  --policy.pretrained_path=lerobot/pi0_libero_finetuned_v044 \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --output_dir="$OUT" \
  --job_name=_smoke_pi0_nostate_vision_unfrozen \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=300 --batch_size=8 \
  --num_workers=2 \
  --eval_freq=99999 --eval_before_train=false \
  --wandb.enable=false \
  --log_freq=20 --save_freq=99999 2>&1 | tee "$SIDE/smoke.log"
t1=$(date +%s)
echo "[info] elapsed: $((t1-t0)) s"

# GPU util summary (skip the first 30s warmup)
python3 - <<PY
import csv
rows = list(csv.reader(open("$GPU_LOG")))
if len(rows) > 40:
    rows = rows[30:-5]  # trim warmup + final cleanup
util = [float(r[1]) for r in rows if r[1].strip()]
mem  = [float(r[3]) for r in rows if r[3].strip()]
if util:
    print(f"GPU util:  mean={sum(util)/len(util):.1f}%  median={sorted(util)[len(util)//2]:.0f}%  max={max(util):.0f}%  min={min(util):.0f}%")
    print(f"GPU mem:   mean={sum(mem)/len(mem)/1024:.1f} GB  peak={max(mem)/1024:.1f} GB / 80 GB")
PY
