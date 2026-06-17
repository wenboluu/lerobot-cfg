#!/usr/bin/env bash
# Smoke v5: pi0 vision-unfreeze, NO gradient checkpointing + num_workers=8.
# Goal: see if we can fit batch=8 without grad-ckpt (faster) and confirm
# workers=8 is fine RAM-wise with --env=null.
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

OUT=/scratch/wl2707/research/robotics/lerobot/outputs/train/_smoke_pi0_nostate_vision_unfrozen_nockpt
SIDE=/scratch/wl2707/research/logs/_smoke_pi0_vision_unfreeze_nockpt
mkdir -p "$SIDE"
GPU_LOG="$SIDE/gpu_util.tsv"

# Background GPU sampler — 1 Hz
( nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total \
            --format=csv,noheader,nounits -l 1 > "$GPU_LOG" ) &
GPID=$!
trap 'kill $GPID 2>/dev/null || true' EXIT

export PYTHONPATH=/scratch/wl2707/research/robotics/lerobot-no-state/src

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] PYTHONPATH=$PYTHONPATH"
echo "[info] CHANGES: grad_ckpt=FALSE  num_workers=8"

t0=$(date +%s)
lerobot-train \
  --policy.type=pi0 \
  --policy.pretrained_path=lerobot/pi0_libero_finetuned_v044 \
  --policy.optimizer_lr=2.5e-5 \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --output_dir="$OUT" \
  --job_name=_smoke_pi0_nostate_vision_unfrozen_nockpt \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=300 --batch_size=8 \
  --num_workers=8 \
  --eval_freq=99999 --eval_before_train=false \
  --wandb.enable=false \
  --log_freq=20 --save_freq=99999 2>&1 | tee "$SIDE/smoke.log"
t1=$(date +%s)
echo "[info] elapsed: $((t1-t0)) s"

python3 - <<PY
import csv
rows = list(csv.reader(open("$GPU_LOG")))
if len(rows) < 60:
    print(f"only {len(rows)} samples")
else:
    recent = rows[-60:]
    util = [float(r[1]) for r in recent if r[1].strip()]
    mem  = [float(r[3]) for r in recent if r[3].strip()]
    u = sorted(util)
    print(f"GPU util (last 60s steady): min={min(util):.0f} p25={u[len(u)//4]:.0f} med={u[len(u)//2]:.0f} p75={u[3*len(u)//4]:.0f} max={max(util):.0f} mean={sum(util)/len(util):.1f}%")
    print(f"GPU mem peak={max(mem)/1024:.1f} GB / 80 GB")
PY
