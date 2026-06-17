#!/bin/bash
#SBATCH --job-name=pi05-libero-pro-base8way
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=02:30:00
#SBATCH --account=torch_pr_981_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL,END

# Vanilla base 8-way CFG ckpt (Mar-19 libero training, NO scale head, NO cotrain)
# evaluated on LIBERO-Pro across 4 base suites × 4 perturbation axes = 3200 ep.
#
# Adds the missing data point to §Q5's OOD comparison table — we currently
# have cotrain 20k (learned-head + scale=1.0) and libero-plus retrofit 10k
# but no base 8-way reference for LIBERO-Pro.
#
# Server runs once; 4 eval clients fire sequentially against it.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${POLICY_PATH:=/scratch/wl2707/eval_ckpts/base8way_cfg_power2/pretrained_model}"
: "${NUM_SHARDS:=16}"
: "${MAX_BATCH_SIZE:=16}"
: "${MAX_WAIT_TIME:=0.05}"
: "${PORT:=8000}"
: "${TAG:=base8way_power2}"

export HARNESS="$HARNESS_ROOT"
export POLICY_PATH PORT NUM_SHARDS MAX_BATCH_SIZE MAX_WAIT_TIME

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] ckpt=$POLICY_PATH"
echo "[info] tag=$TAG  num_shards=$NUM_SHARDS  max_batch_size=$MAX_BATCH_SIZE"

# 1. Start LeRobot model server in background, pointing at base 8-way ckpt.
SERVER_LOG=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_${SLURM_JOB_ID}.log
nohup bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[info] server pid=$SERVER_PID log=$SERVER_LOG"

cleanup() {
  echo "[cleanup] killing server pid=$SERVER_PID"
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 2. Wait for the server to bind port (model load ~30-80 s cold).
echo "[wait] waiting for ws://localhost:$PORT ..."
for i in $(seq 1 240); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[wait] server listening (after ${i}×2 s)"
    break
  fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[fatal] server died early"; tail -60 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# 3. Loop the 4 base configs; one results dir per base.
t0=$(date +%s.%N)
for BASE in spatial object goal 10; do
  CONFIG="configs/libero_pro_4ax_libero_${BASE}.yaml"
  RESULTS_DIR="$HARNESS/results_${TAG}_pro_libero_${BASE}"
  mkdir -p "$RESULTS_DIR"
  echo
  echo "=========================================="
  echo "[run] base=libero_${BASE}  config=${CONFIG}"
  echo "[run] results -> ${RESULTS_DIR}"
  echo "=========================================="
  RESULTS_DIR="$RESULTS_DIR" bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
    libero-pro "$CONFIG" "$NUM_SHARDS"
done
t1=$(date +%s.%N)
python -c "print(f'[wall] total = {$t1 - $t0:.1f} s')"
