#!/bin/bash
#SBATCH --job-name=pi05-libero-pro-base8way-n1
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_981_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL,END

# Single-step (num_inference_steps=1) eval of base 8-way CFG ckpt on full
# LIBERO-Pro 4ax × 4 bases. Tests whether x0 prediction at step 1 alone
# is enough — observation from analysis/pi05_diffusion_full_x0/ shows the
# action-chunk shape is set on step 1 and barely changes thereafter.
#
# Single GPU, 4 axes × 4 bases sequentially against one warm server.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${POLICY_PATH:=/scratch/wl2707/eval_ckpts/base8way_cfg_n1/pretrained_model}"
: "${NUM_SHARDS:=16}"
: "${MAX_BATCH_SIZE:=16}"
: "${MAX_WAIT_TIME:=0.05}"
: "${PORT:=8000}"
: "${TAG:=base8way_n1}"

export HARNESS="$HARNESS_ROOT"
export POLICY_PATH PORT NUM_SHARDS MAX_BATCH_SIZE MAX_WAIT_TIME

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] ckpt=$POLICY_PATH"
echo "[info] tag=$TAG  num_shards=$NUM_SHARDS  max_batch_size=$MAX_BATCH_SIZE"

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

echo "[wait] waiting for ws://localhost:$PORT ..."
for i in $(seq 1 240); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[wait] server listening (after ${i}×2 s)"
    break
  fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[fatal] server died early"; tail -60 "$SERVER_LOG"; exit 1; }
  sleep 2
done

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
