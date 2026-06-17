#!/bin/bash
#SBATCH --job-name=spatial-perturb-SMOKE
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# Smoke test: validate LIBEROSpatialPerturbBenchmark by running 1 task × 2
# episodes with a single (dx=0.1, dy=0.0) perturbation cell, against the
# pi0 v044 model.  Verifies that:
#   - the new benchmark module is picked up via BIND_HARNESS_SRC=1
#   - mujoco qpos shift on the target object works
#   - episodes still complete (no SIGABRT from broken qpos)
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${POLICY_PATH:=lerobot/pi0_libero_finetuned_v044}"
: "${PORT:=8000}"
: "${NUM_SHARDS:=2}"   # only 2 episodes total — 2 shards is plenty
: "${MAX_BATCH_SIZE:=4}"
: "${MAX_WAIT_TIME:=0.05}"

export POLICY_PATH HARNESS="$HARNESS_ROOT" PORT NUM_SHARDS
export MAX_BATCH_SIZE MAX_WAIT_TIME

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] POLICY_PATH=$POLICY_PATH NUM_SHARDS=$NUM_SHARDS"

# 1. Start LeRobot model server in background with video recording.
SERVER_LOG=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_${SLURM_JOB_ID}.log
VIDEO_DIR="$HARNESS_ROOT/results/spatial_perturb_smoke_videos_${SLURM_JOB_ID}"
mkdir -p "$VIDEO_DIR"
echo "[info] videos will be saved to $VIDEO_DIR"
nohup bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" \
    --save_videos --video_dir "$VIDEO_DIR" \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[info] server pid=$SERVER_PID log=$SERVER_LOG"

cleanup() {
  echo "[cleanup] killing server pid=$SERVER_PID"
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 2. Wait for the server.
echo "[wait] waiting for ws://localhost:$PORT ..."
for i in $(seq 1 180); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[wait] server listening (after ${i}×2 s)"
    break
  fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[fatal] server died early"; tail -40 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# 3. Run the smoke sweep cell with BIND_HARNESS_SRC overlay so the container
#    sees our new spatial_perturb_benchmark.py.
t0=$(date +%s.%N)
BIND_HARNESS_SRC=1 \
HARNESS="$HARNESS_ROOT" \
RESULTS_DIR="$HARNESS_ROOT/results" \
PORT="$PORT" \
NUM_SHARDS="$NUM_SHARDS" \
  bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
    libero \
    configs/libero_spatial_perturb_smoke.yaml \
    "$NUM_SHARDS"
t1=$(date +%s.%N)
python -c "print(f'[wall] smoke = {$t1 - $t0:.1f} s')"

# 4. Print the merged result.
echo "[info] === smoke summary ==="
ls -la "$HARNESS_ROOT/results/" | head -10
test -f "$HARNESS_ROOT/results/merged.json" && python -m json.tool "$HARNESS_ROOT/results/merged.json" | head -30
