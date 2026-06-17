#!/bin/bash
#SBATCH --job-name=pi0-nostate-yz-heatmap
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# yz heatmap (10×10) for the pi0 NO-STATE continue-FT ckpt.
#   Grid: dy ∈ linspace(-0.2, +0.2, 10), dz ∈ linspace(0.0, +0.225, 10).
#   Per cell: 4 suites × task0 × 3 ep = 12 episodes.
#   Total: 100 cells × 12 ep = 1200 episodes (1200 entries via 400 benchmarks).
#
# CRITICAL: this ckpt expects the no-state modeling code, so PYTHONPATH is
# preprended with lerobot-no-state/src BEFORE starting the server.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

CKPT=/scratch/wl2707/research/robotics/lerobot-no-state/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120/checkpoints/020000/pretrained_model

: "${PORT:=8000}"
: "${NUM_SHARDS:=8}"
: "${MAX_BATCH_SIZE:=8}"
: "${MAX_WAIT_TIME:=0.05}"
: "${CONFIG_libero:=configs/yz_heatmap_10x10.yaml}"

# Have the server (and any subprocess) pick up lerobot-no-state's modeling.
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
export POLICY_PATH="$CKPT"
export HARNESS="$HARNESS_ROOT"
export PORT NUM_SHARDS MAX_BATCH_SIZE MAX_WAIT_TIME
export MUJOCO_GL=egl

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] cpus=$(nproc) mem=$(free -g | awk '/^Mem:/ {print $2}') GB"
echo "[info] POLICY_PATH=$POLICY_PATH"
echo "[info] PYTHONPATH=$PYTHONPATH"
echo "[info] CONFIG=$CONFIG_libero NUM_SHARDS=$NUM_SHARDS"

# 0. (Re)generate the heatmap yaml. Idempotent: just overwrites.
"${PYTHON:-python}" "$LEROBOT_ROOT/scripts/eval/_gen_yz_heatmap_config.py"

# 1. Start LeRobot model server in background.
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

# 3. Sharded apptainer benchmark — uses the base `libero` SIF (not libero-pro)
#    because LIBEROBasePerturbBenchmark lives under the libero benchmarks
#    package, and the suites it accepts (libero_spatial / object / goal / 10)
#    are the canonical LIBERO suites shipped in the libero SIF.
POLICY_SLUG=pi0_nostate_yz_heatmap_step020000
# Use a job-private RESULTS_DIR so the with-state and no-state heatmap jobs
# do NOT clobber each other when run concurrently (they share the same
# benchmark names → identical shard JSON filenames). The launcher honours
# RESULTS_DIR as an env override (see run_libero_apptainer_sharded.sh).
export RESULTS_DIR="$HARNESS_ROOT/results/$POLICY_SLUG/yz_heatmap"
mkdir -p "$RESULTS_DIR"

echo "[info] === yz_heatmap config=$CONFIG_libero out=$RESULTS_DIR ==="
t0=$(date +%s.%N)
BIND_HARNESS_SRC=1 \
bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
     libero "$CONFIG_libero" "$NUM_SHARDS"
t1=$(date +%s.%N)
python -c "print(f'[wall] yz_heatmap = {$t1 - $t0:.1f} s')"
echo "[info] yz_heatmap results → $RESULTS_DIR"
echo "[info] yz_heatmap results → $out_subdir"
