#!/bin/bash
#SBATCH --job-name=pi0-yz-heatmap-dual-resume
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s|h200"
#SBATCH --mem=96G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# Resume the previous dual-heatmap job (9456369) which timed out at ~77/100
# cells per side. Only the 24 cells with <12 eps on either side are in
# the resume yaml. Same dual-server architecture, same NUM_SHARDS=3.
#
# IMPORTANT: results go to a FRESH subdir (`yz_heatmap_resume/`) so the
# launcher's stale-cleanup at run_libero_apptainer_sharded.sh:53 does NOT
# delete our existing 77/76 good cells under `yz_heatmap/`.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

CKPT_WS=/scratch/wl2707/research/robotics/lerobot/outputs/train/pi0_libero_with_state_from_v044_2026-05-23_0140/checkpoints/020000/pretrained_model
CKPT_NS=/scratch/wl2707/research/robotics/lerobot-no-state/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120/checkpoints/020000/pretrained_model

PORT_WS=8000
PORT_NS=8001
NUM_SHARDS=3
MAX_BATCH_SIZE=8
MAX_WAIT_TIME=0.05
CONFIG=configs/yz_heatmap_resume.yaml

export MUJOCO_GL=egl
mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] cpus=$(nproc) mem=$(free -g | awk '/^Mem:/ {print $2}') GB"
echo "[info] WITH-STATE ckpt: $CKPT_WS"
echo "[info] NO-STATE   ckpt: $CKPT_NS"
echo "[info] NUM_SHARDS per server: $NUM_SHARDS"

# 0. (Re)generate the resume yaml (no-op if it already lists the right cells).
"${PYTHON:-python}" "$LEROBOT_ROOT/scripts/eval/_gen_yz_heatmap_resume_config.py"

# 1. Servers.
SERVER_LOG_WS=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_ws_${SLURM_JOB_ID}.log
SERVER_LOG_NS=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_ns_${SLURM_JOB_ID}.log

echo "[info] starting with-state server (port $PORT_WS)..."
env -u PYTHONPATH \
    POLICY_PATH="$CKPT_WS" PORT="$PORT_WS" \
    MAX_BATCH_SIZE="$MAX_BATCH_SIZE" MAX_WAIT_TIME="$MAX_WAIT_TIME" \
    nohup bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" \
    > "$SERVER_LOG_WS" 2>&1 &
SERVER_WS_PID=$!
echo "[info]   pid=$SERVER_WS_PID log=$SERVER_LOG_WS"

echo "[info] starting no-state server (port $PORT_NS)..."
env PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src" \
    POLICY_PATH="$CKPT_NS" PORT="$PORT_NS" \
    MAX_BATCH_SIZE="$MAX_BATCH_SIZE" MAX_WAIT_TIME="$MAX_WAIT_TIME" \
    nohup bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" \
    > "$SERVER_LOG_NS" 2>&1 &
SERVER_NS_PID=$!
echo "[info]   pid=$SERVER_NS_PID log=$SERVER_LOG_NS"

cleanup() {
  echo "[cleanup] killing servers ws=$SERVER_WS_PID ns=$SERVER_NS_PID"
  kill "$SERVER_WS_PID" "$SERVER_NS_PID" 2>/dev/null || true
  wait "$SERVER_WS_PID" "$SERVER_NS_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_port() {
  local port="$1" pid="$2" name="$3"
  for i in $(seq 1 240); do
    if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$port)); sys.exit(0)" 2>/dev/null; then
      echo "[wait] $name listening on :$port after ${i}×2 s"; return 0
    fi
    kill -0 "$pid" 2>/dev/null || { echo "[fatal] $name died early"; return 1; }
    sleep 2
  done
  echo "[fatal] $name never came up on :$port"; return 1
}
wait_port "$PORT_WS" "$SERVER_WS_PID" "with-state" || { tail -40 "$SERVER_LOG_WS"; exit 1; }
wait_port "$PORT_NS" "$SERVER_NS_PID" "no-state"   || { tail -40 "$SERVER_LOG_NS"; exit 1; }

# 2. Dual clients into FRESH _resume subdirs.
SLUG_WS=pi0_with_state_yz_heatmap_step020000
SLUG_NS=pi0_nostate_yz_heatmap_step020000
RESULTS_WS="$HARNESS_ROOT/results/$SLUG_WS/yz_heatmap_resume"
RESULTS_NS="$HARNESS_ROOT/results/$SLUG_NS/yz_heatmap_resume"
mkdir -p "$RESULTS_WS" "$RESULTS_NS"

echo "[info] client A: with-state port=$PORT_WS → $RESULTS_WS"
(
  PORT="$PORT_WS" NUM_SHARDS="$NUM_SHARDS" \
  RESULTS_DIR="$RESULTS_WS" BIND_HARNESS_SRC=1 \
  bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
       libero "$CONFIG" "$NUM_SHARDS" \
       > /scratch/wl2707/research/logs/${SLURM_JOB_NAME}_client_ws_${SLURM_JOB_ID}.log 2>&1
) &
CLIENT_WS_PID=$!

echo "[info] client B: no-state port=$PORT_NS → $RESULTS_NS"
(
  PORT="$PORT_NS" NUM_SHARDS="$NUM_SHARDS" \
  RESULTS_DIR="$RESULTS_NS" BIND_HARNESS_SRC=1 \
  bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
       libero "$CONFIG" "$NUM_SHARDS" \
       > /scratch/wl2707/research/logs/${SLURM_JOB_NAME}_client_ns_${SLURM_JOB_ID}.log 2>&1
) &
CLIENT_NS_PID=$!

t0=$(date +%s.%N)
echo "[info] waiting for both client groups (pids $CLIENT_WS_PID $CLIENT_NS_PID)..."
fail=0
wait "$CLIENT_WS_PID" || fail=$((fail + 1))
wait "$CLIENT_NS_PID" || fail=$((fail + 1))
t1=$(date +%s.%N)
python -c "print(f'[wall] dual-heatmap-resume = {$t1 - $t0:.1f} s')"

if [ "$fail" -gt 0 ]; then
  echo "[warn] $fail client group(s) exited non-zero"
fi
echo "[info] resume results: with-state → $RESULTS_WS"
echo "[info] resume results: no-state   → $RESULTS_NS"
