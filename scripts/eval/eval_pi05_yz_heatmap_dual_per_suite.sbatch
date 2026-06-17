#!/bin/bash
#SBATCH --job-name=pi05-yz-heatmap-dual
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s|h200"
#SBATCH --mem=96G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# pi05 yz heatmap — dual server (with-state + no-state) on ONE GPU,
# sharded across suites. Each sbatch handles 1 suite × 100 cells × 3 ep.
# 4 sbatches launched in parallel = 4 GPUs total, ~1/4 of single-card wall.
#
# Required env: SUITE (one of libero_spatial|libero_object|libero_goal|libero_10)
set -eo pipefail
rm -f /tmp/robosuite.log 2>/dev/null || true

if [[ -z "${SUITE:-}" ]]; then
  echo "[fatal] SUITE env var required: export SUITE=libero_<spatial|object|goal|10>" >&2
  exit 2
fi

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
LEROBOT_NOSTATE_PI05_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state-pi05
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

# pi05 with-state continue-FT (from the 2026-02-23_0232 run — the local
# "lerobot/pi05_libero_finetuned + 20k extra clean libero" control).
CKPT_WS=/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model
# pi05 no-state continue-FT (state-text dropped from prompt, today's run).
CKPT_NS=/scratch/wl2707/research/robotics/lerobot-no-state-pi05/outputs/train/pi05_libero_no_state_from_libero_2026-05-23_0156/checkpoints/020000/pretrained_model

PORT_WS=8000
PORT_NS=8001
NUM_SHARDS=3
MAX_BATCH_SIZE=8
MAX_WAIT_TIME=0.05
CONFIG=configs/yz_heatmap_pi05_${SUITE}.yaml

export MUJOCO_GL=egl
mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1) suite=$SUITE"
echo "[info] WITH-STATE ckpt: $CKPT_WS"
echo "[info] NO-STATE   ckpt: $CKPT_NS"

# 0. (Re)generate this suite's yaml.
"${PYTHON:-python}" "$LEROBOT_ROOT/scripts/eval/_gen_yz_heatmap_pi05_per_suite.py" "$SUITE"

# 1. Start both servers.
SUFFIX="${SUITE}_${SLURM_JOB_ID}"
SERVER_LOG_WS=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_${SUFFIX}_server_ws.log
SERVER_LOG_NS=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_${SUFFIX}_server_ns.log

echo "[info] starting with-state server on :$PORT_WS ..."
env -u PYTHONPATH \
    POLICY_PATH="$CKPT_WS" PORT="$PORT_WS" \
    MAX_BATCH_SIZE="$MAX_BATCH_SIZE" MAX_WAIT_TIME="$MAX_WAIT_TIME" \
    nohup bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" \
    > "$SERVER_LOG_WS" 2>&1 &
SERVER_WS_PID=$!
echo "[info]   pid=$SERVER_WS_PID log=$SERVER_LOG_WS"

echo "[info] starting no-state server on :$PORT_NS ..."
env PYTHONPATH="${LEROBOT_NOSTATE_PI05_ROOT}/src" \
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

# 2. Dual clients, each into its own per-policy/per-suite results dir.
SLUG_WS=pi05_with_state_yz_heatmap_step020000
SLUG_NS=pi05_nostate_yz_heatmap_step020000
RESULTS_WS="$HARNESS_ROOT/results/$SLUG_WS/yz_heatmap/$SUITE"
RESULTS_NS="$HARNESS_ROOT/results/$SLUG_NS/yz_heatmap/$SUITE"
mkdir -p "$RESULTS_WS" "$RESULTS_NS"

echo "[info] client A: with-state port=$PORT_WS → $RESULTS_WS"
(
  PORT="$PORT_WS" NUM_SHARDS="$NUM_SHARDS" \
  RESULTS_DIR="$RESULTS_WS" BIND_HARNESS_SRC=1 \
  bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
       libero "$CONFIG" "$NUM_SHARDS" \
       > /scratch/wl2707/research/logs/${SLURM_JOB_NAME}_${SUFFIX}_client_ws.log 2>&1
) &
CLIENT_WS_PID=$!

echo "[info] client B: no-state port=$PORT_NS → $RESULTS_NS"
(
  PORT="$PORT_NS" NUM_SHARDS="$NUM_SHARDS" \
  RESULTS_DIR="$RESULTS_NS" BIND_HARNESS_SRC=1 \
  bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
       libero "$CONFIG" "$NUM_SHARDS" \
       > /scratch/wl2707/research/logs/${SLURM_JOB_NAME}_${SUFFIX}_client_ns.log 2>&1
) &
CLIENT_NS_PID=$!

t0=$(date +%s.%N)
echo "[info] waiting for both client groups..."
fail=0
wait "$CLIENT_WS_PID" || fail=$((fail+1))
wait "$CLIENT_NS_PID" || fail=$((fail+1))
t1=$(date +%s.%N)
python -c "print(f'[wall] pi05 yz $SUITE = {$t1 - $t0:.1f} s')"
[ "$fail" -gt 0 ] && echo "[warn] $fail client group(s) exited non-zero"
echo "[info] suite=$SUITE done — ws=$RESULTS_WS ns=$RESULTS_NS"
