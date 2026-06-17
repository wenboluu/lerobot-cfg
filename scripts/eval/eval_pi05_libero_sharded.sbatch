#!/bin/bash
#SBATCH --job-name=pi05-libero-sharded
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# Sharded LIBERO eval: 1 GPU + 32 CPUs on one node.
# - Model server (Pi0.5) takes one Python process on the GPU
# - N benchmark shards run inside a single Apptainer container (see
#   scripts/eval/run_libero_apptainer_sharded.sh), each with its own LIBERO env
#   + MuJoCo physics thread + EGL context.
# - The harness server's max_batch_size=16 (default) batches concurrent
#   shard observations into a single GPU forward pass.
#
# Override knobs (export before sbatch, or edit below):
#   NUM_SHARDS        (default 16)
#   SUITES            (default "libero libero-pro")
#   CONFIG_libero     (default configs/libero_spatial_200ep.yaml)
#   CONFIG_libero_pro (default configs/libero_pro_200ep.yaml)
#   MAX_BATCH_SIZE (default 8 — from bench_supply on A100;
#                   use 16 on H100 or if demand > supply)
#   PORT         (default 8000)
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LEROBOT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HARNESS_ROOT="${HARNESS_ROOT:-$LEROBOT_ROOT/external/vla-evaluation-harness}"
LOG_DIR="${LOG_DIR:-$LEROBOT_ROOT/outputs/logs}"

: "${POLICY_PATH:=lerobot/pi05_libero_finetuned}"
: "${NUM_SHARDS:=16}"
# SUITES is a space-separated list of one or more of: libero, libero-pro.
# Per-suite CONFIG_<SUITE> picks the YAML; defaults match the 200-ep configs.
: "${SUITES:=libero libero-pro}"
: "${CONFIG_libero:=configs/libero_spatial_200ep.yaml}"
: "${CONFIG_libero_pro:=configs/libero_pro_200ep.yaml}"
: "${MAX_BATCH_SIZE:=8}"
: "${MAX_WAIT_TIME:=0.05}"
: "${PORT:=8000}"

export POLICY_PATH HARNESS="$HARNESS_ROOT" PORT NUM_SHARDS
export MAX_BATCH_SIZE MAX_WAIT_TIME  # consumed by run_lerobot_server.sh

mkdir -p "$LOG_DIR"

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] cpus=$(nproc) mem=$(free -g | awk '/^Mem:/ {print $2}') GB"
echo "[info] POLICY_PATH=$POLICY_PATH NUM_SHARDS=$NUM_SHARDS SUITES='$SUITES' MAX_BATCH_SIZE=$MAX_BATCH_SIZE"

# 1. Start LeRobot model server in background.
SERVER_LOG="$LOG_DIR/${SLURM_JOB_NAME}_server_${SLURM_JOB_ID}.log"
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
for i in $(seq 1 180); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[wait] server listening (after ${i}×2 s)"
    break
  fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[fatal] server died early"; tail -40 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# 3. Run sharded apptainer benchmark for each requested suite.
RESULTS_DIR="${RESULTS_DIR:-$HARNESS_ROOT/results}"
export RESULTS_DIR
mkdir -p "$RESULTS_DIR"

# Per-policy subdir for the merged outputs (avoids overwrite across runs).
POLICY_SLUG=$(echo "$POLICY_PATH" | tr '/' '_')
POLICY_RESULTS_DIR="$RESULTS_DIR/$POLICY_SLUG"
mkdir -p "$POLICY_RESULTS_DIR"

t_all=$(date +%s.%N)
for SUITE in $SUITES; do
  # Map suite name -> config var name (libero-pro -> CONFIG_libero_pro)
  cfg_var="CONFIG_$(echo "$SUITE" | tr '-' '_')"
  cfg="${!cfg_var:-}"
  if [ -z "$cfg" ]; then
    echo "[skip] no CONFIG_${SUITE//-/_} set for SUITE='$SUITE'"
    continue
  fi
  echo "[info] === suite=$SUITE config=$cfg ==="
  t0=$(date +%s.%N)
  bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" "$SUITE" "$cfg" "$NUM_SHARDS"
  t1=$(date +%s.%N)
  python -c "print(f'[wall] $SUITE = {$t1 - $t0:.1f} s')"
  # Move merged.json + shard files into a per-suite-per-policy dir
  out_subdir="$POLICY_RESULTS_DIR/$SUITE"
  mkdir -p "$out_subdir"
  mv "$RESULTS_DIR"/merged.json "$out_subdir/merged.json" 2>/dev/null || true
  mv "$RESULTS_DIR"/*_shard*of*.json "$out_subdir"/ 2>/dev/null || true
  echo "[info] $SUITE results → $out_subdir"
done
t_all_end=$(date +%s.%N)
python -c "print(f'[wall] all suites total = {$t_all_end - $t_all:.1f} s')"
