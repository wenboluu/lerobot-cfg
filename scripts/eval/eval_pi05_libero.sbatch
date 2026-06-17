#!/bin/bash
#SBATCH --job-name=pi05-libero-vla-eval
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_981_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G

# Run the LeRobot Pi0.5 server + LIBERO/LIBERO-Pro smoke tests in Apptainer on
# one H100. Meant as a single-node end-to-end check; scale-up (multi-shard) is
# a follow-up.
set -euo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
PORT=8000

export HARNESS="$HARNESS_ROOT"
export PORT

# Start the model server in the background.
"$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" \
    --policy_path lerobot/pi05_libero_finetuned \
    --port "$PORT" \
    &
SERVER_PID=$!

cleanup() {
  echo "[cleanup] killing server pid=$SERVER_PID"
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for the server to bind $PORT (model load can take 60-90s on first run).
echo "[wait] waiting for ws://localhost:$PORT to accept connections..."
for i in $(seq 1 120); do
  if python - <<PY
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", $PORT))
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
  then
    echo "[wait] server listening (after ${i}s)"
    break
  fi
  sleep 1
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[wait] server pid=$SERVER_PID died early" >&2
    exit 1
  fi
done

# Run the two benchmark clients sequentially against the same server.
"$LEROBOT_ROOT/scripts/eval/run_libero_apptainer.sh" libero
"$LEROBOT_ROOT/scripts/eval/run_libero_apptainer.sh" libero-pro
