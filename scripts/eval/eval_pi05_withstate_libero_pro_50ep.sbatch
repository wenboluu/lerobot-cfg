#!/bin/bash
#SBATCH --job-name=pi05-withstate-libero-pro-50ep
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=01:15:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s|h200"
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# Eval the local pi05 with-state continue-FT checkpoint
#   outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000
# on the libero-pro perturbation matrix at 50 ep/sub-bench × 16 = 800 ep.
#
# This is the apples-to-apples WITH-STATE control for the pi05 no-state
# eval (9450775, 434/800 = 54.2%). Both ckpts are continue-FT from
# lerobot/pi05_libero_finetuned for 20k steps with train_expert_only +
# freeze_vision_encoder; only difference is that the no-state ckpt has
# the ", State: <discretized>" segment dropped from the prompt template.
#
# State is INTACT here → no PYTHONPATH override.
set -eo pipefail
rm -f /tmp/robosuite.log 2>/dev/null || true

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

CKPT=/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model

: "${PORT:=8000}"
: "${NUM_SHARDS:=16}"
: "${MAX_BATCH_SIZE:=8}"
: "${MAX_WAIT_TIME:=0.05}"
: "${CONFIG_libero_pro:=configs/libero_pro_all_50ep.yaml}"

# State intact → conda-env lerobot (modeling/processor_pi05.py unchanged).
export POLICY_PATH="$CKPT"
export HARNESS="$HARNESS_ROOT"
export PORT NUM_SHARDS MAX_BATCH_SIZE MAX_WAIT_TIME
export MUJOCO_GL=egl

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] cpus=$(nproc) mem=$(free -g | awk '/^Mem:/ {print $2}') GB"
echo "[info] POLICY_PATH=$POLICY_PATH"
echo "[info] PYTHONPATH=${PYTHONPATH:-<unset>}"
echo "[info] CONFIG_libero_pro=$CONFIG_libero_pro NUM_SHARDS=$NUM_SHARDS"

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

# 3. Sharded apptainer benchmark on libero-pro container, into per-policy dir.
POLICY_SLUG=pi05_with_state_2026-02-23_step020000
export RESULTS_DIR="$HARNESS_ROOT/results/$POLICY_SLUG/libero-pro"
mkdir -p "$RESULTS_DIR"

echo "[info] === libero-pro config=$CONFIG_libero_pro out=$RESULTS_DIR ==="
t0=$(date +%s.%N)
bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
     libero-pro "$CONFIG_libero_pro" "$NUM_SHARDS"
t1=$(date +%s.%N)
python -c "print(f'[wall] libero-pro = {$t1 - $t0:.1f} s')"
echo "[info] libero-pro results → $RESULTS_DIR"
