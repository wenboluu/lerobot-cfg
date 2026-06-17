#!/bin/bash
#SBATCH --job-name=pi0-nostate-v044-libero-pro
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=03:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s|h200"
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# Eval our `pi0_libero_no_state_from_v044` finetune (Pi0 continue-finetuned
# from lerobot/pi0_libero_finetuned_v044 with the proprioceptive-state token
# COMMENTED OUT in PI0FlowMatching.embed_suffix) on the full LIBERO-Pro
# perturbation matrix (16 sub-benchmarks × 200 ep = 3200 episodes).
#
# CRITICAL: the trained checkpoint expects the no-state modeling code.  We
# overlay PYTHONPATH with the lerobot-no-state worktree's src/, so the
# server's PI0Policy.from_pretrained uses our edited modeling_pi0.py instead
# of the conda env's installed (= cond-gap-probe with state) copy.
set -eo pipefail
rm -f /tmp/robosuite.log 2>/dev/null || true

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state

CKPT=/scratch/wl2707/research/robotics/lerobot-no-state/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120/checkpoints/020000/pretrained_model

: "${PORT:=8000}"
: "${NUM_SHARDS:=16}"
: "${MAX_BATCH_SIZE:=8}"
: "${MAX_WAIT_TIME:=0.05}"
: "${CONFIG_libero_pro:=configs/libero_pro_all_200ep.yaml}"

# Have the server (and any subprocess) pick up lerobot-no-state's modeling.
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
export POLICY_PATH="$CKPT"
export HARNESS="$HARNESS_ROOT"
export PORT NUM_SHARDS MAX_BATCH_SIZE MAX_WAIT_TIME

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] cpus=$(nproc) mem=$(free -g | awk '/^Mem:/ {print $2}') GB"
echo "[info] POLICY_PATH=$POLICY_PATH"
echo "[info] PYTHONPATH=$PYTHONPATH"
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

# 3. Sharded apptainer benchmark on libero-pro container.
POLICY_SLUG=pi0_libero_no_state_from_v044_step020000
export RESULTS_DIR="$HARNESS_ROOT/results/$POLICY_SLUG/libero-pro"
mkdir -p "$RESULTS_DIR"

echo "[info] === libero-pro config=$CONFIG_libero_pro out=$RESULTS_DIR ==="
t0=$(date +%s.%N)
bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
     libero-pro "$CONFIG_libero_pro" "$NUM_SHARDS"
t1=$(date +%s.%N)
python -c "print(f'[wall] libero-pro = {$t1 - $t0:.1f} s')"
echo "[info] libero-pro results → $RESULTS_DIR"
