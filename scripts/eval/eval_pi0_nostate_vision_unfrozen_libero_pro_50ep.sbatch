#!/bin/bash
#SBATCH --job-name=pi0-nostate-vu-libero-pro-50ep
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=01:30:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s|h200"
#SBATCH --mem=64G
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=FAIL

# Eval the VISION-UNFROZEN pi0 no-state finetune (continue-FT from
# lerobot/pi0_libero_finetuned_v044, full VLA unfrozen, 30k steps, state token
# removed from PI0Pytorch.embed_suffix) on LIBERO-Pro, 16 sub-benchmarks × 50 ep.
#
# Carries every fix established in the quat-fix rerun:
#   - BIND_HARNESS_SRC=1   → overlays host vla_eval src so quat_no_antipodal works
#   - libero_pro_all_50ep.yaml has quat_no_antipodal:true in every params block
#   - per-policy RESULTS_DIR (no parent-dir shard race)
#   - rm -f /tmp/robosuite.log (shared-node permission bomb)
#   - PYTHONPATH → lerobot-no-state worktree so the server serves the no-state
#     modeling_pi0.py the checkpoint was trained with.
set -eo pipefail
rm -f /tmp/robosuite.log 2>/dev/null || true

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state

CKPT=$(ls -d "$LEROBOT_NOSTATE_ROOT"/outputs/train/pi0_libero_no_state_vision_unfrozen_from_v044_*/checkpoints/030000/pretrained_model | head -1)

: "${PORT:=8000}"
: "${NUM_SHARDS:=16}"
: "${MAX_BATCH_SIZE:=8}"
: "${MAX_WAIT_TIME:=0.05}"
: "${CONFIG_libero_pro:=configs/libero_pro_all_50ep.yaml}"

export BIND_HARNESS_SRC=1
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
export POLICY_PATH="$CKPT"
export HARNESS="$HARNESS_ROOT"
export PORT NUM_SHARDS MAX_BATCH_SIZE MAX_WAIT_TIME

mkdir -p /scratch/wl2707/research/logs

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] CKPT=$CKPT"
echo "[info] PYTHONPATH=$PYTHONPATH"
echo "[info] CONFIG_libero_pro=$CONFIG_libero_pro NUM_SHARDS=$NUM_SHARDS BIND_HARNESS_SRC=$BIND_HARNESS_SRC"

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
POLICY_SLUG=pi0_no_state_vision_unfrozen_step030000
export RESULTS_DIR="$HARNESS_ROOT/results/$POLICY_SLUG/libero-pro"
mkdir -p "$RESULTS_DIR"

echo "[info] === libero-pro config=$CONFIG_libero_pro out=$RESULTS_DIR ==="
t0=$(date +%s.%N)
bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
     libero-pro "$CONFIG_libero_pro" "$NUM_SHARDS"
t1=$(date +%s.%N)
python -c "print(f'[wall] libero-pro = {$t1 - $t0:.1f} s')"
echo "[info] libero-pro results → $RESULTS_DIR"
