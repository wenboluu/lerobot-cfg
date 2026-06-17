#!/bin/bash
#SBATCH --job-name=pi0-v044-sanity
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200"
#SBATCH --mem=32G

# Sanity: bare v044 on UNPERTURBED libero_spatial, 2 tasks × 3 ep = 6 ep.
# If this fails too, eval/setup has a bug. If it succeeds, pi0 just
# can't handle perturbations.
set -eo pipefail
LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
export POLICY_PATH="lerobot/pi0_libero_finetuned_v044"
export HARNESS="$HARNESS_ROOT"
export PORT=8000 NUM_SHARDS=1 MAX_BATCH_SIZE=8 MAX_WAIT_TIME=0.05
export MUJOCO_GL=egl

SERVER_LOG=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_${SLURM_JOB_ID}.log
nohup bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" > "$SERVER_LOG" 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 180); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

export RESULTS_DIR="$HARNESS_ROOT/results/pi0_v044_sanity/libero"
mkdir -p "$RESULTS_DIR"
bash "$LEROBOT_ROOT/scripts/eval/run_libero_apptainer_sharded.sh" \
     libero configs/_pi0_v044_sanity_libero_spatial.yaml 1
echo "[done] results in $RESULTS_DIR"
