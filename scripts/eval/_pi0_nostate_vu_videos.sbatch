#!/bin/bash
#SBATCH --job-name=pi0-nostate-vu-videos
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|l40s|h200"
#SBATCH --mem=48G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=wl2707@nyu.edu

# Render rollout videos for the pi0 no-state VISION-UNFROZEN ckpt (030000).
# Lets us eyeball WHAT the 0.4%-success model actually does: freeze? drift?
# reach plausibly but miss? Uses the server's --save_videos hook.
#
# Renders standard (unperturbed) libero_spatial — the easiest setting; if it
# fails even here, that's the cleanest demonstration of state-dependence.
set -eo pipefail
rm -f /tmp/robosuite.log 2>/dev/null || true
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot

LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state
CKPT=$(ls -d "$LEROBOT_NOSTATE_ROOT"/outputs/train/pi0_libero_no_state_vision_unfrozen_from_v044_*/checkpoints/030000/pretrained_model | head -1)

# Server must serve the no-state modeling_pi0.py the ckpt was trained with.
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
export POLICY_PATH="$CKPT"
export PORT=8000 NUM_SHARDS=1 MAX_BATCH_SIZE=4 MAX_WAIT_TIME=0.05 MUJOCO_GL=egl
export BIND_HARNESS_SRC=1

VIDEO_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/pi0_nostate_vu_videos
mkdir -p "$VIDEO_DIR"
rm -f "$VIDEO_DIR"/*.mp4 2>/dev/null || true

echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[info] CKPT=$CKPT"
echo "[info] PYTHONPATH=$PYTHONPATH"

SERVER_LOG=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_${SLURM_JOB_ID}.log
nohup bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_DIR" \
  > "$SERVER_LOG" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 180); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}x2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -40 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# 2 tasks x 3 ep on standard (unperturbed) libero_spatial + 2 tasks x 2 ep on
# a perturbed suite (spatial_lan) for contrast.
CFG=/scratch/wl2707/research/robotics/vla-evaluation-harness/configs/_pi0_nostate_vu_video_cfg.yaml
cat > "$CFG" <<EOF
server: {url: "ws://localhost:8000"}
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    name: pi0_nostate_vu_video_spatial
    mode: sync
    episodes_per_task: 3
    max_tasks: 2
    params: {suite: libero_spatial, seed: 7, num_steps_wait: 10, quat_no_antipodal: true}
EOF

export RESULTS_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/pi0_nostate_vu_video_run
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*.json{,.lock} 2>/dev/null || true

bash scripts/eval/run_libero_apptainer_sharded.sh \
     libero configs/_pi0_nostate_vu_video_cfg.yaml 1 || echo "[warn] eval exited non-zero"

echo
echo "[info] videos saved to $VIDEO_DIR:"
ls -lh "$VIDEO_DIR" 2>/dev/null
