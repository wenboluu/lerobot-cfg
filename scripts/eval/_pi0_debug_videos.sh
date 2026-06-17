#!/usr/bin/env bash
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot

CKPT=/scratch/wl2707/research/robotics/lerobot/outputs/train/pi0_libero_with_state_from_v044_2026-05-23_0140/checkpoints/020000/pretrained_model
export POLICY_PATH="$CKPT"
export PORT=8000 NUM_SHARDS=1 MAX_BATCH_SIZE=4 MAX_WAIT_TIME=0.05 MUJOCO_GL=egl

VIDEO_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/pi0_debug_videos
mkdir -p "$VIDEO_DIR"
rm -f "$VIDEO_DIR"/*.mp4 2>/dev/null

echo "[info] node=$(hostname)"
SERVER_LOG=/scratch/wl2707/research/logs/pi0-debug-videos-server.log
nohup bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_DIR" \
  > "$SERVER_LOG" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 180); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}x2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# Use a tiny cfg: 1 task × 3 ep on libero_spatial (unperturbed)
cat > /tmp/_pi0_video_cfg.yaml <<EOF
server: {url: "ws://localhost:8000"}
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    name: pi0_video_test
    mode: sync
    episodes_per_task: 3
    max_tasks: 1
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
EOF
# Bind that yaml into the apptainer through harness configs dir
cp /tmp/_pi0_video_cfg.yaml /scratch/wl2707/research/robotics/vla-evaluation-harness/configs/_pi0_video_cfg.yaml

export RESULTS_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/pi0_debug_run
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*.json{,.lock} 2>/dev/null || true

bash scripts/eval/run_libero_apptainer_sharded.sh \
     libero configs/_pi0_video_cfg.yaml 1 || echo "[warn] eval exited non-zero"

echo
echo "[info] videos saved to $VIDEO_DIR:"
ls -lh "$VIDEO_DIR" 2>/dev/null
