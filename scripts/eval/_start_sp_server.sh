#!/usr/bin/env bash
# Helper: start LeRobot server in background on this compute node, with
# spatial-perturb video recording, on PORT=8001 (to avoid colliding with the
# concurrent eval job's server on 8000).  Outputs PID to /tmp/sp_server.pid.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
LOG=/scratch/wl2707/research/logs/sp_server.log
VIDEO_DIR="$HARNESS_ROOT/results/spatial_perturb_videos"

mkdir -p "$VIDEO_DIR"
cd "$LEROBOT_ROOT"

nohup env PORT=8001 \
  bash "$LEROBOT_ROOT/scripts/eval/run_lerobot_server.sh" \
       --save_videos --video_dir "$VIDEO_DIR" \
  > "$LOG" 2>&1 < /dev/null &
SP_PID=$!
echo "$SP_PID" > /tmp/sp_server.pid
echo "started server pid=$SP_PID log=$LOG"
