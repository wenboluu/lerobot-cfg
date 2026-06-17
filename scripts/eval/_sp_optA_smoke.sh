#!/usr/bin/env bash
# Option A smoke: shift `robot0_link0` (arm chain root) instead of
# `robot0_base`.  Mount/base stays in canonical position; arm "floats" to
# the new location.  One cell, one task, one episode, one video.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${PORT:=8000}"
: "${POLICY_PATH:=lerobot/pi05_libero_finetuned}"
: "${DX:=0.1}"
: "${DY:=0.0}"
: "${DZ:=0.0}"

VIDEO_RAW="$HARNESS_ROOT/results/sp_optA_raw_videos"
VIDEO_OUT="$HARNESS_ROOT/results/sp_optA_inspect_videos"
SERVER_LOG=/scratch/wl2707/research/logs/sp_optA_server.log

cd "$LEROBOT_ROOT"
mkdir -p "$VIDEO_OUT"
rm -rf "$VIDEO_RAW"
mkdir -p "$VIDEO_RAW"

# Start server with --save_videos.
POLICY_PATH="$POLICY_PATH" PORT="$PORT" nohup \
  bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_RAW" \
  > "$SERVER_LOG" 2>&1 < /dev/null &
SP_PID=$!
echo "[info] server pid=$SP_PID log=$SERVER_LOG"
trap 'kill "$SP_PID" 2>/dev/null || true; wait "$SP_PID" 2>/dev/null || true' EXIT INT TERM

for i in $(seq 1 90); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[info] server listening :$PORT after $((i*2))s"; break
  fi
  kill -0 "$SP_PID" 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

cfg_rel="configs/_sp_optA_cell.yaml"
cat > "$HARNESS_ROOT/$cfg_rel" <<EOF
server:
  url: "ws://localhost:$PORT"
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.base_perturb_benchmark:LIBEROBasePerturbBenchmark"
    mode: sync
    episodes_per_task: 1
    max_tasks: 1
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
      base_dx: $DX
      base_dy: $DY
      base_dz: $DZ
      shift_body: robot0_link0
EOF

BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS=1 \
  bash scripts/eval/run_libero_apptainer_sharded.sh libero "$cfg_rel" 1 \
  > /scratch/wl2707/research/logs/sp_optA_run.log 2>&1 \
  || echo "[warn] cell exited non-zero"

# Label the produced video.
FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg
newest=$(ls -t "$VIDEO_RAW"/*.mp4 2>/dev/null | head -1)
if [[ -z "$newest" ]]; then
  echo "[fail] no video produced"; exit 1
fi
label="optA shift_body=link0 dx=$DX dy=$DY dz=$DZ"
# Build slug separately so '-' → 'm' substitution only touches the slug.
dxs="${DX//./p}"; dxs="${dxs//-/m}"
dys="${DY//./p}"; dys="${dys//-/m}"
dzs="${DZ//./p}"; dzs="${dzs//-/m}"
out="$VIDEO_OUT/optA_dx${dxs}_dy${dys}_dz${dzs}.mp4"
"$FFMPEG" -y -i "$newest" \
  -vf "drawtext=text='$label':x=5:y=5:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.5" \
  -c:v libx264 -preset veryfast -crf 23 "$out" > /dev/null 2>&1 \
  || cp "$newest" "$out"

rm -f "$HARNESS_ROOT/$cfg_rel"
echo "[ok] $out"
ls -lh "$VIDEO_OUT"
