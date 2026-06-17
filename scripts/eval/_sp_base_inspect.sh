#!/usr/bin/env bash
# Run a few different (base_dx, base_dy) cells of LIBEROBasePerturbBenchmark,
# producing one labeled mp4 per cell.  Helps eyeball whether moving the
# robot mount visibly shifts the agent's view + workspace as intended.
#
# Default cells: a small spread around (0,0).  Override with CELLS env var
# (comma-separated "dx:dy" pairs).
#
# Output: $HARNESS/results/sp_base_inspect_videos/<idx>_dx<dx>_dy<dy>.mp4
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${PORT:=8000}"
: "${POLICY_PATH:=lerobot/pi05_libero_finetuned}"
# Comma-separated cells.  Each cell is "dx:dy" or "dx:dy:dz" (dz defaults
# to 0).  Use dz > 0 to lift the arm vertically and avoid collisions with
# table-top objects when shifting toward the table (+x).
: "${CELLS:=0.0:0.0:0.0,0.1:0.0:0.0,0.1:0.0:0.05,0.1:0.0:0.1,0.2:0.0:0.1,0.2:0.0:0.15}"

VIDEO_RAW="$HARNESS_ROOT/results/sp_base_raw_videos"
VIDEO_OUT="$HARNESS_ROOT/results/sp_base_inspect_videos"

cd "$LEROBOT_ROOT"
mkdir -p "$VIDEO_OUT"
rm -rf "$VIDEO_RAW"
mkdir -p "$VIDEO_RAW"

# 1. Start the server.
SERVER_LOG=/scratch/wl2707/research/logs/sp_base_server.log
POLICY_PATH="$POLICY_PATH" PORT="$PORT" nohup \
  bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_RAW" \
  > "$SERVER_LOG" 2>&1 < /dev/null &
SP_PID=$!
echo "[info] server pid=$SP_PID log=$SERVER_LOG"

cleanup() {
  kill "$SP_PID" 2>/dev/null || true
  wait "$SP_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for server to bind port.
for i in $(seq 1 90); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[info] server listening :$PORT after $((i*2))s"
    break
  fi
  kill -0 "$SP_PID" 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg
declare -a out_videos

IFS=',' read -ra cell_list <<< "$CELLS"
idx=0
for cell in "${cell_list[@]}"; do
  idx=$((idx + 1))
  # Parse 2-tuple "dx:dy" or 3-tuple "dx:dy:dz" (dz default 0).
  IFS=':' read -r dx dy dz <<< "$cell"
  dz="${dz:-0.0}"
  printf '\n[cell %02d] base_dx=%s base_dy=%s base_dz=%s\n' "$idx" "$dx" "$dy" "$dz"

  cfg_rel="configs/_sp_base_cell_${idx}.yaml"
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
      base_dx: $dx
      base_dy: $dy
      base_dz: $dz
EOF
  before=$(ls "$VIDEO_RAW" 2>/dev/null | wc -l)
  BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS=1 \
    bash scripts/eval/run_libero_apptainer_sharded.sh libero "$cfg_rel" 1 \
    > "/scratch/wl2707/research/logs/sp_base_cell_${idx}.log" 2>&1 \
    || echo "[warn] cell $idx exited non-zero"
  after=$(ls "$VIDEO_RAW" 2>/dev/null | wc -l)
  echo "[cell $idx] videos before=$before after=$after"

  # Pick the newest video and label it.
  newest=$(ls -t "$VIDEO_RAW"/*.mp4 2>/dev/null | head -1)
  if [[ -z "$newest" ]]; then
    echo "[cell $idx] NO VIDEO produced"
    continue
  fi
  label="dx=$dx dy=$dy dz=$dz"
  # Build slug separately so the '-' → 'm' substitution only touches it.
  dxs="${dx//./p}"; dxs="${dxs//-/m}"
  dys="${dy//./p}"; dys="${dys//-/m}"
  dzs="${dz//./p}"; dzs="${dzs//-/m}"
  out="$VIDEO_OUT/$(printf 'cell%02d_dx%s_dy%s_dz%s.mp4' "$idx" "$dxs" "$dys" "$dzs")"
  if "$FFMPEG" -y -i "$newest" \
      -vf "drawtext=text='$label':x=5:y=5:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.5" \
      -c:v libx264 -preset veryfast -crf 23 "$out" > /dev/null 2>&1; then
    echo "[ok] $out"
  else
    # fallback: just copy without label
    cp "$newest" "$out"
    echo "[ok-plain] $out"
  fi
  rm -f "$HARNESS_ROOT/$cfg_rel"
done

# Stop server (trap also does this on exit).
kill "$SP_PID" 2>/dev/null || true

echo
echo "==== done ===="
ls -lh "$VIDEO_OUT"
