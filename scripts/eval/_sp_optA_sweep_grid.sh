#!/usr/bin/env bash
# Option A sweep: shift only `robot0_link0` (arm chain), sweep a 5x5
# (dx, dy) grid, label each video, then ffmpeg-tile them into one big
# inspection grid.
#
# Output dirs:
#   $HARNESS/results/sp_optA_sweep_raw/      raw per-episode videos
#   $HARNESS/results/sp_optA_sweep_labeled/  drawtext-labeled, one per cell
#   $HARNESS/results/sp_optA_sweep_grid.mp4  5x5 tiled inspection grid
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${PORT:=8000}"
: "${POLICY_PATH:=lerobot/pi05_libero_finetuned}"
# Grid spec: dy varies along rows (top = +0.2, bottom = -0.2), dx varies
# along columns (left = -0.2, right = +0.2).  Order in CELLS matches row-
# major top-to-bottom, left-to-right reading order so xstack lays them out
# correctly.
DX_VALS=(-0.2 -0.1 0.0 0.1 0.2)
DY_VALS=(0.2 0.1 0.0 -0.1 -0.2)

VIDEO_RAW="$HARNESS_ROOT/results/sp_optA_sweep_raw"
VIDEO_LBL="$HARNESS_ROOT/results/sp_optA_sweep_labeled"
GRID_OUT="$HARNESS_ROOT/results/sp_optA_sweep_grid.mp4"
SERVER_LOG=/scratch/wl2707/research/logs/sp_optA_sweep_server.log
FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg

cd "$LEROBOT_ROOT"
mkdir -p "$VIDEO_LBL"
rm -rf "$VIDEO_RAW"
mkdir -p "$VIDEO_RAW"

# 1. Start the server.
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

# Slugify helper: 0.1 -> 0p1, -0.2 -> m0p2
slug() {
  local v="$1"
  v="${v//./p}"
  v="${v//-/m}"
  echo "$v"
}

# 2. Sweep cells in row-major order (matches DX/DY iteration below).
declare -a labeled_files
total=$(( ${#DX_VALS[@]} * ${#DY_VALS[@]} ))
idx=0
for dy in "${DY_VALS[@]}"; do
  for dx in "${DX_VALS[@]}"; do
    idx=$((idx + 1))
    dx_slug=$(slug "$dx")
    dy_slug=$(slug "$dy")
    cell_name="dx${dx_slug}_dy${dy_slug}"
    cfg_rel="configs/_sp_optA_${cell_name}.yaml"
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
      base_dz: 0.0
      shift_body: robot0_link0
EOF
    printf '\n[cell %02d/%02d] dx=%s dy=%s\n' "$idx" "$total" "$dx" "$dy"
    BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS=1 \
      bash scripts/eval/run_libero_apptainer_sharded.sh libero "$cfg_rel" 1 \
      > /scratch/wl2707/research/logs/sp_optA_cell_${cell_name}.log 2>&1 \
      || echo "[warn] cell $cell_name exited non-zero"

    newest=$(ls -t "$VIDEO_RAW"/*.mp4 2>/dev/null | head -1)
    if [[ -z "$newest" ]]; then
      echo "[skip] no video for $cell_name"
      labeled_files+=("MISSING")
      rm -f "$HARNESS_ROOT/$cfg_rel"
      continue
    fi
    label="dx=$dx dy=$dy"
    out="$VIDEO_LBL/${cell_name}.mp4"
    "$FFMPEG" -y -i "$newest" \
      -vf "drawtext=text='$label':x=5:y=5:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.5" \
      -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p \
      "$out" > /dev/null 2>&1 \
      || cp "$newest" "$out"
    labeled_files+=("$out")
    echo "[ok] $out"
    rm -f "$HARNESS_ROOT/$cfg_rel"
  done
done

# Stop server (trap fires on exit anyway).
kill "$SP_PID" 2>/dev/null || true
sleep 2

# 3. Tile labeled videos into a 5x5 grid.  Pad shorter videos with their
#    last frame using `tpad=stop_mode=clone:stop_duration=...`.  ffmpeg's
#    xstack handles different-length inputs by repeating the last frame.
echo
echo "==== building 5x5 grid → $GRID_OUT ===="

# Filter the array to drop MISSING cells (we just won't have a tile for them).
inputs=()
for f in "${labeled_files[@]}"; do
  [[ "$f" == "MISSING" ]] && continue
  inputs+=(-i "$f")
done

# Build xstack layout string for 5x5 (each tile 256x256).
#   row0: 0_0 | w0_0 | w0+w1_0 | w0+w1+w2_0 | w0+w1+w2+w3_0
#   row1: 0_h0 | w0_h0 | ...
#   etc
build_layout() {
  local cols=5 rows=5 i j out=""
  for ((j=0; j<rows; j++)); do
    for ((i=0; i<cols; i++)); do
      [[ -n "$out" ]] && out+="|"
      local x="0"
      [[ $i -gt 0 ]] && {
        x="w0"
        for ((k=1; k<i; k++)); do x+="+w$k"; done
      }
      local y="0"
      [[ $j -gt 0 ]] && {
        y="h0"
        for ((k=1; k<j; k++)); do y+="+h$k"; done
      }
      out+="${x}_${y}"
    done
  done
  echo "$out"
}
layout=$(build_layout)
nin=${#labeled_files[@]}

if [[ "$nin" -ne 25 ]]; then
  echo "[warn] expected 25 cells, got $nin — grid may have empty slots"
fi

if "$FFMPEG" -y "${inputs[@]}" \
    -filter_complex "xstack=inputs=${#inputs[@]}:layout=$layout:shortest=0,format=yuv420p" \
    -c:v libx264 -preset veryfast -crf 23 \
    "$GRID_OUT" > /scratch/wl2707/research/logs/sp_optA_grid_ffmpeg.log 2>&1; then
  echo "[ok] grid → $GRID_OUT"
else
  echo "[fail] xstack failed; see /scratch/wl2707/research/logs/sp_optA_grid_ffmpeg.log"
fi

ls -lh "$VIDEO_LBL"
ls -lh "$GRID_OUT" 2>&1 || true
