#!/usr/bin/env bash
# Build the 5x5 inspection grid from already-labeled optA sweep videos.
# Expects 25 mp4s in $HARNESS/results/sp_optA_sweep_labeled/ named
# dx{Slug}_dy{Slug}.mp4 where Slug uses 'p' for '.' and 'm' for '-'.
set -eo pipefail

HARNESS=/scratch/wl2707/research/robotics/vla-evaluation-harness
VIDEO_LBL="$HARNESS/results/sp_optA_sweep_labeled"
GRID_OUT="$HARNESS/results/sp_optA_sweep_grid.mp4"
FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg

# Same row-major order the sweep used.
DX_VALS=(-0.2 -0.1 0.0 0.1 0.2)
DY_VALS=(0.2 0.1 0.0 -0.1 -0.2)

slug() {
  local v="$1"; v="${v//./p}"; v="${v//-/m}"; echo "$v"
}

inputs=()
maps=""
i=0
for dy in "${DY_VALS[@]}"; do
  for dx in "${DX_VALS[@]}"; do
    f="$VIDEO_LBL/dx$(slug "$dx")_dy$(slug "$dy").mp4"
    if [[ ! -f "$f" ]]; then
      echo "[warn] missing $f"
      continue
    fi
    inputs+=(-i "$f")
    maps+="[${i}:v]"
    i=$((i + 1))
  done
done

# Build a 5x5 layout (256x256 tiles).
build_layout() {
  local cols=5 rows=5 i j out=""
  for ((j=0; j<rows; j++)); do
    for ((i=0; i<cols; i++)); do
      [[ -n "$out" ]] && out+="|"
      local x="0"
      if [[ $i -gt 0 ]]; then
        x="w0"
        for ((k=1; k<i; k++)); do x+="+w$k"; done
      fi
      local y="0"
      if [[ $j -gt 0 ]]; then
        y="h0"
        for ((k=1; k<j; k++)); do y+="+h$k"; done
      fi
      out+="${x}_${y}"
    done
  done
  echo "$out"
}
layout=$(build_layout)

echo "[info] 25 inputs, layout=$layout"
"$FFMPEG" -y "${inputs[@]}" \
  -filter_complex "${maps}xstack=inputs=$i:layout=$layout:shortest=0,format=yuv420p[grid]" \
  -map "[grid]" \
  -c:v libx264 -preset veryfast -crf 23 \
  "$GRID_OUT"
ls -lh "$GRID_OUT"
