#!/usr/bin/env bash
# Label the 8 spot-check videos by suite name and tile them into a 4x2 grid
# (rows = suites lan/object/swap/task, cols = ep0/ep1).
set -eo pipefail

VDIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/libero_pro_spotcheck_videos
LDIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/libero_pro_spotcheck_labeled
GRID=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/libero_pro_spotcheck_grid.mp4
FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg

mkdir -p "$LDIR"
rm -f "$LDIR"/*.mp4 2>/dev/null

# Order videos by mtime; first 2 = lan, next 2 = object, next 2 = swap, last 2 = task.
mapfile -t raws < <(ls -t -r "$VDIR"/*.mp4)
suites=(lan lan object object swap swap task task)
ep=(0 1 0 1 0 1 0 1)

labeled=()
for i in "${!raws[@]}"; do
  suite="${suites[$i]}"; e="${ep[$i]}"
  label="$suite ep$e"
  out="$LDIR/$(printf '%02d_%s_ep%s.mp4' "$i" "$suite" "$e")"
  "$FFMPEG" -y -i "${raws[$i]}" \
    -vf "drawtext=text='$label':x=5:y=5:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6" \
    -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p "$out" > /dev/null 2>&1 \
    || cp "${raws[$i]}" "$out"
  labeled+=("$out")
  echo "[ok] $out"
done

# 4-row x 2-col grid: rows = lan, object, swap, task; cols = ep0, ep1.
# Layout for 4x2 (8 inputs): w0=tile width. positions are (0,0),(w0,0),(0,h0),(w0,h0)...
inputs=()
maps=""
i=0
for f in "${labeled[@]}"; do
  inputs+=(-i "$f")
  maps+="[${i}:v]"
  i=$((i + 1))
done
layout="0_0|w0_0|0_h0|w0_h0|0_h0+h2|w0_h0+h2|0_h0+h2+h4|w0_h0+h2+h4"
"$FFMPEG" -y "${inputs[@]}" \
  -filter_complex "${maps}xstack=inputs=8:layout=$layout:shortest=0,format=yuv420p[grid]" \
  -map "[grid]" -c:v libx264 -preset veryfast -crf 23 \
  "$GRID" > /dev/null 2>&1 \
  && echo "[ok] $GRID" || echo "[fail] grid"

ls -lh "$GRID" 2>&1 || true
