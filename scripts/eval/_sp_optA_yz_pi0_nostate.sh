#!/usr/bin/env bash
# Option A yz-sweep for the **pi0 no-state continue-FT** ckpt.
#
# Clone of _sp_optA_sweep_yz.sh with these deltas:
#   - POLICY_PATH defaults to pi0 no-state-from-v044 020000 ckpt
#   - PYTHONPATH preprended with lerobot-no-state/src so the server uses
#     the patched modeling_pi0.py (state-token block commented out)
#   - Output dirs use the `sp_optA_yz_pi0nostate_*` prefix so we don't
#     clobber the pi05 grid in `sp_optA_yz_*`
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${PORT:=8000}"
: "${POLICY_PATH:=${LEROBOT_NOSTATE_ROOT}/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120/checkpoints/020000/pretrained_model}"
DY_VALS=(-0.2 -0.1 0.0 0.1 0.2)
DZ_VALS=(0.2 0.15 0.1 0.05 0.0)

PREFIX=sp_optA_yz_pi0nostate
VIDEO_RAW="$HARNESS_ROOT/results/${PREFIX}_raw"
VIDEO_LBL="$HARNESS_ROOT/results/${PREFIX}_labeled"
GRID_OUT="$HARNESS_ROOT/results/${PREFIX}_grid.mp4"
SERVER_LOG=/scratch/wl2707/research/logs/${PREFIX}_server.log
FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg

# Server must use the no-state-patched modeling_pi0.py
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
export POLICY_PATH PORT

cd "$LEROBOT_ROOT"
mkdir -p "$VIDEO_LBL"
rm -rf "$VIDEO_RAW"; mkdir -p "$VIDEO_RAW"

nohup bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_RAW" \
  > "$SERVER_LOG" 2>&1 < /dev/null &
SP_PID=$!
echo "[info] server pid=$SP_PID log=$SERVER_LOG policy=$POLICY_PATH"
trap 'kill "$SP_PID" 2>/dev/null || true; wait "$SP_PID" 2>/dev/null || true' EXIT INT TERM

for i in $(seq 1 90); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[info] server listening :$PORT after $((i*2))s"; break
  fi
  kill -0 "$SP_PID" 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

slug() {
  local v="$1"; v="${v//./p}"; v="${v//-/m}"; echo "$v"
}

declare -a labeled_files
total=$(( ${#DY_VALS[@]} * ${#DZ_VALS[@]} ))
idx=0
for dz in "${DZ_VALS[@]}"; do
  for dy in "${DY_VALS[@]}"; do
    idx=$((idx + 1))
    dy_slug=$(slug "$dy")
    dz_slug=$(slug "$dz")
    cell_name="dy${dy_slug}_dz${dz_slug}"
    cfg_rel="configs/_${PREFIX}_${cell_name}.yaml"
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
      base_dx: 0.0
      base_dy: $dy
      base_dz: $dz
      shift_body: robot0_link0
EOF
    printf '\n[cell %02d/%02d] dy=%s dz=%s\n' "$idx" "$total" "$dy" "$dz"
    BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS=1 \
      bash scripts/eval/run_libero_apptainer_sharded.sh libero "$cfg_rel" 1 \
      > /scratch/wl2707/research/logs/${PREFIX}_cell_${cell_name}.log 2>&1 \
      || echo "[warn] cell $cell_name exited non-zero"

    newest=$(ls -t "$VIDEO_RAW"/*.mp4 2>/dev/null | head -1)
    if [[ -z "$newest" ]]; then
      echo "[skip] no video for $cell_name"
      labeled_files+=("MISSING")
      rm -f "$HARNESS_ROOT/$cfg_rel"
      continue
    fi
    label="pi0-nostate dy=$dy dz=$dz"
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

kill "$SP_PID" 2>/dev/null || true
sleep 2

# Build 5x5 contact sheet.
inputs=()
maps=""
i=0
for f in "${labeled_files[@]}"; do
  [[ "$f" == "MISSING" ]] && continue
  inputs+=(-i "$f")
  maps+="[${i}:v]"
  i=$((i + 1))
done

build_layout() {
  local cols=5 rows=5 i j out=""
  for ((j=0; j<rows; j++)); do
    for ((i=0; i<cols; i++)); do
      [[ -n "$out" ]] && out+="|"
      local x="0"
      if [[ $i -gt 0 ]]; then x="w0"; for ((k=1;k<i;k++)); do x+="+w$k"; done; fi
      local y="0"
      if [[ $j -gt 0 ]]; then y="h0"; for ((k=1;k<j;k++)); do y+="+h$k"; done; fi
      out+="${x}_${y}"
    done
  done
  echo "$out"
}
layout=$(build_layout)

echo
echo "==== building grid → $GRID_OUT ===="
"$FFMPEG" -y "${inputs[@]}" \
  -filter_complex "${maps}xstack=inputs=$i:layout=$layout:shortest=0,format=yuv420p[grid]" \
  -map "[grid]" \
  -c:v libx264 -preset veryfast -crf 23 \
  "$GRID_OUT" > /scratch/wl2707/research/logs/${PREFIX}_grid_ffmpeg.log 2>&1 \
  && echo "[ok] $GRID_OUT" \
  || { echo "[fail] xstack — see /scratch/wl2707/research/logs/${PREFIX}_grid_ffmpeg.log"; }

ls -lh "$GRID_OUT" 2>&1 || true
