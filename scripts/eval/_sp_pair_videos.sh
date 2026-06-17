#!/usr/bin/env bash
# End-to-end helper: produce 5 side-by-side (baseline | perturbed) mp4
# pairs so the user can visually verify the spatial-perturb is shifting the
# target object as expected.
#
# Pipeline:
#   1. Wipe and recreate output dir.
#   2. Start LeRobot server (PORT=8000) with --save_videos pointed at it.
#   3. Run baseline cell: dx=0, dy=0, max_tasks=N (default 5), 1 ep/task.
#   4. Run perturbed cell: dx, dy = $DX, $DY (default -0.2, -0.2), same N.
#   5. Kill server.
#   6. For each task, find the two videos (oldest = baseline, newest =
#      perturbed) and ffmpeg-hstack them.  Result: $PAIR_DIR/<task>.mp4
#
# Env overrides:
#   DX, DY              perturbation in step 4 (default -0.2, -0.2)
#   MAX_TASKS           number of tasks to pair (default 5)
#   PORT                server port (default 8000)
#   POLICY_PATH         model id (default lerobot/pi05_libero_finetuned)
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${DX:=-0.2}"
: "${DY:=-0.2}"
: "${MAX_TASKS:=5}"
: "${PORT:=8000}"
: "${POLICY_PATH:=lerobot/pi05_libero_finetuned}"

VIDEO_DIR="$HARNESS_ROOT/results/sp_pair_raw_videos"
PAIR_DIR="$HARNESS_ROOT/results/sp_pair_videos"
LOG=/scratch/wl2707/research/logs/sp_pair.log

cd "$LEROBOT_ROOT"

mkdir -p "$PAIR_DIR"
rm -rf "$VIDEO_DIR"
mkdir -p "$VIDEO_DIR"
echo "[info] wiped $VIDEO_DIR, ready for fresh videos"

# 1. Start the server.
SERVER_LOG=/scratch/wl2707/research/logs/sp_pair_server.log
POLICY_PATH="$POLICY_PATH" PORT="$PORT" nohup \
  bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_DIR" \
  > "$SERVER_LOG" 2>&1 < /dev/null &
SP_PID=$!
echo "[info] server pid=$SP_PID log=$SERVER_LOG"

cleanup() {
  kill "$SP_PID" 2>/dev/null || true
  wait "$SP_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for the server.
for i in $(seq 1 90); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[info] server listening :$PORT after $((i*2))s"
    break
  fi
  kill -0 "$SP_PID" 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# Helper: write a per-cell YAML.
make_cfg() {
  local name="$1" dx="$2" dy="$3" cfg_rel
  cfg_rel="configs/_sp_pair_${name}.yaml"
  cat > "$HARNESS_ROOT/$cfg_rel" <<EOF
server:
  url: "ws://localhost:$PORT"
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.spatial_perturb_benchmark:LIBEROSpatialPerturbBenchmark"
    mode: sync
    episodes_per_task: 1
    max_tasks: $MAX_TASKS
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
      obj_dx: $dx
      obj_dy: $dy
EOF
  echo "$cfg_rel"
}

run_cell() {
  local label="$1" cfg_rel="$2"
  echo "[$label] config=$cfg_rel"
  BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS=4 \
    bash scripts/eval/run_libero_apptainer_sharded.sh \
         libero "$cfg_rel" 4 \
    > "/scratch/wl2707/research/logs/sp_pair_$label.log" 2>&1
}

# 2. Baseline.
cfg_b=$(make_cfg "baseline" "0.0" "0.0")
t0=$(date +%s.%N)
run_cell "baseline" "$cfg_b"
ts_baseline_end=$(date +%s)
t1=$(date +%s.%N)
echo "[info] baseline wall = $(python -c "print(f'{$t1 - $t0:.1f}')")s"

sleep 2  # ensure mtime separation

# 3. Perturbed.
cfg_p=$(make_cfg "perturbed" "$DX" "$DY")
t2=$(date +%s.%N)
run_cell "perturbed" "$cfg_p"
t3=$(date +%s.%N)
echo "[info] perturbed wall = $(python -c "print(f'{$t3 - $t2:.1f}')")s"

# Kill server before pairing (no need anymore).
kill "$SP_PID" 2>/dev/null || true
sleep 2

# 4. Pair up videos by task name + mtime.
echo "[info] ts_baseline_end=$ts_baseline_end"
ls -la "$VIDEO_DIR" | head -30

# For each .mp4, extract task slug (everything before the last '_<hash>.mp4').
# Group by task slug → 2 videos (one baseline, one perturbed) per task; the
# older one (mtime < ts_baseline_end) is baseline, newer is perturbed.
declare -A baseline_by_task
declare -A perturbed_by_task
for f in "$VIDEO_DIR"/*.mp4; do
  [[ -f "$f" ]] || continue
  fname=$(basename "$f")
  # task slug = filename minus the trailing _<hash>.mp4
  slug="${fname%_*.mp4}"
  mtime=$(stat -c %Y "$f")
  if (( mtime <= ts_baseline_end )); then
    baseline_by_task[$slug]="$f"
  else
    perturbed_by_task[$slug]="$f"
  fi
done

# 5. ffmpeg hstack each pair with a label.
FFMPEG=/scratch/wl2707/miniforge3/envs/lerobot/bin/ffmpeg

ok=0
fail=0
for slug in "${!baseline_by_task[@]}"; do
  base="${baseline_by_task[$slug]}"
  pert="${perturbed_by_task[$slug]:-}"
  if [[ -z "$pert" ]]; then
    echo "[skip] $slug has no perturbed pair"
    continue
  fi
  out="$PAIR_DIR/${slug}.mp4"
  # hstack with a top label (using drawtext if available; otherwise plain hstack).
  if "$FFMPEG" -y -i "$base" -i "$pert" \
      -filter_complex "[0:v]drawtext=text='baseline (dx=0,dy=0)':x=5:y=5:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.5[a];[1:v]drawtext=text='perturbed (dx=$DX,dy=$DY)':x=5:y=5:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.5[b];[a][b]hstack" \
      -c:v libx264 -preset veryfast -crf 23 "$out" \
      > /dev/null 2>&1; then
    ok=$((ok+1))
    echo "[ok] $out"
  else
    # Retry without drawtext (font missing).
    if "$FFMPEG" -y -i "$base" -i "$pert" -filter_complex "hstack" -c:v libx264 -preset veryfast -crf 23 "$out" \
        > /dev/null 2>&1; then
      ok=$((ok+1))
      echo "[ok-plain] $out"
    else
      fail=$((fail+1))
      echo "[fail] $out"
    fi
  fi
done

echo
echo "==== done: $ok paired, $fail failed ===="
ls -la "$PAIR_DIR"
