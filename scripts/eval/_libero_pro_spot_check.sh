#!/usr/bin/env bash
# Quick spot-check on the libero-pro perturbation suites that gave 0% on the
# full eval (lan / object / swap).  1 task × 2 ep per suite, server saves
# videos so we can eyeball whether the perturbation reaches the policy and
# whether the policy is actually trying.
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness

: "${POLICY_PATH:=lerobot/pi0_libero_finetuned_v044}"
: "${PORT:=8000}"

SUITES=(libero_spatial_lan libero_spatial_object libero_spatial_swap libero_spatial_task)
VIDEO_DIR="$HARNESS_ROOT/results/libero_pro_spotcheck_videos"
SERVER_LOG=/scratch/wl2707/research/logs/libero_pro_spotcheck_server.log

cd "$LEROBOT_ROOT"
mkdir -p "$VIDEO_DIR"
rm -f "$VIDEO_DIR"/*.mp4 2>/dev/null
rm -f "$HARNESS_ROOT/results/"*_shard*of1.json* "$HARNESS_ROOT/results/"shard_*.log "$HARNESS_ROOT/results/"merged.json 2>/dev/null

POLICY_PATH="$POLICY_PATH" PORT="$PORT" nohup \
  bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir "$VIDEO_DIR" \
  > "$SERVER_LOG" 2>&1 < /dev/null &
SP_PID=$!
echo "[info] server pid=$SP_PID"
trap 'kill "$SP_PID" 2>/dev/null || true; wait "$SP_PID" 2>/dev/null || true' EXIT INT TERM

for i in $(seq 1 90); do
  if python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',$PORT)); sys.exit(0)" 2>/dev/null; then
    echo "[info] server listening :$PORT after $((i*2))s"; break
  fi
  kill -0 "$SP_PID" 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

for suite in "${SUITES[@]}"; do
  cfg_rel="configs/_libero_pro_spot_${suite}.yaml"
  cat > "$HARNESS_ROOT/$cfg_rel" <<EOF
server:
  url: "ws://localhost:$PORT"
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero_pro.benchmark:LIBEROProBenchmark"
    name: spot_${suite}
    mode: sync
    episodes_per_task: 2
    max_tasks: 1
    params:
      suite: $suite
      seed: 7
      num_steps_wait: 10
EOF
  echo "[suite] $suite"
  BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS=1 \
    bash scripts/eval/run_libero_apptainer_sharded.sh libero-pro "$cfg_rel" 1 \
    > /scratch/wl2707/research/logs/libero_pro_spot_${suite}.log 2>&1 \
    || echo "[warn] $suite exited non-zero"
  rm -f "$HARNESS_ROOT/$cfg_rel"
done

kill "$SP_PID" 2>/dev/null || true
sleep 2

echo
echo "==== videos ===="
ls -lh "$VIDEO_DIR"
echo
echo "==== per-suite success ===="
for s in "${SUITES[@]}"; do
  log="/scratch/wl2707/research/logs/libero_pro_spot_${s}.log"
  chmod u+rw "$log" 2>/dev/null
  result=$(grep "Overall" "$log" 2>/dev/null | tail -1)
  echo "  $s: $result"
done
