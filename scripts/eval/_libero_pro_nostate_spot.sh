#!/usr/bin/env bash
# Spot-check the no-state pi0 (continue-finetuned from v044) on 4 libero-pro
# perturbation suites (lan / object / swap / task).  1 task × 2 ep per suite,
# server saves videos so we can eyeball if perturbations land + if policy
# is trying.
#
# Uses port 8001 to avoid colliding with any other server on 8000 (e.g. the
# concurrent full-eval job 9431825 on a different node).
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
LEROBOT_NOSTATE_ROOT=/scratch/wl2707/research/robotics/lerobot-no-state

POLICY_PATH=/scratch/wl2707/research/robotics/lerobot-no-state/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120/checkpoints/020000/pretrained_model
: "${PORT:=8001}"

SUITES=(libero_spatial_lan libero_spatial_object libero_spatial_swap libero_spatial_task)
VIDEO_DIR="$HARNESS_ROOT/results/nostate_spot_videos"
SERVER_LOG=/scratch/wl2707/research/logs/nostate_spot_server.log

# Make the server pick up the no-state modeling_pi0.py.
export PYTHONPATH="${LEROBOT_NOSTATE_ROOT}/src:${PYTHONPATH:-}"
export POLICY_PATH PORT

cd "$LEROBOT_ROOT"
mkdir -p "$VIDEO_DIR"
rm -f "$VIDEO_DIR"/*.mp4 2>/dev/null
rm -f "$HARNESS_ROOT/results/"*_shard*of1.json* \
      "$HARNESS_ROOT/results/"shard_*.log \
      "$HARNESS_ROOT/results/"merged.json 2>/dev/null

nohup bash scripts/eval/run_lerobot_server.sh \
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
  cfg_rel="configs/_nostate_spot_${suite}.yaml"
  cat > "$HARNESS_ROOT/$cfg_rel" <<EOF
server:
  url: "ws://localhost:$PORT"
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero_pro.benchmark:LIBEROProBenchmark"
    name: nostate_spot_${suite}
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
    > /scratch/wl2707/research/logs/nostate_spot_${suite}.log 2>&1 \
    || echo "[warn] $suite exited non-zero"
  rm -f "$HARNESS_ROOT/$cfg_rel"
done

kill "$SP_PID" 2>/dev/null || true
sleep 2

echo
echo "==== success per suite ===="
for s in "${SUITES[@]}"; do
  log="/scratch/wl2707/research/logs/nostate_spot_${s}.log"
  chmod u+rw "$log" 2>/dev/null
  printf "  %s: " "$s"
  grep "Overall" "$log" 2>/dev/null | tail -1
done

echo "==== videos ===="
ls -lh "$VIDEO_DIR"
