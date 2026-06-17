#!/usr/bin/env bash
# Simpler vla-harness dump: rely on temp-patched modeling_pi0.py (sys.exit on first dump).
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

export DUMP_PI0_PATH=/scratch/wl2707/research/robotics/lerobot/outputs/analysis/pi0_batch_dump/vla_harness_batch.pkl
mkdir -p $(dirname "$DUMP_PI0_PATH")

POLICY_PATH=lerobot/pi0_libero_finetuned_v044 PORT=8000 NUM_SHARDS=1 \
  MAX_BATCH_SIZE=1 MAX_WAIT_TIME=0.05 \
  nohup bash scripts/eval/run_lerobot_server.sh > /tmp/_dump2_server.log 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
echo "[info] server pid=$SP"

for i in $(seq 1 240); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}×2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -40 /tmp/_dump2_server.log; exit 1; }
  sleep 2
done

CFG=/scratch/wl2707/research/robotics/vla-evaluation-harness/configs/_dump_pi0_one.yaml
cat > "$CFG" <<EOF
server: {url: "ws://localhost:8000"}
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    name: dump_pi0_one
    mode: sync
    episodes_per_task: 1
    max_tasks: 1
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
EOF

export RESULTS_DIR=/tmp/_dump_pi0_one_results
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*.json{,.lock} 2>/dev/null || true

# Pass the DUMP_PI0_PATH env into the server's environment via apptainer bind.
# Actually our patch is inside modeling_pi0.py so the server inherits the env.
bash scripts/eval/run_libero_apptainer_sharded.sh libero configs/_dump_pi0_one.yaml 1 \
  || echo "[note] server should have exited after dump"

echo
echo "=== dump result ==="
ls -lh "$DUMP_PI0_PATH" 2>/dev/null || echo "[fail] no dump"
echo
echo "=== server log tail ==="
tail -10 /tmp/_dump2_server.log 2>/dev/null
