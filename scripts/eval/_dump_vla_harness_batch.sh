#!/usr/bin/env bash
# Dump the batch dict that vla-harness's LeRobotModelServer feeds to pi0 on first call.
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

export DUMP_PI0_PATH=/scratch/wl2707/research/robotics/lerobot/outputs/analysis/pi0_batch_dump/vla_harness_batch.pkl
mkdir -p $(dirname "$DUMP_PI0_PATH")

# Patch must be loaded INSIDE the server process. The cleanest way:
# write a wrapper that runs run_lerobot_server.sh's python invocation
# with the patcher loaded via PYTHONPATH and a sitecustomize.py shim.
# Actually, simplest: just edit the server entrypoint to inject the patch.

# The server is launched by run_lerobot_server.sh which calls vla_eval CLI.
# Inject by wrapping the server command. The model server has a `_load_model`
# that creates the policy. After that, select_action gets called on each
# benchmark observation. We patch BEFORE _load_model so the patch is in place.

# Easiest: write a tiny pre-import shim and chain it via PYTHONPATH .pth file.
SHIM_DIR=/tmp/_dump_pi0_shim
mkdir -p "$SHIM_DIR"
cat > "$SHIM_DIR/sitecustomize.py" <<'PYEOF'
import os
if os.environ.get("DUMP_PI0_PATH"):
    try:
        import sys
        sys.path.insert(0, '/scratch/wl2707/research/robotics/lerobot/scripts/eval')
        import _dump_pi0_first_call  # monkey-patch installs here
    except Exception as e:
        print(f"[DUMP_PI0 shim] failed to install patch: {e}")
PYEOF

# Start server with shim
SERVER_LOG=/tmp/_dump_vla_harness_server.log
PYTHONPATH="$SHIM_DIR:${PYTHONPATH:-}" \
  POLICY_PATH=lerobot/pi0_libero_finetuned_v044 PORT=8000 NUM_SHARDS=1 \
  MAX_BATCH_SIZE=1 MAX_WAIT_TIME=0.05 \
  nohup bash scripts/eval/run_lerobot_server.sh > "$SERVER_LOG" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
echo "[info] server pid=$SP log=$SERVER_LOG"

for i in $(seq 1 240); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}×2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -40 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# Tiny harness config: 1 task × 1 ep on libero_spatial
CFG_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/configs
cat > "$CFG_DIR/_dump_pi0_one.yaml" <<EOF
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

bash scripts/eval/run_libero_apptainer_sharded.sh libero configs/_dump_pi0_one.yaml 1 \
  || echo "[note] expected: server dies after dump"

echo
echo "[done] check $DUMP_PI0_PATH"
ls -lh "$DUMP_PI0_PATH" 2>/dev/null || echo "[fail] dump file not created"
tail -10 "$SERVER_LOG"
