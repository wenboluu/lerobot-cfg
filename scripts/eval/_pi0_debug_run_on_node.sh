#!/usr/bin/env bash
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot

# OUR finetuned with-state ckpt (the one that scored 5/800 on libero-pro 50ep)
CKPT=/scratch/wl2707/research/robotics/lerobot/outputs/train/pi0_libero_with_state_from_v044_2026-05-23_0140/checkpoints/020000/pretrained_model
export POLICY_PATH="$CKPT"
export PORT=8000 NUM_SHARDS=1 MAX_BATCH_SIZE=4 MAX_WAIT_TIME=0.05 MUJOCO_GL=egl
echo "[info] POLICY_PATH=$POLICY_PATH"
echo "[info] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"

SERVER_LOG=/scratch/wl2707/research/logs/pi0-debug-server.log
nohup bash scripts/eval/run_lerobot_server.sh > "$SERVER_LOG" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 180); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}x2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

export RESULTS_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/pi0_debug
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*of1.json{,.lock} 2>/dev/null || true

echo "[info] running 10 ep eval ..."
bash scripts/eval/run_libero_apptainer_sharded.sh \
     libero configs/_pi0_debug_libero_spatial.yaml 1

echo "[info] === tally ==="
python3 -c "
import json, pathlib
root = pathlib.Path('$RESULTS_DIR')
for f in sorted(root.glob('*_shard*of1.json')):
    d = json.load(open(f))
    for tk in d.get('tasks',[]):
        for e in tk.get('episodes',[]):
            print(f'  task=\"{tk.get(\"task\")[:50]}\" ep={e.get(\"episode_id\")} success={e[\"metrics\"][\"success\"]} steps={e.get(\"steps\")} fail={e.get(\"failure_reason\")}')
"
