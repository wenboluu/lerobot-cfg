#!/bin/bash
#SBATCH --job-name=pi0-harness-quat-fix
#SBATCH --output=/scratch/wl2707/research/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/logs/%x_%j.err
#SBATCH --time=00:45:00
#SBATCH --account=torch_pr_63_tandon_advanced
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|h200"
#SBATCH --mem=64G

# Verify the axis-angle antipodal-normalization fix:
# Run pi0 v044 via vla-harness on STANDARD libero_spatial with
# quat_no_antipodal=true. Expected: ~68% (matching lerobot-eval).
# Without fix we got 17% on a small 6-ep sanity.
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

CFG=/scratch/wl2707/research/robotics/vla-evaluation-harness/configs/_pi0_libero_quat_fix.yaml
cat > "$CFG" <<EOF
server: {url: "ws://localhost:8000"}
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    name: pi0_quat_fix_test
    mode: sync
    episodes_per_task: 3
    max_tasks: 5
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
      quat_no_antipodal: true     # ← THE FIX
EOF

# Clean stale robosuite log (sometimes left behind by other users on shared nodes)
rm -f /tmp/robosuite.log 2>/dev/null || true

# Start server with bare pi0 v044
export POLICY_PATH=lerobot/pi0_libero_finetuned_v044
export PORT=8000 NUM_SHARDS=1 MAX_BATCH_SIZE=4 MAX_WAIT_TIME=0.05
SERVER_LOG=/scratch/wl2707/research/logs/${SLURM_JOB_NAME}_server_${SLURM_JOB_ID}.log
nohup bash scripts/eval/run_lerobot_server.sh > "$SERVER_LOG" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
echo "[info] server pid=$SP node=$(hostname)"

for i in $(seq 1 180); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}×2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

export RESULTS_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/pi0_quat_fix_test
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*.json{,.lock} 2>/dev/null || true

bash scripts/eval/run_libero_apptainer_sharded.sh libero configs/_pi0_libero_quat_fix.yaml 1

echo
echo "[tally]"
python3 -c "
import json, pathlib
root = pathlib.Path('$RESULTS_DIR')
S=T=0
for f in sorted(root.glob('*_shard*of1.json')):
    d=json.load(open(f))
    for tk in d.get('tasks',[]):
        for e in tk.get('episodes',[]):
            T+=1
            if e.get('metrics',{}).get('success'): S+=1
            print(f'  {tk.get(\"task\",\"\")[:60]}  ep{e.get(\"episode_id\")}  success={e[\"metrics\"][\"success\"]}  steps={e.get(\"steps\")}  fail={e.get(\"failure_reason\")}')
print(f'OVERALL  {S}/{T}  {S/T*100 if T else 0:.0f}%')
"
