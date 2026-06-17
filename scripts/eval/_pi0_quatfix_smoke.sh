#!/usr/bin/env bash
# Test 1: pi0 v044 on libero_pro spatial_lan, 1 task × 3 ep, WITH quat_no_antipodal=true
# Test 2: pi0 v044 on yz_heatmap 4 cells × 1 suite × 3 ep, WITH quat_no_antipodal=true
# Goal: see if numbers jump compared to the broken-baseline results.

set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

rm -f /tmp/robosuite.log 2>/dev/null || true

# Start server
export POLICY_PATH=lerobot/pi0_libero_finetuned_v044
export PORT=8000 NUM_SHARDS=1 MAX_BATCH_SIZE=4 MAX_WAIT_TIME=0.05
SERVER_LOG=/scratch/wl2707/research/logs/quatfix_smoke_server.log
nohup bash scripts/eval/run_lerobot_server.sh > "$SERVER_LOG" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
echo "[info] server pid=$SP node=$(hostname)"

for i in $(seq 1 180); do
  python -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null && { echo "[server up after ${i}×2s]"; break; }
  kill -0 $SP 2>/dev/null || { echo "[fatal] server died"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 2
done

# === TEST 1: libero-pro spatial_lan ===
echo
echo "============================================"
echo "  TEST 1: libero-pro spatial_lan (quatfix)"
echo "============================================"
cat > /scratch/wl2707/research/robotics/vla-evaluation-harness/configs/_quatfix_pro.yaml <<EOF
server: {url: "ws://localhost:8000"}
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero_pro.benchmark:LIBEROProBenchmark"
    name: pi0_quatfix_pro_spatial_lan
    mode: sync
    episodes_per_task: 3
    max_tasks: 2
    params:
      suite: libero_spatial_lan
      seed: 7
      num_steps_wait: 10
      quat_no_antipodal: true
EOF
export RESULTS_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/_quatfix_pro_test
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*.json{,.lock} 2>/dev/null || true
BIND_HARNESS_SRC=1 bash scripts/eval/run_libero_apptainer_sharded.sh \
  libero-pro configs/_quatfix_pro.yaml 1
echo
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
            print(f'  {tk.get(\"task\",\"\")[:55]}  ep{e.get(\"episode_id\")} steps={e.get(\"steps\")} success={e[\"metrics\"][\"success\"]}')
print(f'LIBERO-PRO spatial_lan: {S}/{T} = {S/T*100 if T else 0:.0f}%')
"

# === TEST 2: yz heatmap (LIBEROBasePerturbBenchmark already supports flag) ===
echo
echo "============================================"
echo "  TEST 2: yz heatmap 4 cells (quatfix)"
echo "============================================"
cat > /scratch/wl2707/research/robotics/vla-evaluation-harness/configs/_quatfix_yz.yaml <<EOF
server: {url: "ws://localhost:8000"}
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.base_perturb_benchmark:LIBEROBasePerturbBenchmark"
    name: yz_dy0_dz0_qfix
    mode: sync
    episodes_per_task: 3
    max_tasks: 1
    params: {suite: libero_spatial, seed: 7, num_steps_wait: 10, base_dx: 0.0, base_dy: 0.0,  base_dz: 0.0,  shift_body: robot0_link0, quat_no_antipodal: true}
  - benchmark: "vla_eval.benchmarks.libero.base_perturb_benchmark:LIBEROBasePerturbBenchmark"
    name: yz_dyp1_dz0p05_qfix
    mode: sync
    episodes_per_task: 3
    max_tasks: 1
    params: {suite: libero_spatial, seed: 7, num_steps_wait: 10, base_dx: 0.0, base_dy: 0.1,  base_dz: 0.05, shift_body: robot0_link0, quat_no_antipodal: true}
  - benchmark: "vla_eval.benchmarks.libero.base_perturb_benchmark:LIBEROBasePerturbBenchmark"
    name: yz_dym1_dz0p1_qfix
    mode: sync
    episodes_per_task: 3
    max_tasks: 1
    params: {suite: libero_spatial, seed: 7, num_steps_wait: 10, base_dx: 0.0, base_dy: -0.1, base_dz: 0.1,  shift_body: robot0_link0, quat_no_antipodal: true}
  - benchmark: "vla_eval.benchmarks.libero.base_perturb_benchmark:LIBEROBasePerturbBenchmark"
    name: yz_dyp2_dz0p15_qfix
    mode: sync
    episodes_per_task: 3
    max_tasks: 1
    params: {suite: libero_spatial, seed: 7, num_steps_wait: 10, base_dx: 0.0, base_dy: 0.2,  base_dz: 0.15, shift_body: robot0_link0, quat_no_antipodal: true}
EOF
export RESULTS_DIR=/scratch/wl2707/research/robotics/vla-evaluation-harness/results/_quatfix_yz_test
mkdir -p "$RESULTS_DIR"
rm -f "$RESULTS_DIR"/*_shard*.json{,.lock} 2>/dev/null || true
BIND_HARNESS_SRC=1 bash scripts/eval/run_libero_apptainer_sharded.sh \
  libero configs/_quatfix_yz.yaml 1
echo
python3 -c "
import json, pathlib
root = pathlib.Path('$RESULTS_DIR')
for f in sorted(root.glob('*_shard*of1.json')):
    d=json.load(open(f))
    s=t=0
    for tk in d.get('tasks',[]):
        for e in tk.get('episodes',[]):
            t+=1
            if e.get('metrics',{}).get('success'): s+=1
    print(f'  {d.get(\"benchmark\"):<35}  {s}/{t}')
"
