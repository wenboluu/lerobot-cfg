#!/usr/bin/env bash
# Helper: run the spatial-perturb sweep against the dev server on PORT=8001.
# Call modes:
#   _sp_sweep_helper.sh single                  # run libero_spatial_perturb_smoke.yaml once
#   _sp_sweep_helper.sh full                    # full 5x5 sweep via run_libero_spatial_perturb_sweep.sh
#   _sp_sweep_helper.sh cell <dx> <dy>          # one custom (dx, dy) cell, 1 task x 2 ep
#
# Env overrides:
#   PORT (default 8001)
#   NUM_SHARDS (default 4 for single/cell, 8 for full)
set -eo pipefail

LEROBOT_ROOT=/scratch/wl2707/research/robotics/lerobot
HARNESS_ROOT=/scratch/wl2707/research/robotics/vla-evaluation-harness
PORT="${PORT:-8001}"

cd "$LEROBOT_ROOT"

mode="${1:?usage: $0 single|full|cell [dx dy]}"
case "$mode" in
  single)
    NUM_SHARDS="${NUM_SHARDS:-2}"
    BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS="$NUM_SHARDS" \
      bash scripts/eval/run_libero_apptainer_sharded.sh \
           libero configs/libero_spatial_perturb_smoke.yaml "$NUM_SHARDS"
    ;;
  full)
    NUM_SHARDS="${NUM_SHARDS:-8}"
    BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS="$NUM_SHARDS" \
      bash scripts/eval/run_libero_spatial_perturb_sweep.sh
    ;;
  cell)
    dx="${2:?usage: $0 cell <dx> <dy>}"
    dy="${3:?usage: $0 cell <dx> <dy>}"
    NUM_SHARDS="${NUM_SHARDS:-2}"
    # generate temp yaml
    slug="dx${dx//./p}_dy${dy//./p}"
    slug="${slug//-/m}"
    cfg_rel="configs/_sp_cell_${slug}.yaml"
    cat > "$HARNESS_ROOT/$cfg_rel" <<EOF
server:
  url: "ws://localhost:$PORT"
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.spatial_perturb_benchmark:LIBEROSpatialPerturbBenchmark"
    mode: sync
    episodes_per_task: 2
    max_tasks: 1
    params:
      suite: libero_spatial
      seed: 7
      num_steps_wait: 10
      obj_dx: $dx
      obj_dy: $dy
EOF
    BIND_HARNESS_SRC=1 PORT="$PORT" NUM_SHARDS="$NUM_SHARDS" \
      bash scripts/eval/run_libero_apptainer_sharded.sh libero "$cfg_rel" "$NUM_SHARDS"
    rm -f "$HARNESS_ROOT/$cfg_rel"
    ;;
  *)
    echo "unknown mode: $mode" >&2
    exit 2
    ;;
esac
