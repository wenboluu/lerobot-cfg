#!/usr/bin/env bash
# Run N vla-eval shards inside ONE Apptainer container against the LeRobot
# model server at ws://localhost:$PORT.  All N processes share the host's
# network (so they reach the server) and a common /workspace/results volume.
# The LeRobot server's `max_batch_size > 1` will then batch their concurrent
# inference requests into a single GPU forward pass.
#
# Usage:
#   scripts/eval/run_libero_apptainer_sharded.sh <libero|libero-pro> [config-relative-path] [N]
#
# Env overrides:
#   NUM_SHARDS     (default: 4)
#   PORT           (default: 8000)
#   HARNESS        (default: external/vla-evaluation-harness)
#   RESULTS_DIR    (default: $HARNESS/results)
#   CONTAINERS_DIR (default: $HARNESS/containers)
#   LIBERO_PRO_MERGED (optional host dir with bddl_files/ and init_files/)
#
# Output:
#   Each shard writes {name}_shard{i}of{N}.json; then `vla-eval merge`
#   combines them into {name}.json.  Per-shard logs land in
#   $RESULTS_DIR/shard_{i}.log.
set -euo pipefail

suite="${1:?usage: $0 <libero|libero-pro> [config-relative-path] [N]}"
cfg_rel="${2:-}"
N="${3:-${NUM_SHARDS:-4}}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LEROBOT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

HARNESS="${HARNESS:-$LEROBOT_ROOT/external/vla-evaluation-harness}"
PORT="${PORT:-8000}"
RESULTS_DIR="${RESULTS_DIR:-$HARNESS/results}"
CONTAINERS_DIR="${CONTAINERS_DIR:-$HARNESS/containers}"

if [[ ! -d "$HARNESS" ]]; then
  cat >&2 <<EOF
error: HARNESS does not exist: $HARNESS

Set HARNESS=/path/to/vla-evaluation-harness, or initialize the submodule:
  git submodule update --init --recursive external/vla-evaluation-harness
EOF
  exit 1
fi

if [[ ! -d "$HARNESS/configs" ]]; then
  echo "error: missing harness configs directory: $HARNESS/configs" >&2
  exit 1
fi

case "$suite" in
  libero)
    sif="$CONTAINERS_DIR/vla-libero.sif"
    default_cfg="configs/libero_lerobot_smoke.yaml"
    ;;
  libero-pro)
    sif="$CONTAINERS_DIR/vla-libero-pro.sif"
    default_cfg="configs/libero_pro_lerobot_smoke.yaml"
    ;;
  *)
    echo "unknown suite: $suite (use 'libero' or 'libero-pro')" >&2
    exit 2
    ;;
esac

cfg_rel="${cfg_rel:-$default_cfg}"

mkdir -p "$RESULTS_DIR"

if [[ ! -f "$sif" ]]; then
  cat >&2 <<EOF
error: missing Apptainer image: $sif

Pull it first, for example:
  mkdir -p "$CONTAINERS_DIR"
  apptainer pull "$sif" docker://ghcr.io/allenai/vla-evaluation-harness/${suite}:latest
EOF
  exit 1
fi

# Clean up any stale shard result files from previous runs (the harness
# refuses to overwrite existing shard outputs).
stale=$(find "$RESULTS_DIR" -maxdepth 1 -name "*_shard*of${N}.json" -o -name "*_shard*.lock" 2>/dev/null || true)
if [[ -n "$stale" ]]; then
  echo "[info] removing stale shard files:"
  echo "$stale"
  find "$RESULTS_DIR" -maxdepth 1 \( -name "*_shard*of${N}.json" -o -name "*_shard*.lock" \) -delete
fi

# Bind the container's own libero config (host ~/.libero points to host env).
LIBERO_CFG_TMP=$(mktemp /tmp/libero_config.XXXXXX.yaml)
trap 'rm -f "$LIBERO_CFG_TMP"' EXIT
apptainer exec "$sif" cat /root/.libero/config.yaml > "$LIBERO_CFG_TMP"

cfg_in_container="/workspace/$cfg_rel"

# Inner shell: fan out N `vla-eval run` processes through conda, wait, merge.
# `apptainer exec` bypasses the image's `conda run -n libero vla-eval`
# ENTRYPOINT so we can run arbitrary bash here.
#
# Each shard retries up to MAX_SHARD_RETRIES=2 times if its `vla-eval run`
# exits non-zero (default symptom: first-episode EGL/mujoco SIGABRT). Between
# attempts we wipe that shard's in-progress files so the CLI starts fresh.
: "\${MAX_SHARD_RETRIES:=2}"
INNER=$(cat <<INNER_EOF
set -e
MAX_RETRIES=\${MAX_SHARD_RETRIES:-2}
pids=()
for i in \$(seq 0 $((N - 1))); do
  (
    attempt=0
    while : ; do
      # Clear stale lock/progress/log from a previous failed attempt (but NOT
      # any completed shard .json — those are the success marker we read on
      # the outer success check after vla-eval run exits).
      rm -f /workspace/results/*_shard\${i}of${N}.json.lock \
            /workspace/results/*_shard\${i}of${N}.progress \
            /workspace/results/shard_\${i}.log
      if conda run --no-capture-output -n libero vla-eval run \
            --no-docker \
            --config "$cfg_in_container" \
            --server-url "ws://localhost:$PORT" \
            --output-dir /workspace/results \
            --shard-id \$i --num-shards $N \
            > /workspace/results/shard_\${i}.log 2>&1
      then
        # success — verify at least one shard-json got written
        if ls /workspace/results/*_shard\${i}of${N}.json >/dev/null 2>&1; then
          [ \$attempt -gt 0 ] && echo "[retry] shard \$i succeeded on attempt \$((attempt+1))"
          break
        fi
      fi
      attempt=\$((attempt + 1))
      if [ \$attempt -gt \$MAX_RETRIES ]; then
        echo "[fatal] shard \$i failed after \$MAX_RETRIES retries; giving up"
        exit 1
      fi
      echo "[retry] shard \$i attempt \$attempt/\$MAX_RETRIES — retrying in 15s"
      sleep 15
    done
  ) &
  pids+=(\$!)
done
echo "[info] launched $N shards (pids=\${pids[*]}) with up to \$MAX_RETRIES retries each"
failed=0
for p in \${pids[@]}; do
  if ! wait \$p; then
    failed=\$((failed + 1))
  fi
done
echo "[info] shards complete, failed=\$failed"
if [ \$failed -gt 0 ]; then
  echo "[warn] \$failed shard(s) failed after all retries; results below may be partial"
fi
# Best-effort merge. Fails harmlessly when the config contains multiple
# benchmarks (vla-eval merge only understands one benchmark per call); we
# aggregate per-benchmark summaries ourselves from the per-shard JSONs.
conda run --no-capture-output -n libero vla-eval merge \
    "/workspace/results/*_shard*of$N.json" \
    -o /workspace/results/merged.json \
  || echo "[warn] vla-eval merge failed (expected for multi-benchmark configs); per-shard JSONs are intact"
INNER_EOF
)

set -x
# Extra LIBERO-Pro suites (swap/lang/task/object axes) can be overlaid from a
# host directory that contains bddl_files/ and init_files/. When omitted, the
# container's built-in LIBERO-Pro assets are used.
LIBERO_PRO_MERGED="${LIBERO_PRO_MERGED:-}"
LIBERO_PRO_IN_CONTAINER="/app/libero-pro/libero/libero"

# Optionally overlay the host's harness src/ on top of the container's
# installed copy.  Needed when developing new benchmark / runner modules on
# the host and you want them picked up without rebuilding the SIF.  Set
# BIND_HARNESS_SRC=1 to enable.
EXTRA_BINDS=()
if [[ "${BIND_HARNESS_SRC:-0}" == "1" ]]; then
  EXTRA_BINDS+=( --bind "$HARNESS/src:/workspace/src:ro" )
  echo "[info] BIND_HARNESS_SRC=1: overlaying $HARNESS/src onto container /workspace/src"
fi

if [[ -n "$LIBERO_PRO_MERGED" ]]; then
  if [[ ! -d "$LIBERO_PRO_MERGED/bddl_files" || ! -d "$LIBERO_PRO_MERGED/init_files" ]]; then
    echo "error: LIBERO_PRO_MERGED must contain bddl_files/ and init_files/: $LIBERO_PRO_MERGED" >&2
    exit 1
  fi
  EXTRA_BINDS+=(
    --bind "$LIBERO_PRO_MERGED/bddl_files:${LIBERO_PRO_IN_CONTAINER}/bddl_files:ro"
    --bind "$LIBERO_PRO_MERGED/init_files:${LIBERO_PRO_IN_CONTAINER}/init_files:ro"
  )
  echo "[info] overlaying LIBERO-Pro assets from $LIBERO_PRO_MERGED"
fi

exec apptainer exec --nv \
  --bind "$HARNESS/configs:/workspace/configs:ro" \
  --bind "$RESULTS_DIR:/workspace/results" \
  --bind "$LIBERO_CFG_TMP:$HOME/.libero/config.yaml:ro" \
  "${EXTRA_BINDS[@]}" \
  "$sif" \
  bash -c "$INNER"
