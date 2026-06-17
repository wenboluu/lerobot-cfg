#!/usr/bin/env bash
# Run a vla-eval LIBERO/LIBERO-Pro benchmark inside Apptainer, pointed at the
# LeRobot model server at ws://localhost:$PORT.
#
# Usage:
#   scripts/eval/run_libero_apptainer.sh <suite> [config-relative-path]
#     suite := libero | libero-pro
#
# Examples:
#   scripts/eval/run_libero_apptainer.sh libero configs/libero_lerobot_smoke.yaml
#   scripts/eval/run_libero_apptainer.sh libero-pro configs/libero_pro_lerobot_smoke.yaml
#
# Pulls the benchmark SIF from ghcr.io on first use (idempotent), binds host
# configs + results, and invokes `vla-eval run --no-docker`.
set -euo pipefail

suite="${1:?usage: $0 <libero|libero-pro> [config-relative-path]}"
cfg_rel="${2:-}"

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
    image_ref="docker://ghcr.io/allenai/vla-evaluation-harness/libero:latest"
    sif="$CONTAINERS_DIR/vla-libero.sif"
    default_cfg="configs/libero_lerobot_smoke.yaml"
    ;;
  libero-pro)
    image_ref="docker://ghcr.io/allenai/vla-evaluation-harness/libero-pro:latest"
    sif="$CONTAINERS_DIR/vla-libero-pro.sif"
    default_cfg="configs/libero_pro_lerobot_smoke.yaml"
    ;;
  *)
    echo "unknown suite: $suite (use 'libero' or 'libero-pro')" >&2
    exit 2
    ;;
esac

cfg_rel="${cfg_rel:-$default_cfg}"

mkdir -p "$CONTAINERS_DIR" "$RESULTS_DIR"

if [[ ! -f "$sif" ]]; then
  echo "[pull] $image_ref -> $sif"
  apptainer pull "$sif" "$image_ref"
fi

cfg_in_container="/workspace/$cfg_rel"

# Apptainer bind-mounts the host $HOME by default.  The host's
# ~/.libero/config.yaml points to the HOST conda env, overriding the
# container's /root/.libero/config.yaml and breaking path resolution for
# bddl_files / init_states.  Extract the container's own config and
# bind-mount it into the user's home so LIBERO finds the right paths.
LIBERO_CFG_TMP=$(mktemp /tmp/libero_config.XXXXXX.yaml)
trap 'rm -f "$LIBERO_CFG_TMP"' EXIT
apptainer exec "$sif" cat /root/.libero/config.yaml > "$LIBERO_CFG_TMP"
echo "[info] using container libero config:"
cat "$LIBERO_CFG_TMP"

set -x
exec apptainer run --nv \
  --bind "$HARNESS/configs:/workspace/configs:ro" \
  --bind "$RESULTS_DIR:/workspace/results" \
  --bind "$LIBERO_CFG_TMP:$HOME/.libero/config.yaml:ro" \
  "$sif" \
  run --no-docker \
      --config "$cfg_in_container" \
      --server-url "ws://localhost:$PORT" \
      --output-dir /workspace/results
