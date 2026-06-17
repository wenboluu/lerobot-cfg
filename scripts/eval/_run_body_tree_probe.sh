#!/usr/bin/env bash
# Run the libero body-tree probe inside the vla-libero apptainer container.
set -eo pipefail

HARNESS=/scratch/wl2707/research/robotics/vla-evaluation-harness
SIF="$HARNESS/containers/vla-libero.sif"

LIBERO_CFG_TMP=$(mktemp /tmp/libero_config.XXXXXX.yaml)
trap 'rm -f "$LIBERO_CFG_TMP"' EXIT
apptainer exec "$SIF" cat /root/.libero/config.yaml > "$LIBERO_CFG_TMP"

exec apptainer exec --nv \
  --bind "$HARNESS/scripts:/workspace/scripts:ro" \
  --bind "$LIBERO_CFG_TMP:$HOME/.libero/config.yaml:ro" \
  "$SIF" \
  conda run --no-capture-output -n libero python /workspace/scripts/_probe_libero_body_tree.py
