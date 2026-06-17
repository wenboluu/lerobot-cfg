#!/usr/bin/env bash
# Start the LeRobot vla-eval model server in the `lerobot` conda env.
#
# Usage:
#   scripts/eval/run_lerobot_server.sh [--policy_path PATH] [--port PORT] [extra args ...]
#
# Defaults: Pi0.5 LIBERO fine-tune on port 8000. Pass any additional
# LeRobotModelServer.__init__ flag (`--image_keys`, `--state_key`,
# `--max_batch_size`, ...) after the defaults; they're forwarded verbatim.
set -eo pipefail

: "${POLICY_PATH:=lerobot/pi05_libero_finetuned}"
: "${PORT:=8000}"
: "${HOST:=0.0.0.0}"
# Batched dispatch: collect up to MAX_BATCH_SIZE concurrent observations
# from different shards into a single GPU forward pass.  MAX_WAIT_TIME
# caps how long to wait for a partial batch to fill.  Only meaningful
# when num_shards > 1; harmless (~MAX_WAIT_TIME per inference call
# overhead) for single-shard runs.
: "${MAX_BATCH_SIZE:=16}"
: "${MAX_WAIT_TIME:=0.05}"
: "${CONDA_ENV:=lerobot}"

# Sourcing /etc/bashrc trips set -u on this HPC; enter conda before re-enabling.
# shellcheck disable=SC1090
source ~/.bashrc
if command -v mamba >/dev/null 2>&1; then
  mamba activate "$CONDA_ENV"
else
  conda activate "$CONDA_ENV"
fi
set -u

exec python -m vla_eval.model_servers.lerobot_server \
    --policy_path "$POLICY_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --max_batch_size "$MAX_BATCH_SIZE" \
    --max_wait_time "$MAX_WAIT_TIME" \
    -v \
    "$@"
