#!/usr/bin/env bash
# Dump the batch dict that lerobot-eval feeds to pi0.select_action on first call.
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=true

export DUMP_PI0_PATH=/scratch/wl2707/research/robotics/lerobot/outputs/analysis/pi0_batch_dump/lerobot_eval_batch.pkl
mkdir -p $(dirname "$DUMP_PI0_PATH")

# Use PYTHONSTARTUP-like trick: inject our patcher before lerobot-eval imports policy
# by setting PYTHONSTARTUP. But that only runs in interactive mode.
# Simpler: write a wrapper python script.
cat > /tmp/_lerobot_eval_with_dump.py <<'PYEOF'
import sys
sys.path.insert(0, '/scratch/wl2707/research/robotics/lerobot/scripts/eval')
import _dump_pi0_first_call  # installs the monkey-patch
# Now execute lerobot-eval entrypoint
from lerobot.scripts.lerobot_eval import main
sys.exit(main())
PYEOF

OUT=/tmp/_dump_lerobot_eval_run/
rm -rf "$OUT"; mkdir -p "$OUT"

# Pass lerobot-eval args after the script (draccus picks them up)
python /tmp/_lerobot_eval_with_dump.py \
  --policy.path=lerobot/pi0_libero_finetuned_v044 \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --env.task_ids='[0]' \
  --output_dir="$OUT" || echo "[note] expected: SystemExit(0) after first dump"

echo
echo "[done] check $DUMP_PI0_PATH"
ls -lh "$DUMP_PI0_PATH" 2>/dev/null || echo "[fail] dump file not created"
