#!/bin/bash
# Download Sylvest/libero_plus_lerobot (v2.1) and convert to v3.0 in-place,
# producing a local dataset at $DEST/Sylvest/libero_plus_lerobot.
# No HF tags exist on the source, so we download with revision=main manually
# (this bypasses the converter's built-in snapshot_download which insists on
# revision="v2.1"). The converter then detects the local copy and skips re-fetch.

set -exo pipefail
source ~/.bashrc
mamba activate lerobot
cd /scratch/wl2707/research/robotics/lerobot

DEST=/scratch/wl2707/datasets/libero_plus
REPO=Sylvest/libero_plus_lerobot
mkdir -p "${DEST}/${REPO}"

# Step 1: snapshot download (revision=main) into local dir
python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(
    "${REPO}",
    repo_type="dataset",
    revision="main",
    local_dir="${DEST}/${REPO}",
    max_workers=16,
)
print("download done")
EOF

du -sh "${DEST}/${REPO}"

# Step 2: run converter with --root so it uses the local copy
python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
  --repo-id="${REPO}" \
  --root="${DEST}" \
  --push-to-hub=false

echo "CONVERSION DONE"
du -sh "${DEST}/${REPO}"
ls "${DEST}/${REPO}/meta"
