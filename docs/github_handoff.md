# GitHub Handoff Plan

This repo is shared as a LeRobot fork/checkout plus a pinned VLA evaluation
harness submodule.

## What To Push

Push the current cleanup branch:

```bash
git push -u team team/shareable-cfg-shapley
```

This branch is the candidate handoff branch for the LeRobot-side work:

- Pi0.5 CFG/Shapley policy changes under `src/lerobot/policies/pi05/`.
- XVLA policy/processor changes under `src/lerobot/policies/xvla/`.
- Research notes under `docs/`.
- Portable VLA harness launchers under `scripts/eval/`.
- Historical experiment scripts under `scripts/` for provenance.

Do not push generated artifacts:

- `outputs/`
- `data/`
- `temp_repos/`
- VLA harness `containers/` or `results/`
- local checkpoints, caches, and datasets

## Harness Submodule

The VLA harness is configured as a submodule:

```text
external/vla-evaluation-harness -> git@github.com:wenboluu/vla-evaluation-harness-lerobot.git
```

The sibling harness checkout at
`/scratch/wl2707/research/robotics/vla-evaluation-harness` now uses AllenAI as
`upstream`, and the team fork as `origin`:

```bash
git remote -v
# origin    git@github.com:wenboluu/vla-evaluation-harness-lerobot.git (fetch)
# origin    git@github.com:wenboluu/vla-evaluation-harness-lerobot.git (push)
# upstream  https://github.com/allenai/vla-evaluation-harness.git (fetch)
# upstream  https://github.com/allenai/vla-evaluation-harness.git (push)
```

The harness commit pinned by the submodule is:

```text
3ea16af Add LeRobot LIBERO evaluation support
```

To update from the original project later:

```bash
cd external/vla-evaluation-harness
git fetch upstream
git merge upstream/main
git push origin main

cd ../..
git add external/vla-evaluation-harness
git commit -m "Update vla-evaluation-harness submodule"
```

## Fresh Clone Setup

```bash
git clone --recurse-submodules <team-lerobot-url>
cd lerobot

conda create -y -n lerobot python=3.10
conda activate lerobot
pip install -e ".[dev,test,pi,libero]"
pip install -e external/vla-evaluation-harness

mkdir -p external/vla-evaluation-harness/containers
cd external/vla-evaluation-harness/containers
apptainer pull vla-libero.sif     docker://ghcr.io/allenai/vla-evaluation-harness/libero:latest
apptainer pull vla-libero-pro.sif docker://ghcr.io/allenai/vla-evaluation-harness/libero-pro:latest
```

Smoke test on a GPU node:

```bash
# terminal 1
bash scripts/eval/run_lerobot_server.sh

# terminal 2
bash scripts/eval/run_libero_apptainer.sh libero
```

For a full sharded run:

```bash
NUM_SHARDS=16 bash scripts/eval/run_libero_apptainer_sharded.sh \
  libero configs/libero_spatial_200ep.yaml
```

Cluster users can start from:

```bash
sbatch scripts/eval/eval_pi05_libero_sharded.sbatch
```

Cluster-specific SBATCH fields such as `--account`, GPU type, time limit, and
mail settings should be edited per institution.
