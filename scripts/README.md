# Scripts

This directory contains two kinds of scripts:

- Supported launchers for sharing and deployment.
- Archived experiment/debug scripts from local runs.

The supported VLA harness entrypoints are:

- `scripts/eval/run_lerobot_server.sh`
- `scripts/eval/run_libero_apptainer.sh`
- `scripts/eval/run_libero_apptainer_sharded.sh`
- `scripts/eval/eval_pi05_libero_sharded.sbatch`

These default to an in-repo harness checkout at
`external/vla-evaluation-harness`. Override with `HARNESS=/path/to/harness`
when using a sibling checkout or a cluster-local install.

Many underscore-prefixed scripts and older SBATCH files are research notes for
specific checkpoints, worktrees, or NYU cluster paths. Keep them for provenance,
but do not treat them as portable entrypoints without updating their paths and
SBATCH metadata first.

For environment knobs, copy from `scripts/eval/env.example`.
