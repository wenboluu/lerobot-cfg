# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LeRobot is a Hugging Face robotics library providing models, datasets, and tools for real-world robotics. It supports imitation learning (ACT, Diffusion, VQ-BeT), reinforcement learning (HIL-SERL, TDMPC), and vision-language-action models (Pi0, Pi0.5, SmolVLA, GR00T, XVLA). Python 3.10+.

## Common Commands

### Installation
```bash
pip install -e ".[dev,test]"    # editable install with dev/test deps
pre-commit install               # install git hooks (required for contributions)
git lfs install && git lfs pull  # required for test artifacts
```

### Testing
```bash
pytest -sv ./tests                          # run all tests
pytest -sv ./tests/policies/test_act.py     # run a single test file
pytest -sv ./tests/policies/ -k "test_name" # run specific test by name
```

Some Makefile targets accept `DEVICE=cpu|cuda`:
```bash
make test-act-ete-train DEVICE=cuda
make test-end-to-end
```

### Linting & Formatting
```bash
pre-commit run --all-files   # run all checks (ruff, mypy, typos, bandit, etc.)
```

Ruff config: Python 3.10 target, 110 char line length, double quotes.

Mypy is selectively enabled for: `configs`, `optim`, `model`, `cameras`, `transport`.

### CLI Entrypoints
```bash
lerobot-train --policy=act --dataset.repo_id=lerobot/aloha_mobile_cabinet
lerobot-eval --policy.path=lerobot/pi0_libero_finetuned --env.type=libero
lerobot-record / lerobot-replay / lerobot-teleoperate / lerobot-calibrate
lerobot-info  # show environment info
```

### Server/client evaluation via vla-evaluation-harness

Decoupled-runtime alternative to `lerobot-eval`: a LeRobot policy runs as a
WebSocket server (in this conda env) and the LIBERO / LIBERO-Pro benchmark
runs inside an Apptainer container. Single-node sharded eval gives ~7× speedup
vs sequential. Quick start:

```bash
# Start server (terminal 1)
bash scripts/eval/run_lerobot_server.sh
# Run benchmark (terminal 2)
bash scripts/eval/run_libero_apptainer.sh libero                     # 1 task × 1 ep
NUM_SHARDS=16 bash scripts/eval/run_libero_apptainer_sharded.sh \
    libero configs/libero_spatial_200ep.yaml                          # 16-shard 200 ep
sbatch scripts/eval/eval_pi05_libero_sharded.sbatch                   # SLURM (1 H100 + 32 CPU)
```

Results land at `external/vla-evaluation-harness/results/` by default. Full guide:
[docs/eval_with_vla_harness.md](docs/eval_with_vla_harness.md).

## Architecture

### Source Layout (`src/lerobot/`)

- **policies/**: Each policy (act, diffusion, tdmpc, pi0, pi05, smolvla, groot, sarm, xvla, wall_x, etc.) lives in its own subdirectory with `modeling_*.py` and `configuration_*.py`. `factory.py` creates policies by name.
- **datasets/**: `lerobot_dataset.py` implements `LeRobotDataset` (Parquet + MP4/images format, hosted on HF Hub). `transforms.py` for image augmentations. `sampler.py` for episode-aware sampling.
- **processor/**: Data processing pipeline with composable processors (normalize, device, tokenizer, delta_action, etc.) chained via `pipeline.py`.
- **configs/**: Typed config classes parsed via `draccus`. `train.py` and `eval.py` define top-level training/evaluation configs. `types.py` has shared config types.
- **scripts/**: CLI entrypoint implementations (`lerobot_train.py`, `lerobot_eval.py`, etc.).
- **robots/**: Hardware abstraction for different robot platforms (SO-100, Koch, LeKiwi, Reachy2, Unitree G1, etc.). Each robot has its own subdirectory.
- **cameras/**, **motors/**, **teleoperators/**: Hardware interface abstractions for cameras, motor controllers, and teleoperation devices.
- **envs/**: Simulation environment integrations (Aloha, PushT, Libero, etc.).
- **optim/**: Optimizer and LR scheduler factories (`factory.py`, `optimizers.py`, `schedulers.py`).
- **transport/**: Communication/transport protocols.
- **`__init__.py`**: Central registry of `available_policies`, `available_robots`, `available_envs`, `available_datasets`, etc.

### Key Patterns

- **Config-driven**: Training and evaluation are configured via typed dataclasses (draccus). CLI args map directly to config fields.
- **Policy interface**: All policies implement a common interface with `select_action()` for inference and forward pass for training. Policies are registered in `__init__.py`.
- **Optional dependencies**: Robot hardware, simulation envs, and some policies have optional dependency groups (e.g., `pip install lerobot[pi]`, `lerobot[aloha]`).

### Tests (`tests/`)

Mirror the source structure. Test fixtures in `tests/fixtures/`. Test artifacts require git-lfs. `conftest.py` provides shared pytest fixtures.

## PI0.5 4-Way Classifier-Free Guidance (CFG)

Our custom extension to PI0.5 that disentangles the contributions of vision, language prompt, and robot state conditioning during flow-matching denoising.

### Concept

Standard CFG in diffusion/flow models uses 2 branches (conditioned vs unconditioned). We use **4 branches** to separate three conditioning modalities:

| Branch | Variable | Attends to (prefix) | Drops |
|--------|----------|---------------------|-------|
| 0 | `v_svp` (full) | vision + state + prompt | nothing |
| 1 | `v_sv` (state+vision) | vision + state | prompt |
| 2 | `v_s` (state only) | state only | vision + prompt |
| 3 | `v_o` (unconditional) | nothing | all prefix |

Each branch difference isolates one modality's contribution:
- `v_s - v_o` = effect of state conditioning
- `v_sv - v_s` = effect of vision conditioning
- `v_svp - v_sv` = effect of prompt conditioning

### Inference formula

```
v = v_o + s_state * (v_s - v_o) + s_vision * (v_sv - v_s) + s_prompt * (v_svp - v_sv)
```

When all scales = 1.0, this reduces to `v = v_svp` (fully conditioned). Scales > 1 amplify a modality; scales < 1 dampen it.

### Implementation overview

All code in `src/lerobot/policies/pi05/modeling_pi05.py`:

**Training** (`PI05Pytorch.forward()`, ~line 810):
- Single shared prefix (vision + language) embedded once
- Suffix (noisy actions + timestep) duplicated 4x along sequence dim
- Fine-grained 2D attention masks built via `make_att_2d_masks()`, then per-branch prefix drops applied so each branch's action tokens can only attend to the appropriate subset of prefix keys
- Each branch is also isolated from other branches' suffix tokens (no cross-branch attention)
- Single transformer forward pass processes all 4 branches simultaneously
- Loss = MSE(predicted_velocity, target) averaged over 4 branches

**Inference** (`_denoise_step_cfg()`, ~line 1043):
- Prefix embedded once and KV-cached
- At each denoising step: suffix duplicated 4x, same attention masking, single forward pass
- 4 branch outputs combined with the additive formula above using scales from config or kwargs

**Config flags** (in `configuration_pi05.py`):
- `cfg_enabled`: enable 4-way CFG during training
- `cfg_enabled_inference`: enable 4-way CFG during inference
- `cfg_guidance_scale_{vision,prompt,state}`: fixed scalar scales (default 1.0)

**Existing checkpoints**: trained on Libero with `train_expert_only=True` + `freeze_vision_encoder=True`.

### Attention masking details

The key implementation trick is that all 4 branches share the same prefix computation — conditioning differences are enforced purely through attention masks on the suffix queries:

```python
# Branch-specific prefix drops (what suffix queries CANNOT attend to):
branch_drop = [
    no_drop,                          # Branch 0: full conditioning
    prompt_mask,                       # Branch 1: drop prompt keys
    vision_drop | prompt_mask,         # Branch 2: drop vision + prompt keys
    prefix_mask,                       # Branch 3: drop all prefix keys
]
suffix_queries &= ~branch_drop  # Apply drops to suffix-to-prefix attention
```

Prompt vs state tokens are identified via `_find_prompt_state_lengths_from_tokens()` which locates marker tokens in the language sequence. Vision tokens are all prefix tokens before `prefix_lang_start`.
