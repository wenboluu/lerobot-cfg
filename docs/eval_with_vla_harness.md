# Evaluating LeRobot policies with `vla-evaluation-harness`

Server/client evaluation: a LeRobot `PreTrainedPolicy` runs as a WebSocket
model server, and the benchmark (LIBERO / LIBERO-Pro / …) runs inside an
Apptainer container that connects to it. This decouples policy
dependencies from benchmark dependencies and lets you fan out parallel
shards on a single node for >2× speedup.

The recommended team layout is a harness submodule at
`external/vla-evaluation-harness`. Override with
`HARNESS=/path/to/vla-evaluation-harness` when using a sibling checkout.
The server code lives in the harness at
`src/vla_eval/model_servers/lerobot_server.py`; the launchers live under
`scripts/eval/`.

## Architecture

```
┌─────────────────────────────┐         ┌──────────────────────────────┐
│  LeRobot model server       │◀──ws──▶│  Apptainer benchmark client  │
│  python -m vla_eval         │  msgpack│  vla-eval run --no-docker    │
│   .model_servers.lerobot…   │         │  (LIBERO env + MuJoCo)       │
│  (conda env: lerobot)       │         │  (sif image: vla-libero…)    │
│  GPU: Pi0.5 inference       │         │  GPU: EGL rendering only     │
└─────────────────────────────┘         └──────────────────────────────┘
        ws://localhost:8000      ←  N concurrent shards via host network
```

- One **server**: 1 Python process, holds Pi0.5 on the GPU, exposes
  `ws://0.0.0.0:8000` and an HTTP control plane on `http://0.0.0.0:8000/config`.
- **N shards**: `vla-eval run --shard-id i --num-shards N` processes that
  each open one WebSocket. The server batches their concurrent
  observations into a single GPU forward pass via `max_batch_size`.

## One-time setup

```bash
# 1. Initialize the harness checkout.
git submodule update --init --recursive external/vla-evaluation-harness

# 2. Install vla-eval into the lerobot conda env (the harness is pure Python).
mamba activate lerobot
pip install -e external/vla-evaluation-harness

# 3. Pull the benchmark Apptainer images (LIBERO and LIBERO-Pro).
#    Each .sif is ~2.5 GB; pulled once into external/vla-evaluation-harness/containers/.
mkdir -p external/vla-evaluation-harness/containers
cd external/vla-evaluation-harness/containers
apptainer pull vla-libero.sif     docker://ghcr.io/allenai/vla-evaluation-harness/libero:latest
apptainer pull vla-libero-pro.sif docker://ghcr.io/allenai/vla-evaluation-harness/libero-pro:latest
```

## Quick start: smoke test (1 task × 1 episode)

On a GPU node, terminal 1 — start the server:

```bash
bash scripts/eval/run_lerobot_server.sh
# defaults: lerobot/pi05_libero_finetuned, port 8000, max_batch_size=16, max_wait_time=0.05
# wait until "LeRobot policy ready on cuda" appears (~30-80 s cold load)
```

Terminal 2 — run the benchmark:

```bash
bash scripts/eval/run_libero_apptainer.sh libero       # 1 task × 1 ep on libero_spatial
bash scripts/eval/run_libero_apptainer.sh libero-pro   # 1 task × 1 ep on libero_spatial_with_mug
```

Result lands at `external/vla-evaluation-harness/results/<benchmark>_sync_<ts>.json`
by default.

## Full eval (single shard, sequential)

Pass any harness config:

```bash
HARNESS=external/vla-evaluation-harness \
  bash scripts/eval/run_libero_apptainer.sh libero configs/libero_spatial_200ep.yaml
```

Existing configs (in `external/vla-evaluation-harness/configs/`):

| File | Suite | Episodes |
|---|---|---|
| `libero_lerobot_smoke.yaml` | `libero_spatial` | 1 task × 1 ep |
| `libero_8ep.yaml` | `libero_spatial` | 1 task × 8 ep |
| `libero_object_200ep.yaml` | `libero_object` | 10 × 20 = 200 ep |
| `libero_spatial_200ep.yaml` | `libero_spatial` | 10 × 20 = 200 ep |
| `libero_pro_lerobot_smoke.yaml` | `libero_spatial_with_mug` | 1 × 1 ep |
| `libero_pro_200ep.yaml` | `libero_spatial_with_mug` | 10 × 20 ep |

Add new ones following the same pattern:

```yaml
server:
  url: "ws://localhost:8000"
output_dir: "./results"
benchmarks:
  - benchmark: "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    mode: sync
    episodes_per_task: 20
    params:
      suite: libero_goal       # or libero_10, libero_object, libero_spatial
      seed: 7
      num_steps_wait: 10
```

`docker.image` must be **omitted** so the harness CLI doesn't try to invoke
the `docker` binary (NYU HPC has only Apptainer). The launcher passes
`--no-docker` defensively.

## Sharded eval (parallel shards on one node)

```bash
NUM_SHARDS=8 bash scripts/eval/run_libero_apptainer_sharded.sh \
    libero configs/libero_spatial_200ep.yaml
```

What it does, inside one Apptainer container:

1. spawns `vla-eval run --shard-id i --num-shards N` × N times in background
2. waits for all shards
3. calls `vla-eval merge` to fold per-shard JSON into one `merged.json`

Per-shard logs go to `<results_dir>/shard_<i>.log` so you can debug each one.

### Sizing the shard count

Rule of thumb (from `docs/tuning-guide.md` in the harness):

```
num_shards ≤ available_CPU_cores − 1   (leave one for the server)
```

Empirical numbers from this repo (200 ep on `libero_spatial`):

| Hardware | Shards | Wall-clock | Speedup vs 1 shard |
|---|---:|---:|---:|
| A100, 8 CPU | 8 | 493 s | 3.6× |
| H100, 32 CPU | 16 | 250 s | 7.0× |

GPU memory is plentiful — the bottleneck is CPU because each shard runs
its own MuJoCo physics + EGL rendering. Bigger CPU node ⇒ more shards
⇒ shorter wall-clock.

## SBATCH submission

`scripts/eval/eval_pi05_libero_sharded.sbatch` requests 1 H100 + 32 CPUs
+ 64 GB, starts the server in background, waits for the port, runs the
sharded benchmark, then trap-kills the server.

```bash
sbatch scripts/eval/eval_pi05_libero_sharded.sbatch        # defaults
NUM_SHARDS=24 CONFIG_libero=configs/libero_spatial_200ep.yaml \
  sbatch scripts/eval/eval_pi05_libero_sharded.sbatch       # override LIBERO
SUITES=libero-pro CONFIG_libero_pro=configs/libero_pro_200ep.yaml \
  sbatch scripts/eval/eval_pi05_libero_sharded.sbatch       # libero-pro
```

SLURM stdout/stderr land in the submission directory by default. The model
server log lands in `outputs/logs/pi05-libero-sharded_server_<jobid>.log`
unless `LOG_DIR` is set.

## Where the results live

```
external/vla-evaluation-harness/results/
├── <Benchmark>_sync_<timestamp>.json        # single-shard runs
├── <Benchmark>_shard<i>of<N>.json           # one per shard, merged ↓
├── merged.json                              # vla-eval merge output
├── shard_<i>.log                            # per-shard stdout
└── videos/                                  # optional — see below
    └── <task_slug>_<episode_id>.mp4
```

Result JSON schema (per task):

```jsonc
{
  "benchmark": "LIBEROBenchmark",
  "tasks": [
    {
      "task": "pick up the alphabet soup and place it in the basket",
      "episodes": [
        { "metrics": {"success": true},  "steps": 84, "elapsed_sec": 9.1, "episode_id": 0 },
        ...
      ],
      "num_episodes": 20,
      "mean_success": 1.0
    },
    ...
  ]
}
```

Quick inspection:

```bash
python -c "
import json, glob
for f in sorted(glob.glob('external/vla-evaluation-harness/results/merged.json')):
    d = json.load(open(f))
    succ = sum(int(t['mean_success'] * t['num_episodes']) for t in d['tasks'])
    n    = sum(t['num_episodes'] for t in d['tasks'])
    print(f'{f}: {succ}/{n} = {succ/n*100:.1f}%')
"
```

### Recording videos

Pass `--save_videos --video_dir <path>` to the server (or set the env var
`VIDEO_DIR` and edit `run_lerobot_server.sh`). The server stashes every
agentview frame and writes one mp4 per episode at `on_episode_end`.

```bash
bash scripts/eval/run_lerobot_server.sh \
    --save_videos --video_dir external/vla-evaluation-harness/results/videos
```

## Tuning knobs

### Server side (set via env var on the launcher OR HTTP at runtime)

| Knob | Default | Purpose |
|---|---:|---|
| `MAX_BATCH_SIZE` | 16 | Max obs/forward pass. A100 best ≈ 8, H100 ≈ 16-24 (run `bench_supply.py` to confirm). |
| `MAX_WAIT_TIME` | 0.05 | Seconds to wait for a partial batch to fill. |

Runtime change without restart:

```bash
curl "http://localhost:8000/config?max_batch_size=8"
```

### Client side

| Knob | Where | Purpose |
|---|---|---|
| `NUM_SHARDS` | env var on `run_libero_apptainer_sharded.sh` | More shards = more concurrent inference requests = better GPU utilisation. Bounded by CPU cores. |
| `episodes_per_task` | YAML `benchmarks[].episodes_per_task` | How many episodes per task. |
| `max_tasks` | YAML `benchmarks[].max_tasks` | Optional limit on number of tasks. |
| `params.suite` | YAML | LIBERO suite name. |

### Standalone calibration scripts

```bash
# Supply curve μ(B): server throughput vs max_batch_size
python external/vla-evaluation-harness/experiments/bench_supply.py \
    --url ws://localhost:8000 \
    --sweep-batch-sizes 1,2,4,8,16,24 \
    --num-clients 32 --requests-per-client 80 --image-size 256

# Demand curve λ(N): observation rate vs shard count (needs Docker; skip on HPC)
```

## Troubleshooting

**Server hangs on first inference / "TimeoutError act timeout=30s"**
The checkpoint had `compile_model=true`; first call triggers a multi-minute
torch.compile trace. The server auto-disables this (see
`_load_model` in `lerobot_server.py`). Confirm via the server log:
`Disabling compile_model for eager inference`.

**"observation_failed: ValueError: Action should be a PolicyAction type got <class 'dict'>"**
Means the postprocessor was passed a dict instead of a Tensor. Already
fixed — `predict_batch` calls `self._post(chunks)` directly on the tensor.

**Bad success rate / wrong actions**
Likely the image keys don't match the checkpoint. The server auto-detects
real (non-empty) image keys from `config.image_features`; check the server
log for `Overriding image_keys from checkpoint: ... → ['observation.images.image', 'observation.images.image2']`.

**LIBERO complains "datasets path /scratch/.../site-packages/libero/... does not exist"**
Apptainer's default `$HOME` bind leaks the host's `~/.libero/config.yaml`
into the container. The sharded launcher binds the container's own libero
config over `$HOME/.libero/config.yaml` automatically. If you invoke
`apptainer run` by hand, add:
```
--bind /tmp/libero_config_in_container.yaml:$HOME/.libero/config.yaml:ro
```

**`vla-eval merge` says "no shard files found"**
Pass an explicit glob or absolute path; `output_dir` in the YAML may
resolve relative to a directory that isn't `/workspace` inside the
container. The sharded launcher already passes the full glob:
`vla-eval merge "/workspace/results/*_shard*of$N.json" -o /workspace/results/merged.json`.

## File map

| Path | Purpose |
|---|---|
| `scripts/eval/run_lerobot_server.sh` | Start the model server (defaults bake in batching) |
| `scripts/eval/run_libero_apptainer.sh` | Single-shard apptainer benchmark client |
| `scripts/eval/run_libero_apptainer_sharded.sh` | N-shard apptainer benchmark client |
| `scripts/eval/eval_pi05_libero_sharded.sbatch` | One-node SLURM submission |
| `external/vla-evaluation-harness/src/vla_eval/model_servers/lerobot_server.py` | Server adapter |
| `external/vla-evaluation-harness/configs/libero_*_*.yaml` | Benchmark configs (one per workload) |
| `external/vla-evaluation-harness/containers/*.sif` | Apptainer benchmark images |
| `external/vla-evaluation-harness/results/` | Eval outputs (JSON + videos) |
| `outputs/logs/` | Model server logs from the SLURM launcher |
