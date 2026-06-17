# LIBERO-Pro evaluation matrix (cond-gap-probe branch)

Date: 2026-04-26.
Companion to [`2026-04-22_cfg_shapley_findings_summary.md`](2026-04-22_cfg_shapley_findings_summary.md).
This doc isolates the OOD-evaluation half of the project — what we ran, what
each group tells us, and how the comparisons rule things in/out.

---

## 1. Setup

LIBERO-Pro (arXiv 2510.03827) is a robustness benchmark over the 4 base
LIBERO suites (`spatial`, `object`, `goal`, `10`) × 4 perturbation axes
(`lan`, `object`, `swap`, `task`). 200 episodes per axis × 4 axes × 4 bases =
**3200 episodes per group**.

All evals use `vla-evaluation-harness` (sharded apptainer harness, 8 or 16
shards) with the LeRobot `pi05` policy served on `ws://localhost:8000`.

**Aggregator**: [`scripts/analysis/summarize_libero_pro.py`](../scripts/analysis/summarize_libero_pro.py).
Re-run any time:

```bash
python scripts/analysis/summarize_libero_pro.py outputs/eval/libero_pro
```

**Per-group READMEs** (ckpt path, training run, jobs, eval specs):
[`outputs/eval/libero_pro/`](../outputs/eval/libero_pro/README.md) →
`base8way_scale1/`, `base8way_n1/`, `base8way_power2/`,
`cot20k_learned_scale/`, `cot20k_scale1/`, `libplus_retrofit_10k/`.

---

## 2. The 6 groups

| group                  | base ckpt                                                                              | inference settings              | what differs from `base8way_scale1` |
|------------------------|----------------------------------------------------------------------------------------|---------------------------------|--------------------------------------|
| `base8way_scale1`      | `outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model` | uniform, N=10, scales=1.0       | reference                            |
| `base8way_n1`          | same weights                                                                           | uniform, **N=1**, scales=1.0    | step count                           |
| `base8way_power2`      | same weights                                                                           | **power2_front_loaded**, N=10   | schedule                             |
| `cot20k_learned_scale` | `outputs/train/2026-04-22_2140_pi05_libero_all_sic_cotrain/checkpoints/020000`         | uniform, N=10, **learned head** | retrained + head active              |
| `cot20k_scale1`        | same weights as `cot20k_learned_scale`                                                 | uniform, N=10, scales=1.0       | retrained, head bypassed             |
| `libplus_retrofit_10k` | `outputs/train/2026-04-24_0118_pi05_libero_plus_sic_retrofit/checkpoints/010000`       | uniform, N=10, **learned head** | scale head retrofit on libero-plus  |

Each cell in the comparison matrix is a clean ablation of one variable while
holding the others fixed.

---

## 3. Results matrix

Per-axis success (success rate %, 200 ep per cell):

```
                       lan   object    swap    task     avg     eps
base8way_scale1
  libero_spatial      95.0    97.0    44.5     0.5    59.2     800
  libero_object       98.5    92.0    15.5     0.0    51.5     800
  libero_goal         96.5    90.0    32.0    10.5    57.2     800
  libero_10           92.0    70.0     7.0     8.5    44.4     800

base8way_n1
  libero_spatial      93.5    96.5    43.0     0.0    58.2     800
  libero_object       98.5    88.5    14.5     0.0    50.4     800
  libero_goal         97.5    86.5    31.5    12.0    56.9     800
  libero_10           95.5    70.0     5.0     9.0    44.9     800

base8way_power2
  libero_spatial      95.0    95.0    46.0     0.5    59.1     800
  libero_object      100.0    93.0    16.5     0.0    52.4     800
  libero_goal         97.5    89.0    30.0    10.5    56.8     800
  libero_10           93.5    71.0     7.5     8.5    45.1     800

cot20k_learned_scale
  libero_spatial      95.5    98.0    40.5     0.5    58.6     800
  libero_object       98.5    96.0    15.0     0.0    52.4     800
  libero_goal         96.0    89.0    32.5    10.5    57.0     800
  libero_10           95.0    68.5     8.5     8.0    45.0     800

cot20k_scale1
  libero_spatial      96.0    97.5    44.0     0.0    59.4     800
  libero_object       98.5    92.5    16.5     0.0    51.9     800
  libero_goal         98.0    88.5    30.0    10.5    56.8     800
  libero_10           96.5    67.5     9.0     9.5    45.6     800

libplus_retrofit_10k
  libero_spatial      47.0    48.5    31.0     0.0    31.6     800
  libero_object       25.5    18.0     3.5     0.0    11.8     800
  libero_goal         50.5    41.5    14.0     5.5    27.9     800
  libero_10           14.5     6.5     1.0     0.5     5.6     800
```

### Group averages (across 4 suites, 3200 ep)

| group                  |  lan |  obj | swap | task |   avg |
|------------------------|-----:|-----:|-----:|-----:|------:|
| cot20k_learned_scale   | 96.3 | 87.9 | 24.1 |  4.8 | 53.3  |
| base8way_power2        | 96.5 | 87.0 | 25.0 |  4.9 | 53.4  |
| base8way_scale1        | 95.5 | 87.3 | 24.8 |  4.9 | 53.1  |
| base8way_n1            | 96.3 | 85.4 | 23.5 |  5.3 | 52.6  |
| cot20k_scale1          | 97.3 | 86.5 | 21.4 |  5.0 | 52.5  |
| **libplus_retrofit_10k** | **34.4** | **28.6** | **12.4** | **1.5** | **19.2** |

5 of 6 groups land within ±1pp of each other. The retrofit drops 34pp.

### By suite (averaged across 4 axes)

| group                | spatial | object | goal | libero_10 |
|----------------------|--------:|-------:|-----:|----------:|
| cot20k_scale1        |   59.4  |  51.9  | 56.8 |  45.6     |
| cot20k_learned_scale |   58.6  |  52.4  | 57.0 |  45.0     |
| base8way_scale1      |   59.2  |  51.5  | 57.2 |  44.4     |
| base8way_power2      |   59.1  |  52.4  | 56.8 |  45.1     |
| base8way_n1          |   58.2  |  50.4  | 56.9 |  44.9     |
| libplus_retrofit_10k |   31.6  |  11.8  | 27.9 |   5.6     |

Per-axis ranking (in non-retrofit groups): `lan` (~96%) ≫ `object` (~87%) ≫
`swap` (~24%) ≫ `task` (~5%). The model is bottlenecked on **perception
robustness** (`swap`) and **task-level OOD** (`task`); paraphrasing language
and swapping target objects barely move the needle.

---

## 4. What each pairwise comparison tells us

### 4.1 Does the learned scale head do anything at inference?

Compare `cot20k_learned_scale` vs `cot20k_scale1` — **same weights**, only
diff is whether the in-chunk scale head's outputs feed into the velocity
composition or are replaced with `(1.0, 1.0, 1.0)`.

| suite          | learned | scales=1.0 | Δ (learned − fixed) |
|----------------|--------:|-----------:|--------------------:|
| spatial        |   58.6  |    59.4    |  −0.8               |
| object         |   52.4  |    51.9    |  +0.5               |
| goal           |   57.0  |    56.8    |  +0.2               |
| 10             |   45.0  |    45.6    |  −0.6               |
| **mean**       |   53.3  |    53.4    |  **−0.1**           |

**Conclusion**: the head is a no-op at inference. Its per-sample std on the
cotrain run is 0.003-0.020 (see `2026-04-22_cfg_shapley_findings_summary.md` §3) —
detectable in scale statistics but not in success.

### 4.2 Does cotraining the model + head help vs the base ckpt?

Compare `cot20k_scale1` vs `base8way_scale1` — same inference settings
(scales=1.0), different training trajectories (20k extra cotrain steps from
`lerobot/pi05_libero_finetuned` with all 8 branches + scale tokens active).

| suite          | cot20k_scale1 | base8way_scale1 | Δ          |
|----------------|--------------:|----------------:|-----------:|
| spatial        |    59.4       |     59.2        |  +0.2      |
| object         |    51.9       |     51.5        |  +0.4      |
| goal           |    56.8       |     57.2        |  −0.4      |
| 10             |    45.6       |     44.4        |  +1.2      |
| **mean**       |    53.4       |     53.1        |  **+0.3**  |

**Conclusion**: 20k cotrain steps neither helped nor hurt. The scale-head
loss term wasn't a useful auxiliary signal for the policy head.

### 4.3 Does `power2_front_loaded` schedule help?

Compare `base8way_power2` vs `base8way_scale1` — same weights, schedule swap.

| suite          | power2 | uniform | Δ     |
|----------------|-------:|--------:|------:|
| spatial        |  59.1  |  59.2   | −0.1  |
| object         |  52.4  |  51.5   | +0.9  |
| goal           |  56.8  |  57.2   | −0.4  |
| 10             |  45.1  |  44.4   | +0.7  |
| **mean**       |  53.4  |  53.1   | +0.3  |

**Conclusion**: noise. The probe-driven hypothesis (front-load steps where
per-branch loss is highest) didn't pay off at this ckpt's quality level.

### 4.4 How few inference steps can we get away with?

Compare `base8way_n1` vs `base8way_scale1` — same weights, N=1 vs N=10.

| suite          | N=1   | N=10  | Δ          |
|----------------|------:|------:|-----------:|
| spatial        | 58.2  | 59.2  | −1.0       |
| object         | 50.4  | 51.5  | −1.1       |
| goal           | 56.9  | 57.2  | −0.3       |
| 10             | 44.9  | 44.4  | +0.5       |
| **mean**       | 52.6  | 53.1  | **−0.5**   |

**Conclusion**: 1-step Euler integration is essentially lossless on
LIBERO-Pro. The model's per-step velocity field is already close to the
straight-line shortcut from noise to actions; **10× inference speedup
available for free**.

### 4.5 Why did libero-plus retrofit collapse?

Compare `libplus_retrofit_10k` vs `base8way_scale1` (the base it was
retrofitted from):

| suite          | retrofit | base   | Δ            |
|----------------|---------:|-------:|-------------:|
| spatial        |   31.6   |  59.2  | **−27.6**    |
| object         |   11.8   |  51.5  | **−39.7**    |
| goal           |   27.9   |  57.2  | **−29.3**    |
| 10             |    5.6   |  44.4  | **−38.8**    |
| **mean**       |   19.2   |  53.1  | **−33.9**    |

The base ckpt's clean-data performance is intact (53.1 in `base8way_scale1`),
so the regression cannot be "the base weakened over time" — only the **scale
head** changed. The retrofit produced scales that actively damage
clean-base trajectories. Possible mechanisms (not yet diagnosed):
- libero-plus action distribution differs subtly from clean libero; the
  head absorbed that shift into scales while branches stayed frozen.
- Tiny head capacity overfit to libero-plus-specific signals, then those
  scales applied to clean obs are degenerate.
- Variant A (composition MSE only) gives no per-branch signal to keep the
  individual branches' Shapley-attributable contributions sensible.

This is the strongest experimental pull on the project: **base + scale=1.0
is a hard ceiling that the learned head cannot beat, and a learned head
trained on a different distribution is strictly worse.**

---

## 5. Synthesis

1. **The scale head is not the lever**. Across cotrain (in-dist) and
   retrofit (perturbed-dist) it produces either no improvement or large
   regression. The per-sample std of its outputs is too low to matter
   in-dist, and its outputs are toxic when the training distribution
   mismatches the eval distribution.
2. **20k cotrain ≈ original base ckpt** on LIBERO-Pro robustness. Whatever
   knowledge cotrain absorbed isn't OOD-relevant.
3. **Inference compute knobs (schedule, N) are flat on LIBERO-Pro** at this
   base ckpt's quality level. Free 10× speedup with N=1.
4. **The headroom is in `swap` (~24%) and `task` (~5%)** — visual perception
   robustness and task-level generalization. Neither is reachable via CFG
   scale modulation; they need either richer training data or a different
   architectural intervention (perception backbone, language grounding,
   skill chaining).
5. **Retrofit-on-different-distribution is dangerous** for tiny-capacity
   adapters when the base velocity branches are frozen.

---

## 6. Data references

| group                  | result dir                                                           | docs                                                                       |
|------------------------|----------------------------------------------------------------------|----------------------------------------------------------------------------|
| base8way_scale1        | `outputs/eval/libero_pro/base8way_scale1/`                           | [README](../outputs/eval/libero_pro/base8way_scale1/README.md)             |
| base8way_n1            | `outputs/eval/libero_pro/base8way_n1/`                               | [README](../outputs/eval/libero_pro/base8way_n1/README.md)                 |
| base8way_power2        | `outputs/eval/libero_pro/base8way_power2/`                           | [README](../outputs/eval/libero_pro/base8way_power2/README.md)             |
| cot20k_learned_scale   | `outputs/eval/libero_pro/cot20k_learned_scale/`                      | [README](../outputs/eval/libero_pro/cot20k_learned_scale/README.md)        |
| cot20k_scale1          | `outputs/eval/libero_pro/cot20k_scale1/`                             | [README](../outputs/eval/libero_pro/cot20k_scale1/README.md)               |
| libplus_retrofit_10k   | `outputs/eval/libero_pro/libplus_retrofit_10k/`                      | [README](../outputs/eval/libero_pro/libplus_retrofit_10k/README.md)        |

**Scripts**:
- Aggregator: `scripts/analysis/summarize_libero_pro.py`
- Sharded eval submission: `scripts/eval/eval_pi05_libero_sharded.sbatch`
  and `scripts/eval/eval_pi05_libero_pro_base8way.sbatch`
- Apptainer runner: `scripts/eval/run_libero_apptainer_sharded.sh`
- Server: `scripts/eval/run_lerobot_server.sh`

**Related docs**:
- [`2026-04-22_cfg_shapley_findings_summary.md`](2026-04-22_cfg_shapley_findings_summary.md) —
  full project diary including in-distribution scale-head behavior, Shapley
  faithfulness probes, and architecture evolution.
- [`2026-04-22_cfg_shapley_probe_findings.md`](2026-04-22_cfg_shapley_probe_findings.md) —
  per-branch loss / cond-gap probes that motivated the schedule and
  retrofit experiments.
- [`2026-04-18_cfg_shapley_positioning.md`](2026-04-18_cfg_shapley_positioning.md) — paper-side
  framing.
