# State-ablation: pi0 vs pi05 vs smolvla on LIBERO-Pro

**Date:** 2026-05-23 (updated 2026-05-24 with smolvla)
**Branch:** `cond-gap-probe`

## TL;DR

We continue-finetuned **pi0**, **pi05**, and **smolvla** for 20 k steps on
LIBERO, with and without the proprioceptive-state conditioning, then
evaluated on the full LIBERO-Pro perturbation matrix (16 sub-benchmarks:
4 base suites × 4 perturbation axes).

| family | with-state continue-FT | no-state continue-FT | Δ (no − with) |
|---|---:|---:|---:|
| **pi0**     | **0.6 %** (5 / 800)   | **0.3 %** (9 / 3200)   | −0.3 pp (both ≈ dead) |
| **pi05**    | **53.1 %** (425 / 800) | **54.2 %** (434 / 800) | +1.1 pp (≈ no-op)     |
| **smolvla** | **22.0 %** (176 / 800) | **35.0 %** (280 / 800) | **+13.0 pp** (state HURTS) |

Three findings — **state's role is family-dependent**:

1. **pi0 — destroyed by continue-FT regardless of state.** 20 k extra LIBERO
   steps on `lerobot/pi0_libero_finetuned_v044` collapse LIBERO-Pro
   performance to ≈ 0 % whether state is kept or removed. The state-token
   surgery is a non-finding here; the dominant signal is *continue-FT
   damage*.
2. **pi05 — essentially insensitive to state.** Dropping the
   `, State: <discretized>` segment from the prompt template moves overall
   by +1.1 pp, well inside the ±3–5 pp Wilson interval at 50 ep/cell.
3. **smolvla — removing state substantially HELPS**, +13.0 pp overall and
   up to +52 pp on individual cells. The `lan` (language paraphrase) and
   `object` (distractor swap) axes are where the gap is biggest; `swap` and
   `task` perturbations still flatline on both variants.

The three architectures encode state three different ways:

| family | state injection | observed effect of removal |
|---|---|---|
| pi0     | continuous `state_proj` → suffix token in action expert | obliterated by continue-FT, can't tell from no-state |
| pi05    | discretised → text inside the PaliGemma prompt | no measurable change |
| smolvla | continuous `state_proj` → appended to VLM prefix | **active harm** when prompt is OOD |

The cleanest reading: **a continuous state projection that participates in
prefix/suffix attention can lock the model into the in-distribution prompt
manifold**, hurting OOD generalisation. The text-based state in pi05 is more
transparent to the language model and doesn't have that effect. The pi0
result is dominated by separate continue-FT damage and is unresolvable
within this experiment.

---

## 1. Setup

### 1.1 What gets ablated

| family | how state is fed to the model | "no-state" surgery |
|---|---|---|
| **pi0**  | Continuous embedding via `self.state_proj(state)` appended to the action expert's suffix (see `PI0FlowMatching.embed_suffix`). | Comment out the `state_proj` append in `lerobot-no-state/src/lerobot/policies/pi0/modeling_pi0.py` (and the matching attention-mask entry). |
| **pi05** | Discretised into 256 bins, formatted as `"…, State: <space-separated ints>"` into the PaliGemma prompt (see `Pi05PrepareStateTokenizerProcessorStep`). | Drop the `, State: …` segment from the prompt template in `lerobot-no-state-pi05/src/lerobot/policies/pi05/processor_pi05.py`; tokenisation pipeline otherwise unchanged. |
| **smolvla** | Continuous `self.state_proj(state)` appended to the SmolVLM **prefix** (alongside image + language embeddings, see `embed_prefix` in `modeling_smolvla.py`). | Skip the `embs.append(state_emb)` + matching attention-mask entry in `lerobot-no-state-smolvla/src/lerobot/policies/smolvla/modeling_smolvla.py` (around line 686). |

### 1.2 Source code state

| ckpt-family | git worktree | branch | what's patched |
|---|---|---|---|
| pi0 with-state          | `lerobot/`                    | `cond-gap-probe` (HEAD ca4d93751) | nothing — stock modeling_pi0.py |
| pi0 no-state            | `lerobot-no-state/`           | `pi0-no-state`                    | `policies/pi0/modeling_pi0.py` (state_proj append + attn mask commented) |
| pi05 with-state         | `lerobot/`                    | `cond-gap-probe`                  | nothing — stock processor_pi05.py |
| pi05 no-state           | `lerobot-no-state-pi05/`      | `pi05-no-state`                   | `policies/pi05/processor_pi05.py` (state segment dropped from prompt) |
| smolvla with-state      | `lerobot/`                    | `cond-gap-probe`                  | nothing — stock modeling_smolvla.py |
| smolvla no-state        | `lerobot-no-state-smolvla/`   | `smolvla-no-state`                | `policies/smolvla/modeling_smolvla.py` (state_emb append + attn mask skipped) |

### 1.3 Training recipe (6 ckpts)

All six runs share **identical** hyperparameters; only the source code
(state present vs absent) and the starting checkpoint differ.

```
steps                 = 20000
optimizer_lr          = 2.5e-5
batch_size            = 16
dtype                 = bfloat16
freeze_vision_encoder = true
train_expert_only     = true
dataset.repo_id       = HuggingFaceVLA/libero
```

| ckpt | starting weights | output dir |
|---|---|---|
| pi0 with-state (control) | `lerobot/pi0_libero_finetuned_v044` | `lerobot/outputs/train/pi0_libero_with_state_from_v044_2026-05-23_0140/` |
| pi0 no-state             | `lerobot/pi0_libero_finetuned_v044` | `lerobot-no-state/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120/` |
| pi05 with-state (control)| `lerobot/pi05_libero_finetuned`     | `lerobot/outputs/train/2026-02-23_0232_pi05_libero/` |
| pi05 no-state            | `lerobot/pi05_libero_finetuned`     | `lerobot-no-state-pi05/outputs/train/pi05_libero_no_state_from_libero_2026-05-23_0156/` |
| smolvla with-state       | `lerobot/smolvla_libero`            | `lerobot/outputs/train/smolvla_libero_with_state_from_libero_2026-05-23_2104/` |
| smolvla no-state         | `lerobot/smolvla_libero`            | `lerobot-no-state-smolvla/outputs/train/smolvla_libero_no_state_from_libero_2026-05-23_2110/` |

All six were evaluated at the **20k-step** checkpoint
(`checkpoints/020000/pretrained_model/`).

> **Loss-scale caveat (Pi0 vs Pi05):** the training logs show pi0 loss
> ≈ 0.14 vs pi05 loss ≈ 0.014. This is the normalization choice
> (`MEAN_STD` for pi0 vs `QUANTILES` for pi05), not a quality signal.
> See [§5.2 Loss-scale gap](#52-loss-scale-gap).

### 1.4 Evaluation protocol

**Benchmark:** LIBERO-Pro (Wang et al., 2510.03827) — 4 base LIBERO suites
(`spatial`, `object`, `goal`, `10`) × 4 perturbation axes:

| axis | what's perturbed |
|---|---|
| `lan` | language description paraphrased while task identity is unchanged |
| `object` | a non-target object in the scene is replaced |
| `swap` | spatial positions of the target and a distractor are swapped |
| `task` | task description is rewritten so the goal itself changes |

**Episodes:**
- pi0 no-state (job 9431825): 200 ep / sub-bench → **3200 total**
- all three others: 50 ep / sub-bench → **800 total** per ckpt

**Server / client architecture:** LeRobot `LeRobotModelServer` (host
conda env, GPU-resident) served over WebSocket; the LIBERO benchmark
runs inside an Apptainer container that connects as a sharded client
(`NUM_SHARDS=16`). The server's `--max_batch_size 8` batches concurrent
shard requests into single GPU forward passes. See
[`docs/eval_with_vla_harness.md`](eval_with_vla_harness.md).

**SLURM jobs:**

| ckpt | SLURM job id | wall-clock | sbatch |
|---|---|---|---|
| pi0 no-state             | 9431825 | 2 h 05 m | `scripts/eval/eval_pi0_nostate_libero_pro_sharded.sbatch` |
| pi0 with-state (control) | 9450352 | 0 h 36 m | `scripts/eval/eval_pi0_withstate_libero_pro_50ep.sbatch` |
| pi05 no-state            | 9450775 | 0 h 29 m | `scripts/eval/eval_pi05_nostate_libero_pro_50ep.sbatch` |
| pi05 with-state (control)| 9457041 | 0 h 30 m | `scripts/eval/eval_pi05_withstate_libero_pro_50ep.sbatch` |
| smolvla with-state       | 9473893 | 0 h 34 m | `scripts/eval/eval_smolvla_withstate_libero_pro_50ep.sbatch` |
| smolvla no-state         | 9473896 | 0 h 33 m | `scripts/eval/eval_smolvla_nostate_libero_pro_50ep.sbatch` |
| pi05 with-state (control)| 9457041 | 0 h 30 m | `scripts/eval/eval_pi05_withstate_libero_pro_50ep.sbatch` |

---

## 2. Results — pi0 family

Both pi0 continue-FT variants are functionally **dead** on LIBERO-Pro.

```
benchmark              pi0 with-state (50ep)   pi0 no-state (200ep)
                       succ/total      rate    succ/total      rate
─────────────────────────────────────────────────────────────────────
goal_lan                    0/50      0.0%       1/200      0.5%
goal_object                 0/50      0.0%       5/200      2.5%
goal_swap                   0/50      0.0%       0/200      0.0%
goal_task                   5/50     10.0%       3/200      1.5%
l10_lan                     0/50      0.0%       0/200      0.0%
l10_object                  0/50      0.0%       0/200      0.0%
l10_swap                    0/50      0.0%       0/200      0.0%
l10_task                    0/50      0.0%       0/200      0.0%
object_lan                  0/50      0.0%       0/200      0.0%
object_object               0/50      0.0%       0/200      0.0%
object_swap                 0/50      0.0%       0/200      0.0%
object_task                 0/50      0.0%       0/200      0.0%
spatial_lan                 0/50      0.0%       0/200      0.0%
spatial_object              0/50      0.0%       0/200      0.0%
spatial_swap                0/50      0.0%       0/200      0.0%
spatial_task                0/50      0.0%       0/200      0.0%
─────────────────────────────────────────────────────────────────────
OVERALL                    5/800      0.6%       9/3200     0.3%
```

Only the `goal_task` sub-bench shows any signal (10 % with state,
1.5 % without).

> **Key inference:** the no-state vs with-state Δ is −0.3 pp, but **both
> sit at the floor**. The damage attributable to "20k extra steps of
> clean-LIBERO continue-FT applied to `pi0_libero_finetuned_v044`" wipes
> out almost all of the LIBERO-Pro robustness that v044 (presumably) had.
> The state-token ablation contributes nothing measurable on top of that
> wipeout.

We have **not yet evaluated bare `lerobot/pi0_libero_finetuned_v044`** on
LIBERO-Pro at 50 ep, which would establish how much robustness existed
*before* the 20 k continue-FT. That is the obvious next experiment.

---

## 3. Results — pi05 family

Both pi05 variants retain ≈ 53–54 % overall — the ablation is essentially
a no-op.

| sub-bench | pi05 **with-state** (50 ep) | pi05 **no-state** (50 ep) | Δ (no − with) |
|---|---:|---:|---:|
| spatial_lan    | 96.0 %  | 98.0 %  | +2.0 |
| spatial_object | 100.0 % | 96.0 %  | −4.0 |
| spatial_swap   | 38.0 %  | 46.0 %  | **+8.0** |
| spatial_task   | 0.0 %   | 0.0 %   | 0 |
| object_lan     | 100.0 % | 98.0 %  | −2.0 |
| object_object  | 94.0 %  | 96.0 %  | +2.0 |
| object_swap    | 18.0 %  | 16.0 %  | −2.0 |
| object_task    | 0.0 %   | 0.0 %   | 0 |
| goal_lan       | 98.0 %  | 98.0 %  | 0 |
| goal_object    | 92.0 %  | 92.0 %  | 0 |
| goal_swap      | 28.0 %  | 32.0 %  | +4.0 |
| goal_task      | 10.0 %  | 10.0 %  | 0 |
| l10_lan        | 94.0 %  | 98.0 %  | +4.0 |
| l10_object     | 66.0 %  | 68.0 %  | +2.0 |
| l10_swap       | 6.0 %   | 12.0 %  | **+6.0** |
| l10_task       | 10.0 %  | 8.0 %   | −2.0 |
| **OVERALL**    | **53.1 %** (425/800) | **54.2 %** (434/800) | **+1.1** |

### 3.1 Per-axis aggregate (collapsing across 4 suites)

| axis  | with-state | no-state | Δ |
|---|---:|---:|---:|
| `lan`    | 97.0 % | 98.0 % | +1.0 |
| `object` | 88.0 % | 88.0 % | 0 |
| `swap`   | 22.5 % | 26.5 % | +4.0 |
| `task`   | 5.0 %  | 4.5 %  | −0.5 |

A weak but consistent pattern: **the `swap` axis is the only place where
no-state nudges ahead in 3 of 4 suites** (spatial +8, l10 +6, goal +4).
Plausible explanation: under spatial swaps the state vector keeps
reporting the robot's current pose w.r.t. the *original* (pre-swap)
scene layout, whereas the prompt and visual input describe the swapped
layout — removing state eliminates a conditioning mismatch that biases
the with-state model toward the wrong target location. **Treat as
hypothesis only; 50 ep/cell gives ±7 pp noise.**

### 3.2 Where pi05 fails uniformly

Both variants flatline on **`*_task`** (0–10 %) — perturbations that
*rewrite* the task description into a different goal. The model's
LIBERO-finetune appears to have made it ignore prompt content past
identifying the suite-typical task; this is a known LIBERO-finetune
failure mode independent of state.

---

## 3.5 Results — smolvla family

Removing state **substantially improves** smolvla on LIBERO-Pro overall
and, in particular, on the `lan` (paraphrase) and `object` (distractor)
axes. This is the **opposite** of the pi05 result (no-op) and unlike pi0
(both floor-bound).

| sub-bench | smolvla **with-state** (50 ep) | smolvla **no-state** (50 ep) | Δ (no − with) |
|---|---:|---:|---:|
| spatial_lan    | 54.0 %  | 88.0 %  | **+34.0** |
| spatial_object | 56.0 %  | 70.0 %  | +14.0 |
| spatial_swap   | 0.0 %   | 0.0 %   | 0 |
| spatial_task   | 0.0 %   | 0.0 %   | 0 |
| object_lan     | 54.0 %  | 86.0 %  | **+32.0** |
| object_object  | 70.0 %  | 80.0 %  | +10.0 |
| object_swap    | 0.0 %   | 0.0 %   | 0 |
| object_task    | 0.0 %   | 0.0 %   | 0 |
| goal_lan       | 30.0 %  | 82.0 %  | **+52.0** |
| goal_object    | 30.0 %  | 58.0 %  | **+28.0** |
| goal_swap      | 0.0 %   | 2.0 %   | +2.0 |
| goal_task      | 4.0 %   | 12.0 %  | +8.0 |
| l10_lan        | 44.0 %  | 50.0 %  | +6.0 |
| l10_object     | 10.0 %  | 30.0 %  | +20.0 |
| l10_swap       | 0.0 %   | 0.0 %   | 0 |
| l10_task       | 0.0 %   | 2.0 %   | +2.0 |
| **OVERALL**    | **22.0 %** (176/800) | **35.0 %** (280/800) | **+13.0** |

### 3.5.1 Per-axis aggregate

| axis  | with-state | no-state | Δ |
|---|---:|---:|---:|
| `lan`    | 45.5 % | 76.5 % | **+31.0** |
| `object` | 41.5 % | 59.5 % | **+18.0** |
| `swap`   | 0.0 %  | 0.5 %  | +0.5 |
| `task`   | 1.0 %  | 3.5 %  | +2.5 |

### 3.5.2 Interpretation

The gain is **concentrated on the prompt-OOD axes** (`lan` and `object`),
not on the spatial-perturbation axes (`swap` and `task` are floor for both).
That pattern is consistent with the hypothesis that **smolvla's continuous
state_proj token, appended to the VLM prefix, was anchoring the model's
prompt representation to the in-distribution training prompt manifold**.
When the prompt is paraphrased or contains a different distractor, the
state-token's high attention weight steers the policy toward what *the
training-distribution prompt would have asked for*. Removing it forces
the VLM to attend more honestly to the actual prompt + image, and the
policy generalises better OOD.

Why doesn't pi05 see the same thing? In pi05 the state is *plain text*
inside the prompt — the language model can simply ignore it the way it
would ignore any irrelevant prefix string, because the VLM backbone is
frozen and treats it as just-another-token. In smolvla the state is a
learned dense embedding that participates in attention with full
parameters during training, giving it more capacity to mis-anchor.

---

## 4. Cross-architecture comparison

| | pi0 | pi05 | smolvla |
|---|---:|---:|---:|
| with-state, 20 k cont-FT | **0.6 %** | **53.1 %** | **22.0 %** |
| no-state, 20 k cont-FT   | **0.3 %** | **54.2 %** | **35.0 %** |
| Δ (no − with)            | −0.3 pp | +1.1 pp | **+13.0 pp** |
| **Catastrophe from cont-FT?** | **yes** | **no** | partial (with-state hurt) |
| **State signal load-bearing?** | indeterminate (both at floor) | **no** | **yes, in the negative direction** |
| state injection style | continuous → action-expert suffix | discretised text → VLM prompt | continuous → VLM prefix |

The three families bracket three regimes for the same intervention:

| family | state injection | result of removal | mechanism (hypothesis) |
|---|---|---|---|
| pi0     | continuous suffix token, action expert | indistinguishable (both ≈ 0) | continue-FT damage dominates; state surgery is a no-op signal-wise |
| pi05    | discretised text in prompt              | no-op (+1.1 pp)              | LM treats state as ignorable text; no anchoring effect |
| smolvla | continuous prefix token, VLM           | **substantial help (+13 pp)** | learned state-token anchors the prompt manifold; harms OOD prompts |

The dominant axis of variation across rows is **family / architecture**,
not the state flag. Both candidate explanations from the earlier 2-family
version of this doc remain:

1. **Conditioning mechanism**. pi0 has a dedicated `state_proj` head
   that participates in the action expert's attention. Continue-FT on
   a clean distribution may overfit the velocity field locally, and
   state's continuous embedding amplifies the overfit. pi05 routes
   state through PaliGemma's tokeniser as bog-standard text — the
   backbone is frozen (`train_expert_only=true`, vision frozen), so
   state's representation is much less plastic.
2. **Starting checkpoint quality / preserved competencies**. `v044`
   may have less LIBERO-Pro headroom than `pi05_libero_finetuned` to
   begin with, so the same 20 k step delta sees more dramatic
   relative degradation on pi0. This can be tested by evaluating
   `pi0_libero_finetuned_v044` directly on LIBERO-Pro at 50 ep
   (currently unevaluated; see §6).
3. **Where the state-token sits in the network**. The smolvla result
   suggests that *injection location matters*. pi05's text-state is
   transparent to the LM backbone; smolvla's continuous-prefix state is
   not — it's an attention-active token that the rest of the model
   learns to lean on, and that learned reliance fails OOD.

### 4.1 Reproduction-dir slugs for `vla-evaluation-harness/results/`

| ckpt | slug |
|---|---|
| pi0 no-state                | `pi0_libero_no_state_from_v044_step020000/libero-pro/` |
| pi0 with-state              | `pi0_with_state_from_v044_step020000/libero-pro/` |
| pi05 no-state               | `pi05_nostate_libero_finetuned_step020000/libero-pro/` |
| pi05 with-state             | `pi05_with_state_2026-02-23_step020000/libero-pro/` |
| smolvla no-state            | `smolvla_no_state_libero_finetuned_step020000/libero-pro/` |
| smolvla with-state          | `smolvla_with_state_libero_finetuned_step020000/libero-pro/` |

---

## 5. Notes and caveats

### 5.1 Sample-size asymmetry

The pi0 no-state row uses 200 ep / sub-bench (3200 total). All other
rows use 50 ep / sub-bench (800 total). For per-cell comparisons the
50-ep cells have ±7 pp Wilson 95 % CI; 200-ep cells have ±3.5 pp.

### 5.2 Loss-scale gap

During training, pi0 reported loss ≈ 0.14, pi05 reported loss ≈ 0.014.
This is **not** a quality signal — it's the normalization choice:

- pi0 uses `NormalizationMode.MEAN_STD` for STATE/ACTION, which makes
  the per-step normalised action values potentially far outside `[-1, 1]`
  on LIBERO (some joints have very small std → large normalised values).
- pi05 uses `NormalizationMode.QUANTILES`, which clips to ≈ `[-1, 1]`.

The flow-matching MSE target `u_t = noise − action` has variance
`1 + Var(action)` (since `noise ∼ N(0,1)`), so the baseline MSE scales
with `Var(action)`. Same time-sampling distribution
(`Beta(1.5, 1.0) * 0.999 + 0.001`) in both families, so it's not that.

### 5.3 Missing baselines

We do **not** have apples-to-apples bare-finetune baselines on LIBERO-Pro
for either family:

| missing baseline | what it would tell us |
|---|---|
| `lerobot/pi0_libero_finetuned_v044` (no cont-FT) on libero-pro 50 ep | how much robustness v044 had *before* the 20 k continue-FT destroyed it; isolates "cont-FT damage" from "state ablation". |
| `lerobot/pi05_libero_finetuned`     (no cont-FT) on libero-pro 50 ep | confirms our pi05 cont-FT control isn't materially different from raw fine-tune. |

Both are cheap (≈ 30 min on H100); should be next.

### 5.4 Continue-FT can hurt pi0 in ways orthogonal to state

The pi0 floor result is dominated by 20 k clean-LIBERO steps eroding
generalisation, not by the state surgery. This is itself a finding —
**continue-finetuning a pi0 checkpoint on its own training distribution
for 20 k more steps can destroy out-of-distribution performance** —
worth documenting separately if we revisit pi0 continue-FT recipes.

---

## 6. Open questions / next steps

1. **pi0_libero_finetuned_v044 (raw) on LIBERO-Pro at 50 ep** — establish
   the "v044 native robustness" baseline. Compare against our 0.6 %
   continue-FT control to quantify how much damage the 20 k extra steps
   cause. (Cheap.)
2. **pi05_libero_finetuned (raw) on LIBERO-Pro at 50 ep** — verify our
   pi05 with-state continue-FT control (2026-02-23, 53.1 %) is
   representative of the raw fine-tune. (Cheap.)
3. **YZ-placement heatmap (separate experiment, in flight)** — 10 × 10
   robot-arm base-shift grid, 4 suites × 3 ep / cell, both pi0 ckpts.
   This tests *spatial* perturbation rather than language/object/swap/task,
   and the pi0 floor result here should let us read whether the model
   is failing on the unperturbed cell (dy = 0, dz = 0) too.
4. **swap-axis hypothesis** — at 200 ep / cell, is the +8 pp on
   `spatial_swap` for no-state pi05 real, or does it shrink into noise?
   If real, it suggests state can actively *hurt* under spatial
   re-arrangement, which would be an interesting finding for VLA
   conditioning design.

---

## 7. Reproduction

### 7.1 Tally script

```python
# Per-policy libero-pro tally (16 sub-bench × N ep).
import json
from collections import defaultdict
from pathlib import Path

root = Path("vla-evaluation-harness/results/<POLICY_SLUG>/libero-pro")
groups = defaultdict(list)
for f in sorted(root.glob("*_shard*of16.json")):
    groups[f.name.split("_shard")[0]].append(f)

S = T = 0
for name, files in groups.items():
    s = t = 0
    for f in files:
        d = json.loads(f.read_text())
        for tk in d.get("tasks", []):
            for e in tk.get("episodes", []):
                t += 1
                if e.get("metrics", {}).get("success"):
                    s += 1
    S += s; T += t
    print(f"{name:<22}{s}/{t}  {s/t*100 if t else 0:.1f}%")
print(f"OVERALL  {S}/{T}  {S/T*100:.1f}%")
```

### 7.2 Result-dir slugs

| ckpt | slug under `vla-evaluation-harness/results/` |
|---|---|
| pi0 no-state             | `pi0_libero_no_state_from_v044_step020000/libero-pro/` |
| pi0 with-state (control) | `pi0_with_state_from_v044_step020000/libero-pro/` |
| pi05 no-state            | `pi05_nostate_libero_finetuned_step020000/libero-pro/` |
| pi05 with-state (control)| `pi05_with_state_2026-02-23_step020000/libero-pro/` |

### 7.3 Resubmit any eval

```bash
sbatch scripts/eval/eval_pi0_nostate_libero_pro_sharded.sbatch     # pi0 no-state (200ep)
sbatch scripts/eval/eval_pi0_withstate_libero_pro_50ep.sbatch      # pi0 with-state (50ep)
sbatch scripts/eval/eval_pi05_nostate_libero_pro_50ep.sbatch       # pi05 no-state (50ep)
sbatch scripts/eval/eval_pi05_withstate_libero_pro_50ep.sbatch     # pi05 with-state (50ep)
```

---

## Related docs

- [`2026-04-26_cfg_shapley_libero_pro_eval.md`](2026-04-26_cfg_shapley_libero_pro_eval.md)
  — prior LIBERO-Pro eval matrix for the CFG-Shapley pi05 line; useful
  context but uses different ckpts (8-way CFG / cotrain / libplus retrofit).
- [`eval_with_vla_harness.md`](eval_with_vla_harness.md)
  — how to run the server / client eval harness.
- [`pi05_cfg_implementation_plan.md`](pi05_cfg_implementation_plan.md)
  — pi05 4-way CFG plan (separate workstream).
