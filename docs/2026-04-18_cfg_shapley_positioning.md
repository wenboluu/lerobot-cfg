# CFG-Shapley: Positioning & Utility

_Scratch notes on what multi-modal CFG decomposition is for, why it matters
beyond "interpretability", and what concrete problems it addresses that
current ML pipelines don't handle cleanly._

## The gap in multi-modal AI

VLA, GR00T, CLIP, VLM — these models all consume multiple input modalities
(image, language, state, depth, audio, …) at once. A common, practical problem:

> **We know the model sees multiple modalities, but not how much each one
> contributes to each decision.**

This shows up in several real engineering situations, not just academic
interpretability research:

---

### 1. Failure diagnosis

**Scenario**: VLA deployed on a production line; robot occasionally picks the
wrong object.

**Today**: Black box. Success rate drops. You don't know *why* — was vision
blurred? Did the tokenizer mis-parse the prompt? Did the state encoder drift?

**CFG-Shapley**: Replay the failure trajectory, compute per-step
`(φ_state, φ_vision, φ_prompt)`. A persistent `φ_vision ≈ 0` → the visual
signal is effectively ignored (camera issue, occlusion, domain shift). A
persistent `φ_prompt ≈ 0` → language failed to drive the decision.

**What existing methods miss**: Saliency maps tell you "which pixels had large
gradients", not "how much did the *vision modality as a whole* matter". CFG
attribution operates at the modality granularity, which is where most
deployment failures actually live.

---

### 2. "Is the model actually using modality X?"

**Scenario**: You trained a language-conditioned policy. You want to verify
it learned to follow language rather than memorize dataset correlations (e.g.,
LIBERO's "pick up X" tasks where the target object always sits in the same
spot — the model could ignore language entirely and still succeed).

**Today**: The only reliable answer is a counterfactual retraining run — train
with/without language, compare success. Cost: a full VLA retrain
(100+ GPU-hours).

**CFG-Shapley**: Train once with 8-way CFG, then measure `φ_prompt` across the
dataset. If the RMS is near zero on samples where language *should* matter →
the model never learned to use language. Cost: a single forward pass per
sample.

**The shift**: turning a one-off ablation study into a per-sample runtime
measurement.

---

### 3. Modality-level confidence / OOD detection

**Scenario**: High-stakes deployment (autonomous driving, medical). Average
performance is good; you need to know *when not to trust the model*.

**Today**: Softmax entropy, ensemble variance, dedicated OOD detectors. All
give you a scalar "model uncertain" signal; none tells you which *input* is
the problem.

**CFG-Shapley**: If `φ_vision` on the current sample lands outside the training
distribution (e.g., usually ~0.3, now 2.0), the model's response to the image
is anomalous — likely image OOD. Different from "output entropy high", this is
**per-modality** anomaly.

**Value**: In multi-sensor systems, this points you at the specific sensor
stream that needs fallback.

---

### 4. Data curation

**Scenario**: 1M demonstration trajectories, trained VLA isn't following
language well. Is the problem the data or the model?

**Today**: Heuristics (dedupe, quality filters), or just add more data.

**CFG-Shapley**: Rank the dataset by per-sample `φ_prompt` RMS.
- High-`φ_prompt` samples: language genuinely drove the action — **high-quality
  language-grounded demonstrations**.
- Low-`φ_prompt` samples: language didn't contribute — either demo is
  language-redundant or the label is noise.

Use this ranking to rebalance the training set. **The model diagnoses its own
training data.**

**Bigger picture**: VLA scaling is increasingly bottlenecked by "which data is
useful", not "how much data". Modality-level attribution gives a quantitative,
actionable data-quality signal.

---

### 5. Compositional policies / policy gating

**Scenario**: You have two policies — one strong on reactive visual tracking
(vision-dominant), one strong on complex instruction following
(language-dominant). You want to fuse them at deployment.

**Today**: Hand-designed gating network (another black box) or hand-tuned
mixing weights.

**CFG-Shapley**: The scale head's `(s_state, s_vision, s_prompt)` outputs are
already a per-sample, per-timestep, order-invariant mixing signal. Use them
directly to decide "when to use the vision-policy vs the language-policy".

This isn't interpretability anymore — it's a **controllability primitive**.

---

## Framing: what CFG-Shapley really is

Not a new interpretability trick. It's **infrastructure**:

> Turn "modality contribution" into a quantity you can **measure at runtime**,
> **use in downstream algorithms**, and that is **mathematically well-defined**
> (Shapley axioms → order-invariance, efficiency).

Once this quantity exists, a lot of currently ad-hoc / retraining-heavy tasks
collapse into cheap, per-sample computations:

| Task | Old approach | With φ |
|---|---|---|
| Failure diagnosis | Post-hoc reasoning | Inspect per-step φ |
| "Does model use X" | Counterfactual retrain | Look at φ distribution |
| OOD detection | Model-output scores | Modality-level φ shift |
| Data curation | Heuristics | Rank by φ |
| Policy fusion | Gating net | Use scale head output |
| Model debugging | Guesswork | Does φ make sense? |

---

## Implications for the current experiments

The observed `vision > prompt > state` ordering is the **first piece of
evidence** that this quantity is non-trivial signal on our PI0.5 checkpoint —
not noise, not identity collapse. Next:

1. **Validate** that φ measures something causal — probe via intervention
   (noise the image → does φ_vision drop? swap the prompt → does φ_prompt
   change?).

2. **Find a downstream application** — OOD detection, data curation, failure
   diagnosis, policy fusion. Interpretability methods justify themselves by
   **solving something**, not by looking nice.

Optimizing MSE further on the scale head has hit diminishing returns (loss
already ≈ 0.01, saturated around step 100). The bottleneck is not "train
harder"; it's "show that φ means what we think it means, and use it to do
something the baseline can't".
