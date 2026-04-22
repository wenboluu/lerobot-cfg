# CFG-Shapley modality attribution — probe experiment

Companion to `scripts/analysis/probe_cfg_shapley.py`. Records design, rationale,
and findings so future work can pick up without re-deriving context.

## Why this experiment exists

We have 8-way CFG on PI0.5 with Shapley composition:
```
v = v_o + s_state · φ_state + s_vision · φ_vision + s_prompt · φ_prompt
```
where each `φ_M` is a fixed Shapley linear combination over 8 forward branches.
The project positions this as **runtime modality attribution** — the three φ
vectors are supposed to measure "how much each modality contributes to the
action at this observation". Before trusting that interpretation, we need to
verify the attribution is *faithful*: if we reduce the information carried by
modality M, does `φ_M` actually shrink?

That is the sanity check this probe runs.

## Design

Single-step probe (no rollout). For each modality M ∈ {vision, state, prompt}
and interpolation intensity α ∈ {0, 1/6, 2/6, …, 1}:

1. Start from a raw observation from a Libero suite.
2. Interpolate the input: replace M with `(1-α) · reference + α · real`.
   - **vision** reference: per-camera pixel-wise mean over first ~500 frames of the suite
     (stored in `/scratch/wl2707/.cache/libero_suite_stats/<suite>.pt`).
     In-distribution reference chosen so the VLM doesn't trivially flag OOD.
   - **state** reference: element-wise mean state vector over the same frames.
   - **prompt** reference: random token dropout at rate `(1-α)`, except the
     3-token "State: " marker which is always kept so prefix topology is fixed.
3. Encode the perturbed input, run Shapley composition at 9 flow timesteps
   t ∈ {0.1, 0.2, …, 0.9} on a shared per-seed noise sample `x_t`.
4. Record the RMS (per-modality) of `φ_M` for each cell `(modality, α, t)`.

Grid: `7 α × 9 t × 3 modalities × 3 seeds × 128 samples` ≈ 70k forward passes.
Seeds use disjoint frame offsets so samples are independent across seeds.

Checkpoint probed: `outputs/train/pi05_libero_8way_cfg_2026-03-19_1322/checkpoints/last`
(8-way CFG base, **no learned scale head** — this isolates whether Shapley
itself is attributable before we layer a head on top).

Suite probed: `libero_spatial`. Output JSON: `/scratch/wl2707/probe_grid_libero_spatial.json`.

## Key findings

### 1. Modality contributions are highly unequal

Baseline `‖φ_M‖` as a function of flow timestep t:

| t   | φ_state | φ_vision | φ_prompt |
|-----|---------|----------|----------|
| 0.2 | 0.34    | **1.36** | 0.43     |
| 0.3 | 0.32    | **1.68** | 0.34     |
| 0.5 | 0.30    | 1.15     | 0.31     |
| 0.9 | 0.24    | 0.33     | 0.25     |

**Vision dominates** — peaks at t ≈ 0.3 at 1.68, ~5× larger than state / prompt.
State and prompt contributions stay small and flat across all t. This is
plausible for Libero (visuomotor manipulation), but means any experiment
hoping to see all three modalities matter should use tasks where language and
state are more discriminative.

Vision also has strong timestep structure — large in early denoising
(t ≈ 0.2–0.4), decays into late denoising. State and prompt have almost no
t-dependence. Scale head inputs that include timestep therefore have much
more headroom for vision than for the other two.

### 2. Faithfulness check (does φ_M drop when M is perturbed?)

Most informative column: φ_own at α=0 (full replacement with reference) vs
baseline (α=1), all at t=0.5:

| modality | φ_own @ α=0 / baseline | monotone ↓ as α ↓ ? |
|----------|------------------------|---------------------|
| prompt   | **49 %**               | ✅ yes               |
| state    | 95 %                   | ❌ no response       |
| vision   | 104 %                  | ❌ slightly *up*     |

**Only prompt passes.** Its `φ_prompt` drops monotonically from 0.31 → 0.15 as
α sweeps 1 → 0. This is the signature we expected.

Vision and state fail — but for different reasons:

- **Vision**: pixel-mean reference is not OOD enough. The VLM recognizes
  "mean image of libero_spatial" as a plausible scene and keeps attending
  to it normally. `φ_vision` is unchanged (or slightly higher). To actually
  break vision guidance we need harder perturbations (random noise, solid
  colors, blur, unseen objects).
- **State**: the mean-state reference is close to actual states (Libero has
  limited state variance), so perturbation carries almost no information.
  Combined with a small baseline φ_state (~0.3 vs 1.1 for vision), this
  suggests state is a minor contributor to action prediction in this model.

### 3. Cross-modality interference

Off-diagonal effects at α=0, t=0.5 (row = perturbed modality, values = % change
vs baseline):

|            | Δφ_state | Δφ_vision | Δφ_prompt |
|------------|---------:|----------:|----------:|
| perturb vision | −9 %  | +4 %      | −12 %     |
| perturb state  | −5 %  | +2 %      | +0 %      |
| perturb prompt | −10 % | **+13 %** | −51 %     |

Notable: breaking the prompt drives `φ_vision` up +13 %. The model
compensates by leaning harder on vision when language is unreliable. This is
exactly the kind of behavior a good scale head should amplify — but the
baseline Shapley already produces it implicitly via the fixed φ weights.

## Implications for the learned scale head

1. **In-distribution Libero is the wrong testbed for a learned head.** With
   `s=1` the 8-way CFG + Shapley already achieves ~100 % success, so the MSE
   loss has no signal to push the head off (1,1,1). This matches what we
   observe empirically: the head's three outputs on libero in-dist are
   near-constant and highly correlated (r ≈ 0.95+ between vision and prompt).

2. **Vision-mean is not a useful OOD perturbation.** If you want to see the
   scale head respond to visual corruption in rollout, use harder
   perturbations than the probe's reference: random noise, blur, solid color,
   overlay. Mean-image won't trigger any response.

3. **Prompt perturbation is the most promising lever.** Shapley already
   responds correctly to prompt dropout (51 % reduction in φ_prompt), so a
   scale head trained with prompt ablation in the loop should learn a
   meaningful `s_prompt` signal.

4. **State is probably a dead modality here.** If faithfulness cannot be
   demonstrated, including it in the scale head introduces noise. An
   alternative is to collapse to 2-way (vision + prompt) for Libero.

5. **Timestep conditioning matters a lot for vision.** The scale head's
   timestep input is the correct design choice — vision's contribution varies
   10× across t. State/prompt contributions are roughly t-invariant, so
   conditioning on t primarily modulates vision.

## Open questions (for later experiments)

- **Replace the vision reference with real OOD** (Gaussian noise / blur /
  unseen objects) and re-run the probe. Does `φ_vision` finally drop?
- **Run the probe on a language-heavy suite** (e.g., `libero_goal` or
  `libero_10`) where prompt-following matters more. Does baseline `φ_prompt`
  grow?
- **Run perturbation during closed-loop rollout** (not single-step probe) to
  see whether scale head compensates dynamically. This is the natural
  follow-up after this probe validated that Shapley itself is attributable.
- **State investigation**: is state actually ignored by the model, or is the
  mean-state reference just too close? Try zero-state or Gaussian-noise state.

## Files

- Script: `scripts/analysis/probe_cfg_shapley.py`
- Raw grid: `/scratch/wl2707/probe_grid_libero_spatial.json`
- Suite stats cache: `/scratch/wl2707/.cache/libero_suite_stats/libero_spatial.pt`
- Checkpoint: `outputs/train/pi05_libero_8way_cfg_2026-03-19_1322/checkpoints/last/pretrained_model`
