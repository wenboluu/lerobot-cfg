# Pi05 x0-evolution — does fine-tuning collapse multi-step denoising?

Findings as of 2026-04-26. Companion to the `outputs/analysis/x0_evolution/` data
and `outputs/analysis/pi05_diffusion_full_x0/` (the user's earlier rollout-based
analysis on pi05_libero).

## Question

After observing on libero (`pi05_libero_2026-02-23_0232`) that the model's
`x0_pred` at the **first** denoising step is essentially the executed answer —
running closed-loop with N=1 inference step matches N=10 success rate — the
question is whether this single-step collapse is a property of the **pi05
architecture** or of **deterministic fine-tuning**.

If pi05's prefix conditioning makes p(a | obs) effectively a delta function for
deterministic tasks like libero, then the diffusion process becomes a
no-op: step 1 commits to the answer, steps 2–10 are wasted. Multimodal /
distribution-rich training data (e.g. Open-X pretraining on DROID) would in
principle leave room for genuine mode-selection across steps.

## Method

Same probe code path for both models: `scripts/analysis/probe_noise_seed_diversity.py`,
K=1 noise seed per observation, 10 uniform Euler steps from τ=1 to τ=0,
recording `x0_pred = x_t − τ · v_pred(x_t, τ)` at every step. Output is
`x0_traj[N=64, num_steps=10, chunk=50, action_dim]`.

| run | model | dataset | image-key handling |
|---|---|---|---|
| in-dist baseline | `lerobot/pi05_libero_finetuned` | `HuggingFaceVLA/libero` | native (`image`, `image2`, `empty_camera_0`) |
| pretrained-only | `lerobot/pi05_base` (Open-X pretrained) | `lerobot/droid_100` (single-arm Franka) | `exterior_image_1_left → base_0_rgb`; `wrist_image_left → left_wrist_0_rgb`; `right_wrist_0_rgb` left missing → pi05's `_preprocess_images()` auto-pads with `img_mask=False` |

A first version of the DROID probe wrongly mapped `exterior_image_2_left → right_wrist_0_rgb`. That fed semantically-wrong pixels (a second exterior view) into a slot pi05_base expected to be a wrist view, inflating the apparent multi-step refinement by ~2×. The corrected probe drops the second exterior entirely; pi05's preprocessor auto-synthesizes the missing camera as `-1`-padded with `img_mask=False`, exactly as `lerobot_server.py` does at runtime.

## Metric

For each obs, define the convergence curve

```
  norm_MSE(k)  = MSE(x0_pred_k, x0_pred_final) / E[‖x0_pred_final‖²]
  % explained at step k = 1 − norm_MSE(k)
```

`% explained` is the fraction of the final answer's energy already captured at
intermediate step k. 100% means x0 has fully converged; 0% means the prediction
is at a "predict-zero" baseline.

Computed on the first 7 real action dims (pi05 internally pads to 32 with
zeros that contribute nothing to a meaningful comparison).

## Results

| step | pi05_libero / libero (in-dist) | pi05_base / droid (corrected mask) | norm-MSE ratio |
|---|---|---|---|
| 1 | **99.49%** | **93.15%** | 13.4× |
| 2 | 99.55% | 95.37% | 10.4× |
| 3 | 99.62% | 96.54% | 9.2× |
| 4 | 99.69% | 97.17% | 9.1× |
| 5 | 99.75% | 97.82% | 8.8× |
| 6 | 99.80% | 98.69% | 6.7× |
| 7 | 99.87% | 99.30% | 5.5× |
| 8 | 99.93% | 99.73% | 3.8× |
| 9 | 99.97% | 99.94% | 2.0× |
| 10 | 100% | 100% | — |

## Interpretation

- **Collapsed-fine-tuned model (pi05_libero on libero)**: 99.49% of the executed answer is already determined at step 1. Steps 2–10 collectively contribute only 0.51%. Multi-step denoising is effectively decorative — confirms the user's earlier rollout finding that N=1 inference matches N=10 success.

- **Pretrained-only model (pi05_base on droid_100)**: 93.15% of the final answer at step 1; the remaining 6.85% is contributed progressively across the next 9 steps. Smooth monotonic convergence, every step carries meaningful refinement. Roughly 13× more multi-step movement than the collapsed model.

The qualitative claim — *deterministic fine-tuning kills multi-step denoising; general pretraining preserves it* — is supported, with one important caveat below. The mechanism is straightforward: when p(a | obs) is essentially a delta function (deterministic tasks), the optimal velocity field has no curvature and Euler integration converges in one step regardless of step count. When p(a | obs) is genuinely multimodal / uncertain (real-world DROID-like data), the velocity field requires multiple steps to commit to a mode.

## Caveats

1. **OOD-confound was real and partially fixable.** The first version of the probe (mis-mapping exterior_2 → right_wrist) showed step-1 % explained at 87.7% — a 24× ratio against libero. The corrected mask brings this to 93.15% / 13.4×. The remaining gap is large enough to be qualitatively meaningful but the lesson is real: don't fake missing cameras.

2. **Cross-task / cross-distribution comparison.** pi05_libero on libero is fully in-distribution; pi05_base on droid is partially in-distribution (DROID was in pi05_base's pretraining mix, but the specific image-key remap is approximate). A cleaner control is `pi05_libero_finetuned on droid_100` — same OOD shift, no fine-tuning factor. If that probe also shows 0.5% step-1 deviation, the multi-step preservation can be attributed cleanly to *what the model was trained on*, not just *which data we probe with*.

3. **K=1 seed**. The probe records x0 trajectory under one fixed noise sample per obs. Runs with K>1 would also let us measure noise-seed diversity (does the model produce different action chunks for different ε?), a complementary multimodality signal we did not need for this comparison.

## Implications for the project

- **Single-step inference is not a free lunch — it's a symptom of training-data poverty.** N=1 matches N=10 on libero only because libero collapses pi05 into a single-step regressor. Recovering useful multi-step denoising on deterministic tasks requires a training-side intervention (e.g. the time-multiplexed loss in `project_time_multiplexed_loss.md`) — *not* an inference-time scheduling trick. This explains the null result on the power-2 schedule experiment: more steps in any region don't help when x0 is already locked in.
- **The Shapley loss decomposition's `Φ_M` curves are bounded by what's recoverable from the model's velocity prediction**, but the velocity field itself is collapsed on libero. The base model is the right testbed for studying genuine per-modality conditioning effects across τ — a future probe direction.

## Files

```
outputs/analysis/x0_evolution/
├── README.md                     # subdir guide + reproducible commands
├── pi05_base_droid.npz           # corrected probe (right_wrist masked out)
└── pi05_libero_libero.npz        # in-dist baseline

scripts/analysis/probe_noise_seed_diversity.py   # the probe (K-seed sweep + x0_traj)
scripts/analysis/run_probe_noise_seed_diversity.sbatch
scripts/analysis/run_probe_x0_libero_baseline.sbatch
```

Reproduce:
```bash
sbatch scripts/analysis/run_probe_noise_seed_diversity.sbatch   # pi05_base/droid
sbatch scripts/analysis/run_probe_x0_libero_baseline.sbatch     # pi05_libero/libero
# then the two-line aggregation script in this doc's "Metric" section
```
