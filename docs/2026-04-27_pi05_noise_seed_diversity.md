# Pi0.5 noise-seed action diversity: action-space vs EEF-endpoint

**Date:** 2026-04-27
**Ckpt:** `outputs/train/2026-02-23_0232_pi05_libero/checkpoints/last/pretrained_model` (vanilla pi05, libero-finetuned, no CFG, no scale_in_chunk)
**Dataset:** `HuggingFaceVLA/libero` episode 0
**Task text:** *"put the white mug on the left plate and put the yellow and white mug on the right plate"* — naturally a multi-stage two-object task.

## Question

Does pi05's flow-matching policy produce *multimodal* action distributions when re-sampled with different noise seeds at the same observation? The motivation was a tree-style multimodal data-collection idea: at each observation, sample K=N action chunks with different seeds, execute, branch, and harvest successful trajectories. The premise requires that K seeds at the same obs actually produce diverse strategies.

## Method

For one episode, anchor 4 observations to phases of interest:

| Phase | Frame | Selection rule |
|---|---|---|
| reach | 21 (10% in) | early free-space transit |
| pre_grasp | 91 | 3 frames before first gripper-close (94) |
| holding | 127 | midway between first close (94) and next open (161) |
| pre_release | 158 | 3 frames before first open-after-close (161) |

For each phase observation:
- Compute the prefix (vision encoder + VLM Gemma) **once** at batch=1, then `repeat_interleave` the resulting KV cache to batch=K and run the suffix denoising loop at batch=K. Pi05's `_denoise_step_single` runs the suffix forward with `use_cache=False`, so the prefix KV is read-only across denoising steps and across the K parallel seeds — no recomputation.
- K = 1024 i.i.d. noise seeds, 10 Euler steps, uniform τ schedule.
- Save action chunks `[K, 50, 7]` per phase + dataset GT chunk for reference.

Run wallclock: 54.5s for all 4 phases on one L40s. Batch=1024 on the action-expert suffix is the memory bottleneck (~30 GB at bf16); K=2048 OOMs on L40s (46 GB).

Files:
- `scripts/analysis/probe_phase_diversity.py` — the probe
- `scripts/analysis/viz_phase_diversity.py` — action-space clustering viz
- `scripts/analysis/viz_phase_endpoint.py` — EEF-endpoint viz

## Action-space clustering — and why it was misleading

Per phase: PCA the K action chunks to 10D, run KMeans for k ∈ [2, 6], record silhouette score and cluster sizes. **No auto-pick of "best k"** — that ate three iterations and got fooled by tiny-outlier splits before we read sizes properly.

Raw output (K=1024, episode 0):

| Phase | k=2 sil / sizes | k=3 sil / sizes | First-pass read |
|---|---|---|---|
| reach (off=21) | 0.92 / (1021, **3**) | 0.17 / (528, **3**, 493) | high sil at k=2 driven by 3 outliers |
| pre_grasp (off=91) | 0.85 / (904, 120) | 0.87 / (889, 120, 15) | 88/12 split, sil stays high |
| holding (off=127) | 0.91 / (897, 127) | 0.27 / (127, 422, 475) | 88/12 split, sil drops at k=3 |
| pre_release (off=158) | 0.91 / (1010, **14**) | 0.21 / (510, **14**, 500) | high sil at k=2 driven by 14 outliers |

Where k=3 silhouette stays close to k=2 (pre_grasp), the split is real. Where it collapses (reach, holding, pre_release), KMeans is artificially bisecting a single dense blob — the high k=2 score is the outlier-cluster escape, not a real second mode.

By cluster-medoid inspection (`phase_diversity_K1024_medoids.png`):
- reach: medoids overlap → **unimodal**.
- pre_grasp: medoids trace subtly different shapes in a[0], a[2], a[3] → marginal bimodality.
- holding: 12% minority medoid diverges in a[0]/a[1]/a[3] → marginal bimodality.
- pre_release: at k=3 the 510-vs-500 medoids are visually identical → **unimodal** (phantom bisection, confirmed by sil=0.21).

So the first-pass action-space reading: 2 of 4 phases marginally bimodal at 88/12; 2 of 4 unimodal.

Even that was overclaiming.

## EEF-endpoint analysis — the cleaner test

Action-space distance is the wrong metric: a small change in action[0] integrated over 50 steps could move the EEF significantly, or a "different mode" in action space could integrate to the same place. The semantic question is **where does the gripper end up after executing the chunk.**

Definition (libero convention: action[:, 0:3] is EE-XYZ delta):
```
endpoint_k = Σ_{step=0..49} action[k, step, :3]   # [K, 3]
```

Dispersion stats per phase (K=1024 seeds):

| Phase | centroid (Σ Δx, Σ Δy, Σ Δz) | per-axis std | mean radius from centroid | dispersion / centroid magnitude |
|---|---|---|---|---|
| reach | (-3.63, -18.96, -2.48) | (0.16, 0.14, 0.17) | 0.247 | **1.3%** |
| pre_grasp | (-7.74, +36.59, +5.54) | (0.14, 0.32, 0.17) | 0.337 | **0.9%** |
| holding | (-10.73, +18.58, -7.56) | (0.18, 0.16, 0.31) | 0.319 | **1.4%** |
| pre_release | (-1.87, +13.27, -3.90) | (0.11, 0.15, 0.14) | 0.205 | **1.5%** |

For reference: K i.i.d. unit-std Gaussian samples summed over 50 steps would have endpoint std = √50 ≈ 7. We see 0.15–0.34, i.e. **~30× tighter than random.** Across all four phases, K=1024 noise seeds collapse to within ~1% of the typical motion magnitude.

The XY scatter plots (`phase_endpoint_K1024.png`) show this directly: a marker-sized blob of 1024 dots regardless of which phase.

(Footnote on the GT marker: GT endpoints sit 5–12 units from the prediction centroid — that's a normalization-space mismatch. Predictions are in the policy's normalized action space; dataset GT chunks are raw. Unrelated to the dispersion question, which is scale-invariant.)

## Conclusion

**Pi05_libero is effectively deterministic with respect to noise seed on libero observations** — confirmed both at 4 sampled phases and across all 214 frames of episode 0 (full-trajectory follow-up below).

| Metric | Value | What it means |
|---|---|---|
| Median dispersion (mean_rad) | 0.25 normalized | ≈ **3–4 mm** of EEF endpoint disagreement across K=1024 seeds |
| Worst-case dispersion (max_rad) | 1.53 normalized | ≈ **2 cm** at the most extreme frame and seed |
| Dispersion / motion magnitude | 1.3% (median) | Cloud width is 1.3% of the chunk's predicted EEF travel |
| Tightness vs i.i.d. | 5–10× tighter | Far more correlated than independent samples from the policy distribution |

**Physical anchor:** A libero mug is 5–10 cm wide; gripper jaw opening is ~6 cm; the smallest LIBERO-Pro perturbations are ~5 cm. **The K=1024 endpoint cloud is smaller than the smallest object the gripper interacts with**, and the worst-case outlier is still smaller than the gripper jaw. The diversity is well below any task-relevant resolution.

The action-space silhouette of 0.85+ that initially looked like multimodality was KMeans finding meaningful *relative* structure inside an *absolutely tiny* blob — like clustering pixels in a 1-pixel-wide region. The 88/12 split for pre_grasp and holding is real in action space but integrates to a sub-1% deviation in EEF endpoint. Functionally, all 1024 seeds end up at the same place.

This is consistent with the [2026-04-26 x0-evolution finding](2026-04-26_x0_evolution_findings.md): pi05_libero converges to 99.5% of x0_final by step 1 on libero. The "multi-step refinement" is gone, and so is the noise-seed diversity that the multi-step process is supposed to produce.

## Implication for the branching-tree data collection idea

The original premise — *use noise-seed diversity from pi05_libero as the source of branching* — is dead on this ckpt. K=1024 seeds give the same answer.

To make the tree idea work you'd need one of:

1. **Sample at higher τ** — execute the partially-denoised x_t at e.g. τ=0.7 instead of τ=0. Seeds haven't converged yet at intermediate τ. Quality drops, diversity exists. Easy to test by clipping the denoising loop early.
2. **Less collapsed source policy** — pi05_base (Open-X pretrained, not libero-finetuned). The 2026-04-26 x0 probe showed pi05_base/droid retains genuine multi-step refinement. Different denoising trajectory → different action chunks per seed. Cost: lower task success, more rejected branches.
3. **Intervention-based branching** — perturb the *state* (jiggle gripper, inject one off-policy action) and let pi05 recover. Forces the deterministic policy off its single trajectory.

The diagnostic was the right call before designing the pipeline.

## Full-trajectory follow-up (T=214 frames)

After the 4-phase result, we re-ran the same probe at **every frame** of episode 0 to confirm there isn't a hidden decision moment we missed.

Setup:
- Same ckpt, same dataset, same K=1024, same prefix-share trick.
- Walk every frame `t ∈ [0, T)`, run K-seed inference, save endpoints `[T, K, 3]`.
- Wallclock: ~49 min on L40s (215 prefix forwards × ~13.5 s each).
- Script: `scripts/analysis/probe_trajectory_diversity.py`. Viz: `scripts/analysis/viz_trajectory_diversity.py`.

Headline:

| Stat | Value |
|---|---|
| avg dispersion ratio (mean_rad / |centroid|) | **1.49%** |
| max mean_rad across all frames | 0.439 (frame 8, very early) |
| max single-seed deviation (max_rad) | 1.53 (frame 95, right after gripper close) |
| max dispersion ratio | 9.14% (frame 65) — but |centroid|≈2.4 there, so ratio inflated by tiny predicted motion, not real spike |

The 4-phase result generalizes: every frame has dispersion ~1.5% of motion magnitude. No frame shows the multimodal-fan-out signature (10×+ above baseline) we'd need for noise-seed branching to work.

The "ratio spike" at frames 60-70 (visible in the bottom panel of `trajectory_diversity_K1024.png`) coincides with the gripper-open phase where the model is predicting near-zero net motion (the arm is decelerating before grasp). Absolute dispersion in that window is *below* average; only the ratio inflates.

### Physical context — how big is "0.25 dispersion"?

Endpoints live in pi05's *normalized* action space (the normalizer maps each dim's [Q01, Q99] → [−1, +1]). Reference points:

- **Per-step action std vs endpoint dispersion.** Per-step normalized action std (Δx, Δy, Δz) ≈ (0.09, 0.26, 0.26). If the K=1024 seeds were independent samples, the endpoint std (sum of 50 steps) would be √50 × per_step ≈ (0.67, 1.81, 1.86). Observed: (0.13, 0.22, 0.19). The seeds are **5–10× tighter than i.i.d. independent draws** — they're almost perfectly correlated through the denoising loop.

- **Endpoint dispersion vs predicted motion.** Median |centroid| = 19.5 (chunk-end EEF displacement in normalized units). Median mean_rad = 0.25 → 1.3% of motion. Max single-seed deviation across the episode = 1.53 → 5% of motion.

- **Translation to libero physical units (rough).** With Robosuite OSC defaults (~0.05 m per unit-action), a centroid magnitude of 19.5 corresponds to roughly **20–30 cm** of EEF travel over the chunk. Then:
  - Median dispersion ≈ **3–4 mm**
  - Worst-case across episode ≈ **2 cm**

  For comparison: libero mug ≈ 5–10 cm wide, gripper jaw opening ≈ 6 cm, smallest LIBERO-Pro perturbations ≈ 5 cm. **The K=1024 endpoint cloud is smaller than the smallest object the gripper interacts with**; the worst-case outlier is still smaller than the gripper jaw.

There isn't multimodality and there's barely *any* meaningful diversity. Pi05_libero is effectively a deterministic function (obs, prompt) → action chunk that happens to be implemented as a denoising loop.

## How to interpret the plots

### `phase_diversity_K1024.png` (8 rows × 3 cols — per-phase clustering, k=2 and k=3 stacked)

For each phase, two rows show the same data clustered at k=2 then k=3.
- **Col 1 (PCA scatter)**: PC1 vs PC2 of the K=1024 action chunks. *Read the cluster size legend* — a "balanced two-cluster split" with sizes (510, 514) means real bimodality; a "(1021, 3)" split is one big cluster + 3 outliers, regardless of how high the silhouette score looks.
- **Col 2 (integrated EE-XY)**: each line is the cumulative (Σ Δx, Σ Δy) trajectory of one of the K predicted chunks; subsampled to ≤48 traces per cluster for visibility, colored by KMeans label, GT in black. **If the K traces form a single bundle the policy is unimodal at this phase**; if they fan into 2+ visually distinct bundles, modes exist.
- **Col 3 (medoid Δx + gripper)**: solid lines = each cluster's medoid action[:, 0] (Δx); dotted lines (right axis) = each cluster's medoid action[:, 6] (gripper). Quick eyeball whether the cluster medoids trace the same shape (artificial split) or visibly different shapes (real modes).

### `phase_diversity_K1024_medoids.png` (8 rows × 7 cols — full per-dim medoids)

8 rows = 4 phases × {k=2, k=3}; 7 cols = each action dim. Each panel plots the medoid trajectory for every cluster + GT (black dashed). **The visual sanity check that beats silhouette**: when all colored lines trace on top of each other, the alleged "modes" are k-means oversplitting noise; when colored lines visibly diverge, modes might be real. We saw this kill the pre_release "50/50" claim — at k=3 the (510, 14, 500) split's 510 and 500 medoids overlap perfectly.

### `phase_endpoint_K1024.png` (4 rows × 3 cols — EEF endpoint analysis)

Each phase row:
- **Col 1 (XY scatter)**: K=1024 dots = endpoint Σ Δxyz across the 50-step chunk, projected to XY. Centroid (×) and GT endpoint (★) annotated. **Tight blob = unimodal; fanned = multimodal.** All four phases show a tight blob the size of a marker.
- **Col 2 (Z marginal histogram)**: distribution of the Z component. Should be unimodal (one peak) if the policy is. Bimodality here would mean different "lift heights" per seed.
- **Col 3 (dispersion histogram)**: distribution of `‖endpoint − centroid‖` across K seeds. If everything is in one tight blob, this is a bell curve near zero. **The mean of this histogram is the most important number on the figure** — divide by |centroid| (annotated in title) for the dispersion ratio.

### `trajectory_diversity_K1024.png` — full-episode dispersion timeline

4 panels stacked vertically, x-axis = frame index 0..213 in all panels.

**Panel 1 (the headline): mean_rad + max_rad vs frame.**
- Blue: average ‖endpoint − centroid‖ across the K=1024 seeds at each frame.
- Red: the single most extreme seed's distance from centroid.
- Vertical lines: green dashed = gripper close events (94, 207); orange dotted = gripper open events (40, 161).
- **Read it as:** is the blue line *flat* at its baseline (~0.25), or does it *spike multi-fold* at any frame, especially aligned with a gripper event? A multi-fold spike at a gripper event would be the multimodal-decision signature we're testing for.
- **What we see:** blue stays in [0.15, 0.44] — peak is only 1.7× baseline. No multimodal spike anywhere.

**Panel 2: per-axis std (Σ Δx, Σ Δy, Σ Δz) vs frame.**
- The three components of the endpoint std across K seeds at each frame.
- Tells you *which axis* drives any variance. A Z-spike at the grasp moment, for instance, would mean different "approach heights" — that's a structurally interesting kind of multimodality.
- **What we see:** all three axes ~0.15, with a small std_z bump near frames 110–115 (mid-transport), but absolute magnitude unchanged.

**Panel 3: centroid XY path, color = frame index.**
- A smooth XY scatter of the per-frame centroid (the mean predicted endpoint), colored purple → yellow as the episode progresses.
- This is a sanity check on the prediction itself — *not* a diversity panel. A discontinuity here would mean the model's predicted-future-EEF suddenly switched plans between adjacent frames.
- **What we see:** a smooth curve, no jumps.

**Panel 4 (the cross-check): gripper cmd + dispersion ratio.**
- Black (left axis): gripper command from the demo (−1 closed, +1 open).
- Red (right axis): `mean_rad / |centroid|`, i.e. relative dispersion.
- **The trap this panel exposes:** if the red ratio spikes at some frame while panel 1's blue line is *flat* at the same frame, the ratio is inflated by division (centroid magnitude near zero, not real diversity).
- **What we see:** red spikes to ~9% near frames 60–70, but panel 1's blue is flat there. Cross-checked: |centroid| ≈ 2.4 in that window because the model predicts near-zero net motion (arm decelerating before grasp). Inflation, not multimodality.

**Bottom line for this figure:** panels 1 and 4 are the only two you usually need. If panel 1 is flat → no multimodality regardless of what panel 4 shows. If panel 1 spikes and panel 4's ratio also spikes at the same frame → real multimodal moment.

## Files

- `outputs/analysis/multimodal_probe/phase_diversity_K1024.npz` — phase probe data, schema in README
- `outputs/analysis/multimodal_probe/phase_diversity_K1024.png` — per-phase clustering at k=2 and k=3
- `outputs/analysis/multimodal_probe/phase_diversity_K1024_medoids.png` — per-cluster medoid action chunks across all 7 dims
- `outputs/analysis/multimodal_probe/phase_diversity_K1024_summary.txt` — silhouette × sizes table per k
- `outputs/analysis/multimodal_probe/phase_endpoint_K1024.png` — EEF endpoint XY scatter, Z marginal, dispersion histogram
- `outputs/analysis/multimodal_probe/phase_endpoint_K1024.txt` — endpoint centroid + per-axis std + dispersion stats
- `outputs/analysis/multimodal_probe/trajectory_diversity_K1024.npz` — full-trajectory probe data, `[T, K, 3]` endpoints + sub-sampled chunks
- `outputs/analysis/multimodal_probe/trajectory_diversity_K1024.png` — dispersion-along-trajectory + gripper annotation
- `outputs/analysis/multimodal_probe/trajectory_diversity_K1024.txt` — per-frame stats table
