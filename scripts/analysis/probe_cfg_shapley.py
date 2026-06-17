"""Grid probe for CFG-Shapley modality attribution.

For each modality M ∈ {vision, state, prompt}, interpolate the input between
its baseline value and a "null" reference at 7 intensity levels
(α ∈ {0, 1/6, …, 1}), compute the per-modality Shapley φ values at 9 flow
timesteps (t ∈ {0.1, …, 0.9}), and average across 3 seeds. The result is a
dose-response surface φ(α, t) that quantifies how much each modality
contributes as a function of "how much original signal is retained" and
"where in the denoising process we are".

Null references are suite-level means (cached):
  - vision: pixel-wise mean image over the suite (in-distribution reference,
            avoids triggering an OOD VLM response).
  - state:  element-wise mean state vector over the suite.
  - prompt: random token dropout at rate (1 − α); the 3-token "State: "
            marker is exempt so attention-mask topology stays fixed.

At α = 1 the modality is untouched (baseline); at α = 0 the modality is
replaced entirely by the reference.

Usage (on a GPU node):
  python scripts/analysis/probe_cfg_shapley.py \\
      --suite libero_spatial --batch 128 --seeds 3 --output /tmp/probe_grid.json
"""

from __future__ import annotations

import argparse
import json
import random as _random
from pathlib import Path

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import (
    PI05Policy,
    _find_prompt_state_lengths_from_tokens,
    _build_cfg_branch_drop_prefix_masks,
    _shapley_phi,
    make_att_2d_masks,
    CFG_NUM_BRANCHES,
)


# ---------------------------------------------------------------------------
# Suite mapping (copied from scripts/analysis/libero_suite_episodes.py to keep
# this script self-contained).
# ---------------------------------------------------------------------------
SUITE_EPISODE_RANGES = {
    "libero_10":      (0, 379),
    "libero_goal":    (379, 807),
    "libero_object":  (807, 1261),
    "libero_spatial": (1261, 1693),
}


CACHE_DIR = Path("/scratch/wl2707/.cache/libero_suite_stats")


# ===========================================================================
# Suite-level reference statistics (cached).
# ===========================================================================


def load_or_compute_suite_stats(suite: str, n_samples: int = 500) -> dict[str, torch.Tensor]:
    """Return per-camera pixel-mean images and a per-dim state mean for a Libero suite.

    Computed once and cached at `CACHE_DIR/<suite>.pt`. Used as the α=0 null
    reference for vision and state interventions.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{suite}.pt"
    if cache_path.exists():
        stats = torch.load(cache_path, weights_only=False)
        print(f"  loaded cached suite stats: {cache_path}")
        return stats

    print(f"  computing suite stats for {suite} (first {n_samples} frames)...")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    start, end = SUITE_EPISODE_RANGES[suite]
    # Only load a handful of episodes — 500 frames is plenty for a pixel mean.
    eps = list(range(start, min(start + 5, end)))
    dataset = LeRobotDataset(
        "HuggingFaceVLA/libero", root=None, episodes=eps,
        image_transforms=None, revision=None, video_backend=None,
    )

    img_sums: dict[str, torch.Tensor] = {}
    state_sum: torch.Tensor | None = None
    count = 0
    for i in range(min(n_samples, len(dataset))):
        frame = dataset[i]
        for k, v in frame.items():
            if k.startswith("observation.images.") and isinstance(v, torch.Tensor):
                img = v if v.ndim == 3 else v.squeeze(0)  # [C, H, W]
                if k not in img_sums:
                    img_sums[k] = torch.zeros_like(img, dtype=torch.float32)
                img_sums[k] += img.float()
        if isinstance(frame.get("observation.state"), torch.Tensor):
            s = frame["observation.state"].float()
            if state_sum is None:
                state_sum = torch.zeros_like(s)
            state_sum += s
        count += 1

    stats = {
        "images": {k: (v / count) for k, v in img_sums.items()},
        "state": (state_sum / count) if state_sum is not None else None,
        "n_samples": count,
        "suite": suite,
    }
    torch.save(stats, cache_path)
    print(f"  cached to {cache_path}")
    return stats


# ===========================================================================
# Raw-input perturbations, parameterized by intensity α ∈ [0, 1].
# α = 1 → untouched; α = 0 → full replacement with reference.
# ===========================================================================


def perturb_vision_alpha(sample: dict, alpha: float, ref_images: dict[str, torch.Tensor]) -> dict:
    """Linear blend each image toward the suite-mean image."""
    out = dict(sample)
    if alpha >= 1.0:
        return out
    for k, v in out.items():
        if k.startswith("observation.images.") and isinstance(v, torch.Tensor):
            ref = ref_images.get(k)
            if ref is None:
                continue
            img = v if v.ndim == 3 else v.squeeze(0)
            blended = alpha * img.float() + (1.0 - alpha) * ref.to(img.dtype).float()
            blended = blended.to(img.dtype)
            out[k] = blended.unsqueeze(0) if v.ndim == 4 else blended
    return out


def perturb_state_alpha(sample: dict, alpha: float, ref_state: torch.Tensor | None) -> dict:
    """Linear blend state vector toward the suite-mean state (or zero if no ref)."""
    out = dict(sample)
    if alpha >= 1.0:
        return out
    s = out.get("observation.state")
    if not isinstance(s, torch.Tensor):
        return out
    ref = ref_state.to(s.dtype) if ref_state is not None else torch.zeros_like(s)
    out["observation.state"] = alpha * s + (1.0 - alpha) * ref
    return out


def perturb_prompt_alpha(sample: dict, alpha: float, rng: _random.Random) -> dict:
    """Random word dropout at rate (1 − α). Preserves marker implicitly
    because dropout acts on the raw task string BEFORE tokenization — the
    processor re-adds the 'State: ' marker based on sample structure.
    """
    out = dict(sample)
    if alpha >= 1.0:
        return out
    task = out.get("task", "")
    if not isinstance(task, str):
        return out
    words = task.split()
    if len(words) <= 1:
        return out
    # Keep each word independently with prob alpha. Guarantee at least one word.
    kept = [w for w in words if rng.random() < alpha]
    if not kept:
        kept = [rng.choice(words)]
    out["task"] = " ".join(kept)
    return out


# ===========================================================================
# Forward-pass helpers — split prefix (expensive) from per-timestep suffix
# so we can share prefix across all t values at a given (modality, α).
# ===========================================================================


@torch.no_grad()
def compute_prefix_cache(
    policy: PI05Policy,
    images: list[torch.Tensor],
    img_masks: list[torch.Tensor],
    tokens: torch.Tensor,
    masks: torch.Tensor,
) -> dict:
    """Run prefix (vision + language) forward once; return KV cache + metadata."""
    model = policy.model
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, tokens, masks)
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_4d = model._prepare_attention_masks_4d(prefix_att_2d)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa

    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_4d,
        position_ids=prefix_pos,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    prefix_len = prefix_pad_masks.shape[1]
    num_lang = tokens.shape[1]
    prefix_lang_start = prefix_len - num_lang
    prompt_lens, _ = _find_prompt_state_lengths_from_tokens(tokens, masks)

    return {
        "past_key_values": past_key_values,
        "prefix_pad_masks": prefix_pad_masks,
        "prefix_len": prefix_len,
        "prefix_lang_start": prefix_lang_start,
        "prompt_lens": prompt_lens,
    }


@torch.no_grad()
def compute_phi_from_cache(
    policy: PI05Policy,
    cache: dict,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
) -> torch.Tensor:
    """Given a cached prefix, run one suffix forward (8-way CFG) at (x_t, t) → φ."""
    model = policy.model
    prefix_pad_masks = cache["prefix_pad_masks"]
    prefix_len = cache["prefix_len"]
    prefix_lang_start = cache["prefix_lang_start"]
    prompt_lens = cache["prompt_lens"]
    past_key_values = cache["past_key_values"]

    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(x_t, timestep)
    chunk_size = x_t.shape[1]
    batch_size = x_t.shape[0]
    n_blocks = CFG_NUM_BRANCHES

    suffix_embs_cfg = torch.cat([suffix_embs] * n_blocks, dim=1)
    suffix_pad_masks_cfg = torch.cat([suffix_pad_masks] * n_blocks, dim=1)
    suffix_att_masks_cfg = torch.cat([suffix_att_masks] * n_blocks, dim=1)
    total_suffix = n_blocks * chunk_size

    prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, total_suffix, prefix_len).clone()
    branch_drop = _build_cfg_branch_drop_prefix_masks(prefix_len, prefix_lang_start, prompt_lens)
    block_drop = branch_drop.unsqueeze(2).expand(-1, -1, chunk_size, -1).reshape(
        batch_size, total_suffix, prefix_len
    )
    prefix_pad_2d &= ~block_drop

    suffix_att_2d = make_att_2d_masks(suffix_pad_masks_cfg, suffix_att_masks_cfg).clone()
    for i in range(n_blocks):
        for j in range(n_blocks):
            if i != j:
                suffix_att_2d[
                    :, i * chunk_size : (i + 1) * chunk_size, j * chunk_size : (j + 1) * chunk_size
                ] = False

    full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks_cfg, dim=1) - 1
    full_att_2d_4d = model._prepare_attention_masks_4d(full_att_2d)
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa

    if (
        model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        == torch.bfloat16
    ):
        suffix_embs_cfg = suffix_embs_cfg.to(dtype=torch.bfloat16)

    outputs_embeds, _ = model.paligemma_with_expert.forward(
        attention_mask=full_att_2d_4d,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=[None, suffix_embs_cfg],
        use_cache=False,
        adarms_cond=[None, adarms_cond],
    )
    suffix_out = outputs_embeds[1].to(dtype=torch.float32)
    v_all = model.action_out_proj(suffix_out.reshape(batch_size, n_blocks, chunk_size, -1))
    return _shapley_phi(v_all)  # [B, 3, chunk, action_dim]


def rms_per_modality(phi: torch.Tensor, real_action_dim: int) -> torch.Tensor:
    """[B, 3, chunk, action_dim] → [B, 3] per-sample, per-modality RMS."""
    return phi[..., :real_action_dim].float().pow(2).mean(dim=(2, 3)).sqrt()


# ===========================================================================
# Batch assembly: raw samples → tensor batch ready for the model.
# ===========================================================================


def process_to_batch(
    policy: PI05Policy,
    preprocessor,
    raws: list[dict],
    device: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    processed = [preprocessor(r) for r in raws]
    img_keys = [k for k in processed[0] if k.startswith("observation.images.")]

    def stack(key):
        vals = [p[key] for p in processed]
        if isinstance(vals[0], torch.Tensor):
            return torch.stack([v.squeeze(0) if v.ndim > vals[0].ndim - 1 else v for v in vals]).to(device)
        return vals

    batch = {k: stack(k) for k in img_keys}
    images, img_masks = policy._preprocess_images(batch)
    tokens = stack(OBS_LANGUAGE_TOKENS)
    masks = stack(OBS_LANGUAGE_ATTENTION_MASK)
    return images, img_masks, tokens, masks


# ===========================================================================
# Main
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--suite", default="libero_spatial", choices=list(SUITE_EPISODE_RANGES))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--output",
        default="outputs/analysis/cfg_shapley_probes/probe_grid_libero_spatial.json",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Suite: {args.suite} | batch={args.batch} | seeds={args.seeds} | device={device}")

    # -------- Config + model --------
    with open(Path(args.checkpoint) / "config.json") as f:
        cfg_dict = json.load(f)
    inf = {
        k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
        for k, v in cfg_dict.get("input_features", {}).items()
    }
    outf = {
        k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
        for k, v in cfg_dict.get("output_features", {}).items()
    }
    real_action_dim = list(outf.values())[0].shape[0]
    config = PI05Config(
        input_features=inf, output_features=outf,
        cfg_enabled=True, cfg_enabled_inference=True,
        cfg_scale_head_enabled=True,
        dtype="bfloat16", device=device,
        freeze_vision_encoder=True, train_expert_only=True,
        tokenizer_max_length=cfg_dict.get("tokenizer_max_length", 200),
        chunk_size=cfg_dict.get("chunk_size", 50),
    )
    policy = PI05Policy.from_pretrained(args.checkpoint, config=config, strict=False)
    policy.eval()

    # -------- Dataset + preprocessor --------
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    start, end = SUITE_EPISODE_RANGES[args.suite]
    # Enough episodes to give us args.batch * args.seeds distinct frames.
    needed_frames = args.batch * args.seeds
    dataset = LeRobotDataset(
        "HuggingFaceVLA/libero", root=None,
        episodes=list(range(start, min(start + 20, end))),  # ~20 episodes, plenty of frames
        image_transforms=None, revision=None, video_backend=None,
    )
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=args.checkpoint, dataset_stats=dataset.meta.stats,
    )
    total_frames = len(dataset)
    print(f"Dataset frames available: {total_frames} (need {needed_frames})")
    assert total_frames >= needed_frames, "dataset too small for requested batch × seeds"

    # -------- Suite reference statistics (cached) --------
    print("\n=== Suite reference statistics ===")
    suite_stats = load_or_compute_suite_stats(args.suite)
    # Keep references on CPU — we apply perturbations to raw samples BEFORE `.to(device)`,
    # so raw tensors are still on CPU when we blend with the reference.
    ref_images = {k: v.cpu() for k, v in suite_stats["images"].items()}
    ref_state = suite_stats["state"].cpu() if suite_stats["state"] is not None else None

    # -------- Grid --------
    ALPHAS = [i / 6.0 for i in range(7)]  # {0, 1/6, 2/6, …, 1}
    TIMESTEPS = [round(0.1 * i, 2) for i in range(1, 10)]  # {0.1, …, 0.9}
    MODALITIES = ["vision", "state", "prompt"]
    print(f"\nGrid: α×t = {len(ALPHAS)}×{len(TIMESTEPS)} | modalities: {MODALITIES}")

    # results[modality][alpha_idx][t_idx] = list over seeds of [B, 3] tensors
    results: dict[str, list[list[list[torch.Tensor]]]] = {
        m: [[[] for _ in TIMESTEPS] for _ in ALPHAS] for m in MODALITIES
    }
    # baselines[t_idx] = list over seeds of [B, 3] tensors (shared across modalities)
    baselines: list[list[torch.Tensor]] = [[] for _ in TIMESTEPS]

    def apply_perturbation(modality: str, alpha: float, raws: list[dict], rng: _random.Random) -> list[dict]:
        if modality == "vision":
            return [perturb_vision_alpha(s, alpha, ref_images) for s in raws]
        if modality == "state":
            return [perturb_state_alpha(s, alpha, ref_state) for s in raws]
        if modality == "prompt":
            return [perturb_prompt_alpha(s, alpha, rng) for s in raws]
        raise ValueError(modality)

    # -------- Main grid loop --------
    B = args.batch
    for seed in range(args.seeds):
        print(f"\n=== Seed {seed} ===")
        torch.manual_seed(seed)
        rng = _random.Random(seed)

        # Pick B distinct frames for this seed, disjoint across seeds
        offset = seed * B
        raw_samples = [dataset[offset + i] for i in range(B)]

        # Shared per-seed noise/x_t so timestep comparisons are paired.
        noise = torch.randn(B, config.chunk_size, config.max_action_dim, device=device)
        x_t = noise

        # ---- Baseline (α = 1, no perturbation) ----
        print("  baseline (α=1)...")
        images, img_masks, tokens, masks = process_to_batch(policy, preprocessor, raw_samples, device)
        cache = compute_prefix_cache(policy, images, img_masks, tokens, masks)
        for t_idx, t_val in enumerate(TIMESTEPS):
            t = torch.full((B,), t_val, device=device, dtype=torch.float32)
            phi = compute_phi_from_cache(policy, cache, x_t, t)
            baselines[t_idx].append(rms_per_modality(phi, real_action_dim).cpu())

        # ---- Perturbed: (modality, α≠1) ----
        for modality in MODALITIES:
            for a_idx, alpha in enumerate(ALPHAS):
                if alpha >= 1.0:
                    # α=1 is baseline; reuse already-computed phi
                    for t_idx in range(len(TIMESTEPS)):
                        results[modality][a_idx][t_idx].append(baselines[t_idx][-1])
                    continue
                tag = f"  {modality} α={alpha:.2f}..."
                print(tag, end="", flush=True)
                perturbed_raws = apply_perturbation(modality, alpha, raw_samples, rng)
                images_p, img_masks_p, tokens_p, masks_p = process_to_batch(
                    policy, preprocessor, perturbed_raws, device
                )
                cache_p = compute_prefix_cache(policy, images_p, img_masks_p, tokens_p, masks_p)
                for t_idx, t_val in enumerate(TIMESTEPS):
                    t = torch.full((B,), t_val, device=device, dtype=torch.float32)
                    phi = compute_phi_from_cache(policy, cache_p, x_t, t)
                    results[modality][a_idx][t_idx].append(rms_per_modality(phi, real_action_dim).cpu())
                print(" done")

    # -------- Aggregate --------
    # For each cell: concatenate over seeds (giving B*seeds samples), take mean + std.
    print("\n=== Aggregating ===")
    grid = {
        "alphas": ALPHAS,
        "timesteps": TIMESTEPS,
        "modalities": MODALITIES,
        "baseline_mean": [],
        "baseline_std": [],
        "perturbed_mean": {m: [[None] * len(TIMESTEPS) for _ in ALPHAS] for m in MODALITIES},
        "perturbed_std":  {m: [[None] * len(TIMESTEPS) for _ in ALPHAS] for m in MODALITIES},
        "args": vars(args),
    }
    for t_idx in range(len(TIMESTEPS)):
        phi_all = torch.cat(baselines[t_idx], dim=0)  # [B*seeds, 3]
        grid["baseline_mean"].append(phi_all.mean(dim=0).tolist())
        grid["baseline_std"].append(phi_all.std(dim=0).tolist())

    for m in MODALITIES:
        for a_idx in range(len(ALPHAS)):
            for t_idx in range(len(TIMESTEPS)):
                phi_all = torch.cat(results[m][a_idx][t_idx], dim=0)
                grid["perturbed_mean"][m][a_idx][t_idx] = phi_all.mean(dim=0).tolist()
                grid["perturbed_std"][m][a_idx][t_idx] = phi_all.std(dim=0).tolist()

    # -------- Save + print summary --------
    with open(args.output, "w") as f:
        json.dump(grid, f, indent=2)
    print(f"\nSaved grid to {args.output}")

    # Quick printable summary: diagonal (same modality) φ at t=0.5
    t_mid = len(TIMESTEPS) // 2
    print(f"\nφ_M at t={TIMESTEPS[t_mid]} vs α (each modality's own φ)")
    mod_idx = {"state": 0, "vision": 1, "prompt": 2}
    header = f"{'α':>6}  " + "  ".join(f"{m:>16s}" for m in MODALITIES)
    print(header)
    for a_idx, alpha in enumerate(ALPHAS):
        row = f"{alpha:>6.3f}  "
        for m in MODALITIES:
            mean = grid["perturbed_mean"][m][a_idx][t_mid][mod_idx[m]]
            std = grid["perturbed_std"][m][a_idx][t_mid][mod_idx[m]]
            row += f"{mean:>8.4f}±{std:<6.4f}  "
        print(row)

    # Also show baseline at t=0.5 for reference
    b_mean = grid["baseline_mean"][t_mid]
    b_std = grid["baseline_std"][t_mid]
    print(f"\nBaseline at t={TIMESTEPS[t_mid]}: "
          f"φ_state={b_mean[0]:.4f}±{b_std[0]:.4f}  "
          f"φ_vision={b_mean[1]:.4f}±{b_std[1]:.4f}  "
          f"φ_prompt={b_mean[2]:.4f}±{b_std[2]:.4f}")


if __name__ == "__main__":
    main()
