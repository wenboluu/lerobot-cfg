"""Analyze scale outputs and φ geometry on a scale-in-chunk trained checkpoint.

Pipeline (summary, so I can correct before running):
  1. Load a scale-in-chunk ckpt (config has scale_in_chunk_enabled=True).
  2. Pull a batch of libero frames from `HuggingFaceVLA/libero`.
  3. For each timestep t in the grid, run ONE training-style forward:
     - model.forward(images, img_masks, tokens, masks, actions=0, noise=shared, time=t)
     - this populates `model._last_scales` (shape [B, 3]) via the CFGScaleInChunkHead
     - and returns v_all via the 8 CFG branches (needed to compute φ).
     Since we want v_all directly, instead of model.forward we use the inference
     helper (compute_prefix_cache + compute_phi_from_cache) — same one probe_phi_*
     used — then manually evaluate the scale-in-chunk head's output on the
     training path to get scales.
  4. Report:
     (A) Scale output statistics per modality and timestep:
         - mean/std/min/max
         - Pearson correlations r(s_s,s_v), r(s_s,s_p), r(s_v,s_p)
     (B) Per-modality φ norms (truncated to real_action_dim).
     (C) Pairwise cosine similarity between φ vectors (truncated to real_action_dim).

All statistics are aggregated across the batch per timestep.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from probe_cfg_shapley import (  # noqa: E402
    SUITE_EPISODE_RANGES,
    compute_prefix_cache,
    process_to_batch,
)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    CFG_NUM_BRANCHES,
    PI05Policy,
    _build_cfg_branch_drop_prefix_masks,
    _extend_att_mask_for_scale_tokens,
    _find_prompt_state_lengths_from_tokens,
    _shapley_phi,
    make_att_2d_masks,
)


@torch.no_grad()
def compute_vall_and_scales(policy, cache, x_t, t):
    """Run one 8-way + scale-in-chunk forward from a cached prefix.

    Returns:
        v_all:  [B, 8, chunk, action_dim]
        scales: [B, 3] (state, vision, prompt)
    """
    model = policy.model
    prefix_pad_masks = cache["prefix_pad_masks"]
    prefix_len = cache["prefix_len"]
    prefix_lang_start = cache["prefix_lang_start"]
    prompt_lens = cache["prompt_lens"]
    past_key_values = cache["past_key_values"]

    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(x_t, t)
    chunk_size = x_t.shape[1]
    batch_size = x_t.shape[0]
    n_blocks = CFG_NUM_BRANCHES
    total_action_suffix = n_blocks * chunk_size

    # Suffix × n_blocks as in the normal CFG inference path.
    suffix_embs_cfg = torch.cat([suffix_embs] * n_blocks, dim=1)
    suffix_pad_masks_cfg = torch.cat([suffix_pad_masks] * n_blocks, dim=1)
    suffix_att_masks_cfg = torch.cat([suffix_att_masks] * n_blocks, dim=1)

    # Prefix visibility with per-branch drops.
    prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, total_action_suffix, prefix_len).clone()
    branch_drop = _build_cfg_branch_drop_prefix_masks(prefix_len, prefix_lang_start, prompt_lens)
    block_drop = branch_drop.unsqueeze(2).expand(-1, -1, chunk_size, -1).reshape(
        batch_size, total_action_suffix, prefix_len
    )
    prefix_pad_2d &= ~block_drop

    # Suffix-suffix attention restricted cross-branch.
    suffix_att_2d = make_att_2d_masks(suffix_pad_masks_cfg, suffix_att_masks_cfg).clone()
    for i in range(n_blocks):
        for j in range(n_blocks):
            if i != j:
                suffix_att_2d[:, i * chunk_size:(i + 1) * chunk_size,
                              j * chunk_size:(j + 1) * chunk_size] = False

    full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

    # Append 3 scale tokens (this ckpt was trained with scale_in_chunk so we must
    # include them in the mask + suffix, else the attention shapes mismatch).
    if model.scale_in_chunk is None:
        raise RuntimeError("checkpoint has no scale_in_chunk module")
    scale_queries = model.scale_in_chunk.queries_for_batch(
        batch_size, dtype=suffix_embs_cfg.dtype, device=suffix_embs_cfg.device,
    )
    suffix_embs_cfg = torch.cat([suffix_embs_cfg, scale_queries], dim=1)
    extra_pad = torch.ones(batch_size, 3, dtype=suffix_pad_masks_cfg.dtype, device=suffix_pad_masks_cfg.device)
    suffix_pad_masks_cfg = torch.cat([suffix_pad_masks_cfg, extra_pad], dim=1)
    full_att_2d = _extend_att_mask_for_scale_tokens(
        full_att_2d, prefix_len=prefix_len, total_action_suffix=total_action_suffix, n_scale=3,
    )

    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks_cfg, dim=1) - 1

    full_att_2d_4d = model._prepare_attention_masks_4d(full_att_2d)
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

    if model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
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
    # Split scale tokens, then the remainder is action suffix.
    scale_hidden = suffix_out[:, -3:]  # [B, 3, width]
    action_suffix_out = suffix_out[:, :-3]
    v_all = model.action_out_proj(action_suffix_out.reshape(batch_size, n_blocks, chunk_size, -1))
    scales = model.scale_in_chunk.scales_from_hidden(scale_hidden)  # [B, 3]
    return v_all.float(), scales.float()


def pearson(x, y):
    xc = x - x.mean()
    yc = y - y.mean()
    denom = (xc.pow(2).sum() * yc.pow(2).sum()).sqrt()
    return (xc * yc).sum() / denom.clamp(min=1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-04-22_1739_pi05_libero_spatial_sic_retrofit/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--suite", default="libero_spatial", choices=list(SUITE_EPISODE_RANGES))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--timesteps", nargs="+", type=float,
                        default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--output", default="/scratch/wl2707/sic_scale_analysis.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | ckpt={args.checkpoint}")

    with open(Path(args.checkpoint) / "config.json") as f:
        cfg_dict = json.load(f)
    inf = {k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
           for k, v in cfg_dict.get("input_features", {}).items()}
    outf = {k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in cfg_dict.get("output_features", {}).items()}
    real_action_dim = list(outf.values())[0].shape[0]

    config = PI05Config(
        input_features=inf, output_features=outf,
        cfg_enabled=True, cfg_enabled_inference=True,
        cfg_scale_head_enabled=False,
        scale_in_chunk_enabled=True,
        dtype="bfloat16" if device == "cuda" else "float32",
        device=device, freeze_vision_encoder=True, train_expert_only=True,
        tokenizer_max_length=cfg_dict.get("tokenizer_max_length", 200),
        chunk_size=cfg_dict.get("chunk_size", 50),
    )
    policy = PI05Policy.from_pretrained(args.checkpoint, config=config, strict=False)
    policy.eval()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    start, end = SUITE_EPISODE_RANGES[args.suite]
    dataset = LeRobotDataset(
        "HuggingFaceVLA/libero", root=None,
        episodes=list(range(start, min(start + 20, end))),
        image_transforms=None, revision=None, video_backend=None,
    )
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=args.checkpoint, dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    B = args.batch
    raw = [dataset[i] for i in range(B)]
    images, img_masks, tokens, masks = process_to_batch(policy, preprocessor, raw, device)
    cache = compute_prefix_cache(policy, images, img_masks, tokens, masks)

    torch.manual_seed(0)
    x_t = torch.randn(B, config.chunk_size, config.max_action_dim, device=device)

    results = {"timesteps": args.timesteps, "per_t": []}
    print(f"\nBatch size: {B}, real_action_dim: {real_action_dim}")
    for t_val in args.timesteps:
        t = torch.full((B,), t_val, device=device, dtype=torch.float32)
        v_all, scales = compute_vall_and_scales(policy, cache, x_t, t)  # [B,8,T,D], [B,3]
        phi = _shapley_phi(v_all)[..., :real_action_dim]  # [B, 3, T, real_dim]
        phi_flat = phi.reshape(B, 3, -1)
        phi_s, phi_v, phi_p = phi_flat[:, 0], phi_flat[:, 1], phi_flat[:, 2]

        s_state = scales[:, 0]; s_vision = scales[:, 1]; s_prompt = scales[:, 2]

        def dstat(x):
            return {"mean": x.mean().item(), "std": x.std().item(),
                    "min": x.min().item(), "max": x.max().item()}

        entry = {
            "t": t_val,
            "scales": {
                "state": dstat(s_state), "vision": dstat(s_vision), "prompt": dstat(s_prompt),
                "r_state_vision": pearson(s_state, s_vision).item(),
                "r_state_prompt": pearson(s_state, s_prompt).item(),
                "r_vision_prompt": pearson(s_vision, s_prompt).item(),
            },
            "phi_norms": {
                "state": phi_s.norm(dim=-1).mean().item(),
                "vision": phi_v.norm(dim=-1).mean().item(),
                "prompt": phi_p.norm(dim=-1).mean().item(),
            },
            "phi_cos": {
                "state_vision": dstat(F.cosine_similarity(phi_s, phi_v, dim=-1)),
                "state_prompt": dstat(F.cosine_similarity(phi_s, phi_p, dim=-1)),
                "vision_prompt": dstat(F.cosine_similarity(phi_v, phi_p, dim=-1)),
            },
        }
        results["per_t"].append(entry)

        print(f"\n=== t={t_val:.2f} ===")
        print(f"  scales  state = {entry['scales']['state']['mean']:.3f} ± {entry['scales']['state']['std']:.3f}  "
              f"[{entry['scales']['state']['min']:.3f}, {entry['scales']['state']['max']:.3f}]")
        print(f"         vision = {entry['scales']['vision']['mean']:.3f} ± {entry['scales']['vision']['std']:.3f}  "
              f"[{entry['scales']['vision']['min']:.3f}, {entry['scales']['vision']['max']:.3f}]")
        print(f"         prompt = {entry['scales']['prompt']['mean']:.3f} ± {entry['scales']['prompt']['std']:.3f}  "
              f"[{entry['scales']['prompt']['min']:.3f}, {entry['scales']['prompt']['max']:.3f}]")
        print(f"  corr    r(s,v) = {entry['scales']['r_state_vision']:+.3f}   "
              f"r(s,p) = {entry['scales']['r_state_prompt']:+.3f}   "
              f"r(v,p) = {entry['scales']['r_vision_prompt']:+.3f}")
        print(f"  ‖φ‖     state = {entry['phi_norms']['state']:.3f}   "
              f"vision = {entry['phi_norms']['vision']:.3f}   "
              f"prompt = {entry['phi_norms']['prompt']:.3f}")
        print(f"  cos(φ)  s,v = {entry['phi_cos']['state_vision']['mean']:+.3f} ± {entry['phi_cos']['state_vision']['std']:.3f}   "
              f"s,p = {entry['phi_cos']['state_prompt']['mean']:+.3f} ± {entry['phi_cos']['state_prompt']['std']:.3f}   "
              f"v,p = {entry['phi_cos']['vision_prompt']['mean']:+.3f} ± {entry['phi_cos']['vision_prompt']['std']:.3f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
