"""Probe the directional alignment of φ_state, φ_vision, φ_prompt.

The learned scale head on libero in-dist produces three highly correlated
outputs (r ≈ 0.95+ between vision and prompt). One hypothesis: the three
Shapley velocity contributions φ_M themselves are collinear in action space,
in which case any linear combination produces the same direction — only
magnitude differs — and the head cannot disentangle modalities even in
principle.

This script loads the 8-way CFG checkpoint, draws a batch of libero frames,
and reports pairwise cosine similarity between the three φ vectors (per
sample, per flow timestep).

Reuses `compute_prefix_cache` + `compute_phi_from_cache` from
`probe_cfg_shapley.py`.

Usage:
  python scripts/analysis/probe_phi_directions.py \\
      --suite libero_spatial --batch 32 --output /tmp/phi_dirs.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Reuse existing probe helpers
sys.path.insert(0, str(Path(__file__).parent))
from probe_cfg_shapley import (  # noqa: E402
    SUITE_EPISODE_RANGES,
    compute_prefix_cache,
    compute_phi_from_cache,
    process_to_batch,
)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--suite", default="libero_spatial", choices=list(SUITE_EPISODE_RANGES))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--timesteps", nargs="+", type=float,
                        default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--output", default="/tmp/phi_dirs.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | suite={args.suite} | batch={args.batch} | t_grid={args.timesteps}")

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
        dtype="bfloat16" if device == "cuda" else "float32",
        device=device,
        freeze_vision_encoder=True, train_expert_only=True,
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
    for t_val in args.timesteps:
        print(f"\n=== t={t_val:.2f} ===")
        t = torch.full((B,), t_val, device=device, dtype=torch.float32)
        phi = compute_phi_from_cache(policy, cache, x_t, t)  # [B, 3, T, D]
        phi = phi[..., :real_action_dim].float()
        phi_flat = phi.reshape(B, 3, -1)  # [B, 3, T*D]

        def stat(x):
            return {"mean": x.mean().item(), "std": x.std().item(),
                    "min": x.min().item(), "max": x.max().item()}

        phi_s, phi_v, phi_p = phi_flat[:, 0], phi_flat[:, 1], phi_flat[:, 2]
        cos_sv = F.cosine_similarity(phi_s, phi_v, dim=-1)
        cos_sp = F.cosine_similarity(phi_s, phi_p, dim=-1)
        cos_vp = F.cosine_similarity(phi_v, phi_p, dim=-1)
        norm_s = phi_s.norm(dim=-1)
        norm_v = phi_v.norm(dim=-1)
        norm_p = phi_p.norm(dim=-1)

        entry = {
            "t": t_val,
            "cos_sv": stat(cos_sv), "cos_sp": stat(cos_sp), "cos_vp": stat(cos_vp),
            "norm_s_mean": norm_s.mean().item(),
            "norm_v_mean": norm_v.mean().item(),
            "norm_p_mean": norm_p.mean().item(),
        }
        results["per_t"].append(entry)
        print(f"  cos(φ_s, φ_v) = {entry['cos_sv']['mean']:+.3f} ± {entry['cos_sv']['std']:.3f}  [{entry['cos_sv']['min']:+.3f}, {entry['cos_sv']['max']:+.3f}]")
        print(f"  cos(φ_s, φ_p) = {entry['cos_sp']['mean']:+.3f} ± {entry['cos_sp']['std']:.3f}  [{entry['cos_sp']['min']:+.3f}, {entry['cos_sp']['max']:+.3f}]")
        print(f"  cos(φ_v, φ_p) = {entry['cos_vp']['mean']:+.3f} ± {entry['cos_vp']['std']:.3f}  [{entry['cos_vp']['min']:+.3f}, {entry['cos_vp']['max']:+.3f}]")
        print(f"  ‖φ‖: state={norm_s.mean().item():.3f}  vision={norm_v.mean().item():.3f}  prompt={norm_p.mean().item():.3f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
