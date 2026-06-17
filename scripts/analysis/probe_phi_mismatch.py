"""Test whether cos(φ_vision, φ_prompt) drops when the prompt contradicts the scene.

Hypothesis: the near-collinearity of φ_vision ≈ φ_prompt we observe on
libero-in-dist (cos ≈ 0.86 at t=0.1) is a task-alignment artifact — the
prompt and scene redundantly encode the same goal. If we feed the model the
SAME image with a DIFFERENT task's prompt, the two conditioning signals now
disagree, and φ_vision should push in a different direction than φ_prompt
(cos drops, possibly negative).

If the hypothesis holds, it's a clean validation: the Shapley decomposition
IS attributing correctly — collinearity on in-dist is about the data, not
about a broken framework.

Setup:
  - Same B samples from libero_spatial
  - Condition A (matched): original prompt ↔ original scene
  - Condition B (mismatched): each sample keeps its scene but gets a
    different sample's prompt (cyclic shift by B/2)
  - Compare cos(φ_v, φ_p), cos(φ_s, φ_p) under A vs B at a few timesteps
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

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
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--timesteps", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--output", default="/tmp/phi_mismatch.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | suite={args.suite} | batch={args.batch}")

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
        device=device, freeze_vision_encoder=True, train_expert_only=True,
        tokenizer_max_length=cfg_dict.get("tokenizer_max_length", 200),
        chunk_size=cfg_dict.get("chunk_size", 50),
    )
    policy = PI05Policy.from_pretrained(args.checkpoint, config=config, strict=False)
    policy.eval()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    # Pull one episode from EACH of the 40 tasks across all 4 suites so the prompt
    # pool is semantically diverse (pick-up-bowl vs pick-up-alphabet-soup vs stove vs ...).
    # Episode 0 of each suite is task 0 of that suite; suites are [libero_10, goal, object, spatial]
    # → episodes 0, 40, 80, ... hit different task indices. Use one episode per task:
    # per-suite starts + stride of ~1 episode gives a mix.
    # Simplest: take episodes [0, 40, 80, ..., 380] from libero_10 (tasks 0-9),
    # [400, 440, ...] from libero_goal, etc. But actually easier: just take N episodes
    # across the full dataset uniformly.
    total_eps = 1693
    stride = max(1, total_eps // 40)
    eps = [i * stride for i in range(40)]
    dataset = LeRobotDataset(
        "HuggingFaceVLA/libero", root=None,
        episodes=eps,
        image_transforms=None, revision=None, video_backend=None,
    )
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=args.checkpoint, dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    # Pick samples from DIFFERENT task strings so shuffle yields real mismatch.
    # Walk episode boundaries: take one frame from each of the first args.batch distinct
    # tasks. If the suite has fewer tasks than args.batch, collect what's available.
    raw_matched = []
    seen_tasks = set()
    i = 0
    while len(raw_matched) < args.batch and i < len(dataset):
        s = dataset[i]
        t = s.get("task", "") if isinstance(s, dict) else ""
        if t not in seen_tasks:
            raw_matched.append(s)
            seen_tasks.add(t)
        i += 1
    B = len(raw_matched)
    print(f"Collected {B} samples from {len(seen_tasks)} distinct tasks (requested {args.batch})")
    print("Task strings (first 5):")
    for s in raw_matched[:5]:
        print(f"  - {s.get('task', '')[:80]}")

    # Run matched first; get tokens/images/masks
    images, img_masks, tokens_m, masks_m = process_to_batch(policy, preprocessor, raw_matched, device)

    # Build mismatched by shifting tokens/masks by B/2 — scene unchanged, prompt swapped.
    shift = B // 2
    perm = torch.tensor([(i + shift) % B for i in range(B)], dtype=torch.long, device=device)
    tokens_mm = tokens_m[perm]
    masks_mm = masks_m[perm]

    # Sanity check: ensure the tokens actually differ
    diff_frac = (tokens_m != tokens_mm).any(dim=-1).float().mean().item()
    print(f"Fraction of samples whose tokens changed under shift: {diff_frac:.2f}")

    # Run both conditions
    results = {"timesteps": args.timesteps, "matched": [], "mismatched": [], "pairs": []}
    for label, tokens, masks in (("matched", tokens_m, masks_m), ("mismatched", tokens_mm, masks_mm)):
        cache = compute_prefix_cache(policy, images, img_masks, tokens, masks)
        torch.manual_seed(0)
        x_t = torch.randn(B, config.chunk_size, config.max_action_dim, device=device)
        print(f"\n=== {label.upper()} ===")
        for t_val in args.timesteps:
            t = torch.full((B,), t_val, device=device, dtype=torch.float32)
            phi = compute_phi_from_cache(policy, cache, x_t, t)[..., :real_action_dim].float()
            phi_flat = phi.reshape(B, 3, -1)
            phi_s, phi_v, phi_p = phi_flat[:, 0], phi_flat[:, 1], phi_flat[:, 2]
            cos_sv = F.cosine_similarity(phi_s, phi_v, dim=-1)
            cos_sp = F.cosine_similarity(phi_s, phi_p, dim=-1)
            cos_vp = F.cosine_similarity(phi_v, phi_p, dim=-1)

            def st(x):
                return {"mean": x.mean().item(), "std": x.std().item(),
                        "min": x.min().item(), "max": x.max().item()}

            entry = {
                "t": t_val,
                "cos_sv": st(cos_sv), "cos_sp": st(cos_sp), "cos_vp": st(cos_vp),
                "norm_s_mean": phi_s.norm(dim=-1).mean().item(),
                "norm_v_mean": phi_v.norm(dim=-1).mean().item(),
                "norm_p_mean": phi_p.norm(dim=-1).mean().item(),
            }
            results[label].append(entry)
            print(f"  t={t_val:.2f}  cos(s,v)={entry['cos_sv']['mean']:+.3f}  "
                  f"cos(s,p)={entry['cos_sp']['mean']:+.3f}  "
                  f"cos(v,p)={entry['cos_vp']['mean']:+.3f}  "
                  f"‖φ_p‖={entry['norm_p_mean']:.2f}")

    # Pairwise delta
    print("\n=== DELTA (mismatched − matched) ===")
    for a, b in zip(results["matched"], results["mismatched"]):
        d_sv = b["cos_sv"]["mean"] - a["cos_sv"]["mean"]
        d_sp = b["cos_sp"]["mean"] - a["cos_sp"]["mean"]
        d_vp = b["cos_vp"]["mean"] - a["cos_vp"]["mean"]
        d_np = b["norm_p_mean"] - a["norm_p_mean"]
        results["pairs"].append({"t": a["t"], "d_sv": d_sv, "d_sp": d_sp, "d_vp": d_vp, "d_norm_p": d_np})
        print(f"  t={a['t']:.2f}  Δcos(s,v)={d_sv:+.3f}  Δcos(s,p)={d_sp:+.3f}  "
              f"Δcos(v,p)={d_vp:+.3f}  Δ‖φ_p‖={d_np:+.2f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
