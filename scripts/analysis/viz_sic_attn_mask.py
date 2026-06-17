"""Render the scale-in-chunk attention mask for one forward pass.

Loads the 8-way CFG base ckpt with scale_in_chunk_enabled + debug_save_attn_mask,
runs a single training forward, and saves the 2D mask + a zoomed view around
the scale tokens as PNGs. Also prints a per-block summary to verify the
attention rules:
  - scale rows → prefix: allowed
  - scale rows → action: blocked
  - scale rows ↔ scale rows: mutual
  - action rows → scale cols: blocked

No training, no GPU needed (CPU-slow but ~1-2 min).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import CFG_NUM_BRANCHES, PI05Policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--output-dir", default="/scratch/wl2707/.tmp/sic_attn")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load config + model with scale-in-chunk + debug flag
    with open(Path(args.checkpoint) / "config.json") as f:
        cfg_dict = json.load(f)
    inf = {k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
           for k, v in cfg_dict.get("input_features", {}).items()}
    outf = {k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in cfg_dict.get("output_features", {}).items()}
    config = PI05Config(
        input_features=inf, output_features=outf,
        cfg_enabled=True, cfg_enabled_inference=True,
        cfg_scale_head_enabled=False,
        scale_in_chunk_enabled=True,
        debug_save_attn_mask=True,
        dtype="bfloat16" if device == "cuda" else "float32",
        device=device, freeze_vision_encoder=True, train_expert_only=True,
        tokenizer_max_length=cfg_dict.get("tokenizer_max_length", 200),
        chunk_size=cfg_dict.get("chunk_size", 50),
    )
    policy = PI05Policy.from_pretrained(args.checkpoint, config=config, strict=False)
    policy.train()  # use training forward (has the full mask construction)

    # Pull a small batch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    dataset = LeRobotDataset(
        "HuggingFaceVLA/libero", root=None,
        episodes=list(range(1261, 1263)),  # libero_spatial first couple episodes
        image_transforms=None, revision=None, video_backend=None,
    )
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config, pretrained_path=args.checkpoint, dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    raw = [dataset[i] for i in range(args.batch)]
    batch = {k: v for k, v in preprocessor(raw[0]).items() if isinstance(v, torch.Tensor)}
    # Stack batch from B samples
    processed = [preprocessor(r) for r in raw]
    stacked = {}
    for k in processed[0]:
        if isinstance(processed[0][k], torch.Tensor):
            stacked[k] = torch.stack([p[k].squeeze(0) if p[k].ndim > 1 else p[k] for p in processed]).to(device)

    # Run one forward to populate the debug mask
    from lerobot.utils.constants import ACTION
    # The PI05Policy.forward handles preprocessing — instead, call model directly.
    # We need images, img_masks, tokens, masks, actions.
    # Preprocessor already ran; we have the required keys.
    from lerobot.utils.constants import (
        OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK,
    )
    img_keys = [k for k in stacked if k.startswith("observation.images.")]
    batch_for_model = {k: stacked[k] for k in img_keys}
    images, img_masks = policy._preprocess_images(batch_for_model)
    tokens = stacked[OBS_LANGUAGE_TOKENS]
    masks = stacked[OBS_LANGUAGE_ATTENTION_MASK]
    # Debug print shapes
    print("images:", [x.shape if hasattr(x, "shape") else type(x) for x in images])
    print("tokens:", tokens.shape, "masks:", masks.shape)
    B = tokens.shape[0]
    # Force chunk-shaped actions in padded action space — only shape matters for mask probe.
    actions = torch.zeros(
        B, config.chunk_size, config.max_action_dim,
        device=device, dtype=torch.float32,
    )
    print("actions:", actions.shape)

    policy.model.forward(images, img_masks, tokens, masks, actions)

    # Retrieve the saved mask
    m = policy.model._debug_attn_2d_masks  # [B, L, L] bool on CPU
    prefix_len = policy.model._debug_prefix_len
    chunk_size = policy.model._debug_chunk_size
    n_blocks = CFG_NUM_BRANCHES
    total_suffix = n_blocks * chunk_size
    n_scale = m.shape[-1] - prefix_len - total_suffix

    print(f"Mask shape: {m.shape}")
    print(f"prefix_len={prefix_len}, chunk_size={chunk_size}, n_blocks={n_blocks}, n_scale_tokens={n_scale}")
    assert n_scale == 3, f"expected 3 scale tokens, got {n_scale}"

    # Per-block rule verification (sample 0)
    mm = m[0]  # [L, L]
    L = mm.shape[0]
    scale_rows = slice(prefix_len + total_suffix, L)
    action_rows = slice(prefix_len, prefix_len + total_suffix)
    prefix_rows = slice(0, prefix_len)

    checks = {
        "scale rows → prefix (allowed)": mm[scale_rows, :prefix_len].all().item(),
        "scale rows → action (blocked)": (~mm[scale_rows, action_rows]).all().item(),
        "scale rows ↔ scale rows (mutual)": mm[scale_rows, scale_rows].all().item(),
        "action rows → scale cols (blocked)": (~mm[action_rows, scale_rows]).all().item(),
    }
    print("\nAttention rule checks (expect all True):")
    for k, v in checks.items():
        print(f"  [{'OK' if v else 'FAIL'}] {k}: {v}")

    # Render full mask for sample 0
    fig, ax = plt.subplots(figsize=(14, 14))
    ax.imshow(mm.numpy(), cmap="gray_r", interpolation="nearest", aspect="equal")
    # Annotate regions with boxes
    def box(x0, y0, w, h, color, label=None):
        ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=color, linewidth=1.2))
        if label:
            ax.text(x0 + w / 2, y0 - 2, label, color=color, fontsize=8, ha="center", va="bottom")
    # Prefix square
    box(0, 0, prefix_len, prefix_len, "blue", f"prefix ({prefix_len})")
    # 8 branches, each a chunk_size × chunk_size square on the diagonal
    for b in range(n_blocks):
        s0 = prefix_len + b * chunk_size
        box(s0, s0, chunk_size, chunk_size, "green", f"b{b}")
    # Scale tokens block
    sc0 = prefix_len + total_suffix
    box(sc0, sc0, n_scale, n_scale, "red", f"scales ({n_scale})")
    # Action→scale column block (should be all zero; annotate its region)
    box(sc0, prefix_len, n_scale, total_suffix, "red", None)
    # Scale→action row block (also zero)
    box(prefix_len, sc0, total_suffix, n_scale, "red", None)

    ax.set_title(
        f"Attention mask (sample 0) — shape {L}×{L}\n"
        f"prefix={prefix_len}, 8 branches × chunk={chunk_size}, scale tokens={n_scale}\n"
        "black = allowed, white = blocked"
    )
    ax.set_xlabel("key position"); ax.set_ylabel("query position")
    fig.tight_layout()
    full_path = outdir / "sic_attn_full.png"
    fig.savefig(full_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {full_path}")

    # Render zoomed view on the scale region: last 60×60 or so
    zoom_size = min(80, total_suffix) + n_scale
    z0 = L - zoom_size
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(mm[z0:L, z0:L].numpy(), cmap="gray_r", interpolation="nearest", aspect="equal")
    # The scale tokens occupy the last n_scale rows/cols in this view
    sc_local = zoom_size - n_scale
    box(sc_local, sc_local, n_scale, n_scale, "red", "scales")
    ax.set_title(
        f"Zoom: last {zoom_size} rows/cols (incl. scale tokens).\n"
        "Scales (red box) ↔ scales (mutual), and scales see prefix (not shown in this zoom)"
    )
    zoom_path = outdir / "sic_attn_zoom.png"
    fig.tight_layout()
    fig.savefig(zoom_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {zoom_path}")


if __name__ == "__main__":
    main()
