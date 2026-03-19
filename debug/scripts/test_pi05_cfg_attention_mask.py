#!/usr/bin/env python
"""
Test script for PI0.5 4-way CFG: runs one forward with cfg_enabled=True and debug_save_attn_mask=True,
then plots the 2D attention mask (query vs key) for the first batch sample.

Uses the same config/setup as train_pi05_minimal.py in this folder.

Run from repo root (with env that has lerobot deps, e.g. mamba activate lerobot):
  PYTHONPATH=src python debug/scripts/test_pi05_cfg_attention_mask.py
  PYTHONPATH=src python debug/scripts/test_pi05_cfg_attention_mask.py --dataset.repo_id=HuggingFaceVLA/libero --policy.cfg_enabled=true --policy.debug_save_attn_mask=true --batch_size=2
"""

import logging
import sys
from pathlib import Path

import torch

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging


def plot_attention_mask(
    attn_2d: torch.Tensor,
    batch_idx: int,
    prefix_len: int,
    chunk_size: int,
    prefix_lang_start: int | None = None,
    prompt_lens: torch.Tensor | None = None,
    out_path: str | Path = "pi05_cfg_attention_mask.png",
):
    """Draw the 2D attention mask (query = rows, key = columns) for one batch sample."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        logging.warning("matplotlib not installed; skipping plot. Install with: pip install matplotlib")
        return

    # [Q, K]; True = can attend
    mask = attn_2d[batch_idx].numpy()
    Q, K = mask.shape

    fig, ax = plt.subplots(figsize=(14, 10))
    # Masked = white; can attend = gray with transparency
    white = (1.0, 1.0, 1.0, 1.0)
    gray_attend = (0.38, 0.42, 0.48, 0.78)
    cmap = ListedColormap([white, gray_attend])
    # extent (0, K, Q, 0): (0,0) at top-left, no extra space
    ax.imshow(
        mask.astype(float),
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        extent=(0, K, Q, 0),
    )
    ax.set_xlim(0, K)
    ax.set_ylim(Q, 0)  # y increases downward, 0 at top
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_title(f"PI0.5 CFG attention mask (batch sample {batch_idx})\nWhite = masked, Gray = can attend")

    # Frame (spines) aligned with x=0, y=0
    for spine in ax.spines.values():
        spine.set_visible(True)

    # Vertical lines: prefix end, suffix block boundaries (4 chunks)
    ax.axvline(x=prefix_len, color="cyan", linewidth=1, linestyle="--")
    for i in range(1, 5):
        x = prefix_len + i * chunk_size
        if x <= K:
            ax.axvline(x=x, color="orange", linewidth=0.8, linestyle=":")
    ax.axhline(y=prefix_len, color="cyan", linewidth=1, linestyle="--")
    for i in range(1, 5):
        y = prefix_len + i * chunk_size
        if y <= Q:
            ax.axhline(y=y, color="orange", linewidth=0.8, linestyle=":")

    if prefix_lang_start is not None:
        ax.axvline(x=prefix_lang_start, color="green", linewidth=0.8, linestyle="-", alpha=0.7)
        ax.axhline(y=prefix_lang_start, color="green", linewidth=0.8, linestyle="-", alpha=0.7)

    # Axis ticks/labels for regions: vision, lang, prefix end, chunk 0..3
    xtick_positions = [0]
    xtick_labels = ["vision"]
    if prefix_lang_start is not None:
        xtick_positions.append(prefix_lang_start)
        xtick_labels.append("lang")
    chunk_ends = [prefix_len + (i + 1) * chunk_size for i in range(4)]
    xtick_positions.extend([prefix_len] + [p for p in chunk_ends if p <= K])
    xtick_labels.extend(["prefix end"] + [f"chunk {i}" for i in range(4) if prefix_len + (i + 1) * chunk_size <= K])
    tick_pos = [p for p in xtick_positions if p <= K]
    tick_lab = [xtick_labels[i] for i, p in enumerate(xtick_positions) if p <= K]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, fontsize=8)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_lab, fontsize=8)

    # Annotations for suffix blocks: full, state+vision, state+language, state only
    n_cfg_blocks = min(4, (Q - prefix_len) // chunk_size)
    branch_labels = ["full", "state+vision", "state+language", "state only"]
    for i in range(n_cfg_blocks):
        q_start = prefix_len + i * chunk_size
        q_end = prefix_len + (i + 1) * chunk_size
        if q_end <= Q:
            label = branch_labels[i] if i < len(branch_labels) else f"block {i}"
            y_center = prefix_len + (i + 0.5) * chunk_size
            ax.text(K - 5, y_center, label, fontsize=9, ha="right", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    logging.info("Saved attention mask plot to %s", out_path)


def run_test(cfg: TrainPipelineConfig):
    cfg.validate()
    set_seed(cfg.seed or 42, accelerator=None)
    init_logging(accelerator=None)
    logging.info("Testing PI0.5 CFG attention mask (one forward, then plot)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = make_dataset(cfg)
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )
    policy = policy.to(device)

    processor_kwargs = {}
    if cfg.policy.pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": device.type},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
        }
        processor_kwargs["preprocessor_overrides"]["rename_observations_processor"] = {
            "rename_map": cfg.rename_map
        }
    if cfg.policy.pretrained_path and not cfg.resume:
        processor_kwargs["dataset_stats"] = dataset.meta.stats

    preprocessor, _ = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        **processor_kwargs,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    batch = next(iter(dataloader))
    batch = preprocessor(batch)

    # Move batch to device
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.device.type != device.type:
            batch[k] = v.to(device)

    policy.eval()
    with torch.no_grad():
        _ = policy.forward(batch)

    model = policy.model
    if getattr(model, "_debug_attn_2d_masks", None) is None:
        logging.error(
            "No _debug_attn_2d_masks on model. Set policy.config.debug_save_attn_mask=True and cfg_enabled=True."
        )
        return

    attn_2d = model._debug_attn_2d_masks
    prefix_len = getattr(model, "_debug_prefix_len", 0)
    chunk_size = getattr(model, "_debug_chunk_size", 50)
    prefix_lang_start = getattr(model, "_debug_prefix_lang_start", None)
    prompt_lens = getattr(model, "_debug_prompt_lens", None)

    logging.info("Attention mask shape: %s", tuple(attn_2d.shape))
    logging.info("prefix_len=%s, chunk_size=%s, prefix_lang_start=%s", prefix_len, chunk_size, prefix_lang_start)
    if prompt_lens is not None:
        logging.info("prompt_lens (per sample): %s", prompt_lens.tolist())

    out_path = (
        Path(cfg.output_dir) / "pi05_cfg_attention_mask.png"
        if getattr(cfg, "output_dir", None)
        else "pi05_cfg_attention_mask.png"
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    plot_attention_mask(
        attn_2d,
        batch_idx=0,
        prefix_len=prefix_len,
        chunk_size=chunk_size,
        prefix_lang_start=prefix_lang_start,
        prompt_lens=prompt_lens,
        out_path=out_path,
    )
    logging.info("Done.")


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    run_test(cfg)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.extend([
            "--policy.type=pi05",
            "--policy.pretrained_path=lerobot/pi05_libero_finetuned",
            "--dataset.repo_id=HuggingFaceVLA/libero",
            "--policy.cfg_enabled=true",
            "--policy.debug_save_attn_mask=true",
            "--policy.push_to_hub=false",
            "--policy.compile_model=false",
            "--policy.gradient_checkpointing=false",
            "--policy.dtype=bfloat16",
            "--policy.freeze_vision_encoder=true",
            "--policy.train_expert_only=true",
            "--policy.device=cuda",
            "--batch_size=2",
        ])
    register_third_party_plugins()
    main()
