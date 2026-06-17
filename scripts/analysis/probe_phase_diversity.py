#!/usr/bin/env python
"""Per-phase mode diversity probe for pi05.

For one libero episode, sample 4 phase-anchored observations (reach,
pre-grasp, holding, pre-release), run K-seed inference at each one with a
*shared* prefix KV cache, and dump the resulting K action chunks per phase
for clustering analysis.

The discriminator we care about isn't entropy — it's cluster structure of the
K samples (multimodality vs. hesitation). This script just collects the
samples; clustering is downstream.

Output schema (npz):
    actions        [P, K, chunk, action_dim]   float32, K seeds per phase
    gt_actions     [P, chunk, action_dim]      float32, dataset GT chunk
    phase_names    [P]                          str
    phase_offsets  [P]                          int64, frame offset within episode
    task_texts     [P]                          str
    episode_idx, K, num_inference_steps        scalar metadata
    ckpt, dataset                               scalar str metadata
"""

from __future__ import annotations

import argparse
import time as _time
from pathlib import Path

import numpy as np
import torch


GRIPPER_DIM = 6  # libero convention: dim 6 is the gripper command
GRIPPER_THRESH = 0.0  # libero gripper actions are typically ±1


def find_gripper_transitions(actions: np.ndarray) -> tuple[list[int], list[int]]:
    """Return (close_event_idxs, open_event_idxs) within an episode."""
    g = actions[:, GRIPPER_DIM]
    sign = (g > GRIPPER_THRESH).astype(np.int8)
    diff = np.diff(sign)
    closes = (np.where(diff < 0)[0] + 1).tolist()  # open → closed
    opens = (np.where(diff > 0)[0] + 1).tolist()   # closed → open
    return closes, opens


def pick_phase_frames(actions: np.ndarray) -> list[tuple[str, int, str]]:
    """Pick 4 phase frame offsets within the episode + a debug note."""
    T = len(actions)
    closes, opens = find_gripper_transitions(actions)

    reach = max(2, T // 10)

    if closes:
        pre_grasp = max(0, closes[0] - 3)
        opens_after = [o for o in opens if o > closes[0]]
        if opens_after:
            holding = (closes[0] + opens_after[0]) // 2
            pre_release = max(0, opens_after[0] - 3)
        else:
            holding = (closes[0] + T) // 2
            pre_release = max(0, T - 5)
    else:
        pre_grasp = T // 4
        holding = T // 2
        pre_release = max(0, 4 * T // 5)

    note = f"T={T} closes={closes[:3]} opens={opens[:3]}"
    return [
        ("reach", reach, note),
        ("pre_grasp", pre_grasp, ""),
        ("holding", holding, ""),
        ("pre_release", pre_release, ""),
    ]


def sample_k_with_shared_prefix(
    policy,
    images_1, img_masks_1, tokens_1, masks_1,
    K: int, num_steps: int, device: str,
) -> torch.Tensor:
    """Run pi05 inference with K seeds against a shared prefix KV cache.

    Inputs are batch=1. We run the heavy VLM prefix forward once at batch=1,
    then `repeat_interleave` the resulting KV cache to batch=K and run the
    suffix denoising loop at batch=K. The action expert's suffix forward
    uses ``use_cache=False`` (modeling_pi05.py:1678) so the prefix cache is
    read-only across denoising steps and across the K parallel seeds.

    Returns: x_t at τ=0, shape [K, chunk, max_action_dim].
    """
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

    model = policy.model
    chunk_size = model.config.chunk_size
    max_action_dim = model.config.max_action_dim

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images_1, img_masks_1, tokens_1, masks_1
    )
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_4d = model._prepare_attention_masks_4d(prefix_att_2d)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    for i in range(len(past_key_values.key_cache)):
        past_key_values.key_cache[i] = past_key_values.key_cache[i].repeat_interleave(K, dim=0)
        past_key_values.value_cache[i] = past_key_values.value_cache[i].repeat_interleave(K, dim=0)
    prefix_pad_masks_K = prefix_pad_masks.repeat_interleave(K, dim=0)

    noise = torch.randn(K, chunk_size, max_action_dim, device=device, dtype=torch.float32)
    tau_grid = 1.0 - torch.arange(num_steps + 1, dtype=torch.float32, device=device) / num_steps
    x_t = noise
    for step in range(num_steps):
        time = float(tau_grid[step].item())
        dt = float(tau_grid[step + 1].item() - tau_grid[step].item())
        time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(K)
        v_t = model.denoise_step(
            prefix_pad_masks=prefix_pad_masks_K,
            past_key_values=past_key_values,
            x_t=x_t,
            timestep=time_tensor,
            cfg_info=None,
        )
        x_t = x_t + dt * v_t

    return x_t


def _scalar(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return int(x[0])
    return int(x)


def _stack_one(processed: dict, key: str, device: str) -> torch.Tensor:
    """Take a single processed sample, return tensor with leading batch dim of 1."""
    v = processed[key]
    if not isinstance(v, torch.Tensor):
        v = torch.as_tensor(v)
    if v.ndim == 1 or v.ndim == 3:  # state/tokens (1D), CHW image (3D)
        v = v.unsqueeze(0)
    return v.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="outputs/train/2026-02-23_0232_pi05_libero/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--dataset", default="HuggingFaceVLA/libero")
    parser.add_argument("--episode_idx", type=int, default=0)
    parser.add_argument("--K", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="outputs/analysis/multimodal_probe/phase_diversity_pi05_libero.npz",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[probe] ckpt={args.checkpoint}")
    print(f"[probe] dataset={args.dataset} episode={args.episode_idx} K={args.K} steps={args.num_inference_steps}")

    # ---- Build policy --------------------------------------------------------
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = device
    if getattr(config, "compile_model", False):
        config.compile_model = False
    config.num_inference_steps = args.num_inference_steps
    real_action_dim = list(config.output_features.values())[0].shape[0]
    print(f"[probe] policy chunk={config.chunk_size} action_dim={real_action_dim} max_action_dim={config.max_action_dim}")

    policy_cls = get_policy_class(config.type)
    policy = policy_cls.from_pretrained(args.checkpoint, config=config)
    policy = policy.to(device).eval()

    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    # ---- Load dataset --------------------------------------------------------
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(
        args.dataset, root=None, revision=None,
        image_transforms=None, video_backend=None,
        delta_timestamps=None,
    )
    print(f"[probe] dataset frames={len(ds)} episodes={ds.meta.total_episodes}")
    img_keys_in_ds = [k for k in ds.meta.features if k.startswith("observation.images.")]
    print(f"[probe] dataset image keys: {img_keys_in_ds}")

    ep = ds.meta.episodes[args.episode_idx]
    ep_from = _scalar(ep["dataset_from_index"])
    ep_to = _scalar(ep["dataset_to_index"])
    print(f"[probe] episode {args.episode_idx}: frames [{ep_from}, {ep_to}) T={ep_to - ep_from}")

    # Pull all per-frame actions for this episode (for phase detection).
    ep_actions_list = []
    for i in range(ep_from, ep_to):
        a = ds[i]["action"]
        if isinstance(a, torch.Tensor):
            a = a.numpy()
        ep_actions_list.append(np.asarray(a, dtype=np.float32))
    ep_actions = np.stack(ep_actions_list)  # [T, action_dim]
    g_min, g_max = ep_actions[:, GRIPPER_DIM].min(), ep_actions[:, GRIPPER_DIM].max()
    print(f"[probe] episode actions: shape={ep_actions.shape} gripper range=[{g_min:+.3f}, {g_max:+.3f}]")

    phases = pick_phase_frames(ep_actions)
    for name, off, note in phases:
        g_at = ep_actions[off, GRIPPER_DIM]
        print(f"[probe] phase {name:>12s} offset={off:4d} gripper={g_at:+.3f}  {note}")

    # ---- Run K-seed inference at each phase frame ----------------------------
    chunk_size = config.chunk_size
    n_phases = len(phases)

    actions_all = np.zeros((n_phases, args.K, chunk_size, real_action_dim), dtype=np.float32)
    gt_actions = np.zeros((n_phases, chunk_size, real_action_dim), dtype=np.float32)
    phase_names: list[str] = []
    phase_offsets: list[int] = []
    task_texts: list[str] = []

    t0 = _time.time()
    for p, (name, off, _note) in enumerate(phases):
        ds_idx = ep_from + off
        raw = ds[ds_idx]
        task_texts.append(str(raw.get("task", "") or ""))
        phase_names.append(name)
        phase_offsets.append(off)

        processed = preprocessor(raw)
        img_keys_proc = [k for k in processed if k.startswith("observation.images.")]
        batch_imgs = {k: _stack_one(processed, k, device) for k in img_keys_proc}
        images_1, img_masks_1 = policy._preprocess_images(batch_imgs)
        tokens_1 = _stack_one(processed, OBS_LANGUAGE_TOKENS, device)
        masks_1 = _stack_one(processed, OBS_LANGUAGE_ATTENTION_MASK, device)

        # GT chunk: take 50 actions starting at this frame, pad if at episode tail.
        if off + chunk_size <= len(ep_actions):
            gt_chunk = ep_actions[off : off + chunk_size, :real_action_dim]
        else:
            gt_chunk = np.zeros((chunk_size, real_action_dim), dtype=np.float32)
            tail = len(ep_actions) - off
            gt_chunk[:tail] = ep_actions[off:, :real_action_dim]
        gt_actions[p] = gt_chunk

        torch.manual_seed(args.seed * 1_000_003 + p)
        with torch.inference_mode():
            x = sample_k_with_shared_prefix(
                policy, images_1, img_masks_1, tokens_1, masks_1,
                K=args.K, num_steps=args.num_inference_steps, device=device,
            )
        actions_all[p] = x.detach().to(torch.float32).cpu().numpy()[..., :real_action_dim]
        elapsed = _time.time() - t0
        print(f"[probe] phase {name:>12s} done  cum={elapsed:.1f}s")

    # ---- Save ----------------------------------------------------------------
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        actions=actions_all,
        gt_actions=gt_actions,
        phase_names=np.array(phase_names),
        phase_offsets=np.array(phase_offsets, dtype=np.int64),
        task_texts=np.array(task_texts),
        episode_idx=np.int64(args.episode_idx),
        K=np.int64(args.K),
        num_inference_steps=np.int64(args.num_inference_steps),
        ckpt=str(args.checkpoint),
        dataset=str(args.dataset),
    )
    print(f"[probe] saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
