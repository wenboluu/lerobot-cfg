#!/usr/bin/env python
"""Full-trajectory K-seed EEF-endpoint diversity probe.

Companion to `probe_phase_diversity.py`. Instead of 4 phase frames, we walk
every frame in an episode, run K-seed inference with the prefix-share trick,
and record the EEF endpoint (Σ Δxyz across the chunk) for each (frame, seed).

Output schema (npz):
    endpoints          [T, K, 3]   float32   per-frame, per-seed endpoint
    endpoint_centroid  [T, 3]      float32   mean across K
    endpoint_std       [T, 3]      float32   per-axis std across K
    endpoint_mean_rad  [T]         float32   E_k[ ‖ep_k - centroid‖ ]
    endpoint_max_rad   [T]         float32   max_k ‖ep_k - centroid‖
    gripper_cmd        [T]         float32   action[:, 6] of demo (for annotation)
    gt_endpoint        [T, 3]      float32   GT chunk endpoint (raw-space)
    chunk_actions_subsample [T_sub, K, 50, 7]   only every `subsample_every`
                                                 frames, for spot checks
    chunk_subsample_idx [T_sub]    int64     which T indices were saved fully
    K, num_inference_steps, episode_idx, ckpt, dataset    metadata
"""

from __future__ import annotations

import argparse
import time as _time
from pathlib import Path

import numpy as np
import torch


def sample_k_with_shared_prefix(policy, images_1, img_masks_1, tokens_1, masks_1,
                                K, num_steps, device):
    """Identical to probe_phase_diversity.sample_k_with_shared_prefix."""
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
        time_ = float(tau_grid[step].item())
        dt = float(tau_grid[step + 1].item() - tau_grid[step].item())
        time_tensor = torch.tensor(time_, dtype=torch.float32, device=device).expand(K)
        v_t = model.denoise_step(
            prefix_pad_masks=prefix_pad_masks_K,
            past_key_values=past_key_values,
            x_t=x_t,
            timestep=time_tensor,
            cfg_info=None,
        )
        x_t = x_t + dt * v_t
    return x_t  # [K, chunk, max_action_dim]


def _scalar(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return int(x[0])
    return int(x)


def _stack_one(processed: dict, key: str, device: str) -> torch.Tensor:
    v = processed[key]
    if not isinstance(v, torch.Tensor):
        v = torch.as_tensor(v)
    if v.ndim == 1 or v.ndim == 3:
        v = v.unsqueeze(0)
    return v.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--dataset", default="HuggingFaceVLA/libero")
    parser.add_argument("--episode_idx", type=int, default=0)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subsample_every", type=int, default=20,
                        help="Save full chunk_actions every N frames (for spot checks). 0 = no save.")
    parser.add_argument(
        "--output",
        default="/scratch/wl2707/research/robotics/lerobot/outputs/analysis/multimodal_probe/trajectory_diversity_K1024.npz",
    )
    parser.add_argument("--max_frames", type=int, default=0,
                        help="Cap frame count for debugging. 0 = full episode.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[probe] ckpt={args.checkpoint}")
    print(f"[probe] dataset={args.dataset} episode={args.episode_idx} K={args.K} steps={args.num_inference_steps}")

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = device
    if getattr(config, "compile_model", False):
        config.compile_model = False
    config.num_inference_steps = args.num_inference_steps
    real_action_dim = list(config.output_features.values())[0].shape[0]
    chunk_size = config.chunk_size
    print(f"[probe] policy chunk={chunk_size} action_dim={real_action_dim} max_action_dim={config.max_action_dim}")

    policy_cls = get_policy_class(config.type)
    policy = policy_cls.from_pretrained(args.checkpoint, config=config)
    policy = policy.to(device).eval()
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(
        args.dataset, root=None, revision=None,
        image_transforms=None, video_backend=None,
        delta_timestamps=None,
    )
    ep = ds.meta.episodes[args.episode_idx]
    ep_from = _scalar(ep["dataset_from_index"])
    ep_to = _scalar(ep["dataset_to_index"])
    T = ep_to - ep_from
    if args.max_frames > 0:
        T = min(T, args.max_frames)
    print(f"[probe] episode {args.episode_idx}: frames [{ep_from}, {ep_from + T}) T={T}")

    # Precompute per-frame actions (for gripper annotation + GT endpoint).
    ep_actions = []
    for i in range(ep_from, ep_from + T):
        a = ds[i]["action"]
        if isinstance(a, torch.Tensor):
            a = a.numpy()
        ep_actions.append(np.asarray(a, dtype=np.float32))
    ep_actions = np.stack(ep_actions)  # [T, 7]

    # Subsample indices for full-chunk storage.
    if args.subsample_every > 0:
        sub_idx = list(range(0, T, args.subsample_every))
    else:
        sub_idx = []
    sub_set = set(sub_idx)
    print(f"[probe] saving full chunks at frames: {sub_idx}")

    endpoints = np.zeros((T, args.K, 3), dtype=np.float32)
    chunk_subsample = np.zeros((len(sub_idx), args.K, chunk_size, real_action_dim), dtype=np.float32)
    gripper_cmd = ep_actions[:, 6].copy()
    gt_endpoint = np.zeros((T, 3), dtype=np.float32)

    # Task text from frame 0.
    raw0 = ds[ep_from]
    task_text = str(raw0.get("task", "") or "")
    print(f"[probe] task: {task_text}")

    # Per-frame run loop.
    t0 = _time.time()
    sub_pos = 0
    for t in range(T):
        ds_idx = ep_from + t
        raw = ds[ds_idx]
        processed = preprocessor(raw)
        img_keys_proc = [k for k in processed if k.startswith("observation.images.")]
        batch_imgs = {k: _stack_one(processed, k, device) for k in img_keys_proc}
        images_1, img_masks_1 = policy._preprocess_images(batch_imgs)
        tokens_1 = _stack_one(processed, OBS_LANGUAGE_TOKENS, device)
        masks_1 = _stack_one(processed, OBS_LANGUAGE_ATTENTION_MASK, device)

        # GT endpoint = Σ_step gt_chunk[:, :3] (raw dataset units; scale-mismatched
        # vs predictions, kept for shape comparison only).
        if t + chunk_size <= T:
            gt_chunk = ep_actions[t : t + chunk_size, :3]
        else:
            tail = T - t
            gt_chunk = np.zeros((chunk_size, 3), dtype=np.float32)
            gt_chunk[:tail] = ep_actions[t:, :3]
        gt_endpoint[t] = gt_chunk.sum(axis=0)

        torch.manual_seed(args.seed * 1_000_003 + t)
        with torch.inference_mode():
            x = sample_k_with_shared_prefix(
                policy, images_1, img_masks_1, tokens_1, masks_1,
                K=args.K, num_steps=args.num_inference_steps, device=device,
            )
        # x: [K, chunk, max_action_dim]
        x_real = x[..., :real_action_dim].detach().to(torch.float32).cpu().numpy()
        endpoints[t] = x_real[:, :, :3].sum(axis=1)
        if t in sub_set:
            chunk_subsample[sub_pos] = x_real
            sub_pos += 1

        if (t + 1) % 10 == 0 or t == T - 1:
            elapsed = _time.time() - t0
            rate = (t + 1) / elapsed
            eta = (T - (t + 1)) / max(rate, 1e-6)
            print(f"[probe] t={t + 1:>4d}/{T}  cum={elapsed:.1f}s  rate={rate:.2f}fps  eta={eta:.0f}s")

    # Aggregates
    centroid = endpoints.mean(axis=1)                      # [T, 3]
    std = endpoints.std(axis=1)                            # [T, 3]
    rad = np.linalg.norm(endpoints - centroid[:, None, :], axis=-1)  # [T, K]
    mean_rad = rad.mean(axis=1)                            # [T]
    max_rad = rad.max(axis=1)                              # [T]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        endpoints=endpoints,
        endpoint_centroid=centroid,
        endpoint_std=std,
        endpoint_mean_rad=mean_rad,
        endpoint_max_rad=max_rad,
        gripper_cmd=gripper_cmd,
        gt_endpoint=gt_endpoint,
        chunk_actions_subsample=chunk_subsample,
        chunk_subsample_idx=np.array(sub_idx, dtype=np.int64),
        task_text=str(task_text),
        K=np.int64(args.K),
        num_inference_steps=np.int64(args.num_inference_steps),
        episode_idx=np.int64(args.episode_idx),
        ckpt=str(args.checkpoint),
        dataset=str(args.dataset),
    )
    print(f"[probe] saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"[probe] mean_rad: avg={mean_rad.mean():.3f} max={mean_rad.max():.3f} min={mean_rad.min():.3f}")


if __name__ == "__main__":
    main()
