"""Offline noise-seed diversity probe.

Question: does pi05_base (Open-X pretrained, never fine-tuned on a single
deterministic task) produce a multimodal action distribution at fixed
observation, or has it collapsed like pi05_libero_finetuned?

Procedure: for N observations from droid_100, run inference K times with K
distinct noise seeds. Save the K predicted action chunks per observation.
Compute pairwise distance across seeds → if low, model is unimodal /
collapsed; if high, model is genuinely multimodal in its predictions.

Also save per-step x0_pred trajectory (one trace per obs at fixed seed) so
we can compare against the libero `pi05_diffusion_full_x0` analysis.

Output: .npz with
  obs_idx           [N]
  task_text         [N]      string
  actions_per_seed  [N, K, chunk, action_dim]
  x0_traj           [N, num_steps, chunk, action_dim]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_CKPT = "lerobot/pi05_base"
DEFAULT_DATASET = "lerobot/droid_100"


@torch.no_grad()
def sample_action_with_x0_trace(
    policy,
    images, img_masks, tokens, masks,
    noise: torch.Tensor,
    num_steps: int,
):
    """Run pi05 inference and return (final_actions, x0_traj_per_step).

    x0_pred at step k is derived from the predicted velocity:
        x0_pred = x_t - τ_k · v_pred(x_t, τ_k)
    """
    model = policy.model
    bsize = tokens.shape[0]
    device = tokens.device

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images, img_masks, tokens, masks
    )
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa

    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    cfg_info = None
    use_cfg = getattr(model.config, "cfg_enabled_inference", False)
    if use_cfg:
        from lerobot.policies.pi05.modeling_pi05 import _find_prompt_state_lengths_from_tokens
        prefix_len = prefix_pad_masks.shape[1]
        num_lang_tokens = tokens.shape[1]
        prefix_lang_start = prefix_len - num_lang_tokens
        prompt_lens, _ = _find_prompt_state_lengths_from_tokens(tokens, masks)
        cfg_info = {
            "prefix_lang_start": prefix_lang_start,
            "prompt_lens": prompt_lens,
            "scale_vision": getattr(model.config, "cfg_guidance_scale_vision", 1.0),
            "scale_prompt": getattr(model.config, "cfg_guidance_scale_prompt", 1.0),
            "scale_state": getattr(model.config, "cfg_guidance_scale_state", 1.0),
        }

    # Uniform schedule: τ_grid of length num_steps+1.
    tau_grid = 1.0 - torch.arange(num_steps + 1, dtype=torch.float32, device=device) / num_steps

    x_t = noise
    x0_traj = []  # one entry per step
    for step in range(num_steps):
        time = float(tau_grid[step].item())
        dt = float(tau_grid[step + 1].item() - tau_grid[step].item())
        time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)
        v_t = model.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            x_t=x_t,
            timestep=time_tensor,
            cfg_info=cfg_info,
        )
        # Derive x0_pred from current (x_t, t, v_pred) before the Euler update.
        # Flow: x_t = (1-t)*a + t*ε  and  v_pred ≈ ε - a  →  a ≈ x_t - t·v_pred.
        x0_pred = x_t - time * v_t
        x0_traj.append(x0_pred.detach().cpu().to(torch.float32))
        x_t = x_t + dt * v_t

    return x_t, torch.stack(x0_traj, dim=1)  # [B, num_steps, chunk, dim], [B, chunk, dim]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--n_obs", type=int, default=64)
    parser.add_argument("--n_seeds", type=int, default=16)
    parser.add_argument("--obs_batch", type=int, default=4,
                        help="Observations per inference batch.")
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="outputs/analysis/x0_evolution/pi05_base_droid.npz",
    )
    parser.add_argument(
        "--remap_keys",
        choices=["none", "droid_to_pi05_base", "droid_to_pi05_libero"],
        default="droid_to_pi05_base",
        help="Whether/how to rename dataset image keys to match the policy's expected keys.",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"[probe] ckpt={args.checkpoint} dataset={args.dataset} "
          f"n_obs={args.n_obs} n_seeds={args.n_seeds} steps={args.num_inference_steps}")

    # ---- Build policy --------------------------------------------------------
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.device = device
    if getattr(config, "compile_model", False):
        config.compile_model = False
    print(f"[probe] policy type={config.type} chunk={config.chunk_size} "
          f"max_action_dim={config.max_action_dim} "
          f"num_inference_steps={config.num_inference_steps}")
    config.num_inference_steps = args.num_inference_steps

    policy_cls = get_policy_class(config.type)
    policy = policy_cls.from_pretrained(args.checkpoint, config=config)
    policy = policy.to(device).eval()

    # ---- Build dataset -------------------------------------------------------
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    delta_timestamps = None
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        meta = LeRobotDatasetMetadata(args.dataset, root=None, revision=None)
        delta_timestamps = resolve_delta_timestamps(config, meta)
        if delta_timestamps:
            print(f"[probe] delta_timestamps keys: {list(delta_timestamps.keys())}")
    except Exception as e:
        print(f"[probe] could not resolve delta_timestamps: {e!r}")

    ds = LeRobotDataset(
        args.dataset, root=None, revision=None,
        image_transforms=None, video_backend=None,
        delta_timestamps=delta_timestamps,
    )
    print(f"[probe] dataset: {len(ds)} frames, {ds.meta.total_episodes} episodes")
    print(f"[probe] dataset image features: {[k for k in ds.meta.features if k.startswith('observation.images.')]}")

    # Map raw dataset keys → policy's expected input feature keys.
    # DROID is single-arm: only exterior_image_1 + wrist_image have semantic
    # counterparts in pi05_base's tri-camera schema. Don't fake the missing
    # right_wrist_0_rgb — drop exterior_image_2 entirely and let pi05's
    # _preprocess_images() auto-synthesize the missing camera as a padded
    # image with img_mask=False (modeling_pi05.py:2062-2067). Mirrors how
    # lerobot_server.py auto-detects empty cameras at runtime.
    if args.remap_keys == "droid_to_pi05_base":
        DROID_TO_PI05 = {
            "observation.images.exterior_image_1_left": "observation.images.base_0_rgb",
            "observation.images.wrist_image_left":      "observation.images.left_wrist_0_rgb",
            # observation.images.exterior_image_2_left → DROP (auto-masked)
        }
    elif args.remap_keys == "droid_to_pi05_libero":
        # pi05_libero ckpt expects (image, image2, empty_camera_0). Treat
        # exterior_1 as primary view, wrist as secondary view; let the
        # ckpt's empty_camera_0 auto-pad. State dim mismatch handled by pi05
        # preprocessor's pad_vector (droid 7 → libero 8 with trailing zero).
        DROID_TO_PI05 = {
            "observation.images.exterior_image_1_left": "observation.images.image",
            "observation.images.wrist_image_left":      "observation.images.image2",
            # observation.images.exterior_image_2_left → DROP
        }
    else:
        DROID_TO_PI05 = {}
    expected_img_keys = [
        k for k in config.input_features if k.startswith("observation.images.")
    ]
    print(f"[probe] policy expects image keys: {expected_img_keys}")

    # Build pi05_base's own preprocessor — DON'T pass droid_100 stats; we want
    # the saved (training-time) normalization from the ckpt.
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    # Sample obs uniformly across the dataset
    rng = np.random.RandomState(args.seed)
    obs_indices = rng.choice(len(ds), size=args.n_obs, replace=False).tolist()
    obs_indices.sort()

    # ---- Probe loop ---------------------------------------------------------
    real_action_dim = list(config.output_features.values())[0].shape[0]
    chunk_size = config.chunk_size
    max_action_dim = config.max_action_dim

    actions_per_seed = np.zeros(
        (args.n_obs, args.n_seeds, chunk_size, real_action_dim), dtype=np.float32
    )
    x0_traj = np.zeros(
        (args.n_obs, args.num_inference_steps, chunk_size, real_action_dim), dtype=np.float32
    )
    # Ground-truth action chunk (post-preprocessing; same normalization the model
    # was trained against so gt-MSE is comparable to x0-final-MSE).
    gt_action = np.zeros(
        (args.n_obs, chunk_size, real_action_dim), dtype=np.float32
    )
    task_texts: list[str] = []
    obs_idx_arr = np.zeros(args.n_obs, dtype=np.int64)

    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    t0 = _time.time()
    for batch_start in range(0, args.n_obs, args.obs_batch):
        batch_end = min(batch_start + args.obs_batch, args.n_obs)
        ds_idxs = obs_indices[batch_start:batch_end]
        raws_orig = [ds[i] for i in ds_idxs]
        # Remap dataset keys → policy-expected keys; also pad state if the
        # policy's expected state dim is larger than the dataset's (libero
        # ckpt expects 8, droid supplies 7 — pad with zeros).
        expected_state_dim = config.input_features.get(
            "observation.state",
            type("X", (), {"shape": (None,)})(),
        ).shape[0]

        def remap(sample):
            out = {}
            for k, v in sample.items():
                out[DROID_TO_PI05.get(k, k)] = v
            sk = "observation.state"
            if sk in out and expected_state_dim is not None:
                s = out[sk]
                if isinstance(s, torch.Tensor) and s.shape[-1] < expected_state_dim:
                    pad = expected_state_dim - s.shape[-1]
                    out[sk] = F.pad(s, (0, pad))
            return out

        raws = [remap(r) for r in raws_orig]
        B = len(raws)

        # Preprocess once per batch
        processed = [preprocessor(r) for r in raws]
        img_keys = [k for k in processed[0] if k.startswith("observation.images.")]

        def stack(key):
            vals = [p[key] for p in processed]
            if isinstance(vals[0], torch.Tensor):
                return torch.stack([
                    v.squeeze(0) if v.ndim > vals[0].ndim - 1 else v for v in vals
                ]).to(device)
            return vals

        batch = {k: stack(k) for k in img_keys}
        images, img_masks = policy._preprocess_images(batch)
        tokens = stack(OBS_LANGUAGE_TOKENS)
        masks = stack(OBS_LANGUAGE_ATTENTION_MASK)
        # Capture task text per obs (from raw before remap)
        for r in raws_orig:
            task_texts.append(r.get("task", "") or "")

        # Capture ground-truth action chunk via the same preprocessor pipeline
        # (so it's in the same normalized space as the model's predictions).
        from lerobot.utils.constants import ACTION as ACTION_KEY
        gt_chunk = []
        for proc in processed:
            a = proc.get(ACTION_KEY)
            if a is None:
                gt_chunk.append(None)
                continue
            a = a.detach().cpu().to(torch.float32) if isinstance(a, torch.Tensor) else torch.tensor(a)
            if a.ndim == 2 and a.shape[0] == chunk_size:  # [chunk, dim]
                gt_chunk.append(a)
            elif a.ndim == 3 and a.shape[1] == chunk_size:  # [1, chunk, dim]
                gt_chunk.append(a.squeeze(0))
            else:
                gt_chunk.append(None)
        for li, a in enumerate(gt_chunk):
            if a is None:
                continue
            real_dim = min(a.shape[-1], real_action_dim)
            gt_action[batch_start + li, :, :real_dim] = a[..., :real_dim].numpy()

        # K seeds for diversity probe
        for seed_i in range(args.n_seeds):
            torch.manual_seed(args.seed * 1_000_003 + seed_i)
            noise = torch.randn(
                B, chunk_size, max_action_dim, device=device, dtype=torch.float32
            )
            x_final, x0_t = sample_action_with_x0_trace(
                policy, images, img_masks, tokens, masks, noise, args.num_inference_steps
            )
            x_final_real = x_final[..., :real_action_dim].detach().cpu().numpy()
            actions_per_seed[batch_start:batch_end, seed_i, :, :] = x_final_real
            # Store x0 trajectory only for seed 0 (representative)
            if seed_i == 0:
                x0_real = x0_t[..., :real_action_dim].numpy()
                x0_traj[batch_start:batch_end, :, :, :] = x0_real

        for li, abs_idx in enumerate(ds_idxs):
            obs_idx_arr[batch_start + li] = abs_idx

        elapsed = _time.time() - t0
        done = batch_end / args.n_obs
        print(f"  [{batch_end:>4d}/{args.n_obs}] {100*done:5.1f}%  "
              f"elapsed={elapsed:6.1f}s  eta={elapsed*(1-done)/max(done,1e-9):6.1f}s")

    elapsed = _time.time() - t0
    print(f"[probe] DONE in {elapsed:.1f}s")

    # ---- Quick stats --------------------------------------------------------
    # Per-obs std of action chunks across seeds (averaged over chunk × dim)
    per_obs_std = actions_per_seed.std(axis=1).mean(axis=(1, 2))  # [N]
    print(f"[probe] per-obs std across seeds:")
    print(f"  mean = {per_obs_std.mean():.5f}")
    print(f"  median = {np.median(per_obs_std):.5f}")
    print(f"  q25 = {np.quantile(per_obs_std, 0.25):.5f}  "
          f"q75 = {np.quantile(per_obs_std, 0.75):.5f}")

    # Per-step x0 trajectory: how much does x0_pred move across diffusion steps?
    # (large movement → multimodal-ish; near-zero → unimodal collapse)
    x0_step_diffs = np.diff(x0_traj, axis=1)  # [N, S-1, chunk, dim]
    step_norm = np.linalg.norm(x0_step_diffs.reshape(args.n_obs, args.num_inference_steps - 1, -1), axis=-1)
    print(f"[probe] mean x0 step-to-step movement (‖x0_k - x0_{{k-1}}‖):")
    print(f"  per step: {step_norm.mean(axis=0).round(4).tolist()}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        obs_idx=obs_idx_arr,
        task_text=np.array(task_texts),
        actions_per_seed=actions_per_seed,
        x0_traj=x0_traj,
        gt_action=gt_action,
        ckpt=str(args.checkpoint),
        dataset=str(args.dataset),
        num_inference_steps=np.int32(args.num_inference_steps),
        n_seeds=np.int32(args.n_seeds),
        seed=np.int32(args.seed),
    )
    print(f"[probe] saved {args.output}")


if __name__ == "__main__":
    main()
