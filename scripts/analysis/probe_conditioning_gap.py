"""Conditioning-gap probe: per-branch flow-matching loss as a function of timestep.

Loads an 8-way CFG checkpoint, draws a large pool of libero observations, and
for each (observation, timestep) sample records the per-branch MSE between the
predicted velocity and the ground-truth flow-matching target u_t = noise -
actions. The 8 branches cover the powerset of {state, vision, prompt}; their
loss differences directly give the per-modality conditioning gap

    Δ_state(τ)  = L(v_o)  - L(v_s)
    Δ_vision(τ) = L(v_s)  - L(v_sv)
    Δ_prompt(τ) = L(v_sv) - L(v_svp)

where L(v_branch) is the per-(obs, τ) MSE.

Design choices (per discussion):
- Single ckpt: base 8-way CFG (in-dist libero), no scale head.
- N_obs across all 4 libero suites, balanced.
- 100 τ points sampled at the Beta(1.5, 1.0) inverse-CDF quantiles, matching
  pi05's training-time density (concentrated toward t=1 / high noise).
- Random ε per (obs, τ) — no CRV. Stochastic; rely on N_obs averaging.
- Per-(obs, τ, branch) loss saved to .npz for downstream plotting.

Output:
- npz with arrays: tau [T], obs_suite [N], branch_mse [N, T, 8]
"""

from __future__ import annotations

import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Beta

sys.path.insert(0, str(Path(__file__).parent))
from probe_cfg_shapley import (  # noqa: E402
    SUITE_EPISODE_RANGES,
    compute_prefix_cache,
    process_to_batch,
)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import (  # noqa: E402
    CFG_BRANCH_SPECS,
    CFG_NUM_BRANCHES,
    _build_cfg_branch_drop_prefix_masks,
    make_att_2d_masks,
)
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

DEFAULT_CKPT = (
    "/scratch/wl2707/research/robotics/lerobot/outputs/train/"
    "2026-03-19_1322_pi05_libero_8way_cfg/checkpoints/last/pretrained_model"
)


@torch.no_grad()
def per_branch_velocities(
    policy: PI05Policy,
    cache: dict,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
) -> torch.Tensor:
    """Same suffix forward as compute_phi_from_cache but returns raw v_all.

    Returns
    -------
    v_all: [B, CFG_NUM_BRANCHES, chunk_size, max_action_dim] in float32.
    """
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

    prefix_pad_2d = (
        prefix_pad_masks[:, None, :].expand(batch_size, total_suffix, prefix_len).clone()
    )
    branch_drop = _build_cfg_branch_drop_prefix_masks(
        prefix_len, prefix_lang_start, prompt_lens
    )
    block_drop = (
        branch_drop.unsqueeze(2)
        .expand(-1, -1, chunk_size, -1)
        .reshape(batch_size, total_suffix, prefix_len)
    )
    prefix_pad_2d &= ~block_drop

    suffix_att_2d = make_att_2d_masks(suffix_pad_masks_cfg, suffix_att_masks_cfg).clone()
    for i in range(n_blocks):
        for j in range(n_blocks):
            if i != j:
                suffix_att_2d[
                    :,
                    i * chunk_size : (i + 1) * chunk_size,
                    j * chunk_size : (j + 1) * chunk_size,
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
    return v_all  # [B, 8, chunk, max_action_dim]


def beta_quantile_grid(num_points: int, alpha: float, beta: float) -> np.ndarray:
    """Inverse-CDF τ grid matching Beta(alpha, beta) density.

    Uses midpoint quantiles q_i = (i + 0.5) / N to avoid boundary singularities.
    Then scales to (offset, offset + scale) to mirror pi05's
    `time_sampling_scale=0.999, time_sampling_offset=0.001`.
    """
    quantiles = (np.arange(num_points) + 0.5) / num_points
    q_t = torch.from_numpy(quantiles).double()
    dist = Beta(torch.tensor(alpha, dtype=torch.float64), torch.tensor(beta, dtype=torch.float64))
    # inverse CDF — torch's Beta has no icdf, use scipy-style: bisection via log_prob is
    # overkill since Beta(1.5, 1.0) has closed-form ppf q^(2/3). For generality we
    # bisect numerically.
    if abs(alpha - 1.5) < 1e-6 and abs(beta - 1.0) < 1e-6:
        tau = q_t.pow(2.0 / 3.0)
    elif abs(alpha - 1.0) < 1e-6 and abs(beta - 1.0) < 1e-6:
        tau = q_t
    else:
        # generic numeric bisect
        lo = torch.zeros_like(q_t) + 1e-6
        hi = torch.ones_like(q_t) - 1e-6
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cdf = torch.exp(dist.log_prob(mid)) * 0  # placeholder, we use cumulative below
            # Beta CDF via regularized incomplete beta — torch lacks it, fall back to
            # scipy if installed. For the alphas we care about this branch isn't hit.
            raise NotImplementedError("install scipy or use Beta(1.5, 1.0)/Beta(1, 1)")
        tau = mid
        del cdf
    return (tau.numpy() * 0.999) + 0.001


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--n_obs", type=int, default=1024,
                        help="Total observations sampled across libero suites (balanced).")
    parser.add_argument("--n_tau", type=int, default=100, help="Number of τ grid points.")
    parser.add_argument("--obs_batch", type=int, default=16,
                        help="Observations per forward batch.")
    parser.add_argument("--tau_batch", type=int, default=20,
                        help="τ values evaluated per (obs_batch) call. Trades memory vs latency.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="outputs/analysis/cond_gap/cond_gap_8way_libero.npz",
    )
    parser.add_argument(
        "--alpha", type=float, default=1.5, help="τ-grid Beta alpha (matches pi05 training)."
    )
    parser.add_argument("--beta", type=float, default=1.0, help="τ-grid Beta beta.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(
        f"[cond-gap-probe] ckpt={args.checkpoint} n_obs={args.n_obs} n_tau={args.n_tau} "
        f"obs_batch={args.obs_batch} tau_batch={args.tau_batch} seed={args.seed}"
    )

    # ---- Build policy --------------------------------------------------------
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
        input_features=inf,
        output_features=outf,
        cfg_enabled=True,
        cfg_enabled_inference=True,
        cfg_scale_head_enabled=False,
        dtype="bfloat16" if device == "cuda" else "float32",
        device=device,
        freeze_vision_encoder=True,
        train_expert_only=True,
        tokenizer_max_length=cfg_dict.get("tokenizer_max_length", 200),
        chunk_size=cfg_dict.get("chunk_size", 50),
    )
    policy = PI05Policy.from_pretrained(args.checkpoint, config=config, strict=False)
    policy.eval()
    chunk_size = config.chunk_size
    max_action_dim = config.max_action_dim

    # ---- Build dataset --------------------------------------------------------
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_pre_post_processors

    suites = list(SUITE_EPISODE_RANGES)  # 4 libero suites
    per_suite = args.n_obs // len(suites)
    dataset_objs = {}
    sample_indices: list[tuple[str, int]] = []
    rng = np.random.RandomState(args.seed)
    # Build delta_timestamps from action_delta_indices so dataset returns chunk_size
    # action sequences (matches training; otherwise ACTION is single-step and the
    # flow-matching target is wrong).
    meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero", root=None, revision=None)
    delta_timestamps = resolve_delta_timestamps(config, meta)
    print(f"[cond-gap-probe] delta_timestamps keys: "
          f"{None if delta_timestamps is None else list(delta_timestamps.keys())}; "
          f"action chunk len = "
          f"{None if delta_timestamps is None else len(delta_timestamps.get('action', [])) }")
    for suite in suites:
        start, end = SUITE_EPISODE_RANGES[suite]
        # 20 episodes / suite is plenty; each episode has hundreds of frames
        ep_range = list(range(start, min(start + 20, end)))
        ds = LeRobotDataset(
            "HuggingFaceVLA/libero",
            root=None,
            episodes=ep_range,
            image_transforms=None,
            revision=None,
            video_backend=None,
            delta_timestamps=delta_timestamps,
        )
        dataset_objs[suite] = ds
        # Spread sample indices across the dataset
        n_avail = len(ds)
        idx = rng.choice(n_avail, size=per_suite, replace=(n_avail < per_suite))
        for i in idx:
            sample_indices.append((suite, int(i)))
    rng.shuffle(sample_indices)
    n_obs = len(sample_indices)
    print(f"[cond-gap-probe] sampled {n_obs} observations across {len(suites)} suites "
          f"({per_suite}/suite)")

    # Use one preprocessor per suite (they share dataset stats from libero meta).
    preprocessors = {}
    for suite, ds in dataset_objs.items():
        preprocessors[suite], _ = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=args.checkpoint,
            dataset_stats=ds.meta.stats,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    # ---- τ grid --------------------------------------------------------------
    tau_grid = beta_quantile_grid(args.n_tau, args.alpha, args.beta).astype(np.float32)
    print(f"[cond-gap-probe] τ grid: min={tau_grid.min():.4f} median={np.median(tau_grid):.4f} "
          f"max={tau_grid.max():.4f}")

    # ---- Probe loop ----------------------------------------------------------
    branch_mse = np.zeros((n_obs, args.n_tau, CFG_NUM_BRANCHES), dtype=np.float32)
    obs_suite = np.empty(n_obs, dtype=object)

    t0 = _time.time()
    for obs_start in range(0, n_obs, args.obs_batch):
        obs_end = min(obs_start + args.obs_batch, n_obs)
        chunk_indices = sample_indices[obs_start:obs_end]
        # Group by suite for clean batching (libero suites share the same dataset format
        # but we keep preprocessor calls suite-aware)
        groups: dict[str, list[tuple[int, int]]] = {}
        for local_pos, (suite, ds_idx) in enumerate(chunk_indices):
            groups.setdefault(suite, []).append((local_pos, ds_idx))

        for suite, items in groups.items():
            local_positions = [p for p, _ in items]
            ds_indices = [i for _, i in items]
            ds = dataset_objs[suite]
            preprocessor = preprocessors[suite]
            raws = [ds[i] for i in ds_indices]
            B = len(raws)

            # Encode prefix once per (suite, obs_batch_subset)
            images, img_masks, tokens, masks = process_to_batch(
                policy, preprocessor, raws, device
            )
            cache = compute_prefix_cache(policy, images, img_masks, tokens, masks)

            # Ground-truth action chunk: pre-stacked action target across the chunk.
            # Lerobot returns shape [chunk, action_dim] per sample after preprocessing.
            from lerobot.utils.constants import ACTION
            actions = torch.stack([preprocessor(r)[ACTION] for r in raws]).to(device)
            if actions.ndim == 2:
                actions = actions.unsqueeze(1)  # safety; expect [B, chunk, action_dim]
            # Pad to max_action_dim
            if actions.shape[-1] < max_action_dim:
                actions = F.pad(actions, (0, max_action_dim - actions.shape[-1]))

            # Iterate τ in tau_batch chunks; expand B to B*tau_batch via .repeat_interleave
            for tau_start in range(0, args.n_tau, args.tau_batch):
                tau_end = min(tau_start + args.tau_batch, args.n_tau)
                taus = torch.tensor(
                    tau_grid[tau_start:tau_end], device=device, dtype=torch.float32
                )  # [Tb]
                Tb = taus.shape[0]

                # Repeat each obs across τ. Final B' = B * Tb.
                # Layout: row r corresponds to (obs r//Tb, τ r%Tb).
                actions_rep = actions.unsqueeze(1).expand(B, Tb, chunk_size, max_action_dim)
                actions_flat = actions_rep.reshape(B * Tb, chunk_size, max_action_dim)
                taus_flat = taus.unsqueeze(0).expand(B, Tb).reshape(B * Tb)
                # Sample fresh ε per (obs, τ)
                noise = torch.randn(
                    B * Tb, chunk_size, max_action_dim, device=device, dtype=torch.float32
                )
                t_expanded = taus_flat[:, None, None]
                x_t = t_expanded * noise + (1.0 - t_expanded) * actions_flat  # pi05 conv
                u_t = noise - actions_flat  # ground-truth velocity target

                # Repeat the prefix cache across τ. Easiest: repeat_interleave the
                # past_key_values + masks. We tile cache by (B*Tb) along batch dim.
                cache_tau = _expand_cache_for_tau(cache, Tb)

                v_all = per_branch_velocities(policy, cache_tau, x_t, taus_flat)
                # Per-branch MSE on REAL action dims (matches training-time slicing
                # at PI05Policy.forward line ~2120).
                u_t_act = u_t[..., :real_action_dim]
                v_act = v_all[..., :real_action_dim]
                mse = ((v_act - u_t_act.unsqueeze(1)) ** 2).mean(dim=(2, 3))
                mse_np = mse.detach().cpu().numpy().reshape(B, Tb, CFG_NUM_BRANCHES)

                for li, lp in enumerate(local_positions):
                    abs_idx = obs_start + lp
                    branch_mse[abs_idx, tau_start:tau_end, :] = mse_np[li]
                    obs_suite[abs_idx] = suite

        if (obs_end // args.obs_batch) % 8 == 0:
            elapsed = _time.time() - t0
            done_frac = obs_end / n_obs
            eta = elapsed * (1 - done_frac) / max(done_frac, 1e-9)
            print(
                f"  [{obs_end:>5d}/{n_obs}] {100 * done_frac:5.1f}%  "
                f"elapsed={elapsed:6.1f}s  eta={eta:6.1f}s"
            )

    elapsed = _time.time() - t0
    print(f"[cond-gap-probe] DONE in {elapsed:.1f}s")

    # ---- Per-modality gap aggregation ---------------------------------------
    branch_names = [s[0] for s in CFG_BRANCH_SPECS]
    idx = {name: i for i, name in enumerate(branch_names)}

    # Mean over observations
    mean_per_branch = branch_mse.mean(axis=0)  # [T, 8]
    # Δ_state(τ)  = L(v_o)   - L(v_s)
    # Δ_vision(τ) = L(v_s)   - L(v_sv)
    # Δ_prompt(τ) = L(v_sv)  - L(v_svp)
    delta_state = mean_per_branch[:, idx["v_o"]] - mean_per_branch[:, idx["v_s"]]
    delta_vision = mean_per_branch[:, idx["v_s"]] - mean_per_branch[:, idx["v_sv"]]
    delta_prompt = mean_per_branch[:, idx["v_sv"]] - mean_per_branch[:, idx["v_svp"]]
    print("[cond-gap-probe] mean Δ_M(τ) summary (averaged over τ grid):")
    print(f"  Δ_state  mean={delta_state.mean():+.5f}  range=[{delta_state.min():+.5f}, {delta_state.max():+.5f}]")
    print(f"  Δ_vision mean={delta_vision.mean():+.5f}  range=[{delta_vision.min():+.5f}, {delta_vision.max():+.5f}]")
    print(f"  Δ_prompt mean={delta_prompt.mean():+.5f}  range=[{delta_prompt.min():+.5f}, {delta_prompt.max():+.5f}]")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        tau=tau_grid,
        obs_suite=obs_suite.astype(str),
        branch_mse=branch_mse,
        branch_names=np.array(branch_names),
        alpha=np.float32(args.alpha),
        beta=np.float32(args.beta),
        seed=np.int32(args.seed),
        ckpt=str(args.checkpoint),
    )
    print(f"[cond-gap-probe] saved {args.output}")


def _expand_cache_for_tau(cache: dict, tau_batch: int) -> dict:
    """Tile the cached prefix KV + masks across τ so that one suffix forward
    handles B × tau_batch rows.

    Each obs's prefix is repeat_interleave'd `tau_batch` times along dim 0.
    """
    if tau_batch == 1:
        return cache
    pkv = cache["past_key_values"]
    new_pkv = []
    for layer in pkv:
        keys, vals = layer
        keys = keys.repeat_interleave(tau_batch, dim=0)
        vals = vals.repeat_interleave(tau_batch, dim=0)
        new_pkv.append((keys, vals))
    return {
        "past_key_values": tuple(new_pkv),
        "prefix_pad_masks": cache["prefix_pad_masks"].repeat_interleave(tau_batch, dim=0),
        "prefix_len": cache["prefix_len"],
        "prefix_lang_start": cache["prefix_lang_start"],
        "prompt_lens": cache["prompt_lens"].repeat_interleave(tau_batch, dim=0),
    }


if __name__ == "__main__":
    main()
