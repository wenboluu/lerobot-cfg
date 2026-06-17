#!/usr/bin/env python
"""Measure action entropy/repetition vs CFG scales for LIBERO eval."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import close_envs
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.constants import ACTION
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import get_safe_torch_device, init_logging


@dataclass
class ScaleStats:
    cfg_scale: float
    n_actions: int
    n_transitions: int
    entropy_mean: float
    entropy_norm_mean: float
    repetition_rate: float


def _parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_task_ids(s: str | None) -> list[int] | None:
    if not s:
        return None
    ids: set[int] = set()
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            lo_i, hi_i = int(lo), int(hi)
            if hi_i < lo_i:
                lo_i, hi_i = hi_i, lo_i
            ids.update(range(lo_i, hi_i + 1))
        else:
            ids.add(int(tok))
    return sorted(ids)


def _first_done_idx(done: np.ndarray) -> np.ndarray:
    idx = np.argmax(done.astype(np.int32), axis=1)
    missing = ~done.any(axis=1)
    idx[missing] = done.shape[1] - 1
    return idx


def _flatten_valid_actions(actions: np.ndarray, done: np.ndarray) -> np.ndarray:
    idx = _first_done_idx(done)
    t = actions.shape[1]
    mask = np.arange(t)[None, :] <= idx[:, None]
    return actions[mask]


def _repetition(actions: np.ndarray, done: np.ndarray, tol: float) -> tuple[int, int]:
    idx = _first_done_idx(done)
    rep = 0
    den = 0
    for b in range(actions.shape[0]):
        length = int(idx[b]) + 1
        if length < 2:
            continue
        diffs = np.linalg.norm(actions[b, 1:length] - actions[b, : length - 1], axis=1)
        rep += int((diffs < tol).sum())
        den += int(diffs.shape[0])
    return rep, den


def _entropy(flat_actions: np.ndarray, bins: int) -> tuple[float, float]:
    if flat_actions.size == 0:
        return float("nan"), float("nan")
    hs = []
    hs_norm = []
    max_h = np.log2(max(2, bins))
    for dim in range(flat_actions.shape[1]):
        vals = flat_actions[:, dim]
        lo, hi = np.percentile(vals, [0.5, 99.5])
        if hi <= lo:
            hs.append(0.0)
            hs_norm.append(0.0)
            continue
        hist, _ = np.histogram(vals, bins=bins, range=(lo, hi))
        p = hist.astype(np.float64)
        p /= p.sum() if p.sum() > 0 else 1.0
        p = p[p > 0]
        h = float(-(p * np.log2(p)).sum())
        hs.append(h)
        hs_norm.append(h / max_h if max_h > 0 else 0.0)
    return float(np.mean(hs)), float(np.mean(hs_norm))


def _run_one_scale(
    *,
    cfg_scale: float,
    use_cfg: bool,
    policy_path: str,
    env_task: str,
    task_ids: list[int] | None,
    eval_batch_size: int,
    use_async_envs: bool,
    device: str,
    n_action_steps: int | None,
    repeat_tol: float,
    entropy_bins: int,
    seed: int | None,
) -> ScaleStats:
    env_cfg = LiberoEnv(task=env_task, task_ids=task_ids)
    envs = make_env(env_cfg, n_envs=eval_batch_size, use_async_envs=use_async_envs)

    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = Path(policy_path)
    if hasattr(policy_cfg, "device"):
        setattr(policy_cfg, "device", device)
    if hasattr(policy_cfg, "cfg_enabled_inference"):
        setattr(policy_cfg, "cfg_enabled_inference", bool(use_cfg))
    if hasattr(policy_cfg, "cfg_guidance_scale"):
        setattr(policy_cfg, "cfg_guidance_scale", float(cfg_scale) if use_cfg else 1.0)
    if n_action_steps is not None and hasattr(policy_cfg, "n_action_steps"):
        setattr(policy_cfg, "n_action_steps", int(n_action_steps))

    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}},
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)

    flats: list[np.ndarray] = []
    rep_n, rep_d = 0, 0
    try:
        with torch.no_grad():
            for _, task_map in envs.items():
                for _, env in task_map.items():
                    data = rollout(
                        env=env,
                        policy=policy,
                        env_preprocessor=env_pre,
                        env_postprocessor=env_post,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        seeds=None if seed is None else list(range(seed, seed + env.num_envs)),
                        return_observations=False,
                        render_callback=None,
                    )
                    actions = data[ACTION].numpy()
                    done = data["done"].numpy().astype(bool)
                    flats.append(_flatten_valid_actions(actions, done))
                    a, b = _repetition(actions, done, repeat_tol)
                    rep_n += a
                    rep_d += b
    finally:
        close_envs(envs)

    flat = np.concatenate(flats, axis=0) if flats else np.zeros((0, 1), dtype=np.float32)
    h, h_norm = _entropy(flat, entropy_bins)
    return ScaleStats(
        cfg_scale=float(cfg_scale),
        n_actions=int(flat.shape[0]),
        n_transitions=int(rep_d),
        entropy_mean=h,
        entropy_norm_mean=h_norm,
        repetition_rate=(rep_n / rep_d) if rep_d > 0 else float("nan"),
    )


def _save_csv(stats: list[ScaleStats], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["cfg_scale", "n_actions", "n_transitions", "entropy_mean", "entropy_norm_mean", "repetition_rate"]
        )
        for s in stats:
            w.writerow(
                [
                    s.cfg_scale,
                    s.n_actions,
                    s.n_transitions,
                    f"{s.entropy_mean:.6f}",
                    f"{s.entropy_norm_mean:.6f}",
                    f"{s.repetition_rate:.6f}",
                ]
            )
    print(f"Wrote: {out_csv}")


def _print(stats: list[ScaleStats]) -> None:
    print("")
    print(f"{'scale':>8} | {'n_actions':>10} | {'entropy':>10} | {'entropy_norm':>12} | {'repeat_rate':>11}")
    print("-" * 64)
    for s in stats:
        print(
            f"{s.cfg_scale:>8.2f} | {s.n_actions:>10d} | {s.entropy_mean:>10.4f} | "
            f"{s.entropy_norm_mean:>12.4f} | {s.repetition_rate:>11.4f}"
        )
    print("")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure action entropy / repetition rate vs CFG scales.")
    parser.add_argument("--policy_path", type=str, required=True)
    parser.add_argument("--env_task", type=str, default="libero_spatial,libero_object")
    parser.add_argument("--env_task_ids", type=str, default=None, help="e.g. '0-9' or '0,1,2'")
    parser.add_argument("--cfg_scales", type=str, default="0.5,1.0,1.5,2.0")
    parser.add_argument(
        "--use_cfg",
        dest="use_cfg",
        action="store_true",
        default=True,
        help="Enable CFG during inference (uses policy cfg_enabled_inference/cfg_guidance_scale).",
    )
    parser.add_argument(
        "--no_use_cfg",
        dest="use_cfg",
        action="store_false",
        help="Disable CFG during inference (forces guidance scale to 1.0 and runs a single baseline).",
    )
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--use_async_envs", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n_action_steps", type=int, default=10)
    parser.add_argument("--entropy_bins", type=int, default=31)
    parser.add_argument("--repeat_tol", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output_csv", type=str, required=True, help="Path to write a single CSV file.")
    args = parser.parse_args()

    init_logging()
    register_third_party_plugins()
    _ = get_safe_torch_device(args.device, log=True)
    set_seed(args.seed)

    scales = _parse_float_list(args.cfg_scales)
    if not args.use_cfg:
        scales = [1.0]
    task_ids = _parse_task_ids(args.env_task_ids)

    stats = []
    for scale in scales:
        print(f"Running cfg_scale={scale} (use_cfg={args.use_cfg}) ...")
        stats.append(
            _run_one_scale(
                cfg_scale=scale,
                use_cfg=args.use_cfg,
                policy_path=args.policy_path,
                env_task=args.env_task,
                task_ids=task_ids,
                eval_batch_size=args.eval_batch_size,
                use_async_envs=args.use_async_envs,
                device=args.device,
                n_action_steps=args.n_action_steps,
                repeat_tol=args.repeat_tol,
                entropy_bins=args.entropy_bins,
                seed=args.seed,
            )
        )

    _print(stats)
    _save_csv(stats, Path(args.output_csv))


if __name__ == "__main__":
    main()
