#!/usr/bin/env python
"""
Benchmark PI0.5 (pi05) forward latency vs number of actions (1..max_actions).

Measures *only* the model forward pass using CUDA events.

Typical usage (mamba env):
  cd /scratch/wl2707/research/robotics/lerobot
  PYTHONPATH="${PWD}/src:${PYTHONPATH}" mamba run -n lerobot \\
    python scripts/benchmark_pi05_action_latency.py --max-actions 1024 --stride 1 --repeat 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from repo root when src is not on path
_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root / "src") not in sys.path:
    sys.path.insert(0, str(_repo_root / "src"))

import torch

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch, make_att_2d_masks


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    q = min(max(q, 0.0), 1.0)
    k = (len(sorted_vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    if lo == hi:
        return sorted_vals[lo]
    frac = k - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark PI0.5 (pi05) model forward latency vs num_actions with CUDA events"
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--max-actions", type=int, default=2048, help="Max number of actions to test")
    parser.add_argument(
        "--stride",
        type=int,
        default=100,
        help="Stride for action counts (e.g. 100 -> 1, 101, 201, ... up to max_actions)",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup forward passes per action count")
    parser.add_argument("--repeat", type=int, default=10, help="Timed forward passes per action count")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16"])
    # PI0.5 defaults: PaliGemma text backbone is gemma_2b (2048-wide), action expert is gemma_300m.
    parser.add_argument("--paligemma-variant", type=str, default="gemma_2b", choices=["gemma_300m", "gemma_2b"])
    parser.add_argument(
        "--action-expert-variant", type=str, default="gemma_300m", choices=["gemma_300m", "gemma_2b"]
    )
    parser.add_argument("--image-size", type=int, default=224, help="Square image size for PaliGemma")
    parser.add_argument("--num-cameras", type=int, default=1, help="Number of image streams")
    parser.add_argument("--token-len", type=int, default=200, help="Language token length")
    parser.add_argument(
        "--mode",
        type=str,
        default="denoise_step",
        choices=["denoise_step", "train_forward"],
        help="What to time: one denoise-step forward (inference-like) or full train forward()",
    )
    parser.add_argument(
        "--trim-frac",
        type=float,
        default=0.1,
        help=(
            "Fraction of timing samples to trim from each tail before averaging "
            "(0.1 = drop fastest 10% and slowest 10%; set 0 to disable)."
        ),
    )
    parser.add_argument("--output", type=str, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU (timing will differ)")
        args.device = "cpu"

    device = torch.device(args.device)
    use_cuda_events = device.type == "cuda"

    # Build a PI0.5 config. Note: the implementation historically assumes chunk_size == action horizon,
    # but modeling has been updated to support variable action horizons for benchmarking.
    cfg = PI05Config(
        paligemma_variant=args.paligemma_variant,
        action_expert_variant=args.action_expert_variant,
        dtype=args.dtype,
        chunk_size=args.max_actions,
        n_action_steps=1,
        image_resolution=(args.image_size, args.image_size),
    )

    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    print(
        "Building PI05Pytorch (PI0.5): "
        f"paligemma={cfg.paligemma_variant}, expert={cfg.action_expert_variant}, dtype={cfg.dtype}..."
    )
    model = PI05Pytorch(cfg).to(device)
    model.eval()

    B = args.batch_size
    H = args.image_size
    W = args.image_size
    L = args.token_len
    A = cfg.max_action_dim

    # Fixed prefix inputs
    images = [torch.empty((B, 3, H, W), device=device, dtype=torch.float32).uniform_(-1.0, 1.0) for _ in range(args.num_cameras)]
    img_masks = [torch.ones((B,), device=device, dtype=torch.bool) for _ in range(args.num_cameras)]
    tokens = torch.zeros((B, L), device=device, dtype=torch.long)
    masks = torch.ones((B, L), device=device, dtype=torch.bool)

    # Fixed timestep to avoid sampling overhead in the timed region
    timestep = torch.full((B,), 0.5, device=device, dtype=torch.float32)

    prefix_pad_masks = None
    past_key_values = None
    if args.mode == "denoise_step":
        # Cache prefix past_key_values once (matches PI0.5 inference path).
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
                images, img_masks, tokens, masks
            )
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
            model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
            _, past_key_values = model.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()

    action_counts = list(range(1, args.max_actions + 1, args.stride))
    if action_counts[-1] != args.max_actions:
        action_counts.append(args.max_actions)

    results: list[tuple[int, float, float, float, float]] = []

    for num_actions in action_counts:
        # Build suffix inputs (outside timed region)
        actions = torch.randn((B, num_actions, A), device=device, dtype=torch.float32)
        noise = torch.randn((B, num_actions, A), device=device, dtype=torch.float32)

        with torch.no_grad():
            for _ in range(args.warmup):
                if args.mode == "train_forward":
                    _ = model.forward(
                        images, img_masks, tokens, masks, actions, noise=noise, time=timestep
                    )
                else:
                    x_t = timestep[:, None, None] * noise + (1 - timestep[:, None, None]) * actions
                    _ = model._denoise_step_single(
                        prefix_pad_masks=prefix_pad_masks,
                        past_key_values=past_key_values,
                        x_t=x_t,
                        timestep=timestep,
                    )
        if device.type == "cuda":
            torch.cuda.synchronize()

        if use_cuda_events:
            start_events = [torch.cuda.Event(enable_timing=True) for _ in range(args.repeat)]
            end_events = [torch.cuda.Event(enable_timing=True) for _ in range(args.repeat)]
            torch.cuda.synchronize()
            with torch.no_grad():
                for i in range(args.repeat):
                    start_events[i].record()
                    if args.mode == "train_forward":
                        _ = model.forward(
                            images, img_masks, tokens, masks, actions, noise=noise, time=timestep
                        )
                    else:
                        x_t = timestep[:, None, None] * noise + (1 - timestep[:, None, None]) * actions
                        _ = model._denoise_step_single(
                            prefix_pad_masks=prefix_pad_masks,
                            past_key_values=past_key_values,
                            x_t=x_t,
                            timestep=timestep,
                        )
                    end_events[i].record()
            torch.cuda.synchronize()
            times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(args.repeat)]
        else:
            import time as _time

            times_ms = []
            with torch.no_grad():
                for _ in range(args.repeat):
                    t0 = _time.perf_counter()
                    if args.mode == "train_forward":
                        _ = model.forward(
                            images, img_masks, tokens, masks, actions, noise=noise, time=timestep
                        )
                    else:
                        x_t = timestep[:, None, None] * noise + (1 - timestep[:, None, None]) * actions
                        _ = model._denoise_step_single(
                            prefix_pad_masks=prefix_pad_masks,
                            past_key_values=past_key_values,
                            x_t=x_t,
                            timestep=timestep,
                        )
                    times_ms.append((_time.perf_counter() - t0) * 1000.0)

        times_ms_sorted = sorted(times_ms)
        # Trim outliers from both tails before computing statistics.
        n = len(times_ms_sorted)
        k = int(n * max(0.0, min(args.trim_frac, 0.5)))
        if k > 0 and 2 * k < n:
            trimmed = times_ms_sorted[k : n - k]
        else:
            trimmed = times_ms_sorted

        mean_ms = sum(trimmed) / len(trimmed)
        p50 = _percentile(trimmed, 0.50)
        p90 = _percentile(trimmed, 0.90)
        p99 = _percentile(trimmed, 0.99)
        results.append((num_actions, mean_ms, p50, p90, p99))

        note = "CUDA events" if use_cuda_events else "CPU wall"
        print(
            f"num_actions={num_actions:4d}  mean={mean_ms:8.3f} ms  "
            f"p50={p50:8.3f}  p90={p90:8.3f}  p99={p99:8.3f}  ({note})"
        )

    print("\n--- Summary (PI0.5 forward latency vs num_actions) ---")
    print(f"{'num_actions':>10} {'mean_ms':>10} {'p50_ms':>10} {'p90_ms':>10} {'p99_ms':>10}")
    print("-" * 56)
    for num_actions, mean_ms, p50, p90, p99 in results:
        print(f"{num_actions:10d} {mean_ms:10.3f} {p50:10.3f} {p90:10.3f} {p99:10.3f}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write("num_actions,mean_ms,p50_ms,p90_ms,p99_ms\n")
            for num_actions, mean_ms, p50, p90, p99 in results:
                f.write(f"{num_actions},{mean_ms:.6f},{p50:.6f},{p90:.6f},{p99:.6f}\n")
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

