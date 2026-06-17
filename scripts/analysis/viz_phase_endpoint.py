#!/usr/bin/env python
"""End-effector endpoint analysis for K-seed action chunks.

Action-space distances between cluster medoids can look small even when chunks
trace meaningfully different paths — and vice versa, action-space distances
can look big from rotational/orientation noise that doesn't actually move the
EEF anywhere different. The right semantic test is:

    endpoint_k = Σ_{step=0..49} action[k, step, :3]

(libero action[:, 0:3] is EE-XYZ delta; sum over a 50-step chunk gives the
relative EEF displacement from the obs frame). If endpoints are tightly
clustered, the chunks are functionally equivalent regardless of subtle
action-space differences. If endpoints fan out, the modes are real.

Per phase, we plot:
1. Endpoint XY scatter (K dots) + GT endpoint.
2. Endpoint Z marginal histogram (often the discriminative axis for grasp
   approach vs lift).
3. Distance-from-centroid histogram + numerical dispersion stats.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/analysis/multimodal_probe/phase_diversity_K1024.npz")
    ap.add_argument("--output_dir", default="outputs/analysis/multimodal_probe")
    args = ap.parse_args()

    inp = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(inp, allow_pickle=True)
    actions = d["actions"]      # [P, K, chunk, action_dim]
    gt = d["gt_actions"]        # [P, chunk, action_dim]
    phase_names = list(d["phase_names"])
    phase_offsets = list(d["phase_offsets"])
    task_texts = list(d["task_texts"])
    K = int(d["K"])

    P, _, chunk, A = actions.shape
    print(f"loaded {inp.name}: P={P} K={K} chunk={chunk} action_dim={A}")
    print(f"task: {task_texts[0]}\n")

    # endpoint[p, k] = Σ_step action[p, k, :, :3]   shape [P, K, 3]
    endpoints = actions[..., :3].sum(axis=2)
    gt_endpoints = gt[..., :3].sum(axis=1)            # [P, 3]

    # Per-phase stats
    print(f"{'phase':>12s} {'centroid (mm-ish)':>30s}  {'std_per_axis':>20s}  {'mean_radius':>11s}  {'max_radius':>11s}  GT_dist")
    rows = []
    for p, name in enumerate(phase_names):
        ep = endpoints[p]                              # [K, 3]
        cen = ep.mean(axis=0)
        std = ep.std(axis=0)
        rad = np.linalg.norm(ep - cen, axis=1)
        gt_dist = float(np.linalg.norm(gt_endpoints[p] - cen))
        print(
            f"{name:>12s}  ({cen[0]:+.3f},{cen[1]:+.3f},{cen[2]:+.3f})"
            f"  ({std[0]:.3f},{std[1]:.3f},{std[2]:.3f})"
            f"   {rad.mean():>9.3f}  {rad.max():>9.3f}   {gt_dist:.3f}"
        )
        rows.append({
            "phase": name, "off": phase_offsets[p], "centroid": cen.tolist(),
            "std": std.tolist(), "mean_radius": float(rad.mean()),
            "max_radius": float(rad.max()), "gt_dist_from_centroid": gt_dist,
            "gt_endpoint": gt_endpoints[p].tolist(),
        })

    # -- Plot: 3 columns per phase × P rows ---
    fig, axes = plt.subplots(P, 3, figsize=(13, 3.2 * P))
    if P == 1:
        axes = axes[None, :]
    for p, name in enumerate(phase_names):
        ep = endpoints[p]                              # [K, 3]
        gtep = gt_endpoints[p]
        cen = ep.mean(axis=0)
        std = ep.std(axis=0)
        rad = np.linalg.norm(ep - cen, axis=1)

        # (1) Endpoint XY scatter
        ax = axes[p, 0]
        ax.scatter(ep[:, 0], ep[:, 1], s=6, alpha=0.4, color="C0", label=f"K={K} seeds")
        ax.scatter([cen[0]], [cen[1]], s=140, marker="x", color="C0", linewidth=2.5, label="centroid")
        ax.scatter([gtep[0]], [gtep[1]], s=140, marker="*", color="k", label="GT")
        ax.set_xlabel("Σ Δx")
        ax.set_ylabel("Σ Δy")
        ax.set_title(f"{name} (off={phase_offsets[p]}): EEF endpoint XY")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")

        # (2) Z marginal histogram + GT line
        ax = axes[p, 1]
        ax.hist(ep[:, 2], bins=40, alpha=0.7, color="C0")
        ax.axvline(gtep[2], color="k", lw=1.5, label=f"GT z={gtep[2]:+.3f}")
        ax.axvline(cen[2], color="C0", ls="--", lw=1.2, label=f"centroid z={cen[2]:+.3f}")
        ax.set_xlabel("Σ Δz")
        ax.set_ylabel("count")
        ax.set_title(f"{name}: EEF endpoint Z marginal (std={std[2]:.3f})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # (3) Distance-from-centroid histogram
        ax = axes[p, 2]
        ax.hist(rad, bins=40, alpha=0.7, color="C2")
        ax.axvline(rad.mean(), color="C2", ls="--", lw=1.2, label=f"mean={rad.mean():.3f}")
        ax.axvline(rad.max(), color="C3", ls="--", lw=1.2, label=f"max={rad.max():.3f}")
        gt_dist = float(np.linalg.norm(gtep - cen))
        ax.axvline(gt_dist, color="k", lw=1.5, label=f"GT={gt_dist:.3f}")
        ax.set_xlabel("‖endpoint − centroid‖")
        ax.set_ylabel("count")
        ax.set_title(f"{name}: dispersion (per-axis std=({std[0]:.2f},{std[1]:.2f},{std[2]:.2f}))")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"EEF endpoint analysis after chunk execution (K={K} seeds, episode 0)\n"
        f"task: {task_texts[0]}",
        fontsize=11,
    )
    fig.tight_layout()
    out_png = out_dir / f"phase_endpoint_K{K}.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"\nsaved {out_png}")

    # Summary text
    out_txt = out_dir / f"phase_endpoint_K{K}.txt"
    with out_txt.open("w") as f:
        f.write(f"# probe input: {inp}\n")
        f.write(f"# K={K} chunk={chunk}\n")
        f.write(f"# task: {task_texts[0]}\n\n")
        f.write("phase\toff\tcentroid_x\tcentroid_y\tcentroid_z\tstd_x\tstd_y\tstd_z\tmean_rad\tmax_rad\tgt_dist\n")
        for r in rows:
            cx, cy, cz = r["centroid"]
            sx, sy, sz = r["std"]
            f.write(
                f"{r['phase']}\t{r['off']}\t{cx:.4f}\t{cy:.4f}\t{cz:.4f}"
                f"\t{sx:.4f}\t{sy:.4f}\t{sz:.4f}"
                f"\t{r['mean_radius']:.4f}\t{r['max_radius']:.4f}"
                f"\t{r['gt_dist_from_centroid']:.4f}\n"
            )
    print(f"saved {out_txt}")


if __name__ == "__main__":
    main()
