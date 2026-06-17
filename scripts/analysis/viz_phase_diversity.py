#!/usr/bin/env python
"""Cluster + visualize K-seed action chunks from probe_phase_diversity.

For each of the 4 phase frames:
- PCA 10D, run KMeans for k ∈ {2..6}.
- Print silhouette + cluster sizes per k. The user reads these directly —
  no auto-selected "best k", which got fooled by tiny-outlier splits before.
- Render two clusterings side by side per phase: k=2 and k=3, with PCA
  scatter, integrated EE-XY trajectory overlay, and per-cluster medoid
  action chunks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def cluster_phase(chunks_KCD: np.ndarray, k_max: int = 6, pca_dim: int = 10):
    """Per-phase PCA + KMeans for all k ∈ [2, k_max]. Reports raw stats; no
    auto-pick of best k. Caller decides how to interpret cluster sizes."""
    K = chunks_KCD.shape[0]
    X = chunks_KCD.reshape(K, -1).astype(np.float64)
    pca = PCA(n_components=min(pca_dim, X.shape[1], K))
    Z = pca.fit_transform(X)

    sil_per_k = {}
    labels_per_k = {}
    sizes_per_k = {}
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        labs = km.labels_
        sizes = np.bincount(labs, minlength=k)
        if 1 < len(set(labs)) < K:
            sil = silhouette_score(Z, labs, sample_size=min(K, 1024))
        else:
            sil = float("nan")
        sil_per_k[k] = sil
        labels_per_k[k] = labs
        sizes_per_k[k] = sizes.tolist()

    centroid = Z.mean(axis=0)
    spread_iso = float(np.linalg.norm(Z - centroid, axis=1).std())
    return {
        "Z": Z,
        "explained_var_ratio": pca.explained_variance_ratio_,
        "sil_per_k": sil_per_k,
        "labels_per_k": labels_per_k,
        "sizes_per_k": sizes_per_k,
        "spread_iso": spread_iso,
    }


def medoids_in_clusters(Z: np.ndarray, labs: np.ndarray, k: int) -> list[tuple[int, int, int]]:
    """Return list of (cluster_id, sample_idx_of_medoid, cluster_size)."""
    out = []
    for c in range(k):
        sel = np.where(labs == c)[0]
        if len(sel) == 0:
            continue
        cen = Z[sel].mean(axis=0)
        dists = np.linalg.norm(Z[sel] - cen, axis=1)
        out.append((c, int(sel[dists.argmin()]), int(len(sel))))
    return out


def plot_for_k(
    fig, gs_row, p, name, off, actions_p, gt_p, r, k, A,
):
    """Plot one row per phase × k: PCA scatter | EE-XY traj | medoid chunks (small)."""
    Z = r["Z"]
    labs = r["labels_per_k"][k]
    sizes = r["sizes_per_k"][k]
    sil = r["sil_per_k"][k]
    medoids = medoids_in_clusters(Z, labs, k)

    # (1) PCA scatter
    ax = fig.add_subplot(gs_row[0])
    for c in range(k):
        sel = labs == c
        ax.scatter(Z[sel, 0], Z[sel, 1], s=6, alpha=0.4, label=f"c{c} n={sel.sum()}")
    ax.set_xlabel(f"PC1 ({r['explained_var_ratio'][0]:.1%})")
    ax.set_ylabel(f"PC2 ({r['explained_var_ratio'][1]:.1%})")
    ax.set_title(f"{name} (off={off}) k={k} sil={sil:+.3f}")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)

    # (2) Integrated EE-XY trajectory overlay
    ax = fig.add_subplot(gs_row[1])
    traj = np.cumsum(actions_p[:, :, :3], axis=1)  # [K, chunk, 3]
    for c in range(k):
        sel_idx = np.where(labs == c)[0]
        for i in sel_idx[: min(48, len(sel_idx))]:
            ax.plot(traj[i, :, 0], traj[i, :, 1], lw=0.4, alpha=0.25, color=f"C{c}")
    gt_traj = np.cumsum(gt_p[:, :3], axis=0)
    ax.plot(gt_traj[:, 0], gt_traj[:, 1], lw=2, color="k", label="GT")
    ax.set_xlabel("∫ Δx")
    ax.set_ylabel("∫ Δy")
    ax.set_title(f"k={k}: integrated EE-XY by cluster")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")

    # (3) Per-cluster medoid action chunks (small multi-dim plot)
    ax = fig.add_subplot(gs_row[2])
    for c, mi, n in medoids:
        # Plot dim 0 (Δx) and dim 6 (gripper) on separate y-axes; cleanest signal.
        ax.plot(actions_p[mi, :, 0], color=f"C{c}", lw=1.0, label=f"c{c}(n={n}) Δx", alpha=0.9)
    ax.plot(gt_p[:, 0], color="k", ls="--", lw=1.2, label="GT Δx")
    ax.set_xlabel("step")
    ax.set_ylabel("Δx (action[0])")
    ax2 = ax.twinx()
    for c, mi, n in medoids:
        ax2.plot(actions_p[mi, :, 6], color=f"C{c}", lw=1.0, ls=":", alpha=0.7)
    ax2.plot(gt_p[:, 6], color="k", ls=":", lw=1.0)
    ax2.set_ylabel("gripper (dotted)", color="gray")
    ax2.tick_params(axis="y", labelcolor="gray")
    ax.set_title(f"k={k}: medoid Δx (solid) + gripper (dotted)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)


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
    print(f"task: {task_texts[0]}")

    results = {}
    for p, name in enumerate(phase_names):
        r = cluster_phase(actions[p])
        results[name] = r
        sil_str = "  ".join(f"k={k}:sil={s:+.3f} sizes={tuple(r['sizes_per_k'][k])}" for k, s in r["sil_per_k"].items())
        print(f"[{name:>12s}] off={phase_offsets[p]:>4d}  spread_iso={r['spread_iso']:.3f}")
        print(f"             {sil_str}")

    # -- One big figure: rows = phases × {k=2, k=3}, cols = (PCA, EE-traj, medoid)
    n_rows = P * 2
    fig = plt.figure(figsize=(15, 3.6 * n_rows))
    gs = fig.add_gridspec(n_rows, 3)

    for p, name in enumerate(phase_names):
        for ki, k in enumerate([2, 3]):
            row = p * 2 + ki
            gs_row = [gs[row, c] for c in range(3)]
            plot_for_k(
                fig, gs_row, p, name, phase_offsets[p],
                actions[p], gt[p], results[name], k, A,
            )

    fig.suptitle(
        f"Per-phase mode diversity (pi05_libero, K={K} seeds, episode 0)\n"
        f"task: {task_texts[0]}",
        fontsize=11,
    )
    fig.tight_layout()
    out_png = out_dir / f"phase_diversity_K{K}.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    print(f"saved {out_png}")

    # -- Per-cluster medoid action chunks (full 7 dims), for k=2 and k=3
    # 2P rows × 7 cols. Each row corresponds to (phase, k).
    n_rows_med = P * 2
    fig2, axes2 = plt.subplots(n_rows_med, A, figsize=(2.2 * A, 2.2 * n_rows_med), sharex=True)
    if n_rows_med == 1:
        axes2 = axes2[None, :]
    for p, name in enumerate(phase_names):
        r = results[name]
        for ki, k in enumerate([2, 3]):
            row = p * 2 + ki
            labs = r["labels_per_k"][k]
            sizes = r["sizes_per_k"][k]
            sil = r["sil_per_k"][k]
            medoids = medoids_in_clusters(r["Z"], labs, k)
            for d in range(A):
                ax = axes2[row, d]
                for c, mi, n in medoids:
                    ax.plot(
                        actions[p, mi, :, d], color=f"C{c}", lw=1.1,
                        label=f"c{c} n={n}" if d == 0 else None,
                    )
                ax.plot(gt[p, :, d], color="k", lw=1.3, ls="--",
                        label="GT" if d == 0 else None)
                if row == 0:
                    ax.set_title(f"a[{d}]")
                if d == 0:
                    ax.set_ylabel(
                        f"{name} k={k}\nsil={sil:+.2f}", fontsize=8,
                    )
                    ax.legend(fontsize=6, loc="best")
                ax.grid(alpha=0.3)
                ax.axhline(0, color="gray", lw=0.5, alpha=0.4)
    for d in range(A):
        axes2[-1, d].set_xlabel("step in chunk")
    fig2.suptitle(
        f"Per-cluster medoid action chunks vs GT (K={K})\n"
        f"task: {task_texts[0]}",
        fontsize=10,
    )
    fig2.tight_layout()
    out_png2 = out_dir / f"phase_diversity_K{K}_medoids.png"
    fig2.savefig(out_png2, dpi=120, bbox_inches="tight")
    print(f"saved {out_png2}")

    # -- Summary text
    out_txt = out_dir / f"phase_diversity_K{K}_summary.txt"
    with out_txt.open("w") as f:
        f.write(f"# probe input: {inp}\n")
        f.write(f"# K={K} chunk={chunk} action_dim={A}\n")
        f.write(f"# task: {task_texts[0]}\n\n")
        f.write("phase\toff\tspread\tk\tsil\tsizes\n")
        for p, name in enumerate(phase_names):
            r = results[name]
            for k in r["sil_per_k"]:
                sz = tuple(r["sizes_per_k"][k])
                f.write(f"{name}\t{phase_offsets[p]}\t{r['spread_iso']:.3f}\t{k}\t{r['sil_per_k'][k]:.3f}\t{sz}\n")
    print(f"saved {out_txt}")


if __name__ == "__main__":
    main()
