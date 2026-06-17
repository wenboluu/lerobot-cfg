#!/usr/bin/env python
"""Plot per-frame EEF endpoint dispersion across an entire episode.

For data from probe_trajectory_diversity.py. Shows whether per-frame seed
diversity is uniform along the trajectory or spikes at decision points.

Plots:
1. Top panel: mean_radius and max_radius (across K seeds) vs frame index,
   with gripper-command timeline overlay (ribbon).
2. Middle panel: per-axis std (Σ Δx, Σ Δy, Σ Δz) vs frame index.
3. Bottom panel: 2D scatter of all per-frame endpoint clouds in PC1-PC2 of
   the full [T*K, 3] endpoint space, colored by frame index → shows the
   trajectory of "predicted future EEF position" through time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        default="outputs/analysis/multimodal_probe/trajectory_diversity_K1024.npz",
    )
    ap.add_argument(
        "--output_dir", default="outputs/analysis/multimodal_probe",
    )
    args = ap.parse_args()

    inp = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(inp, allow_pickle=True)
    endpoints = d["endpoints"]                  # [T, K, 3]
    centroid = d["endpoint_centroid"]           # [T, 3]
    std = d["endpoint_std"]                     # [T, 3]
    mean_rad = d["endpoint_mean_rad"]           # [T]
    max_rad = d["endpoint_max_rad"]             # [T]
    gripper = d["gripper_cmd"]                  # [T]
    gt_endpoint = d["gt_endpoint"]              # [T, 3]
    K = int(d["K"])
    task = str(d["task_text"])
    T = endpoints.shape[0]

    print(f"loaded {inp.name}: T={T} K={K}")
    print(f"task: {task}")
    print(f"mean_rad: avg={mean_rad.mean():.4f}  max={mean_rad.max():.4f}  min={mean_rad.min():.4f}")
    print(f"max_rad : avg={max_rad.mean():.4f}  max={max_rad.max():.4f}")
    cmag = np.linalg.norm(centroid, axis=1)
    disp_ratio = mean_rad / np.clip(cmag, 1e-6, None)
    print(f"dispersion ratio (mean_rad / |centroid|): avg={disp_ratio.mean():.4%}  max={disp_ratio.max():.4%}")

    # Detect gripper transitions for annotation.
    sign = (gripper > 0).astype(np.int8)
    diff = np.diff(sign)
    closes = np.where(diff < 0)[0] + 1
    opens = np.where(diff > 0)[0] + 1
    print(f"gripper closes at frames: {list(closes)}  opens at: {list(opens)}")

    # ---- Plot ------------------------------------------------------------
    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=False)
    frame_x = np.arange(T)

    # (1) Dispersion (mean_rad, max_rad) vs frame
    ax = axes[0]
    ax.plot(frame_x, mean_rad, lw=1.5, color="C0", label="mean radius (across K)")
    ax.plot(frame_x, max_rad, lw=1.0, color="C3", alpha=0.7, label="max radius (across K)")
    ax.fill_between(frame_x, 0, mean_rad, alpha=0.15, color="C0")
    for c in closes:
        ax.axvline(c, color="C2", lw=1, ls="--", alpha=0.6)
    for o in opens:
        ax.axvline(o, color="C1", lw=1, ls=":", alpha=0.6)
    ax.set_xlabel("frame")
    ax.set_ylabel("‖endpoint − centroid‖")
    ax.set_title(
        f"EEF endpoint dispersion across {T} frames (K={K} noise seeds per frame)\n"
        f"vertical lines: gripper close (--, green)  /  open (:, orange)"
    )
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    # (2) Per-axis std
    ax = axes[1]
    ax.plot(frame_x, std[:, 0], lw=1.2, label="std Σ Δx")
    ax.plot(frame_x, std[:, 1], lw=1.2, label="std Σ Δy")
    ax.plot(frame_x, std[:, 2], lw=1.2, label="std Σ Δz")
    for c in closes:
        ax.axvline(c, color="C2", lw=1, ls="--", alpha=0.6)
    for o in opens:
        ax.axvline(o, color="C1", lw=1, ls=":", alpha=0.6)
    ax.set_xlabel("frame")
    ax.set_ylabel("per-axis std across K")
    ax.set_title("Endpoint std (per-axis) along trajectory")
    ax.legend()
    ax.grid(alpha=0.3)

    # (3) Centroid trajectory in XY
    ax = axes[2]
    sc = ax.scatter(centroid[:, 0], centroid[:, 1], c=frame_x, cmap="viridis", s=10, label="prediction centroid")
    ax.plot(centroid[:, 0], centroid[:, 1], color="gray", lw=0.5, alpha=0.5)
    ax.set_xlabel("Σ Δx (centroid)")
    ax.set_ylabel("Σ Δy (centroid)")
    ax.set_title("Predicted endpoint centroid trajectory in XY (color = frame)")
    plt.colorbar(sc, ax=ax, label="frame")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")

    # (4) Gripper command + dispersion ratio overlay
    ax = axes[3]
    ax.plot(frame_x, gripper, lw=1.5, color="k", label="gripper cmd (demo)")
    ax2 = ax.twinx()
    ax2.plot(frame_x, disp_ratio, lw=1.0, color="C3", alpha=0.7, label="dispersion / |centroid|")
    ax2.set_ylabel("dispersion ratio", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")
    ax.set_xlabel("frame")
    ax.set_ylabel("gripper command")
    ax.set_title("Gripper command (demo) and per-frame dispersion ratio")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out_png = out_dir / f"trajectory_diversity_K{K}.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"saved {out_png}")

    # Brief stats summary
    out_txt = out_dir / f"trajectory_diversity_K{K}.txt"
    with out_txt.open("w") as f:
        f.write(f"# input: {inp}\n")
        f.write(f"# T={T}  K={K}  task={task}\n")
        f.write(f"\nmean_rad   : avg={mean_rad.mean():.4f}  max={mean_rad.max():.4f}  min={mean_rad.min():.4f}\n")
        f.write(f"max_rad    : avg={max_rad.mean():.4f}  max={max_rad.max():.4f}\n")
        f.write(f"|centroid| : avg={cmag.mean():.3f}  max={cmag.max():.3f}\n")
        f.write(f"dispersion ratio (mean_rad/|centroid|): avg={disp_ratio.mean():.4%}  max={disp_ratio.max():.4%}\n")
        f.write(f"gripper closes: {list(map(int, closes))}\n")
        f.write(f"gripper opens : {list(map(int, opens))}\n")
        f.write(f"\nframe\tmean_rad\tmax_rad\t|centroid|\tdisp_ratio\tgripper\n")
        for t in range(T):
            f.write(f"{t}\t{mean_rad[t]:.4f}\t{max_rad[t]:.4f}\t{cmag[t]:.3f}\t{disp_ratio[t]:.4%}\t{gripper[t]:+.2f}\n")
    print(f"saved {out_txt}")


if __name__ == "__main__":
    main()
