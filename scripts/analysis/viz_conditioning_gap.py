"""Plot conditioning-gap probe results — Shapley-only.

Inputs: .npz produced by probe_conditioning_gap.py
  tau          [T]
  obs_suite    [N]   string array
  branch_mse   [N, T, 8]
  branch_names [8]   ('v_svp', 'v_sv', 'v_sp', 'v_vp', 'v_s', 'v_v', 'v_p', 'v_o')

Outputs (under outputs/analysis/cond_gap/):
  per_branch_loss.png            — L_branch(τ) for all 8 branches, mean ± SE band
  shapley_loss_decomposition.png — order-averaged Φ_state, Φ_vision, Φ_prompt
  per_suite_shapley.png          — 4-suite × 3-modality grid of Φ_M(τ)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Shapley weights for n=3 modalities. For modality M, average marginal of
# adding M over all 3! orderings:
#   |S|=0 → 1/3 ; |S|=1 → 1/6 (each of two singleton coalitions) ; |S|=2 → 1/3.
# Sum of the three Φ_M curves equals L(v_o) - L(v_svp) at every τ.
def shapley_phis(branch_mse: np.ndarray, name_idx: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L_o   = branch_mse[..., name_idx["v_o"]]
    L_s   = branch_mse[..., name_idx["v_s"]]
    L_v   = branch_mse[..., name_idx["v_v"]]
    L_p   = branch_mse[..., name_idx["v_p"]]
    L_sv  = branch_mse[..., name_idx["v_sv"]]
    L_sp  = branch_mse[..., name_idx["v_sp"]]
    L_vp  = branch_mse[..., name_idx["v_vp"]]
    L_svp = branch_mse[..., name_idx["v_svp"]]

    phi_state = (
        (1 / 3) * (L_o  - L_s)
        + (1 / 6) * (L_v  - L_sv)
        + (1 / 6) * (L_p  - L_sp)
        + (1 / 3) * (L_vp - L_svp)
    )
    phi_vision = (
        (1 / 3) * (L_o  - L_v)
        + (1 / 6) * (L_s  - L_sv)
        + (1 / 6) * (L_p  - L_vp)
        + (1 / 3) * (L_sp - L_svp)
    )
    phi_prompt = (
        (1 / 3) * (L_o  - L_p)
        + (1 / 6) * (L_s  - L_sp)
        + (1 / 6) * (L_v  - L_vp)
        + (1 / 3) * (L_sv - L_svp)
    )
    return phi_state, phi_vision, phi_prompt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default="outputs/analysis/cond_gap/cond_gap_8way_libero.npz",
    )
    p.add_argument("--out_dir", default="outputs/analysis/cond_gap")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.input, allow_pickle=True)
    tau = data["tau"]
    branch_mse = data["branch_mse"]
    obs_suite = data["obs_suite"]
    branch_names = list(data["branch_names"])
    print(f"Loaded {branch_mse.shape[0]} obs × {branch_mse.shape[1]} τ pts × "
          f"{branch_mse.shape[2]} branches  | branches={branch_names}")
    name_idx = {n: i for i, n in enumerate(branch_names)}
    N, T, _ = branch_mse.shape

    # ----- Plot 1: per-branch loss curves (NOT Shapley; raw 8 branches) -----
    fig, ax = plt.subplots(figsize=(9, 5))
    palette = {
        "v_svp": ("#1f77b4", "-"),
        "v_sv":  ("#2ca02c", "-"),
        "v_sp":  ("#9467bd", "-"),
        "v_vp":  ("#8c564b", "-"),
        "v_s":   ("#ff7f0e", "--"),
        "v_v":   ("#17becf", "--"),
        "v_p":   ("#bcbd22", "--"),
        "v_o":   ("#7f7f7f", ":"),
    }
    for name in branch_names:
        i = name_idx[name]
        loss = branch_mse[:, :, i]
        m = loss.mean(0)
        se = loss.std(0) / np.sqrt(N)
        c, ls = palette[name]
        ax.plot(tau, m, color=c, linestyle=ls, label=name, lw=2)
        ax.fill_between(tau, m - se, m + se, color=c, alpha=0.15)
    ax.set_xlabel(r"flow timestep $\tau$ (1 = pure noise, 0 = clean)")
    ax.set_ylabel(r"per-branch flow-matching MSE  $L_{\rm branch}(\tau)$")
    ax.set_title("Per-branch velocity-prediction loss (libero, 8-way CFG base, N=1024)")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "per_branch_loss.png", dpi=150)
    plt.close(fig)
    print(f"saved {out_dir/'per_branch_loss.png'}")

    # ----- Shapley loss decomposition (order-averaged) ---------------------
    phi_state, phi_vision, phi_prompt = shapley_phis(branch_mse, name_idx)
    L_o   = branch_mse[..., name_idx["v_o"]]
    L_svp = branch_mse[..., name_idx["v_svp"]]

    # Sanity check: Σ Φ_M ≈ L(v_o) − L(v_svp).
    sum_phi = phi_state + phi_vision + phi_prompt
    expected = L_o - L_svp
    rel_err = np.abs(sum_phi - expected).mean() / (np.abs(expected).mean() + 1e-9)
    print(f"[shapley check] Σ Φ_M  vs  L(v_o)-L(v_svp): mean rel err = {rel_err:.2e}")

    def stats(x):
        return x.mean(0), x.std(0) / np.sqrt(x.shape[0])

    ps_m, ps_se = stats(phi_state)
    pv_m, pv_se = stats(phi_vision)
    pp_m, pp_se = stats(phi_prompt)

    # ----- Plot 2: Shapley Φ_M(τ) ------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, se, name, color in [
        (ps_m, ps_se, r"$\Phi_{\rm state}^{\rm Shapley}$",  "#ff7f0e"),
        (pv_m, pv_se, r"$\Phi_{\rm vision}^{\rm Shapley}$", "#17becf"),
        (pp_m, pp_se, r"$\Phi_{\rm prompt}^{\rm Shapley}$", "#1f77b4"),
    ]:
        ax.plot(tau, m, color=color, lw=2.0, label=name)
        ax.fill_between(tau, m - se, m + se, color=color, alpha=0.18)
    total_m = (L_o - L_svp).mean(0)
    ax.plot(tau, total_m, color="black", lw=1.0, linestyle="--",
            label=r"total $L(v_o)-L(v_{svp})$  ($=\sum_M \Phi_M$)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel(r"flow timestep $\tau$")
    ax.set_ylabel(r"$\Phi_M^{\rm Shapley}(\tau)$  (loss reduction attributed to $M$)")
    ax.set_title("Order-averaged Shapley loss decomposition (libero, 8-way CFG base, N=1024)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "shapley_loss_decomposition.png", dpi=150)
    plt.close(fig)
    print(f"saved {out_dir/'shapley_loss_decomposition.png'}")

    # ----- Plot 3: per-suite Shapley breakdown -----------------------------
    # One panel per suite, all three modalities overlaid.
    suites = sorted(set(obs_suite.tolist()))
    n = len(suites)
    ncols = 2 if n >= 2 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7.5 * ncols, 4.5 * nrows), sharex=True, sharey=True
    )
    axes_flat = np.array(axes).reshape(-1)
    for ax_i, suite in enumerate(suites):
        ax = axes_flat[ax_i]
        m = obs_suite == suite
        Ls = branch_mse[m]
        ns = Ls.shape[0]
        ps_s, pv_s, pp_s = shapley_phis(Ls, name_idx)
        for phi_s, label, color in [
            (ps_s, r"$\Phi_{\rm state}^{\rm Shapley}$",  "#ff7f0e"),
            (pv_s, r"$\Phi_{\rm vision}^{\rm Shapley}$", "#17becf"),
            (pp_s, r"$\Phi_{\rm prompt}^{\rm Shapley}$", "#1f77b4"),
        ]:
            mu = phi_s.mean(0)
            se = phi_s.std(0) / np.sqrt(ns)
            ax.plot(tau, mu, color=color, lw=2.0, label=label)
            ax.fill_between(tau, mu - se, mu + se, color=color, alpha=0.2)
        ax.axhline(0, color="black", lw=0.5)
        ax.grid(alpha=0.3)
        ax.set_title(f"{suite}  (n={ns})")
        ax.set_xlabel(r"$\tau$")
        ax.set_ylabel(r"$\Phi_M^{\rm Shapley}(\tau)$")
        ax.legend(loc="upper left", fontsize=9)
    # Hide any empty cells.
    for ax_i in range(len(suites), len(axes_flat)):
        axes_flat[ax_i].set_visible(False)
    fig.suptitle("Per-suite Shapley loss decomposition (libero, 8-way CFG base)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "per_suite_shapley.png", dpi=150)
    plt.close(fig)
    print(f"saved {out_dir/'per_suite_shapley.png'}")

    # ----- Numeric summary table -------------------------------------------
    print("\nShapley Φ_M(τ) (averaged over all 6 orderings):")
    print(f"  {'τ':>6}  {'Φ_state':>16}  {'Φ_vision':>16}  {'Φ_prompt':>16}")
    for t_target in [0.05, 0.2, 0.5, 0.8, 0.95]:
        i = int(np.argmin(np.abs(tau - t_target)))
        print(f"  τ={tau[i]:.3f}  {ps_m[i]:+9.4f} ± {ps_se[i]:6.4f}  "
              f"{pv_m[i]:+9.4f} ± {pv_se[i]:6.4f}  "
              f"{pp_m[i]:+9.4f} ± {pp_se[i]:6.4f}")

    print(f"\nAll plots → {out_dir}")


if __name__ == "__main__":
    main()
