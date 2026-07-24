"""
run_exp5.py — Experiment 5
============================
Theoretical hump-generation illustration via two-state volatility mixture.

Outputs:
  results/exp5_theoretical_sdf_mixture.png  — main theoretical plot
  results/exp5_diagnostics.csv              — mixture SDF diagnostics
"""

import os
import sys
import logging
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.theoretical_sdf import run_theoretical_experiment, MixtureConfig, mixture_sdf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run_exp5() -> dict:
    """Execute Experiment 5: theoretical SDF hump illustration.

    Returns
    -------
    dict
        Keys: configs, labels, diagnostics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("Exp 5 — Theoretical two-state volatility mixture SDF...")
    result = run_theoretical_experiment(save_dir=RESULTS_DIR)

    diagnostics = result.get("diagnostics", [])
    if diagnostics:
        diag_df = pd.DataFrame(diagnostics)
        diag_df.to_csv(os.path.join(RESULTS_DIR, "exp5_diagnostics.csv"), index=False)
        logger.info(f"\nShape diagnostics:\n{diag_df.to_string()}")

    # Additional sensitivity: vary lambda (market price of risk)
    _plot_lambda_sensitivity(RESULTS_DIR)

    logger.info(f"Exp 5 complete. Outputs in {RESULTS_DIR}")
    return result


def _plot_lambda_sensitivity(results_dir: str) -> None:
    """Plot SDF shapes for varying market prices of risk (constant lambda)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    lambda_values = [1.5, 2.5, 4.0]
    colours_state = {"mix": "#1a1aff", "s1": "#cc0000", "s2": "#009900"}

    cfg_base = MixtureConfig(
        p=0.60, sigma_low=0.10, sigma_high=0.40,
        lambda_mpr=2.5, tau=1.0 / 12,
        z_grid_lo=-3.5, z_grid_hi=3.5,
    )

    for ax, lmbd in zip(axes, lambda_values):
        cfg = MixtureConfig(
            p=cfg_base.p,
            sigma_low=cfg_base.sigma_low,
            sigma_high=cfg_base.sigma_high,
            lambda_mpr=lmbd,
            tau=cfg_base.tau,
            z_grid_lo=cfg_base.z_grid_lo,
            z_grid_hi=cfg_base.z_grid_hi,
        )
        z = np.linspace(cfg.z_grid_lo, cfg.z_grid_hi, 500)
        mix, s1, s2 = mixture_sdf(z, cfg)

        ax.plot(z, mix, color=colours_state["mix"], lw=2.5,
                label="Mixture SDF")
        ax.plot(z, s1, color=colours_state["s1"], lw=1.5, ls="--",
                label=f"State 1 (σ={cfg.sigma_low:.2f})")
        ax.plot(z, s2, color=colours_state["s2"], lw=1.5, ls=":",
                label=f"State 2 (σ={cfg.sigma_high:.2f})")
        ax.axvline(0, color="grey", lw=0.7)
        ax.set_title(f"λ = {lmbd:.1f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("z", fontsize=9)
        ax.set_ylabel("SDF m(z)", fontsize=9)
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 5 — SDF Shape Sensitivity to Market Price of Risk λ\n"
        "(p=0.60, σ_L=0.10, σ_H=0.40, τ=1M)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    path = os.path.join(results_dir, "exp5_lambda_sensitivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


if __name__ == "__main__":
    result = run_exp5()
    print("\nDiagnostics:")
    for d in result.get("diagnostics", []):
        print(f"  {d['label']}: non_monotone={d['is_non_monotone']}, "
              f"n_sign_changes={d['n_sign_changes']}, "
              f"hump@z={d['hump_location_z']:.2f}")
