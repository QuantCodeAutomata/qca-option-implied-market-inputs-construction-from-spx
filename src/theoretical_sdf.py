"""
theoretical_sdf.py — Experiment 5
=====================================
Theoretical illustration of hump/W-shaped SDFs from two-state volatility mixtures.

Configuration:
  Two future volatility states (sigma_low, sigma_high) with probabilities (p, 1-p).
  Constant market price of risk lambda across both states.
  Under lognormal returns per state, the SDF is:
    m_s(S_T) ~ exp(-lambda * z_s)  where  z_s = (log(S_T/F) + 0.5*sigma_s^2*tau)
                                                  / (sigma_s * sqrt(tau))
  The mixture SDF is: m(z_total) = p * m_1(S_T) + (1-p) * m_2(S_T)
  plotted over a standardised normalised-return grid.

# Custom — Context7 found no library equivalent (paper two-state mixture SDF)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MixtureConfig:
    """Parameters for two-state volatility mixture SDF."""

    p: float = 0.6               # Probability of low-volatility state
    sigma_low: float = 0.12      # Low-volatility state annualised vol
    sigma_high: float = 0.30     # High-volatility state annualised vol
    lambda_mpr: float = 2.5      # Market price of risk (constant across states)
    tau: float = 1.0             # Time to maturity in years
    z_grid_lo: float = -4.0      # Lower bound of normalised return grid
    z_grid_hi: float = 4.0       # Upper bound
    n_points: int = 1000         # Grid points


# ---------------------------------------------------------------------------
# State-specific SDF component
# ---------------------------------------------------------------------------

def state_sdf(
    z_std: np.ndarray,
    sigma_state: float,
    sigma_bar: float,
    lambda_mpr: float,
    tau: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """SDF component under state-specific volatility.

    The normalised log-return variable is:
        z = log(S_T / F) / (sigma_bar * sqrt(tau))

    Under state volatility sigma_s, the SDF is proportional to:
        exp(-lambda * z_state)
    where z_state = (log(S_T/F) + 0.5*sigma_s^2*tau) / (sigma_s*sqrt(tau))
                  = z * sigma_bar / sigma_s + 0.5*(sigma_s - sigma_bar^2/sigma_s)*sqrt(tau)

    The density of z under the physical measure in state s is:
        phi((z - mu_s) / kappa_s)  / kappa_s
    where kappa_s = sigma_s / sigma_bar and mu_s = -0.5*sigma_s*sqrt(tau)/sigma_bar

    # Custom — Context7 found no library equivalent (paper state SDF formula)

    Parameters
    ----------
    z_std : np.ndarray
        Standardised log-return grid (using sigma_bar scale).
    sigma_state : float
        State-specific volatility.
    sigma_bar : float
        Reference volatility scale for standardisation.
    lambda_mpr : float
        Market price of risk.
    tau : float
        Time to maturity.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (sdf_component, density) — both arrays on the z_std grid.
        Fallback returns (ones, uniform) when inputs are degenerate.
    """
    if sigma_bar <= 0 or sigma_state <= 0 or tau <= 0:
        n = len(z_std)
        return np.ones_like(z_std), np.full(n, 1.0 / n if n > 0 else 1.0)

    kappa = sigma_state / sigma_bar  # volatility ratio

    # Convert global z to state-specific standardised return
    z_state = (z_std * sigma_bar + 0.5 * sigma_state**2 * tau) / (sigma_state * np.sqrt(tau))

    # SDF component: exp(-lambda * z_state)
    sdf_component = np.exp(-lambda_mpr * z_state)

    # Physical density weight for state s under global z coordinate
    # z_std = (log(S_T/F)) / (sigma_bar * sqrt(tau))
    # Under state s, log(S_T/F) ~ N(-0.5*sigma_s^2*tau, sigma_s^2*tau)
    # => z_std ~ N(-0.5*sigma_s^2*tau/(sigma_bar*sqrt(tau)), kappa^2)
    mu_z = -0.5 * sigma_state**2 * tau / (sigma_bar * np.sqrt(tau))
    density = norm.pdf(z_std, loc=mu_z, scale=kappa)

    return sdf_component, density


def mixture_sdf(
    z_grid: np.ndarray,
    config: MixtureConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the mixture SDF over z_grid.

    The reference vol scale sigma_bar is set as the mixture standard deviation:
        sigma_bar = sqrt(p * sigma_low^2 + (1-p) * sigma_high^2)

    Mixture SDF:
        m(z) = [p * phi_1(z) * m_1(z) + (1-p) * phi_2(z) * m_2(z)]
               / [p * phi_1(z) + (1-p) * phi_2(z)]

    # Custom — Context7 found no library equivalent (paper mixture SDF)

    Parameters
    ----------
    z_grid : np.ndarray
        Dense normalised log-return grid.
    config : MixtureConfig

    Returns
    -------
    Tuple[mixture_sdf, sdf_state1, sdf_state2]
    """
    p = config.p
    q = 1.0 - p
    sigma_bar = np.sqrt(p * config.sigma_low**2 + q * config.sigma_high**2)

    sdf1, dens1 = state_sdf(
        z_grid, config.sigma_low, sigma_bar, config.lambda_mpr, config.tau
    )
    sdf2, dens2 = state_sdf(
        z_grid, config.sigma_high, sigma_bar, config.lambda_mpr, config.tau
    )

    # Mixture weights: p * phi_1 / (p * phi_1 + (1-p) * phi_2)
    mix_dens = p * dens1 + q * dens2
    mix_dens = np.maximum(mix_dens, 1e-15)  # numerical safety

    mix_sdf_val = (p * dens1 * sdf1 + q * dens2 * sdf2) / mix_dens

    # Normalise to integrate to 1 (approximate)
    dz = z_grid[1] - z_grid[0] if len(z_grid) > 1 else 1.0
    norm_const = np.trapz(mix_dens * mix_sdf_val, z_grid)
    if norm_const > 0:
        mix_sdf_val /= norm_const

    # Normalise state SDFs similarly
    norm1 = np.trapz(dens1 * sdf1, z_grid)
    norm2 = np.trapz(dens2 * sdf2, z_grid)
    sdf1_norm = sdf1 / norm1 if norm1 > 0 else sdf1
    sdf2_norm = sdf2 / norm2 if norm2 > 0 else sdf2

    return mix_sdf_val, sdf1_norm, sdf2_norm


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_mixture_shapes(
    configs: List[MixtureConfig],
    labels: List[str],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 5),
) -> None:
    """Plot SDF mixture shapes for multiple configurations.

    Parameters
    ----------
    configs : list
        List of MixtureConfig instances.
    labels : list
        Label for each configuration.
    save_path : str, optional
        Path to save the figure.
    figsize : tuple
    """
    n_cfgs = len(configs)
    fig, axes = plt.subplots(1, n_cfgs, figsize=figsize, sharey=False)
    if n_cfgs == 1:
        axes = [axes]

    colours = {"mixture": "#1a1aff", "state1": "#cc0000", "state2": "#009900"}

    for ax, cfg, label in zip(axes, configs, labels):
        z = np.linspace(cfg.z_grid_lo, cfg.z_grid_hi, cfg.n_points)
        mix, sdf1, sdf2 = mixture_sdf(z, cfg)

        sigma_bar = np.sqrt(cfg.p * cfg.sigma_low**2 + (1 - cfg.p) * cfg.sigma_high**2)
        mix_label = (
            f"Mixture\n"
            f"p={cfg.p:.2f}, λ={cfg.lambda_mpr:.1f}\n"
            f"σ_L={cfg.sigma_low:.2f}, σ_H={cfg.sigma_high:.2f}"
        )

        ax.plot(z, mix, color=colours["mixture"], lw=2.5, label=mix_label)
        ax.plot(z, sdf1, color=colours["state1"], lw=1.5, ls="--",
                label=f"State 1 (σ={cfg.sigma_low:.2f})")
        ax.plot(z, sdf2, color=colours["state2"], lw=1.5, ls=":",
                label=f"State 2 (σ={cfg.sigma_high:.2f})")

        ax.axvline(0, color="grey", lw=0.8, ls="-")
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xlabel("Normalised log-return z", fontsize=10)
        ax.set_ylabel("SDF m(z)", fontsize=10)
        ax.legend(fontsize=8)
        ax.set_xlim(cfg.z_grid_lo, cfg.z_grid_hi)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Two-State Volatility Mixture SDF — Hump and W-Shape Generation",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved theoretical SDF plot to {save_path}")
    plt.close(fig)


def run_theoretical_experiment(
    save_dir: str = "results",
) -> Dict:
    """Execute the full theoretical hump-generation experiment.

    Produces three configurations:
      1. Baseline: moderate dispersion
      2. Wide dispersion: amplified hump
      3. Long horizon: stronger W-shape

    Parameters
    ----------
    save_dir : str
        Directory for saving plots.

    Returns
    -------
    dict
        Configuration parameters and shape diagnostics.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    # Configuration block (documented parameter choices)
    configs = [
        MixtureConfig(
            p=0.65, sigma_low=0.12, sigma_high=0.28,
            lambda_mpr=2.5, tau=1.0 / 12,
            z_grid_lo=-3.5, z_grid_hi=3.5,
        ),
        MixtureConfig(
            p=0.60, sigma_low=0.10, sigma_high=0.40,
            lambda_mpr=2.5, tau=1.0 / 12,
            z_grid_lo=-3.5, z_grid_hi=3.5,
        ),
        MixtureConfig(
            p=0.60, sigma_low=0.10, sigma_high=0.40,
            lambda_mpr=2.5, tau=12.0 / 12,
            z_grid_lo=-3.5, z_grid_hi=3.5,
        ),
    ]
    labels = [
        "Baseline\n(moderate dispersion, τ=1M)",
        "Wide dispersion\n(σ_H=0.40, τ=1M)",
        "Long horizon\n(σ_H=0.40, τ=12M)",
    ]

    plot_mixture_shapes(
        configs, labels,
        save_path=os.path.join(save_dir, "exp5_theoretical_sdf_mixture.png"),
    )

    # Diagnostic: check non-monotonicity in each case
    diagnostics = []
    for cfg, lbl in zip(configs, labels):
        z = np.linspace(cfg.z_grid_lo, cfg.z_grid_hi, cfg.n_points)
        mix, _, _ = mixture_sdf(z, cfg)

        # Check for non-monotonicity
        diffs = np.diff(mix)
        n_sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))
        is_non_monotone = n_sign_changes > 0
        hump_location = float(z[np.argmax(mix)])
        min_val = float(np.min(mix))
        max_val = float(np.max(mix))

        diagnostics.append({
            "label": lbl,
            "p": cfg.p,
            "sigma_low": cfg.sigma_low,
            "sigma_high": cfg.sigma_high,
            "lambda_mpr": cfg.lambda_mpr,
            "tau_years": cfg.tau,
            "is_non_monotone": is_non_monotone,
            "n_sign_changes": n_sign_changes,
            "hump_location_z": hump_location,
            "sdf_min": min_val,
            "sdf_max": max_val,
            "sigma_bar": float(np.sqrt(cfg.p * cfg.sigma_low**2 + (1-cfg.p)*cfg.sigma_high**2)),
        })

    return {"configs": configs, "labels": labels, "diagnostics": diagnostics}
