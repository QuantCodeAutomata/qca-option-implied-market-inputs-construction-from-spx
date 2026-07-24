"""
run_exp1.py — Experiment 1
===========================
Construct option-implied state-variable dataset from SPX options.

Outputs:
  results/exp1_panel.csv         — full target-maturity panel
  results/exp1_sigma_bar.csv     — constant-vol scale sigma_bar_star
  results/exp1_filter_log.csv    — data quality filter log
  results/exp1_summary_stats.csv — summary statistics
  results/exp1_plots/            — diagnostic plots
"""

import os
import sys
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate_synthetic import generate_synthetic_spx_options
from src.market_inputs import (
    filter_options,
    build_full_panel,
    TARGET_MATURITIES_DAYS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

START_DATE = "1996-01-01"
END_DATE = "2023-02-28"
# Use a shorter window for speed in demo mode
DEMO_START = "2009-12-01"
DEMO_END = "2012-06-30"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "exp1_plots")


def run_exp1(demo: bool = True) -> dict:
    """Execute Experiment 1: market inputs construction.

    Parameters
    ----------
    demo : bool
        If True, use a shorter time window for faster demonstration.

    Returns
    -------
    dict
        Keys: panel, sigma_bar_df, filter_log_df.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    start = DEMO_START if demo else START_DATE
    end = DEMO_END if demo else END_DATE

    logger.info(f"Exp 1 — Generating synthetic SPX options [{start} → {end}]")
    df_raw = generate_synthetic_spx_options(
        start_date=start,
        end_date=end,
        seed=42,
    )
    logger.info(f"Raw records: {len(df_raw):,}")

    filter_log: list = []

    logger.info("Building full option-implied state-variable panel...")
    panel, sigma_bar_df, filter_log_df = build_full_panel(
        df_raw,
        target_days=TARGET_MATURITIES_DAYS,
        cutoff_date="2009-12-18",
        filter_log=filter_log,
    )

    if panel.empty:
        logger.error("Panel construction returned empty DataFrame.")
        return {"panel": panel, "sigma_bar_df": sigma_bar_df, "filter_log_df": filter_log_df}

    logger.info(f"Panel shape: {panel.shape}")

    # -----------------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------------
    panel.to_csv(os.path.join(RESULTS_DIR, "exp1_panel.csv"), index=False)
    sigma_bar_df.to_csv(os.path.join(RESULTS_DIR, "exp1_sigma_bar.csv"), index=False)

    if not filter_log_df.empty:
        filter_log_df.to_csv(os.path.join(RESULTS_DIR, "exp1_filter_log.csv"), index=False)

    # -----------------------------------------------------------------------
    # Summary statistics
    # -----------------------------------------------------------------------
    numeric_cols = ["D_tilde", "r_tilde", "q_tilde", "F_tilde", "V_tilde", "sqrt_V"]
    existing_cols = [c for c in numeric_cols if c in panel.columns]
    summary = panel.groupby("target_days")[existing_cols].agg(
        ["mean", "std", "min", "max", "count"]
    )
    summary.to_csv(os.path.join(RESULTS_DIR, "exp1_summary_stats.csv"))
    logger.info(f"\nSummary statistics:\n{summary}")

    # Sigma bar star
    if not sigma_bar_df.empty:
        logger.info(f"\nsigma_bar_star:\n{sigma_bar_df.to_string()}")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_state_variables(panel, PLOTS_DIR)
    _plot_variance_swap_rates(panel, PLOTS_DIR)

    logger.info(f"Exp 1 complete. Outputs in {RESULTS_DIR}")
    return {"panel": panel, "sigma_bar_df": sigma_bar_df, "filter_log_df": filter_log_df}


def _plot_state_variables(panel: pd.DataFrame, plots_dir: str) -> None:
    """Plot implied state variables over time by maturity."""
    if panel.empty:
        return

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    axes = axes.flatten()

    plot_vars = [
        ("D_tilde", "Implied Discount Bond D_{t,T}"),
        ("r_tilde", "Implied Rate r_{t,T}"),
        ("q_tilde", "Implied Dividend Yield q_{t,T}"),
        ("F_tilde", "Implied Forward F_{t,T}"),
        ("V_tilde", "Variance Swap Rate V_{t,T}"),
        ("sqrt_V",  "Vol Scale sqrt(V_{t,T})"),
    ]

    colours = plt.cm.tab10(np.linspace(0, 0.9, len(TARGET_MATURITIES_DAYS)))

    for ax, (col, title) in zip(axes, plot_vars):
        if col not in panel.columns:
            ax.set_visible(False)
            continue
        for i, td in enumerate(TARGET_MATURITIES_DAYS):
            sub = panel[panel["target_days"] == td].sort_values("trade_date")
            if sub.empty:
                continue
            ax.plot(
                sub["trade_date"], sub[col],
                color=colours[i], lw=1.2, label=f"{td}d",
                alpha=0.85,
            )
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, ncol=4)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("")

    fig.suptitle("Exp 1 — Option-Implied State Variables", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(plots_dir, "exp1_state_variables.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def _plot_variance_swap_rates(panel: pd.DataFrame, plots_dir: str) -> None:
    """Plot term structure of variance swap rates on a few representative dates."""
    if "V_tilde" not in panel.columns or panel.empty:
        return

    dates = sorted(panel["trade_date"].unique())
    n_dates = min(6, len(dates))
    sample_dates = dates[::max(1, len(dates) // n_dates)][:n_dates]

    fig, ax = plt.subplots(figsize=(9, 5))
    colours = plt.cm.Blues(np.linspace(0.4, 0.9, n_dates))

    for date, col in zip(sample_dates, colours):
        sub = panel[panel["trade_date"] == date].sort_values("target_days")
        if sub.empty:
            continue
        ax.plot(
            sub["target_days"], sub["V_tilde"],
            "o-", color=col, lw=1.5, markersize=4,
            label=str(date.date()) if hasattr(date, "date") else str(date),
        )

    ax.set_xlabel("Target maturity (calendar days)", fontsize=11)
    ax.set_ylabel("Variance swap rate V_{t,T}", fontsize=11)
    ax.set_title("Exp 1 — Term Structure of Variance Swap Rates", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(plots_dir, "exp1_variance_swap_term_structure.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


if __name__ == "__main__":
    result = run_exp1(demo=True)
    print("\nPanel head:")
    if not result["panel"].empty:
        print(result["panel"].head(10).to_string())
    print("\nSigma bar star:")
    if not result["sigma_bar_df"].empty:
        print(result["sigma_bar_df"].to_string())
