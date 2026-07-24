"""
run_exp4.py — Experiment 4
============================
Rational-expectations consistency of equity premium forecasts.

Outputs:
  results/exp4_re_regressions.csv    — full regression results
  results/exp4_regression_table.csv  — formatted table
  results/exp4_plots/                — regression scatter plots
"""

import os
import sys
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exp.run_exp3 import run_exp3
from src.regressions import summarize_re_results, make_regression_table, fit_predictive_regression
from src.market_inputs import TARGET_MATURITIES_DAYS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "exp4_plots")


def run_exp4(forecast_df: pd.DataFrame = None, demo: bool = True) -> dict:
    """Execute Experiment 4: rational-expectations regressions.

    Parameters
    ----------
    forecast_df : pd.DataFrame, optional
        Pre-built forecast panel. If None, runs exp_3.
    demo : bool

    Returns
    -------
    dict
        Keys: regression_results, regression_table.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    if forecast_df is None:
        logger.info("Running Exp 3 first...")
        exp3_result = run_exp3(demo=demo)
        forecast_df = exp3_result.get("forecast_df", pd.DataFrame())

    if forecast_df.empty:
        logger.error("Empty forecast panel.")
        return {}

    logger.info(f"Running predictive regressions on {len(forecast_df)} forecast rows...")

    # Use order 4 for SDF EP
    regression_results = summarize_re_results(
        forecast_df,
        target_days=TARGET_MATURITIES_DAYS,
        sdf_order=4,
    )

    if not regression_results.empty:
        regression_results.to_csv(
            os.path.join(RESULTS_DIR, "exp4_re_regressions.csv"), index=False
        )
        logger.info(f"\nRegression results:\n{regression_results.to_string()}")

    # Formatted table
    table = make_regression_table(regression_results) if not regression_results.empty else pd.DataFrame()
    if not table.empty:
        table.to_csv(os.path.join(RESULTS_DIR, "exp4_regression_table.csv"))
        logger.info(f"\nRegression table (beta):\n{table}")

    # Plots
    _plot_regression_r2(regression_results, PLOTS_DIR)
    _plot_scatter_forecast_vs_realized(forecast_df, PLOTS_DIR)

    logger.info(f"Exp 4 complete. Outputs in {RESULTS_DIR}")
    return {"regression_results": regression_results, "regression_table": table}


def _plot_regression_r2(results_df: pd.DataFrame, plots_dir: str) -> None:
    """Plot regression R² by maturity and forecast type."""
    if results_df.empty or "r2" not in results_df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colours = {
        "martin_bound": "#009900",
        "cyl_bound": "#ff8800",
        "CVS_EP": "#1a1aff",
        "TVS_EP": "#e60000",
    }
    markers = {
        "martin_bound": "s",
        "cyl_bound": "^",
        "CVS_EP": "o",
        "TVS_EP": "D",
    }
    labels = {
        "martin_bound": "Martin Bound",
        "cyl_bound": "CYL Bound",
        "CVS_EP": "CVS EP (Order 4)",
        "TVS_EP": "TVS EP (Order 4)",
    }

    for ftype in ["martin_bound", "cyl_bound", "CVS_EP", "TVS_EP"]:
        sub = results_df[results_df["forecast_type"] == ftype].sort_values("target_days")
        if sub.empty:
            continue
        ax.plot(
            sub["target_days"], sub["r2"] * 100,
            color=colours.get(ftype, "grey"),
            marker=markers.get(ftype, "o"),
            ls="-", lw=1.8, markersize=6,
            label=labels.get(ftype, ftype),
        )

    ax.set_title("Exp 4 — Predictive Regression R² by Maturity", fontsize=12, fontweight="bold")
    ax.set_xlabel("Target maturity (days)", fontsize=10)
    ax.set_ylabel("R² (%)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(TARGET_MATURITIES_DAYS)

    plt.tight_layout()
    path = os.path.join(plots_dir, "exp4_regression_r2.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def _plot_scatter_forecast_vs_realized(forecast_df: pd.DataFrame, plots_dir: str) -> None:
    """Scatter plot: forecast vs realized for each maturity and type."""
    td = 180
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, sdf_type in zip(axes, ["CVS", "TVS"]):
        sub = forecast_df[
            (forecast_df["target_days"] == td)
            & (forecast_df["sdf_type"] == sdf_type)
            & (forecast_df["order"] == 4)
        ]
        if sub.empty:
            ax.set_visible(False)
            continue
        r = sub["realized_epr"].values * 100
        f = sub["EP_forecast"].values * 100
        mask = ~np.isnan(r) & ~np.isnan(f)
        if mask.sum() < 3:
            ax.set_visible(False)
            continue
        ax.scatter(f[mask], r[mask], alpha=0.5, s=20, color="#1a1aff")
        # Regression line
        p = np.polyfit(f[mask], r[mask], 1)
        x_line = np.linspace(f[mask].min(), f[mask].max(), 100)
        ax.plot(x_line, np.polyval(p, x_line), "r-", lw=1.5,
                label=f"β={p[0]:.2f}, α={p[1]:.2f}")
        ax.axline((0, 0), slope=1, color="grey", lw=0.8, ls="--", label="45° line")
        ax.set_title(f"{sdf_type} EP (τ={td}d) vs Realized", fontsize=10)
        ax.set_xlabel("Forecast EP (%)", fontsize=9)
        ax.set_ylabel("Realized EPR (%)", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 4 — Forecast vs Realized Equity Premium Scatter", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(plots_dir, f"exp4_scatter_{td}d.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


if __name__ == "__main__":
    result = run_exp4(demo=True)
    if "regression_results" in result and not result["regression_results"].empty:
        print("\nRegression results summary:")
        print(result["regression_results"][
            ["target_days", "forecast_type", "alpha_hat", "beta_hat", "r2", "n_obs"]
        ].to_string(index=False))
