"""
run_exp2.py — Experiment 2
============================
Cross-sectional estimation of option-implied stochastic discount factors.

Outputs:
  results/exp2_sdf_estimates.csv     — coefficient table
  results/exp2_shape_plots/          — SDF shape plots
  results/exp2_diagnostics.csv       — HJ-distance and convergence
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

from exp.run_exp1 import run_exp1
from src.sdf_estimation import (
    estimate_sdf_full,
    compute_shape_bands,
    piecewise_poly_f,
    raw_sdf,
    Z_DENSE,
    POLY_ORDERS,
)
from src.market_inputs import TARGET_MATURITIES_DAYS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SHAPE_PLOTS_DIR = os.path.join(RESULTS_DIR, "exp2_shape_plots")


def run_exp2(panel: pd.DataFrame = None, demo: bool = True) -> dict:
    """Execute Experiment 2: SDF shape estimation.

    Parameters
    ----------
    panel : pd.DataFrame, optional
        Pre-built target-maturity panel. If None, runs exp_1.
    demo : bool
        Use demo data.

    Returns
    -------
    dict
        Keys: cvs_estimates, tvs_estimates, shape_data.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(SHAPE_PLOTS_DIR, exist_ok=True)

    if panel is None:
        logger.info("Running Exp 1 first to get panel...")
        exp1_result = run_exp1(demo=demo)
        panel = exp1_result["panel"]

    if panel.empty:
        logger.error("Empty panel — cannot run Exp 2.")
        return {}

    logger.info(f"Panel: {len(panel)} rows, {panel['trade_date'].nunique()} dates")

    # Estimate for both CVS and TVS, orders 2-6
    all_estimates = []
    for sdf_type in ["CVS", "TVS"]:
        logger.info(f"Estimating {sdf_type} SDFs...")
        try:
            est_df = estimate_sdf_full(
                panel,
                surface_data={},
                sdf_type=sdf_type,
                orders=POLY_ORDERS,
                target_days=TARGET_MATURITIES_DAYS,
            )
            all_estimates.append(est_df)
            logger.info(f"  {sdf_type}: {len(est_df)} estimates")
        except Exception as e:
            logger.error(f"  {sdf_type} estimation failed: {e}")

    if not all_estimates:
        logger.error("No estimates produced.")
        return {}

    estimates_df = pd.concat(all_estimates, ignore_index=True)

    # Expand coefficient arrays into columns
    coeff_rows = []
    for _, row in estimates_df.iterrows():
        rec = {
            "target_days": row["target_days"],
            "order": row["order"],
            "sdf_type": row["sdf_type"],
            "obj_value": row["obj_value"],
            "success": row["success"],
            "n_obs": row.get("n_obs", np.nan),
        }
        coeffs = row.get("coeffs", np.array([]))
        if hasattr(coeffs, "__len__"):
            for i, c in enumerate(coeffs):
                rec[f"a_{i}"] = c
        coeff_rows.append(rec)

    coeff_df = pd.DataFrame(coeff_rows)
    coeff_df.to_csv(os.path.join(RESULTS_DIR, "exp2_sdf_estimates.csv"), index=False)

    # Diagnostics
    diag = coeff_df[["target_days", "order", "sdf_type", "obj_value", "success", "n_obs"]]
    diag.to_csv(os.path.join(RESULTS_DIR, "exp2_diagnostics.csv"), index=False)
    logger.info(f"\nDiagnostics:\n{diag.to_string()}")

    # Shape plots
    shape_data = _plot_sdf_shapes(estimates_df, SHAPE_PLOTS_DIR)

    # Preferred specification: order 4
    pref = coeff_df[coeff_df["order"] == 4]
    logger.info(f"\nOrder-4 estimates:\n{pref.to_string()}")

    logger.info(f"Exp 2 complete. Outputs in {RESULTS_DIR}")
    return {
        "estimates_df": estimates_df,
        "coeff_df": coeff_df,
        "shape_data": shape_data,
    }


def _plot_sdf_shapes(estimates_df: pd.DataFrame, plots_dir: str) -> dict:
    """Plot SDF shapes across maturities and orders."""
    shape_data = {}
    z_grid = Z_DENSE

    colours_order = {2: "#1a1aff", 3: "#e60000", 4: "#009900",
                     5: "#ff8800", 6: "#660099"}

    for sdf_type in ["CVS", "TVS"]:
        df_type = estimates_df[estimates_df["sdf_type"] == sdf_type]
        if df_type.empty:
            continue

        target_days_avail = sorted(df_type["target_days"].unique())
        n_mats = len(target_days_avail)
        if n_mats == 0:
            continue

        n_cols = min(4, n_mats)
        n_rows = (n_mats + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
        if n_mats == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        for idx, td in enumerate(target_days_avail):
            ax = axes[idx // n_cols, idx % n_cols]
            df_td = df_type[df_type["target_days"] == td]

            for _, row in df_td.iterrows():
                order = int(row["order"])
                coeffs = np.array([row[f"a_{i}"] for i in range(order + 1)
                                   if f"a_{i}" in row and not pd.isna(row[f"a_{i}"])])
                if len(coeffs) == 0:
                    continue

                sdf_vals = raw_sdf(z_grid, coeffs)
                sdf_vals = np.clip(sdf_vals, 0, 10)
                col = colours_order.get(order, "grey")
                ax.plot(z_grid, sdf_vals, color=col, lw=1.5,
                        label=f"Order {order}", alpha=0.85)
                shape_data[(sdf_type, td, order)] = (z_grid.copy(), sdf_vals.copy())

            ax.set_title(f"{sdf_type} τ={td}d", fontsize=9)
            ax.set_xlabel("z", fontsize=8)
            ax.set_ylabel("n(z) = exp(f(z))", fontsize=8)
            ax.legend(fontsize=6, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(bottom=0)

        # Hide unused subplots
        for idx in range(n_mats, n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)

        fig.suptitle(f"Exp 2 — SDF Shapes ({sdf_type})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(plots_dir, f"exp2_sdf_shapes_{sdf_type}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {path}")

    return shape_data


if __name__ == "__main__":
    result = run_exp2(demo=True)
    if "coeff_df" in result:
        print("\nCoefficient table (order 4):")
        pref = result["coeff_df"][result["coeff_df"]["order"] == 4]
        print(pref.to_string(index=False))
