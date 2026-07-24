"""
regressions.py — Experiment 4
================================
Rational-expectations consistency of equity premium forecasts.

Implements predictive regressions:
    EPR_t = alpha + beta * EP_hat_t + epsilon_t

with Newey-West HAC standard errors.

# Using statsmodels OLS with HAC — Context7 confirmed
"""

from __future__ import annotations

import math
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)

TARGET_DAYS = [30, 60, 90, 120, 180, 270, 360]
FORECAST_TYPES = ["martin_bound", "cyl_bound", "CVS_EP", "TVS_EP"]


# ---------------------------------------------------------------------------
# Single predictive regression
# ---------------------------------------------------------------------------

def fit_predictive_regression(
    realized: np.ndarray,
    forecast: np.ndarray,
    tau_days: int,
    alpha: float = 0.05,
) -> Dict:
    """Fit EPR_t = alpha + beta * EP_hat_t + eps_t with HAC errors.

    # Using statsmodels OLS + HAC — Context7 confirmed

    Parameters
    ----------
    realized : np.ndarray
        Realised excess returns.
    forecast : np.ndarray
        Predicted equity premium.
    tau_days : int
        Maturity in days (used for HAC lag length).
    alpha : float
        Significance level for confidence intervals.

    Returns
    -------
    dict
        Keys: alpha_hat, beta_hat, alpha_ci, beta_ci, t_alpha, t_beta,
              r2, n_obs, hac_lags.
    """
    mask = ~np.isnan(realized) & ~np.isnan(forecast)
    r = realized[mask]
    f = forecast[mask]

    if len(r) < 5:
        return {
            "alpha_hat": np.nan, "beta_hat": np.nan,
            "alpha_ci": (np.nan, np.nan), "beta_ci": (np.nan, np.nan),
            "t_alpha": np.nan, "t_beta": np.nan,
            "r2": np.nan, "n_obs": int(mask.sum()), "hac_lags": 0,
        }

    maturity_months = tau_days / 30.44
    n_lags = math.ceil(1.5 * maturity_months)

    X = sm.add_constant(f, prepend=True)
    try:
        res = sm.OLS(r, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": n_lags, "use_correction": True},
        )
        alpha_hat = float(res.params[0])
        beta_hat = float(res.params[1])
        t_alpha = float(res.tvalues[0])
        t_beta = float(res.tvalues[1])
        ci = res.conf_int(alpha=alpha)
        alpha_ci = (float(ci[0][0]), float(ci[0][1]))
        beta_ci = (float(ci[1][0]), float(ci[1][1]))
        r2 = float(res.rsquared)
    except Exception as e:
        logger.debug(f"Regression failed: {e}")
        return {
            "alpha_hat": np.nan, "beta_hat": np.nan,
            "alpha_ci": (np.nan, np.nan), "beta_ci": (np.nan, np.nan),
            "t_alpha": np.nan, "t_beta": np.nan,
            "r2": np.nan, "n_obs": int(mask.sum()), "hac_lags": n_lags,
        }

    return {
        "alpha_hat": alpha_hat,
        "beta_hat": beta_hat,
        "alpha_ci": alpha_ci,
        "beta_ci": beta_ci,
        "t_alpha": t_alpha,
        "t_beta": t_beta,
        "r2": r2,
        "n_obs": int(mask.sum()),
        "hac_lags": n_lags,
        "re_consistent_alpha": alpha_ci[0] <= 0 <= alpha_ci[1],
        "re_consistent_beta": beta_ci[0] <= 1 <= beta_ci[1],
        "beta_positive": t_beta > 0,
    }


# ---------------------------------------------------------------------------
# Summarise all predictive regressions
# ---------------------------------------------------------------------------

def summarize_re_results(
    forecast_df: pd.DataFrame,
    target_days: List[int] = None,
    sdf_order: int = 4,
) -> pd.DataFrame:
    """Run predictive regressions for all forecast types and maturities.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Forecast panel with columns:
        date, target_days, realized_epr, martin_bound, cyl_bound,
        EP_forecast (or via sdf_type/order filter), ha_forecast.
    target_days : list
    sdf_order : int
        Polynomial order for SDF EP columns.

    Returns
    -------
    pd.DataFrame
        Regression results by (target_days, forecast_type).
    """
    if target_days is None:
        target_days = TARGET_DAYS

    results = []

    for td in target_days:
        df_td = forecast_df[forecast_df["target_days"] == td].copy()
        if df_td.empty:
            continue

        realized = df_td["realized_epr"].values

        for ftype in ["martin_bound", "cyl_bound"]:
            pred = df_td[ftype].values if ftype in df_td.columns else np.full(len(df_td), np.nan)
            res = fit_predictive_regression(realized, pred, td)
            res["target_days"] = td
            res["forecast_type"] = ftype
            results.append(res)

        # CVS EP
        for sdf_type in ["CVS", "TVS"]:
            sub = df_td[
                (df_td["sdf_type"] == sdf_type) & (df_td["order"] == sdf_order)
            ]
            if sub.empty:
                continue
            # Align with realized returns
            sub_merged = df_td[["date", "realized_epr"]].merge(
                sub[["date", "EP_forecast"]], on="date", how="inner"
            )
            if sub_merged.empty:
                continue
            res = fit_predictive_regression(
                sub_merged["realized_epr"].values,
                sub_merged["EP_forecast"].values,
                td,
            )
            res["target_days"] = td
            res["forecast_type"] = f"{sdf_type}_EP"
            results.append(res)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Build regression summary table
# ---------------------------------------------------------------------------

def make_regression_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Format regression results into a publication-style table.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of summarize_re_results().

    Returns
    -------
    pd.DataFrame
        Formatted table with maturity rows and forecast-type columns.
    """
    if results_df.empty:
        return pd.DataFrame()

    pivot_r2 = results_df.pivot(
        index="target_days", columns="forecast_type", values="r2"
    )
    pivot_beta = results_df.pivot(
        index="target_days", columns="forecast_type", values="beta_hat"
    )
    pivot_t = results_df.pivot(
        index="target_days", columns="forecast_type", values="t_beta"
    )
    pivot_n = results_df.pivot(
        index="target_days", columns="forecast_type", values="n_obs"
    )

    table = pd.concat(
        [pivot_beta, pivot_t, pivot_r2, pivot_n],
        axis=1,
        keys=["beta", "t_beta", "r2", "n_obs"],
    )
    return table
