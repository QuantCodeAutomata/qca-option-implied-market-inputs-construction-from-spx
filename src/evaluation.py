"""
evaluation.py — Experiment 3
================================
Out-of-sample forecast evaluation: Campbell-Thompson R²_OS and Clark-West tests.

# Custom — Context7 found no library equivalent for CT R²_OS and CW tests
# Using statsmodels HAC for Clark-West p-values — Context7 confirmed
"""

from __future__ import annotations

import math
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Campbell-Thompson out-of-sample R²
# ---------------------------------------------------------------------------

def r2_oos(
    realized: np.ndarray,
    forecast: np.ndarray,
    benchmark: np.ndarray,
) -> float:
    """Campbell-Thompson (2008) out-of-sample R².

    R²_OS = 1 - SSE_model / SSE_benchmark
           = 1 - sum(r_t - f_t)^2 / sum(r_t - b_t)^2

    Positive values indicate model beats benchmark in MSPE.

    # Custom — Context7 found no library equivalent (Campbell-Thompson 2008)

    Parameters
    ----------
    realized : np.ndarray
        Realised excess returns.
    forecast : np.ndarray
        Model forecasts.
    benchmark : np.ndarray
        Benchmark (e.g. historical average) forecasts.

    Returns
    -------
    float
        R²_OS value.
    """
    mask = ~np.isnan(realized) & ~np.isnan(forecast) & ~np.isnan(benchmark)
    r = realized[mask]
    f = forecast[mask]
    b = benchmark[mask]

    if len(r) < 3:
        return np.nan

    sse_model = np.sum((r - f)**2)
    sse_bench = np.sum((r - b)**2)

    if sse_bench == 0:
        return np.nan

    return float(1.0 - sse_model / sse_bench)


# ---------------------------------------------------------------------------
# Clark-West significance test
# ---------------------------------------------------------------------------

def clark_west_test(
    realized: np.ndarray,
    forecast_model: np.ndarray,
    forecast_bench: np.ndarray,
    tau_days: int,
) -> Tuple[float, float]:
    """Clark-West (2007) one-sided test for equal MSPE.

    Test statistic:
        f_t = (r_t - b_t)^2 - [(r_t - m_t)^2 - (m_t - b_t)^2]
    Regress f_t on constant, test H0: coeff = 0 vs. H1: coeff > 0.
    Use HAC standard errors with ceil(1.5 * maturity_months) lags.

    # Custom — Context7 found no library equivalent (Clark-West 2007)
    # Using statsmodels HAC — Context7 confirmed

    Parameters
    ----------
    realized : np.ndarray
        Realised returns.
    forecast_model : np.ndarray
        Model forecasts.
    forecast_bench : np.ndarray
        Benchmark forecasts.
    tau_days : int
        Maturity in calendar days for HAC lag selection.

    Returns
    -------
    Tuple[test_stat, p_value]
    """
    mask = ~np.isnan(realized) & ~np.isnan(forecast_model) & ~np.isnan(forecast_bench)
    r = realized[mask]
    m = forecast_model[mask]
    b = forecast_bench[mask]

    if len(r) < 10:
        return np.nan, np.nan

    # CW adjustment series
    f_t = (r - b)**2 - ((r - m)**2 - (m - b)**2)

    maturity_months = tau_days / 30.44
    n_lags = math.ceil(1.5 * maturity_months)

    try:
        X = sm.add_constant(np.ones(len(f_t)))
        res = sm.OLS(f_t, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": n_lags, "use_correction": True},
        )
        stat = float(res.tvalues[0])
        # One-sided p-value
        from scipy.stats import norm
        p_val = float(norm.sf(stat))
        return stat, p_val
    except Exception as e:
        logger.debug(f"CW test failed: {e}")
        return np.nan, np.nan


# ---------------------------------------------------------------------------
# Evaluate forecast panel
# ---------------------------------------------------------------------------

def evaluate_forecasts(
    forecast_df: pd.DataFrame,
    target_days: List[int] = None,
    orders: List[int] = None,
    sdf_types: List[str] = None,
    subperiods: Optional[Dict[str, Tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Compute R²_OS and Clark-West statistics across all combinations.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Forecast panel from recursive_forecast.recursive_forecast().
    target_days : list
    orders : list
    sdf_types : list
    subperiods : dict, optional
        Keys: period label, values: (start_date, end_date).

    Returns
    -------
    pd.DataFrame
        Evaluation metrics by (period, target_days, order, sdf_type, benchmark).
    """
    if target_days is None:
        from src.market_inputs import TARGET_MATURITIES_DAYS
        target_days = TARGET_MATURITIES_DAYS
    if orders is None:
        orders = [2, 3, 4, 5, 6]
    if sdf_types is None:
        sdf_types = ["CVS", "TVS"]
    if subperiods is None:
        subperiods = {
            "Full": (None, None),
            "First Half": (None, "2015-12-18"),
            "Second Half": ("2015-12-18", None),
        }

    results = []

    for period_name, (start, end) in subperiods.items():
        df_sub = forecast_df.copy()
        if start:
            df_sub = df_sub[df_sub["date"] >= pd.Timestamp(start)]
        if end:
            df_sub = df_sub[df_sub["date"] < pd.Timestamp(end)]

        if df_sub.empty:
            continue

        for td in target_days:
            df_td = df_sub[df_sub["target_days"] == td]
            if df_td.empty:
                continue

            for sdf_type in sdf_types:
                df_type = df_td[df_td["sdf_type"] == sdf_type]
                if df_type.empty:
                    continue

                for order in orders:
                    df_order = df_type[df_type["order"] == order]
                    if df_order.empty:
                        continue

                    realized = df_order["realized_epr"].values
                    ep_forecast = df_order["EP_forecast"].values
                    ha = df_order["ha_forecast"].values
                    martin = df_order["martin_bound"].values
                    cyl = df_order["cyl_bound"].values

                    for bench_name, bench_vals in [
                        ("HA", ha), ("Martin", martin), ("CYL", cyl)
                    ]:
                        r2 = r2_oos(realized, ep_forecast, bench_vals)
                        cw_stat, cw_p = clark_west_test(
                            realized, ep_forecast, bench_vals, td
                        )
                        results.append({
                            "period": period_name,
                            "target_days": td,
                            "order": order,
                            "sdf_type": sdf_type,
                            "benchmark": bench_name,
                            "r2_oos": r2,
                            "cw_stat": cw_stat,
                            "cw_pvalue": cw_p,
                            "n_obs": int(np.sum(
                                ~np.isnan(realized) & ~np.isnan(ep_forecast) & ~np.isnan(bench_vals)
                            )),
                        })

    return pd.DataFrame(results)


def pooled_r2_oos(
    forecast_df: pd.DataFrame,
    sdf_type: str = "TVS",
    order: int = 4,
) -> Dict:
    """Compute pooled R²_OS across all maturities.

    Follows variance-normalization convention: pool standardised errors.

    Parameters
    ----------
    forecast_df : pd.DataFrame
    sdf_type : str
    order : int

    Returns
    -------
    dict
        Pooled results vs. each benchmark.
    """
    df_sub = forecast_df[
        (forecast_df["sdf_type"] == sdf_type) & (forecast_df["order"] == order)
    ].copy()

    if df_sub.empty:
        return {}

    results = {}
    for bench in ["ha_forecast", "martin_bound", "cyl_bound"]:
        # Standardise by maturity variance
        err_model_all = []
        err_bench_all = []

        for td in df_sub["target_days"].unique():
            df_td = df_sub[df_sub["target_days"] == td]
            r = df_td["realized_epr"].values
            f = df_td["EP_forecast"].values
            b = df_td[bench].values
            mask = ~np.isnan(r) & ~np.isnan(f) & ~np.isnan(b)
            if mask.sum() < 3:
                continue
            var_r = np.var(r[mask])
            if var_r <= 0:
                continue
            err_model_all.extend(((r[mask] - f[mask])**2 / var_r).tolist())
            err_bench_all.extend(((r[mask] - b[mask])**2 / var_r).tolist())

        if not err_model_all:
            results[bench] = np.nan
            continue

        sse_m = np.sum(err_model_all)
        sse_b = np.sum(err_bench_all)
        results[bench] = float(1.0 - sse_m / sse_b) if sse_b > 0 else np.nan

    return results
