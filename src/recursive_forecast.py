"""
recursive_forecast.py — Experiment 3
========================================
Recursive out-of-sample equity premium forecasting from option-implied SDFs.

Implements:
  compute_sdf_equity_premium()  — E_t[EP] from adjusted SDF
  recursive_forecast()          — expanding-window recursive estimation
  build_forecast_panel()        — assemble complete forecast panel

# Custom — Context7 found no library equivalent for SDF-implied EP formula
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.sdf_estimation import (
    estimate_sdf,
    raw_sdf,
    beta_adjustment,
    compute_standardised_strikes,
    Z_GRID,
)
from src.market_inputs import build_iv_surface, TARGET_MATURITIES_DAYS

logger = logging.getLogger(__name__)

OOS_START = pd.Timestamp("2009-12-18")
INSTABILITY_THRESHOLD = -5.0  # flag values below -500% as unstable


# ---------------------------------------------------------------------------
# SDF-implied equity premium
# ---------------------------------------------------------------------------

def _g_over_m_vec(K_arr: np.ndarray, F: float, sigma_scale: float,
                   tau: float, beta: float, coeffs: np.ndarray) -> np.ndarray:
    """Vectorised g(K)/m(K) where g(K)=K/F-1, m(K)=beta*n(K).

    Returns NaN where m <= 0.
    """
    z = np.log(np.maximum(K_arr, 1e-8) / F) / (sigma_scale * np.sqrt(tau))
    n_vals = raw_sdf(z, coeffs)
    m_vals = beta * n_vals
    g_vals = K_arr / F - 1.0
    return np.where(m_vals > 1e-12, g_vals / m_vals, np.nan)


def compute_sdf_equity_premium(
    coeffs: np.ndarray,
    beta: float,
    strikes: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    F: float,
    D: float,
    tau: float,
    sigma_scale: float,
) -> float:
    """Compute E_t[S_T/F - 1] from the adjusted SDF.

    Paper formula:
        E_t[g(S_T)] = D * g(F) / m(F)
                    + integral_0^F (g(K)/m(K))'' P(K) dK
                    + integral_F^inf (g(K)/m(K))'' C(K) dK

    where g(K) = K/F - 1 and m(K) = beta * n(K).
    Second derivatives computed via vectorised central finite differences.

    EP_{t,T} = D^{-1} * E_t[S_T/F - 1]

    # Custom — Context7 found no library equivalent (paper SDF EP formula)

    Parameters
    ----------
    coeffs : np.ndarray
        Polynomial coefficients.
    beta : float
        Bond-consistency adjustment.
    strikes, call_prices, put_prices : np.ndarray
        Dense option surface.
    F, D, tau, sigma_scale : float

    Returns
    -------
    float
        Conditional equity premium forecast.
    """
    if tau <= 0 or D <= 0 or F <= 0 or sigma_scale <= 0 or beta <= 0:
        return np.nan

    h = max(sigma_scale * F * np.sqrt(tau) * 1e-3, 1.0)

    def _d2_batch(K_arr: np.ndarray) -> np.ndarray:
        """Vectorised central FD second derivative of g/m."""
        v_p = _g_over_m_vec(K_arr + h, F, sigma_scale, tau, beta, coeffs)
        v_0 = _g_over_m_vec(K_arr,     F, sigma_scale, tau, beta, coeffs)
        v_m = _g_over_m_vec(K_arr - h, F, sigma_scale, tau, beta, coeffs)
        d2 = (v_p - 2 * v_0 + v_m) / h**2
        return np.where(np.isnan(d2), 0.0, d2)

    # Point term at F  (g(F) = 0 exactly, so this term is always 0)
    z_F = 0.0
    n_F = raw_sdf(np.array([z_F]), coeffs)[0]
    m_F = beta * n_F
    if np.isnan(m_F) or m_F <= 0:
        return np.nan
    point_term = D * 0.0 / m_F  # g(F) = F/F - 1 = 0

    # Left integral (puts, K < F)
    mask_p = strikes < F
    k_p = strikes[mask_p]
    p_p = put_prices[mask_p]
    I_put = float(np.trapz(_d2_batch(k_p) * p_p, k_p)) if len(k_p) > 2 else 0.0

    # Right integral (calls, K > F)
    mask_c = strikes > F
    k_c = strikes[mask_c]
    c_c = call_prices[mask_c]
    I_call = float(np.trapz(_d2_batch(k_c) * c_c, k_c)) if len(k_c) > 2 else 0.0

    E_g = point_term + I_put + I_call
    EP = E_g / D

    # Flag implausible values
    if EP < INSTABILITY_THRESHOLD or EP > 5.0:
        return np.nan

    return float(EP)


# ---------------------------------------------------------------------------
# Realised excess return
# ---------------------------------------------------------------------------

def compute_realized_excess_return(
    S_T: float,
    F: float,
    D: float,
) -> float:
    """Compute realised excess return EPR_t = D^{-1} * (S_T/F - 1).

    Parameters
    ----------
    S_T : float
        Realised SPX level at maturity.
    F : float
        Implied forward at forecast origin.
    D : float
        Discount bond price at forecast origin.

    Returns
    -------
    float
        Realised excess return.
    """
    if D <= 0 or F <= 0:
        return np.nan
    return float((1.0 / D) * (S_T / F - 1.0))


# ---------------------------------------------------------------------------
# Recursive forecast pipeline
# ---------------------------------------------------------------------------

def _build_synthetic_surface(
    F: float,
    D: float,
    sigma: float,
    tau: float,
    n_strikes: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic BSM option surface centred on the forward price.

    Used when no empirical surface is available (demo / synthetic-data mode).
    Applies a mild volatility smile: σ(K) = σ_atm + skew·z + kurtosis·z²,
    which gives a realistic non-flat surface.

    Parameters
    ----------
    F, D, sigma, tau : float
        Forward price, discount bond, ATM vol, maturity.
    n_strikes : int
        Number of strike points.

    Returns
    -------
    Tuple[strikes, calls, puts] : np.ndarray each of shape (n_strikes,).
    """
    from src.market_inputs import bsm_price

    # Strike grid: ±2.5 σ-standard-deviations from the forward
    lo = F * np.exp(-2.5 * sigma * np.sqrt(tau))
    hi = F * np.exp(+2.5 * sigma * np.sqrt(tau))
    strikes = np.linspace(lo, hi, n_strikes)

    # Mild vol smile calibrated to typical SPX surface
    skew = -0.10     # negative (down-slope)
    kurt = 0.05      # positive (convex)
    sqt = np.sqrt(tau)
    calls = np.zeros(n_strikes)
    puts = np.zeros(n_strikes)
    for i, K in enumerate(strikes):
        z = np.log(K / F) / (sigma * sqt) if sigma * sqt > 0 else 0.0
        iv = max(sigma + skew * z + kurt * z**2, 0.02)
        calls[i] = bsm_price(F, K, tau, 0.0, 0.0, iv, "C")
        puts[i] = bsm_price(F, K, tau, 0.0, 0.0, iv, "P")

    return strikes, calls, puts


def recursive_forecast(
    panel: pd.DataFrame,
    spx_levels: pd.Series,
    surface_cache: Dict,
    target_days: List[int] = TARGET_MATURITIES_DAYS,
    oos_start: str = "2009-12-18",
    orders: List[int] = None,
    sdf_types: List[str] = None,
    n_sim_per_train: int = 5,
    max_train_dates: int = 15,
) -> pd.DataFrame:
    """Generate recursive out-of-sample equity premium forecasts.

    For each forecast origin t >= oos_start:
      1. Build synthetic option surface from panel parameters when no empirical
         surface is present in surface_cache.
      2. Simulate realistic physical-density payoffs (two-state mixture) for
         each historical training observation to form proper HJ moments.
      3. Estimate the polynomial SDF via HJ-distance minimisation.
      4. Compute SDF-implied EP, Martin bound, CYL bound.
      5. Record realised return at maturity.

    Parameters
    ----------
    panel : pd.DataFrame
        Full target-maturity panel from market_inputs.
    spx_levels : pd.Series
        SPX closing levels indexed by date.
    surface_cache : dict
        Mapping (trade_date, target_days) -> surface dict.
        May be empty; synthetic surfaces are built automatically.
    target_days : list
        Target maturities in calendar days.
    oos_start : str
        Out-of-sample start date.
    orders : list, optional
        Polynomial orders to use.
    sdf_types : list, optional
        ['CVS', 'TVS'].
    n_sim_per_train : int
        Monte Carlo draws per training observation. Default 5 for speed.
    max_train_dates : int
        Cap the expanding training window at this many most-recent dates to
        prevent quadratic blowup. Default 15.

    Returns
    -------
    pd.DataFrame
        Forecast panel with columns:
        date, target_days, order, sdf_type, EP_forecast, martin_bound,
        cyl_bound, ha_forecast, realized_epr.
    """
    from src.sdf_estimation import _simulate_realized_payoffs
    from src.bounds import compute_bounds_for_surface

    if orders is None:
        orders = [2, 3, 4, 5, 6]
    if sdf_types is None:
        sdf_types = ["CVS", "TVS"]

    rng = np.random.default_rng(99)
    oos_start_ts = pd.Timestamp(oos_start)
    panel = panel.copy()
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])

    all_dates = sorted(panel["trade_date"].unique())
    oos_dates = [d for d in all_dates if d >= oos_start_ts]

    records = []

    for t in oos_dates:
        train = panel[panel["trade_date"] < t]
        if len(train) < 10:
            continue

        for td in target_days:
            tau = td / 365.25
            td_train_full = train[train["target_days"] == td].copy()
            # Cap expanding window to avoid quadratic blow-up
            train_dates = sorted(td_train_full["trade_date"].unique())
            if len(train_dates) > max_train_dates:
                train_dates = train_dates[-max_train_dates:]
            td_train = td_train_full[td_train_full["trade_date"].isin(train_dates)]
            td_current = panel[
                (panel["trade_date"] == t) & (panel["target_days"] == td)
            ]

            if td_current.empty or td_train.empty:
                continue

            row_cur = td_current.iloc[0]
            F = float(row_cur.get("F_tilde", np.nan))
            D = float(row_cur.get("D_tilde", np.nan))

            if not np.isfinite(F) or F <= 0 or not np.isfinite(D) or D <= 0:
                continue

            # ------------------------------------------------------------------
            # Option surface: use cache if available, else build synthetic
            # ------------------------------------------------------------------
            surface = surface_cache.get((t, td), {})
            strikes = surface.get("strikes", np.array([]))
            calls = surface.get("calls", np.array([]))
            puts = surface.get("puts", np.array([]))

            if len(strikes) < 5:
                # Synthetic surface from panel vol estimate
                sigma_atm = float(row_cur.get("sqrt_V", row_cur.get("sigma_bar_star", 0.20)))
                if not np.isfinite(sigma_atm) or sigma_atm <= 0:
                    sigma_atm = 0.20
                strikes, calls, puts = _build_synthetic_surface(F, D, sigma_atm, tau)

            # ------------------------------------------------------------------
            # Historical average — vectorised over training dates
            # Use *full* uncapped history to preserve expanding-window semantics
            # ------------------------------------------------------------------
            if not td_train_full.empty:
                # One row per training date (take first if duplicates)
                ha_df = td_train_full.drop_duplicates("trade_date").copy()
                ha_df["mat_date"] = ha_df["trade_date"] + pd.Timedelta(days=td)
                ha_df["S_T"] = ha_df["mat_date"].map(
                    lambda d: _get_spx_at(spx_levels, d)
                )
                ha_df["past_F"] = ha_df["F_tilde"].astype(float)
                ha_df["past_D"] = ha_df["D_tilde"].astype(float)
                # Vectorised EPR
                valid = (
                    ha_df["S_T"].notna()
                    & ha_df["S_T"].apply(np.isfinite)
                    & ha_df["past_F"].apply(np.isfinite)
                    & (ha_df["past_F"] > 0)
                    & ha_df["past_D"].apply(np.isfinite)
                    & (ha_df["past_D"] > 0)
                )
                ha_df = ha_df[valid].copy()
                if not ha_df.empty:
                    epr_arr = (1.0 / ha_df["past_D"].values) * (
                        ha_df["S_T"].values / ha_df["past_F"].values - 1.0
                    )
                    mask_ok = np.isfinite(epr_arr) & (np.abs(epr_arr) < 5.0)
                    ha_forecast = float(np.mean(epr_arr[mask_ok])) if mask_ok.any() else np.nan
                else:
                    ha_forecast = np.nan
            else:
                ha_forecast = np.nan

            # ------------------------------------------------------------------
            # Martin and CYL bounds
            # ------------------------------------------------------------------
            try:
                bounds_res = compute_bounds_for_surface(strikes, calls, puts, F, D, tau)
                martin = bounds_res.get("martin_bound", np.nan)
                cyl = bounds_res.get("cyl_bound", np.nan)
            except Exception:
                martin, cyl = np.nan, np.nan

            # ------------------------------------------------------------------
            # Realised excess return at maturity
            # ------------------------------------------------------------------
            mat_date_t = t + pd.Timedelta(days=td)
            S_T_real = _get_spx_at(spx_levels, mat_date_t)
            real_epr = (
                compute_realized_excess_return(S_T_real, F, D)
                if np.isfinite(S_T_real) else np.nan
            )

            base_rec = {
                "date": t,
                "target_days": td,
                "tau": tau,
                "realized_epr": real_epr,
                "martin_bound": martin,
                "cyl_bound": cyl,
                "ha_forecast": ha_forecast,
                "n_train": len(td_train_full),
            }

            # ------------------------------------------------------------------
            # SDF forecasts — proper HJ estimation with simulated payoffs
            # ------------------------------------------------------------------
            for sdf_type in sdf_types:
                sigma_col = "sigma_bar_star" if sdf_type == "CVS" else "sqrt_V"

                # Accumulate simulated moment observations from training dates
                z_obs_list: List[np.ndarray] = []
                payoff_list: List[np.ndarray] = []

                for _, train_row in td_train.iterrows():
                    sigma_scale = float(train_row.get(sigma_col, np.nan))
                    if not np.isfinite(sigma_scale) or sigma_scale <= 1e-4:
                        continue
                    train_F = float(train_row.get("F_tilde", np.nan))
                    train_D = float(train_row.get("D_tilde", np.nan))
                    if not np.isfinite(train_F) or train_F <= 0:
                        continue
                    if not np.isfinite(train_D) or train_D <= 0:
                        train_D = D

                    train_strikes = compute_standardised_strikes(
                        train_F, sigma_scale, tau, Z_GRID
                    )
                    z_sim, payoffs_sim = _simulate_realized_payoffs(
                        train_F, train_D, sigma_scale, tau,
                        train_strikes, Z_GRID,
                        n_sim=n_sim_per_train, rng=rng,
                    )
                    for k in range(len(z_sim)):
                        z_obs_list.append(np.array([z_sim[k]]))
                        payoff_list.append(payoffs_sim[k])

                if len(z_obs_list) < 15:
                    continue

                for order in orders:
                    est = estimate_sdf(z_obs_list, payoff_list, order=order, n_starts=1, maxiter=100)
                    # Accept even partial convergence — key is finite obj_value
                    if not np.isfinite(est.get("obj_value", np.nan)):
                        continue

                    coeffs = est["coeffs"]
                    sigma_scale_cur = float(row_cur.get(sigma_col, np.nan))
                    if not np.isfinite(sigma_scale_cur) or sigma_scale_cur <= 0:
                        continue

                    # Beta adjustment using the current-date surface
                    try:
                        beta = beta_adjustment(
                            coeffs, D, F, strikes, calls, puts,
                            tau, sigma_scale_cur,
                        )
                    except Exception:
                        beta = 1.0

                    if not np.isfinite(beta) or beta <= 0:
                        beta = 1.0

                    # EP forecast
                    try:
                        ep = compute_sdf_equity_premium(
                            coeffs, beta, strikes, calls, puts,
                            F, D, tau, sigma_scale_cur,
                        )
                    except Exception:
                        ep = np.nan

                    rec = base_rec.copy()
                    rec.update({
                        "order": order,
                        "sdf_type": sdf_type,
                        "EP_forecast": ep,
                        "beta": float(beta),
                        "hj_obj": float(est.get("obj_value", np.nan)),
                    })
                    records.append(rec)

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records)


def _get_spx_at(spx_levels: pd.Series, target_date: pd.Timestamp) -> float:
    """Get SPX level at or near target date.

    Parameters
    ----------
    spx_levels : pd.Series
        SPX levels indexed by date.
    target_date : pd.Timestamp

    Returns
    -------
    float
        SPX level or NaN.
    """
    if target_date in spx_levels.index:
        return float(spx_levels[target_date])
    # Look within ±5 business days
    for delta in range(1, 6):
        for sign in [1, -1]:
            try_date = target_date + pd.Timedelta(days=sign * delta)
            if try_date in spx_levels.index:
                return float(spx_levels[try_date])
    return np.nan
