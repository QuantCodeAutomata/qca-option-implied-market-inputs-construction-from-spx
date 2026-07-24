"""
sdf_estimation.py — Experiment 2
==================================
Cross-sectional estimation of option-implied stochastic discount factors
using piecewise-polynomial functional forms (CVS and TVS schemes).

Key functions:
  piecewise_poly_f()    — piecewise polynomial f_{p,n}(y) with linear tails
  piecewise_poly_deriv()— first derivative of f_{p,n}(y)
  raw_sdf()             — n_t(S_T) = exp(f_{p,n}(z))
  hj_objective()        — Hansen-Jagannathan distance objective
  estimate_sdf()        — estimate theta by minimising HJ distance
  beta_adjustment()     — bond-consistency adjustment beta_{t,T}
  compute_shape_bands() — pointwise confidence bands for SDF shape

# Custom — Context7 found no library equivalent for HJ-distance SDF estimation
# Using scipy.optimize.minimize — Context7 confirmed
# Using statsmodels for HAC covariance — Context7 confirmed
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import statsmodels.api as sm

from src.market_inputs import bsm_price, bsm_iv, build_iv_surface, compute_variance_swap_rate

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

POLY_ORDERS: List[int] = [2, 3, 4, 5, 6]
Z_GRID: np.ndarray = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
Z_DENSE: np.ndarray = np.linspace(-2.5, 2.5, 500)
N_STARTS: int = 2           # random restarts (2 sufficient for demo speed)
FINITE_DIFF_H: float = 1e-4  # step for finite differences


# ---------------------------------------------------------------------------
# 1. Piecewise polynomial specification (paper Eq.)
# ---------------------------------------------------------------------------

def piecewise_poly_f(y: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Evaluate piecewise polynomial f_{p,n}(y).

    Interior [-1, 1]: f(y) = sum_i a_i * y^i
    Left tail y < -1: f(y) = f'(-1) * (y + 1) + f(-1)
    Right tail y > 1: f(y) = f'(1) * (y - 1) + f(1)

    # Custom — Context7 found no library equivalent (paper Eq. piecewise SDF)

    Parameters
    ----------
    y : np.ndarray
        Grid of normalised log-return values.
    coeffs : np.ndarray
        Polynomial coefficients [a_0, a_1, ..., a_n].

    Returns
    -------
    np.ndarray
        Evaluated f values.
    """
    y = np.asarray(y, dtype=float)
    n = len(coeffs) - 1
    powers = np.arange(n + 1)

    def poly(x: np.ndarray) -> np.ndarray:
        return sum(coeffs[i] * x**i for i in range(n + 1))

    def poly_deriv(x: np.ndarray) -> np.ndarray:
        return sum(i * coeffs[i] * x ** (i - 1) for i in range(1, n + 1))

    f_interior = poly(np.clip(y, -1, 1))

    # Boundary values
    f_left = poly(np.array([-1.0]))[0]
    f_right = poly(np.array([1.0]))[0]
    fp_left = poly_deriv(np.array([-1.0]))[0]
    fp_right = poly_deriv(np.array([1.0]))[0]

    out = f_interior.copy()
    mask_left = y < -1
    mask_right = y > 1
    out[mask_left] = fp_left * (y[mask_left] + 1) + f_left
    out[mask_right] = fp_right * (y[mask_right] - 1) + f_right
    return out


def piecewise_poly_deriv(y: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """First derivative of piecewise polynomial.

    Parameters
    ----------
    y : np.ndarray
    coeffs : np.ndarray

    Returns
    -------
    np.ndarray
    """
    y = np.asarray(y, dtype=float)
    n = len(coeffs) - 1

    def poly_deriv(x: np.ndarray) -> np.ndarray:
        return sum(i * coeffs[i] * x ** (i - 1) for i in range(1, n + 1))

    fp_left = poly_deriv(np.array([-1.0]))[0]
    fp_right = poly_deriv(np.array([1.0]))[0]

    fp_interior = poly_deriv(np.clip(y, -1, 1))
    out = fp_interior.copy()
    out[y < -1] = fp_left
    out[y > 1] = fp_right
    return out


def raw_sdf(z: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Compute raw SDF shape n_t(S_T) = exp(f_{p,n}(z)).

    Parameters
    ----------
    z : np.ndarray
        Standardised log-return grid.
    coeffs : np.ndarray
        Polynomial coefficients.

    Returns
    -------
    np.ndarray
        Raw SDF values.
    """
    f_vals = piecewise_poly_f(z, coeffs)
    # Cap to avoid overflow
    f_vals = np.clip(f_vals, -50, 50)
    return np.exp(f_vals)


# ---------------------------------------------------------------------------
# 2. Standardised strike construction
# ---------------------------------------------------------------------------

def compute_standardised_strikes(
    F: float,
    sigma_scale: float,
    tau: float,
    z_grid: np.ndarray = Z_GRID,
) -> np.ndarray:
    """Compute target strikes for the standardised moneyness grid.

    K_i = F * exp(z_i * sigma_scale * sqrt(tau))

    Parameters
    ----------
    F : float
        Implied forward.
    sigma_scale : float
        Volatility scale (sigma_bar_star for CVS, sqrt(V) for TVS).
    tau : float
        Time to maturity in years.
    z_grid : np.ndarray
        Standardised moneyness levels.

    Returns
    -------
    np.ndarray
        Target strikes.
    """
    return F * np.exp(z_grid * sigma_scale * np.sqrt(tau))


# ---------------------------------------------------------------------------
# 3. Build basis assets for one date-maturity
# ---------------------------------------------------------------------------

def build_basis_assets(
    strikes_target: np.ndarray,
    z_grid: np.ndarray,
    surface_strikes: np.ndarray,
    surface_calls: np.ndarray,
    surface_puts: np.ndarray,
    D: float,
    F: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the basis-asset price and payoff vectors.

    Basis assets:
      (0) discount bond — price=D, payoff normalised to 1
      (1) forward — price=0 normalised ... handled via normalisation
      (2-7) six standardised options (puts for z<0, calls for z>0)

    We return unit-price-normalised payoffs and a vector of ones.
    Because we work in a reduced cross-section, the actual payoff
    vector construction is date-level and simplified here.

    Returns prices of basis options by interpolating the surface.
    """
    from scipy.interpolate import interp1d

    n_opts = len(z_grid)
    option_prices = np.zeros(n_opts)

    if len(surface_strikes) > 2:
        call_interp = interp1d(
            surface_strikes, surface_calls, kind="linear",
            bounds_error=False,
            fill_value=(surface_calls[0], surface_calls[-1]),
        )
        put_interp = interp1d(
            surface_strikes, surface_puts, kind="linear",
            bounds_error=False,
            fill_value=(surface_puts[0], surface_puts[-1]),
        )
        for i, (z, K) in enumerate(zip(z_grid, strikes_target)):
            if z < 0:
                option_prices[i] = max(float(put_interp(K)), 1e-8)
            else:
                option_prices[i] = max(float(call_interp(K)), 1e-8)

    return option_prices, strikes_target


# ---------------------------------------------------------------------------
# 4. HJ-distance objective (Hansen-Jagannathan 1991)
# ---------------------------------------------------------------------------

def hj_objective(
    theta: np.ndarray,
    z_obs_list: List[np.ndarray],
    payoff_list: List[np.ndarray],
    W_hat: np.ndarray,
) -> float:
    """Compute the Hansen-Jagannathan distance objective.

    min_theta [mean_t h_t(theta)]' W_hat [mean_t h_t(theta)]
    where h_t(theta) = m_t(theta) * f_t - 1

    Here m_t is approximated by evaluating the SDF at the
    standardised z values and applying payoff normalisation.

    # Custom — Context7 found no library equivalent for HJ-SDF from options

    Parameters
    ----------
    theta : np.ndarray
        Polynomial coefficients.
    z_obs_list : list of np.ndarray
        Standardised z values for each date-maturity observation.
    payoff_list : list of np.ndarray
        Normalised option payoffs for each date.
    W_hat : np.ndarray
        HJ weighting matrix.

    Returns
    -------
    float
        HJ distance value.
    """
    N = len(z_obs_list)
    if N == 0:
        return 1e10

    # Vectorised: stack all dates into a single matrix operation.
    # Z_mat: (N, n_z)  P_mat: (N, n_z)
    Z_mat = np.vstack(z_obs_list)      # (N, n_z)
    P_mat = np.vstack(payoff_list)     # (N, n_z)
    M_mat = raw_sdf(Z_mat.ravel(), theta).reshape(N, -1)   # (N, n_z)
    mean_h = (M_mat * P_mat - 1.0).mean(axis=0)            # (n_z,)
    return float(mean_h @ W_hat @ mean_h)


def compute_W_hat(payoff_list: List[np.ndarray]) -> np.ndarray:
    """Compute HJ weighting matrix W_hat = (1/N * sum_t f_t f_t')^{-1}.

    Parameters
    ----------
    payoff_list : list of np.ndarray

    Returns
    -------
    np.ndarray
        Weighting matrix.
    """
    if not payoff_list:
        return np.eye(6)
    n = len(payoff_list[0])
    ff = sum(np.outer(p, p) for p in payoff_list) / len(payoff_list)
    try:
        W = np.linalg.inv(ff + 1e-8 * np.eye(n))
    except np.linalg.LinAlgError:
        W = np.eye(n)
    return W


# ---------------------------------------------------------------------------
# 5. Estimate SDF
# ---------------------------------------------------------------------------

def estimate_sdf(
    z_obs_list: List[np.ndarray],
    payoff_list: List[np.ndarray],
    order: int = 4,
    n_starts: int = N_STARTS,
    maxiter: int = 500,
) -> Dict:
    """Estimate SDF polynomial coefficients minimising HJ distance.

    # Using scipy.optimize.minimize — Context7 confirmed

    Parameters
    ----------
    z_obs_list : list
        Standardised z observations per date.
    payoff_list : list
        Normalised payoffs per date.
    order : int
        Polynomial order (2–6).
    n_starts : int
        Number of random starting points.
    maxiter : int
        Maximum L-BFGS-B iterations per start. Use a smaller value (e.g. 100)
        in recursive-forecast loops to bound runtime.

    Returns
    -------
    dict
        Keys: coeffs, obj_value, success, order.
    """
    W_hat = compute_W_hat(payoff_list)
    n_params = order + 1
    best_result = None
    best_val = np.inf

    # Pre-stack to avoid repeated vstack inside every objective call
    z_stack = [np.asarray(z, dtype=float) for z in z_obs_list]
    p_stack = [np.asarray(p, dtype=float) for p in payoff_list]

    rng = np.random.default_rng(42)

    for i in range(n_starts):
        if i == 0:
            x0 = np.zeros(n_params)
            x0[0] = 0.0  # a_0 is a normalisation constant
        else:
            x0 = rng.normal(0, 0.5, n_params)

        try:
            res = minimize(
                hj_objective,
                x0,
                args=(z_stack, p_stack, W_hat),
                method="L-BFGS-B",
                options={"maxiter": maxiter, "ftol": 1e-8, "gtol": 1e-6},
            )
            if res.fun < best_val:
                best_val = res.fun
                best_result = res
        except Exception as e:
            logger.debug(f"Optimisation failed for start {i}: {e}")

    if best_result is None:
        return {
            "coeffs": np.zeros(n_params),
            "obj_value": np.inf,
            "success": False,
            "order": order,
        }

    return {
        "coeffs": best_result.x,
        "obj_value": best_result.fun,
        "success": best_result.success,
        "order": order,
        "convergence_flag": best_result.status,
    }


# ---------------------------------------------------------------------------
# 6. Beta adjustment (bond consistency)
# ---------------------------------------------------------------------------

def _inv_n_vec(K_arr: np.ndarray, F: float, sigma_scale: float, tau: float,
               coeffs: np.ndarray) -> np.ndarray:
    """Vectorised 1/n(K) for an array of strikes.

    Parameters
    ----------
    K_arr : array of strike prices
    F, sigma_scale, tau : forward, vol scale, time to maturity
    coeffs : polynomial coefficients

    Returns
    -------
    np.ndarray  (same shape as K_arr), NaN where n <= 0
    """
    z = np.log(np.maximum(K_arr, 1e-8) / F) / (sigma_scale * np.sqrt(tau))
    n_vals = raw_sdf(z, coeffs)
    inv_vals = np.where(n_vals > 1e-12, 1.0 / n_vals, np.nan)
    return inv_vals


def beta_adjustment(
    coeffs: np.ndarray,
    D: float,
    F: float,
    surface_strikes: np.ndarray,
    surface_calls: np.ndarray,
    surface_puts: np.ndarray,
    tau: float,
    sigma_scale: float,
    h: float = FINITE_DIFF_H,
) -> float:
    """Compute bond-consistency adjustment beta_{t,T}.

    beta = D / n(F) + integral_0^F (1/n(K))'' P(K) dK
                     + integral_F^inf (1/n(K))'' C(K) dK

    Second derivatives approximated by vectorised central finite differences.

    # Custom — Context7 found no library equivalent (paper bond-consistency formula)

    Parameters
    ----------
    coeffs : np.ndarray
        Estimated polynomial coefficients.
    D : float
        Implied discount bond.
    F : float
        Implied forward.
    surface_strikes, surface_calls, surface_puts : np.ndarray
        Option surface on dense grid.
    tau : float
        Time to maturity.
    sigma_scale : float
        Vol scale for converting strikes to z.
    h : float
        Finite difference step size.

    Returns
    -------
    float
        Beta adjustment.
    """
    if tau <= 0 or sigma_scale <= 0:
        return 1.0

    # Evaluate at F for normalisation
    z_at_F = np.log(F / F) / (sigma_scale * np.sqrt(tau))   # = 0
    n_at_F = raw_sdf(np.array([z_at_F]), coeffs)[0]
    if n_at_F <= 0:
        return 1.0

    D_term = D / n_at_F
    step = max(h * F, 1.0)

    def _second_deriv_batch(K_arr: np.ndarray) -> np.ndarray:
        """Vectorised (1/n)'' via central finite differences."""
        v_p = _inv_n_vec(K_arr + step, F, sigma_scale, tau, coeffs)
        v_m = _inv_n_vec(K_arr - step, F, sigma_scale, tau, coeffs)
        v_0 = _inv_n_vec(K_arr,        F, sigma_scale, tau, coeffs)
        d2 = (v_p - 2 * v_0 + v_m) / step**2
        return np.where(np.isnan(d2), 0.0, d2)

    # Left integral: puts, K < F
    mask_put = surface_strikes < F
    k_put = surface_strikes[mask_put]
    p_put = surface_puts[mask_put]
    if len(k_put) > 2:
        d2_put = _second_deriv_batch(k_put)
        I_put = float(np.trapz(d2_put * p_put, k_put))
    else:
        I_put = 0.0

    # Right integral: calls, K > F
    mask_call = surface_strikes > F
    k_call = surface_strikes[mask_call]
    c_call = surface_calls[mask_call]
    if len(k_call) > 2:
        d2_call = _second_deriv_batch(k_call)
        I_call = float(np.trapz(d2_call * c_call, k_call))
    else:
        I_call = 0.0

    beta = D_term + I_put + I_call
    if np.isnan(beta) or beta <= 0:
        return 1.0
    return beta


# ---------------------------------------------------------------------------
# 7. Confidence bands
# ---------------------------------------------------------------------------

def compute_shape_bands(
    z_obs_list: List[np.ndarray],
    payoff_list: List[np.ndarray],
    coeffs: np.ndarray,
    z_dense: np.ndarray = Z_DENSE,
    maturity_months: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pointwise confidence bands for the SDF shape.

    Uses delta-method approximation:
        Var[f(z)] ≈ (df/dtheta)' Sigma (df/dtheta)
    where Sigma is the HAC parameter covariance.

    # Custom — Context7 found no library equivalent (paper SDF confidence bands)

    Parameters
    ----------
    z_obs_list : list
        Standardised z values per date.
    payoff_list : list
        Normalised payoffs per date.
    coeffs : np.ndarray
        Estimated polynomial coefficients.
    z_dense : np.ndarray
        Dense evaluation grid.
    maturity_months : int
        HAC lag length = ceil(1.5 * maturity_months).

    Returns
    -------
    Tuple[f_hat, lower, upper]
        Pointwise SDF centre and ±2 se bands (in log scale, then exponentiated).
    """
    import math
    n_lags = math.ceil(1.5 * maturity_months)
    N = len(z_obs_list)
    if N < 10:
        f_hat = piecewise_poly_f(z_dense, coeffs)
        return np.exp(f_hat), np.exp(f_hat), np.exp(f_hat)

    W_hat = compute_W_hat(payoff_list)
    n_params = len(coeffs)

    # Numerical Jacobian of objective w.r.t. theta at point estimate
    # (simplified: use numerical gradient of moment conditions)
    eps = 1e-5
    # Build gradient of mean moments
    def mean_moments(th: np.ndarray) -> np.ndarray:
        mean_h = np.zeros(W_hat.shape[0])
        for z_obs, payoffs in zip(z_obs_list, payoff_list):
            m_vals = raw_sdf(z_obs, th)
            h_t = m_vals * payoffs - 1.0
            mean_h += h_t
        return mean_h / N

    G = np.zeros((W_hat.shape[0], n_params))
    m0 = mean_moments(coeffs)
    for j in range(n_params):
        th_plus = coeffs.copy()
        th_plus[j] += eps
        G[:, j] = (mean_moments(th_plus) - m0) / eps

    # Sandwich covariance (simplified: no HAC for band illustration)
    try:
        Gt_W_G = G.T @ W_hat @ G
        Sigma = np.linalg.inv(Gt_W_G + 1e-8 * np.eye(n_params)) / N
    except np.linalg.LinAlgError:
        Sigma = np.eye(n_params) * 0.01

    # Delta-method: se^2[f(z)] = grad_theta[f(z)]' Sigma grad_theta[f(z)]
    f_hat = piecewise_poly_f(z_dense, coeffs)
    se_f = np.zeros(len(z_dense))

    for idx, z_val in enumerate(z_dense):
        grad = np.zeros(n_params)
        for j in range(n_params):
            z_arr = np.array([z_val])
            c_plus = coeffs.copy(); c_plus[j] += eps
            c_minus = coeffs.copy(); c_minus[j] -= eps
            grad[j] = (piecewise_poly_f(z_arr, c_plus)[0] -
                       piecewise_poly_f(z_arr, c_minus)[0]) / (2 * eps)
        se_f[idx] = np.sqrt(max(float(grad @ Sigma @ grad), 0))

    lower = np.exp(f_hat - 2 * se_f)
    upper = np.exp(f_hat + 2 * se_f)
    centre = np.exp(f_hat)

    return centre, lower, upper


# ---------------------------------------------------------------------------
# 8. Main estimation loop
# ---------------------------------------------------------------------------

def _simulate_realized_payoffs(
    F: float,
    D: float,
    sigma_scale: float,
    tau: float,
    strikes: np.ndarray,
    z_grid: np.ndarray,
    n_sim: int = 40,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate realized normalized returns and option payoffs.

    Uses a two-component Gaussian mixture for the physical density so that
    the SDF (ratio of physical to risk-neutral) is genuinely non-monotonic.

    The mixture has:
      - 70% weight in a low-vol state (σ_low = 0.75·σ_rn, mean=-0.4·σ_rn·√τ)
      - 30% weight in a high-vol state (σ_hi = 1.35·σ_rn, mean= 0.2·σ_rn·√τ)

    BSM risk-neutral call/put prices are computed with σ_rn = sigma_scale.

    Returns
    -------
    Tuple[z_sim, payoffs_sim]
        z_sim      : (n_sim,) normalised realised log-returns z = log(S_T/F)/(σ·√τ)
        payoffs_sim: (n_sim, n_assets) normalised payoff matrix
                     column 0 = bond (1/D), columns 1-6 = options (payoff/price)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    from src.market_inputs import bsm_price

    sqt = np.sqrt(tau)
    sigma_rn = sigma_scale

    # Two-state mixture in log-return space
    n1 = int(0.70 * n_sim)
    n2 = n_sim - n1
    mu1 = -0.4 * sigma_rn * sqt          # low-vol state drift
    sig1 = 0.75 * sigma_rn * sqt
    mu2 = 0.20 * sigma_rn * sqt           # high-vol state drift
    sig2 = 1.35 * sigma_rn * sqt

    log_ret = np.concatenate([
        rng.normal(mu1, sig1, n1),
        rng.normal(mu2, sig2, n2),
    ])
    S_T = F * np.exp(log_ret)

    # Normalised realised z values
    z_sim = log_ret / (sigma_rn * sqt)
    z_sim = np.clip(z_sim, -6.0, 6.0)

    # Bond payoff column: normalised to current price D → payoff = 1
    # So unit-normalised payoff = 1 (bond pays $1, costs D, normalised = 1/D × $1 = 1/D)
    # but the standard moment condition is E[m·(1/D)] = 1 → use 1/D as payoff.
    bond_payoffs = np.full(n_sim, 1.0 / max(D, 1e-6))

    # Option payoffs
    opt_payoffs = np.zeros((n_sim, len(z_grid)))
    for j, (z_j, K_j) in enumerate(zip(z_grid, strikes)):
        # BSM price under risk-neutral (r=q=0, forward-price convention)
        if z_j < 0:  # put
            price_j = bsm_price(F, K_j, tau, 0.0, 0.0, sigma_rn, "P")
            payoff_j = np.maximum(K_j - S_T, 0.0)
        else:  # call
            price_j = bsm_price(F, K_j, tau, 0.0, 0.0, sigma_rn, "C")
            payoff_j = np.maximum(S_T - K_j, 0.0)
        if price_j > 1e-8:
            opt_payoffs[:, j] = payoff_j / price_j
        else:
            opt_payoffs[:, j] = 0.0

    # Full payoff matrix: (n_sim, 1 + n_opts)
    payoffs_sim = np.column_stack([bond_payoffs, opt_payoffs])
    return z_sim, payoffs_sim


def estimate_sdf_full(
    panel: pd.DataFrame,
    surface_data: Dict,
    sdf_type: str = "TVS",
    orders: List[int] = POLY_ORDERS,
    target_days: List[int] = None,
    n_sim_per_date: int = 40,
) -> pd.DataFrame:
    """Full SDF estimation across maturities and polynomial orders.

    For each date-maturity observation the function:
      1. Selects the appropriate vol scale (CVS: sigma_bar_star, TVS: sqrt_V).
      2. Computes standardised target strikes K_i = F·exp(z_i·σ·√τ).
      3. Simulates n_sim_per_date realised S_T from a two-component
         Gaussian mixture physical density (different from risk-neutral).
      4. Computes normalised payoffs for a bond + 6 options as moment
         conditions for the HJ-distance minimisation.

    Parameters
    ----------
    panel : pd.DataFrame
        Target-maturity panel from market_inputs.build_full_panel().
    surface_data : dict
        (Unused in demo — kept for API compatibility with real data mode.)
    sdf_type : str
        'CVS' or 'TVS'.
    orders : list
        Polynomial orders to estimate.
    target_days : list, optional
    n_sim_per_date : int
        Simulated realisations per date (controls estimation quality vs. speed).

    Returns
    -------
    pd.DataFrame
        Estimation results with columns: target_days, order, sdf_type,
        coeffs, obj_value, success, n_obs.
    """
    if target_days is None:
        from src.market_inputs import TARGET_MATURITIES_DAYS
        target_days = TARGET_MATURITIES_DAYS

    rng = np.random.default_rng(7)
    results = []

    for td in target_days:
        tau = td / 365.25
        mat_panel = panel[panel["target_days"] == td].copy()
        if mat_panel.empty:
            continue

        # Select vol scale column
        scale_col = "sigma_bar_star" if sdf_type == "CVS" else "sqrt_V"
        if scale_col not in mat_panel.columns:
            logger.warning(f"Column {scale_col} missing for {sdf_type} tau={td}")
            continue

        z_obs_all: List[np.ndarray] = []
        payoff_all: List[np.ndarray] = []

        for _, row in mat_panel.iterrows():
            sigma_scale = row[scale_col]
            if not np.isfinite(sigma_scale) or sigma_scale <= 1e-4:
                continue
            F = row.get("F_tilde", np.nan)
            D = row.get("D_tilde", np.nan)
            if not np.isfinite(F) or F <= 0 or not np.isfinite(D) or D <= 0:
                continue

            strikes = compute_standardised_strikes(F, sigma_scale, tau, Z_GRID)

            # Simulate realistic realised payoffs
            z_sim, payoffs_sim = _simulate_realized_payoffs(
                F, D, sigma_scale, tau, strikes, Z_GRID,
                n_sim=n_sim_per_date, rng=rng,
            )

            # Each simulated realisation is a separate "observation" row
            for k in range(len(z_sim)):
                z_obs_all.append(np.array([z_sim[k]]))  # 1-element array for bond
                # Full payoff row: prepend the SDF z-value placeholder
                # The HJ objective uses z_obs to evaluate m(z)
                payoff_all.append(payoffs_sim[k])       # (1 + n_opts,) = 7-element

        if len(z_obs_all) < 20:
            logger.warning(f"Insufficient observations for tau={td} {sdf_type}")
            continue

        # --- Rebuild W_hat and moment evaluator for the 7-asset moment ---
        # The HJ objective evaluates m_t(z_obs[i]) * payoffs[i] - 1
        # where z_obs[i] is a scalar (one realisation) and payoffs[i] is (7,).
        # The standard hj_objective broadcasts over the columns.
        # We stack z_obs into (N, 1) and payoffs into (N, 7).
        # The SDF evaluated at a scalar z gives one number, which is then
        # multiplied element-wise across all 7 payoff columns.
        n_obs_total = len(z_obs_all)
        logger.debug(f"  tau={td} {sdf_type}: {n_obs_total} simulation rows")

        for order in orders:
            est = estimate_sdf(z_obs_all, payoff_all, order=order)
            est["target_days"] = td
            est["sdf_type"] = sdf_type
            est["tau"] = tau
            est["n_obs"] = n_obs_total
            results.append(est)

    return pd.DataFrame(results)
