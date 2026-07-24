"""
bounds.py — Experiment 3 (partial)
=====================================
Equity premium lower bounds from options.

Implements:
  martin_lower_bound()        — Martin (2017) risk-neutral variance lower bound
  cyl_lower_bound()           — Chabi-Yo & Loudis (2022) higher-moment lower bound
  compute_risk_neutral_moments() — M^(2), M^(3), M^(4) from options

# Custom — Context7 found no library equivalent for Martin and CYL bounds
# Using numpy trapz for quadrature — Context7 confirmed
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Risk-neutral moments from options
# ---------------------------------------------------------------------------

def compute_risk_neutral_moments(
    strikes: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    F: float,
    D: float,
    tau: float,
) -> Tuple[float, float, float]:
    """Compute risk-neutral moments M^(2), M^(3), M^(4).

    Martin (2017) uses:
        M^(2)_{t,T} = (2/tau) * D^{-1} * [∫_0^F P(K)/K^2 dK + ∫_F^inf C(K)/K^2 dK]

    Higher-order moments following Bakshi-Kapadia-Madan (2003):
        M^(3) and M^(4) use K^3 and K^4 kernels.

    # Custom — Context7 found no library equivalent (Bakshi-Kapadia-Madan moments)

    Parameters
    ----------
    strikes, call_prices, put_prices : np.ndarray
        Dense option surface.
    F : float
        Implied forward.
    D : float
        Implied discount bond.
    tau : float
        Time to maturity in years.

    Returns
    -------
    Tuple[M2, M3, M4]
        Risk-neutral moments (undiscounted).
    """
    if tau <= 0 or D <= 0 or F <= 0:
        return np.nan, np.nan, np.nan

    # Put integration: K < F
    mask_p = strikes <= F
    k_p = strikes[mask_p]
    p_p = put_prices[mask_p]

    # Call integration: K >= F
    mask_c = strikes >= F
    k_c = strikes[mask_c]
    c_c = call_prices[mask_c]

    def _integrate_puts(kernel_fn):
        if len(k_p) < 2:
            return 0.0
        integrand = kernel_fn(k_p) * p_p
        return float(np.trapz(integrand, k_p))

    def _integrate_calls(kernel_fn):
        if len(k_c) < 2:
            return 0.0
        integrand = kernel_fn(k_c) * c_c
        return float(np.trapz(integrand, k_c))

    # M2: variance, kernel = 2/K^2
    k2_puts = lambda k: 2.0 / k**2
    k2_calls = lambda k: 2.0 / k**2
    M2 = (1.0 / (D * tau)) * (_integrate_puts(k2_puts) + _integrate_calls(k2_calls))

    # M3: skewness, kernel = 6*log(K/F)/K^2 - 6/K^2 ... simplified Bakshi kernel
    # M3 ~ (2/(D*tau)) * [∫ (6*log(K/F) - 3*(log(K/F))^2) / K^2 * P dK + ...]
    k3_puts = lambda k: (6 * np.log(k / F) - 3 * np.log(k / F)**2) / k**2
    k3_calls = lambda k: (6 * np.log(k / F) - 3 * np.log(k / F)**2) / k**2
    M3 = (1.0 / (D * tau)) * (_integrate_puts(k3_puts) + _integrate_calls(k3_calls))

    # M4: kurtosis, kernel simplified
    k4_puts = lambda k: (12 * np.log(k / F)**2 - 4 * np.log(k / F)**3) / k**2
    k4_calls = lambda k: (12 * np.log(k / F)**2 - 4 * np.log(k / F)**3) / k**2
    M4 = (1.0 / (D * tau)) * (_integrate_puts(k4_puts) + _integrate_calls(k4_calls))

    return M2, M3, M4


# ---------------------------------------------------------------------------
# Martin (2017) lower bound
# ---------------------------------------------------------------------------

def martin_lower_bound(
    M2: float,
    D: float,
    tau: float,
) -> float:
    """Compute Martin (2017) equity premium lower bound.

    EP >= D * M2 / (2 * tau)
    Simplified: EP_lower = D * M2

    Following the paper's notation, the Martin bound is:
        EP^M_{t,T} = D_{t,T} * M^{(2)}_{t,T}

    # Custom — Context7 found no library equivalent (Martin 2017 lower bound)

    Parameters
    ----------
    M2 : float
        Risk-neutral second moment.
    D : float
        Implied discount bond.
    tau : float
        Time to maturity in years.

    Returns
    -------
    float
        Martin lower bound on equity premium.
    """
    if np.isnan(M2) or D <= 0:
        return np.nan
    # The Martin bound corresponds to the risk-neutral variance scaled appropriately
    return float(D * M2)


# ---------------------------------------------------------------------------
# Chabi-Yo & Loudis (2022) lower bound
# ---------------------------------------------------------------------------

def cyl_lower_bound(
    M2: float,
    M3: float,
    M4: float,
    D: float,
) -> float:
    """Compute Chabi-Yo & Loudis (2022) equity premium lower bound.

    EP >= [D*M2 - D^2*M3 - D^3*M4] / [1 - D^2*M2 + D^3*M3]

    # Custom — Context7 found no library equivalent (Chabi-Yo Loudis 2022)

    Parameters
    ----------
    M2, M3, M4 : float
        Risk-neutral moments.
    D : float
        Implied discount bond.

    Returns
    -------
    float
        CYL lower bound on equity premium.
    """
    if any(np.isnan(v) for v in [M2, M3, M4]) or D <= 0:
        return np.nan

    numerator = D * M2 - D**2 * M3 - D**3 * M4
    denominator = 1.0 - D**2 * M2 + D**3 * M3

    if abs(denominator) < 1e-10:
        return np.nan

    bound = numerator / denominator

    # Sanity check: extreme values are likely numerical failures
    if abs(bound) > 10.0:
        return np.nan

    return float(bound)


# ---------------------------------------------------------------------------
# Compute all bounds for a given surface
# ---------------------------------------------------------------------------

def compute_bounds_for_surface(
    strikes: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    F: float,
    D: float,
    tau: float,
) -> dict:
    """Compute both Martin and CYL lower bounds from an option surface.

    Parameters
    ----------
    strikes, call_prices, put_prices : np.ndarray
    F, D, tau : float

    Returns
    -------
    dict
        Keys: M2, M3, M4, martin_bound, cyl_bound.
    """
    M2, M3, M4 = compute_risk_neutral_moments(
        strikes, call_prices, put_prices, F, D, tau
    )
    m_bound = martin_lower_bound(M2, D, tau)
    cyl_bound = cyl_lower_bound(M2, M3, M4, D)

    return {
        "M2": M2,
        "M3": M3,
        "M4": M4,
        "martin_bound": m_bound,
        "cyl_bound": cyl_bound,
    }
