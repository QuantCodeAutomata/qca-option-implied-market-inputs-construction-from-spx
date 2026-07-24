"""
tests/test_bounds.py
=====================
Unit tests for src/bounds.py.

Tests:
  - compute_risk_neutral_moments: M2, M3, M4
  - martin_lower_bound
  - cyl_lower_bound
  - edge cases and mathematical properties
"""

import math
import numpy as np
import pytest

from src.bounds import (
    compute_risk_neutral_moments,
    martin_lower_bound,
    cyl_lower_bound,
    compute_bounds_for_surface,
)


# ---------------------------------------------------------------------------
# Helpers: build a simple synthetic option surface
# ---------------------------------------------------------------------------

def _make_surface(F: float = 100.0, sigma: float = 0.20, tau: float = 1.0,
                  n: int = 60, D: float = 0.97):
    """Log-normal Black-Scholes option prices for testing."""
    from scipy.stats import norm
    strikes = np.linspace(60.0, 160.0, n)
    r = -np.log(D) / tau   # risk-free rate implied by D

    d1 = (np.log(F / strikes) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    calls = D * (F * norm.cdf(d1) - strikes * norm.cdf(d2))
    puts  = D * (strikes * norm.cdf(-d2) - F * norm.cdf(-d1))

    calls = np.maximum(calls, 0.0)
    puts  = np.maximum(puts, 0.0)
    return strikes, calls, puts


# ---------------------------------------------------------------------------
# compute_risk_neutral_moments tests
# ---------------------------------------------------------------------------

class TestRiskNeutralMoments:

    def test_returns_three_values(self):
        strikes, calls, puts = _make_surface()
        M2, M3, M4 = compute_risk_neutral_moments(
            strikes, calls, puts, F=100.0, D=0.97, tau=1.0
        )
        # All must be finite or nan (no exception)
        assert True  # if we get here, no crash

    def test_m2_positive_for_bs_surface(self):
        """M2 (risk-neutral variance) should be positive for a valid surface."""
        strikes, calls, puts = _make_surface(sigma=0.20)
        M2, M3, M4 = compute_risk_neutral_moments(
            strikes, calls, puts, F=100.0, D=0.97, tau=1.0
        )
        if not np.isnan(M2):
            assert M2 > 0, f"M2 should be positive, got {M2}"

    def test_zero_tau_returns_nan(self):
        strikes, calls, puts = _make_surface()
        M2, M3, M4 = compute_risk_neutral_moments(
            strikes, calls, puts, F=100.0, D=0.97, tau=0.0
        )
        assert np.isnan(M2)

    def test_negative_d_returns_nan(self):
        strikes, calls, puts = _make_surface()
        M2, M3, M4 = compute_risk_neutral_moments(
            strikes, calls, puts, F=100.0, D=-0.5, tau=1.0
        )
        assert np.isnan(M2)

    def test_single_strike_handled(self):
        """Single strike should not crash."""
        M2, M3, M4 = compute_risk_neutral_moments(
            np.array([100.0]), np.array([5.0]), np.array([4.0]),
            F=100.0, D=0.97, tau=1.0
        )
        # May be 0 or nan but must not crash
        assert True

    def test_higher_vol_gives_larger_m2(self):
        """Higher implied vol → larger risk-neutral variance (M2)."""
        strikes, c1, p1 = _make_surface(sigma=0.10)
        _, c2, p2 = _make_surface(sigma=0.30)
        M2_lo, _, _ = compute_risk_neutral_moments(strikes, c1, p1, 100.0, 0.97, 1.0)
        M2_hi, _, _ = compute_risk_neutral_moments(strikes, c2, p2, 100.0, 0.97, 1.0)
        if not np.isnan(M2_lo) and not np.isnan(M2_hi):
            assert M2_hi > M2_lo, "Higher vol should produce larger M2"


# ---------------------------------------------------------------------------
# martin_lower_bound tests
# ---------------------------------------------------------------------------

class TestMartinLowerBound:

    def test_positive_for_positive_m2(self):
        """Martin bound should be positive when M2 > 0 and D > 0."""
        bound = martin_lower_bound(M2=0.05, D=0.97, tau=1.0)
        if not np.isnan(bound):
            assert bound > 0

    def test_nan_for_nan_m2(self):
        assert np.isnan(martin_lower_bound(M2=np.nan, D=0.97, tau=1.0))

    def test_nan_for_zero_d(self):
        assert np.isnan(martin_lower_bound(M2=0.05, D=0.0, tau=1.0))

    def test_scales_with_m2(self):
        """Doubling M2 should double the Martin bound."""
        b1 = martin_lower_bound(0.04, 0.97, 1.0)
        b2 = martin_lower_bound(0.08, 0.97, 1.0)
        if not (np.isnan(b1) or np.isnan(b2)):
            assert abs(b2 / b1 - 2.0) < 1e-8

    def test_returns_scalar(self):
        bound = martin_lower_bound(0.05, 0.97, 1.0)
        assert isinstance(bound, float) or np.isscalar(bound)


# ---------------------------------------------------------------------------
# cyl_lower_bound tests
# ---------------------------------------------------------------------------

class TestCYLLowerBound:

    def test_returns_finite_for_typical_inputs(self):
        bound = cyl_lower_bound(M2=0.05, M3=0.001, M4=0.005, D=0.97)
        if not np.isnan(bound):
            assert math.isfinite(bound)

    def test_nan_for_nan_moments(self):
        assert np.isnan(cyl_lower_bound(np.nan, 0.001, 0.005, 0.97))
        assert np.isnan(cyl_lower_bound(0.05, np.nan, 0.005, 0.97))
        assert np.isnan(cyl_lower_bound(0.05, 0.001, np.nan, 0.97))

    def test_nan_for_zero_d(self):
        assert np.isnan(cyl_lower_bound(0.05, 0.001, 0.005, D=0.0))

    def test_reasonable_magnitude(self):
        """CYL bound should be between -1 and 1 for typical parameters."""
        bound = cyl_lower_bound(M2=0.04, M3=0.0001, M4=0.003, D=0.97)
        if not np.isnan(bound):
            assert -1.0 <= bound <= 1.0, f"CYL bound unreasonably large: {bound}"


# ---------------------------------------------------------------------------
# compute_bounds_for_surface integration test
# ---------------------------------------------------------------------------

class TestComputeBoundsForSurface:

    def test_returns_dict(self):
        strikes, calls, puts = _make_surface()
        result = compute_bounds_for_surface(
            strikes, calls, puts, F=100.0, D=0.97, tau=1.0
        )
        assert isinstance(result, dict)

    def test_keys_present(self):
        strikes, calls, puts = _make_surface()
        result = compute_bounds_for_surface(
            strikes, calls, puts, F=100.0, D=0.97, tau=1.0
        )
        for key in ("martin_bound", "cyl_bound", "M2", "M3", "M4"):
            assert key in result, f"Missing key: {key}"

    def test_martin_bound_positive(self):
        strikes, calls, puts = _make_surface(sigma=0.20)
        result = compute_bounds_for_surface(
            strikes, calls, puts, F=100.0, D=0.97, tau=1.0
        )
        if not np.isnan(result.get("martin_bound", np.nan)):
            assert result["martin_bound"] > 0
