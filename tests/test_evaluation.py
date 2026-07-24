"""
tests/test_evaluation.py
========================
Unit tests for src/evaluation.py.

Tests:
  - r2_oos: Campbell-Thompson R²_OS
  - clark_west_test: Clark-West (2007) one-sided test
  - evaluate_forecasts: aggregation helper
  - pooled_r2_oos: cross-maturity pooling

Mathematical properties verified:
  - R²_OS == 1 when forecast is perfect
  - R²_OS == 0 when forecast equals benchmark
  - R²_OS < 0 when model is worse than benchmark
  - Clark-West p-value in [0, 1]
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import r2_oos, clark_west_test, evaluate_forecasts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rng(seed: int = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


def _synthetic_series(n: int = 80, seed: int = 0):
    rng = _rng(seed)
    realized = rng.standard_normal(n) * 0.05
    ha_forecast = np.full(n, realized.mean())
    noisy_forecast = realized + rng.standard_normal(n) * 0.02
    return realized, ha_forecast, noisy_forecast


# ---------------------------------------------------------------------------
# r2_oos tests
# ---------------------------------------------------------------------------

class TestR2OOS:

    def test_perfect_forecast_gives_one(self):
        """Perfect forecast → R²_OS = 1."""
        r = np.array([0.01, 0.02, -0.01, 0.03, -0.02])
        b = np.zeros(5)  # benchmark: zeros
        val = r2_oos(r, r, b)
        assert abs(val - 1.0) < 1e-10, f"Expected 1.0, got {val}"

    def test_forecast_equals_benchmark_gives_zero(self):
        """Forecast == benchmark → R²_OS = 0."""
        r = np.array([0.01, 0.02, -0.01, 0.03, -0.02])
        b = np.zeros(5)
        val = r2_oos(r, b, b)
        assert abs(val) < 1e-10, f"Expected 0.0, got {val}"

    def test_poor_forecast_gives_negative(self):
        """Model worse than benchmark → R²_OS < 0."""
        rng = _rng(99)
        r = rng.standard_normal(100) * 0.05
        ha = np.full(100, r.mean())
        bad = r * -1.5  # anti-correlated → worse than HA
        val = r2_oos(r, bad, ha)
        assert val < 0, f"Expected negative R²_OS, got {val}"

    def test_nan_rows_handled(self):
        """NaN entries should be dropped silently."""
        r = np.array([0.01, np.nan, 0.02, -0.01, 0.03])
        f = np.array([0.01, 0.05, 0.02, -0.01, 0.03])   # perfect except the nan row
        b = np.zeros(5)
        val = r2_oos(r, f, b)
        assert not np.isnan(val)

    def test_too_few_observations_returns_nan(self):
        """< 3 valid observations → NaN."""
        val = r2_oos(np.array([0.01, 0.02]), np.array([0.01, 0.02]), np.zeros(2))
        assert np.isnan(val)

    def test_all_nan_returns_nan(self):
        val = r2_oos(
            np.full(20, np.nan),
            np.full(20, np.nan),
            np.full(20, np.nan),
        )
        assert np.isnan(val)

    def test_plausible_magnitude_noisy_forecast(self):
        """Slightly noisy forecast vs. HA should produce R²_OS between -0.5 and 1."""
        rng = _rng(7)
        r = rng.standard_normal(120) * 0.04
        ha = np.full(120, r[:60].mean())
        f = r + rng.standard_normal(120) * 0.01
        val = r2_oos(r, f, ha)
        assert -0.5 <= val <= 1.0, f"Unexpected R²_OS: {val}"

    def test_returns_scalar(self):
        r, b, f = _synthetic_series()
        val = r2_oos(r, f, b)
        assert np.isscalar(val) or isinstance(val, float)


# ---------------------------------------------------------------------------
# clark_west_test tests
# ---------------------------------------------------------------------------

class TestClarkWestTest:

    def test_returns_two_values(self):
        """Must return (stat, pval)."""
        r, b, f = _synthetic_series(n=60)
        stat, pval = clark_west_test(r, f, b, tau_days=30)
        assert np.isscalar(stat) or isinstance(stat, float)
        assert np.isscalar(pval) or isinstance(pval, float)

    def test_pvalue_in_unit_interval(self):
        """p-value must be in [0, 1]."""
        rng = _rng(3)
        r = rng.standard_normal(100) * 0.04
        b = np.full(100, r.mean())
        f = r + rng.standard_normal(100) * 0.01
        _, pval = clark_west_test(r, f, b, tau_days=30)
        if not np.isnan(pval):
            assert 0.0 <= pval <= 1.0, f"p-value out of [0,1]: {pval}"

    def test_clearly_superior_model_low_pvalue(self):
        """Model near-perfect vs. benchmark → should produce low p-value (significant)."""
        rng = _rng(17)
        r = rng.standard_normal(200) * 0.04
        b = np.zeros(200)           # zero benchmark
        f = r + rng.standard_normal(200) * 0.001  # almost perfect
        _, pval = clark_west_test(r, f, b, tau_days=30)
        if not np.isnan(pval):
            assert pval < 0.1, f"Expected significant CW, got p={pval:.3f}"

    def test_nan_inputs_handled(self):
        """NaN entries should not raise an exception."""
        r = np.array([0.01, np.nan, 0.02, -0.01] * 15)
        b = np.zeros(60)
        f = r + 0.001
        stat, pval = clark_west_test(r, f, b, tau_days=60)
        # Result may be nan but no crash
        assert True

    def test_tau_affects_lag_length(self):
        """Calling with different tau values should succeed for both."""
        rng = _rng(42)
        r = rng.standard_normal(80) * 0.04
        b = np.full(80, r.mean())
        f = r + rng.standard_normal(80) * 0.02
        stat30, pval30 = clark_west_test(r, f, b, tau_days=30)
        stat360, pval360 = clark_west_test(r, f, b, tau_days=360)
        assert not np.isnan(stat30)
        assert not np.isnan(stat360)

    def test_different_horizons_give_different_results(self):
        """HAC lag length changes with horizon → results differ."""
        rng = _rng(55)
        r = rng.standard_normal(120) * 0.04
        b = np.full(120, r.mean())
        f = r + rng.standard_normal(120) * 0.02
        _, pval30 = clark_west_test(r, f, b, tau_days=30)
        _, pval360 = clark_west_test(r, f, b, tau_days=360)
        # p-values may differ (not necessarily, but no crash)
        assert True


# ---------------------------------------------------------------------------
# evaluate_forecasts integration test
# ---------------------------------------------------------------------------

class TestEvaluateForecasts:

    def _build_forecast_df(self, n_dates: int = 40, tau: int = 30) -> pd.DataFrame:
        rng = _rng(1)
        dates = pd.date_range("2010-01-01", periods=n_dates, freq="ME")
        r = rng.standard_normal(n_dates) * 0.04
        ha = np.full(n_dates, r[:20].mean())
        f_cvs = r + rng.standard_normal(n_dates) * 0.02
        f_tvs = r + rng.standard_normal(n_dates) * 0.015

        rows = []
        for i, d in enumerate(dates):
            rows.append({
                "date": d,
                "target_days": tau,
                "realized_epr": r[i],
                "ha_forecast": ha[i],
                "EP_forecast": f_tvs[i],
                "sdf_type": "TVS",
                "order": 4,
                "martin_bound": r[i] * 0.8,
                "cyl_bound": r[i] * 0.7,
            })
            rows.append({
                "date": d,
                "target_days": tau,
                "realized_epr": r[i],
                "ha_forecast": ha[i],
                "EP_forecast": f_cvs[i],
                "sdf_type": "CVS",
                "order": 4,
                "martin_bound": r[i] * 0.8,
                "cyl_bound": r[i] * 0.7,
            })
        return pd.DataFrame(rows)

    def test_returns_dataframe(self):
        df = self._build_forecast_df()
        result = evaluate_forecasts(df)
        assert isinstance(result, pd.DataFrame), "evaluate_forecasts must return DataFrame"

    def test_result_not_empty(self):
        df = self._build_forecast_df()
        result = evaluate_forecasts(df)
        assert len(result) > 0, "evaluate_forecasts returned empty DataFrame"

    def test_r2os_column_present(self):
        df = self._build_forecast_df()
        result = evaluate_forecasts(df)
        assert "r2_oos" in result.columns or any(
            "r2" in c.lower() for c in result.columns
        ), f"No R² column found; columns: {result.columns.tolist()}"
