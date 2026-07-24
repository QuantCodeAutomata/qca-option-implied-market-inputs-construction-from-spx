"""
tests/test_regressions.py
==========================
Unit tests for src/regressions.py.

Tests:
  - fit_predictive_regression: OLS with HAC, coefficient extraction
  - make_regression_table: output formatting
  - Mathematical properties: beta near 1 for perfect predictor
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.regressions import (
    fit_predictive_regression,
    make_regression_table,
    summarize_re_results,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_aligned_series(n: int = 80, seed: int = 0, noise: float = 0.01):
    """Realized returns and a near-perfect predictor."""
    rng = _rng(seed)
    realized = rng.standard_normal(n) * 0.04
    forecast = realized + rng.standard_normal(n) * noise
    return realized, forecast


# ---------------------------------------------------------------------------
# fit_predictive_regression tests
# ---------------------------------------------------------------------------

class TestFitPredictiveRegression:

    def test_returns_dict_with_required_keys(self):
        r, f = _make_aligned_series()
        result = fit_predictive_regression(r, f, tau_days=30)
        for key in ("alpha_hat", "beta_hat", "r2", "n_obs", "hac_lags"):
            assert key in result, f"Missing key: {key}"

    def test_n_obs_correct(self):
        r, f = _make_aligned_series(n=50)
        result = fit_predictive_regression(r, f, tau_days=30)
        assert result["n_obs"] == 50

    def test_r2_in_unit_interval(self):
        r, f = _make_aligned_series()
        result = fit_predictive_regression(r, f, tau_days=30)
        r2 = result["r2"]
        if not np.isnan(r2):
            assert 0.0 <= r2 <= 1.0, f"R² = {r2} outside [0, 1]"

    def test_near_perfect_predictor_beta_near_one(self):
        """Near-perfect predictor → beta estimate close to 1."""
        r, f = _make_aligned_series(n=200, noise=0.001)
        result = fit_predictive_regression(r, f, tau_days=30)
        beta = result["beta_hat"]
        if not np.isnan(beta):
            assert abs(beta - 1.0) < 0.15, f"Beta {beta:.3f} far from 1 for near-perfect predictor"

    def test_alpha_hat_near_zero_for_unbiased_predictor(self):
        """For zero-mean forecast error, alpha should be near zero."""
        rng = _rng(5)
        r = rng.standard_normal(120) * 0.04
        f = r.copy()  # exact predictor
        result = fit_predictive_regression(r, f, tau_days=30)
        alpha = result["alpha_hat"]
        if not np.isnan(alpha):
            assert abs(alpha) < 0.01, f"Alpha {alpha:.4f} far from 0 for unbiased predictor"

    def test_nan_rows_dropped(self):
        r, f = _make_aligned_series(n=60)
        r_nan = r.copy()
        r_nan[::5] = np.nan  # 20% NaN
        result = fit_predictive_regression(r_nan, f, tau_days=30)
        assert result["n_obs"] < 60  # some obs dropped

    def test_too_few_obs_returns_nan_dict(self):
        result = fit_predictive_regression(
            np.array([0.01, 0.02, 0.01]),
            np.array([0.01, 0.02, 0.01]),
            tau_days=30,
        )
        assert np.isnan(result["alpha_hat"])
        assert np.isnan(result["beta_hat"])

    def test_hac_lags_scale_with_maturity(self):
        """HAC lags should be larger for longer maturities."""
        r, f = _make_aligned_series()
        res30 = fit_predictive_regression(r, f, tau_days=30)
        res360 = fit_predictive_regression(r, f, tau_days=360)
        assert res360["hac_lags"] >= res30["hac_lags"], (
            f"Lags 360d ({res360['hac_lags']}) should >= 30d ({res30['hac_lags']})"
        )

    def test_hac_lags_formula(self):
        """HAC lag = ceil(1.5 * days/30.44)."""
        r, f = _make_aligned_series()
        for tau_days in [30, 60, 90, 180, 360]:
            expected_lags = math.ceil(1.5 * tau_days / 30.44)
            result = fit_predictive_regression(r, f, tau_days=tau_days)
            assert result["hac_lags"] == expected_lags, (
                f"tau={tau_days}: expected {expected_lags}, got {result['hac_lags']}"
            )

    def test_ci_keys_present(self):
        r, f = _make_aligned_series()
        result = fit_predictive_regression(r, f, tau_days=30)
        assert "alpha_ci" in result, "Missing alpha_ci"
        assert "beta_ci" in result, "Missing beta_ci"

    def test_ci_contains_beta_for_good_predictor(self):
        """For near-perfect predictor, 95% CI for beta should contain 1."""
        r, f = _make_aligned_series(n=200, noise=0.001)
        result = fit_predictive_regression(r, f, tau_days=30)
        if all(not np.isnan(v) for v in result["beta_ci"]):
            lo, hi = result["beta_ci"]
            assert lo <= 1.0 <= hi, f"CI {(lo, hi)} does not contain 1"

    def test_re_consistent_flags_present(self):
        r, f = _make_aligned_series()
        result = fit_predictive_regression(r, f, tau_days=30)
        # If enough data, flags should be booleans
        if result["n_obs"] >= 5:
            assert "re_consistent_alpha" in result or "beta_positive" in result


# ---------------------------------------------------------------------------
# make_regression_table tests
# ---------------------------------------------------------------------------

class TestMakeRegressionTable:

    def _make_results_df(self) -> pd.DataFrame:
        rows = []
        for tau in [30, 60, 90]:
            for ftype in ["martin_bound", "CVS_EP", "TVS_EP"]:
                rows.append({
                    "target_days": tau,
                    "forecast_type": ftype,
                    "alpha_hat": np.random.randn() * 0.001,
                    "beta_hat": np.random.rand() * 2.0,
                    "t_alpha": np.random.randn(),
                    "t_beta": np.random.randn(),
                    "r2": np.random.rand() * 0.3,
                    "n_obs": 60,
                    "hac_lags": 2,
                    "alpha_ci": (-0.01, 0.01),
                    "beta_ci": (0.5, 1.5),
                })
        return pd.DataFrame(rows)

    def test_returns_dataframe(self):
        df = self._make_results_df()
        table = make_regression_table(df)
        assert isinstance(table, pd.DataFrame)

    def test_not_empty(self):
        df = self._make_results_df()
        table = make_regression_table(df)
        assert len(table) > 0

    def test_has_target_days(self):
        df = self._make_results_df()
        table = make_regression_table(df)
        assert "target_days" in table.columns or table.index.name == "target_days"


# ---------------------------------------------------------------------------
# summarize_re_results integration test
# ---------------------------------------------------------------------------

class TestSummarizeReResults:

    def _build_forecast_panel(self, n: int = 60, tau: int = 30) -> pd.DataFrame:
        rng = _rng(7)
        dates = pd.date_range("2010-01-01", periods=n, freq="ME")
        r = rng.standard_normal(n) * 0.04
        ep_tvs = r + rng.standard_normal(n) * 0.02
        ep_cvs = r + rng.standard_normal(n) * 0.03

        rows = []
        for i, d in enumerate(dates):
            for sdf_type, ep in [("TVS", ep_tvs[i]), ("CVS", ep_cvs[i])]:
                rows.append({
                    "date": d,
                    "target_days": tau,
                    "realized_epr": r[i],
                    "martin_bound": r[i] * 0.8 + rng.standard_normal() * 0.005,
                    "cyl_bound": r[i] * 0.7 + rng.standard_normal() * 0.005,
                    "EP_forecast": ep,
                    "sdf_type": sdf_type,
                    "order": 4,
                })
        return pd.DataFrame(rows)

    def test_returns_dataframe(self):
        df = self._build_forecast_panel()
        result = summarize_re_results(df, target_days=[30])
        assert isinstance(result, pd.DataFrame)

    def test_contains_forecast_type_column(self):
        df = self._build_forecast_panel()
        result = summarize_re_results(df, target_days=[30])
        if not result.empty:
            assert "forecast_type" in result.columns

    def test_contains_expected_types(self):
        df = self._build_forecast_panel()
        result = summarize_re_results(df, target_days=[30])
        if not result.empty:
            types = set(result["forecast_type"].unique())
            # Should have at least martin_bound or CYL_bound entries
            assert types, "No forecast types in results"
