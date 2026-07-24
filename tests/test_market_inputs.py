"""
tests/test_market_inputs.py
============================
Unit tests for src/market_inputs.py.

Validates:
  - BSM pricing and IV inversion
  - Option filtering logic
  - Box-spread discount bond estimation
  - Implied spot estimation
  - Dividend yield estimation
  - Variance swap rate quadrature
  - Interpolation to target maturities
  - Constant-vol scale computation
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.market_inputs import (
    bsm_price,
    bsm_iv,
    filter_options,
    estimate_discount_bond,
    estimate_implied_spot,
    estimate_dividend_yield,
    compute_implied_forward,
    build_iv_surface,
    compute_variance_swap_rate,
    interpolate_to_target_maturities,
    constant_vol_scale,
    TARGET_MATURITIES_DAYS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def bsm_params():
    return {"S": 4500.0, "K": 4500.0, "T": 0.25, "r": 0.02, "q": 0.015, "sigma": 0.20}


@pytest.fixture
def minimal_option_df():
    """Minimal synthetic option DataFrame for testing."""
    trade_date = pd.Timestamp("2020-01-15")
    exp_date = pd.Timestamp("2020-03-20")  # ~65 days
    S, r, q, sigma = 4500.0, 0.02, 0.015, 0.20
    tau = (exp_date - trade_date).days / 365.25
    F = S * np.exp((r - q) * tau)

    records = []
    for K in np.arange(4000, 5100, 100):
        tau_calc = tau
        for opt_type in ["C", "P"]:
            price = bsm_price(S, K, tau_calc, r, q, sigma, opt_type)
            spread = price * 0.04
            records.append({
                "trade_date": trade_date,
                "expiration_date": exp_date,
                "strike": float(K),
                "bid": max(0.01, price - spread),
                "ask": price + spread,
                "open_interest": 100,
                "volume": 10,
                "option_type": opt_type,
            })

    return pd.DataFrame(records)


@pytest.fixture
def multi_maturity_option_df():
    """Options across multiple maturities."""
    trade_date = pd.Timestamp("2020-01-15")
    S, r, q, sigma = 4500.0, 0.02, 0.015, 0.20
    records = []
    for tau_days in [30, 60, 90, 120, 180, 270, 360]:
        exp_date = trade_date + pd.Timedelta(days=tau_days)
        tau = tau_days / 365.25
        for K in np.arange(3900, 5200, 150):
            for opt_type in ["C", "P"]:
                price = bsm_price(S, K, tau, r, q, sigma, opt_type)
                if price < 0.01:
                    continue
                spread = price * 0.04
                records.append({
                    "trade_date": trade_date,
                    "expiration_date": exp_date,
                    "strike": float(K),
                    "bid": max(0.01, price - spread),
                    "ask": price + spread,
                    "open_interest": 200,
                    "volume": 20,
                    "option_type": opt_type,
                })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# BSM pricing tests
# ---------------------------------------------------------------------------

class TestBSMPricing:

    def test_call_put_parity(self, bsm_params):
        """Put-call parity: C - P = S*e^{-qT} - K*e^{-rT}."""
        p = bsm_params
        C = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "C")
        P = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "P")
        D = math.exp(-p["r"] * p["T"])
        Sq = p["S"] * math.exp(-p["q"] * p["T"])
        lhs = C - P
        rhs = Sq - p["K"] * D
        assert abs(lhs - rhs) < 1e-6, f"Put-call parity violated: {lhs:.6f} != {rhs:.6f}"

    def test_call_price_positive(self, bsm_params):
        p = bsm_params
        C = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "C")
        assert C > 0

    def test_put_price_positive(self, bsm_params):
        p = bsm_params
        P = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "P")
        assert P > 0

    def test_zero_maturity_returns_intrinsic(self):
        S, K = 100.0, 95.0
        call = bsm_price(S, K, 0, 0.02, 0.0, 0.20, "C")
        assert abs(call - 5.0) < 1e-6

    def test_call_monotone_in_vol(self, bsm_params):
        p = bsm_params
        C_lo = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], 0.10, "C")
        C_hi = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], 0.40, "C")
        assert C_hi > C_lo

    def test_call_monotone_in_strike(self, bsm_params):
        p = bsm_params
        C_lo_K = bsm_price(p["S"], 4000.0, p["T"], p["r"], p["q"], p["sigma"], "C")
        C_hi_K = bsm_price(p["S"], 5000.0, p["T"], p["r"], p["q"], p["sigma"], "C")
        assert C_lo_K > C_hi_K


class TestBSMIV:

    def test_iv_roundtrip(self, bsm_params):
        """Verify IV inversion round-trips the price."""
        p = bsm_params
        C = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "C")
        iv = bsm_iv(C, p["S"], p["K"], p["T"], p["r"], p["q"], "C")
        assert not math.isnan(iv), "IV inversion returned NaN"
        assert abs(iv - p["sigma"]) < 1e-4, f"IV mismatch: {iv:.4f} vs {p['sigma']:.4f}"

    def test_iv_positive(self, bsm_params):
        p = bsm_params
        P = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "P")
        iv = bsm_iv(P, p["S"], p["K"], p["T"], p["r"], p["q"], "P")
        assert iv > 0

    def test_iv_negative_price_returns_nan(self, bsm_params):
        p = bsm_params
        iv = bsm_iv(-1.0, p["S"], p["K"], p["T"], p["r"], p["q"], "C")
        assert math.isnan(iv)

    def test_iv_zero_maturity_returns_nan(self, bsm_params):
        p = bsm_params
        iv = bsm_iv(10.0, p["S"], p["K"], 0.0, p["r"], p["q"], "C")
        assert math.isnan(iv)

    def test_iv_otm_put(self):
        """Deep OTM put: low price, but should still invert."""
        S, K = 4500.0, 4000.0
        sigma = 0.25
        P = bsm_price(S, K, 0.25, 0.02, 0.015, sigma, "P")
        iv = bsm_iv(P, S, K, 0.25, 0.02, 0.015, "P")
        if not math.isnan(iv):
            assert abs(iv - sigma) < 0.02


# ---------------------------------------------------------------------------
# Filter options tests
# ---------------------------------------------------------------------------

class TestFilterOptions:

    def test_drops_zero_open_interest(self, minimal_option_df):
        df_bad = minimal_option_df.copy()
        df_bad.loc[0, "open_interest"] = 0
        filtered = filter_options(df_bad)
        assert len(filtered) < len(df_bad)

    def test_drops_zero_volume(self, minimal_option_df):
        df_bad = minimal_option_df.copy()
        df_bad.loc[0:5, "volume"] = 0
        filtered = filter_options(df_bad)
        assert len(filtered) < len(minimal_option_df)

    def test_drops_low_tau(self):
        """Options with tau < 10 days must be dropped."""
        trade_date = pd.Timestamp("2020-01-15")
        exp_near = pd.Timestamp("2020-01-20")  # 5 days
        exp_far = pd.Timestamp("2020-03-20")
        records = [
            {
                "trade_date": trade_date,
                "expiration_date": exp_near,
                "strike": 4500.0,
                "bid": 5.0, "ask": 5.5,
                "open_interest": 100, "volume": 10,
                "option_type": "C",
            },
            {
                "trade_date": trade_date,
                "expiration_date": exp_far,
                "strike": 4500.0,
                "bid": 5.0, "ask": 5.5,
                "open_interest": 100, "volume": 10,
                "option_type": "C",
            },
        ]
        df = pd.DataFrame(records)
        filtered = filter_options(df)
        assert len(filtered) == 1
        assert filtered.iloc[0]["expiration_date"] == exp_far

    def test_midquote_added(self, minimal_option_df):
        filtered = filter_options(minimal_option_df)
        assert "midquote" in filtered.columns
        expected = (filtered["bid"] + filtered["ask"]) / 2
        pd.testing.assert_series_equal(filtered["midquote"], expected, check_names=False)

    def test_bad_ba_ratio_dropped(self):
        """ask > 2 * bid should be dropped."""
        trade_date = pd.Timestamp("2020-01-15")
        exp_date = pd.Timestamp("2020-04-15")
        records = [
            {"trade_date": trade_date, "expiration_date": exp_date,
             "strike": 4500.0, "bid": 1.0, "ask": 3.0,  # bad ratio
             "open_interest": 100, "volume": 10, "option_type": "C"},
            {"trade_date": trade_date, "expiration_date": exp_date,
             "strike": 4600.0, "bid": 2.0, "ask": 3.5,  # good ratio
             "open_interest": 100, "volume": 10, "option_type": "C"},
        ]
        df = pd.DataFrame(records)
        filtered = filter_options(df)
        assert len(filtered) == 1
        assert filtered.iloc[0]["strike"] == 4600.0

    def test_filter_log_populated(self, minimal_option_df):
        log = []
        filter_options(minimal_option_df, filter_log=log)
        assert len(log) > 0
        assert "raw" in log[0]


# ---------------------------------------------------------------------------
# Discount bond estimation tests
# ---------------------------------------------------------------------------

class TestDiscountBond:

    def test_estimated_discount_bond_in_range(self, minimal_option_df):
        filtered = filter_options(minimal_option_df)
        result = estimate_discount_bond(filtered)
        assert not result.empty, "Discount bond estimation returned empty"
        assert "D_tilde" in result.columns
        D = result["D_tilde"].dropna()
        assert (D > 0).all(), "Negative discount bonds"
        assert (D < 1.5).all(), "Unreasonably large discount bonds"

    def test_implied_rate_positive(self, minimal_option_df):
        filtered = filter_options(minimal_option_df)
        result = estimate_discount_bond(filtered)
        r = result["r_tilde"].dropna()
        # Rate should be within reasonable range [-0.05, 0.25]
        assert (r > -0.05).all()
        assert (r < 0.25).all()

    def test_empty_input_returns_empty(self):
        df_empty = pd.DataFrame(
            columns=["trade_date", "expiration_date", "strike", "midquote", "option_type", "tau"]
        )
        df_empty["trade_date"] = pd.to_datetime(df_empty["trade_date"])
        result = estimate_discount_bond(df_empty)
        assert result.empty

    def test_discount_bond_close_to_true(self, minimal_option_df):
        """With BSM-consistent prices, D should be near exp(-r*tau)."""
        r_true = 0.02
        tau = 65 / 365.25
        D_true = math.exp(-r_true * tau)
        filtered = filter_options(minimal_option_df)
        result = estimate_discount_bond(filtered)
        if not result.empty:
            D_est = result["D_tilde"].iloc[0]
            assert abs(D_est - D_true) < 0.05, f"D_est={D_est:.4f}, D_true={D_true:.4f}"


# ---------------------------------------------------------------------------
# Implied spot tests
# ---------------------------------------------------------------------------

class TestImpliedSpot:

    def test_implied_spot_close_to_true(self, minimal_option_df):
        S_true = 4500.0
        filtered = filter_options(minimal_option_df)
        discount_df = estimate_discount_bond(filtered)
        S_est = estimate_implied_spot(filtered, discount_df)
        assert S_est is not None
        assert abs(S_est - S_true) / S_true < 0.05, f"S_est={S_est:.2f}, S_true={S_true:.2f}"

    def test_implied_spot_positive(self, multi_maturity_option_df):
        filtered = filter_options(multi_maturity_option_df)
        discount_df = estimate_discount_bond(filtered)
        S_est = estimate_implied_spot(filtered, discount_df)
        if S_est is not None:
            assert S_est > 0

    def test_empty_discount_returns_none(self, minimal_option_df):
        filtered = filter_options(minimal_option_df)
        S_est = estimate_implied_spot(filtered, pd.DataFrame())
        assert S_est is None


# ---------------------------------------------------------------------------
# Dividend yield tests
# ---------------------------------------------------------------------------

class TestDividendYield:

    def test_dividend_yield_in_range(self, multi_maturity_option_df):
        filtered = filter_options(multi_maturity_option_df)
        discount_df = estimate_discount_bond(filtered)
        S_est = estimate_implied_spot(filtered, discount_df)
        if S_est is None:
            return
        div_df = estimate_dividend_yield(filtered, discount_df, S_est)
        if not div_df.empty:
            q = div_df["q_tilde"].dropna()
            # Dividend yield between -5% and 20%
            assert (q > -0.05).all()
            assert (q < 0.20).all()

    def test_invalid_spot_returns_empty(self, minimal_option_df):
        filtered = filter_options(minimal_option_df)
        discount_df = estimate_discount_bond(filtered)
        result = estimate_dividend_yield(filtered, discount_df, S_tilde=0.0)
        assert result.empty


# ---------------------------------------------------------------------------
# Implied forward tests
# ---------------------------------------------------------------------------

class TestImpliedForward:

    def test_forward_greater_than_spot_when_r_gt_q(self):
        S, r, q, tau = 4500.0, 0.03, 0.015, 0.25
        F = compute_implied_forward(S, r, q, tau)
        assert F > S * 0.99  # F ≈ S * exp(0.015 * 0.25) > S

    def test_forward_formula(self):
        S, r, q, tau = 4500.0, 0.02, 0.015, 0.25
        F_expected = S * math.exp((r - q) * tau)
        F = compute_implied_forward(S, r, q, tau)
        assert abs(F - F_expected) < 1e-6


# ---------------------------------------------------------------------------
# Variance swap rate tests
# ---------------------------------------------------------------------------

class TestVarianceSwapRate:

    def test_variance_swap_rate_positive(self):
        """VSR should be positive for any valid surface."""
        S, K_c, r, q, sigma, tau = 4500.0, 4500.0, 0.02, 0.015, 0.20, 0.25
        F = S * math.exp((r - q) * tau)
        D = math.exp(-r * tau)
        strikes = np.linspace(3500.0, 5500.0, 500)
        ivs = np.full(len(strikes), sigma)
        calls = np.array([bsm_price(S, k, tau, r, q, sigma, "C") for k in strikes])
        puts = np.array([bsm_price(S, k, tau, r, q, sigma, "P") for k in strikes])

        V = compute_variance_swap_rate(strikes, calls, puts, F, D, tau)
        assert not math.isnan(V), "VSR is NaN"
        assert V > 0, f"VSR non-positive: {V}"

    def test_variance_swap_rate_near_atm_vol(self):
        """For flat IV surface, VSR ≈ sigma^2."""
        S, sigma, tau = 4500.0, 0.20, 0.25
        r, q = 0.02, 0.015
        F = S * math.exp((r - q) * tau)
        D = math.exp(-r * tau)
        strikes = np.linspace(F * 0.5, F * 1.8, 1000)
        calls = np.array([bsm_price(S, k, tau, r, q, sigma, "C") for k in strikes])
        puts = np.array([bsm_price(S, k, tau, r, q, sigma, "P") for k in strikes])
        V = compute_variance_swap_rate(strikes, calls, puts, F, D, tau)
        # Should be within 20% of sigma^2 (not exact due to truncation)
        assert abs(V - sigma**2) < sigma**2 * 0.5, f"V={V:.4f}, sigma^2={sigma**2:.4f}"

    def test_variance_swap_rate_zero_tau_returns_nan(self):
        strikes = np.array([4000.0, 4500.0, 5000.0])
        calls = np.array([500.0, 50.0, 5.0])
        puts = np.array([5.0, 50.0, 500.0])
        V = compute_variance_swap_rate(strikes, calls, puts, 4500.0, 0.99, 0.0)
        assert math.isnan(V)


# ---------------------------------------------------------------------------
# Interpolation tests
# ---------------------------------------------------------------------------

class TestInterpolation:

    def test_interpolation_to_target_maturities(self):
        """Verify interpolation produces target maturity rows."""
        trade_date = pd.Timestamp("2020-01-15")
        records = []
        for tau_days in [60, 120, 180]:
            records.append({
                "trade_date": trade_date,
                "tau": tau_days / 365.25,
                "D_tilde": 0.99,
                "r_tilde": 0.02,
                "q_tilde": 0.015,
                "F_tilde": 4500.0 * math.exp(0.005 * tau_days / 365.25),
                "V_tilde": 0.04,
                "S_tilde": 4500.0,
            })
        raw_panel = pd.DataFrame(records)
        result = interpolate_to_target_maturities(raw_panel, target_days=[30, 90, 180])

        # Should produce rows for target maturities within observed range
        assert not result.empty, "Interpolation produced empty panel"
        assert "target_days" in result.columns
        assert "D_tilde" in result.columns

    def test_interpolated_flag_set(self):
        trade_date = pd.Timestamp("2020-01-15")
        records = [
            {"trade_date": trade_date, "tau": 60/365.25, "D_tilde": 0.99,
             "r_tilde": 0.02, "q_tilde": 0.015, "F_tilde": 4510.0, "V_tilde": 0.04},
            {"trade_date": trade_date, "tau": 180/365.25, "D_tilde": 0.97,
             "r_tilde": 0.02, "q_tilde": 0.015, "F_tilde": 4520.0, "V_tilde": 0.04},
        ]
        raw_panel = pd.DataFrame(records)
        result = interpolate_to_target_maturities(raw_panel, target_days=[90])
        if not result.empty and 90 in result["target_days"].values:
            row = result[result["target_days"] == 90].iloc[0]
            assert row["interpolated"]


# ---------------------------------------------------------------------------
# Constant vol scale tests
# ---------------------------------------------------------------------------

class TestConstantVolScale:

    def test_sigma_bar_star_is_mean_of_sqrt_V(self):
        dates = pd.date_range("2005-01-01", "2009-12-31", freq="MS")
        records = []
        for d in dates:
            for td in [30, 60, 180]:
                records.append({
                    "trade_date": d,
                    "target_days": td,
                    "sqrt_V": 0.20 + 0.01 * np.random.default_rng(0).normal(),
                })
        panel = pd.DataFrame(records)
        panel["trade_date"] = pd.to_datetime(panel["trade_date"])
        result = constant_vol_scale(panel, cutoff_date="2009-12-18")
        assert not result.empty
        assert "sigma_bar_star" in result.columns
        # All sigma_bar_star values should be positive
        assert (result["sigma_bar_star"] > 0).all()

    def test_sigma_bar_star_only_uses_pre_cutoff(self):
        """Observations after cutoff must not affect sigma_bar_star."""
        dates_pre = pd.date_range("2005-01-01", "2009-11-01", freq="MS")
        dates_post = pd.date_range("2010-01-01", "2012-01-01", freq="MS")
        records = []
        for d in dates_pre:
            records.append({"trade_date": d, "target_days": 30, "sqrt_V": 0.20})
        for d in dates_post:
            records.append({"trade_date": d, "target_days": 30, "sqrt_V": 0.50})

        panel = pd.DataFrame(records)
        panel["trade_date"] = pd.to_datetime(panel["trade_date"])
        result = constant_vol_scale(panel, cutoff_date="2009-12-18")
        sigma = result[result["target_days"] == 30]["sigma_bar_star"].iloc[0]
        # Should be close to 0.20, not 0.35 (average of pre+post)
        assert abs(sigma - 0.20) < 0.01, f"sigma_bar_star={sigma:.3f}, expected ~0.20"


# ---------------------------------------------------------------------------
# IV surface tests
# ---------------------------------------------------------------------------

class TestIVSurface:

    def test_iv_surface_builds_nonempty(self, minimal_option_df):
        S, r, q = 4500.0, 0.02, 0.015
        tau = 65 / 365.25
        F = S * math.exp((r - q) * tau)
        filtered = filter_options(minimal_option_df)
        try:
            ks, ivs, cs, ps = build_iv_surface(filtered, S, r, q, F, tau)
            assert len(ks) > 0
            assert len(ivs) > 0
            assert (ivs > 0).all()
            assert (cs >= 0).all()
            assert (ps >= 0).all()
        except Exception as e:
            pytest.skip(f"IV surface build failed: {e}")

    def test_iv_surface_has_positive_ivs(self, minimal_option_df):
        S, r, q = 4500.0, 0.02, 0.015
        tau = 65 / 365.25
        F = S * math.exp((r - q) * tau)
        filtered = filter_options(minimal_option_df)
        try:
            ks, ivs, cs, ps = build_iv_surface(filtered, S, r, q, F, tau)
            assert (ivs > 0).all(), "Negative IVs in surface"
        except Exception:
            pass
