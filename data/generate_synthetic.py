"""
Synthetic SPX option data generator.

Produces a realistic option panel in the OptionMetrics schema using
Black-Scholes-Merton pricing with a simple parametric IV smile/skew.
Used for testing and demonstration when real OptionMetrics data is unavailable.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Optional


# ---------------------------------------------------------------------------
# Black-Scholes-Merton pricing
# ---------------------------------------------------------------------------

def bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    """Compute BSM option price.

    Parameters
    ----------
    S : float
        Spot price.
    K : float
        Strike price.
    T : float
        Time to maturity in years.
    r : float
        Continuously compounded risk-free rate.
    q : float
        Continuously compounded dividend yield.
    sigma : float
        Implied volatility.
    option_type : str
        'C' for call, 'P' for put.

    Returns
    -------
    float
        Option price.
    """
    if T <= 0:
        intrinsic = max(0.0, S - K) if option_type == "C" else max(0.0, K - S)
        return intrinsic

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "C":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    return max(price, 0.0)


# ---------------------------------------------------------------------------
# Parametric IV smile: cubic in log-moneyness
# ---------------------------------------------------------------------------

def skew_iv(
    log_moneyness: float,
    atm_vol: float,
    skew: float = -0.10,
    smile: float = 0.05,
) -> float:
    """Return smile-adjusted implied volatility.

    Uses a simple quadratic approximation:
        IV(k) = atm_vol + skew * k + smile * k^2
    where k = log(K/F).

    Parameters
    ----------
    log_moneyness : float
        log(K/F).
    atm_vol : float
        At-the-money implied volatility.
    skew : float
        Slope of the skew.
    smile : float
        Curvature (smile).

    Returns
    -------
    float
        Adjusted IV.
    """
    iv = atm_vol + skew * log_moneyness + smile * log_moneyness**2
    return max(iv, 0.01)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_synthetic_spx_options(
    start_date: str = "2009-12-18",
    end_date: str = "2023-02-28",
    freq: str = "MS",
    spot_0: float = 1500.0,
    r: float = 0.02,
    q: float = 0.015,
    atm_vol: float = 0.18,
    seed: int = 42,
    target_maturities_days: Optional[list] = None,
) -> pd.DataFrame:
    """Generate a synthetic SPX option panel.

    Produces a DataFrame with one row per (trade_date, expiration_date,
    strike, option_type) combination, mimicking OptionMetrics format.

    Parameters
    ----------
    start_date : str
        First trade date.
    end_date : str
        Last trade date.
    freq : str
        Frequency of trade dates. Default monthly start.
    spot_0 : float
        Initial spot level.
    r : float
        Continuously compounded risk-free rate (constant).
    q : float
        Continuously compounded dividend yield (constant).
    atm_vol : float
        ATM implied volatility level.
    seed : int
        Random seed.
    target_maturities_days : list, optional
        Calendar days to target maturities. Defaults to [30,60,90,120,180,270,360].

    Returns
    -------
    pd.DataFrame
        Option panel with columns:
        trade_date, expiration_date, strike, bid, ask,
        open_interest, volume, option_type, spx_level.
    """
    rng = np.random.default_rng(seed)

    if target_maturities_days is None:
        target_maturities_days = [30, 60, 90, 120, 180, 270, 360]

    trade_dates = pd.date_range(start_date, end_date, freq=freq)

    records = []

    # Simulate a simple random walk for spot
    n_dates = len(trade_dates)
    dt = 1 / 252
    daily_vol = atm_vol * np.sqrt(dt)
    log_spot_path = np.cumsum(
        rng.normal((r - q - 0.5 * atm_vol**2) * dt, daily_vol, n_dates)
    )
    spot_path = spot_0 * np.exp(log_spot_path)

    for i, trade_date in enumerate(trade_dates):
        S = spot_path[i]

        for mat_days in target_maturities_days:
            exp_date = trade_date + pd.Timedelta(days=mat_days)
            tau = mat_days / 365.25

            # Introduce mild vol randomness by maturity
            vol_adj = rng.normal(0, 0.01)
            atm_vol_t = max(0.05, atm_vol + vol_adj + 0.02 * (1 - np.exp(-tau)))

            F = S * np.exp((r - q) * tau)

            # Strike grid: log-moneyness from -0.4 to +0.3 in steps of 0.025
            log_moneyness_grid = np.arange(-0.40, 0.31, 0.025)
            strikes = np.round(F * np.exp(log_moneyness_grid), -1).astype(int)
            strikes = np.unique(strikes)

            for K in strikes:
                if K <= 0:
                    continue
                lm = np.log(K / F)
                iv = skew_iv(lm, atm_vol_t)

                call_price = bsm_price(S, K, tau, r, q, iv, "C")
                put_price = bsm_price(S, K, tau, r, q, iv, "P")

                spread_frac = 0.03 + 0.01 * abs(lm)

                for opt_type, mid in [("C", call_price), ("P", put_price)]:
                    half_spread = max(0.05, mid * spread_frac / 2)
                    bid = max(0.0, mid - half_spread)
                    ask = mid + half_spread

                    oi = int(rng.integers(100, 5000))
                    vol_rng = int(rng.integers(10, 500))

                    records.append(
                        {
                            "trade_date": trade_date.date(),
                            "expiration_date": exp_date.date(),
                            "strike": float(K),
                            "bid": round(bid, 4),
                            "ask": round(ask, 4),
                            "open_interest": oi,
                            "volume": vol_rng,
                            "option_type": opt_type,
                            "spx_level": round(S, 4),
                        }
                    )

    df = pd.DataFrame(records)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["expiration_date"] = pd.to_datetime(df["expiration_date"])
    return df


def generate_synthetic_spx_levels(
    start_date: str = "1996-01-01",
    end_date: str = "2023-02-28",
    spot_0: float = 450.0,
    r: float = 0.02,
    q: float = 0.015,
    atm_vol: float = 0.18,
    seed: int = 42,
) -> pd.Series:
    """Generate a synthetic SPX daily closing price series.

    Parameters
    ----------
    start_date : str
    end_date : str
    spot_0 : float
        Initial spot level.
    r, q, atm_vol : float
        Drift/vol parameters.
    seed : int

    Returns
    -------
    pd.Series
        Daily SPX prices indexed by business date.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, end_date)
    dt = 1.0 / 252
    daily_vol = atm_vol * np.sqrt(dt)
    log_ret = rng.normal((r - q - 0.5 * atm_vol**2) * dt, daily_vol, len(dates))
    prices = spot_0 * np.exp(np.cumsum(log_ret))
    return pd.Series(prices, index=dates, name="SPX")


if __name__ == "__main__":
    df = generate_synthetic_spx_options(
        start_date="2009-12-18",
        end_date="2023-02-28",
    )
    print(f"Generated {len(df):,} option records across {df['trade_date'].nunique()} dates")
    print(df.head())
