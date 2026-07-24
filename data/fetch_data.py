"""
Data fetching module using Massive REST API.

Provides SPX index level data via Massive RESTClient. For SPX options
(OptionMetrics-style historical data), a synthetic fallback is provided
when real data is unavailable.

Authentication: set MASSIVE_API_KEY environment variable.
"""

import os
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Massive API: SPX index daily bars
# ---------------------------------------------------------------------------

def fetch_spx_index(
    from_date: str = "1996-01-01",
    to_date: str = "2023-02-28",
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch SPX index daily closing prices from Massive API.

    Parameters
    ----------
    from_date : str
        Start date in YYYY-MM-DD format.
    to_date : str
        End date in YYYY-MM-DD format.
    api_key : str, optional
        Massive API key. Defaults to MASSIVE_API_KEY env var.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [date, close] for the SPX index,
        indexed by date (UTC-aware).
    """
    key = api_key or os.getenv("MASSIVE_API_KEY", "")
    if not key:
        logger.warning("MASSIVE_API_KEY not set; using synthetic SPX path.")
        return _synthetic_spx(from_date, to_date)

    try:
        from massive import RESTClient  # type: ignore

        client = RESTClient(api_key=key)
        ticker = "SPX"

        aggs = []
        for a in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=from_date,
            to=to_date,
            limit=50000,
        ):
            aggs.append(a)

        if not aggs:
            logger.warning("No SPX aggs returned from Massive; using synthetic.")
            return _synthetic_spx(from_date, to_date)

        rows = [
            {"date": pd.Timestamp(a.timestamp, unit="ms", tz="UTC"), "close": a.close}
            for a in aggs
        ]
        df = pd.DataFrame(rows).set_index("date").sort_index()
        logger.info(f"Fetched {len(df)} SPX daily bars from Massive.")
        return df

    except Exception as exc:
        logger.warning(f"Massive fetch failed ({exc}); using synthetic SPX.")
        return _synthetic_spx(from_date, to_date)


def _synthetic_spx(from_date: str, to_date: str) -> pd.DataFrame:
    """Generate a synthetic SPX price path for fallback."""
    dates = pd.bdate_range(from_date, to_date)
    rng = np.random.default_rng(0)
    daily_ret = rng.normal(0.0003, 0.012, len(dates))
    prices = 450.0 * np.exp(np.cumsum(daily_ret))
    df = pd.DataFrame({"close": prices}, index=dates)
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Load option data: real or synthetic
# ---------------------------------------------------------------------------

def load_spx_options(
    source: str = "synthetic",
    path: Optional[str] = None,
    start_date: str = "1996-01-01",
    end_date: str = "2023-02-28",
    seed: int = 42,
) -> pd.DataFrame:
    """Load SPX option data from a file or generate synthetic data.

    Parameters
    ----------
    source : str
        'file' to load from CSV at ``path``, 'synthetic' to generate.
    path : str, optional
        CSV file path when source='file'.
    start_date : str
        Start date for synthetic generation.
    end_date : str
        End date for synthetic generation.
    seed : int
        Random seed for synthetic generator.

    Returns
    -------
    pd.DataFrame
        Option panel with at minimum:
        trade_date, expiration_date, strike, bid, ask,
        open_interest, volume, option_type.
    """
    if source == "file" and path is not None:
        df = pd.read_csv(path, parse_dates=["trade_date", "expiration_date"])
        logger.info(f"Loaded {len(df):,} options from {path}.")
        return df

    logger.info("Using synthetic SPX option data.")
    from data.generate_synthetic import generate_synthetic_spx_options

    return generate_synthetic_spx_options(
        start_date=start_date,
        end_date=end_date,
        seed=seed,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    spx = fetch_spx_index("2020-01-01", "2020-12-31")
    print(spx.tail())
    opts = load_spx_options(source="synthetic", start_date="2020-01-01", end_date="2020-06-30")
    print(opts.head())
    print(f"Options shape: {opts.shape}")
