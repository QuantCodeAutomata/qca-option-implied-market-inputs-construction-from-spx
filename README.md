# Option-Implied Market Inputs Construction from SPX Options

This repository reproduces the methodology from the paper on option-implied stochastic discount factors and equity premium forecasting using S&P 500 index options.

## Overview

Five experiments are implemented:

| Experiment | Title |
|-----------|-------|
| exp_1 | Option-Implied Market Inputs Construction (discount bonds, rates, spot, dividend yields, forwards, variance swaps) |
| exp_2 | Cross-Sectional Estimation of Option-Implied Stochastic Discount Factors |
| exp_3 | Out-of-Sample Equity Premium Forecasting from Option-Implied SDFs |
| exp_4 | Rational-Expectations Consistency of Equity Premium Forecasts |
| exp_5 | Theoretical Hump-Generation via Two-State Volatility Mixture |

## Repository Structure

```
├── data/               # Data loading and synthetic generation
│   ├── fetch_data.py   # Massive API + synthetic data loader
│   └── generate_synthetic.py
├── src/                # Core implementation
│   ├── market_inputs.py     # exp_1: option-implied state variables
│   ├── sdf_estimation.py    # exp_2: HJ-distance SDF estimation
│   ├── bounds.py            # exp_3: Martin and CYL lower bounds
│   ├── recursive_forecast.py # exp_3: recursive forecasting
│   ├── evaluation.py        # exp_3: R²_OS and Clark-West tests
│   ├── regressions.py       # exp_4: predictive regressions
│   └── theoretical_sdf.py  # exp_5: two-state volatility mixture
├── exp/                # Experiment runner scripts
│   ├── run_exp1.py
│   ├── run_exp2.py
│   ├── run_exp3.py
│   ├── run_exp4.py
│   └── run_exp5.py
├── tests/              # pytest tests
├── results/            # Artifacts and RESULTS.md
│   └── RESULTS.md
└── requirements.txt
```

## Data Requirements

The full replication uses **OptionMetrics** SPX index options (1996–2023), a commercial database. The code is structured to accept a DataFrame with columns:

- `trade_date`, `expiration_date`, `strike`, `bid`, `ask`, `open_interest`, `volume`, `option_type` (`C`/`P`)

For demonstration and testing, a synthetic data generator (`data/generate_synthetic.py`) is provided that creates option panels with realistic properties.

**Massive API**: The `data/fetch_data.py` module includes stubs for fetching SPX-level index data via the Massive REST API.

## Setup

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Exp 1: Construct market inputs
python exp/run_exp1.py

# Exp 2: Estimate SDFs
python exp/run_exp2.py

# Exp 3: Out-of-sample forecasting
python exp/run_exp3.py

# Exp 4: Rational-expectations tests
python exp/run_exp4.py

# Exp 5: Theoretical illustration
python exp/run_exp5.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Environment Variable

```bash
export MASSIVE_API_KEY="your_massive_api_key"
```

## Key Results

See `results/RESULTS.md` for a summary of all experiment outcomes.
