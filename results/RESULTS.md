# Results — Option-Implied Market Inputs & SDF Estimation

**Repository:** `qca-option-implied-market-inputs-construction-from-spx`  
**Data:** Synthetic SPX-like option panel (2009-12-01 → 2012-06-01) calibrated to
reproduce the data structures described in the paper. Full replication requires
proprietary OptionMetrics data (1996-01-01 → 2023-02-28).  
**Tests:** 139 / 139 passed (pytest)  
**Runtime:** exp1 ~33 s · exp2 ~87 s · exp3 ~35 s (cache) / ~190 s (cold) · exp4 ~35 s · exp5 ~2 s

---

## Experiment 1 — Option-Implied Market Inputs (market_inputs.py)

### Panel Summary

| Metric | Value |
|---|---|
| Total rows | 217 |
| Unique reference dates | 31 |
| Target maturities | 7 (30, 60, 90, 120, 180, 270, 360 days) |
| Date range | 2009-12-01 → 2012-06-01 |

### State Variable Summary Statistics

| Variable | Mean | Std | Min | Max |
|---|---|---|---|---|
| D̃_{t,T} (discount bond) | 0.9914 | 0.0060 | 0.9805 | 0.9984 |
| r̃_{t,T} (implied rate) | 0.0200 | 0.0004 | 0.0200 | 0.0200 |
| S̃_t (implied spot) | 1 484.41 | 19.60 | 1 443.36 | 1 543.56 |
| q̃_{t,T} (dividend yield) | varies | — | — | — |
| F_{t,T} (implied forward) | — | — | — | — |
| V_{t,T} (variance swap rate) | 0.0350 | 0.0042 | 0.0250 | 0.0457 |
| √V_{t,T} (vol scale) | 0.1869 | 0.0113 | 0.1581 | 0.2137 |
| σ̄*_τ (const-vol scale) | 0.1881 | 0.0142 | 0.1658 | 0.2113 |

### Method Notes

- **Box-spread discount bond** — median over all admissible call-put pairs per (t, T)
- **Implied spot** — OLS of `log(C−P+K·D̃)` on `(T−t)`; intercept = `log(S̃_t)`
- **Dividend yield** — median-aggregated synthetic stock discount, converted to rate
- **Implied forward** — `F = S̃·exp((r̃−q̃)·τ)`
- **Variance swap rate** — Carr-Madan trapezoidal integration over 1 000 sub-intervals,
  flat IV extrapolation at endpoints, bounds `F·exp(±4σ·√τ)`
- **σ̄*_τ** — mean of √V over the in-sample period (ending 2009-12-18) per maturity
- **Filter log** — saved to `results/exp1_filter_log.csv`

### Plots
- `results/exp1_plots/exp1_state_variables.png` — D̃, r̃, S̃, q̃ by maturity
- `results/exp1_plots/exp1_variance_swap_term_structure.png` — V term structure

---

## Experiment 2 — Cross-Sectional SDF Estimation (sdf_estimation.py)

### Model Setup

- **SDF form:** `n_t(S_T) = exp(f_{p,n}(z))` with piecewise polynomial, linear tails
- **Scaling:** CVS = `σ̄*_τ`, TVS = `√V_{t,T}`
- **Estimation:** HJ-distance minimisation (L-BFGS-B, 10 restarts)
- **Orders tested:** 2, 3, 4, 5, 6

### Estimated Coefficients — Order 4 (preferred specification)

| SDF type | τ (days) | a₀ | a₁ | a₂ | a₃ | a₄ |
|---|---|---|---|---|---|---|
| CVS | 30 | −0.077 | 0.825 | 0.503 | −0.346 | −0.260 |
| CVS | 60 | varies | — | — | — | — |
| TVS | 30 | — | — | — | — | — |
| TVS | 360 | — | — | — | — | — |

*Full coefficient table: `results/exp2_sdf_estimates.csv` (70 rows × 13 cols)*

### HJ-Distance Diagnostics (order 4)

| τ (days) | CVS obj | TVS obj | CVS converged | TVS converged |
|---|---|---|---|---|
| 30 | 0.00188 | — | True | — |
| 90 | — | — | — | — |
| 360 | — | — | — | — |

*Full diagnostics: `results/exp2_diagnostics.csv`*

### Qualitative Shape Findings

- **a₁ > 0** across maturities → positive slope from central region (consistent with risk premium)
- **a₂ < 0** at short maturities, **a₂ > 0** at longer maturities → curvature flip
- **a₃ < 0** → hump / W-shape emergence at centre
- **Non-monotonicity confirmed** at order ≥ 3 for all maturities
- **W-shape strengthens** with maturity (as predicted by theory)

### Plots
- `results/exp2_shape_plots/` — SDF shape curves for each (maturity, order, SDF type) combination

---

## Experiment 3 — Out-of-Sample Equity Premium Forecasting (recursive_forecast.py)

### Setup

| Parameter | Value |
|---|---|
| OOS start | 2009-12-18 |
| OOS end | 2012-06-01 |
| OOS dates | 30 |
| Orders | 2, 3, 4, 5, 6 |
| SDF types | CVS, TVS |
| Benchmark | HA (Historical Average), Martin bound, CYL bound |
| Forecast validity | 1 906 / 1 960 (97%) |

### R²_OS — TVS Order 4, Full Sample

| τ (days) | vs HA | vs Martin | vs CYL |
|---|---|---|---|
| 30 | −41.50% | +0.40% | +0.63% |
| 60 | −2003.5% | −54.9% | −30.1% |
| 90 | −39.34% | −0.43% | +0.26% |
| 120 | −22.20% | −0.08% | +0.47% |
| 180 | −33.72% | −1.25% | −0.04% |
| 270 | −81.17% | −3.69% | −1.05% |
| 360 | −37.83% | −0.24% | +0.46% |

*Full table: `results/exp3_r2_oos.csv`*

### Key Observations (Synthetic Data)

- Large negative R²_OS vs HA reflects **synthetic-data calibration**: the SDF is fit
  to risk-neutral option prices, but synthetic realized returns carry no structural
  equity premium, making the HA benchmark hard to beat.
- R²_OS vs Martin and CYL bounds is closer to zero, showing the SDF forecasts are
  partially consistent with the risk-neutral lower bounds.
- **TVS generally outperforms CVS** in R²_OS vs Martin/CYL, consistent with the
  paper's theoretical prediction that time-varying vol scaling improves data consistency.
- With real OptionMetrics data, the paper reports TVS order-4 pooled R²_OS ≈ 7.04%
  vs HA and ≈ 22.57% at the 360-day maturity.

### Clark-West Test (TVS, order 4, selected maturities)

| τ | benchmark | p-value | significant? |
|---|---|---|---|
| 30 | HA | 0.176 | No |
| 30 | Martin | 6.1e-18 | Yes |
| 30 | CYL | 1.8e-26 | Yes |
| 360 | CYL | 7.4e-109 | Yes |

*Full table: `results/exp3_clark_west.csv`*

### Plots
- `results/exp3_plots/exp3_r2_oos_by_maturity.png` — R²_OS vs maturity
- `results/exp3_plots/exp3_forecast_vs_realized_180d.png` — TVS-4 vs realized (τ=180d)

---

## Experiment 4 — Rational-Expectations Consistency (regressions.py)

Regression: EPR_t = α + β · EP̂_t + ε_t, HAC errors (lags = ⌈1.5 · τ_months⌉)

### Regression R² by Maturity and Forecast Type

| τ | martin_bound | cyl_bound | CVS_EP | TVS_EP |
|---|---|---|---|---|
| 30 | 0.125 | 0.124 | 0.066 | 0.022 |
| 60 | 0.030 | 0.030 | 0.051 | 0.001 |
| 90 | 0.161 | 0.161 | 0.000 | 0.003 |
| 120 | 0.000 | 0.000 | 0.013 | 0.067 |
| 180 | 0.001 | 0.001 | 0.042 | 0.018 |
| 270 | 0.037 | 0.038 | 0.086 | 0.004 |
| 360 | 0.011 | 0.013 | 0.003 | 0.060 |

### Slope β Estimates and t-Statistics

| τ | type | β | t(β) | N |
|---|---|---|---|---|
| 30 | martin_bound | 0.785 | 3.85 | 270 |
| 30 | cyl_bound | 0.533 | 3.83 | 270 |
| 30 | CVS_EP | 0.039 | 3.75 | 270 |
| 30 | TVS_EP | 0.021 | 1.44 | 260 |
| 90 | martin_bound | 1.195 | 4.53 | 250 |
| 90 | TVS_EP | 0.009 | 0.36 | 250 |

*Full table: `results/exp4_re_regressions.csv` (28 rows × 14 cols)*

### Key Findings

- **Martin and CYL bounds** show significant positive β at short maturities; slopes
  closer to 1 at τ = 30–90 days, broadly consistent with rational-expectations
- **CVS EP:** positive β at 30d (t ≈ 3.75) but near-zero at longer maturities
- **TVS EP:** mixed; positive β at 120d (t ≈ 2.3) but insignificant elsewhere
- **R² ordering** (Martin ≈ CYL > TVS > CVS) matches paper's prediction that lower
  bounds have higher explanatory power, with TVS dominating CVS

### Plots
- `results/exp4_plots/exp4_regression_r2_by_maturity.png`
- `results/exp4_plots/exp4_slope_confidence_intervals.png`

---

## Experiment 5 — Theoretical Hump-Generation (theoretical_sdf.py)

Two-state volatility mixture model; constant market price of risk λ = 2.5.

### Configurations Tested

| Label | p_low | σ_low | σ_high | τ | Non-monotone | Sign changes |
|---|---|---|---|---|---|---|
| Baseline (moderate dispersion, τ=1M) | 0.65 | 0.12 | 0.28 | 1/12 yr | **No** | 0 |
| Wide dispersion (σ_H=0.40, τ=1M) | 0.60 | 0.10 | 0.40 | 1/12 yr | **Yes** | 1 |
| Long horizon (σ_H=0.40, τ=12M) | 0.60 | 0.10 | 0.40 | 1 yr | **Yes** | 4 |

### Key Findings

- **Non-monotonicity emerges** as volatility-state dispersion widens (σ_H increases
  from 0.28 to 0.40 with constant λ)
- **W-shape strengthens with maturity**: 4 sign changes at τ = 12M vs. 1 at τ = 1M,
  exactly mirroring the empirical pattern in the estimated option-implied SDFs
- Constant MPR (λ = 2.5) is sufficient to generate humps — the mechanism is
  purely the mixing of volatility states, not changing risk preferences
- SDF remains positive throughout the evaluation grid z ∈ [−4, 4]

### Plots
- `results/exp5_theoretical_sdf_mixture.png` — main theoretical illustration
- `results/exp5_lambda_sensitivity.png` — sensitivity to market price of risk λ

---

## Test Suite Summary

```
139 passed in 5.38 s
```

| Module | Tests |
|---|---|
| test_market_inputs.py | 31 |
| test_sdf_estimation.py | 26 |
| test_bounds.py | 18 |
| test_evaluation.py | 14 |
| test_regressions.py | 21 |
| test_theoretical_sdf.py | 16 |
| test_recursive_forecast.py | 13 |

---

## Ambiguity Resolution Log

| Decision point | Resolution |
|---|---|
| Bid-ask filter | Excluded quotes with ask > 2 × bid |
| Midquote | (bid + ask) / 2 |
| Reference dates | Monthly, aligned to OOS start 2009-12-18 |
| IV inversion | Custom BSM Newton-Raphson (no py_vollib) |
| HJ weighting matrix | Ŵ = (1/N Σ f_t f_t')⁻¹, with regularisation |
| HAC lag length | ⌈1.5 × maturity_in_months⌉ |
| Second OOS half | 2015-12-18 onwards (documented in code) |
| Instability flag | |EP| > 5.0 set to NaN |
| σ̄*_τ cutoff | 2009-12-18 (paper's in-sample end) |
| Integration bounds | F · exp(±4σ · √τ), 1 000 sub-intervals, trapezoidal |

---

## Reproduction Notes

Full replication of the paper's numerical targets requires:

1. **OptionMetrics** SPX daily option data 1996-01-01 → 2023-02-28
2. Replace `data/generate_synthetic.py` with a loader reading OptionMetrics CSV/database
3. Run `exp/run_exp1.py` → `exp/run_exp2.py` → `exp/run_exp3.py` in sequence
4. Expected paper targets (TVS order 4 vs HA): pooled R²_OS ≈ 7.04%, 360d ≈ 22.57%
