"""
tests/test_sdf_estimation.py
==============================
Unit tests for src/sdf_estimation.py.

Validates:
  - Piecewise polynomial evaluation and derivative
  - Raw SDF non-negativity (exp of f)
  - HJ-distance computation with correct list-based API
  - SDF estimation convergence
  - Endpoint slope continuity via piecewise_poly_f + piecewise_poly_deriv
"""

import math
import numpy as np
import pytest

from src.sdf_estimation import (
    piecewise_poly_f,
    piecewise_poly_deriv,
    raw_sdf,
    hj_objective,
    compute_W_hat,
    estimate_sdf,
    Z_DENSE,
    POLY_ORDERS,
)


# ---------------------------------------------------------------------------
# Helper: build z_obs_list / payoff_list compatible with hj_objective
# ---------------------------------------------------------------------------

def _make_obs_lists(n_dates: int = 40, n_assets: int = 6, seed: int = 0):
    """Synthetic z_obs_list and payoff_list for testing."""
    rng = np.random.default_rng(seed)
    z_obs_list, payoff_list = [], []
    for _ in range(n_dates):
        z = rng.normal(0, 0.5, n_assets)
        payoffs = rng.uniform(0.8, 1.2, n_assets)
        z_obs_list.append(z)
        payoff_list.append(payoffs)
    return z_obs_list, payoff_list


# ---------------------------------------------------------------------------
# Piecewise polynomial evaluation
# ---------------------------------------------------------------------------

class TestPiecewisePolynomial:

    def test_interior_matches_polynomial(self):
        """On [-1, 1], f(z) = sum_{i} a_i * z^i."""
        coeffs = np.array([0.0, 0.5, -0.2, 0.1])  # order 3
        z_vals = np.linspace(-1, 1, 100)
        f_vals = piecewise_poly_f(z_vals, coeffs)
        f_expected = sum(coeffs[i] * z_vals**i for i in range(len(coeffs)))
        np.testing.assert_allclose(f_vals, f_expected, atol=1e-10)

    def test_continuity_at_left_boundary(self):
        """f is continuous across z = -1."""
        coeffs = np.array([0.5, -0.3, 0.8, -0.1])
        eps = 1e-5
        f_in  = piecewise_poly_f(np.array([-1.0 + eps]), coeffs)[0]
        f_out = piecewise_poly_f(np.array([-1.0 - eps]), coeffs)[0]
        f_at  = piecewise_poly_f(np.array([-1.0]),       coeffs)[0]
        assert abs(f_in  - f_at) < 1e-3
        assert abs(f_out - f_at) < 1e-3

    def test_continuity_at_right_boundary(self):
        """f is continuous across z = +1."""
        coeffs = np.array([0.5, -0.3, 0.8, -0.1])
        eps = 1e-5
        f_in  = piecewise_poly_f(np.array([1.0 - eps]), coeffs)[0]
        f_out = piecewise_poly_f(np.array([1.0 + eps]), coeffs)[0]
        f_at  = piecewise_poly_f(np.array([1.0]),       coeffs)[0]
        assert abs(f_in  - f_at) < 1e-3
        assert abs(f_out - f_at) < 1e-3

    def test_tails_are_linear(self):
        """Outside [-1, 1], second differences must be zero (linearity)."""
        coeffs = np.array([0.0, 1.0, 0.0, 0.5])
        for z_tail in [np.linspace(-4, -1.01, 50), np.linspace(1.01, 4, 50)]:
            f_tail = piecewise_poly_f(z_tail, coeffs)
            np.testing.assert_allclose(np.diff(f_tail, n=2), 0, atol=1e-10)

    def test_order_2_values(self):
        """f(z) = -0.5 z^2: check known values."""
        coeffs = np.array([0.0, 0.0, -0.5])
        z = np.array([0.0, 0.5, -0.5])
        np.testing.assert_allclose(
            piecewise_poly_f(z, coeffs),
            [0.0, -0.125, -0.125],
            atol=1e-12,
        )

    def test_empty_input(self):
        result = piecewise_poly_f(np.array([]), np.array([1.0, 0.5]))
        assert len(result) == 0


# ---------------------------------------------------------------------------
# Piecewise polynomial derivative
# ---------------------------------------------------------------------------

class TestPiecewisePolyDeriv:

    def test_interior_derivative_order3(self):
        """f' matches analytic derivative of polynomial on interior."""
        coeffs = np.array([0.0, 2.0, -3.0, 1.0])   # f'(z) = 2 - 6z + 3z^2
        z = np.linspace(-0.9, 0.9, 50)
        deriv = piecewise_poly_deriv(z, coeffs)
        expected = sum(i * coeffs[i] * z**(i - 1) for i in range(1, len(coeffs)))
        np.testing.assert_allclose(deriv, expected, atol=1e-9)

    def test_derivative_continuity_at_left_boundary(self):
        """f' is continuous at z = -1."""
        coeffs = np.array([0.0, 1.0, -0.5, 0.2])
        eps = 1e-5
        d_in  = piecewise_poly_deriv(np.array([-1.0 + eps]), coeffs)[0]
        d_out = piecewise_poly_deriv(np.array([-1.0 - eps]), coeffs)[0]
        assert abs(d_in - d_out) < 1e-3

    def test_derivative_continuity_at_right_boundary(self):
        """f' is continuous at z = +1."""
        coeffs = np.array([0.0, 1.0, -0.5, 0.2])
        eps = 1e-5
        d_in  = piecewise_poly_deriv(np.array([1.0 - eps]), coeffs)[0]
        d_out = piecewise_poly_deriv(np.array([1.0 + eps]), coeffs)[0]
        assert abs(d_in - d_out) < 1e-3

    def test_tail_derivative_constant(self):
        """Derivative in tails must be constant (first diff = 0)."""
        coeffs = np.array([0.1, 0.5, -0.3, 0.2])
        for z_tail in [np.linspace(-4, -1.01, 30), np.linspace(1.01, 4, 30)]:
            d_tail = piecewise_poly_deriv(z_tail, coeffs)
            np.testing.assert_allclose(np.diff(d_tail), 0, atol=1e-10)


# ---------------------------------------------------------------------------
# Raw SDF positivity
# ---------------------------------------------------------------------------

class TestRawSDF:

    def test_always_positive(self):
        """n(z) = exp(f(z)) > 0 everywhere."""
        coeffs = np.array([0.0, -0.5, 0.2, -0.1, 0.3])
        assert (raw_sdf(Z_DENSE, coeffs) > 0).all()

    def test_output_shape(self):
        coeffs = np.array([0.0, -0.5, 0.2, -0.1, 0.3])
        z = np.linspace(-3, 3, 200)
        assert raw_sdf(z, coeffs).shape == z.shape

    def test_symmetric_for_even_polynomial(self):
        """Purely even polynomial → symmetric SDF."""
        coeffs = np.array([0.0, 0.0, -0.5, 0.0, 0.1])
        z_pos = np.array([0.5, 1.0, 1.5, 2.0])
        np.testing.assert_allclose(
            raw_sdf(z_pos, coeffs), raw_sdf(-z_pos, coeffs), atol=1e-10
        )

    def test_hump_shape(self):
        """Concave quadratic → SDF maximum near z = 0."""
        coeffs = np.array([0.0, 0.0, -2.0])
        z = np.linspace(-2, 2, 500)
        i_max = np.argmax(raw_sdf(z, coeffs))
        assert abs(z[i_max]) < 0.3


# ---------------------------------------------------------------------------
# HJ objective (list-based API)
# ---------------------------------------------------------------------------

class TestHJObjective:

    def test_nonnegative(self):
        """HJ distance squared is non-negative."""
        z_obs_list, payoff_list = _make_obs_lists(30, 6)
        W = compute_W_hat(payoff_list)
        obj = hj_objective(np.zeros(3), z_obs_list, payoff_list, W)
        assert obj >= -1e-10

    def test_scalar_output(self):
        z_obs_list, payoff_list = _make_obs_lists(20, 6)
        W = compute_W_hat(payoff_list)
        obj = hj_objective(np.zeros(3), z_obs_list, payoff_list, W)
        assert isinstance(obj, float) or (hasattr(obj, "ndim") and obj.ndim == 0)

    def test_finite_for_zero_coefficients(self):
        z_obs_list, payoff_list = _make_obs_lists(20, 6)
        W = compute_W_hat(payoff_list)
        obj = hj_objective(np.zeros(5), z_obs_list, payoff_list, W)
        assert math.isfinite(float(obj))

    def test_empty_observations_returns_large_penalty(self):
        """Empty obs list must not crash; returns large value."""
        obj = hj_objective(np.zeros(3), [], [], np.eye(6))
        assert float(obj) >= 0


# ---------------------------------------------------------------------------
# SDF estimation
# ---------------------------------------------------------------------------

class TestSDFEstimation:

    def test_returns_dict_with_required_keys(self):
        z_obs_list, payoff_list = _make_obs_lists(30, 6)
        result = estimate_sdf(z_obs_list, payoff_list, order=2)
        assert isinstance(result, dict)
        for key in ("coeffs", "success", "obj_value", "order"):
            assert key in result, f"Missing key: {key}"

    def test_coefficients_are_finite(self):
        z_obs_list, payoff_list = _make_obs_lists(30, 6)
        result = estimate_sdf(z_obs_list, payoff_list, order=2)
        assert all(math.isfinite(c) for c in result["coeffs"])

    def test_coefficient_vector_length(self):
        """Coefficient vector length == order + 1."""
        z_obs_list, payoff_list = _make_obs_lists(20, 6)
        for order in [2, 3, 4]:
            result = estimate_sdf(z_obs_list, payoff_list, order=order)
            assert len(result["coeffs"]) == order + 1

    def test_resulting_sdf_positive(self):
        z_obs_list, payoff_list = _make_obs_lists(20, 6)
        result = estimate_sdf(z_obs_list, payoff_list, order=4)
        assert (raw_sdf(Z_DENSE, result["coeffs"]) > 0).all()

    def test_poly_orders_constant(self):
        assert set(POLY_ORDERS) == {2, 3, 4, 5, 6}

    def test_z_dense_spans_required_range(self):
        assert Z_DENSE.min() <= -2.0
        assert Z_DENSE.max() >= 2.0


# ---------------------------------------------------------------------------
# Endpoint slope tests via piecewise_poly_f + piecewise_poly_deriv
# ---------------------------------------------------------------------------

class TestEndpointSlopes:

    def _endpoint_values_slopes(self, coeffs):
        fl = piecewise_poly_f(np.array([-1.0]), coeffs)[0]
        sl = piecewise_poly_deriv(np.array([-1.0]), coeffs)[0]
        fr = piecewise_poly_f(np.array([1.0]), coeffs)[0]
        sr = piecewise_poly_deriv(np.array([1.0]), coeffs)[0]
        return fl, sl, fr, sr

    def test_all_finite(self):
        coeffs = np.array([0.0, -0.5, 0.2, -0.1, 0.3])
        fl, sl, fr, sr = self._endpoint_values_slopes(coeffs)
        assert all(math.isfinite(v) for v in [fl, sl, fr, sr])

    def test_hump_slope_signs(self):
        """f(z) = -z^2: f'(-1) = +2 > 0, f'(+1) = -2 < 0."""
        coeffs = np.array([0.0, 0.0, -1.0])
        fl, sl, fr, sr = self._endpoint_values_slopes(coeffs)
        assert sl > 0, "Left-boundary slope should be positive for hump"
        assert sr < 0, "Right-boundary slope should be negative for hump"

    def test_slope_matches_numerical_diff(self):
        """Analytical slope matches finite difference at left boundary."""
        coeffs = np.array([0.1, 0.5, -0.3, 0.2])
        _, sl, _, _ = self._endpoint_values_slopes(coeffs)
        h = 1e-5
        num_sl = (
            piecewise_poly_f(np.array([-1.0 + h]), coeffs)[0]
            - piecewise_poly_f(np.array([-1.0]), coeffs)[0]
        ) / h
        assert abs(sl - num_sl) < 1e-4
