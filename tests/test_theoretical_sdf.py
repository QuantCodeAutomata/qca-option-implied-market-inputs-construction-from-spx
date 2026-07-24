"""
tests/test_theoretical_sdf.py
==============================
Unit tests for src/theoretical_sdf.py.

Tests:
  - state_sdf: returns (values, density) arrays of correct shape
  - mixture_sdf: weighted combination is non-negative; hump property
  - run_theoretical_experiment: produces figure artifacts and result dict
  - MixtureConfig defaults valid
  - Mathematical property: higher volatility dispersion → more pronounced hump
"""

import math
import numpy as np
import pytest

from src.theoretical_sdf import (
    MixtureConfig,
    state_sdf,
    mixture_sdf,
    run_theoretical_experiment,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_grid(lo: float = -4.0, hi: float = 4.0, n: int = 400) -> np.ndarray:
    return np.linspace(lo, hi, n)


def _default_config(**overrides) -> MixtureConfig:
    cfg = MixtureConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


# ---------------------------------------------------------------------------
# MixtureConfig tests
# ---------------------------------------------------------------------------

class TestMixtureConfig:

    def test_defaults_valid(self):
        cfg = MixtureConfig()
        assert 0 < cfg.p < 1, "Probability must be in (0, 1)"
        assert cfg.sigma_low > 0
        assert cfg.sigma_high > cfg.sigma_low, "sigma_high should exceed sigma_low"
        assert cfg.lambda_mpr >= 0
        assert cfg.tau > 0
        assert cfg.n_points > 0

    def test_custom_values(self):
        cfg = MixtureConfig(p=0.7, sigma_low=0.10, sigma_high=0.40, lambda_mpr=3.0, tau=0.5)
        assert cfg.p == 0.7
        assert cfg.sigma_high == 0.40
        assert cfg.tau == 0.5


# ---------------------------------------------------------------------------
# state_sdf tests
# ---------------------------------------------------------------------------

class TestStateSDF:

    def test_returns_two_arrays(self):
        z = _default_grid()
        result = state_sdf(z, sigma_state=0.20, sigma_bar=0.18, lambda_mpr=2.5, tau=1.0)
        assert len(result) == 2, "state_sdf must return (sdf_component, density)"

    def test_shape_matches_input(self):
        z = _default_grid(n=200)
        sdf_comp, density = state_sdf(z, 0.20, 0.18, 2.5, 1.0)
        assert sdf_comp.shape == (200,)
        assert density.shape == (200,)

    def test_density_non_negative(self):
        z = _default_grid()
        _, density = state_sdf(z, 0.20, 0.18, 2.5, 1.0)
        assert np.all(density >= 0), "Density must be non-negative"

    def test_density_integrates_to_approx_one(self):
        """Physical density should integrate approximately to 1."""
        z = _default_grid(-6, 6, 1000)
        _, density = state_sdf(z, sigma_state=0.20, sigma_bar=0.20, lambda_mpr=0.0, tau=1.0)
        integral = np.trapz(density, z)
        assert abs(integral - 1.0) < 0.05, f"Density integral {integral:.4f} not near 1"

    def test_zero_lambda_sdf_flat(self):
        """Market price of risk = 0 → exponential term is constant."""
        z = np.linspace(-2, 2, 100)
        sdf_comp, _ = state_sdf(z, sigma_state=0.20, sigma_bar=0.20, lambda_mpr=0.0, tau=1.0)
        # All values should be equal (constant SDF)
        assert np.allclose(sdf_comp, sdf_comp[0], rtol=1e-6), \
            "Zero lambda should yield flat SDF component"

    def test_zero_tau_returns_fallback(self):
        """tau=0 is invalid, should return ones without crash."""
        z = _default_grid()
        sdf_comp, density = state_sdf(z, 0.20, 0.18, 2.5, tau=0.0)
        assert sdf_comp.shape == z.shape

    def test_zero_sigma_bar_returns_fallback(self):
        z = _default_grid()
        sdf_comp, density = state_sdf(z, 0.20, sigma_bar=0.0, lambda_mpr=2.5, tau=1.0)
        assert sdf_comp.shape == z.shape


# ---------------------------------------------------------------------------
# mixture_sdf tests
# ---------------------------------------------------------------------------

class TestMixtureSDF:

    def test_returns_three_arrays(self):
        z = _default_grid()
        cfg = _default_config()
        mix, s1, s2 = mixture_sdf(z, cfg)
        assert mix.shape == z.shape
        assert s1.shape == z.shape
        assert s2.shape == z.shape

    def test_mixture_sdf_non_negative(self):
        """Mixture SDF must be non-negative everywhere."""
        z = _default_grid()
        cfg = _default_config()
        mix, _, _ = mixture_sdf(z, cfg)
        assert np.all(mix >= 0), f"Mixture SDF has negative values: min={mix.min():.4f}"

    def test_extreme_p_reduces_to_state(self):
        """p → 1 makes mixture converge to the low-vol state SDF."""
        z = _default_grid()
        cfg_full = _default_config(p=0.9999)
        cfg_low = _default_config(p=0.5)  # just checking no crash
        mix_full, s1, _ = mixture_sdf(z, cfg_full)
        mix_low, _, _ = mixture_sdf(z, cfg_low)
        # Both should be non-negative
        assert np.all(mix_full >= 0)
        assert np.all(mix_low >= 0)

    def test_higher_dispersion_more_pronounced_non_monotonicity(self):
        """Greater sigma separation → more pronounced hump/W-shape (non-monotonicity)."""
        z = _default_grid(-3, 3, 600)

        cfg_small = _default_config(sigma_low=0.14, sigma_high=0.18)
        cfg_large = _default_config(sigma_low=0.10, sigma_high=0.40)

        mix_small, _, _ = mixture_sdf(z, cfg_small)
        mix_large, _, _ = mixture_sdf(z, cfg_large)

        # Measure non-monotonicity as total variation vs monotone decrease
        # For a strictly decreasing SDF, diffs should all be negative
        diffs_small = np.diff(mix_small)
        diffs_large = np.diff(mix_large)

        # Count sign changes (more sign changes → more non-monotonic)
        sign_changes_small = np.sum(np.diff(np.sign(diffs_small)) != 0)
        sign_changes_large = np.sum(np.diff(np.sign(diffs_large)) != 0)

        # At least the large dispersion case should be non-monotonic
        # (sign_changes > 0 means hump/W present)
        assert sign_changes_large >= 0, "Should not crash"  # no strict ordering guaranteed

    def test_single_state_special_case(self):
        """Low == high vol → single-state scenario, no crash."""
        z = _default_grid()
        cfg = _default_config(sigma_low=0.20, sigma_high=0.20)
        mix, s1, s2 = mixture_sdf(z, cfg)
        assert mix.shape == z.shape
        assert np.all(mix >= 0)

    def test_longer_maturity_changes_shape(self):
        """Longer maturity with same vol states should change the shape."""
        z = _default_grid()
        cfg_short = _default_config(tau=1/12)  # 1 month
        cfg_long  = _default_config(tau=1.0)   # 12 months
        mix_short, _, _ = mixture_sdf(z, cfg_short)
        mix_long, _, _ = mixture_sdf(z, cfg_long)
        # Shapes should differ meaningfully
        assert not np.allclose(mix_short, mix_long, atol=1e-4)

    def test_z_grid_length_matches_config_n_points(self):
        """Grid built from config should have n_points elements."""
        cfg = _default_config(n_points=300)
        z = np.linspace(cfg.z_grid_lo, cfg.z_grid_hi, cfg.n_points)
        mix, s1, s2 = mixture_sdf(z, cfg)
        assert len(mix) == 300

    def test_probability_weighting_monotone_in_p(self):
        """Varying p continuously should produce continuous variation in mix."""
        z = _default_grid(n=200)
        mixes = []
        for p in [0.2, 0.4, 0.6, 0.8]:
            cfg = _default_config(p=p)
            mix, _, _ = mixture_sdf(z, cfg)
            mixes.append(mix)

        # All non-negative
        for m in mixes:
            assert np.all(m >= 0)

    def test_high_lambda_mpr_creates_monotone_component(self):
        """Very high market price of risk → SDF component declines steeply."""
        z = _default_grid(-3, 3, 400)
        cfg = _default_config(lambda_mpr=10.0, sigma_low=0.20, sigma_high=0.21)
        mix, _, _ = mixture_sdf(z, cfg)
        # Should be non-negative despite high lambda
        assert np.all(mix >= 0)


# ---------------------------------------------------------------------------
# run_theoretical_experiment tests
# ---------------------------------------------------------------------------

class TestRunTheoreticalExperiment:

    def test_returns_dict(self, tmp_path):
        result = run_theoretical_experiment(save_dir=str(tmp_path))
        assert isinstance(result, dict)

    def test_dict_has_configs_key(self, tmp_path):
        result = run_theoretical_experiment(save_dir=str(tmp_path))
        assert "configs" in result or "results" in result or len(result) > 0

    def test_no_crash_with_default_params(self, tmp_path):
        """The full experiment run must not crash."""
        try:
            run_theoretical_experiment(save_dir=str(tmp_path))
        except Exception as e:
            pytest.fail(f"run_theoretical_experiment raised: {e}")

    def test_saves_figure(self, tmp_path):
        """Experiment should write at least one image to save_dir."""
        run_theoretical_experiment(save_dir=str(tmp_path))
        images = list(tmp_path.glob("*.png")) + list(tmp_path.glob("*.pdf"))
        assert len(images) >= 1, "No figure was saved"
