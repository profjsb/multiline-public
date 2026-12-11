"""
Test suite for em_to_mcmc module.

Tests conversion of EM results to MCMC initialization parameters.
"""

import numpy as np
import pytest

from multiline.em_to_mcmc import em_to_mcmc_init, em_to_mcmc_summary


@pytest.fixture
def mock_em_result():
    """Create mock EM result for testing."""
    np.random.seed(42)

    K = 3
    n = 100

    # Mock EM results
    beta = np.array(
        [
            [1.0, 0.5],  # Component 0: intercept=1.0, slope=0.5
            [2.0, -0.3],  # Component 1: intercept=2.0, slope=-0.3
            [3.5, 0.2],  # Component 2: intercept=3.5, slope=0.2
        ]
    )

    sigma2 = np.array([0.1, 0.15, 0.08])
    p = np.array([0.3, 0.5, 0.2])

    # Mock responsibilities (softmax-like)
    resp = np.random.dirichlet([2, 3, 1], size=n)

    em_result = {"beta": beta, "sigma2": sigma2, "p": p, "resp": resp, "log_likelihood": -150.5}

    # Mock observed x values
    x_obs = np.random.uniform(0, 10, n)

    return em_result, x_obs, K, n


class TestEMToMCMCInit:
    """Test em_to_mcmc_init function."""

    def test_basic_conversion_no_jitter(self, mock_em_result):
        """Test basic conversion without jitter."""
        em_result, x_obs, K, n = mock_em_result

        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=False)

        # Check output structure
        assert "a" in init_params
        assert "b" in init_params
        assert "sigma_sq" in init_params
        assert "p" in init_params
        assert "I" in init_params

        # Check shapes
        assert init_params["a"].shape == (K,)
        assert init_params["b"].shape == (K,)
        assert init_params["sigma_sq"].shape == (K,)
        assert init_params["p"].shape == (K,)
        assert init_params["I"].shape == (n, K)

        # Check valid ranges
        assert np.all(init_params["sigma_sq"] > 0), "Variances must be positive"
        assert np.allclose(init_params["p"].sum(), 1.0), "Mixing proportions must sum to 1"
        assert np.all(init_params["I"].sum(axis=1) == 1), (
            "Each observation assigned to exactly one component"
        )
        assert np.all((init_params["I"] == 0) | (init_params["I"] == 1)), "I must be binary"

    def test_conversion_with_jitter(self, mock_em_result):
        """Test conversion with jitter."""
        em_result, x_obs, K, n = mock_em_result

        # Run twice to verify randomness
        init_params_1 = em_to_mcmc_init(em_result, x_obs, add_jitter=True, jitter_scale=0.05)
        init_params_2 = em_to_mcmc_init(em_result, x_obs, add_jitter=True, jitter_scale=0.05)

        # With jitter, results should differ
        assert not np.allclose(init_params_1["a"], init_params_2["a"])
        assert not np.allclose(init_params_1["b"], init_params_2["b"])
        assert not np.allclose(init_params_1["sigma_sq"], init_params_2["sigma_sq"])

        # But mixing proportions should still sum to 1
        assert np.allclose(init_params_1["p"].sum(), 1.0)
        assert np.allclose(init_params_2["p"].sum(), 1.0)

        # Assignments (I) should be deterministic (based on max responsibility)
        np.testing.assert_array_equal(init_params_1["I"], init_params_2["I"])

    def test_jitter_keeps_parameters_valid(self, mock_em_result):
        """Test that jitter maintains parameter validity."""
        em_result, x_obs, K, n = mock_em_result

        # Large jitter scale
        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=True, jitter_scale=0.2)

        # Variances must stay positive
        assert np.all(init_params["sigma_sq"] > 0)

        # Mixing proportions must sum to 1 and be positive
        assert np.allclose(init_params["p"].sum(), 1.0)
        assert np.all(init_params["p"] > 0) and np.all(init_params["p"] < 1)

        # All parameters should be finite
        assert np.all(np.isfinite(init_params["a"]))
        assert np.all(np.isfinite(init_params["b"]))
        assert np.all(np.isfinite(init_params["sigma_sq"]))
        assert np.all(np.isfinite(init_params["p"]))

    def test_component_sorting(self, mock_em_result):
        """Test that components are sorted by intercept at median x."""
        em_result, x_obs, K, n = mock_em_result

        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=False)

        # Calculate predicted y at median x for each component
        x_median = np.median(x_obs)
        y_pred = init_params["a"] + init_params["b"] * x_median

        # Check that y_pred is sorted (components ordered by y at median x)
        assert np.all(np.diff(y_pred) >= 0), "Components should be sorted by y at median x"

    def test_assignments_from_responsibilities(self, mock_em_result):
        """Test that hard assignments match max responsibilities."""
        em_result, x_obs, K, n = mock_em_result

        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=False)

        # Get hard assignments from max responsibility
        max_resp_idx = np.argmax(em_result["resp"], axis=1)

        # Map to sorted indices
        beta = em_result["beta"]
        x_median = np.median(x_obs)
        y_at_median = beta[:, 0] + beta[:, 1] * x_median
        sort_idx = np.argsort(y_at_median)
        sort_mapping = {old: new for new, old in enumerate(sort_idx)}
        max_resp_idx_sorted = np.array([sort_mapping[idx] for idx in max_resp_idx])

        # Check that I matches
        for i in range(n):
            assigned_component = np.argmax(init_params["I"][i, :])
            assert assigned_component == max_resp_idx_sorted[i]

    def test_single_component(self):
        """Test conversion with K=1 (no mixture)."""
        n = 50
        em_result = {
            "beta": np.array([[2.0, 0.5]]),
            "sigma2": np.array([0.1]),
            "p": np.array([1.0]),
            "resp": np.ones((n, 1)),  # All assigned to single component
        }
        x_obs = np.random.uniform(0, 10, n)

        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=False)

        assert init_params["a"].shape == (1,)
        assert init_params["p"] == np.array([1.0])
        assert np.all(init_params["I"] == 1)  # All assigned to component 0

    def test_jitter_scale_effect(self, mock_em_result):
        """Test that larger jitter scale produces more variation."""
        em_result, x_obs, K, n = mock_em_result

        # Small jitter
        init_small = em_to_mcmc_init(em_result, x_obs, add_jitter=True, jitter_scale=0.01, rng=0)

        # Large jitter
        init_large = em_to_mcmc_init(em_result, x_obs, add_jitter=True, jitter_scale=0.5, rng=0)

        # Get EM values (sorted)
        beta = em_result["beta"]
        x_median = np.median(x_obs)
        y_at_median = beta[:, 0] + beta[:, 1] * x_median
        sort_idx = np.argsort(y_at_median)
        em_a = beta[sort_idx, 0]

        # Large jitter should deviate more from EM values
        dev_small = np.mean(np.abs(init_small["a"] - em_a))
        dev_large = np.mean(np.abs(init_large["a"] - em_a))

        assert dev_large > dev_small


class TestEMToMCMCSummary:
    """Test em_to_mcmc_summary function."""

    def test_summary_output(self, mock_em_result):
        """Test summary generation."""
        em_result, x_obs, K, n = mock_em_result

        # Suppress print output
        summary = em_to_mcmc_summary(em_result, x_obs, verbose=False)

        # Check output is DataFrame
        assert hasattr(summary, "shape")
        assert summary.shape[0] == K

        # Check columns
        expected_cols = ["component", "intercept_a", "slope_b", "variance_sigma2", "mixing_p"]
        for col in expected_cols:
            assert col in summary.columns

        # Check component numbering
        np.testing.assert_array_equal(summary["component"], np.arange(1, K + 1))

        # Check that mixing proportions sum to 1
        assert np.allclose(summary["mixing_p"].sum(), 1.0)

    def test_summary_sorting(self, mock_em_result):
        """Test that summary sorts components correctly."""
        em_result, x_obs, K, n = mock_em_result

        summary = em_to_mcmc_summary(em_result, x_obs, verbose=False)

        # Calculate y at median x
        x_median = np.median(x_obs)
        y_at_median = summary["intercept_a"] + summary["slope_b"] * x_median

        # Should be sorted
        assert np.all(np.diff(y_at_median) >= 0)


class TestEdgeCases:
    """Test edge cases and robustness."""

    def test_equal_responsibilities(self):
        """Test when all components have equal responsibilities."""
        n = 50
        K = 3

        # Equal responsibilities
        resp = np.ones((n, K)) / K

        em_result = {
            "beta": np.array([[1.0, 0.5], [2.0, -0.3], [3.0, 0.1]]),
            "sigma2": np.array([0.1, 0.15, 0.08]),
            "p": np.array([1.0 / K, 1.0 / K, 1.0 / K]),
            "resp": resp,
        }
        x_obs = np.random.uniform(0, 10, n)

        # Should still work (ties broken by argmax)
        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=False)

        assert np.all(init_params["I"].sum(axis=1) == 1), "Each observation should be assigned"

    def test_very_small_variances(self):
        """Test with very small variances."""
        n = 50

        em_result = {
            "beta": np.array([[1.0, 0.5], [2.0, -0.3]]),
            "sigma2": np.array([1e-8, 1e-9]),  # Very small
            "p": np.array([0.5, 0.5]),
            "resp": np.random.dirichlet([1, 1], size=n),
        }
        x_obs = np.random.uniform(0, 10, n)

        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=True)

        # Variances should stay positive even with jitter
        assert np.all(init_params["sigma_sq"] > 0)
        assert np.all(init_params["sigma_sq"] >= 1e-6), "Floor at 1e-6 should be applied"

    def test_extreme_mixing_proportions(self):
        """Test with very imbalanced mixing proportions."""
        n = 50

        em_result = {
            "beta": np.array([[1.0, 0.5], [2.0, -0.3], [3.0, 0.1]]),
            "sigma2": np.array([0.1, 0.15, 0.08]),
            "p": np.array([0.95, 0.04, 0.01]),  # Very imbalanced
            "resp": np.random.dirichlet([20, 1, 0.1], size=n),
        }
        x_obs = np.random.uniform(0, 10, n)

        init_params = em_to_mcmc_init(em_result, x_obs, add_jitter=True)

        # Mixing proportions should still sum to 1 and be positive
        assert np.allclose(init_params["p"].sum(), 1.0)
        assert np.all(init_params["p"] > 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_jitter_is_seeded():
    from multiline.em_to_mcmc import em_to_mcmc_init

    em = {
        "beta": np.array([[1.0, 2.0], [4.0, -1.0]]),
        "sigma2": np.array([0.02, 0.03]),
        "p": np.array([0.4, 0.6]),
        "resp": np.tile([0.4, 0.6], (50, 1)),
    }
    x = np.linspace(0, 2, 50)
    a = em_to_mcmc_init(em, x, rng=3)
    b = em_to_mcmc_init(em, x, rng=3)
    c = em_to_mcmc_init(em, x, rng=4)
    assert np.array_equal(a["beta"], b["beta"])
    assert not np.array_equal(a["beta"], c["beta"])
