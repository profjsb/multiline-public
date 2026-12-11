"""Tests for utility functions in multiline.utils module."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from multiline.em_with_lane import run_em
from multiline.initialization import manual_init
from multiline.utils import (
    em_result_to_dataframe,
    em_to_mcmc_init,
    load_em_result,
    save_em_result,
)


class TestManualInit:
    """Tests for manual_init() function."""

    def test_basic_manual_init(self):
        """Test basic manual initialization."""
        # Create simple data
        np.random.seed(42)
        n = 100
        x = np.random.randn(n)
        y = 2.0 + 3.0 * x + 0.1 * np.random.randn(n)
        X = np.column_stack([np.ones(n), x])

        # Manual initialization
        K = 2
        init = manual_init(
            y,
            X,
            K=K,
            intercepts=[2.0, 1.0],
            slopes=[3.0, 2.0],
            sigma2=[0.1, 0.2],
            p=[0.6, 0.4],
        )

        # Check structure
        assert "beta" in init
        assert "sigma2" in init
        assert "p" in init
        assert "Z" in init

        # Check shapes
        assert init["beta"].shape == (K, 2)
        assert init["sigma2"].shape == (K,)
        assert init["p"].shape == (K,)
        assert init["Z"].shape == (n, K)

        # Check values
        np.testing.assert_array_almost_equal(init["beta"][:, 0], [2.0, 1.0])
        np.testing.assert_array_almost_equal(init["beta"][:, 1], [3.0, 2.0])
        np.testing.assert_array_almost_equal(init["sigma2"], [0.1, 0.2])
        np.testing.assert_array_almost_equal(init["p"], [0.6, 0.4])

    def test_manual_init_with_x_ranges(self):
        """Test manual initialization with x-ranges."""
        np.random.seed(42)
        n = 100
        x = np.random.randn(n)
        y = 2.0 + 3.0 * x + 0.1 * np.random.randn(n)
        X = np.column_stack([np.ones(n), x])

        # Define x-ranges for two components
        x_ranges = [(-np.inf, 0.0), (0.0, np.inf)]

        init = manual_init(
            y,
            X,
            K=2,
            intercepts=[2.0, 1.0],
            slopes=[3.0, 2.0],
            x_ranges=x_ranges,
        )

        # Check that Z has hard assignments based on x-ranges
        assert init["Z"].sum() > 0  # Should have some assignments
        # Check that each row has at most one assignment
        assert np.all(init["Z"].sum(axis=1) <= 1.0)

    def test_manual_init_normalization(self):
        """Test that proportions are normalized."""
        np.random.seed(42)
        n = 50
        x = np.random.randn(n)
        y = 2.0 * x
        X = np.column_stack([np.ones(n), x])

        # Provide unnormalized proportions
        init = manual_init(
            y,
            X,
            K=2,
            intercepts=[0.0, 1.0],
            slopes=[2.0, 1.0],
            p=[3.0, 7.0],  # Unnormalized
        )

        # Should be normalized to sum to 1
        assert np.allclose(init["p"].sum(), 1.0)
        assert np.allclose(init["p"], [0.3, 0.7])

    def test_manual_init_invalid_inputs(self):
        """Test error handling for invalid inputs."""
        n = 50
        x = np.random.randn(n)
        y = x
        X = np.column_stack([np.ones(n), x])

        # Wrong number of intercepts
        with pytest.raises(ValueError, match="must have length K"):
            manual_init(y, X, K=3, intercepts=[1.0, 2.0], slopes=[1.0, 2.0, 3.0])

        # Wrong number of slopes
        with pytest.raises(ValueError, match="must have length K"):
            manual_init(y, X, K=2, intercepts=[1.0, 2.0], slopes=[1.0])


class TestEMtoMCMCConversion:
    """Tests for em_to_mcmc_init() function."""

    def test_basic_conversion(self):
        """Test basic EM to MCMC conversion."""
        # Create simple EM result
        n, K = 100, 2
        em_result = {
            "p": np.array([0.6, 0.4]),
            "beta": np.array([[2.0, 3.0], [1.0, 2.0]]),
            "sigma2": np.array([0.1, 0.2]),
            "resp": np.random.dirichlet([1, 1], size=n),
        }

        # Convert
        theta_0 = em_to_mcmc_init(em_result)

        # Check structure
        assert "p" in theta_0
        assert "a" in theta_0
        assert "b" in theta_0
        assert "sigma_sq" in theta_0
        assert "I" in theta_0

        # Check shapes
        assert theta_0["p"].shape == (K,)
        assert theta_0["a"].shape == (K,)
        assert theta_0["b"].shape == (K,)
        assert theta_0["sigma_sq"].shape == (K,)
        assert theta_0["I"].shape == (n, K)

        # Check values
        np.testing.assert_array_equal(theta_0["a"], em_result["beta"][:, 0])
        np.testing.assert_array_equal(theta_0["b"], em_result["beta"][:, 1])
        np.testing.assert_array_equal(theta_0["sigma_sq"], em_result["sigma2"])

    def test_conversion_with_background(self):
        """Test conversion with background component."""
        n, K = 100, 2
        em_result = {
            "p": np.array([0.1, 0.6, 0.3]),  # [background, comp1, comp2]
            "beta": np.array([[2.0, 3.0], [1.0, 2.0]]),  # No background in beta
            "sigma2": np.array([0.1, 0.2]),
            "resp": np.random.dirichlet([1, 1, 1], size=n),
        }

        # Convert with background
        theta_0 = em_to_mcmc_init(em_result, has_background=True)

        # Should have K components (background removed)
        assert theta_0["p"].shape == (K,)
        assert theta_0["I"].shape == (n, K)

        # Proportions should be renormalized
        assert np.allclose(theta_0["p"].sum(), 1.0)

    def test_conversion_hard_vs_soft(self):
        """Test hard vs soft label conversion."""
        n, K = 50, 2
        resp = np.zeros((n, K))
        resp[:25, 0] = 0.9
        resp[:25, 1] = 0.1
        resp[25:, 0] = 0.1
        resp[25:, 1] = 0.9

        em_result = {
            "p": np.array([0.5, 0.5]),
            "beta": np.array([[0.0, 1.0], [1.0, 2.0]]),
            "sigma2": np.array([0.1, 0.1]),
            "resp": resp,
        }

        # Hard labels
        theta_hard = em_to_mcmc_init(em_result, use_hard_labels=True)
        assert theta_hard["I"].dtype == int
        assert np.all(np.sum(theta_hard["I"], axis=1) == 1)  # Each row sums to 1

        # Soft labels
        theta_soft = em_to_mcmc_init(em_result, use_hard_labels=False)
        assert theta_soft["I"].dtype == float
        np.testing.assert_array_almost_equal(theta_soft["I"], resp)


class TestSaveLoad:
    """Tests for save/load functions."""

    def test_save_load_pickle(self):
        """Test save and load with pickle."""
        # Create EM result
        n, K = 50, 2
        em_result = {
            "p": np.array([0.6, 0.4]),
            "beta": np.array([[2.0, 3.0], [1.0, 2.0]]),
            "sigma2": np.array([0.1, 0.2]),
            "resp": np.random.dirichlet([1, 1], size=n),
            "hard_labels": np.random.randint(0, K, size=n),
            "ll_history": [-100.0, -90.0, -85.0],
            "assignment_mode": "soft",
        }

        metadata = {"K": K, "n": n, "date": "2025-01-15"}

        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_result.pkl"

            save_em_result(em_result, filepath, metadata=metadata)
            loaded_result, loaded_metadata = load_em_result(filepath)

            # Check that results match
            assert loaded_result.keys() == em_result.keys()
            np.testing.assert_array_equal(loaded_result["p"], em_result["p"])
            np.testing.assert_array_equal(loaded_result["beta"], em_result["beta"])
            np.testing.assert_array_equal(loaded_result["sigma2"], em_result["sigma2"])
            assert loaded_metadata == metadata

    def test_save_load_xarray(self):
        """Test save and load with xarray (if available)."""
        pytest.importorskip("xarray")  # Skip if xarray not installed

        from multiline.utils import load_em_result_xarray, save_em_result_xarray

        # Create EM result
        n, K = 50, 2
        x = np.random.randn(n)
        y = np.random.randn(n)

        em_result = {
            "p": np.array([0.6, 0.4]),
            "beta": np.array([[2.0, 3.0], [1.0, 2.0]]),
            "sigma2": np.array([0.1, 0.2]),
            "resp": np.random.dirichlet([1, 1], size=n),
            "hard_labels": np.random.randint(0, K, size=n),
            "ll_history": [-100.0, -90.0, -85.0],
            "assignment_mode": "soft",
        }

        metadata = {"method": "EM", "date": "2025-01-15"}

        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_result.nc"

            save_em_result_xarray(em_result, filepath, x=x, y=y, metadata=metadata)
            loaded_result, ds = load_em_result_xarray(filepath)

            # Check that results match
            np.testing.assert_array_equal(loaded_result["p"], em_result["p"])
            np.testing.assert_array_equal(loaded_result["beta"], em_result["beta"])
            np.testing.assert_array_equal(loaded_result["sigma2"], em_result["sigma2"])

            # Check xarray dataset
            assert "x" in ds
            assert "y" in ds
            np.testing.assert_array_equal(ds.x.values, x)
            np.testing.assert_array_equal(ds.y.values, y)


class TestDataframeConversion:
    """Tests for em_result_to_dataframe()."""

    def test_basic_dataframe(self):
        """Test basic DataFrame conversion."""
        n, K = 50, 2
        x = np.random.randn(n)
        y = np.random.randn(n)

        em_result = {
            "p": np.array([0.6, 0.4]),
            "beta": np.array([[2.0, 3.0], [1.0, 2.0]]),
            "sigma2": np.array([0.1, 0.2]),
            "resp": np.random.dirichlet([1, 1], size=n),
            "hard_labels": np.random.randint(0, K, size=n),
        }

        df = em_result_to_dataframe(em_result, x=x, y=y)

        # Check structure
        assert len(df) == n
        assert "observation_id" in df.columns
        assert "x" in df.columns
        assert "y" in df.columns
        assert "hard_label" in df.columns
        assert "resp_0" in df.columns
        assert "resp_1" in df.columns
        assert "fitted_value" in df.columns
        assert "residual" in df.columns

        # Check values
        np.testing.assert_array_equal(df.x.values, x)
        np.testing.assert_array_equal(df.y.values, y)
        np.testing.assert_array_equal(df.hard_label.values, em_result["hard_labels"])


class TestIntegration:
    """Integration tests for full workflow."""

    def test_em_to_mcmc_workflow(self):
        """Test full EM → save → load → MCMC conversion workflow."""
        # Generate simple data
        np.random.seed(42)
        n = 100
        x = np.linspace(-2, 2, n)
        # Two groups
        group1 = x < 0
        group2 = x >= 0
        y = np.zeros(n)
        y[group1] = 1.0 + 2.0 * x[group1] + 0.1 * np.random.randn(group1.sum())
        y[group2] = 0.5 + 3.0 * x[group2] + 0.1 * np.random.randn(group2.sum())

        X = np.column_stack([np.ones(n), x])

        # Run EM
        em_result = run_em(y, X, K=2, maxiter=50, seed=42, verbose=False)

        # Save
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_fit.pkl"
            save_em_result(em_result, filepath, metadata={"n": n, "K": 2})

            # Load
            loaded_result, metadata = load_em_result(filepath)

            # Convert to MCMC format
            theta_0 = em_to_mcmc_init(loaded_result)

            # Check that conversion produces valid MCMC initialization
            assert all(key in theta_0 for key in ["p", "a", "b", "sigma_sq", "I"])
            assert theta_0["p"].shape == (2,)
            assert theta_0["a"].shape == (2,)
            assert theta_0["b"].shape == (2,)
            assert theta_0["sigma_sq"].shape == (2,)
            assert theta_0["I"].shape == (n, 2)

            # Check that I is one-hot
            assert np.all(theta_0["I"].sum(axis=1) == 1)
            assert np.all((theta_0["I"] == 0) | (theta_0["I"] == 1))

    def test_manual_init_to_em(self):
        """Test manual init → EM workflow."""
        # Generate data
        np.random.seed(123)
        n = 100
        x = np.random.randn(n)
        y = 2.0 + 3.0 * x + 0.2 * np.random.randn(n)
        X = np.column_stack([np.ones(n), x])

        # Manual initialization close to truth
        init_params = manual_init(
            y,
            X,
            K=2,
            intercepts=[2.0, 1.0],
            slopes=[3.0, 2.0],
            sigma2=[0.1, 0.1],
            p=[0.7, 0.3],
        )

        # Run EM with manual initialization
        em_result = run_em(
            y,
            X,
            K=2,
            maxiter=50,
            init_method="manual",
            init_params=init_params,
            verbose=False,
            seed=123,
        )

        # Check that EM ran successfully
        assert "p" in em_result
        assert "beta" in em_result
        assert "sigma2" in em_result
        assert len(em_result["ll_history"]) > 0

        # Convert to DataFrame
        df = em_result_to_dataframe(em_result, x=x, y=y)
        assert len(df) == n
        assert "residual" in df.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
