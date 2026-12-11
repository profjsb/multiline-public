"""Tests for I/O utilities (NetCDF output with metadata)."""

import tempfile
from pathlib import Path

import arviz as az
import numpy as np
import pytest
import xarray as xr

from multiline.io_utils import (
    get_git_info,
    load_em_results,
    load_mcmc_results,
    mcmc_to_inference_data,
    save_em_results,
    save_mcmc_results,
)


class TestGitInfo:
    """Test git information retrieval."""

    def test_get_git_info_returns_dict(self):
        """Test that get_git_info returns a dictionary with expected keys."""
        info = get_git_info()
        assert isinstance(info, dict)
        assert "commit_hash" in info
        assert "branch" in info
        assert "is_dirty" in info
        assert "remote_url" in info

    def test_get_git_info_values_are_strings(self):
        """Test that all git info values are strings."""
        info = get_git_info()
        for key, val in info.items():
            assert isinstance(val, str), f"{key} should be string, got {type(val)}"


class TestEMIO:
    """Test EM results I/O."""

    def test_save_load_em_basic(self):
        """Test basic EM save/load roundtrip."""
        # Create mock EM results
        K = 3
        n = 100
        results = {
            "beta": np.random.randn(K, 2),
            "sigma2": np.abs(np.random.randn(K)),
            "p": np.array([0.3, 0.5, 0.2]),
            "resp": np.random.rand(n, K),
            "ll_history": [100.0, 120.0, 130.0, 135.0],
            "log_likelihood": 135.0,
            "best_seed": 42,
            "ll_range": 5.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_test.nc"

            # Save
            save_em_results(results, filepath)
            assert filepath.exists()

            # Load
            loaded = load_em_results(filepath)

            # Check arrays
            np.testing.assert_allclose(loaded["beta"], results["beta"])
            np.testing.assert_allclose(loaded["sigma2"], results["sigma2"])
            np.testing.assert_allclose(loaded["p"], results["p"])
            np.testing.assert_allclose(loaded["resp"], results["resp"])

            # Check scalars
            assert loaded["log_likelihood"] == results["log_likelihood"]
            assert loaded["best_seed"] == results["best_seed"]
            assert loaded["ll_range"] == results["ll_range"]

            # Check ll_history
            assert len(loaded["ll_history"]) == len(results["ll_history"])

    def test_save_em_with_metadata(self):
        """Test EM save with data info and metadata."""
        K = 2
        results = {
            "beta": np.random.randn(K, 2),
            "sigma2": np.abs(np.random.randn(K)),
            "p": np.array([0.6, 0.4]),
            "ll_history": [50.0, 60.0],
        }

        data_info = {"filename": "test_data.txt", "n_obs": 500}
        metadata = {"user": "test_user", "purpose": "testing"}

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_meta.nc"
            save_em_results(results, filepath, data_info=data_info, metadata=metadata)

            # Check metadata in file
            ds = xr.open_dataset(filepath)
            assert ds.attrs["data_filename"] == "test_data.txt"
            assert ds.attrs["data_n_obs"] == "500"
            assert ds.attrs["meta_user"] == "test_user"
            assert ds.attrs["meta_purpose"] == "testing"
            assert "git_commit_hash" in ds.attrs
            assert "created" in ds.attrs
            ds.close()

    def test_save_em_without_resp(self):
        """Test EM save without responsibilities array."""
        K = 2
        results = {
            "beta": np.random.randn(K, 2),
            "sigma2": np.abs(np.random.randn(K)),
            "p": np.array([0.5, 0.5]),
            "ll_history": [10.0, 20.0],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_no_resp.nc"
            save_em_results(results, filepath)

            loaded = load_em_results(filepath)
            assert "resp" not in loaded
            np.testing.assert_allclose(loaded["beta"], results["beta"])


class TestMCMCIO:
    """Test MCMC results I/O."""

    def test_mcmc_to_inference_data_basic(self):
        """Test basic MCMC to InferenceData conversion."""
        # Create mock MCMC samples
        K = 2
        n = 50
        n_samples = 100

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.6, 0.4]) + np.random.randn(K) * 0.01,
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        # Convert
        idata = mcmc_to_inference_data(samples, burnin=0)

        # Check structure
        assert isinstance(idata, az.InferenceData)
        assert hasattr(idata, "posterior")

        # Check dimensions
        assert idata.posterior.sizes["draw"] == n_samples
        assert idata.posterior.sizes["component"] == K

        # Check variables
        assert "intercept" in idata.posterior
        assert "slope" in idata.posterior
        assert "sigma2" in idata.posterior
        assert "p" in idata.posterior
        assert "x_true" in idata.posterior
        assert "assigned_component" in idata.posterior

    def test_mcmc_to_inference_data_with_burnin(self):
        """Test MCMC conversion with burnin."""
        K = 2
        n = 30
        n_samples = 100
        burnin = 20

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.5, 0.5]),
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        idata = mcmc_to_inference_data(samples, burnin=burnin)

        # Should have n_samples - burnin draws
        assert idata.posterior.sizes["draw"] == n_samples - burnin

    def test_mcmc_to_inference_data_with_thinning(self):
        """Test MCMC conversion with thinning."""
        K = 2
        n = 30
        n_samples = 100
        thin = 5

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.5, 0.5]),
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        idata = mcmc_to_inference_data(samples, thin=thin)

        # Should have n_samples // thin draws
        assert idata.posterior.sizes["draw"] == n_samples // thin

    def test_mcmc_with_observed_data(self):
        """Test MCMC conversion with observed data."""
        K = 2
        n = 50
        n_samples = 50

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.6, 0.4]),
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        # Add observed data
        data_dict = {
            "y_obs": np.random.randn(n),
            "x_obs": np.random.randn(n),
            "sigma_x": np.ones(n) * 0.01,
            "sigma_y": np.ones(n) * 0.05,
        }

        idata = mcmc_to_inference_data(samples, data_dict=data_dict)

        # Check observed_data is present
        assert hasattr(idata, "observed_data")
        assert "y_obs" in idata.observed_data
        assert "x_obs" in idata.observed_data
        assert "sigma_x" in idata.observed_data
        assert "sigma_y" in idata.observed_data

        # Check dimensions match
        assert idata.observed_data.sizes["observation"] == n

    def test_mcmc_with_metadata(self):
        """Test MCMC conversion with full metadata."""
        K = 2
        n = 30
        n_samples = 50

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.5, 0.5]),
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        data_info = {"filename": "test.txt", "n_obs": n}
        metadata = {"experiment": "test_run", "version": "1.0"}

        idata = mcmc_to_inference_data(samples, data_info=data_info, metadata=metadata)

        # Check metadata
        assert idata.posterior.attrs["data_filename"] == "test.txt"
        assert idata.posterior.attrs["meta_experiment"] == "test_run"
        assert "git_commit_hash" in idata.posterior.attrs
        assert "created" in idata.posterior.attrs

    @pytest.mark.slow
    def test_save_load_mcmc_roundtrip(self):
        """Test MCMC save/load roundtrip."""
        K = 2
        n = 30
        n_samples = 50

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.6, 0.4]),
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "mcmc_test.nc"

            try:
                # Save
                save_mcmc_results(samples, filepath, burnin=10)
                assert filepath.exists()

                # Load
                loaded = load_mcmc_results(filepath)

                # Check structure
                assert isinstance(loaded, az.InferenceData)
                assert hasattr(loaded, "posterior")
                assert loaded.posterior.sizes["draw"] == n_samples - 10
            except RuntimeError as e:
                if "H5DSis_scale" in str(e):
                    pytest.skip(
                        "Skipping due to h5py/h5netcdf dimension scale compatibility issue in CI"
                    )
                raise

    def test_mcmc_with_lambda(self):
        """Test MCMC conversion with Student-t lambda parameter."""
        K = 2
        n = 30
        n_samples = 40

        samples = []
        for _ in range(n_samples):
            samples.append(
                {
                    "beta": np.random.randn(K, 2),
                    "sigma2": np.abs(np.random.randn(K)),
                    "p": np.array([0.5, 0.5]),
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                    "lambda": np.ones((n, K)),  # Student-t scaling
                }
            )

        idata = mcmc_to_inference_data(samples)

        # Check lambda is included
        assert "lambda" in idata.posterior
        assert idata.posterior["lambda"].dims == ("chain", "draw", "observation", "component")


class TestIntegration:
    """Integration tests with actual EM/MCMC functions."""

    def test_em_netcdf_workflow(self):
        """Test complete EM workflow with NetCDF output."""
        from multiline.em_with_lane import run_em_with_errors

        # Generate simple data
        np.random.seed(42)
        n = 200
        K = 2

        x_obs = np.random.randn(n) * 0.5 + 2.0
        y_obs = -3 * x_obs + np.random.randn(n) * 0.1
        y_obs[100:] = -5 * x_obs[100:] + 2 + np.random.randn(100) * 0.1
        sigma_x = np.ones(n) * 0.01
        sigma_y = np.ones(n) * 0.05

        # Run EM
        results = run_em_with_errors(y_obs, x_obs, sigma_x, sigma_y, K=K, maxiter=50)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "em_integration.nc"

            # Save with metadata
            save_em_results(
                results, filepath, data_info={"n_obs": n, "K": K}, metadata={"test": "integration"}
            )

            # Load and verify
            loaded = load_em_results(filepath)
            assert loaded["beta"].shape == (K, 2)
            assert loaded["_dataset"].attrs["meta_test"] == "integration"

    def test_mcmc_arviz_workflow(self):
        """Test MCMC -> ArviZ workflow."""
        # Create realistic MCMC samples
        K = 2
        n = 100
        n_samples = 100

        samples = []
        np.random.seed(42)
        for _ in range(n_samples):
            # Simulate random walk around true values
            beta = np.array([[-3.0, -2.8], [-5.0, -3.0]]) + np.random.randn(K, 2) * 0.1
            samples.append(
                {
                    "beta": beta,
                    "sigma2": np.array([0.1, 0.15]) + np.abs(np.random.randn(K)) * 0.01,
                    "p": np.array([0.6, 0.4]) + np.random.randn(K) * 0.01,
                    "Z": np.eye(K)[np.random.choice(K, size=n)],
                    "x_true": np.random.randn(n),
                }
            )

        # Create InferenceData
        idata = mcmc_to_inference_data(samples, burnin=20)

        # Test ArviZ functions work
        summary = az.summary(idata)
        # Check that intercept and slope parameters are in the summary
        index_str = " ".join(summary.index.tolist())
        assert "intercept[0]" in index_str
        assert "slope[0]" in index_str

        # Test saving/loading through ArviZ
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "mcmc_arviz.nc"
            try:
                idata.to_netcdf(filepath)

                loaded = az.from_netcdf(filepath)
                assert loaded.posterior.sizes["draw"] == 80  # 100 - 20 burnin
            except RuntimeError as e:
                if "H5DSis_scale" in str(e):
                    pytest.skip(
                        "Skipping due to h5py/h5netcdf dimension scale compatibility issue in CI"
                    )
                raise


def test_mcmc_to_inference_data_multiple_chains():
    from multiline.io_utils import mcmc_to_inference_data

    rng = np.random.default_rng(0)

    def chain(n_draws):
        return [
            {
                "beta": rng.normal(size=(2, 2)),
                "sigma2": rng.random(2),
                "p": np.array([0.5, 0.5]),
                "Z": np.eye(2, dtype=int)[rng.integers(0, 2, 5)],
            }
            for _ in range(n_draws)
        ]

    chains = [chain(10), chain(10), chain(10)]
    idata = mcmc_to_inference_data(chains, burnin=4, thin=2)
    post = idata.posterior
    assert post.sizes["chain"] == 3 and post.sizes["draw"] == 3
    assert post.attrs["n_chains"] == 3 and post.attrs["total_samples"] == 10
    assert np.isclose(post["intercept"].values[1, 0, 0], chains[1][4]["beta"][0, 0])
    with pytest.raises(ValueError, match="same number"):
        mcmc_to_inference_data([chain(10), chain(8)])
    with pytest.raises(ValueError, match="same number of input draws"):
        mcmc_to_inference_data([chain(10), chain(9)], burnin=4, thin=2)
    with_lambda = chain(10)
    for d in with_lambda:
        d["lambda"] = np.ones((5, 2))
    with pytest.raises(ValueError, match="same variables"):
        mcmc_to_inference_data([chain(10), with_lambda])
    no_z = chain(10)
    for d in no_z:
        del d["Z"]
    with pytest.raises(ValueError, match="same variables"):
        mcmc_to_inference_data([no_z, chain(10)])


def test_relabel_posterior_is_label_invariant():
    import xarray as xr

    from multiline.io_utils import relabel_posterior

    a = np.array([[[1.0, 5.0], [5.0, 1.0]]])  # (chain, draw, K): draw 1 is swapped
    b = np.zeros_like(a)
    s2 = np.array([[[0.1, 0.2], [0.2, 0.1]]])
    assigned = np.array([[[0, 1, 1], [1, 0, 0]]], dtype=np.int8)
    post = xr.Dataset(
        {
            "intercept": (("chain", "draw", "component"), a),
            "slope": (("chain", "draw", "component"), b),
            "sigma2": (("chain", "draw", "component"), s2),
            "assigned_component": (("chain", "draw", "observation"), assigned),
            "lambda": (
                ("chain", "draw", "observation", "component"),
                np.array([[[[1, 2], [3, 4], [5, 6]], [[2, 1], [4, 3], [6, 5]]]], float),
            ),
        }
    )
    out = relabel_posterior(post, 0.0)
    # Draw 1's components were swapped; every observation's lambda follows.
    assert np.allclose(out["lambda"].values[0, 1], [[1, 2], [3, 4], [5, 6]])
    assert np.allclose(out["lambda"].values[0, 0], [[1, 2], [3, 4], [5, 6]])
    assert np.allclose(out["intercept"].values, [[[1, 5], [1, 5]]])
    assert np.allclose(out["sigma2"].values, [[[0.1, 0.2], [0.1, 0.2]]])
    assert np.array_equal(out["assigned_component"].values, [[[0, 1, 1], [0, 1, 1]]])
    assert np.allclose(post["intercept"].values, a)  # input untouched


def test_relabel_posterior_lazy_dataset_matches_in_memory(tmp_path):
    """A posterior opened with cache=False relabels like an in-memory one."""
    import xarray as xr

    from multiline.io_utils import relabel_posterior

    a = np.array([[[1.0, 5.0], [5.0, 1.0]]])
    post = xr.Dataset(
        {
            "intercept": (("chain", "draw", "component"), a),
            "slope": (("chain", "draw", "component"), np.zeros_like(a)),
            "sigma2": (("chain", "draw", "component"), np.array([[[0.1, 0.2], [0.2, 0.1]]])),
        }
    )
    path = tmp_path / "post.nc"
    post.to_netcdf(path, engine="netcdf4")
    with xr.open_dataset(path, engine="netcdf4", cache=False) as lazy:
        out = relabel_posterior(lazy, 0.0)
        assert np.allclose(out["intercept"].values, [[[1, 5], [1, 5]]])
        assert np.allclose(out["sigma2"].values, [[[0.1, 0.2], [0.1, 0.2]]])
        assert np.allclose(lazy["intercept"].values, a)  # input untouched
