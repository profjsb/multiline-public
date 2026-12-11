"""Tests for caching utilities.

These tests verify that:
1. Cache keys are generated correctly from function signatures
2. Cache is invalidated when code changes
3. Cache is invalidated when arguments change
4. Cache is reused when nothing changes
5. Multiple cache files can coexist
"""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from multiline.cache_utils import (
    CacheMetadata,
    cached_computation,
    compute_function_hash,
    compute_hash,
    generate_cache_key,
    should_use_cache,
)


class TestComputeHash:
    """Test compute_hash function with various input types."""

    def test_hash_scalar_int(self):
        """Test hashing integer."""
        h1 = compute_hash(42)
        h2 = compute_hash(42)
        h3 = compute_hash(43)

        assert h1 == h2, "Same integer should produce same hash"
        assert h1 != h3, "Different integers should produce different hashes"

    def test_hash_scalar_float(self):
        """Test hashing float."""
        h1 = compute_hash(3.14)
        h2 = compute_hash(3.14)
        h3 = compute_hash(3.15)

        assert h1 == h2
        assert h1 != h3

    def test_hash_string(self):
        """Test hashing string."""
        h1 = compute_hash("hello")
        h2 = compute_hash("hello")
        h3 = compute_hash("world")

        assert h1 == h2
        assert h1 != h3

    def test_hash_numpy_array(self):
        """Test hashing numpy array."""
        arr1 = np.array([1, 2, 3])
        arr2 = np.array([1, 2, 3])
        arr3 = np.array([1, 2, 4])

        h1 = compute_hash(arr1)
        h2 = compute_hash(arr2)
        h3 = compute_hash(arr3)

        assert h1 == h2, "Same array should produce same hash"
        assert h1 != h3, "Different arrays should produce different hashes"

    def test_hash_dict(self):
        """Test hashing dictionary."""
        d1 = {"a": 1, "b": 2}
        d2 = {"b": 2, "a": 1}  # Different order
        d3 = {"a": 1, "b": 3}

        h1 = compute_hash(d1)
        h2 = compute_hash(d2)
        h3 = compute_hash(d3)

        assert h1 == h2, "Dicts with same keys/values should produce same hash (order-independent)"
        assert h1 != h3, "Dicts with different values should produce different hashes"

    def test_hash_list(self):
        """Test hashing list."""
        l1 = [1, 2, 3]
        l2 = [1, 2, 3]
        l3 = [1, 2, 4]

        h1 = compute_hash(l1)
        h2 = compute_hash(l2)
        h3 = compute_hash(l3)

        assert h1 == h2
        assert h1 != h3

    def test_hash_nested_structure(self):
        """Test hashing nested data structures."""
        obj1 = {"data": np.array([1, 2, 3]), "params": {"K": 4, "nu": 5.0}, "flags": [True, False]}
        obj2 = {"data": np.array([1, 2, 3]), "params": {"K": 4, "nu": 5.0}, "flags": [True, False]}
        obj3 = {
            "data": np.array([1, 2, 3]),
            "params": {"K": 4, "nu": 5.1},  # Changed
            "flags": [True, False],
        }

        h1 = compute_hash(obj1)
        h2 = compute_hash(obj2)
        h3 = compute_hash(obj3)

        assert h1 == h2
        assert h1 != h3

    def test_hash_none(self):
        """Test hashing None."""
        h1 = compute_hash(None)
        h2 = compute_hash(None)

        assert h1 == h2

    def test_hash_path(self):
        """Test hashing Path object."""
        p1 = Path("/some/path")
        p2 = Path("/some/path")
        p3 = Path("/other/path")

        h1 = compute_hash(p1)
        h2 = compute_hash(p2)
        h3 = compute_hash(p3)

        assert h1 == h2
        assert h1 != h3


class TestComputeFunctionHash:
    """Test compute_function_hash function."""

    def test_hash_simple_function(self):
        """Test hashing simple function."""

        def func1():
            return 42

        def func2():
            return 42

        def func3():
            return 43

        h1 = compute_function_hash(func1)
        h2 = compute_function_hash(func2)
        h3 = compute_function_hash(func3)

        # Note: func1 and func2 have same implementation but different line numbers
        # in the source, so they get different hashes. This is actually correct behavior
        # - we want to detect ANY source code change, including location.

        # Same function called twice should produce same hash
        h1_again = compute_function_hash(func1)
        assert h1 == h1_again

        # Different source code should produce different hash
        assert h1 != h2
        assert h1 != h3

    def test_hash_function_with_args(self):
        """Test hashing function with arguments."""

        def func_v1(x, y):
            return x + y

        def func_v2(x, y):
            return x * y  # Changed implementation

        h1 = compute_function_hash(func_v1)
        h2 = compute_function_hash(func_v2)

        assert h1 != h2, "Different implementations should produce different hashes"

    def test_hash_builtin_function(self):
        """Test hashing built-in function (no source available)."""
        h1 = compute_function_hash(len)
        h2 = compute_function_hash(len)

        assert h1 == h2, "Built-in function should produce consistent hash"


class TestGenerateCacheKey:
    """Test generate_cache_key function."""

    def test_cache_key_changes_with_function(self):
        """Cache key should change when function changes."""

        def func_v1(x):
            return x * 2

        def func_v2(x):
            return x * 3

        key1 = generate_cache_key(func_v1, (10,), {})
        key2 = generate_cache_key(func_v2, (10,), {})

        assert key1 != key2

    def test_cache_key_changes_with_args(self):
        """Cache key should change when arguments change."""

        def func(x):
            return x * 2

        key1 = generate_cache_key(func, (10,), {})
        key2 = generate_cache_key(func, (20,), {})

        assert key1 != key2

    def test_cache_key_changes_with_kwargs(self):
        """Cache key should change when keyword arguments change."""

        def func(x, y=5):
            return x + y

        key1 = generate_cache_key(func, (10,), {"y": 5})
        key2 = generate_cache_key(func, (10,), {"y": 6})

        assert key1 != key2

    def test_cache_key_changes_with_code_deps(self, tmp_path):
        """Cache key should change when code dependencies change."""

        def func(x):
            return x

        # Create test file
        code_file = tmp_path / "code.py"
        code_file.write_text("def helper(): return 1")

        key1 = generate_cache_key(func, (10,), {}, [code_file])

        # Modify file
        code_file.write_text("def helper(): return 2")

        key2 = generate_cache_key(func, (10,), {}, [code_file])

        assert key1 != key2, "Cache key should change when dependency changes"

    def test_cache_key_stable_when_nothing_changes(self):
        """Cache key should be stable when nothing changes."""

        def func(x, y=5):
            return x + y

        key1 = generate_cache_key(func, (10,), {"y": 5})
        key2 = generate_cache_key(func, (10,), {"y": 5})

        assert key1 == key2, "Cache key should be stable"


class TestCacheMetadata:
    """Test CacheMetadata class."""

    def test_metadata_to_dict_and_back(self):
        """Test serialization and deserialization."""
        metadata = CacheMetadata(
            cache_key="abc123",
            function_name="test_func",
            function_hash="def456",
            args_hash="ghi789",
            kwargs_hash="jkl012",
            code_dependencies={"file.py": "hash123"},
            creation_time=1234567890.0,
        )

        # Convert to dict
        data = metadata.to_dict()

        # Convert back
        metadata2 = CacheMetadata.from_dict(data)

        assert metadata2.cache_key == metadata.cache_key
        assert metadata2.function_name == metadata.function_name
        assert metadata2.function_hash == metadata.function_hash
        assert metadata2.args_hash == metadata.args_hash
        assert metadata2.kwargs_hash == metadata.kwargs_hash
        assert metadata2.code_dependencies == metadata.code_dependencies
        assert metadata2.creation_time == metadata.creation_time


class TestShouldUseCache:
    """Test should_use_cache function."""

    def test_should_use_cache_when_key_matches(self, tmp_path):
        """Should use cache when key matches."""
        cache_path = tmp_path / "cache.nc"
        key_path = cache_path.with_suffix(".key")

        # Create fake cache file with metadata
        ds = xr.Dataset({"x": (("dim",), [1, 2, 3])})
        metadata = CacheMetadata(
            cache_key="test_key",
            function_name="test",
            function_hash="hash",
            args_hash="args",
            kwargs_hash="kwargs",
            code_dependencies={},
            creation_time=time.time(),
        )
        ds.attrs["cache_metadata"] = json.dumps(metadata.to_dict())
        ds.to_netcdf(cache_path)
        ds.close()

        # Create key file (required for cache validation)
        key_path.write_text("test_key")

        # Check with same key
        assert should_use_cache(cache_path, "test_key")

    def test_should_not_use_cache_when_key_differs(self, tmp_path):
        """Should not use cache when key differs."""
        cache_path = tmp_path / "cache.nc"

        # Create fake cache file
        ds = xr.Dataset({"x": (("dim",), [1, 2, 3])})
        metadata = CacheMetadata(
            cache_key="old_key",
            function_name="test",
            function_hash="hash",
            args_hash="args",
            kwargs_hash="kwargs",
            code_dependencies={},
            creation_time=time.time(),
        )
        ds.attrs["cache_metadata"] = json.dumps(metadata.to_dict())
        ds.to_netcdf(cache_path)
        ds.close()

        # Check with different key
        assert not should_use_cache(cache_path, "new_key")

    def test_should_not_use_cache_when_file_missing(self, tmp_path):
        """Should not use cache when file doesn't exist."""
        cache_path = tmp_path / "nonexistent.nc"

        assert not should_use_cache(cache_path, "any_key")

    def test_should_not_use_cache_when_no_metadata(self, tmp_path):
        """Should not use cache when metadata is missing."""
        cache_path = tmp_path / "cache.nc"

        # Create cache file without metadata
        ds = xr.Dataset({"x": (("dim",), [1, 2, 3])})
        ds.to_netcdf(cache_path)
        ds.close()

        assert not should_use_cache(cache_path, "any_key")

    def test_should_not_use_cache_when_code_dep_changed(self, tmp_path):
        """Should not use cache when code dependency changed."""
        cache_path = tmp_path / "cache.nc"
        code_file = tmp_path / "code.py"

        # Create code file
        code_file.write_text("def func(): return 1")
        old_hash = hashlib.md5(b"def func(): return 1").hexdigest()

        # Create cache with old code hash
        ds = xr.Dataset({"x": (("dim",), [1, 2, 3])})
        metadata = CacheMetadata(
            cache_key="test_key",
            function_name="test",
            function_hash="hash",
            args_hash="args",
            kwargs_hash="kwargs",
            code_dependencies={str(code_file): old_hash},
            creation_time=time.time(),
        )
        ds.attrs["cache_metadata"] = json.dumps(metadata.to_dict())
        ds.to_netcdf(cache_path)
        ds.close()

        # Modify code file
        code_file.write_text("def func(): return 2")

        # Should invalidate cache
        assert not should_use_cache(cache_path, "test_key", [code_file])

    def test_should_not_use_cache_when_code_dep_missing(self, tmp_path):
        """Should not use cache when required code dependency is missing."""
        cache_path = tmp_path / "cache.nc"
        key_path = cache_path.with_suffix(".key")
        code_file = tmp_path / "missing_code.py"

        # Create fake cache file
        ds = xr.Dataset({"x": (("dim",), [1, 2, 3])})
        ds.to_netcdf(cache_path)
        ds.close()

        # Create key file
        key_path.write_text("test_key")

        # Code file doesn't exist - cache should be invalid
        assert not should_use_cache(cache_path, "test_key", code_dependencies=[code_file])


class TestCachedComputationDecorator:
    """Test cached_computation decorator."""

    def test_decorator_caches_result(self, tmp_path):
        """Decorator should cache function result."""
        call_count = {"count": 0}

        @cached_computation(cache_dir=tmp_path, cache_name="test_cache", verbose=False)
        def expensive_func(x):
            call_count["count"] += 1
            # Return a NetCDF file path (simulating EM/MCMC output)
            result_path = tmp_path / "test_cache.nc"
            ds = xr.Dataset({"result": (("dim",), [x * 2])})
            ds.to_netcdf(result_path)
            ds.close()
            return result_path

        # First call - should compute
        result1 = expensive_func(10)
        assert call_count["count"] == 1
        assert isinstance(result1, Path)

        # Second call with same args - should use cache
        result2 = expensive_func(10)
        assert call_count["count"] == 1, "Should not recompute"
        assert result2 == result1

    def test_decorator_recomputes_when_args_change(self, tmp_path):
        """Decorator should recompute when arguments change."""
        call_count = {"count": 0}

        @cached_computation(cache_dir=tmp_path, cache_name="test_cache", verbose=False)
        def func(x):
            call_count["count"] += 1
            result_path = tmp_path / "test_cache.nc"
            ds = xr.Dataset({"result": (("dim",), [x])})
            ds.to_netcdf(result_path)
            ds.close()
            return result_path

        # Call with x=10
        func(10)
        assert call_count["count"] == 1

        # Call with x=20 - should recompute
        func(20)
        assert call_count["count"] == 2

    def test_decorator_recomputes_when_code_changes(self, tmp_path):
        """Decorator should recompute when code dependencies change."""
        code_file = tmp_path / "dependency.py"
        code_file.write_text("VERSION = 1")

        call_count = {"count": 0}

        @cached_computation(
            cache_dir=tmp_path,
            cache_name="test_cache",
            code_dependencies=[code_file],
            verbose=False,
        )
        def func(x):
            call_count["count"] += 1
            result_path = tmp_path / "test_cache.nc"
            ds = xr.Dataset({"result": (("dim",), [x])})
            ds.to_netcdf(result_path)
            ds.close()
            return result_path

        # First call
        func(10)
        assert call_count["count"] == 1

        # Second call - should use cache
        func(10)
        assert call_count["count"] == 1

        # Modify dependency
        code_file.write_text("VERSION = 2")

        # Third call - should recompute
        func(10)
        assert call_count["count"] == 2


class TestIntegrationScenarios:
    """Integration tests simulating real usage patterns."""

    def test_typical_em_workflow(self, tmp_path):
        """Test caching in typical EM workflow."""

        # Simulate EM function
        @cached_computation(cache_dir=tmp_path, cache_name="em_results", verbose=True)
        def run_em(data, k=4, nu=5.0):
            """Simulated EM function."""
            # Always use the same base name for caching to work
            result_path = tmp_path / "em_results.nc"

            # If file exists and is open, close any handles
            if result_path.exists():
                result_path.unlink()

            # Simulate EM computation
            ds = xr.Dataset(
                {
                    "beta": (("component", "coef"), np.random.randn(k, 2)),
                    "sigma2": (("component",), np.random.rand(k)),
                    "p": (("component",), np.random.dirichlet([1] * k)),
                }
            )

            ds.to_netcdf(result_path)
            ds.close()
            return result_path

        data = np.random.randn(100)

        # Run 1
        result1 = run_em(data, k=4, nu=5.0)
        assert result1.exists()

        # Run 2 with same args - should cache
        result2 = run_em(data, k=4, nu=5.0)
        assert result2 == result1

        # Run 3 with different k - should recompute
        # (path will be the same but content should be different)
        result3 = run_em(data, k=5, nu=5.0)
        assert result3.exists()
        assert result3 == result1  # Same path but different cached content

    def test_multiple_cache_files_coexist(self, tmp_path):
        """Multiple cache files for different functions should coexist."""

        @cached_computation(cache_dir=tmp_path, cache_name="em_cache", verbose=False)
        def run_em(x):
            path = tmp_path / "em_cache.nc"
            ds = xr.Dataset({"em": (("d",), [x])})
            ds.to_netcdf(path)
            ds.close()
            return path

        @cached_computation(cache_dir=tmp_path, cache_name="mcmc_cache", verbose=False)
        def run_mcmc(x):
            path = tmp_path / "mcmc_cache.nc"
            ds = xr.Dataset({"mcmc": (("d",), [x * 2])})
            ds.to_netcdf(path)
            ds.close()
            return path

        # Both should work independently
        em_result = run_em(10)
        mcmc_result = run_mcmc(10)

        assert em_result.exists()
        assert mcmc_result.exists()
        assert em_result != mcmc_result


def test_cache_invalidation_on_argument_change():
    """Test that cache is invalidated when function arguments change.

    This addresses the critical bug identified in PR review: the cache should
    NOT be reused when arguments change, even if code dependencies haven't changed.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"
        call_count = {"count": 0}

        @cached_computation(cache_dir=cache_dir, cache_name="test_args", verbose=True)
        def compute_with_args(x, y):
            """Function that depends on arguments."""
            call_count["count"] += 1

            # Return a simple dataset
            data = xr.Dataset({"result": (["dim"], [x + y])})

            path = cache_dir / "test_args.nc"
            cache_dir.mkdir(exist_ok=True, parents=True)
            data.to_netcdf(path)
            data.close()
            return path

        # First call with x=1, y=2
        result1 = compute_with_args(1, 2)
        assert call_count["count"] == 1
        assert result1.exists()

        # Load result to verify
        ds1 = xr.open_dataset(result1)
        assert ds1["result"].values[0] == 3
        ds1.close()

        # Second call with SAME arguments - should use cache
        result2 = compute_with_args(1, 2)
        assert call_count["count"] == 1  # Still 1, cache was used
        assert result2 == result1

        # Third call with DIFFERENT arguments - should NOT use cache
        result3 = compute_with_args(5, 10)
        assert call_count["count"] == 2  # Incremented, cache was invalidated

        # Verify the new result has correct value
        ds3 = xr.open_dataset(result3)
        assert ds3["result"].values[0] == 15  # 5 + 10
        ds3.close()

        # Fourth call with original arguments - should recompute (cache was overwritten)
        result4 = compute_with_args(1, 2)
        assert call_count["count"] == 3  # Incremented again

        # Verify it has the right value (not the stale 15)
        ds4 = xr.open_dataset(result4)
        assert ds4["result"].values[0] == 3
        ds4.close()


def test_numpy_array_parameters_preserved_in_cache():
    """Test that numpy arrays passed as parameters are correctly preserved in cached results.

    This addresses the bug where LMC parameters (beta, sigma2) were being stored as zeros
    in the cached MCMC results, even though they were non-zero when passed to the function.

    The bug scenario:
    1. Function receives numpy arrays as arguments (e.g., beta = [[17.0, -3.8], ...])
    2. Function creates xarray Dataset storing these arrays
    3. Cache saves the Dataset
    4. When loaded, the stored arrays are all zeros

    This test ensures that numpy array parameters maintain their values through the entire
    cache save/load cycle.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"
        call_count = {"count": 0}

        # Create realistic test data mimicking LMC/SMC parameters
        lmc_beta = np.array(
            [
                [17.005, -3.826],
                [17.789, -3.797],
                [19.881, -4.769],
                [21.699, -4.916],
                [23.639, -4.560],
            ]
        )
        lmc_sigma2 = np.array([0.0371, 0.0360, 0.0374, 0.0666, 0.1303])
        smc_p = np.array([0.341, 0.305, 0.145, 0.121, 0.088])

        @cached_computation(cache_dir=cache_dir, cache_name="mcmc_test", verbose=True)
        def run_mcmc_test(y, x, sigma_y, beta, sigma2, p_smc):
            """Simulated MCMC that stores input parameters in output."""
            call_count["count"] += 1

            # Simulate MCMC results
            samples = np.random.randn(100) * 0.01 + 0.38  # Mock samples

            # Create Dataset storing the input parameters
            # This mimics the actual MCMC function behavior
            ds = xr.Dataset(
                {
                    "samples": (["iteration"], samples),
                    "delta_mu_mean": np.mean(samples),
                    "beta_lmc": (["component", "coef"], beta),
                    "sigma2_lmc": (["component"], sigma2),
                    "p_smc": (["component"], p_smc),
                }
            )

            path = cache_dir / "mcmc_test.nc"
            cache_dir.mkdir(exist_ok=True, parents=True)

            # Remove existing file if present to avoid permission errors
            if path.exists():
                path.unlink()

            ds.to_netcdf(path)
            ds.close()
            return ds  # Return Dataset directly

        # Mock data
        y = np.random.randn(100)
        x = np.random.randn(100)
        sigma_y = np.abs(np.random.randn(100)) * 0.1

        # First call - compute
        result1 = run_mcmc_test(y, x, sigma_y, lmc_beta, lmc_sigma2, smc_p)
        assert call_count["count"] == 1

        # Verify the parameters are correctly stored
        if isinstance(result1, Path):
            ds1 = xr.open_dataset(result1)
            needs_close_1 = True
        else:
            ds1 = result1
            needs_close_1 = False

        # Critical check: stored arrays should match input arrays
        np.testing.assert_array_almost_equal(
            ds1["beta_lmc"].values, lmc_beta, err_msg="beta_lmc should be preserved in cache"
        )
        np.testing.assert_array_almost_equal(
            ds1["sigma2_lmc"].values, lmc_sigma2, err_msg="sigma2_lmc should be preserved in cache"
        )
        np.testing.assert_array_almost_equal(
            ds1["p_smc"].values, smc_p, err_msg="p_smc should be preserved in cache"
        )

        # Ensure no zeros were stored (the bug we encountered)
        assert not np.allclose(ds1["beta_lmc"].values, 0.0), "beta_lmc should not be all zeros"
        assert not np.allclose(ds1["sigma2_lmc"].values, 0.0), "sigma2_lmc should not be all zeros"

        if needs_close_1:
            ds1.close()

        # Second call with same args - should use cache
        result2 = run_mcmc_test(y, x, sigma_y, lmc_beta, lmc_sigma2, smc_p)
        assert call_count["count"] == 1, "Should use cache on second call"

        # Verify cached result also preserves arrays
        if isinstance(result2, Path):
            ds2 = xr.open_dataset(result2)
            needs_close_2 = True
        else:
            ds2 = result2
            needs_close_2 = False

        np.testing.assert_array_almost_equal(
            ds2["beta_lmc"].values, lmc_beta, err_msg="Cached beta_lmc should match original"
        )

        if needs_close_2:
            ds2.close()

        # Third call with DIFFERENT beta - should recompute
        modified_beta = lmc_beta + 0.5  # Offset by 0.5 mag
        result3 = run_mcmc_test(y, x, sigma_y, modified_beta, lmc_sigma2, smc_p)
        assert call_count["count"] == 2, "Should recompute when beta changes"

        # Verify new result has the modified values
        if isinstance(result3, Path):
            ds3 = xr.open_dataset(result3)
            needs_close_3 = True
        else:
            ds3 = result3
            needs_close_3 = False

        np.testing.assert_array_almost_equal(
            ds3["beta_lmc"].values,
            modified_beta,
            err_msg="Updated cache should have new beta values",
        )

        # Make sure it's NOT the old values
        with pytest.raises(AssertionError):
            np.testing.assert_array_almost_equal(ds3["beta_lmc"].values, lmc_beta)

        if needs_close_3:
            ds3.close()


def test_stale_cache_detection_with_file_dependencies():
    """Test that stale caches are detected when dependency files change.

    This test ensures that when EM input files are updated (like em_ogle_lmc_regions.nc
    and em_ogle_smc_regions.nc), the MCMC cache is properly invalidated.

    Reproduces the bug scenario:
    1. MCMC runs with EM results from time T1, creates cache
    2. EM results are updated at time T2
    3. MCMC should detect stale cache and recompute
    4. But if cache invalidation fails, old (wrong) results are used
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"
        results_dir = Path(tmpdir) / "results"
        results_dir.mkdir(exist_ok=True, parents=True)

        # Create mock EM result files
        em_lmc_path = results_dir / "em_lmc.nc"
        em_smc_path = results_dir / "em_smc.nc"

        # Version 1: Initial EM results
        ds_lmc_v1 = xr.Dataset(
            {
                "beta": (["component", "coef"], np.array([[10.0, -2.0], [11.0, -2.5]])),
                "sigma2": (["component"], np.array([0.05, 0.06])),
                "p": (["component"], np.array([0.6, 0.4])),
            }
        )
        ds_lmc_v1.to_netcdf(em_lmc_path)
        ds_lmc_v1.close()

        ds_smc_v1 = xr.Dataset(
            {
                "beta": (["component", "coef"], np.array([[10.5, -2.0], [11.5, -2.5]])),
                "sigma2": (["component"], np.array([0.05, 0.06])),
                "p": (["component"], np.array([0.5, 0.5])),
            }
        )
        ds_smc_v1.to_netcdf(em_smc_path)
        ds_smc_v1.close()

        call_count = {"count": 0}

        @cached_computation(
            cache_dir=cache_dir,
            cache_name="mcmc_dist_mod",
            code_dependencies=[em_lmc_path, em_smc_path],
            verbose=True,
        )
        def estimate_distance_modulus():
            """Simulated MCMC distance modulus estimation."""
            call_count["count"] += 1

            # Load EM results (mimicking real workflow)
            ds_lmc = xr.open_dataset(em_lmc_path)
            ds_smc = xr.open_dataset(em_smc_path)

            lmc_beta = ds_lmc["beta"].values
            smc_beta = ds_smc["beta"].values

            ds_lmc.close()
            ds_smc.close()

            # Compute distance modulus from intercepts
            delta_mu = np.mean(smc_beta[:, 0] - lmc_beta[:, 0])

            # Create result
            result = xr.Dataset(
                {
                    "delta_mu": delta_mu,
                    "beta_lmc": (["component", "coef"], lmc_beta),
                    "beta_smc": (["component", "coef"], smc_beta),
                }
            )

            path = cache_dir / "mcmc_dist_mod.nc"
            cache_dir.mkdir(exist_ok=True, parents=True)

            # Remove existing file if present to avoid permission errors
            if path.exists():
                path.unlink()

            result.to_netcdf(path)
            result.close()
            return result

        # First run - should compute
        result1 = estimate_distance_modulus()
        assert call_count["count"] == 1

        if isinstance(result1, xr.Dataset):
            delta_mu_v1 = float(result1["delta_mu"].values)
            result1.close()
        else:
            ds = xr.open_dataset(result1)
            delta_mu_v1 = float(ds["delta_mu"].values)
            ds.close()

        # Expected: mean of [0.5, 0.5] = 0.5
        assert abs(delta_mu_v1 - 0.5) < 0.01

        # Second run with same files - should use cache
        result2 = estimate_distance_modulus()
        assert call_count["count"] == 1, "Should use cache"
        if isinstance(result2, xr.Dataset):
            result2.close()

        # Now update EM results (simulating a re-run of EM)
        time.sleep(0.1)  # Ensure file mtime changes

        # Version 2: Updated EM results with different values
        ds_lmc_v2 = xr.Dataset(
            {
                "beta": (["component", "coef"], np.array([[15.0, -3.0], [16.0, -3.5]])),
                "sigma2": (["component"], np.array([0.04, 0.05])),
                "p": (["component"], np.array([0.7, 0.3])),
            }
        )
        ds_lmc_v2.to_netcdf(em_lmc_path)
        ds_lmc_v2.close()

        ds_smc_v2 = xr.Dataset(
            {
                "beta": (["component", "coef"], np.array([[16.0, -3.0], [17.0, -3.5]])),
                "sigma2": (["component"], np.array([0.04, 0.05])),
                "p": (["component"], np.array([0.6, 0.4])),
            }
        )
        ds_smc_v2.to_netcdf(em_smc_path)
        ds_smc_v2.close()

        # Third run - should detect changed dependencies and recompute
        result3 = estimate_distance_modulus()
        assert call_count["count"] == 2, "Should recompute when EM input files change"

        if isinstance(result3, xr.Dataset):
            delta_mu_v2 = float(result3["delta_mu"].values)
            beta_lmc_v2 = result3["beta_lmc"].values
            result3.close()
        else:
            ds = xr.open_dataset(result3)
            delta_mu_v2 = float(ds["delta_mu"].values)
            beta_lmc_v2 = ds["beta_lmc"].values
            ds.close()

        # Expected: mean of [1.0, 1.0] = 1.0
        assert abs(delta_mu_v2 - 1.0) < 0.01, "Distance modulus should reflect updated EM results"

        # Verify it loaded the NEW beta values, not the old ones
        assert abs(beta_lmc_v2[0, 0] - 15.0) < 0.01, "Should have new LMC beta values from v2"
        assert abs(beta_lmc_v2[0, 0] - 10.0) > 1.0, "Should NOT have old LMC beta values from v1"


def test_cache_with_large_numpy_arrays():
    """Test caching with large numpy arrays to ensure no data corruption.

    With large arrays (thousands of data points), ensure that:
    1. Arrays are hashed correctly for cache key generation
    2. Arrays are stored completely in the cache
    3. No truncation or precision loss occurs
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir) / "cache"

        @cached_computation(cache_dir=cache_dir, cache_name="large_array_test", verbose=False)
        def process_large_arrays(data_x, data_y, params):
            """Process large arrays."""
            # Create result with input arrays
            result = xr.Dataset(
                {
                    "x": (["obs"], data_x),
                    "y": (["obs"], data_y),
                    "params": (["component", "dim"], params),
                    "mean_x": np.mean(data_x),
                    "mean_y": np.mean(data_y),
                }
            )

            path = cache_dir / "large_array_test.nc"
            cache_dir.mkdir(exist_ok=True, parents=True)

            # Remove existing file if present to avoid permission errors
            if path.exists():
                path.unlink()

            result.to_netcdf(path)
            result.close()
            return result

        # Create large arrays (mimicking OGLE data with ~86k points for LMC)
        n_obs = 50000
        data_x = np.random.randn(n_obs) * 0.5 + 2.0  # log10(period)
        data_y = np.random.randn(n_obs) * 1.0 + 12.0  # magnitude

        # Parameters array
        K = 5
        params = np.random.randn(K, 2)

        # Store expected values
        expected_mean_x = np.mean(data_x)
        expected_mean_y = np.mean(data_y)

        # First run
        result1 = process_large_arrays(data_x, data_y, params)

        if isinstance(result1, xr.Dataset):
            stored_x = result1["x"].values
            stored_y = result1["y"].values
            stored_params = result1["params"].values
            stored_mean_x = float(result1["mean_x"].values)
            stored_mean_y = float(result1["mean_y"].values)
            result1.close()
        else:
            ds = xr.open_dataset(result1)
            stored_x = ds["x"].values
            stored_y = ds["y"].values
            stored_params = ds["params"].values
            stored_mean_x = float(ds["mean_x"].values)
            stored_mean_y = float(ds["mean_y"].values)
            ds.close()

        # Verify no data loss
        assert len(stored_x) == n_obs, "Should store all data points"
        assert len(stored_y) == n_obs, "Should store all data points"
        np.testing.assert_array_almost_equal(stored_x, data_x)
        np.testing.assert_array_almost_equal(stored_y, data_y)
        np.testing.assert_array_almost_equal(stored_params, params)

        # Verify computed statistics are correct
        assert abs(stored_mean_x - expected_mean_x) < 1e-10
        assert abs(stored_mean_y - expected_mean_y) < 1e-10

        # Second run with same data - should use cache
        result2 = process_large_arrays(data_x, data_y, params)
        if isinstance(result2, xr.Dataset):
            result2.close()

        # Third run with modified data - should recompute
        data_x_modified = data_x + 0.1
        result3 = process_large_arrays(data_x_modified, data_y, params)

        if isinstance(result3, xr.Dataset):
            stored_x_modified = result3["x"].values
            result3.close()
        else:
            ds = xr.open_dataset(result3)
            stored_x_modified = ds["x"].values
            ds.close()

        # Verify the modification was captured
        np.testing.assert_array_almost_equal(stored_x_modified, data_x_modified)

        # Ensure it's different from original
        assert not np.allclose(stored_x_modified, data_x)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_embedded_key_mismatch_invalidates_cache(tmp_path):
    """A key file cannot vouch for a NetCDF written by another run."""
    import xarray as xr

    from multiline.cache_utils import cached_computation

    @cached_computation(cache_dir=tmp_path, cache_name="c", verbose=False)
    def f(a):
        return xr.Dataset({"v": ("i", [a])})

    path = f(1)
    assert xr.open_dataset(path).attrs["cache_key"] == (tmp_path / "c.key").read_text().strip()
    # Simulate interleaved writers: run 2's results with run 1's key.
    key1 = (tmp_path / "c.key").read_text()
    xr.Dataset({"v": ("i", [2])}, attrs={"cache_key": "other"}).to_netcdf(tmp_path / "c2.nc")
    (tmp_path / "c2.nc").replace(tmp_path / "c.nc")
    (tmp_path / "c.key").write_text(key1)
    f(1)  # must recompute, not trust the key file
    assert int(xr.open_dataset(tmp_path / "c.nc")["v"][0]) == 1
    assert not list(tmp_path.glob("*.tmp"))
