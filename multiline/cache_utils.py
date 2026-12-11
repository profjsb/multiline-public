"""Smart caching utilities for expensive computations.

This module provides a caching system that:
1. Generates cache keys from function signatures, arguments, and source code
2. Invalidates cache when code or arguments change
3. Stores results in NetCDF format with metadata
4. Provides easy-to-use decorators and context managers
"""

import hashlib
import inspect
import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


def compute_hash(obj: Any) -> str:
    """Compute MD5 hash of an object.

    Parameters
    ----------
    obj : Any
        Object to hash. Can be:
        - numpy array
        - dict
        - list/tuple
        - scalar (int, float, str, bool)
        - Path

    Returns
    -------
    str
        Hexadecimal hash string
    """
    hasher = hashlib.md5()

    if isinstance(obj, np.ndarray):
        hasher.update(np.ascontiguousarray(obj).data.tobytes())
    elif isinstance(obj, dict):
        # Sort keys for consistent hashing
        for key in sorted(obj.keys()):
            hasher.update(str(key).encode())
            hasher.update(compute_hash(obj[key]).encode())
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            hasher.update(compute_hash(item).encode())
    elif isinstance(obj, Path):
        hasher.update(str(obj).encode())
    elif obj is None:
        hasher.update(b"None")
    else:
        # Scalars and other objects
        hasher.update(str(obj).encode())

    return hasher.hexdigest()


def compute_function_hash(func: Callable) -> str:
    """Compute hash of function source code.

    Parameters
    ----------
    func : Callable
        Function to hash

    Returns
    -------
    str
        Hexadecimal hash of function source code

    Notes
    -----
    If source code cannot be retrieved (e.g., built-in function),
    returns hash of function name and module.
    """
    try:
        source = inspect.getsource(func)
        return hashlib.md5(source.encode()).hexdigest()
    except (OSError, TypeError):
        # Can't get source (e.g., built-in function)
        name = f"{func.__module__}.{func.__name__}"
        return hashlib.md5(name.encode()).hexdigest()


def compute_code_dependencies_hash(code_files: list[Path]) -> dict[str, str]:
    """Compute hashes of code file dependencies.

    Parameters
    ----------
    code_files : list of Path
        List of Python files to hash

    Returns
    -------
    dict
        Mapping from file path (as string) to hash
    """
    repo_root = Path(__file__).resolve().parent.parent
    hashes = {}
    for filepath in code_files:
        filepath = Path(filepath)
        if not filepath.exists():
            warnings.warn(f"Code dependency not found: {filepath}", stacklevel=2)
            continue

        with open(filepath, "rb") as f:
            content_hash = hashlib.md5(f.read()).hexdigest()
        # Key by repo-relative path so a cache stays valid when the checkout moves.
        try:
            key = str(filepath.resolve().relative_to(repo_root))
        except ValueError:
            key = str(filepath)
        hashes[key] = content_hash

    return hashes


def generate_cache_key(
    func: Callable, args: tuple, kwargs: dict, code_dependencies: list[Path] | None = None
) -> str:
    """Generate cache key from function, arguments, and code dependencies.

    Parameters
    ----------
    func : Callable
        Function being cached
    args : tuple
        Positional arguments
    kwargs : dict
        Keyword arguments
    code_dependencies : list of Path, optional
        Additional code files to include in cache key

    Returns
    -------
    str
        Cache key (hexadecimal hash)
    """
    # Hash function source
    func_hash = compute_function_hash(func)

    # Hash arguments
    args_hash = compute_hash(args)
    kwargs_hash = compute_hash(kwargs)

    # Hash code dependencies
    if code_dependencies:
        deps_hashes = compute_code_dependencies_hash(code_dependencies)
        deps_hash = compute_hash(deps_hashes)
    else:
        deps_hash = "no_deps"

    # Combine all hashes
    combined = f"{func_hash}_{args_hash}_{kwargs_hash}_{deps_hash}"
    return hashlib.md5(combined.encode()).hexdigest()


class CacheMetadata:
    """Metadata for cached results."""

    def __init__(
        self,
        cache_key: str,
        function_name: str,
        function_hash: str,
        args_hash: str,
        kwargs_hash: str,
        code_dependencies: dict[str, str],
        creation_time: float,
        version: str = "1.0",
    ):
        self.cache_key = cache_key
        self.function_name = function_name
        self.function_hash = function_hash
        self.args_hash = args_hash
        self.kwargs_hash = kwargs_hash
        self.code_dependencies = code_dependencies
        self.creation_time = creation_time
        self.version = version

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "cache_key": self.cache_key,
            "function_name": self.function_name,
            "function_hash": self.function_hash,
            "args_hash": self.args_hash,
            "kwargs_hash": self.kwargs_hash,
            "code_dependencies": self.code_dependencies,
            "creation_time": self.creation_time,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CacheMetadata":
        """Load from dictionary."""
        return cls(**data)


def _unique_tmp(path: Path) -> Path:
    """A fresh temporary file next to ``path`` (same filesystem, unique name)."""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    return Path(name)


def should_use_cache(
    cache_path: Path, expected_key: str, code_dependencies: list[Path] | None = None
) -> bool:
    """Check if cached result is valid and should be used.

    Parameters
    ----------
    cache_path : Path
        Path to cached NetCDF file
    expected_key : str
        Expected cache key based on current function/args/code
    code_dependencies : list of Path, optional
        Code files to check for modifications

    Returns
    -------
    bool
        True if cache is valid and should be used
    """
    if not cache_path.exists():
        return False

    # Check if the cache key matches (stored in a sidecar .key file)
    key_path = cache_path.with_suffix(".key")
    try:
        stored_key = key_path.read_text().strip()
    except FileNotFoundError:
        # No key file (or a concurrent refit just removed it) - cache miss
        return False
    if stored_key != expected_key:
        # Arguments have changed - cache is invalid
        return False

    # Results written by cached_computation also carry their key inside the
    # NetCDF, so a key file can never vouch for another run's results.
    try:
        with xr.open_dataset(cache_path) as ds:
            embedded = ds.attrs.get("cache_key")
    except (OSError, ValueError):
        return False
    if embedded is not None and embedded != expected_key:
        return False

    # Check if code dependencies are newer than cache file
    cache_mtime = cache_path.stat().st_mtime

    if code_dependencies:
        for code_file in code_dependencies:
            if not code_file.exists():
                # Required code dependency is missing - invalidate cache
                return False
            if code_file.stat().st_mtime > cache_mtime:
                # Code file is newer than cache
                return False

    # Cache is valid if key matches and no code files are newer
    return True


def save_cache_metadata(cache_path: Path, metadata: CacheMetadata) -> None:
    """Save cache metadata to existing NetCDF file.

    Parameters
    ----------
    cache_path : Path
        Path to NetCDF file
    metadata : CacheMetadata
        Metadata to save

    Notes
    -----
    This modifies the NetCDF file in place by adding metadata to attributes.
    """
    # Load existing dataset
    ds = xr.open_dataset(cache_path)

    # Add metadata to attributes
    ds.attrs["cache_metadata"] = json.dumps(metadata.to_dict())

    # Save to temporary file
    temp_path = cache_path.parent / f"{cache_path.stem}_temp{cache_path.suffix}"
    ds.to_netcdf(temp_path)
    ds.close()

    # Replace original
    temp_path.replace(cache_path)


def load_cached_result(cache_path: Path) -> xr.Dataset:
    """Load cached result from NetCDF file.

    Parameters
    ----------
    cache_path : Path
        Path to cached file

    Returns
    -------
    xr.Dataset
        Cached dataset
    """
    return xr.open_dataset(cache_path)


def cached_computation(
    cache_dir: Path,
    cache_name: str,
    code_dependencies: list[Path] | None = None,
    verbose: bool = True,
):
    """Decorator for caching expensive computations.

    Parameters
    ----------
    cache_dir : Path
        Directory to store cache files
    cache_name : str
        Base name for cache file (without extension)
    code_dependencies : list of Path, optional
        Code files whose changes should invalidate cache
    verbose : bool, default=True
        Print cache hit/miss information

    Returns
    -------
    Callable
        Decorator function

    Examples
    --------
    >>> @cached_computation(
    ...     cache_dir=Path("results"),
    ...     cache_name="em_fit",
    ...     code_dependencies=[Path("multiline/em.py")]
    ... )
    ... def run_em(data, K=4):
    ...     # Expensive EM computation
    ...     return result
    """

    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            # Generate cache key
            cache_key = generate_cache_key(func, args, kwargs, code_dependencies)
            cache_path = cache_dir / f"{cache_name}.nc"

            # Check if we should use cache
            if should_use_cache(cache_path, cache_key, code_dependencies):
                if verbose:
                    print(f"  ✓ Using cached: {cache_path.name}")
                # Return the Path, not the loaded dataset - let caller decide how to load
                return cache_path

            # Cache miss - run computation
            if verbose:
                if cache_path.exists():
                    print(f"  ⟳ Cache invalid (code/args changed): {cache_path.name}")
                else:
                    print(f"  ✗ Cache not found: {cache_path.name}")
                print("  → Computing...")

            # Invalidate the old key first: if the run or a write below is
            # interrupted, no key can vouch for a result it does not describe.
            key_path = cache_path.with_suffix(".key")
            key_path.unlink(missing_ok=True)

            # Run function
            result = func(*args, **kwargs)

            # Save result with metadata
            cache_dir.mkdir(exist_ok=True, parents=True)

            # A returned Dataset is written here, atomically and before the
            # key, so a failed write never pairs old results with a new key.
            # The key is also embedded in the file, so overlapping refits that
            # interleave their writes cannot pair one run's key with the
            # other's results. Temp names are unique per writer.
            if isinstance(result, xr.Dataset):
                result = result.assign_attrs(cache_key=cache_key)
                tmp = _unique_tmp(cache_path)
                try:
                    result.to_netcdf(tmp)
                    tmp.replace(cache_path)
                finally:
                    tmp.unlink(missing_ok=True)
                result = cache_path

            # Save cache key to sidecar file for validation (atomically, last)
            # This prevents using stale cache when arguments change
            tmp_key = _unique_tmp(key_path)
            try:
                tmp_key.write_text(cache_key + "\n")  # newline: end-of-file hook
                tmp_key.replace(key_path)
            finally:
                tmp_key.unlink(missing_ok=True)

            if isinstance(result, Path) and result.suffix == ".nc" and verbose:
                print(f"  ✓ Cached: {result.name}")

            return result

        return wrapper

    return decorator
