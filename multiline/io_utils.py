"""Input/output utilities for MultiLine package.

This module provides functions for saving and loading results in NetCDF format,
including full reproducibility metadata.
"""

import datetime
import subprocess
import warnings
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import xarray as xr


def get_git_info() -> dict[str, str]:
    """Get git repository information for reproducibility.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'commit_hash': Current git commit hash
        - 'branch': Current git branch
        - 'is_dirty': Whether there are uncommitted changes
        - 'remote_url': Remote repository URL (if available)
    """
    info = {
        "commit_hash": "unknown",
        "branch": "unknown",
        "is_dirty": "unknown",
        "remote_url": "unknown",
    }

    try:
        # Get commit hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["commit_hash"] = result.stdout.strip()

        # Get branch name
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["branch"] = result.stdout.strip()

        # Check for uncommitted changes
        result = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["is_dirty"] = "true" if result.stdout.strip() else "false"

        # Get remote URL
        result = subprocess.run(
            ["git", "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            info["remote_url"] = result.stdout.strip()

    except (subprocess.TimeoutExpired, FileNotFoundError):
        warnings.warn("Could not retrieve git information", UserWarning, stacklevel=2)

    return info


def save_em_results(
    results: dict[str, Any],
    filepath: str | Path,
    data_info: dict[str, Any] | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    """Save EM results to NetCDF file with metadata.

    Parameters
    ----------
    results : dict
        EM results dictionary with keys:
        - 'beta': (K, 2) array of regression coefficients
        - 'sigma2': (K,) array of intrinsic variances
        - 'p': (K,) array of mixing proportions
        - 'resp': (n, K) array of responsibilities
        - 'll_history': list of log-likelihoods
        - Other optional keys
    filepath : str or Path
        Path to save NetCDF file
    data_info : dict, optional
        Information about the input data (e.g., filename, n_obs, x_range, y_range)
    metadata : dict, optional
        Additional metadata to store

    Examples
    --------
    >>> results = run_em_robust(y_obs, x_obs, sigma_x, sigma_y, K=4)
    >>> save_em_results(
    ...     results,
    ...     'em_fit.nc',
    ...     data_info={'filename': 'data.txt', 'n_obs': 2500}
    ... )
    """
    filepath = Path(filepath)
    K = len(results["p"])

    # Extract arrays from results
    beta = results["beta"]
    sigma2 = results["sigma2"]
    p = results["p"]
    resp = results.get("resp")
    ll_history = results.get("ll_history", [])

    # Create coordinate arrays
    coords = {"component": np.arange(K), "coef": ["intercept", "slope"]}

    # Create data variables
    data_vars = {
        "beta": (["component", "coef"], beta),
        "sigma2": (["component"], sigma2),
        "p": (["component"], p),
        "ll_history": (["iteration"], np.array(ll_history)),
    }

    # Add responsibilities if present
    if resp is not None:
        n = resp.shape[0]
        coords["observation"] = np.arange(n)
        data_vars["resp"] = (["observation", "component"], resp)

    # Add assignments if present
    if "assignments" in results:
        assignments = results["assignments"]
        if "observation" not in coords:
            coords["observation"] = np.arange(len(assignments))
        data_vars["assignments"] = (["observation"], assignments)

    # Add other results fields if present
    for key in ["best_seed", "ll_range", "all_lls", "log_likelihood"]:
        if key in results:
            val = results[key]
            if isinstance(val, (list, np.ndarray)):
                if key == "all_lls":
                    coords["start"] = np.arange(len(val))
                    data_vars[key] = (["start"], np.array(val))
            else:
                data_vars[key] = ([], val)

    # Create dataset
    ds = xr.Dataset(data_vars, coords=coords)

    # Add metadata
    ds.attrs["created"] = datetime.datetime.now().isoformat()
    ds.attrs["method"] = "EM"
    ds.attrs["K"] = K

    # Add git info
    git_info = get_git_info()
    for key, val in git_info.items():
        ds.attrs[f"git_{key}"] = val

    # Add data info
    if data_info is not None:
        for key, val in data_info.items():
            ds.attrs[f"data_{key}"] = str(val)

    # Add custom metadata
    if metadata is not None:
        for key, val in metadata.items():
            ds.attrs[f"meta_{key}"] = str(val)

    # Add variable descriptions
    ds["beta"].attrs["long_name"] = "Regression coefficients"
    ds["beta"].attrs["units"] = "data units"
    ds["sigma2"].attrs["long_name"] = "Intrinsic variance"
    ds["sigma2"].attrs["units"] = "data units squared"
    ds["p"].attrs["long_name"] = "Mixing proportions"
    ds["p"].attrs["units"] = "probability"
    ds["ll_history"].attrs["long_name"] = "Log-likelihood history"

    if "resp" in ds:
        ds["resp"].attrs["long_name"] = "Responsibilities (posterior probabilities)"
        ds["resp"].attrs["units"] = "probability"

    if "assignments" in ds:
        ds["assignments"].attrs["long_name"] = (
            "Hard component assignments (argmax of responsibilities)"
        )
        ds["assignments"].attrs["units"] = "component index"

    # Save to NetCDF
    ds.to_netcdf(filepath, engine="netcdf4")


def load_em_results(filepath: str | Path) -> dict[str, Any]:
    """Load EM results from NetCDF file.

    Parameters
    ----------
    filepath : str or Path
        Path to NetCDF file

    Returns
    -------
    dict
        EM results dictionary with original structure

    Examples
    --------
    >>> results = load_em_results('em_fit.nc')
    >>> print(results['beta'])
    >>> print(results.attrs['git_commit_hash'])
    """
    filepath = Path(filepath)
    ds = xr.open_dataset(filepath)

    # Convert back to dictionary format
    results = {
        "beta": ds["beta"].values,
        "sigma2": ds["sigma2"].values,
        "p": ds["p"].values,
        "ll_history": ds["ll_history"].values.tolist(),
    }

    # Add optional fields
    if "resp" in ds:
        results["resp"] = ds["resp"].values

    if "assignments" in ds:
        results["assignments"] = ds["assignments"].values

    for key in ["best_seed", "ll_range", "log_likelihood"]:
        if key in ds:
            results[key] = ds[key].item()

    if "all_lls" in ds:
        results["all_lls"] = ds["all_lls"].values.tolist()

    # Store the full dataset for metadata access
    results["_dataset"] = ds

    return results


def mcmc_to_inference_data(
    samples: list[dict[str, np.ndarray]] | list[list[dict[str, np.ndarray]]],
    data_dict: dict[str, np.ndarray] | None = None,
    data_info: dict[str, Any] | None = None,
    metadata: dict[str, str] | None = None,
    burnin: int = 0,
    thin: int = 1,
) -> az.InferenceData:
    """Convert MCMC samples to ArviZ InferenceData with full metadata.

    Parameters
    ----------
    samples : list of dict, or list of such lists (one per chain)
        MCMC samples (burnin and thin apply to each chain) where each dict has keys:
        - 'beta': (K, 2) array
        - 'sigma2': (K,) array
        - 'p': (K,) array
        - 'Z': (n, K) array (assignments)
        - 'x_true': (n,) array (latent x values)
        - 'lambda': (n, K) array (Student-t scaling, optional)
    data_dict : dict, optional
        Observed data with keys 'y_obs', 'x_obs', 'sigma_x', 'sigma_y'
    data_info : dict, optional
        Information about the data source
    metadata : dict, optional
        Additional metadata
    burnin : int, default=0
        Number of initial samples to discard
    thin : int, default=1
        Thinning interval

    Returns
    -------
    arviz.InferenceData
        ArviZ InferenceData object with posterior, observed_data, and metadata

    Examples
    --------
    >>> mcmc_result = parallel_tempering_with_errors(
    ...     y_obs, x_obs, sigma_x, sigma_y, K=4, iters=1000
    ... )
    >>> idata = mcmc_to_inference_data(
    ...     mcmc_result['samples'],
    ...     data_dict={'y_obs': y_obs, 'x_obs': x_obs},
    ...     data_info={'filename': 'data.txt'},
    ...     burnin=200
    ... )
    >>> az.summary(idata)
    >>> idata.to_netcdf('mcmc_results.nc')
    """
    # One chain (list of dicts) or several (list of lists of dicts).
    chains = samples if samples and isinstance(samples[0], list) else [samples]
    if any(len(c) != len(chains[0]) for c in chains):
        raise ValueError("All chains must have the same number of input draws")
    chains_used = [c[burnin::thin] for c in chains]
    n_samples = len(chains_used[0])

    if n_samples == 0:
        raise ValueError(f"No samples remaining after burnin={burnin}, thin={thin}")
    if any(len(c) != n_samples for c in chains_used):
        raise ValueError("All chains must have the same number of samples")

    first = chains_used[0][0]
    K = first["beta"].shape[0]
    n = first["Z"].shape[0] if "Z" in first else 0

    def chain_vars(used):
        """(dims, array) per variable for one chain, without the chain axis."""
        beta = np.array([s["beta"] for s in used])  # (draw, K, 2)
        out = {
            "intercept": (["draw", "component"], beta[:, :, 0]),
            "slope": (["draw", "component"], beta[:, :, 1]),
            "sigma2": (["draw", "component"], np.array([s["sigma2"] for s in used])),
            "p": (["draw", "component"], np.array([s["p"] for s in used])),
        }
        if "x_true" in used[0] and n > 0:
            out["x_true"] = (["draw", "observation"], np.array([s["x_true"] for s in used]))
        if "lambda" in used[0]:
            out["lambda"] = (
                ["draw", "observation", "component"],
                np.array([s["lambda"] for s in used]),
            )
        if "Z" in used[0] and n > 0:
            Z = np.array([s["Z"] for s in used])  # (draw, n, K)
            # int8 keeps multi-chain caches small (K < 128 components).
            out["assigned_component"] = (
                ["draw", "observation"],
                np.argmax(Z, axis=2).astype(np.int8 if K < 128 else np.int32),
            )
        return out

    keys = [frozenset().union(*(s.keys() for s in c)) for c in chains_used]
    if any(k != keys[0] for k in keys) or any(
        set(s) != keys[i] for i, c in enumerate(chains_used) for s in c
    ):
        raise ValueError("All chains (and draws) must carry the same variables")
    per_chain = [chain_vars(c) for c in chains_used]
    if any(set(pc) != set(per_chain[0]) for pc in per_chain):
        raise ValueError(
            "All chains must carry the same variables; got "
            + ", ".join(str(sorted(pc)) for pc in per_chain)
        )
    coords = {
        "chain": np.arange(len(chains_used)),
        "draw": np.arange(n_samples),
        "component": np.arange(K),
    }
    if n > 0:
        coords["observation"] = np.arange(n)
    posterior_reshaped = {
        key: (["chain", *dims], np.stack([pc[key][1] for pc in per_chain]))
        for key, (dims, _) in per_chain[0].items()
    }

    # Create posterior dataset
    posterior = xr.Dataset(posterior_reshaped, coords=coords)

    # Add metadata to posterior
    posterior.attrs["created"] = datetime.datetime.now().isoformat()
    posterior.attrs["method"] = "MCMC_parallel_tempering"
    posterior.attrs["K"] = K
    posterior.attrs["n_samples"] = n_samples
    posterior.attrs["burnin"] = burnin
    posterior.attrs["thin"] = thin
    posterior.attrs["total_samples"] = len(chains[0])  # per chain
    posterior.attrs["n_chains"] = len(chains)

    # Add git info
    git_info = get_git_info()
    for key, val in git_info.items():
        posterior.attrs[f"git_{key}"] = val

    # Add data info
    if data_info is not None:
        for key, val in data_info.items():
            posterior.attrs[f"data_{key}"] = str(val)

    # Add custom metadata
    if metadata is not None:
        for key, val in metadata.items():
            posterior.attrs[f"meta_{key}"] = str(val)

    # Create observed data if provided
    observed_data = None
    if data_dict is not None:
        obs_coords = {}
        obs_data_vars = {}

        if "y_obs" in data_dict:
            y_obs = np.asarray(data_dict["y_obs"])
            obs_coords["observation"] = np.arange(len(y_obs))
            obs_data_vars["y_obs"] = (["observation"], y_obs)

        if "x_obs" in data_dict:
            obs_data_vars["x_obs"] = (["observation"], np.asarray(data_dict["x_obs"]))

        if "sigma_x" in data_dict:
            obs_data_vars["sigma_x"] = (["observation"], np.asarray(data_dict["sigma_x"]))

        if "sigma_y" in data_dict:
            obs_data_vars["sigma_y"] = (["observation"], np.asarray(data_dict["sigma_y"]))

        if obs_data_vars:
            observed_data = xr.Dataset(obs_data_vars, coords=obs_coords)

    # Create InferenceData
    idata = az.InferenceData(posterior=posterior, observed_data=observed_data)

    return idata


def save_mcmc_results(
    samples: list[dict[str, np.ndarray]] | list[list[dict[str, np.ndarray]]],
    filepath: str | Path,
    data_dict: dict[str, np.ndarray] | None = None,
    data_info: dict[str, Any] | None = None,
    metadata: dict[str, str] | None = None,
    burnin: int = 0,
    thin: int = 1,
) -> None:
    """Save MCMC results to NetCDF file in ArviZ InferenceData format.

    Parameters
    ----------
    samples : list of dict, or list of such lists (one per chain)
        MCMC samples
    filepath : str or Path
        Path to save NetCDF file
    data_dict : dict, optional
        Observed data
    data_info : dict, optional
        Information about data source
    metadata : dict, optional
        Additional metadata
    burnin : int, default=0
        Number of initial samples to discard
    thin : int, default=1
        Thinning interval

    Examples
    --------
    >>> mcmc_result = parallel_tempering_with_errors(
    ...     y_obs, x_obs, sigma_x, sigma_y, K=4, iters=1000
    ... )
    >>> save_mcmc_results(
    ...     mcmc_result['samples'],
    ...     'mcmc_fit.nc',
    ...     data_dict={'y_obs': y_obs, 'x_obs': x_obs,
    ...                'sigma_x': sigma_x, 'sigma_y': sigma_y},
    ...     data_info={'filename': 'data.txt', 'n_obs': len(y_obs)},
    ...     burnin=200
    ... )
    """
    idata = mcmc_to_inference_data(samples, data_dict, data_info, metadata, burnin, thin)
    idata.to_netcdf(filepath)


def load_mcmc_results(filepath: str | Path) -> az.InferenceData:
    """Load MCMC results from NetCDF file.

    Parameters
    ----------
    filepath : str or Path
        Path to NetCDF file

    Returns
    -------
    arviz.InferenceData
        ArviZ InferenceData object

    Examples
    --------
    >>> idata = load_mcmc_results('mcmc_fit.nc')
    >>> az.summary(idata)
    >>> print(idata.posterior.attrs['git_commit_hash'])
    """
    # netCDF4 engine (the default h5netcdf fails on some HDF5 builds, e.g. CI).
    return az.from_netcdf(filepath, engine="netcdf4")


def relabel_posterior(posterior: xr.Dataset, x_ref: float) -> xr.Dataset:
    """Resolve label switching draw by draw (chain axis kept).

    In every (chain, draw), components are sorted by their predicted value
    ``intercept + slope * x_ref`` (the paper's y(x_med) rule). The same
    permutation is applied to ``intercept``, ``slope``, ``sigma2``, ``p`` and
    ``lambda`` (component axis),
    and ``assigned_component`` indices are remapped to the new labels.
    """
    a = posterior["intercept"].values
    order = np.argsort(a + posterior["slope"].values * x_ref, axis=-1)
    # Build new arrays and assign them as variable data (never write through
    # ``.values``: for lazily loaded datasets, e.g. cache=False, that would
    # modify a temporary copy).
    out = posterior.copy(deep=True)
    for var in ("intercept", "slope", "sigma2", "p"):
        if var in out:
            new = np.take_along_axis(np.asarray(posterior[var].values), order, axis=-1)
            out[var] = posterior[var].copy(data=new)
    if "lambda" in out:  # (chain, draw, observation, component)
        lam = np.asarray(posterior["lambda"].values)
        new = np.take_along_axis(lam, order[:, :, None, :], axis=-1)
        out["lambda"] = posterior["lambda"].copy(data=new)
    if "assigned_component" in out:
        inv = np.argsort(order, axis=-1)  # old label -> new label, per draw
        assigned = np.asarray(posterior["assigned_component"].values)
        new = np.take_along_axis(inv, assigned.astype(np.intp), axis=-1).astype(assigned.dtype)
        out["assigned_component"] = posterior["assigned_component"].copy(data=new)
    return out
