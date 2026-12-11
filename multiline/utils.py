"""Utility functions for MultiLine package.

Includes:
- Numerical stability functions (logsumexp, softmax)
- Temperature ladder for parallel tempering
- EM to MCMC conversion utilities
- Save/load functions for EM results
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def logsumexp(a, axis=None, keepdims=False):
    """Numerically stable log-sum-exp."""
    a = np.asarray(a)
    m = np.max(a, axis=axis, keepdims=True)
    s = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if not keepdims:
        s = np.squeeze(s, axis=axis)
    return s


def softmax_log(logits, axis=-1):
    """Numerically stable softmax from log-space."""
    lse = logsumexp(logits, axis=axis, keepdims=True)
    return np.exp(logits - lse)


class TemperatureLadder:
    """Temperature ladder for parallel tempering MCMC."""

    def __init__(self, L=8, t_max=10.0, kind="geom"):
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        if L == 1:
            self.t = np.array([1.0])
        elif kind == "geom":
            self.t = np.array([t_max ** (i / (L - 1)) for i in range(L)])
            self.t[0] = 1.0
        else:
            self.t = np.linspace(1.0, t_max, L)

    def adapt(self, swap_rates, target=0.3, lr=0.1):
        # Simple heuristic: if swap low between rung k,k+1, reduce gap
        for k in range(1, len(self.t) - 1):
            if swap_rates[k - 1] < target:
                self.t[k] = (self.t[k] ** (1 - lr)) * (self.t[k + 1] ** lr)
        # keep monotone increasing
        self.t = np.maximum.accumulate(self.t)


# ==================== EM-MCMC CONVERSION ====================


def em_to_mcmc_init(em_result, has_background=False, use_hard_labels=True):
    """Convert EM output to MCMC initialization format.

    Parameters
    ----------
    em_result : dict
        Output from run_em() or run_em_with_errors().
        Must contain keys: 'p', 'beta', 'sigma2', 'resp'
    has_background : bool
        If True, first component is background (excluded from MCMC init)
    use_hard_labels : bool
        If True, convert resp to hard one-hot indicators.
        If False, use soft responsibilities (may work for some samplers)

    Returns
    -------
    theta_0 : dict
        Dictionary suitable for MCMC initialize() function with keys:
        - 'p': (K,) mixing proportions
        - 'a': (K,) intercepts
        - 'b': (K,) slopes
        - 'sigma_sq': (K,) variances
        - 'I': (n, K) indicator matrix (one-hot if use_hard_labels=True)

    Examples
    --------
    >>> from multiline.em_with_lane import run_em
    >>> from multiline.utils import em_to_mcmc_init
    >>> # Run EM
    >>> em_result = run_em(y, X, K=3, ...)
    >>> # Convert to MCMC format
    >>> theta_0 = em_to_mcmc_init(em_result)
    >>> # Use in MCMC (if available)
    >>> # mcmc_result = fit_multiline_MCMC(x, y, K=3, theta_0=theta_0, ...)
    """
    # Extract components (exclude background if present)
    p = em_result["p"]
    beta = em_result["beta"]
    sigma2 = em_result["sigma2"]
    resp = em_result["resp"]

    if has_background:
        # Remove background component (first column)
        p = p[1:]
        resp = resp[:, 1:]
        # Renormalize
        p = p / p.sum()
        resp = resp / resp.sum(axis=1, keepdims=True)

    # Extract intercepts and slopes from beta
    if beta.shape[1] >= 2:
        a = beta[:, 0]
        b = beta[:, 1]
    else:
        raise ValueError("beta must have at least 2 columns [intercept, slope]")

    # Convert responsibilities to indicators
    if use_hard_labels:
        # Hard one-hot encoding
        I = np.zeros_like(resp, dtype=int)
        hard_labels = np.argmax(resp, axis=1)
        I[np.arange(len(resp)), hard_labels] = 1
    else:
        # Soft responsibilities (may not work with all MCMC samplers)
        I = resp.copy()

    return {
        "p": p,
        "a": a,
        "b": b,
        "sigma_sq": sigma2,
        "I": I,
    }


# ==================== SAVE/LOAD FUNCTIONS ====================


def save_em_result(em_result, filepath, metadata=None):
    """Save EM result to disk using pickle.

    Saves complete EM output including parameters, responsibilities,
    and convergence history.

    Parameters
    ----------
    em_result : dict
        Output from run_em() or run_em_with_errors()
    filepath : str or Path
        Output file path (will add .pkl extension if not present)
    metadata : dict, optional
        Additional metadata to save (e.g., data info, runtime, settings)

    Examples
    --------
    >>> from multiline.em_with_lane import run_em
    >>> from multiline.utils import save_em_result
    >>> em_result = run_em(y, X, K=3, ...)
    >>> save_em_result(em_result, "results/em_fit.pkl",
    ...                metadata={'n': len(y), 'K': 3, 'date': '2025-01-15'})
    """
    filepath = Path(filepath)
    if not filepath.suffix:
        filepath = filepath.with_suffix(".pkl")

    # Create parent directory if needed
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Create output dictionary
    output = {"em_result": em_result, "metadata": metadata or {}}

    # Save to disk
    with open(filepath, "wb") as f:
        pickle.dump(output, f)

    print(f"Saved EM result to {filepath}")


def load_em_result(filepath):
    """Load EM result from disk.

    Parameters
    ----------
    filepath : str or Path
        Path to saved EM result (.pkl file)

    Returns
    -------
    em_result : dict
        EM output dictionary
    metadata : dict
        Metadata dictionary (may be empty)

    Examples
    --------
    >>> from multiline.utils import load_em_result, em_to_mcmc_init
    >>> em_result, metadata = load_em_result("results/em_fit.pkl")
    >>> print(f"Loaded fit with K={len(em_result['p'])} components")
    >>> theta_0 = em_to_mcmc_init(em_result)
    """
    filepath = Path(filepath)

    with open(filepath, "rb") as f:
        output = pickle.load(f)

    em_result = output.get("em_result", output)  # Backward compatibility
    metadata = output.get("metadata", {})

    return em_result, metadata


def save_em_result_xarray(em_result, filepath, x=None, y=None, metadata=None):
    """Save EM result to xarray Dataset (more structured than pickle).

    This format is useful for:
    - Easy inspection in xarray/pandas
    - Integration with xarray ecosystem (plotting, analysis)
    - Interoperability with NetCDF/HDF5

    Requires xarray to be installed.

    Parameters
    ----------
    em_result : dict
        Output from run_em() or run_em_with_errors()
    filepath : str or Path
        Output file path (.nc for NetCDF)
    x : array-like, optional
        Predictor values (included in saved file)
    y : array-like, optional
        Response values (included in saved file)
    metadata : dict, optional
        Additional metadata attributes

    Examples
    --------
    >>> from multiline.em_with_lane import run_em
    >>> from multiline.utils import save_em_result_xarray
    >>> em_result = run_em(y, X, K=3, ...)
    >>> save_em_result_xarray(em_result, "results/em_fit.nc", x=X[:,1], y=y)
    """
    try:
        import xarray as xr
    except ImportError as e:
        raise ImportError(
            "xarray is required for save_em_result_xarray(). Install with: pip install xarray"
        ) from e

    filepath = Path(filepath)
    if not filepath.suffix:
        filepath = filepath.with_suffix(".nc")

    # Create parent directory if needed
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Extract dimensions
    n = em_result["resp"].shape[0]
    K = em_result["beta"].shape[0]
    d = em_result["beta"].shape[1]
    n_iter = len(em_result.get("ll_history", []))

    # Create xarray Dataset
    coords = {
        "observation": np.arange(n),
        "component": np.arange(K),
        "parameter": np.arange(d),
        "iteration": np.arange(n_iter) if n_iter > 0 else [0],
    }

    data_vars = {
        # Parameters
        "mixing_proportions": (["component"], em_result["p"]),
        "beta": (["component", "parameter"], em_result["beta"]),
        "sigma2": (["component"], em_result["sigma2"]),
        # Responsibilities
        "responsibilities": (["observation", "component"], em_result["resp"]),
        "hard_labels": (
            ["observation"],
            em_result.get("hard_labels", np.argmax(em_result["resp"], axis=1)),
        ),
    }

    # Add convergence history if available
    if em_result.get("ll_history"):
        data_vars["log_likelihood"] = (["iteration"], em_result["ll_history"])

    # Add data if provided
    if x is not None:
        data_vars["x"] = (["observation"], x)
    if y is not None:
        data_vars["y"] = (["observation"], y)

    # Add x_true if present (from EM with errors)
    if "x_true" in em_result:
        data_vars["x_true"] = (["observation"], em_result["x_true"])

    ds = xr.Dataset(data_vars, coords=coords)

    # Add metadata as attributes
    ds.attrs["assignment_mode"] = em_result.get("assignment_mode", "unknown")
    if metadata:
        ds.attrs.update(metadata)

    # Save to NetCDF
    ds.to_netcdf(filepath)
    print(f"Saved EM result to {filepath} (xarray NetCDF format)")

    return ds


def load_em_result_xarray(filepath):
    """Load EM result from xarray Dataset.

    Parameters
    ----------
    filepath : str or Path
        Path to saved xarray file (.nc)

    Returns
    -------
    em_result : dict
        EM output dictionary (reconstructed from xarray)
    ds : xarray.Dataset
        Full xarray Dataset for advanced analysis

    Examples
    --------
    >>> from multiline.utils import load_em_result_xarray, em_to_mcmc_init
    >>> em_result, ds = load_em_result_xarray("results/em_fit.nc")
    >>> # Use with MCMC
    >>> theta_0 = em_to_mcmc_init(em_result)
    >>> # Or analyze with xarray
    >>> # ds.responsibilities.plot()
    """
    try:
        import xarray as xr
    except ImportError as e:
        raise ImportError(
            "xarray is required for load_em_result_xarray(). Install with: pip install xarray"
        ) from e

    filepath = Path(filepath)
    ds = xr.open_dataset(filepath)

    # Reconstruct em_result dict
    em_result = {
        "p": ds.mixing_proportions.values,
        "beta": ds.beta.values,
        "sigma2": ds.sigma2.values,
        "resp": ds.responsibilities.values,
        "hard_labels": ds.hard_labels.values,
        "assignment_mode": ds.attrs.get("assignment_mode", "unknown"),
    }

    # Add convergence history if present
    if "log_likelihood" in ds:
        em_result["ll_history"] = ds.log_likelihood.values.tolist()

    # Add optional fields if present
    if "x_true" in ds:
        em_result["x_true"] = ds.x_true.values

    return em_result, ds


def em_result_to_dataframe(em_result, x=None, y=None):
    """Convert EM result to pandas DataFrame for analysis.

    Creates a tidy DataFrame with one row per observation, including
    assigned component, responsibilities, and fitted values.

    Parameters
    ----------
    em_result : dict
        Output from run_em()
    x : array-like, optional
        Predictor values
    y : array-like, optional
        Response values

    Returns
    -------
    df : pd.DataFrame
        Tidy DataFrame with columns:
        - observation_id: index
        - x, y: data (if provided)
        - hard_label: assigned component
        - resp_0, resp_1, ...: responsibilities for each component
        - fitted_value: predicted y value
        - residual: y - fitted_value (if y provided)

    Examples
    --------
    >>> from multiline.em_with_lane import run_em
    >>> from multiline.utils import em_result_to_dataframe
    >>> em_result = run_em(y, X, K=3, ...)
    >>> df = em_result_to_dataframe(em_result, x=X[:,1], y=y)
    >>> # Analyze results
    >>> # df.groupby('hard_label')['residual'].std()
    """
    n = em_result["resp"].shape[0]
    K = em_result["beta"].shape[0]

    # Start with observation IDs
    data = {"observation_id": np.arange(n)}

    # Add data if provided
    if x is not None:
        data["x"] = x
    if y is not None:
        data["y"] = y

    # Add hard labels
    hard_labels = em_result.get("hard_labels", np.argmax(em_result["resp"], axis=1))
    data["hard_label"] = hard_labels

    # Add responsibilities
    for k in range(K):
        data[f"resp_{k}"] = em_result["resp"][:, k]

    # Compute fitted values
    if x is not None:
        fitted = np.zeros(n)
        for i in range(n):
            k = hard_labels[i]
            if em_result["beta"].shape[1] >= 2:
                fitted[i] = em_result["beta"][k, 0] + em_result["beta"][k, 1] * x[i]
            else:
                fitted[i] = em_result["beta"][k, 0]
        data["fitted_value"] = fitted

        # Add residuals if y provided
        if y is not None:
            data["residual"] = y - fitted

    df = pd.DataFrame(data)
    return df
