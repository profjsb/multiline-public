"""
Convert EM results to MCMC initialization.

This module provides functions to use EM point estimates as starting values
for MCMC sampling, enabling warm starts and better exploration.
"""

import numpy as np
import pandas as pd


def em_to_mcmc_init(em_result, x_obs, add_jitter=True, jitter_scale=0.05, rng=None):
    """
    Convert EM results to MCMC initialization parameters.

    Takes the point estimates from EM and converts them to the format
    expected by MultiLine MCMC initialization. Optionally adds small
    jitter to avoid starting exactly at a mode.

    Parameters
    ----------
    em_result : dict
        Result from run_em_robust() or run_em_with_errors() with keys:
        - 'beta' : (K, 2) array of [intercept, slope]
        - 'sigma2' : (K,) array of intrinsic variances
        - 'p' : (K,) array of mixing proportions
        - 'resp' : (n, K) array of responsibilities
    x_obs : (n,) array
        Observed x values (for sorting components)
    add_jitter : bool, default=True
        Add small random perturbation to avoid starting exactly at mode
        Helps MCMC explore rather than get stuck
    jitter_scale : float, default=0.05
        Scale of jitter relative to parameter ranges
    rng : int or numpy.random.Generator, optional
        Source of the jitter (a seed or Generator); None uses fresh entropy.
        0.05 = 5% of typical parameter range

    Returns
    -------
    init_params : dict
        Dictionary suitable for `parallel_tempering_with_errors()`:
        - 'beta' : (K, 2) array, [intercept, slope] for each component
        - 'sigma2' : (K,) array, intrinsic variances
        - 'p' : (K,) array, mixing proportions
        - 'Z' : (n, K) array, hard assignments from EM responsibilities
        Also includes legacy keys for backward compatibility:
        - 'a', 'b', 'sigma_sq', 'I'

    Notes
    -----
    - Components are sorted by intercept value at median(x)
    - Hard assignments (I) are deterministic from max responsibility
    - Jitter is applied to continuous parameters (a, b, sigma_sq) but not p or I
    - Jitter uses truncated normal to keep parameters in valid range

    Examples
    --------
    >>> # Run EM first
    >>> em_result = run_em_robust(y_obs, x_obs, sigma_x, sigma_y, K=4)
    >>>
    >>> # Convert to MCMC init
    >>> init_params = em_to_mcmc_init(em_result, x_obs)
    >>>
    >>> # Use in MCMC
    >>> from multiline.structures import initialize
    >>> par = initialize(X, y, K, hyper, init_params=init_params)
    """
    beta = em_result["beta"]  # (K, 2)
    sigma2 = em_result["sigma2"]  # (K,)
    p = em_result["p"]  # (K,)
    resp = em_result["resp"]  # (n, K)

    K = len(p)
    n = len(x_obs)

    # Sort components by intercept at median x (matches EM convention)
    x_median = np.median(x_obs)
    y_at_median = beta[:, 0] + beta[:, 1] * x_median
    sort_idx = np.argsort(y_at_median)

    # Extract sorted parameters
    a = beta[sort_idx, 0]
    b = beta[sort_idx, 1]
    sigma_sq = sigma2[sort_idx]
    p_sorted = p[sort_idx]

    # Hard assignments from responsibilities (with sorting)
    I = np.zeros((n, K), dtype=int)
    assigned = np.argmax(resp, axis=1)

    # Map old indices to new sorted indices
    sort_mapping = {old: new for new, old in enumerate(sort_idx)}
    assigned_sorted = np.array([sort_mapping[a] for a in assigned])

    for i in range(n):
        I[i, assigned_sorted[i]] = 1

    # Add jitter if requested
    if add_jitter:
        rng = np.random.default_rng(rng)
        # Intercept jitter: scale by range
        a_range = a.max() - a.min() if K > 1 else 1.0
        a_jitter = rng.normal(0, jitter_scale * a_range, K)
        a = a + a_jitter

        # Slope jitter: scale by range
        b_range = b.max() - b.min() if K > 1 else 1.0
        b_jitter = rng.normal(0, jitter_scale * b_range, K)
        b = b + b_jitter

        # Variance jitter: scale by median (keep positive)
        sigma_sq_median = np.median(sigma_sq)
        sigma_sq_jitter = np.abs(rng.normal(0, jitter_scale * sigma_sq_median, K))
        sigma_sq = sigma_sq + sigma_sq_jitter
        sigma_sq = np.maximum(sigma_sq, 1e-6)  # Ensure positive

        # Mixing proportions: add small jitter and renormalize
        p_jitter = rng.dirichlet(p_sorted * 100 + 1)  # Concentrate around EM
        p_sorted = 0.9 * p_sorted + 0.1 * p_jitter  # 90% EM, 10% jitter
        p_sorted = p_sorted / p_sorted.sum()  # Renormalize

    # Convert to format expected by parallel_tempering_with_errors
    beta = np.column_stack([a, b])  # (K, 2) array [intercept, slope]

    init_params = {
        "beta": beta,
        "sigma2": sigma_sq,
        "p": p_sorted,
        "Z": I,
        # Also include old format for backward compatibility
        "a": a,
        "b": b,
        "sigma_sq": sigma_sq,
        "I": I,
    }

    return init_params


def em_to_mcmc_summary(em_result, x_obs, verbose=True):
    """
    Print summary of EM results in format suitable for MCMC comparison.

    Parameters
    ----------
    em_result : dict
        Result from run_em_robust() or run_em_with_errors()
    x_obs : (n,) array
        Observed x values
    verbose : bool, default=True
        Print summary to console

    Returns
    -------
    summary : pd.DataFrame
        Summary statistics for each component
    """
    beta = em_result["beta"]
    sigma2 = em_result["sigma2"]
    p = em_result["p"]

    K = len(p)

    # Sort components
    x_median = np.median(x_obs)
    y_at_median = beta[:, 0] + beta[:, 1] * x_median
    sort_idx = np.argsort(y_at_median)

    # Create summary dataframe
    summary = pd.DataFrame(
        {
            "component": np.arange(1, K + 1),
            "intercept_a": beta[sort_idx, 0],
            "slope_b": beta[sort_idx, 1],
            "variance_sigma2": sigma2[sort_idx],
            "mixing_p": p[sort_idx],
        }
    )

    if verbose:
        print("=" * 70)
        print("EM POINT ESTIMATES (for MCMC initialization)")
        print("=" * 70)
        print(summary.to_string(index=False))
        print()
        print(f"Log-likelihood: {em_result.get('log_likelihood', 'N/A'):.2f}")
        if "ll_range" in em_result:
            print(f"LL range (multi-start): {em_result['ll_range']:.2f}")
        print("=" * 70)

    return summary


def compare_em_mcmc(em_result, mcmc_draws, x_obs, burn_frac=0.5):
    """
    Compare EM point estimates to MCMC posterior summaries.

    Parameters
    ----------
    em_result : dict
        EM results from run_em_robust()
    mcmc_draws : pd.DataFrame
        MCMC draws from fit_multiline_MCMC()
    x_obs : (n,) array
        Observed x values
    burn_frac : float, default=0.5
        Fraction of draws to discard as burn-in

    Returns
    -------
    comparison : pd.DataFrame
        Side-by-side comparison of EM and MCMC estimates
    """
    # Get EM estimates
    beta = em_result["beta"]
    sigma2 = em_result["sigma2"]
    p = em_result["p"]
    K = len(p)

    # Sort EM results
    x_median = np.median(x_obs)
    y_at_median = beta[:, 0] + beta[:, 1] * x_median
    sort_idx = np.argsort(y_at_median)

    em_a = beta[sort_idx, 0]
    em_b = beta[sort_idx, 1]
    em_sigma2 = sigma2[sort_idx]
    em_p = p[sort_idx]

    # Get MCMC posterior means (after burn-in)
    n_draws = len(mcmc_draws)
    burn_idx = int(n_draws * burn_frac)
    mcmc_post = mcmc_draws.iloc[burn_idx:]

    mcmc_a = np.array([mcmc_post[("a", k)].mean() for k in range(K)])
    mcmc_b = np.array([mcmc_post[("b", k)].mean() for k in range(K)])
    mcmc_sigma2 = np.array([mcmc_post[("sigma_sq", k)].mean() for k in range(K)])
    mcmc_p = np.array([mcmc_post[("p", k)].mean() for k in range(K)])

    # Create comparison dataframe
    comparison = pd.DataFrame(
        {
            "comp": np.arange(1, K + 1),
            "EM_a": em_a,
            "MCMC_a": mcmc_a,
            "diff_a": mcmc_a - em_a,
            "EM_b": em_b,
            "MCMC_b": mcmc_b,
            "diff_b": mcmc_b - em_b,
            "EM_sigma2": em_sigma2,
            "MCMC_sigma2": mcmc_sigma2,
            "EM_p": em_p,
            "MCMC_p": mcmc_p,
        }
    )

    print("=" * 80)
    print("EM vs MCMC COMPARISON")
    print("=" * 80)
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 80)

    return comparison
