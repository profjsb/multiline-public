#!/usr/bin/env python
"""Estimate distance modulus between LMC and SMC using MCMC with caching.

This script estimates the distance modulus difference (Δμ) between the Large and
Small Magellanic Clouds using a constrained MCMC approach:

Model Assumptions:
    - LMC and SMC share the same period-luminosity slopes (b) and intrinsic scatter (σ)
    - Intercepts differ by distance modulus: a_SMC = a_LMC + Δμ
    - Mixing proportions (p) can differ between galaxies

Method:
    1. Load EM fit results for LMC and SMC from region-based fits
    2. Fix LMC slopes and scatter as "ground truth"
    3. Use MCMC to estimate Δμ that best explains SMC data
    4. Generate diagnostic plots with distance-based opacity

Caching:
    - Results cached to results/cache/mcmc_distance_modulus.nc
    - Cache invalidates automatically when:
      * EM input files change (em_ogle_lmc_regions.nc, em_ogle_smc_regions.nc)
      * This script's code changes
    - Recomputes only when necessary (typically <10 sec with cache)

Usage:
    # Run distance modulus estimation (uses cache if available)
    python experiments/fit_distance_modulus_mcmc_cached.py

Prerequisites:
    Must have EM results from:
    python experiments/fit_ogle_lpvs_em_regions.py

Outputs:
    results/cache/mcmc_distance_modulus.nc           - MCMC posterior samples
    experiments/distance_modulus_mcmc_diagnostics.png - Trace plots, histograms
    experiments/distance_modulus_data_fits.png       - Data with fitted lines
        * Opacity based on normalized distance (ŝ statistic)
        * ŝ = |y_obs - y_pred| / sqrt(σ²_intrinsic + σ²_obs)
        * Bright (α=1): ŝ < 0.5 (close to line)
        * Faint (α=0.1): ŝ ≥ 2.0 (outliers)
        * Grey: unassigned points (outside all regions)

Results Interpretation:
    Typical output: Δμ = 0.47 ± 0.002 mag
    This corresponds to SMC being ~2 kpc further than LMC

CRITICAL COORDINATE CONVENTION
===============================
**Intercepts are stored at x=0, NOT at X0=log10(30)**

The beta parameters from EM fitting use numpy.polyfit convention:
    y = a + b * x_log

This means beta[:, 0] contains intercepts at x_log=0 (NOT at X0=log10(30)).

CORRECT prediction formula:
    y_pred = beta[k, 0] + beta[k, 1] * x_log

WRONG (do not use):
    y_pred = beta[k, 0] + beta[k, 1] * (x_log - X0)  # ← subtracting X0 is WRONG

Example for Component 1 (LMC):
    beta[0] = [16.758, -4.197]  # intercept at x=0
    At P=10 days (x_log=1.0):   y = 16.758 + (-4.197)*1.0 = 12.56 mag ✓
    At P=30 days (x_log=1.477): y = 16.758 + (-4.197)*1.477 = 10.56 mag

The X0 variable is defined for reference only (to document what period
corresponds to "moderate" values), but should NOT be used in predictions.

History of Bug Fix (Nov 17, 2024)
==================================
An earlier version incorrectly subtracted X0 in 6 prediction locations:
- Line 558: responsibility computation (LMC)
- Line 579: responsibility computation (SMC)
- Line 632: scatter-based opacity (LMC)
- Line 668: line plotting (LMC diagnostic)
- Line 704: scatter-based opacity (SMC)
- Line 734: line plotting (SMC diagnostic)

This caused fit lines to appear ~6 magnitudes too faint. Fixed by removing
all (x - x0) centering and using x directly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from multiline.cache_utils import cached_computation
from multiline.distance_modulus import (
    create_region_mask_functions,
    estimate_delta_map,
    load_region_definitions,
    log_posterior,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures_and_tables"))
from runconfig import REPO_ROOT, load_run  # noqa: E402

LMC_SMC_CFG = load_run("lmc_smc_conditional")  # settings: figures_and_tables/runs.toml
LMC_SMC_CACHE = REPO_ROOT / LMC_SMC_CFG["cache"]
EM_LMC_CACHE = REPO_ROOT / LMC_SMC_CFG["em_lmc_cache"]
EM_SMC_CACHE = REPO_ROOT / LMC_SMC_CFG["em_smc_cache"]

print("=" * 80)
print("DISTANCE MODULUS ESTIMATION: LMC vs SMC (CACHED)")
print("Using EM fit results with MCMC")
print("=" * 80)


def run_mcmc_for_distance_modulus(
    y,
    x,
    sigma_y,
    beta,
    sigma2,
    p_smc,
    n_iter=50000,
    burnin=10000,
    thin=1,
    initial_delta_mu=0.5,
    proposal_sd=0.01,
    region_masks=None,
    verbose=True,
    prior_mean=0.5,
    prior_sd=0.2,
):
    """Metropolis-Hastings MCMC for distance modulus with thinning.

    Parameters
    ----------
    region_masks : list of callable, optional
        List of functions mask_fns[k](x, y) that return boolean arrays
        indicating which points are inside region k.
    """

    # Initialize
    delta_mu = initial_delta_mu
    log_post = log_posterior(
        delta_mu, y, x, sigma_y, beta, sigma2, p_smc, region_masks, prior_mean, prior_sd
    )

    samples = []
    n_accepted = 0

    if verbose:
        print("\nRunning Metropolis-Hastings MCMC...")
        print(f"  Iterations: {n_iter}")
        print(f"  Burnin: {burnin}")
        print(f"  Thinning: keep every {thin} samples")
        print(f"  Initial delta_mu: {initial_delta_mu:.3f}")
        print(f"  Proposal SD: {proposal_sd:.4f}")
        if region_masks is not None:
            print(f"  Using region constraints: {len(region_masks)} regions")

    for i in range(n_iter):
        # Propose new value
        delta_mu_prop = delta_mu + np.random.normal(0, proposal_sd)

        # Compute log-posterior for proposal
        log_post_prop = log_posterior(
            delta_mu_prop, y, x, sigma_y, beta, sigma2, p_smc, region_masks, prior_mean, prior_sd
        )

        # Accept/reject
        log_alpha = log_post_prop - log_post

        if np.log(np.random.rand()) < log_alpha:
            delta_mu = delta_mu_prop
            log_post = log_post_prop
            n_accepted += 1

        # Store sample (after burnin, with thinning)
        if i >= burnin and (i - burnin) % thin == 0:
            samples.append(delta_mu)

        # Progress
        if verbose and (i + 1) % 10000 == 0:
            print(f"  Iteration {i + 1}/{n_iter}, current delta_mu = {delta_mu:.4f}")

    acceptance_rate = n_accepted / n_iter
    if verbose:
        print(f"\nAcceptance rate: {acceptance_rate:.2%}")
        print(f"Effective samples after thinning: {len(samples)}")

    return np.array(samples), acceptance_rate


def compute_convergence_metrics(samples, max_lag=500):
    """Compute simple convergence diagnostics for a 1D chain."""
    n = len(samples)
    if n == 0:
        return {"ess": 0.0, "iat": np.nan, "acf": np.array([]), "max_lag": max_lag}

    centered = samples - np.mean(samples)
    var = np.var(centered)
    if var == 0:
        acf = np.ones(min(max_lag, n - 1) + 1)
        return {"ess": float(n), "iat": 1.0, "acf": acf, "max_lag": len(acf) - 1}

    max_lag = min(max_lag, n - 1)
    acf = np.empty(max_lag + 1)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = np.dot(centered[:-lag], centered[lag:]) / ((n - lag) * var)

    positive_acf = acf[1:]
    cutoff_idx = np.where(positive_acf <= 0)[0]
    if cutoff_idx.size > 0:
        positive_acf = positive_acf[: cutoff_idx[0]]

    iat = 1.0 + 2.0 * np.sum(positive_acf)
    iat = max(iat, 1.0)
    ess = len(samples) / iat

    return {"ess": float(ess), "iat": float(iat), "acf": acf, "max_lag": max_lag}


# Cached wrapper for MCMC
@cached_computation(
    cache_dir=LMC_SMC_CACHE.parent,
    cache_name=LMC_SMC_CACHE.stem,
    code_dependencies=[
        EM_LMC_CACHE,
        EM_SMC_CACHE,
        # The sampler and likelihood live in this script and the library.
        Path(__file__),
        Path(__file__).resolve().parent.parent / "multiline" / "distance_modulus.py",
        Path("experiments/em_initial_regions_smc.json"),
    ],
    verbose=True,
)
def cached_mcmc_distance_modulus(
    y,
    x,
    sigma_y,
    beta,
    sigma2,
    p_smc,
    n_iter,
    burnin,
    thin,
    regions,
    initial_delta_mu=0.5,
    proposal_sd=0.01,
    prior_mean=0.5,
    prior_sd=0.2,
    delta_mu_map=float("nan"),
    delta_mu_map_std=float("nan"),
):
    """
    Cached MCMC for distance modulus.

    ``regions`` are the polygon definitions (plain data, so they hash
    stably across processes); the mask functions are built here.

    Returns xarray Dataset with samples and metadata.
    """
    region_masks = create_region_mask_functions(regions)
    samples, acc_rate = run_mcmc_for_distance_modulus(
        y,
        x,
        sigma_y,
        beta,
        sigma2,
        p_smc,
        n_iter=n_iter,
        burnin=burnin,
        thin=thin,
        initial_delta_mu=initial_delta_mu,
        proposal_sd=proposal_sd,
        region_masks=region_masks,
        verbose=True,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
    )

    # NOTE: beta intercepts are at x=0 (not at X0=log10(30))
    # The EM file stores intercepts from np.polyfit which centers at x=0
    # When predicting, use: y = a + b * x_log (NOT y = a + b * (x_log - X0))
    x0 = np.log10(30.0)  # For reference only - NOT used in predictions

    # Compute summary statistics
    delta_mu_mean = np.mean(samples)
    delta_mu_median = np.median(samples)
    delta_mu_std = np.std(samples)
    delta_mu_q025 = np.percentile(samples, 2.5)
    delta_mu_q975 = np.percentile(samples, 97.5)

    metrics = compute_convergence_metrics(samples)

    # Create xarray Dataset
    ds = xr.Dataset(
        {
            "samples": (["iteration"], samples),
            "delta_mu_mean": delta_mu_mean,
            "delta_mu_median": delta_mu_median,
            "delta_mu_std": delta_mu_std,
            "delta_mu_q025": delta_mu_q025,
            "delta_mu_q975": delta_mu_q975,
            "acceptance_rate": acc_rate,
            "beta_lmc": (["component", "coef"], beta),
            "sigma2_lmc": (["component"], sigma2),
            "p_smc": (["component"], p_smc),
            "acf": (["lag"], metrics["acf"]),
        },
        attrs={
            "purpose": "mcmc_distance_modulus",
            "n_iter": n_iter,
            "burnin": burnin,
            "thin": thin,
            "proposal_sd": proposal_sd,
            "prior_mean": prior_mean,
            "prior_sd": prior_sd,
            "n_samples": len(samples),
            "model": "Same slopes/scatter, different mixing proportions",
            "ess": metrics["ess"],
            "iat": metrics["iat"],
            "x0_reference": float(x0),  # Reference period (intercepts are at x=0, not X0)
            "delta_mu_map": float(delta_mu_map),
            "delta_mu_map_std": float(delta_mu_map_std),
        },
    )

    return ds


# =============================================================================
# Load EM results
# =============================================================================
print("\nLoading EM results...")

lmc_results = xr.open_dataset(EM_LMC_CACHE)
smc_results = xr.open_dataset(EM_SMC_CACHE)

# Extract parameters
lmc_beta = lmc_results["beta"].values  # (K, 2)
lmc_sigma2 = lmc_results["sigma2"].values  # (K,)
lmc_p = lmc_results["p"].values  # (K,)

smc_beta = smc_results["beta"].values
smc_sigma2 = smc_results["sigma2"].values
smc_p = smc_results["p"].values

K = len(lmc_p)

print(f"\nLMC parameters (K={K}):")
for k in range(K):
    print(
        f"  Line {k + 1}: a={lmc_beta[k, 0]:.3f}, b={lmc_beta[k, 1]:.3f}, σ={np.sqrt(lmc_sigma2[k]):.3f}, p={lmc_p[k]:.3f}"
    )

print(f"\nSMC parameters (K={K}):")
for k in range(K):
    print(
        f"  Line {k + 1}: a={smc_beta[k, 0]:.3f}, b={smc_beta[k, 1]:.3f}, σ={np.sqrt(smc_sigma2[k]):.3f}, p={smc_p[k]:.3f}"
    )

# Observed offsets (for reference)
offset_obs = smc_beta[:, 0] - lmc_beta[:, 0]
print("\nObserved intercept offsets (SMC - LMC):")
for k in range(K):
    print(f"  Line {k + 1}: {offset_obs[k]:.3f} mag")
print(f"  Mean: {np.mean(offset_obs):.3f} mag")
print(f"  Std:  {np.std(offset_obs):.3f} mag")

print("\n" + "=" * 80)
print("MODEL ASSUMPTIONS")
print("=" * 80)
print("Shared between LMC and SMC:")
print("  - Slopes (b): Same physical period-luminosity relation")
print("  - Intrinsic scatter (σ): Same physical processes")
print("\nAllowed to differ:")
print("  - Intercepts: Differ by distance modulus Δμ")
print("  - Mixing proportions (p): Different stellar populations")
print("\nMCMC will estimate Δμ using:")
print("  - LMC slopes and scatter (fixed)")
print("  - SMC mixing proportions (fixed)")
print("=" * 80)

# =============================================================================
# Load SMC data for likelihood calculation
# =============================================================================
print("\nLoading SMC data...")

smc_data = pd.read_parquet("data/ogle_cepheids/ogle_smc_lpvs.parquet")
smc_valid = smc_data[
    (smc_data["Per1"].notna()) & (smc_data["W_JK"].notna()) & (smc_data["e_W_JK"].notna())
].copy()
smc_valid["log_period"] = np.log10(smc_valid["Per1"])

# Use all data for likelihood (not downsampled)
x_smc = smc_valid["log_period"].values
y_smc = smc_valid["W_JK"].values
sigma_y_smc = smc_valid["e_W_JK"].values

n_smc = len(y_smc)
print(f"SMC: n={n_smc} observations")

# =============================================================================
# Load SMC region constraints
# =============================================================================
print("\n" + "=" * 80)
print("LOADING SMC REGION CONSTRAINTS")
print("=" * 80)

regions = load_region_definitions("experiments/em_initial_regions_smc.json")
region_masks = create_region_mask_functions(regions)

print(f"Loaded {len(regions)} regions from SMC region file")
for i, region in enumerate(regions):
    print(f"  Region {i + 1}: {len(region['points'])} vertices")

# =============================================================================
# MAP estimate from EM likelihood
# =============================================================================
print("\n" + "=" * 80)
print("EM-STYLE MAP ESTIMATE FOR Δμ")
print("=" * 80)

map_result = estimate_delta_map(
    y_smc,
    x_smc,
    sigma_y_smc,
    lmc_beta,
    lmc_sigma2,
    smc_p,
    region_masks=region_masks,
    bounds=(0.1, 0.9),
    prior_mean=LMC_SMC_CFG["prior_mean"],
    prior_sd=LMC_SMC_CFG["prior_sd"],
)

delta_mu_map = map_result["delta_hat"]
delta_mu_map_std = map_result["std"]
print(f"  MAP estimate: {delta_mu_map:.4f} mag")
if np.isfinite(delta_mu_map_std):
    print(f"  Laplace std:  {delta_mu_map_std:.4f} mag")
else:
    print("  Laplace std:  unavailable (non-concave around optimum)")
print(f"  Evaluations:  {map_result['nfev']}")

delta_mu_naive = float(np.mean(offset_obs))
print(f"\n  Naive intercept mean: {delta_mu_naive:.4f} mag")
print("  (Used as sanity check; not used downstream)")

# =============================================================================
# Run MCMC (with caching)
# =============================================================================
print("\n" + "=" * 80)
print("RUNNING MCMC (WITH SMART CACHING)")
print("=" * 80)

result = cached_mcmc_distance_modulus(
    y_smc,
    x_smc,
    sigma_y_smc,
    lmc_beta,
    lmc_sigma2,
    smc_p,
    n_iter=LMC_SMC_CFG["n_iter"],
    burnin=LMC_SMC_CFG["burnin"],
    thin=LMC_SMC_CFG["thin"],
    proposal_sd=LMC_SMC_CFG["proposal_sd"],
    prior_mean=LMC_SMC_CFG["prior_mean"],
    prior_sd=LMC_SMC_CFG["prior_sd"],
    regions=regions,
    initial_delta_mu=delta_mu_map,
    delta_mu_map=delta_mu_map,
    delta_mu_map_std=delta_mu_map_std,
)

# The decorator writes a freshly computed Dataset atomically and returns its path.
print(f"\n✓ Loading MCMC results from: {result}")
mcmc_results = xr.open_dataset(result)

# Extract results
samples = mcmc_results["samples"].values
delta_mu_mean = float(mcmc_results["delta_mu_mean"].values)
delta_mu_median = float(mcmc_results["delta_mu_median"].values)
delta_mu_std = float(mcmc_results["delta_mu_std"].values)
delta_mu_q025 = float(mcmc_results["delta_mu_q025"].values)
delta_mu_q975 = float(mcmc_results["delta_mu_q975"].values)
acc_rate = float(mcmc_results["acceptance_rate"].values)
ess = float(mcmc_results.attrs.get("ess", np.nan))
iat = float(mcmc_results.attrs.get("iat", np.nan))
if "acf" in mcmc_results:
    acf_values = mcmc_results["acf"].values
else:
    metrics = compute_convergence_metrics(samples)
    acf_values = metrics["acf"]
    ess = metrics["ess"]
    iat = metrics["iat"]
    mcmc_results["acf"] = (["lag"], acf_values)
    mcmc_results.attrs["ess"] = ess
    mcmc_results.attrs["iat"] = iat

# Extract centering point for intercepts
x0 = float(mcmc_results.attrs.get("x0_center", np.log10(30.0)))

# =============================================================================
# Analyze posterior
# =============================================================================
print("\n" + "=" * 80)
print("POSTERIOR SUMMARY")
print("=" * 80)

print("\nDistance modulus (SMC - LMC):")
print(f"  Mean:   {delta_mu_mean:.4f} mag")
print(f"  Median: {delta_mu_median:.4f} mag")
print(f"  Std:    {delta_mu_std:.4f} mag")
print(f"  95% CI: [{delta_mu_q025:.4f}, {delta_mu_q975:.4f}] mag")
print(f"  Acceptance rate: {acc_rate:.2%}")
print("\nConvergence diagnostics:")
print(f"  Effective sample size (ESS): {ess:.0f}")
print(f"  Integrated autocorr time (IAT): {iat:.2f}")
if acf_values is not None and acf_values.size > 1:
    sample_lags = [1, 5, 10, 25, 50]
    lag_values = []
    for lag in sample_lags:
        if lag < acf_values.size:
            lag_values.append(f"lag {lag}: {acf_values[lag]:.3f}")
    if lag_values:
        print("  Autocorrelation:", ", ".join(lag_values))

# =============================================================================
# Diagnostic plots
# =============================================================================
print("\nCreating diagnostic plots...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Trace plot
ax = axes[0, 0]
ax.plot(samples, linewidth=0.5, alpha=0.7)
ax.axhline(delta_mu_mean, color="red", linestyle="--", label=f"Mean = {delta_mu_mean:.4f}")
ax.set_xlabel("MCMC Iteration (post-burnin)")
ax.set_ylabel("Distance Modulus (mag)")
ax.set_title("Trace Plot")
ax.legend()
ax.grid(True, alpha=0.3)

# Histogram
ax = axes[0, 1]
ax.hist(samples, bins=50, density=True, alpha=0.7, edgecolor="black")
ax.axvline(
    delta_mu_mean, color="red", linestyle="--", linewidth=2, label=f"Mean = {delta_mu_mean:.4f}"
)
ax.axvline(
    delta_mu_q025, color="orange", linestyle=":", linewidth=2, label=f"2.5% = {delta_mu_q025:.4f}"
)
ax.axvline(
    delta_mu_q975, color="orange", linestyle=":", linewidth=2, label=f"97.5% = {delta_mu_q975:.4f}"
)
ax.set_xlabel("Distance Modulus (mag)")
ax.set_ylabel("Density")
ax.set_title("Posterior Distribution")
ax.legend()
ax.grid(True, alpha=0.3)

# Autocorrelation
ax = axes[1, 0]
max_lag = min(500, len(acf_values) - 1 if acf_values is not None else len(samples) // 2)
if acf_values is not None and acf_values.size > 0:
    ax.plot(acf_values[: max_lag + 1])
else:
    autocorr = np.correlate(samples - delta_mu_mean, samples - delta_mu_mean, mode="full")
    autocorr = autocorr[len(autocorr) // 2 :]
    autocorr = autocorr / autocorr[0]
    ax.plot(autocorr[:max_lag])
ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
ax.set_xlabel("Lag")
ax.set_ylabel("Autocorrelation")
ax.set_title("Autocorrelation Function")
ax.grid(True, alpha=0.3)

# Running mean
ax = axes[1, 1]
running_mean = np.cumsum(samples) / np.arange(1, len(samples) + 1)
ax.plot(running_mean)
ax.axhline(delta_mu_mean, color="red", linestyle="--", label=f"Final mean = {delta_mu_mean:.4f}")
ax.set_xlabel("MCMC Iteration (post-burnin)")
ax.set_ylabel("Running Mean (mag)")
ax.set_title("Running Mean")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("experiments/distance_modulus_mcmc_diagnostics.png", dpi=300, bbox_inches="tight")
plt.savefig("experiments/distance_modulus_mcmc_diagnostics.pdf", bbox_inches="tight")
print("✓ Saved to experiments/distance_modulus_mcmc_diagnostics.png/pdf")

# =============================================================================
# Visualize fits on LMC and SMC data (with MCMC-based colorized assignments)
# =============================================================================
print("\nCreating data fit visualization...")

# Load LMC data
lmc_data = pd.read_parquet("data/ogle_cepheids/ogle_lmc_lpvs.parquet")
lmc_valid = lmc_data[
    (lmc_data["Per1"].notna()) & (lmc_data["W_JK"].notna()) & (lmc_data["e_W_JK"].notna())
].copy()
lmc_valid["log_period"] = np.log10(lmc_valid["Per1"])

# Compute LMC responsibilities using LMC parameters
x_lmc = lmc_valid["log_period"].values
y_lmc = lmc_valid["W_JK"].values
sigma_y_lmc = lmc_valid["e_W_JK"].values

n_lmc = len(y_lmc)
log_likes_lmc = np.zeros((n_lmc, K))

for k in range(K):
    # Intercepts are at x=0: y = a + b * x
    mean_k = lmc_beta[k, 0] + lmc_beta[k, 1] * x_lmc
    var_k = lmc_sigma2[k] + sigma_y_lmc**2
    log_likes_lmc[:, k] = np.log(lmc_p[k] + 1e-10) + stats.norm.logpdf(
        y_lmc, loc=mean_k, scale=np.sqrt(var_k)
    )

# Convert to responsibilities
max_ll_lmc = np.max(log_likes_lmc, axis=1, keepdims=True)
shifted_lmc = np.clip(log_likes_lmc - max_ll_lmc, a_min=-700, a_max=None)
likes_lmc = np.exp(shifted_lmc)
likes_den_lmc = likes_lmc.sum(axis=1, keepdims=True)
likes_den_lmc[likes_den_lmc == 0] = 1.0
resp_lmc = likes_lmc / likes_den_lmc
lmc_assignments = np.argmax(resp_lmc, axis=1)

# Compute SMC responsibilities using MCMC model (LMC params + delta_mu)
# with region constraints
log_likes_smc = np.zeros((n_smc, K))

for k in range(K):
    # Intercepts are at x=0: y = (a + delta_mu) + b * x
    mean_k = (lmc_beta[k, 0] + delta_mu_mean) + lmc_beta[k, 1] * x_smc
    var_k = lmc_sigma2[k] + sigma_y_smc**2
    log_likes_smc[:, k] = np.log(smc_p[k] + 1e-10) + stats.norm.logpdf(
        y_smc, loc=mean_k, scale=np.sqrt(var_k)
    )

    # Apply region constraint: set likelihood to -inf outside region
    inside_k = region_masks[k](x_smc, y_smc)
    log_likes_smc[~inside_k, k] = -np.inf

# Convert to responsibilities
max_ll_smc = np.max(log_likes_smc, axis=1, keepdims=True)
max_ll_smc[~np.isfinite(max_ll_smc)] = -1e10
shifted_smc = np.clip(log_likes_smc - max_ll_smc, a_min=-700, a_max=None)
likes_smc = np.exp(shifted_smc)
likes_den_smc = likes_smc.sum(axis=1, keepdims=True)
likes_den_smc[likes_den_smc == 0] = 1.0
resp_smc = likes_smc / likes_den_smc
smc_assignments = np.argmax(resp_smc, axis=1)

print(f"LMC: n={len(lmc_valid)} observations")
print(f"SMC: n={len(smc_valid)} observations")
print("\nMCMC-based hard assignments (SMC):")
for k in range(K):
    count = np.sum(smc_assignments == k)
    print(f"  Component {k + 1}: {count:,} ({100 * count / n_smc:.1f}%)")

# Create side-by-side plots
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Plot period range for lines
x_plot = np.logspace(np.log10(5), np.log10(2000), 200)
log_x_plot = np.log10(x_plot)

# Define colors for each component
colors = plt.cm.tab10(np.arange(K))

# LMC plot
ax = axes[0]

# Overlay colorized MCMC-based assignments with distance-based opacity
for k in range(K):
    mask = lmc_assignments == k
    if np.sum(mask) == 0:
        continue

    # Compute distance from assigned line in units of combined scatter
    x_k = x_lmc[mask]
    y_k = y_lmc[mask]
    sigma_y_k = sigma_y_lmc[mask]

    # Predicted value on the line
    # Intercepts are at x=0: y = a + b * x
    y_pred_k = lmc_beta[k, 0] + lmc_beta[k, 1] * x_k

    # Combined scatter: σ_combined = sqrt(σ_intrinsic^2 + σ_obs^2)
    sigma_intrinsic_k = np.sqrt(lmc_sigma2[k])
    sigma_combined_k = np.sqrt(sigma_intrinsic_k**2 + sigma_y_k**2)

    # Normalized distance: s_hat = (y_obs - y_pred) / σ_combined
    s_hat_k = np.abs(y_k - y_pred_k) / sigma_combined_k

    # Opacity: 1.0 for s_hat < 0.5, falling off to 0.1 by s_hat = 2.0
    # Use smooth transition: α = 1.0 - 0.9 * ((s_hat - 0.5) / 1.5)^2 for 0.5 < s_hat < 2.0
    alpha_values = np.ones_like(s_hat_k)
    transition_mask = (s_hat_k >= 0.5) & (s_hat_k < 2.0)
    alpha_values[transition_mask] = 1.0 - 0.9 * ((s_hat_k[transition_mask] - 0.5) / 1.5) ** 2
    alpha_values[s_hat_k >= 2.0] = 0.1

    # Create RGBA array for this component
    n_points = np.sum(mask)
    rgba = np.zeros((n_points, 4))
    rgba[:, :3] = np.clip(colors[k][:3], 0, 1)  # RGB channels, clipped to [0,1]
    rgba[:, 3] = np.clip(alpha_values, 0, 1)  # Alpha channel, clipped to [0,1]

    # Scatter plot with per-point colors
    ax.scatter(
        lmc_valid[mask]["Per1"],
        lmc_valid[mask]["W_JK"],
        s=1.5,
        c=rgba,
        rasterized=True,
        zorder=2,
        label=f"Comp {k + 1} data",
    )

# Plot fitted lines
for k in range(K):
    # Intercepts are at x=0: y = a + b * x
    y_plot = lmc_beta[k, 0] + lmc_beta[k, 1] * log_x_plot
    ax.plot(
        x_plot,
        y_plot,
        linewidth=3.0,
        color=colors[k],
        zorder=3,
        label=f"Line {k + 1} (p={lmc_p[k]:.2f})",
    )

ax.set_xscale("log")
ax.set_xlabel("Period (days)", fontsize=14)
ax.set_ylabel("W_JK (Wesenheit Index)", fontsize=14)
ax.set_title(f"LMC - EM Fit (n={len(lmc_valid):,}, K={K})", fontsize=16, fontweight="bold")
ax.legend(fontsize=9, loc="upper right", ncol=2)
ax.invert_yaxis()
ax.set_ylim(15, 7)
ax.grid(True, alpha=0.3)
ax.set_xlim(5, 2000)

# SMC plot with posterior mean distance modulus
ax = axes[1]

# Overlay colorized MCMC-based assignments with distance-based opacity
for k in range(K):
    mask = smc_assignments == k
    if np.sum(mask) == 0:
        continue

    # Compute distance from assigned line in units of combined scatter
    x_k = x_smc[mask]
    y_k = y_smc[mask]
    sigma_y_k = sigma_y_smc[mask]

    # Predicted value on the line (with distance modulus offset)
    # Intercepts are at x=0: y = (a + delta_mu) + b * x
    y_pred_k = (lmc_beta[k, 0] + delta_mu_mean) + lmc_beta[k, 1] * x_k

    # Combined scatter: σ_combined = sqrt(σ_intrinsic^2 + σ_obs^2)
    sigma_intrinsic_k = np.sqrt(lmc_sigma2[k])
    sigma_combined_k = np.sqrt(sigma_intrinsic_k**2 + sigma_y_k**2)

    # Normalized distance: s_hat = (y_obs - y_pred) / σ_combined
    s_hat_k = np.abs(y_k - y_pred_k) / sigma_combined_k

    # Opacity: 1.0 for s_hat < 0.5, falling off to 0.1 by s_hat = 2.0
    # Use smooth transition: α = 1.0 - 0.9 * ((s_hat - 0.5) / 1.5)^2 for 0.5 < s_hat < 2.0
    alpha_values = np.ones_like(s_hat_k)
    transition_mask = (s_hat_k >= 0.5) & (s_hat_k < 2.0)
    alpha_values[transition_mask] = 1.0 - 0.9 * ((s_hat_k[transition_mask] - 0.5) / 1.5) ** 2
    alpha_values[s_hat_k >= 2.0] = 0.1

    # Create RGBA array for this component
    n_points = np.sum(mask)
    rgba = np.zeros((n_points, 4))
    rgba[:, :3] = np.clip(colors[k][:3], 0, 1)  # RGB channels, clipped to [0,1]
    rgba[:, 3] = np.clip(alpha_values, 0, 1)  # Alpha channel, clipped to [0,1]

    # Scatter plot with per-point colors
    ax.scatter(
        smc_valid[mask]["Per1"], smc_valid[mask]["W_JK"], s=1.5, c=rgba, rasterized=True, zorder=2
    )

# Plot fitted lines (LMC parameters + distance modulus offset)
for k in range(K):
    # Intercepts are at x=0: y = (a + delta_mu) + b * x
    y_plot = (lmc_beta[k, 0] + delta_mu_mean) + lmc_beta[k, 1] * log_x_plot
    ax.plot(
        x_plot,
        y_plot,
        linewidth=3.0,
        color=colors[k],
        zorder=3,
        label=f"Line {k + 1} (p_SMC={smc_p[k]:.2f})",
    )

ax.set_xscale("log")
ax.set_xlabel("Period (days)", fontsize=14)
ax.set_ylabel("W_JK (Wesenheit Index)", fontsize=14)
ax.set_title(
    f"SMC - MCMC Fit (n={len(smc_valid):,}, Δμ={delta_mu_mean:.4f}±{delta_mu_std:.4f})",
    fontsize=16,
    fontweight="bold",
)
ax.legend(fontsize=9, loc="upper right", ncol=2)
ax.invert_yaxis()
ax.set_ylim(15, 7)
ax.grid(True, alpha=0.3)
ax.set_xlim(5, 2000)

# Add text box explaining colorization
textstr = (
    "Colors show MCMC assignments:\n"
    "• Colored by highest probability line\n"
    "• Opacity based on normalized distance:\n"
    "  ŝ = |y_obs - y_pred| / σ_combined\n"
    "  σ_combined = √(σ²_intrinsic + σ²_obs)\n"
    "  → Bright (α=1): ŝ < 0.5\n"
    "  → Faint (α=0.1): ŝ ≥ 2.0"
)
props = {"boxstyle": "round", "facecolor": "wheat", "alpha": 0.8}
ax.text(
    0.02, 0.02, textstr, transform=ax.transAxes, fontsize=9, verticalalignment="bottom", bbox=props
)

plt.tight_layout()
plt.savefig("experiments/distance_modulus_data_fits.png", dpi=300, bbox_inches="tight")
plt.savefig("experiments/distance_modulus_data_fits.pdf", bbox_inches="tight")
print("✓ Saved to experiments/distance_modulus_data_fits.png/pdf")

print("\n" + "=" * 80)
print("COMPLETE")
print("=" * 80)
print(f"\nFinal estimate: Δμ = {delta_mu_mean:.4f} ± {delta_mu_std:.4f} mag")
print(f"95% credible interval: [{delta_mu_q025:.4f}, {delta_mu_q975:.4f}] mag")
print("\nCache location: results/cache/mcmc_distance_modulus.nc")
print("(Cache invalidates automatically when EM inputs or code changes)")
