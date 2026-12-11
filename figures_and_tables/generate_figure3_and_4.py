#!/usr/bin/env python
"""Create publication figures with smart caching.

This script:
1. Runs EM with multiple random starts (cached)
2. Runs MCMC initialized from EM (cached)
3. Generates two-panel fit comparison figure (EM vs MCMC)
4. Generates corner plot with TRUE VALUES overlaid

Uses the new caching system to avoid recomputing when code/args haven't changed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import linear_sum_assignment

from multiline.cache_utils import cached_computation
from multiline.em_to_mcmc import em_to_mcmc_init
from multiline.em_with_lane import run_em_robust
from multiline.io_utils import (
    load_mcmc_results,
    relabel_posterior,
    save_em_results,
    save_mcmc_results,
)
from multiline.mcmc import parallel_tempering_with_errors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runconfig import REPO_ROOT, load_run, write_provenance  # noqa: E402

CFG = load_run("fig3_4")  # settings: figures_and_tables/runs.toml
EM_CACHE = REPO_ROOT / CFG["em_cache"]
MCMC_CACHE = REPO_ROOT / CFG["cache"]
# The renderer below (K = 4 layout, truth matching) assumes the four-line data.
if CFG["K"] != 4:
    raise SystemExit(f"fig3_4 expects K=4 (four-line data); runs.toml has K={CFG['K']}")

# Set style for publication
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "sans-serif",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "lines.linewidth": 1.5,
    }
)

print("=" * 80)
print("PUBLICATION FIGURES: Realistic Error Dataset (5% Spurious)")
print("Using smart caching - will skip EM/MCMC if code/args unchanged")
print("=" * 80)

# =============================================================================
# Load data
# =============================================================================
print("\nLoading realistic error dataset...")
# Support running from repo root or experiments/ directory
data_path = Path("data") if Path("data").exists() else Path("..") / "data"

data_df = pd.read_csv(REPO_ROOT / CFG["data"])
pars_df = pd.read_csv(REPO_ROOT / CFG["truth"])

x_obs = data_df["log_period_obs"].values
y_obs = data_df["abs_magnitude_obs"].values
sigma_x = data_df["sigma_x"].values
sigma_y = data_df["sigma_y"].values
is_background = data_df["is_background"].values

K = 4
a_true = pars_df["a"].values
b_true = pars_df["b"].values
p_true = pars_df["p"].values
sigma_intrinsic_true = pars_df["sigma_intrinsic"].values
sigma_sq_true = sigma_intrinsic_true**2

n = len(x_obs)
n_bg = is_background.sum()

print(f"Data: n={n}, K={K}, n_bg={n_bg} ({100 * n_bg / n:.1f}%)")
print(f"sigma_y range: [{sigma_y.min():.4f}, {sigma_y.max():.4f}] (magnitude-dependent)")

# =============================================================================
# STEP 1: Run EM with caching
# =============================================================================
print("\n" + "=" * 80)
print("STEP 1: EM FIT (with smart caching)")
print("=" * 80)

# Define code dependencies for EM
em_code_deps = [
    Path("multiline/em_with_lane.py"),
    Path("multiline/em_to_mcmc.py"),
    Path("multiline/utils.py"),  # Used by em_with_lane.py for logsumexp
]


@cached_computation(
    cache_dir=EM_CACHE.parent,
    cache_name=EM_CACHE.stem,
    code_dependencies=em_code_deps,
    verbose=True,
)
def run_cached_em(x_obs, y_obs, sigma_x, sigma_y, K, nu, n_starts, maxiter):  # noqa: N803
    """Run EM with caching."""
    print(f"Running EM with {n_starts} random starts (nu={nu})...")
    em_result = run_em_robust(
        y_obs=y_obs,
        x_obs=x_obs,
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        K=K,
        nu=nu,
        n_starts=n_starts,
        maxiter=maxiter,
        verbose=True,
    )

    print(f"\nEM completed: LL={em_result['log_likelihood']:.2f}")

    # Save EM results
    em_filepath = EM_CACHE
    em_filepath.parent.mkdir(parents=True, exist_ok=True)
    save_em_results(
        em_result,
        em_filepath,
        data_info={
            "filename": Path(CFG["data"]).name,
            "n_obs": n,
            "K": K,
            "n_background": int(n_bg),
            "error_model": "magnitude_dependent_1pct_to_25pct",
        },
        metadata={
            "purpose": "publication",
            "nu": str(nu),
            "n_starts": str(n_starts),
            "maxiter": str(maxiter),
        },
    )
    print(f"EM results saved to {em_filepath}")

    return em_filepath


# Run EM (will use cache if available)
em_filepath = run_cached_em(
    x_obs,
    y_obs,
    sigma_x,
    sigma_y,
    K=CFG["K"],
    nu=CFG["nu"],
    n_starts=CFG["em_n_starts"],
    maxiter=CFG["em_maxiter"],
)

# Load EM results for plotting
print("\nLoading EM results for plotting...")
ds_em = xr.open_dataset(em_filepath)

# Extract EM parameters (EM saves as plain Dataset, not ArviZ format)
beta_em = ds_em["beta"].values  # (component, coef)
sigma2_em = ds_em["sigma2"].values  # (component,)
p_em = ds_em["p"].values  # (component,)
resp_em = ds_em["resp"].values  # (observation, component)

ds_em.close()

# Sort by intercept at median x
x_median = np.median(x_obs)
y_at_median_em = beta_em[:, 0] + beta_em[:, 1] * x_median
sort_idx_em = np.argsort(y_at_median_em)

a_em = beta_em[sort_idx_em, 0]
b_em = beta_em[sort_idx_em, 1]
sigma2_em = sigma2_em[sort_idx_em]
p_em = p_em[sort_idx_em]
resp_em = resp_em[:, sort_idx_em]
assignments_em = np.argmax(resp_em, axis=1)

# Sort true parameters by same criterion for proper comparison
y_at_median_true = a_true + b_true * x_median
sort_idx_true = np.argsort(y_at_median_true)
a_true_sorted = a_true[sort_idx_true]
b_true_sorted = b_true[sort_idx_true]
p_true_sorted = p_true[sort_idx_true]
sigma_true_sorted = sigma_intrinsic_true[sort_idx_true]

# =============================================================================
# STEP 2: Run MCMC with caching
# =============================================================================
print("\n" + "=" * 80)
print("STEP 2: MCMC FIT (with smart caching)")
print("=" * 80)

# Define code dependencies for MCMC
mcmc_code_deps = [
    Path("multiline/mcmc.py"),
    Path("multiline/em_to_mcmc.py"),
    Path("multiline/distributions.py"),
    Path("multiline/utils.py"),  # Used by mcmc.py for TemperatureLadder, logsumexp
    EM_CACHE,  # the MCMC is initialized from this EM fit
]


@cached_computation(
    cache_dir=MCMC_CACHE.parent,
    cache_name=MCMC_CACHE.stem,
    code_dependencies=mcmc_code_deps,
    verbose=True,
)
def run_cached_mcmc(
    x_obs,
    y_obs,
    sigma_x,
    sigma_y,
    K,  # noqa: N803
    nu,
    iters,
    burnin,
    thin,
    chains,
    L,  # noqa: N803
    t_max,
    swap_every,
    seed,  # noqa: N803, E501
):
    """Run ``chains`` independent EM-initialized PT chains, with caching.

    Chain c uses the c-th child of ``numpy.random.SeedSequence(seed)`` for
    both its initial jitter and its sampler, so the run is reproducible.
    """
    print(f"Running MCMC ({chains} chains x {iters} iterations, burn-in {burnin})...")

    # Initialize from EM
    ds_em_init = xr.open_dataset(EM_CACHE)
    em_result_for_init = {
        "beta": ds_em_init["beta"].values,
        "sigma2": ds_em_init["sigma2"].values,
        "p": ds_em_init["p"].values,
        "resp": ds_em_init["resp"].values,
    }
    ds_em_init.close()

    results = []
    for c, child in enumerate(np.random.SeedSequence(seed).spawn(chains)):
        rng = np.random.default_rng(child)
        init_params = em_to_mcmc_init(em_result_for_init, x_obs, add_jitter=True, rng=rng)
        res = parallel_tempering_with_errors(
            y_obs=y_obs,
            x_obs=x_obs,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            K=K,
            nu=nu,
            iters=iters,
            burnin=burnin,
            thin=thin,
            L=L,
            t_max=t_max,
            swap_every=swap_every,
            init_params=init_params,
            seed=rng,
        )
        print(
            f"  chain {c}: {len(res['samples'])} draws in {res['runtime_s']:.0f} s; "
            f"swap rates {np.round(res['swap_rates'], 2)}"
        )
        results.append(res)
    swap = np.array([r["swap_rates"] for r in results])  # (chains, L-1)

    # Save MCMC
    mcmc_filepath = MCMC_CACHE
    mcmc_filepath.parent.mkdir(parents=True, exist_ok=True)
    save_mcmc_results(
        [r["samples"] for r in results],
        mcmc_filepath,
        data_dict={"y_obs": y_obs, "x_obs": x_obs, "sigma_x": sigma_x, "sigma_y": sigma_y},
        data_info={
            "filename": Path(CFG["data"]).name,
            "n_obs": len(y_obs),
            "K": K,
            "n_background": int(is_background.sum()),
            "error_model": "magnitude_dependent",
        },
        metadata={
            "purpose": "publication",
            "nu": str(nu),
            "iters": str(iters),
            "burnin": str(burnin),
            "thin": str(thin),
            "chains": str(chains),
            "L": str(L),
            "t_max": str(t_max),
            "swap_every": str(swap_every),
            "seed": str(seed),
            "swap_rates": json.dumps(swap.tolist()),
            "runtime_s": f"{sum(r['runtime_s'] for r in results):.1f}",
        },
        burnin=0,
        thin=1,
    )
    print(f"MCMC results saved to {mcmc_filepath}")

    return mcmc_filepath


# Run MCMC (will use cache if available)
mcmc_filepath = run_cached_mcmc(
    x_obs,
    y_obs,
    sigma_x,
    sigma_y,
    K=CFG["K"],
    nu=CFG["nu"],
    iters=CFG["iters"],
    burnin=CFG["burnin"],
    thin=CFG["thin"],
    chains=CFG["chains"],
    L=CFG["L"],
    t_max=CFG["t_max"],
    swap_every=CFG["swap_every"],
    seed=CFG["mcmc_seed"],
)

# Load MCMC results
print("\nLoading MCMC results for plotting...")
idata_mcmc = load_mcmc_results(mcmc_filepath)
# Order components in every draw by y(x_med) before pooling chains, so chains
# that label the same lines differently are never averaged together.
idata_mcmc.posterior = relabel_posterior(idata_mcmc.posterior, float(np.median(x_obs)))
posterior = idata_mcmc.posterior

# Extract posterior samples
beta_samples = np.stack([posterior["intercept"].values, posterior["slope"].values], axis=-1)
beta_samples = beta_samples.reshape(-1, K, 2)  # Flatten chains

sigma2_samples = posterior["sigma2"].values.reshape(-1, K)
p_samples = posterior["p"].values.reshape(-1, K)
assigned_samples = posterior["assigned_component"].values.reshape(
    -1, n
)  # (n_samples, n) - component indices

# Sort by intercept to match true component order
y_at_median_post = beta_samples[:, :, 0] + beta_samples[:, :, 1] * x_median
sort_idx_mcmc = np.argsort(np.mean(y_at_median_post, axis=0))

beta_sorted = beta_samples[:, sort_idx_mcmc, :]
sigma2_sorted = sigma2_samples[:, sort_idx_mcmc]
p_sorted = p_samples[:, sort_idx_mcmc]

# Apply same sorting to assignments by remapping indices
# Create a mapping: old_idx -> new_idx
remap = np.zeros(K, dtype=int)
for new_idx, old_idx in enumerate(sort_idx_mcmc):
    remap[old_idx] = new_idx

# Remap all assignments
assigned_sorted = remap[assigned_samples]  # (n_samples, n)

a_mcmc = np.mean(beta_sorted[:, :, 0], axis=0)
b_mcmc = np.mean(beta_sorted[:, :, 1], axis=0)
sigma2_mcmc = np.mean(sigma2_sorted, axis=0)
p_mcmc = np.mean(p_sorted, axis=0)

# Compute posterior responsibilities from assignment frequencies
# For each observation, compute proportion of samples assigned to each component
responsibilities_mcmc = np.zeros((n, K))
for k in range(K):
    responsibilities_mcmc[:, k] = np.mean(assigned_sorted == k, axis=0)

assignments_mcmc = np.argmax(responsibilities_mcmc, axis=1)

# Debug: Check that responsibilities sum to 1
print(f"MCMC responsibilities shape: {responsibilities_mcmc.shape}")
print(
    f"MCMC responsibilities row sums (should be ~1): min={responsibilities_mcmc.sum(axis=1).min():.3f}, max={responsibilities_mcmc.sum(axis=1).max():.3f}"
)
print(f"MCMC assignments range: [{assignments_mcmc.min()}, {assignments_mcmc.max()}]")

# =============================================================================
# FIGURE 1: Two-panel comparison
# =============================================================================
print("\n" + "=" * 80)
print("CREATING FIGURE 1: EM vs MCMC Fits")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# Use consistent color scheme across all publication figures
colors = ["#FF6B35", "#F7931E", "#6A994E", "#4281A4"]

# Left: EM - Plot ALL data points with weight-based coloring, opacity, and size
ax = axes[0]

# For each component, find weight percentiles for dramatic size scaling
# Only consider points with weight >= 0.97 (non-outliers) - very high threshold to show spurious
weight_stats = {}
for k in range(K):
    mask = (assignments_em == k) & (resp_em[:, k] >= 0.97)
    if mask.sum() > 0:
        weights_k = resp_em[mask, k]
        weight_stats[k] = {
            "min": weights_k.min(),
            "max": weights_k.max(),
            "p25": np.percentile(weights_k, 25),  # 75th percentile from top
        }
    else:
        weight_stats[k] = {"min": 0.97, "max": 1.0, "p25": 0.985}

# Plot all points with weight-based size and opacity
# Add 25 to y-values to convert from absolute to apparent magnitude
for i in range(n):
    k_assigned = assignments_em[i]
    weight = np.clip(resp_em[i, k_assigned], 0, 1)

    # Outliers (weight < 0.97) are grey with fixed size/alpha - captures spurious data
    if weight < 0.97:
        color = "grey"
        alpha = 0.3
        markersize = 2.0
    else:
        color = colors[k_assigned]
        w_min = weight_stats[k_assigned]["min"]
        w_p25 = weight_stats[k_assigned]["p25"]
        w_max = weight_stats[k_assigned]["max"]

        # Alpha: smooth scaling across all weights
        w_range = w_max - w_min
        w_norm = (weight - w_min) / w_range if w_range > 1e-06 else 1.0
        alpha = 0.5 + 0.5 * w_norm  # Range [0.5, 1.0]

        # Size: top 75% (weight >= p25) stay small, bottom 25% grow dramatically
        if weight >= w_p25:
            # Top 75%: nearly uniform small size (1.0 to 1.2)
            w_norm_top = (weight - w_p25) / (w_max - w_p25) if w_max - w_p25 > 1e-06 else 1.0
            markersize = 1.0 + 0.2 * (1 - w_norm_top)
        else:
            # Bottom 25%: dramatic increase with sqrt scaling (1.2 to 5.0)
            w_norm_bottom = (weight - w_min) / (w_p25 - w_min) if w_p25 - w_min > 1e-06 else 0.0
            # Use sqrt to make size grow more dramatically for low weights
            size_factor = np.sqrt(1 - w_norm_bottom)  # 0 (top) to 1 (bottom)
            markersize = 1.2 + 3.8 * size_factor  # Range [1.2, 5.0]

    ax.errorbar(
        x_obs[i],
        y_obs[i] + 25,  # Add 25 to convert to apparent magnitude
        xerr=sigma_x[i],
        yerr=sigma_y[i],
        fmt="o",
        markersize=markersize,
        color=color,
        alpha=alpha,
        elinewidth=0.3,
        capsize=0,
    )

# Extended x_grid for true lines
x_grid = np.linspace(x_obs.min(), x_obs.max(), 200)
x_grid_extended = np.linspace(1.25, 3.25, 200)

# Plot fitted lines (add 25 to y)
for k in range(K):
    y_fit = a_em[k] + b_em[k] * x_grid + 25
    ax.plot(
        x_grid, y_fit, "-", linewidth=2.5, color=colors[k], label=f"Line {k + 1} (p={p_em[k]:.2f})"
    )

# Overplot true lines extended to full range (add 25 to y)
for k in range(K):
    y_true = a_true_sorted[k] + b_true_sorted[k] * x_grid_extended + 25
    if k == 0:
        ax.plot(
            x_grid_extended,
            y_true,
            "--",
            linewidth=1.5,
            color=colors[k],
            alpha=0.6,
            label="True lines",
        )
    else:
        ax.plot(x_grid_extended, y_true, "--", linewidth=1.5, color=colors[k], alpha=0.6)

ax.set_xlabel("log(Period)", fontsize=11)
ax.set_ylabel("Simulated Apparent Magnitude", fontsize=11)
ax.set_title(f"EM Fit ({CFG['em_n_starts']} random starts)", fontsize=12, fontweight="bold")
ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
ax.grid(True, alpha=0.2)
ax.invert_yaxis()

# Right: MCMC - Plot ALL data points with weight-based coloring, opacity, and size
ax = axes[1]

# For each component, find weight percentiles for dramatic size scaling
weight_stats_mcmc = {}
for k in range(K):
    mask = (assignments_mcmc == k) & (responsibilities_mcmc[:, k] >= 0.97)
    if mask.sum() > 0:
        weights_k = responsibilities_mcmc[mask, k]
        weight_stats_mcmc[k] = {
            "min": weights_k.min(),
            "max": weights_k.max(),
            "p25": np.percentile(weights_k, 25),  # 75th percentile from top
        }
    else:
        weight_stats_mcmc[k] = {"min": 0.97, "max": 1.0, "p25": 0.985}

# Plot all points with weight-based size and opacity
# Add 25 to y-values to convert from absolute to apparent magnitude
for i in range(n):
    k_assigned = assignments_mcmc[i]
    weight = np.clip(responsibilities_mcmc[i, k_assigned], 0, 1)

    # Outliers (weight < 0.97) are grey with fixed size/alpha - captures spurious data
    if weight < 0.97:
        color = "grey"
        alpha = 0.3
        markersize = 2.0
    else:
        color = colors[k_assigned]
        w_min = weight_stats_mcmc[k_assigned]["min"]
        w_p25 = weight_stats_mcmc[k_assigned]["p25"]
        w_max = weight_stats_mcmc[k_assigned]["max"]

        # Alpha: smooth scaling across all weights
        w_range = w_max - w_min
        w_norm = (weight - w_min) / w_range if w_range > 1e-06 else 1.0
        alpha = 0.5 + 0.5 * w_norm  # Range [0.5, 1.0]

        # Size: top 75% (weight >= p25) stay small, bottom 25% grow dramatically
        if weight >= w_p25:
            # Top 75%: nearly uniform small size (1.0 to 1.2)
            w_norm_top = (weight - w_p25) / (w_max - w_p25) if w_max - w_p25 > 1e-06 else 1.0
            markersize = 1.0 + 0.2 * (1 - w_norm_top)
        else:
            # Bottom 25%: dramatic increase with sqrt scaling (1.2 to 5.0)
            w_norm_bottom = (weight - w_min) / (w_p25 - w_min) if w_p25 - w_min > 1e-06 else 0.0
            # Use sqrt to make size grow more dramatically for low weights
            size_factor = np.sqrt(1 - w_norm_bottom)  # 0 (top) to 1 (bottom)
            markersize = 1.2 + 3.8 * size_factor  # Range [1.2, 5.0]

    ax.errorbar(
        x_obs[i],
        y_obs[i] + 25,  # Add 25 to convert to apparent magnitude
        xerr=sigma_x[i],
        yerr=sigma_y[i],
        fmt="o",
        markersize=markersize,
        color=color,
        alpha=alpha,
        elinewidth=0.3,
        capsize=0,
    )

# Plot fitted lines with uncertainty (add 25 to y)
for k in range(K):
    y_fit = a_mcmc[k] + b_mcmc[k] * x_grid + 25
    y_samples = beta_sorted[:, k, 0][:, None] + beta_sorted[:, k, 1][:, None] * x_grid[None, :] + 25
    y_lower = np.percentile(y_samples, 16, axis=0)
    y_upper = np.percentile(y_samples, 84, axis=0)

    ax.plot(
        x_grid,
        y_fit,
        "-",
        linewidth=2.5,
        color=colors[k],
        label=f"Line {k + 1} (p={p_mcmc[k]:.2f})",
    )
    ax.fill_between(x_grid, y_lower, y_upper, color=colors[k], alpha=0.15)

# Overplot true lines extended to full range (add 25 to y)
for k in range(K):
    y_true = a_true_sorted[k] + b_true_sorted[k] * x_grid_extended + 25
    if k == 0:
        ax.plot(
            x_grid_extended,
            y_true,
            "--",
            linewidth=1.5,
            color=colors[k],
            alpha=0.6,
            label="True lines",
        )
    else:
        ax.plot(x_grid_extended, y_true, "--", linewidth=1.5, color=colors[k], alpha=0.6)

ax.set_xlabel("log(Period)", fontsize=11)
ax.set_ylabel("Simulated Apparent Magnitude", fontsize=11)
ax.set_title("MCMC Fit (EM-initialized PT)", fontsize=12, fontweight="bold")
ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
ax.grid(True, alpha=0.2)
ax.invert_yaxis()

plt.tight_layout()
fig_filepath = Path("writeup/figures/fig3_em_mcmc_comparison.png")
fig_filepath.parent.mkdir(exist_ok=True)
plt.savefig(fig_filepath, dpi=300, bbox_inches="tight")
print(f"  → {fig_filepath}")
plt.savefig(fig_filepath.with_suffix(".pdf"), bbox_inches="tight")
write_provenance(fig_filepath.with_suffix(".pdf"))
print(f"  → {fig_filepath.with_suffix('.pdf')}")
plt.close()

# =============================================================================
# FIGURE 2: Corner plot with TRUE VALUES
# =============================================================================
print("\n" + "=" * 80)
print("CREATING FIGURE 2: Corner Plot with True Values")
print("=" * 80)

# Add sigma (std dev, not variance) to posterior
sigma_from_var = np.sqrt(posterior["sigma2"].values)
idata_mcmc.posterior["sigma"] = xr.DataArray(
    sigma_from_var,
    dims=["chain", "draw", "component"],
    coords={"chain": posterior.chain, "draw": posterior.draw, "component": posterior.component},
)
idata_mcmc.posterior["sigma"].attrs["long_name"] = "Intrinsic scatter (std dev)"

# Add 25 to intercept to convert from absolute to apparent magnitude
intercept_apparent = posterior["intercept"].values + 25
idata_mcmc.posterior["intercept"] = xr.DataArray(
    intercept_apparent,
    dims=["chain", "draw", "component"],
    coords={"chain": posterior.chain, "draw": posterior.draw, "component": posterior.component},
)
idata_mcmc.posterior["intercept"].attrs["long_name"] = "Intercept (apparent magnitude)"

# =============================================================================
# MATCH MCMC components to TRUE components
# =============================================================================
# Note: posterior['intercept'] now has +25 added, so we need to compare with a_true + 25
mcmc_intercepts = posterior["intercept"].mean(dim=["chain", "draw"]).values
a_true_apparent = a_true + 25  # Match the scale

print("\n" + "=" * 80)
print("MATCHING MCMC COMPONENTS TO TRUE COMPONENTS")
print("=" * 80)
print(f"\nMCMC posterior mean intercepts (apparent): {mcmc_intercepts}")
print(f"True intercepts (apparent): {a_true_apparent}")

# Use Hungarian algorithm for optimal matching
cost_matrix = np.abs(mcmc_intercepts[:, None] - a_true_apparent[None, :])
mcmc_idx, true_idx = linear_sum_assignment(cost_matrix)
mcmc_to_true = dict(zip(mcmc_idx, true_idx, strict=False))

print("\nComponent matching (MCMC → True):")
for mcmc_k in range(K):
    true_k = mcmc_to_true[mcmc_k]
    print(
        f"  MCMC component {mcmc_k}: intercept={mcmc_intercepts[mcmc_k]:.2f} → "
        f"True component {true_k}: intercept={a_true_apparent[true_k]:.2f} "
        f"(error={np.abs(mcmc_intercepts[mcmc_k] - a_true_apparent[true_k]):.3f})"
    )

# Create true values matched to MCMC component order
# ArviZ expects space-separated format for multidimensional variables
# Add 25 to intercepts to match apparent magnitude
true_values = {}
for mcmc_k in range(K):
    true_k = mcmc_to_true[mcmc_k]
    true_values[f"intercept {mcmc_k}"] = float(a_true[true_k] + 25)  # Add 25 for apparent magnitude
    true_values[f"slope {mcmc_k}"] = float(b_true[true_k])
    true_values[f"sigma {mcmc_k}"] = float(sigma_intrinsic_true[true_k])
    true_values[f"p {mcmc_k}"] = float(p_true[true_k])

print("\nTrue values matched to MCMC component order:")
for var in ["intercept", "slope", "sigma", "p"]:
    vals = [true_values[f"{var} {k}"] for k in range(K)]
    print(f"  {var}: {vals}")

# Increase subplot limit for 16×16 grid
az.rcParams["plot.max_subplots"] = 300

print("\nGenerating corner plot (this may take a minute)...")
axes = az.plot_pair(
    idata_mcmc,
    var_names=["intercept", "slope", "sigma", "p"],
    kind="kde",
    marginals=True,
    reference_values=true_values,
    reference_values_kwargs={"color": "red", "linestyle": "--", "linewidth": 2.5, "alpha": 0.9},
    figsize=(16, 16),
    divergences=False,
    textsize=8,
)

fig = plt.gcf()

# =============================================================================
# Add median and 10-90% CI labels above diagonal marginals
# =============================================================================
print("\nAdding credible interval labels to marginals...")

var_names = ["intercept", "slope", "sigma", "p"]
n_vars = len(var_names)

# Compute quantiles for each parameter
for i, var_name in enumerate(var_names):
    # Get the posterior samples for this variable (flatten chains)
    var_data = posterior[var_name].values.reshape(-1, K)  # (n_samples, K)

    for k in range(K):
        # Compute median and 10th/90th percentiles
        samples_k = var_data[:, k]
        median = np.percentile(samples_k, 50)
        q10 = np.percentile(samples_k, 10)
        q90 = np.percentile(samples_k, 90)

        # Find the diagonal subplot for this parameter and component
        # ArviZ creates a grid where diagonal[i*K + k] is the marginal for var i, component k
        subplot_idx = i * K + k
        ax = axes[subplot_idx, subplot_idx]

        # Add text above the plot
        # Format the label with appropriate precision
        if var_name == "p" or var_name == "sigma":
            label = f"{median:.3f} [{q10:.3f}, {q90:.3f}]"
        elif var_name == "slope":
            label = f"{median:.2f} [{q10:.2f}, {q90:.2f}]"
        else:  # intercept
            label = f"{median:.1f} [{q10:.1f}, {q90:.1f}]"

        # Add the true value to the label
        true_val = true_values[f"{var_name} {k}"]
        if var_name == "p" or var_name == "sigma":
            label += f"\n(true: {true_val:.3f})"
        elif var_name == "slope":
            label += f"\n(true: {true_val:.2f})"
        else:  # intercept
            label += f"\n(true: {true_val:.1f})"

        # Position the text at the top center of the subplot
        ax.text(
            0.5,
            1.05,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "gray",
                "alpha": 0.8,
            },
        )

        # Add vertical red line at true value
        ax.axvline(true_val, color="red", linestyle="--", linewidth=2.5, alpha=0.9)

# Figure 4: No title/header (removed per user request)

plt.tight_layout()
corner_filepath = Path("writeup/figures/fig4_corner_plot.png")
plt.savefig(corner_filepath, dpi=300, bbox_inches="tight")
print(f"  → {corner_filepath}")
plt.savefig(corner_filepath.with_suffix(".pdf"), bbox_inches="tight")
write_provenance(corner_filepath.with_suffix(".pdf"))
print(f"  → {corner_filepath.with_suffix('.pdf')}")
plt.close()

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print("\nTrue Parameters (matched to MCMC components):")
for mcmc_k in range(K):
    true_k = mcmc_to_true[mcmc_k]
    print(
        f"  MCMC comp {mcmc_k} (True comp {true_k}): "
        f"a={a_true[true_k]:6.2f}, b={b_true[true_k]:6.2f}, "
        f"p={p_true[true_k]:.3f}, σ={sigma_intrinsic_true[true_k]:.4f}"
    )

print("\nEM Estimates:")
for k in range(K):
    print(
        f"  Component {k}: a={a_em[k]:6.2f}, b={b_em[k]:6.2f}, "
        f"p={p_em[k]:.3f}, σ={np.sqrt(sigma2_em[k]):.4f}"
    )

print("\nMCMC Posterior Means:")
sigma_mcmc = np.mean(np.sqrt(sigma2_sorted), axis=0)  # posterior mean of sigma (as in the paper)
for k in range(K):
    print(
        f"  Component {k}: a={a_mcmc[k]:6.2f}, b={b_mcmc[k]:6.2f}, "
        f"p={p_mcmc[k]:.3f}, σ={sigma_mcmc[k]:.4f}"
    )

# Compute errors using matched components
a_true_matched = np.array([a_true[mcmc_to_true[k]] for k in range(K)])
b_true_matched = np.array([b_true[mcmc_to_true[k]] for k in range(K)])
p_true_matched = np.array([p_true[mcmc_to_true[k]] for k in range(K)])
sigma_true_matched = np.array([sigma_intrinsic_true[mcmc_to_true[k]] for k in range(K)])

print("\nParameter Recovery (MCMC vs True, matched components):")
print(f"  Intercept MAE: {np.mean(np.abs(a_mcmc - a_true_matched)):.4f}")
print(f"  Slope MAE:     {np.mean(np.abs(b_mcmc - b_true_matched)):.4f}")
print(f"  Mixing MAE:    {np.mean(np.abs(p_mcmc - p_true_matched)):.4f}")
print(f"  Sigma MAE:     {np.mean(np.abs(sigma_mcmc - sigma_true_matched)):.4f}")

print("\n" + "=" * 80)
print("DONE!")
print(f"  Figures: {fig_filepath}, {corner_filepath}")
print(f"  Results: {em_filepath}, {mcmc_filepath}")
print("=" * 80)
