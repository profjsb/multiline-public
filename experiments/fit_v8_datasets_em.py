#!/usr/bin/env python
"""Fit v8a and v8b datasets using EM with caching infrastructure.

This script:
1. Runs EM with multiple random starts for both v8a and v8b (cached)
2. Prints fit results
3. Creates side-by-side plots showing EM fits
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import xarray as xr

from multiline.cache_utils import cached_computation
from multiline.em_with_lane import run_em_robust
from multiline.io_utils import save_em_results

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures_and_tables"))
from runconfig import REPO_ROOT, data_fingerprint, load_run, read_table  # noqa: E402

FIG5_CFG = load_run("fig5")  # data and EM cache paths: figures_and_tables/runs.toml
EM_A_CACHE = REPO_ROOT / FIG5_CFG["em_a_cache"]
EM_B_CACHE = REPO_ROOT / FIG5_CFG["em_b_cache"]

# Matplotlib is optional; plotting step will try to import it lazily.

print("=" * 80)
print("FIT v8a AND v8b DATASETS WITH EM")
print("Using smart caching - will skip EM if code/args unchanged")
print("=" * 80)

# =============================================================================
# Load v8a data
# =============================================================================
print("\nLoading v8a dataset...")
v8a_data = read_table(REPO_ROOT / FIG5_CFG["data_a"])
v8a_pars = read_table(REPO_ROOT / FIG5_CFG["truth_a"])

x_obs_v8a = v8a_data["log_period_obs"].values
y_obs_v8a = v8a_data["abs_magnitude_obs"].values
sigma_x_v8a = v8a_data["sigma_x"].values
sigma_y_v8a = v8a_data["sigma_y"].values
is_background_v8a = v8a_data["is_background"].values

K = 4
n_v8a = len(x_obs_v8a)
n_bg_v8a = is_background_v8a.sum()

print(f"v8a: n={n_v8a}, K={K}, n_bg={n_bg_v8a} ({100 * n_bg_v8a / n_v8a:.1f}%)")
print(f"  True intercepts: {v8a_pars['a'].values}")
print(f"  True slopes: {v8a_pars['b'].values}")

# =============================================================================
# Load v8b data
# =============================================================================
print("\nLoading v8b dataset...")
v8b_data = read_table(REPO_ROOT / FIG5_CFG["data_b"])
v8b_pars = read_table(REPO_ROOT / FIG5_CFG["truth_b"])

x_obs_v8b = v8b_data["log_period_obs"].values
y_obs_v8b = v8b_data["abs_magnitude_obs"].values
sigma_x_v8b = v8b_data["sigma_x"].values
sigma_y_v8b = v8b_data["sigma_y"].values
is_background_v8b = v8b_data["is_background"].values

n_v8b = len(x_obs_v8b)
n_bg_v8b = is_background_v8b.sum()

print(f"v8b: n={n_v8b}, K={K}, n_bg={n_bg_v8b} ({100 * n_bg_v8b / n_v8b:.1f}%)")
print(f"  True intercepts: {v8b_pars['a'].values}")
print(f"  True slopes: {v8b_pars['b'].values}")

# =============================================================================
# STEP 1: Run EM on v8a with caching
# =============================================================================
print("\n" + "=" * 80)
print("STEP 1: EM FIT FOR v8a")
print("=" * 80)

# Define code dependencies for EM
em_code_deps = [Path("multiline/em_with_lane.py"), Path("multiline/em_to_mcmc.py")]


@cached_computation(
    cache_dir=EM_A_CACHE.parent,
    cache_name=EM_A_CACHE.stem,
    code_dependencies=em_code_deps,
    verbose=True,
)
def run_cached_em_v8a(x_obs, y_obs, sigma_x, sigma_y, K, nu, n_starts, maxiter, assignment_mode):
    """Run EM on v8a with caching."""
    print(
        f"Running EM on v8a with {n_starts} random starts (nu={nu}, assignment_mode={assignment_mode})..."
    )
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
        assignment_mode=assignment_mode,
    )

    print(f"\nEM v8a completed: LL={em_result['log_likelihood']:.2f}")

    # Save EM results
    em_filepath = EM_A_CACHE
    em_filepath.parent.mkdir(parents=True, exist_ok=True)
    save_em_results(
        em_result,
        em_filepath,
        data_info={
            "filename": Path(FIG5_CFG["data_a"]).name,
            "n_obs": n_v8a,
            "K": K,
            "n_background": int(n_bg_v8a),
            "error_model": "magnitude_dependent",
        },
        metadata={
            "purpose": "v8a_fit",
            "nu": str(nu),
            "n_starts": str(n_starts),
            "data_sha256": data_fingerprint(x_obs, y_obs, sigma_x, sigma_y),
        },
    )
    print(f"EM v8a results saved to {em_filepath}")

    return em_filepath


# Run EM on v8a (comprehensive search with 50 random starts and annealed assignment)
em_filepath_v8a = run_cached_em_v8a(
    x_obs_v8a,
    y_obs_v8a,
    sigma_x_v8a,
    sigma_y_v8a,
    K=4,
    nu=5.0,
    n_starts=50,
    maxiter=500,
    assignment_mode="annealed",
)

# =============================================================================
# STEP 2: Run EM on v8b with caching
# =============================================================================
print("\n" + "=" * 80)
print("STEP 2: EM FIT FOR v8b")
print("=" * 80)


@cached_computation(
    cache_dir=EM_B_CACHE.parent,
    cache_name=EM_B_CACHE.stem,
    code_dependencies=em_code_deps,
    verbose=True,
)
def run_cached_em_v8b(x_obs, y_obs, sigma_x, sigma_y, K, nu, n_starts, maxiter, assignment_mode):
    """Run EM on v8b with caching."""
    print(
        f"Running EM on v8b with {n_starts} random starts (nu={nu}, assignment_mode={assignment_mode})..."
    )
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
        assignment_mode=assignment_mode,
    )

    print(f"\nEM v8b completed: LL={em_result['log_likelihood']:.2f}")

    # Save EM results
    em_filepath = EM_B_CACHE
    em_filepath.parent.mkdir(parents=True, exist_ok=True)
    save_em_results(
        em_result,
        em_filepath,
        data_info={
            "filename": Path(FIG5_CFG["data_b"]).name,
            "n_obs": n_v8b,
            "K": K,
            "n_background": int(n_bg_v8b),
            "error_model": "magnitude_dependent",
        },
        metadata={
            "purpose": "v8b_fit",
            "nu": str(nu),
            "n_starts": str(n_starts),
            "data_sha256": data_fingerprint(x_obs, y_obs, sigma_x, sigma_y),
        },
    )
    print(f"EM v8b results saved to {em_filepath}")

    return em_filepath


# Run EM on v8b (comprehensive search with 50 random starts and annealed assignment)
em_filepath_v8b = run_cached_em_v8b(
    x_obs_v8b,
    y_obs_v8b,
    sigma_x_v8b,
    sigma_y_v8b,
    K=4,
    nu=5.0,
    n_starts=50,
    maxiter=500,
    assignment_mode="annealed",
)

# =============================================================================
# STEP 3: Print results
# =============================================================================
print("\n" + "=" * 80)
print("STEP 3: PRINT EM FIT RESULTS")
print("=" * 80)

# Load v8a EM results
ds_em_v8a = xr.open_dataset(em_filepath_v8a)
beta_em_v8a = ds_em_v8a["beta"].values  # (component, coef)
sigma2_em_v8a = ds_em_v8a["sigma2"].values  # (component,)
p_em_v8a = ds_em_v8a["p"].values  # (component,)
resp_em_v8a = ds_em_v8a["resp"].values  # (observation, component)
ll_v8a = float(ds_em_v8a["log_likelihood"].values)

# Sort v8a EM results by intercept at median x (to handle label switching)
x_median_v8a = np.median(x_obs_v8a)
y_at_median_em_v8a = beta_em_v8a[:, 0] + beta_em_v8a[:, 1] * x_median_v8a
sort_idx_em_v8a = np.argsort(y_at_median_em_v8a)

beta_em_v8a = beta_em_v8a[sort_idx_em_v8a]
sigma2_em_v8a = sigma2_em_v8a[sort_idx_em_v8a]
p_em_v8a = p_em_v8a[sort_idx_em_v8a]
resp_em_v8a = resp_em_v8a[:, sort_idx_em_v8a]

# Sort true v8a parameters by same criterion
a_true_v8a = v8a_pars["a"].values
b_true_v8a = v8a_pars["b"].values
p_true_v8a = v8a_pars["p"].values
sigma_true_v8a = v8a_pars["sigma_intrinsic"].values
y_at_median_true_v8a = a_true_v8a + b_true_v8a * x_median_v8a
sort_idx_true_v8a = np.argsort(y_at_median_true_v8a)

a_true_v8a_sorted = a_true_v8a[sort_idx_true_v8a]
b_true_v8a_sorted = b_true_v8a[sort_idx_true_v8a]
p_true_v8a_sorted = p_true_v8a[sort_idx_true_v8a]
sigma_true_v8a_sorted = sigma_true_v8a[sort_idx_true_v8a]

print("\nv8a EM Results:")
print(f"  Log-likelihood: {ll_v8a:.2f}")
print("\n  Component | Intercept (a) | Slope (b)  | Mix Prop (p) | Sigma")
print("  " + "-" * 65)
for k in range(K):
    a_em = beta_em_v8a[k, 0]
    b_em = beta_em_v8a[k, 1]
    p_k = p_em_v8a[k]
    sigma_k = np.sqrt(sigma2_em_v8a[k])
    print(f"  {k + 1:^9} | {a_em:^13.3f} | {b_em:^10.3f} | {p_k:^12.3f} | {sigma_k:^6.3f}")

print("\n  True values (sorted by y at median x):")
for k in range(K):
    a_true = a_true_v8a_sorted[k]
    b_true = b_true_v8a_sorted[k]
    p_true = p_true_v8a_sorted[k]
    sigma_true = sigma_true_v8a_sorted[k]
    print(
        f"  {k + 1:^9} | {a_true:^13.3f} | {b_true:^10.3f} | {p_true:^12.3f} | {sigma_true:^6.3f}"
    )

# Load v8b EM results
ds_em_v8b = xr.open_dataset(em_filepath_v8b)
beta_em_v8b = ds_em_v8b["beta"].values  # (component, coef)
sigma2_em_v8b = ds_em_v8b["sigma2"].values  # (component,)
p_em_v8b = ds_em_v8b["p"].values  # (component,)
resp_em_v8b = ds_em_v8b["resp"].values  # (observation, component)
ll_v8b = float(ds_em_v8b["log_likelihood"].values)

# Sort v8b EM results by intercept at median x (to handle label switching)
x_median_v8b = np.median(x_obs_v8b)
y_at_median_em_v8b = beta_em_v8b[:, 0] + beta_em_v8b[:, 1] * x_median_v8b
sort_idx_em_v8b = np.argsort(y_at_median_em_v8b)

beta_em_v8b = beta_em_v8b[sort_idx_em_v8b]
sigma2_em_v8b = sigma2_em_v8b[sort_idx_em_v8b]
p_em_v8b = p_em_v8b[sort_idx_em_v8b]
resp_em_v8b = resp_em_v8b[:, sort_idx_em_v8b]

# Sort true v8b parameters by same criterion
a_true_v8b = v8b_pars["a"].values
b_true_v8b = v8b_pars["b"].values
p_true_v8b = v8b_pars["p"].values
sigma_true_v8b = v8b_pars["sigma_intrinsic"].values
y_at_median_true_v8b = a_true_v8b + b_true_v8b * x_median_v8b
sort_idx_true_v8b = np.argsort(y_at_median_true_v8b)

a_true_v8b_sorted = a_true_v8b[sort_idx_true_v8b]
b_true_v8b_sorted = b_true_v8b[sort_idx_true_v8b]
p_true_v8b_sorted = p_true_v8b[sort_idx_true_v8b]
sigma_true_v8b_sorted = sigma_true_v8b[sort_idx_true_v8b]

print("\nv8b EM Results:")
print(f"  Log-likelihood: {ll_v8b:.2f}")
print("\n  Component | Intercept (a) | Slope (b)  | Mix Prop (p) | Sigma")
print("  " + "-" * 65)
for k in range(K):
    a_em = beta_em_v8b[k, 0]
    b_em = beta_em_v8b[k, 1]
    p_k = p_em_v8b[k]
    sigma_k = np.sqrt(sigma2_em_v8b[k])
    print(f"  {k + 1:^9} | {a_em:^13.3f} | {b_em:^10.3f} | {p_k:^12.3f} | {sigma_k:^6.3f}")

print("\n  True values (sorted by y at median x):")
for k in range(K):
    a_true = a_true_v8b_sorted[k]
    b_true = b_true_v8b_sorted[k]
    p_true = p_true_v8b_sorted[k]
    sigma_true = sigma_true_v8b_sorted[k]
    print(
        f"  {k + 1:^9} | {a_true:^13.3f} | {b_true:^10.3f} | {p_true:^12.3f} | {sigma_true:^6.3f}"
    )

# =============================================================================
# STEP 3.5: Error Analysis
# =============================================================================
print("\n" + "=" * 80)
print("ERROR ANALYSIS: EM vs True Parameters")
print("=" * 80)

# v8a errors
a_em_v8a = beta_em_v8a[:, 0]
b_em_v8a = beta_em_v8a[:, 1]

mae_a_v8a = np.mean(np.abs(a_em_v8a - a_true_v8a_sorted))
mae_b_v8a = np.mean(np.abs(b_em_v8a - b_true_v8a_sorted))
mae_p_v8a = np.mean(np.abs(p_em_v8a - p_true_v8a_sorted))
mae_sigma_v8a = np.mean(np.abs(np.sqrt(sigma2_em_v8a) - sigma_true_v8a_sorted))

rmse_a_v8a = np.sqrt(np.mean((a_em_v8a - a_true_v8a_sorted) ** 2))
rmse_b_v8a = np.sqrt(np.mean((b_em_v8a - b_true_v8a_sorted) ** 2))

max_err_a_v8a = np.max(np.abs(a_em_v8a - a_true_v8a_sorted))
max_err_b_v8a = np.max(np.abs(b_em_v8a - b_true_v8a_sorted))

print("\nv8a Errors (EM - True):")
print("  " + "-" * 70)
print("  Parameter      |    MAE    |    RMSE   |  Max Error")
print("  " + "-" * 70)
print(f"  Intercept (a)  | {mae_a_v8a:9.4f} | {rmse_a_v8a:9.4f} | {max_err_a_v8a:10.4f}")
print(f"  Slope (b)      | {mae_b_v8a:9.4f} | {rmse_b_v8a:9.4f} | {max_err_b_v8a:10.4f}")
print(f"  Mix prop (p)   | {mae_p_v8a:9.4f} | {'':>9} | {'':>10}")
print(f"  Sigma          | {mae_sigma_v8a:9.4f} | {'':>9} | {'':>10}")

print("\n  Per-component errors:")
print("  Comp |  Δa      |  Δb      |  Δp      |  Δσ")
print("  " + "-" * 50)
for k in range(K):
    err_a = a_em_v8a[k] - a_true_v8a_sorted[k]
    err_b = b_em_v8a[k] - b_true_v8a_sorted[k]
    err_p = p_em_v8a[k] - p_true_v8a_sorted[k]
    err_sigma = np.sqrt(sigma2_em_v8a[k]) - sigma_true_v8a_sorted[k]
    print(f"  {k + 1:^4} | {err_a:+8.4f} | {err_b:+8.4f} | {err_p:+8.4f} | {err_sigma:+8.4f}")

# v8b errors
a_em_v8b = beta_em_v8b[:, 0]
b_em_v8b = beta_em_v8b[:, 1]

mae_a_v8b = np.mean(np.abs(a_em_v8b - a_true_v8b_sorted))
mae_b_v8b = np.mean(np.abs(b_em_v8b - b_true_v8b_sorted))
mae_p_v8b = np.mean(np.abs(p_em_v8b - p_true_v8b_sorted))
mae_sigma_v8b = np.mean(np.abs(np.sqrt(sigma2_em_v8b) - sigma_true_v8b_sorted))

rmse_a_v8b = np.sqrt(np.mean((a_em_v8b - a_true_v8b_sorted) ** 2))
rmse_b_v8b = np.sqrt(np.mean((b_em_v8b - b_true_v8b_sorted) ** 2))

max_err_a_v8b = np.max(np.abs(a_em_v8b - a_true_v8b_sorted))
max_err_b_v8b = np.max(np.abs(b_em_v8b - b_true_v8b_sorted))

print("\nv8b Errors (EM - True):")
print("  " + "-" * 70)
print("  Parameter      |    MAE    |    RMSE   |  Max Error")
print("  " + "-" * 70)
print(f"  Intercept (a)  | {mae_a_v8b:9.4f} | {rmse_a_v8b:9.4f} | {max_err_a_v8b:10.4f}")
print(f"  Slope (b)      | {mae_b_v8b:9.4f} | {rmse_b_v8b:9.4f} | {max_err_b_v8b:10.4f}")
print(f"  Mix prop (p)   | {mae_p_v8b:9.4f} | {'':>9} | {'':>10}")
print(f"  Sigma          | {mae_sigma_v8b:9.4f} | {'':>9} | {'':>10}")

print("\n  Per-component errors:")
print("  Comp |  Δa      |  Δb      |  Δp      |  Δσ")
print("  " + "-" * 50)
for k in range(K):
    err_a = a_em_v8b[k] - a_true_v8b_sorted[k]
    err_b = b_em_v8b[k] - b_true_v8b_sorted[k]
    err_p = p_em_v8b[k] - p_true_v8b_sorted[k]
    err_sigma = np.sqrt(sigma2_em_v8b[k]) - sigma_true_v8b_sorted[k]
    print(f"  {k + 1:^4} | {err_a:+8.4f} | {err_b:+8.4f} | {err_p:+8.4f} | {err_sigma:+8.4f}")

# Overall assessment
print("\n" + "=" * 80)
print("OVERALL EM QUALITY ASSESSMENT")
print("=" * 80)
avg_mae_a = (mae_a_v8a + mae_a_v8b) / 2
avg_mae_b = (mae_b_v8a + mae_b_v8b) / 2

print("\nAverage MAE across both datasets:")
print(f"  Intercepts: {avg_mae_a:.4f} mag")
print(f"  Slopes:     {avg_mae_b:.4f}")

if avg_mae_b < 0.05:
    quality = "Excellent"
elif avg_mae_b < 0.10:
    quality = "Good"
elif avg_mae_b < 0.20:
    quality = "Fair"
else:
    quality = "Poor"

print(f"\nEM fit quality: {quality}")
print(f"  (Based on slope MAE: {avg_mae_b:.4f})")

# =============================================================================
# STEP 4: Create side-by-side plots
# =============================================================================
print("\n" + "=" * 80)
print("STEP 4: CREATE SIDE-BY-SIDE PLOTS")
print("=" * 80)

# Try to import matplotlib for plotting; skip if unavailable
try:
    import matplotlib.pyplot as plt

    # Set style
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Color scheme
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # --- Plot v8a ---
    x_grid = np.linspace(1.3, 3.3, 100)

    # Plot true lines (dashed) - using sorted parameters
    for k in range(K):
        a = a_true_v8a_sorted[k]
        b = b_true_v8a_sorted[k]
        y_grid = a + b * x_grid
        ax1.plot(
            x_grid,
            y_grid,
            "--",
            color=colors[k],
            linewidth=1.5,
            alpha=0.5,
            label=f"True Line {k + 1}",
            zorder=1,
        )

    # Plot EM fitted lines (solid)
    for k in range(K):
        a_em = beta_em_v8a[k, 0]
        b_em = beta_em_v8a[k, 1]
        y_grid = a_em + b_em * x_grid
        ax1.plot(
            x_grid,
            y_grid,
            "-",
            color=colors[k],
            linewidth=2,
            label=f"EM Line {k + 1} (p={p_em_v8a[k]:.3f})",
            zorder=2,
        )

    # Plot data colored by EM responsibilities (most likely component)
    component_em_v8a = resp_em_v8a.argmax(axis=1)
    is_bg_v8a = v8a_data["is_background"] == 1

    for k in range(K):
        mask = (component_em_v8a == k) & (~is_bg_v8a)
        if mask.sum() > 0:
            ax1.errorbar(
                v8a_data.loc[mask, "log_period_obs"],
                v8a_data.loc[mask, "abs_magnitude_obs"],
                yerr=v8a_data.loc[mask, "sigma_y"],
                fmt="o",
                color=colors[k],
                alpha=0.3,
                markersize=3,
                elinewidth=0.5,
                capsize=0,
                zorder=0,
            )

    # Plot spurious points
    ax1.errorbar(
        v8a_data.loc[is_bg_v8a, "log_period_obs"],
        v8a_data.loc[is_bg_v8a, "abs_magnitude_obs"],
        yerr=v8a_data.loc[is_bg_v8a, "sigma_y"],
        fmt="x",
        color="black",
        alpha=0.5,
        markersize=4,
        elinewidth=0.5,
        capsize=0,
        label="Spurious",
        zorder=0,
    )

    ax1.set_xlabel("Log Period")
    ax1.set_ylabel("Apparent Magnitude")
    ax1.set_title(f"v8a EM Fit (LL={ll_v8a:.1f})")
    ax1.legend(loc="best", fontsize=7, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.invert_yaxis()

    # --- Plot v8b ---
    # Plot true lines (dashed) - using sorted parameters
    for k in range(K):
        a = a_true_v8b_sorted[k]
        b = b_true_v8b_sorted[k]
        y_grid = a + b * x_grid
        ax2.plot(
            x_grid,
            y_grid,
            "--",
            color=colors[k],
            linewidth=1.5,
            alpha=0.5,
            label=f"True Line {k + 1}",
            zorder=1,
        )

    # Plot EM fitted lines (solid)
    for k in range(K):
        a_em = beta_em_v8b[k, 0]
        b_em = beta_em_v8b[k, 1]
        y_grid = a_em + b_em * x_grid
        ax2.plot(
            x_grid,
            y_grid,
            "-",
            color=colors[k],
            linewidth=2,
            label=f"EM Line {k + 1} (p={p_em_v8b[k]:.3f})",
            zorder=2,
        )

    # Plot data colored by EM responsibilities (most likely component)
    component_em_v8b = resp_em_v8b.argmax(axis=1)
    is_bg_v8b = v8b_data["is_background"] == 1

    for k in range(K):
        mask = (component_em_v8b == k) & (~is_bg_v8b)
        if mask.sum() > 0:
            ax2.errorbar(
                v8b_data.loc[mask, "log_period_obs"],
                v8b_data.loc[mask, "abs_magnitude_obs"],
                yerr=v8b_data.loc[mask, "sigma_y"],
                fmt="o",
                color=colors[k],
                alpha=0.3,
                markersize=3,
                elinewidth=0.5,
                capsize=0,
                zorder=0,
            )

    # Plot spurious points
    ax2.errorbar(
        v8b_data.loc[is_bg_v8b, "log_period_obs"],
        v8b_data.loc[is_bg_v8b, "abs_magnitude_obs"],
        yerr=v8b_data.loc[is_bg_v8b, "sigma_y"],
        fmt="x",
        color="black",
        alpha=0.5,
        markersize=4,
        elinewidth=0.5,
        capsize=0,
        label="Spurious",
        zorder=0,
    )

    ax2.set_xlabel("Log Period")
    ax2.set_ylabel("Apparent Magnitude")
    ax2.set_title(f"v8b EM Fit (LL={ll_v8b:.1f})")
    ax2.legend(loc="best", fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3)
    ax2.invert_yaxis()

    plt.tight_layout()

    # Save
    output_path = Path("experiments/v8_em_fits_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n✓ Plot saved to {output_path}")

    output_path_pdf = Path("experiments/v8_em_fits_comparison.pdf")
    plt.savefig(output_path_pdf, bbox_inches="tight")
    print(f"✓ Plot saved to {output_path_pdf}")

except Exception as e:
    print("Matplotlib unavailable or plotting failed; skipping plot generation.")
    print(f"Reason: {e}")

print("\n" + "=" * 80)
print("COMPLETE")
print("=" * 80)
