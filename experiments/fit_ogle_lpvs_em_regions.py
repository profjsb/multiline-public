#!/usr/bin/env python
"""Fit OGLE LMC and SMC LPV data using EM with region-based initialization.

This script fits mixture models to OGLE long period variable (LPV) data using:
1. Hand-drawn bounding box regions for intelligent initialization
2. Bounding box constraints: responsibilities zeroed outside polygons
3. Stratified sampling: downsample top N regions, keep all from small regions
4. Lane avoidance: prevent components from wandering into other regions

Workflow:
    1. Draw regions: python experiments/interactive_region_drawer.py
    2. Adjust for SMC: python experiments/interactive_region_adjuster_smc.py
    3. Fit EM: python experiments/fit_ogle_lpvs_em_regions.py

Usage:
    # Default: both datasets, downsample top 2 regions at 30%, 1 EM iter
    python fit_ogle_lpvs_em_regions.py

    # Custom: fit LMC only with 50% sampling, 10 iterations
    python fit_ogle_lpvs_em_regions.py --dataset lmc --majority-pct 50 --maxiter 10

    # Fast testing with minimal sampling
    python fit_ogle_lpvs_em_regions.py --majority-pct 20 --maxiter 5

Arguments:
    --dataset {lmc|smc|both}
        Which dataset(s) to fit (default: both)
    --majority-pct FLOAT
        Percentage to keep from top N largest regions (default: 30.0)
        Top N = floor(K/2) where K is number of regions
    --maxiter INT
        Maximum EM iterations (default: 1)
        1 = essentially use region-based OLS
        10-20 = allow refinement while preventing drift
        100+ = full EM convergence

Outputs:
    results/em_ogle_{lmc|smc}_regions.nc     - NetCDF EM results
    experiments/ogle_lpvs_em_fits_regions.png - Side-by-side visualization
    experiments/ogle_lmc_only_em_fit_regions.png - LMC individual plot

Features:
    - Bounding box enforcement: points outside polygon get zero responsibility
    - Smart sampling: keep 100% of small regions, downsample large ones
    - Constrained line drawing: lines only shown within region ±10%
    - Unassigned points shown in grey for clarity
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path as MplPath

from multiline.em_with_lane import run_em_with_errors
from multiline.io_utils import save_em_results


# =============================================================================
# Refactored EM fitting function
# =============================================================================
def fit_dataset_with_regions(
    dataset_name,
    x_obs,
    y_obs,
    sigma_x,
    sigma_y,
    regions,
    maxiter=1,
    output_path=None,
):
    """Fit EM model to dataset with region-based initialization and constraints.

    Parameters
    ----------
    dataset_name : str
        Name of dataset ("lmc" or "smc") for logging
    x_obs, y_obs : ndarray
        Observed data arrays
    sigma_x, sigma_y : ndarray
        Observation error arrays
    regions : list of dict
        Region definitions with 'points', 'x_min', 'x_max', etc.
    maxiter : int
        Maximum EM iterations
    output_path : Path or str
        Where to save NetCDF results

    Returns
    -------
    dict
        EM results with keys: beta, sigma2, p, resp, etc.
    """
    K = len(regions)
    n = len(x_obs)

    print(f"\n{'=' * 80}")
    print(f"EM FIT FOR {dataset_name.upper()} (REGION-BASED INITIALIZATION)")
    print("=" * 80)

    # Initialize from regions
    init_params = initialize_from_regions(x_obs, y_obs, sigma_x, sigma_y, regions, nu=5.0)

    # Create bounding box and gate functions
    bbox_fns = create_bounding_box_functions(regions)
    lane_gates = create_lane_gate_functions(regions)

    print("\nRunning EM with region-based initialization and bounding box constraints...")
    print("  Lane penalty (gamma): 1000.0")
    print("  Lane regularization (lambda): 100.0")
    print(f"  Max iterations: {maxiter}")
    print("  Bounding box: responsibilities zeroed outside polygon regions")

    # Run EM
    em_result = run_em_with_errors(
        y_obs=y_obs,
        x_obs=x_obs,
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        K=K,
        nu=5.0,
        maxiter=maxiter,
        seed=42,
        assignment_mode="soft",
        lane_mode="mf",
        lane_gamma=1000.0,
        lane_lambda=100.0,
        lane_adjacent_only=False,
        gate_fn=lane_gates,
        init_method="manual",
        init_params=init_params,
    )

    # Post-process: zero responsibilities outside bounding boxes
    print("\nApplying bounding box constraints to responsibilities...")
    resp = em_result["resp"].copy()
    for k in range(K):
        inside_k = bbox_fns[k](x_obs, y_obs)
        resp[~inside_k, k] = 0.0

    # Renormalize
    resp = resp / (resp.sum(axis=1, keepdims=True) + 1e-12)
    em_result["resp"] = resp
    em_result["Q"] = resp
    em_result["hard_labels"] = np.argmax(resp, axis=1)

    n_zeroed = (resp.sum(axis=1) < 0.01).sum()
    print(f"  Points with all-zero responsibilities: {n_zeroed} / {n}")

    # Refit beta parameters using constrained responsibilities
    print("\nRefitting beta parameters with constrained responsibilities...")
    for k in range(K):
        weights_k = resp[:, k]
        mask_k = weights_k > 1e-6

        if mask_k.sum() > 2:
            X_k = x_obs[mask_k]
            y_k = y_obs[mask_k]
            w_k = weights_k[mask_k]

            # Weighted OLS: beta = (X^T W X)^{-1} X^T W y
            W = np.diag(w_k)
            X_design = np.column_stack([np.ones_like(X_k), X_k])
            beta_k = np.linalg.solve(X_design.T @ W @ X_design, X_design.T @ W @ y_k)

            old_beta = em_result["beta"][k].copy()
            em_result["beta"][k, 0] = beta_k[0]  # intercept
            em_result["beta"][k, 1] = beta_k[1]  # slope

            print(
                f"  Component {k + 1}: slope {old_beta[1]:.3f} -> {beta_k[1]:.3f}, "
                f"intercept {old_beta[0]:.3f} -> {beta_k[0]:.3f}"
            )

    print(f"\nEM {dataset_name.upper()} completed")
    print(f"  Converged: {em_result.get('converged', 'unknown')}")
    print(f"  Iterations: {em_result.get('n_iter', 'unknown')}")

    # Save results
    if output_path:
        save_em_results(
            em_result,
            output_path,
            data_info={
                "filename": f"ogle_{dataset_name}_lpvs.parquet",
                "n_obs": n,
                "K": K,
                "data_source": f"OGLE-IV {dataset_name.upper()} LPVs",
                "initialization": "region_based_with_lane_avoidance",
            },
            metadata={
                "purpose": f"{dataset_name}_lpv_fit_regions",
                "nu": "5.0",
                "lane_gamma": "1000.0",
                "lane_lambda": "100.0",
                "gate_type": "hard_rectangular",
                "maxiter": str(maxiter),
            },
        )
        print(f"EM {dataset_name.upper()} results saved to {output_path}")

    return em_result


# Parse command-line arguments
parser = argparse.ArgumentParser(
    description="Fit OGLE LMC and/or SMC LPV data using EM with region-based initialization"
)
parser.add_argument(
    "--dataset",
    choices=["lmc", "smc", "both"],
    default="both",
    help="Which dataset(s) to fit (default: both)",
)
parser.add_argument(
    "--majority-pct",
    type=float,
    default=30.0,
    help="Percentage of data to keep from majority regions (default: 30.0)",
)
parser.add_argument(
    "--maxiter",
    type=int,
    default=1,
    help="Maximum EM iterations (default: 1)",
)
args = parser.parse_args()

print("=" * 80)
print("FIT OGLE LMC AND SMC LPV DATA WITH EM (REGION-BASED INITIALIZATION)")
print("Using hand-drawn regions with strong lane avoidance")
print(f"Dataset: {args.dataset.upper()}")
print(f"Majority region sampling: {args.majority_pct}%")
print(f"Max EM iterations: {args.maxiter}")
print("=" * 80)

# =============================================================================
# Load region definitions
# =============================================================================
print("\nLoading region definitions...")

with open("experiments/em_initial_regions_lmc.json") as f:
    lmc_regions_data = json.load(f)

with open("experiments/em_initial_regions_smc.json") as f:
    smc_regions_data = json.load(f)

lmc_regions = lmc_regions_data["regions"]
smc_regions = smc_regions_data["regions"]

print(f"LMC: Loaded {len(lmc_regions)} regions")
print(f"SMC: Loaded {len(smc_regions)} regions")

# =============================================================================
# Helper functions for region-based initialization
# =============================================================================


def point_in_polygon(x, y, polygon_points):
    """Check if point (x, y) is inside polygon."""
    path = MplPath(polygon_points)
    return path.contains_point((x, y))


def initialize_from_regions(x_obs, y_obs, sigma_x, sigma_y, regions, nu=5.0):
    """
    Initialize EM parameters using region-based assignments.

    Each component is initialized using only data within its region.

    Parameters
    ----------
    x_obs, y_obs : arrays
        Observed data
    sigma_x, sigma_y : arrays
        Observation errors
    regions : list of dicts
        Region definitions with 'points' key
    nu : float
        Degrees of freedom for Student-t

    Returns
    -------
    dict with keys: 'beta', 'sigma2', 'p', 'u', 'I'
    """
    n = len(x_obs)
    K = len(regions)

    # Assign each point to a region (or no region)
    region_assignments = np.full(n, -1)  # -1 means not in any region

    for i in range(n):
        for k, region in enumerate(regions):
            polygon_points = np.array(region["points"])
            if point_in_polygon(x_obs[i], y_obs[i], polygon_points):
                region_assignments[i] = k
                break  # Assign to first matching region

    print("\nRegion assignments:")
    for k in range(K):
        n_k = (region_assignments == k).sum()
        pct = 100 * n_k / n
        print(f"  Region {k + 1}: {n_k:5d} points ({pct:5.1f}%)")

    n_unassigned = (region_assignments == -1).sum()
    print(f"  Unassigned: {n_unassigned:5d} points ({100 * n_unassigned / n:5.1f}%)")

    # Initialize parameters for each component
    beta = np.zeros((K, 2))
    sigma2 = np.zeros(K)
    p = np.zeros(K)

    for k in range(K):
        mask = region_assignments == k
        n_k = mask.sum()

        if n_k > 2:
            # Fit line to points in this region
            X_k = x_obs[mask]
            y_k = y_obs[mask]

            # Simple OLS fit
            slope, intercept = np.polyfit(X_k, y_k, 1)
            beta[k, 0] = intercept
            beta[k, 1] = slope

            # Estimate variance
            y_pred = intercept + slope * X_k
            residuals = y_k - y_pred
            sigma2[k] = np.var(residuals)

            # Mixing proportion based on region size
            p[k] = n_k / n
        else:
            # Use region info if not enough points
            region = regions[k]
            beta[k, 0] = region["intercept_estimate"]
            beta[k, 1] = region["slope_estimate"]
            sigma2[k] = 0.1  # Default variance
            p[k] = 1.0 / K  # Uniform prior

    # Normalize mixing proportions
    p = p / p.sum()

    # Clip sigma2 to reasonable range
    sigma2 = np.clip(sigma2, 0.01, 1.0)

    # Initialize I (indicator matrix) based on region assignments
    I = np.zeros((n, K))
    for i in range(n):
        if region_assignments[i] >= 0:
            I[i, region_assignments[i]] = 1
        else:
            # Assign unassigned points to nearest component
            y_pred = beta[:, 0] + beta[:, 1] * x_obs[i]
            dists = np.abs(y_obs[i] - y_pred)
            closest_k = np.argmin(dists)
            I[i, closest_k] = 1

    # Initialize u (scale parameters for Student-t)
    u = np.ones(n)

    init_params = {"beta": beta, "sigma2": sigma2, "p": p, "u": u, "I": I}

    print("\nInitialized parameters:")
    print("  Component | Intercept | Slope  | Mix Prop | Sigma")
    print("  " + "-" * 60)
    for k in range(K):
        print(
            f"  {k + 1:^9} | {beta[k, 0]:^9.3f} | {beta[k, 1]:^6.3f} | {p[k]:^8.3f} | {np.sqrt(sigma2[k]):^6.3f}"
        )

    return init_params


def create_bounding_box_functions(regions):
    """
    Create bounding box check functions for each component.

    Returns functions that check if (x, y) is inside the component's bounding box.
    This will be used to ZERO responsibilities outside the box.

    Returns
    -------
    list of callables
        Functions that take (x_arr, y_arr) and return boolean mask
    """
    K = len(regions)
    bbox_fns = []

    for k in range(K):
        region = regions[k]
        polygon_points = np.array(region["points"])

        # Create function that checks if points are inside polygon
        def make_bbox_fn(poly_pts):
            def bbox_fn(x_arr, y_arr):
                # Check each point
                n = len(x_arr)
                inside = np.zeros(n, dtype=bool)
                path = MplPath(poly_pts)
                for i in range(n):
                    inside[i] = path.contains_point((x_arr[i], y_arr[i]))
                return inside

            return bbox_fn

        bbox_fns.append(make_bbox_fn(polygon_points))

    return bbox_fns


def create_lane_gate_functions(regions):
    """
    Create gating functions to enforce lane structure.

    Each component k gets a gate function g_k(x) that returns 1 if x is in the
    component's x-range and 0 otherwise (or smoothly transitions).

    Returns
    -------
    list of callables
        Gate functions, one per component
    """
    K = len(regions)
    gate_fns = []

    for k in range(K):
        region = regions[k]
        x_min = region["x_min"]
        x_max = region["x_max"]

        # Create an extremely hard gate function - essentially a step function
        def make_gate(xmin, xmax):
            def gate(x):
                # Hard rectangular window: 1 inside region, ~0 outside
                # Use np.where for true hard cutoff
                result = np.where((x >= xmin) & (x <= xmax), 1.0, 1e-12)
                return result

            return gate

        gate_fns.append(make_gate(x_min, x_max))

    return gate_fns


def stratified_sample_by_regions(df, regions, n_downsample=None, majority_pct=30.0, seed=42):
    """
    Stratified sampling: keep ALL points from smallest regions, downsample the top N largest regions.

    Parameters
    ----------
    df : DataFrame
        Must have 'log_period' and 'W_JK' columns
    regions : list of dicts
        Region definitions with 'points' key
    n_downsample : int, optional
        Number of largest regions to downsample (default: floor(K/2))
    majority_pct : float
        Percentage of data to keep from downsampled regions (default 30%)
    seed : int
        Random seed

    Returns
    -------
    DataFrame
        Stratified sample
    """
    rng = np.random.default_rng(seed)
    n_total = len(df)
    K = len(regions)

    # Default: downsample top floor(K/2) regions
    if n_downsample is None:
        n_downsample = K // 2

    # Assign each point to a region
    region_assignments = np.full(n_total, -1)  # -1 means not in any region

    for i in range(n_total):
        x = df.iloc[i]["log_period"]
        y = df.iloc[i]["W_JK"]
        for k, region in enumerate(regions):
            polygon_points = np.array(region["points"])
            if point_in_polygon(x, y, polygon_points):
                region_assignments[i] = k
                break

    # Count points per region
    region_counts = []
    print("\nFull dataset region counts:")
    for k in range(K):
        n_k = (region_assignments == k).sum()
        pct = 100 * n_k / n_total
        region_counts.append((k, n_k, pct))
        print(f"  Region {k + 1}: {n_k:6d} points ({pct:5.1f}%)")

    n_unassigned = (region_assignments == -1).sum()
    pct_unassigned = 100 * n_unassigned / n_total
    print(f"  Unassigned: {n_unassigned:6d} points ({pct_unassigned:5.1f}%)")

    # Sort regions by count (descending) to identify top N
    region_counts_sorted = sorted(region_counts, key=lambda x: x[1], reverse=True)
    regions_to_downsample = {k for k, _, _ in region_counts_sorted[:n_downsample]}

    # Also consider unassigned for downsampling (include in top N+1 check)
    all_counts = region_counts + [(-1, n_unassigned, pct_unassigned)]
    all_counts_sorted = sorted(all_counts, key=lambda x: x[1], reverse=True)
    downsample_unassigned = -1 in [k for k, _, _ in all_counts_sorted[: n_downsample + 1]]

    # Stratified sampling
    print(f"\nStratified sampling (downsample top {n_downsample} regions at {majority_pct}%):")
    sampled_indices = []

    for k, n_k, _pct_k in region_counts:
        mask = region_assignments == k
        indices_k = np.where(mask)[0]

        if k in regions_to_downsample:
            # Downsample this region
            n_sample = max(1, int(n_k * majority_pct / 100.0))
            sampled_k = rng.choice(indices_k, size=n_sample, replace=False)
            sampled_indices.extend(sampled_k)
            print(
                f"  Region {k + 1}: DOWNSAMPLE - sampling {n_k} -> {n_sample} points ({majority_pct}%)"
            )
        else:
            # Keep all points from this region
            sampled_indices.extend(indices_k)
            print(f"  Region {k + 1}: KEEP ALL - keeping all {n_k} points (100%)")

    # For unassigned points
    unassigned_indices = np.where(region_assignments == -1)[0]
    if downsample_unassigned:
        n_sample = max(1, int(n_unassigned * majority_pct / 100.0))
        sampled_unassigned = rng.choice(unassigned_indices, size=n_sample, replace=False)
        sampled_indices.extend(sampled_unassigned)
        print(
            f"  Unassigned: DOWNSAMPLE - sampling {n_unassigned} -> {n_sample} points ({majority_pct}%)"
        )
    else:
        sampled_indices.extend(unassigned_indices)
        print(f"  Unassigned: KEEP ALL - keeping all {n_unassigned} points (100%)")

    # Return sampled dataframe
    return df.iloc[sampled_indices].copy()


# =============================================================================
# Load LMC data
# =============================================================================
if args.dataset in ["lmc", "both"]:
    print("\n" + "=" * 80)
    print("LOADING LMC DATA")
    print("=" * 80)

    lmc_data = pd.read_parquet("data/ogle_cepheids/ogle_lmc_lpvs.parquet")

    # Filter for valid period and Wesenheit measurements
    lmc_valid = lmc_data[
        (lmc_data["Per1"].notna()) & (lmc_data["W_JK"].notna()) & (lmc_data["e_W_JK"].notna())
    ].copy()

    # Convert period to log10(period) for better linear fit
    lmc_valid["log_period"] = np.log10(lmc_valid["Per1"])

    print(f"LMC full dataset: n={len(lmc_valid)}")

    # Stratified sampling: downsample top regions by percentage
    lmc_valid = stratified_sample_by_regions(
        lmc_valid, lmc_regions, n_downsample=None, majority_pct=args.majority_pct, seed=42
    )

    # Extract arrays
    x_obs_lmc = lmc_valid["log_period"].values
    y_obs_lmc = lmc_valid["W_JK"].values
    sigma_y_lmc = lmc_valid["e_W_JK"].values
    sigma_x_lmc = np.full_like(x_obs_lmc, 1e-6)

    n_lmc = len(x_obs_lmc)
    K = len(lmc_regions)

    print(f"\nLMC stratified sample: n={n_lmc}, K={K}")
    print(f"  Period range: {lmc_valid['Per1'].min():.1f} - {lmc_valid['Per1'].max():.1f} days")
    print(f"  Log period range: {x_obs_lmc.min():.3f} - {x_obs_lmc.max():.3f}")
    print(f"  W_JK range: {y_obs_lmc.min():.2f} - {y_obs_lmc.max():.2f}")

# =============================================================================
# Load SMC data
# =============================================================================
if args.dataset in ["smc", "both"]:
    print("\n" + "=" * 80)
    print("LOADING SMC DATA")
    print("=" * 80)

    smc_data = pd.read_parquet("data/ogle_cepheids/ogle_smc_lpvs.parquet")

    smc_valid = smc_data[
        (smc_data["Per1"].notna()) & (smc_data["W_JK"].notna()) & (smc_data["e_W_JK"].notna())
    ].copy()

    # Convert period to log10(period)
    smc_valid["log_period"] = np.log10(smc_valid["Per1"])

    print(f"SMC full dataset: n={len(smc_valid)}")

    # Stratified sampling: downsample top regions by percentage
    smc_valid = stratified_sample_by_regions(
        smc_valid, smc_regions, n_downsample=None, majority_pct=args.majority_pct, seed=42
    )

    x_obs_smc = smc_valid["log_period"].values
    y_obs_smc = smc_valid["W_JK"].values
    sigma_y_smc = smc_valid["e_W_JK"].values
    sigma_x_smc = np.full_like(x_obs_smc, 1e-6)

    n_smc = len(x_obs_smc)
    K = len(smc_regions)

    print(f"\nSMC stratified sample: n={n_smc}, K={K}")
    print(f"  Period range: {smc_valid['Per1'].min():.1f} - {smc_valid['Per1'].max():.1f} days")
    print(f"  Log period range: {x_obs_smc.min():.3f} - {x_obs_smc.max():.3f}")
    print(f"  W_JK range: {y_obs_smc.min():.2f} - {y_obs_smc.max():.2f}")

# =============================================================================
# STEP 1: Run EM on LMC with region-based initialization
# =============================================================================
if args.dataset in ["lmc", "both"]:
    em_filepath_lmc = Path("results/em_ogle_lmc_regions.nc")
    em_result_lmc = fit_dataset_with_regions(
        dataset_name="lmc",
        x_obs=x_obs_lmc,
        y_obs=y_obs_lmc,
        sigma_x=sigma_x_lmc,
        sigma_y=sigma_y_lmc,
        regions=lmc_regions,
        maxiter=args.maxiter,
        output_path=em_filepath_lmc,
    )

# =============================================================================
# Create LMC-only plot and exit
# =============================================================================
print("\n" + "=" * 80)
print("CREATING LMC PLOT")
print("=" * 80)

fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# Plot all data points
ax.scatter(lmc_valid["Per1"], lmc_valid["W_JK"], s=0.5, c="gray", alpha=0.3, rasterized=True)

# Plot fitted lines (only 10% outside bounding box x-range)
beta_lmc = em_result_lmc["beta"]
p_lmc = em_result_lmc["p"]

for k in range(K):
    # Get bounding box x-range for this component
    region = lmc_regions[k]
    x_min_box = region["x_min"]
    x_max_box = region["x_max"]

    # Extend by 10%
    x_range = x_max_box - x_min_box
    x_min_plot = x_min_box - 0.1 * x_range
    x_max_plot = x_max_box + 0.1 * x_range

    # Create x values for this line only
    log_x_plot_k = np.linspace(x_min_plot, x_max_plot, 100)
    x_plot_k = 10**log_x_plot_k

    y_plot = beta_lmc[k, 0] + beta_lmc[k, 1] * log_x_plot_k
    ax.plot(x_plot_k, y_plot, linewidth=2, label=f"Line {k + 1} (p={p_lmc[k]:.3f})")

# Plot region boundaries
for _k, region in enumerate(lmc_regions):
    points = np.array(region["points"])
    # Convert log(period) back to period for plotting
    points_plot = points.copy()
    points_plot[:, 0] = 10 ** points_plot[:, 0]
    points_closed = np.vstack([points_plot, points_plot[0]])
    ax.fill(points_closed[:, 0], points_closed[:, 1], alpha=0.1, edgecolor="black", linewidth=0.5)

ax.set_xscale("log")
ax.set_xlabel("Period (days)", fontsize=14)
ax.set_ylabel("W_JK (Wesenheit Index)", fontsize=14)
ax.set_title(f"LMC LPVs - Region-Based EM Fit (n={n_lmc:,}, K={K})", fontsize=16)
ax.legend(fontsize=10, loc="upper right")
ax.invert_yaxis()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("experiments/ogle_lmc_only_em_fit_regions.png", dpi=300, bbox_inches="tight")
plt.savefig("experiments/ogle_lmc_only_em_fit_regions.pdf", bbox_inches="tight")
print("✓ LMC plot saved to experiments/ogle_lmc_only_em_fit_regions.png/pdf")

# Print results
print("\n" + "=" * 80)
print("LMC EM RESULTS")
print("=" * 80)
print("\n  Component | Intercept (a) | Slope (b)  | Mix Prop (p) | Sigma")
print("  " + "-" * 65)
for k in range(K):
    print(
        f"      {k + 1}     | {beta_lmc[k, 0]:^13.3f} | {beta_lmc[k, 1]:^10.3f} | {p_lmc[k]:^12.3f} | {np.sqrt(em_result_lmc['sigma2'][k]):^6.3f}"
    )

print("\n" + "=" * 80)
print("CONTINUING TO SMC FIT...")
print("=" * 80)

# =============================================================================
# STEP 2: Run EM on SMC with region-based initialization
# =============================================================================
if args.dataset in ["smc", "both"]:
    em_filepath_smc = Path("results/em_ogle_smc_regions.nc")
    fit_dataset_with_regions(
        dataset_name="smc",
        x_obs=x_obs_smc,
        y_obs=y_obs_smc,
        sigma_x=sigma_x_smc,
        sigma_y=sigma_y_smc,
        regions=smc_regions,
        maxiter=args.maxiter,
        output_path=em_filepath_smc,
    )

# =============================================================================
# STEP 3: Print results
# =============================================================================
print("\n" + "=" * 80)
print("STEP 3: PRINT EM FIT RESULTS")
print("=" * 80)

# Load LMC EM results
ds_em_lmc = xr.open_dataset(em_filepath_lmc)
beta_em_lmc = ds_em_lmc["beta"].values
sigma2_em_lmc = ds_em_lmc["sigma2"].values
p_em_lmc = ds_em_lmc["p"].values
resp_em_lmc = ds_em_lmc["resp"].values

# Sort by y at median x
x_median_lmc = np.median(x_obs_lmc)
y_at_median_em_lmc = beta_em_lmc[:, 0] + beta_em_lmc[:, 1] * x_median_lmc
sort_idx_em_lmc = np.argsort(y_at_median_em_lmc)

beta_em_lmc = beta_em_lmc[sort_idx_em_lmc]
sigma2_em_lmc = sigma2_em_lmc[sort_idx_em_lmc]
p_em_lmc = p_em_lmc[sort_idx_em_lmc]
resp_em_lmc = resp_em_lmc[:, sort_idx_em_lmc]

print("\nLMC EM Results (with lane avoidance):")
print("\n  Component | Intercept (a) | Slope (b)  | Mix Prop (p) | Sigma")
print("  " + "-" * 65)
for k in range(K):
    a_em = beta_em_lmc[k, 0]
    b_em = beta_em_lmc[k, 1]
    p_k = p_em_lmc[k]
    sigma_k = np.sqrt(sigma2_em_lmc[k])
    print(f"  {k + 1:^9} | {a_em:^13.3f} | {b_em:^10.3f} | {p_k:^12.3f} | {sigma_k:^6.3f}")

if args.dataset in ["smc", "both"]:
    # Load SMC EM results
    ds_em_smc = xr.open_dataset(em_filepath_smc)
    beta_em_smc = ds_em_smc["beta"].values
    sigma2_em_smc = ds_em_smc["sigma2"].values
    p_em_smc = ds_em_smc["p"].values
    resp_em_smc = ds_em_smc["resp"].values

    x_median_smc = np.median(x_obs_smc)
    y_at_median_em_smc = beta_em_smc[:, 0] + beta_em_smc[:, 1] * x_median_smc
    sort_idx_em_smc = np.argsort(y_at_median_em_smc)

    beta_em_smc = beta_em_smc[sort_idx_em_smc]
    sigma2_em_smc = sigma2_em_smc[sort_idx_em_smc]
    p_em_smc = p_em_smc[sort_idx_em_smc]
    resp_em_smc = resp_em_smc[:, sort_idx_em_smc]

    print("\nSMC EM Results (with lane avoidance):")
    print("\n  Component | Intercept (a) | Slope (b)  | Mix Prop (p) | Sigma")
    print("  " + "-" * 65)
    for k in range(K):
        a_em = beta_em_smc[k, 0]
        b_em = beta_em_smc[k, 1]
        p_k = p_em_smc[k]
        sigma_k = np.sqrt(sigma2_em_smc[k])
        print(f"  {k + 1:^9} | {a_em:^13.3f} | {b_em:^10.3f} | {p_k:^12.3f} | {sigma_k:^6.3f}")

# =============================================================================
# STEP 4: Create side-by-side plots with regions
# =============================================================================
if args.dataset == "both":
    print("\n" + "=" * 80)
    print("STEP 4: CREATE SIDE-BY-SIDE PLOTS")
    print("=" * 80)

    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon

        plt.rcParams.update(
            {
                "font.size": 10,
                "font.family": "sans-serif",
                "axes.labelsize": 11,
                "axes.titlesize": 12,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "legend.fontsize": 7,
                "figure.titlesize": 13,
                "lines.linewidth": 1.5,
            }
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

        # --- Plot LMC ---

        # Draw regions first (background) - convert from log-period to period
        for k, region in enumerate(lmc_regions):
            points = np.array(region["points"])
            # Convert from log_period to period for display
            points_display = points.copy()
            points_display[:, 0] = 10 ** points_display[:, 0]  # log_period -> period
            poly = Polygon(
                points_display,
                alpha=0.1,
                facecolor=colors[k],
                edgecolor=colors[k],
                linewidth=1,
                linestyle="--",
                zorder=0,
            )
            ax1.add_patch(poly)

        # Plot EM fitted lines (only 10% outside bounding box x-range)
        for k in range(K):
            a_em = beta_em_lmc[k, 0]
            b_em = beta_em_lmc[k, 1]

            # Get bounding box x-range for this component (need to find original k before sorting)
            # Since we sorted by y at median x, we need to map back
            # For simplicity, use the region at index k (assumes regions match sorted order)
            region = lmc_regions[k]
            x_min_box = region["x_min"]
            x_max_box = region["x_max"]

            # Extend by 10%
            x_range = x_max_box - x_min_box
            x_min_plot = x_min_box - 0.1 * x_range
            x_max_plot = x_max_box + 0.1 * x_range

            # Create x values for this line only
            x_grid_k = np.linspace(x_min_plot, x_max_plot, 100)
            y_grid = a_em + b_em * x_grid_k
            ax1.plot(
                10**x_grid_k,
                y_grid,
                "-",
                color=colors[k],
                linewidth=2,
                label=f"Line {k + 1} (p={p_em_lmc[k]:.3f})",
                zorder=2,
            )

        # Plot data
        component_em_lmc = resp_em_lmc.argmax(axis=1)
        n_plot = min(2500, n_lmc)
        plot_idx_lmc = np.random.choice(n_lmc, n_plot, replace=False)

        # Identify unassigned points (all responsibilities near zero)
        total_resp_lmc = resp_em_lmc.sum(axis=1)
        unassigned_lmc = total_resp_lmc < 0.01

        # Plot unassigned points in grey first
        unassigned_mask = unassigned_lmc[plot_idx_lmc]
        if unassigned_mask.sum() > 0:
            ax1.scatter(
                lmc_valid.iloc[plot_idx_lmc].loc[unassigned_mask, "Per1"],
                lmc_valid.iloc[plot_idx_lmc].loc[unassigned_mask, "W_JK"],
                c="lightgrey",
                s=2,
                alpha=0.5,
                zorder=1,
                label="Unassigned",
            )

        # Plot assigned points by component
        for k in range(K):
            mask = (component_em_lmc[plot_idx_lmc] == k) & ~unassigned_mask
            if mask.sum() > 0:
                ax1.scatter(
                    lmc_valid.iloc[plot_idx_lmc].loc[mask, "Per1"],
                    lmc_valid.iloc[plot_idx_lmc].loc[mask, "W_JK"],
                    c=colors[k],
                    s=2,
                    alpha=0.3,
                    zorder=1,
                )

        ax1.set_xlabel("Period (days)")
        ax1.set_ylabel("W_JK (Wesenheit Index)")
        ax1.set_title(f"LMC LPVs - Region-Based EM Fit (n={n_lmc:,}, K={K})")
        ax1.set_xscale("log")
        ax1.legend(loc="best", ncol=1)
        ax1.grid(True, alpha=0.3)
        ax1.invert_yaxis()

        # --- Plot SMC ---

        # Draw regions - convert from log-period to period
        for k, region in enumerate(smc_regions):
            points = np.array(region["points"])
            # Convert from log_period to period for display
            points_display = points.copy()
            points_display[:, 0] = 10 ** points_display[:, 0]  # log_period -> period
            poly = Polygon(
                points_display,
                alpha=0.1,
                facecolor=colors[k],
                edgecolor=colors[k],
                linewidth=1,
                linestyle="--",
                zorder=0,
            )
            ax2.add_patch(poly)

        # Plot EM fitted lines (only 10% outside bounding box x-range)
        for k in range(K):
            a_em = beta_em_smc[k, 0]
            b_em = beta_em_smc[k, 1]

            # Get bounding box x-range for this component
            region = smc_regions[k]
            x_min_box = region["x_min"]
            x_max_box = region["x_max"]

            # Extend by 10%
            x_range = x_max_box - x_min_box
            x_min_plot = x_min_box - 0.1 * x_range
            x_max_plot = x_max_box + 0.1 * x_range

            # Create x values for this line only
            x_grid_smc_k = np.linspace(x_min_plot, x_max_plot, 100)
            y_grid = a_em + b_em * x_grid_smc_k
            ax2.plot(
                10**x_grid_smc_k,
                y_grid,
                "-",
                color=colors[k],
                linewidth=2,
                label=f"Line {k + 1} (p={p_em_smc[k]:.3f})",
                zorder=2,
            )

        # Plot data
        component_em_smc = resp_em_smc.argmax(axis=1)
        n_plot_smc = min(2500, n_smc)
        plot_idx_smc = np.random.choice(n_smc, n_plot_smc, replace=False)

        # Identify unassigned points (all responsibilities near zero)
        total_resp_smc = resp_em_smc.sum(axis=1)
        unassigned_smc = total_resp_smc < 0.01

        # Plot unassigned points in grey first
        unassigned_mask_smc = unassigned_smc[plot_idx_smc]
        if unassigned_mask_smc.sum() > 0:
            ax2.scatter(
                smc_valid.iloc[plot_idx_smc].loc[unassigned_mask_smc, "Per1"],
                smc_valid.iloc[plot_idx_smc].loc[unassigned_mask_smc, "W_JK"],
                c="lightgrey",
                s=2,
                alpha=0.5,
                zorder=1,
                label="Unassigned",
            )

        # Plot assigned points by component
        for k in range(K):
            mask = (component_em_smc[plot_idx_smc] == k) & ~unassigned_mask_smc
            if mask.sum() > 0:
                ax2.scatter(
                    smc_valid.iloc[plot_idx_smc].loc[mask, "Per1"],
                    smc_valid.iloc[plot_idx_smc].loc[mask, "W_JK"],
                    c=colors[k],
                    s=2,
                    alpha=0.3,
                    zorder=1,
                )

        ax2.set_xlabel("Period (days)")
        ax2.set_ylabel("W_JK (Wesenheit Index)")
        ax2.set_title(f"SMC LPVs - Region-Based EM Fit (n={n_smc:,}, K={K})")
        ax2.set_xscale("log")
        ax2.legend(loc="best", ncol=1)
        ax2.grid(True, alpha=0.3)
        ax2.invert_yaxis()

        # Make both plots have the same x and y ranges
        x_min_both = min(ax1.get_xlim()[0], ax2.get_xlim()[0])
        x_max_both = max(ax1.get_xlim()[1], ax2.get_xlim()[1])
        y_min_both = min(ax1.get_ylim()[0], ax2.get_ylim()[0])
        y_max_both = max(ax1.get_ylim()[1], ax2.get_ylim()[1])

        ax1.set_xlim(x_min_both, x_max_both)
        ax1.set_ylim(y_min_both, y_max_both)
        ax2.set_xlim(x_min_both, x_max_both)
        ax2.set_ylim(y_min_both, y_max_both)

        fig.suptitle("Region-Based EM Fits for OGLE LMC/SMC LPVs", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])

        output_path = Path("experiments/ogle_lpvs_em_fits_regions.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"\n✓ Plot saved to {output_path}")

        output_path_pdf = Path("experiments/ogle_lpvs_em_fits_regions.pdf")
        plt.savefig(output_path_pdf, bbox_inches="tight")
        print(f"✓ Plot saved to {output_path_pdf}")

    except Exception as e:
        print("Plotting failed; skipping plot generation.")
        print(f"Reason: {e}")

print("\n" + "=" * 80)
print("COMPLETE")
print("=" * 80)
