#!/usr/bin/env python
"""Generate v8a and v8b datasets with realistic magnitude-dependent errors and 5% spurious.

v8a: Same intercepts as v7, 350 real datapoints, 5% spurious
v8b: Intercepts offset by +2.0 from v7, 250 real datapoints, 5% spurious

Both use the same slopes and noise characteristics as v7.
Observational errors scale with magnitude (brighter = smaller errors):
- Brightest sources (most negative mag): sigma_y ~ 0.01 mag (1%)
- Faintest sources (least negative mag): sigma_y ~ 0.25 mag (25%)
- sigma_x: 0.005 (constant, typical for period measurements)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd


def magnitude_dependent_error(y, y_min, y_max, sigma_min=0.01, sigma_max=0.25):
    """Compute error that scales with magnitude.

    Brighter sources (more negative y) have smaller errors.
    """
    # Normalize to [0, 1] where 0=brightest, 1=faintest
    y_norm = (y - y_min) / (y_max - y_min)
    # Linear interpolation
    sigma_base = sigma_min + (sigma_max - sigma_min) * y_norm
    # Add small random variation (±20%)
    sigma = sigma_base * np.random.uniform(0.8, 1.2, len(y))
    return sigma


def generate_dataset(intercepts, n_real, bg_frac, dataset_name, seed):
    """Generate a 4-line dataset with given parameters.

    Parameters
    ----------
    intercepts : array_like
        Intercept values for each line
    n_real : int
        Number of real (non-spurious) datapoints
    bg_frac : float
        Fraction of spurious/background points
    dataset_name : str
        Name for output files (e.g., 'v8a')
    seed : int
        Random seed for reproducibility
    """
    np.random.seed(seed)

    print("=" * 80)
    print(f"GENERATING {dataset_name.upper()} DATASET WITH REALISTIC ERRORS")
    print("=" * 80)

    # Parameters for 4 lines (slopes and mixing from v7)
    K = 4
    n_total = int(n_real / (1 - bg_frac))  # Total points including background

    # True parameters
    params = {
        "a": np.array(intercepts),  # Intercepts (variable)
        "b": np.array([-2.76, -2.95, -3.47, -1.18]),  # Slopes (from v7)
        "p": np.array([0.256, 0.385, 0.231, 0.128]),  # Mixing proportions (from v7)
        "sigma_intrinsic": np.array([0.061, 0.12, 0.079, 0.12]),  # Intrinsic scatter (from v7)
    }

    # Normalize mixing proportions (should sum to 1, but adjust for background)
    p_lines = params["p"] * (1 - bg_frac)
    p_lines = p_lines / p_lines.sum()  # Renormalize

    print("\nDataset parameters:")
    print(f"  Total observations: {n_total}")
    print(f"  Real observations: {n_real}")
    print(f"  Components (K): {K}")
    print(f"  Background fraction: {bg_frac:.1%}")
    print(f"  Expected background points: {int(n_total * bg_frac)}")

    print("\nTrue line parameters:")
    for k in range(K):
        print(
            f"  Line {k + 1}: a={params['a'][k]:6.2f}, b={params['b'][k]:6.2f}, "
            f"p={p_lines[k]:.3f}, σ_int={params['sigma_intrinsic'][k]:.4f}"
        )

    # Generate data
    x_true_all = []
    y_true_all = []
    component_all = []
    is_background_all = []

    # Calculate exact counts
    n_bg = int(n_total * bg_frac)
    n_lines = n_total - n_bg

    # Generate line data
    for k in range(K):
        n_k = int(n_lines * p_lines[k])

        # Generate x values (log period)
        x_true_k = np.random.uniform(1.3, 3.3, n_k)

        # Generate y values with intrinsic scatter
        y_true_k = (
            params["a"][k]
            + params["b"][k] * x_true_k
            + np.random.normal(0, params["sigma_intrinsic"][k], n_k)
        )

        x_true_all.append(x_true_k)
        y_true_all.append(y_true_k)
        component_all.extend([k] * n_k)
        is_background_all.extend([0] * n_k)

    # Adjust to ensure we hit exactly n_total
    n_lines_actual = sum(len(x) for x in x_true_all)
    n_bg_actual = n_total - n_lines_actual

    # Concatenate line data to determine y range
    y_lines_concat = np.concatenate(y_true_all)
    y_min_lines = y_lines_concat.min()
    y_max_lines = y_lines_concat.max()

    # Generate background/spurious data in same range as real data
    n_bg = n_bg_actual
    x_true_bg = np.random.uniform(1.3, 3.3, n_bg)
    # Background uniformly distributed in same y range as lines
    y_true_bg = np.random.uniform(y_min_lines, y_max_lines, n_bg)

    x_true_all.append(x_true_bg)
    y_true_all.append(y_true_bg)
    component_all.extend([K] * n_bg)  # K = background label
    is_background_all.extend([1] * n_bg)

    # Concatenate all data
    x_true = np.concatenate(x_true_all)
    y_true = np.concatenate(y_true_all)
    component = np.array(component_all)
    is_background = np.array(is_background_all)

    print("\nGenerated data:")
    print(f"  Line points: {(is_background == 0).sum()}")
    print(f"  Background points: {(is_background == 1).sum()}")
    print(f"  Total: {len(x_true)}")

    # Generate observational errors with magnitude dependence
    # Brighter (more negative) = smaller errors
    # Faintest (least negative) = larger errors

    y_min = y_true.min()  # Most negative (brightest)
    y_max = y_true.max()  # Least negative (faintest)

    print(f"\nMagnitude range: [{y_min:.2f}, {y_max:.2f}]")

    sigma_y = magnitude_dependent_error(y_true, y_min, y_max)
    sigma_x = np.full_like(x_true, 0.005)  # Constant for period

    print("\nObservational error statistics:")
    print(f"  sigma_x: {sigma_x.mean():.4f} (constant)")
    print(
        f"  sigma_y: min={sigma_y.min():.4f}, max={sigma_y.max():.4f}, "
        f"mean={sigma_y.mean():.4f}, median={np.median(sigma_y):.4f}"
    )

    # Check errors at brightest/faintest
    brightest_idx = np.argmin(y_true)
    faintest_idx = np.argmax(y_true)
    print(
        f"  Brightest source (y={y_true[brightest_idx]:.2f}): sigma_y={sigma_y[brightest_idx]:.4f}"
    )
    print(f"  Faintest source (y={y_true[faintest_idx]:.2f}): sigma_y={sigma_y[faintest_idx]:.4f}")

    # Generate observed values
    x_obs = x_true + np.random.normal(0, sigma_x)
    y_obs = y_true + np.random.normal(0, sigma_y)

    print("\nObserved data range:")
    print(f"  x_obs: [{x_obs.min():.2f}, {x_obs.max():.2f}]")
    print(f"  y_obs: [{y_obs.min():.2f}, {y_obs.max():.2f}]")

    # Create DataFrame
    data_df = pd.DataFrame(
        {
            "log_period_true": x_true,
            "abs_magnitude_true": y_true,
            "log_period_obs": x_obs,
            "abs_magnitude_obs": y_obs,
            "sigma_x": sigma_x,
            "sigma_y": sigma_y,
            "component": component,
            "is_background": is_background,
        }
    )

    # Shuffle rows
    data_df = data_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Save data
    data_path = Path(f"data/sim_4line_{dataset_name}_data.txt")
    data_df.to_csv(data_path, index=False)
    print(f"\n✓ Data saved to {data_path}")

    # Save true parameters
    pars_df = pd.DataFrame(
        {
            "a": params["a"],
            "b": params["b"],
            "p": p_lines,
            "sigma_intrinsic": params["sigma_intrinsic"],
            "background": [0] * K,
        }
    )

    pars_path = Path(f"data/sim_4line_{dataset_name}_pars.txt")
    pars_df.to_csv(pars_path, index=False)
    print(f"✓ Parameters saved to {pars_path}")

    # Save component assignments (for validation)
    ind_df = data_df[["component", "is_background"]].copy()
    ind_path = Path(f"data/sim_4line_{dataset_name}_ind.txt")
    ind_df.to_csv(ind_path, index=False)
    print(f"✓ Indicators saved to {ind_path}")

    print("\n" + "=" * 80)
    print(f"{dataset_name.upper()} DATASET GENERATION COMPLETE")
    print("=" * 80)

    # Print summary statistics
    print("\nComponent distribution:")
    for k in range(K):
        n_k = (component == k).sum()
        print(f"  Line {k + 1}: {n_k:4d} ({100 * n_k / n_total:.1f}%)")
    n_bg_actual = (component == K).sum()
    print(f"  Background: {n_bg_actual:4d} ({100 * n_bg_actual / n_total:.1f}%)")

    print("\nError distribution by magnitude bin:")
    y_bins = np.percentile(y_true, [0, 25, 50, 75, 100])
    for i in range(len(y_bins) - 1):
        mask = (y_true >= y_bins[i]) & (y_true < y_bins[i + 1])
        print(
            f"  [{y_bins[i]:6.2f}, {y_bins[i + 1]:6.2f}]: "
            f"sigma_y = {sigma_y[mask].mean():.4f} ± {sigma_y[mask].std():.4f}"
        )

    print("\n")


if __name__ == "__main__":
    # v7 intercepts (apparent magnitude, so add 25 to make realistic)
    v7_intercepts = [-3.0 + 25, -5.5 + 25, -8.0 + 25, -4.5 + 25]

    # Generate v8a: same intercepts as v7, 350 real points, 5% spurious
    generate_dataset(
        intercepts=v7_intercepts, n_real=350, bg_frac=0.05, dataset_name="v8a", seed=42
    )

    # Generate v8b: intercepts offset by +2.0, 250 real points, 5% spurious
    v8b_intercepts = [a + 2.0 for a in v7_intercepts]
    generate_dataset(
        intercepts=v8b_intercepts,
        n_real=250,
        bg_frac=0.05,
        dataset_name="v8b",
        seed=43,  # Different seed for variety
    )
