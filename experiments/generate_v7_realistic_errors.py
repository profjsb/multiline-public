#!/usr/bin/env python
"""Generate v7 dataset with realistic magnitude-dependent errors and 3% spurious.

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

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 80)
print("GENERATING 4-LINE DATASET WITH REALISTIC ERRORS")
print("=" * 80)

# Parameters for 4 lines (same as original v7)
K = 4
n_total = 1000  # Reduced from 2500
bg_frac = 0.05  # 5% spurious (increased from 3%)

# True parameters (sorted by intercept for consistency)
params = {
    "a": np.array([-3.0, -5.5, -8.0, -4.5]),  # Intercepts
    "b": np.array([-2.76, -2.95, -3.47, -1.18]),  # Slopes
    "p": np.array([0.256, 0.385, 0.231, 0.128]),  # Mixing proportions
    "sigma_intrinsic": np.array([0.061, 0.12, 0.079, 0.12]),  # Intrinsic scatter
}

# Normalize mixing proportions (should sum to 1, but adjust for background)
p_lines = params["p"] * (1 - bg_frac)
p_lines = p_lines / p_lines.sum()  # Renormalize

print("\nDataset parameters:")
print(f"  Total observations: {n_total}")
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

# Generate background/spurious data
n_bg = n_bg_actual
x_true_bg = np.random.uniform(1.3, 3.3, n_bg)
# Background uniformly distributed in y
y_true_bg = np.random.uniform(-22, -3, n_bg)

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


# Error scaling: linear from 0.01 (brightest) to 0.25 (faintest)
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
print(f"  Brightest source (y={y_true[brightest_idx]:.2f}): sigma_y={sigma_y[brightest_idx]:.4f}")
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
data_df = data_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save data
data_path = Path("data/sim_4line_v7_bg3pct_realistic_data.txt")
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

pars_path = Path("data/sim_4line_v7_bg3pct_realistic_pars.txt")
pars_df.to_csv(pars_path, index=False)
print(f"✓ Parameters saved to {pars_path}")

# Save component assignments (for validation)
ind_df = data_df[["component", "is_background"]].copy()
ind_path = Path("data/sim_4line_v7_bg3pct_realistic_ind.txt")
ind_df.to_csv(ind_path, index=False)
print(f"✓ Indicators saved to {ind_path}")

print("\n" + "=" * 80)
print("DATASET GENERATION COMPLETE")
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
