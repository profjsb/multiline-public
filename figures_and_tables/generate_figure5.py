"""
Plot the joint v8a/v8b fit (shared lines, offset d; experiments/fit_v8_joint.py).

Three-panel figure:
- Left: Posterior distribution of distance modulus d
- Right top: Fit to dataset 1 (v8a)
- Right bottom: Fit to offset dataset 2 (v8b)
"""

import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runconfig import REPO_ROOT, load_run, read_table, write_provenance  # noqa: E402

CFG = load_run("fig5")  # settings: figures_and_tables/runs.toml

# Load the joint posterior (experiments/fit_v8_joint.py); pool all chains.
print("Loading joint MCMC results...")
mcmc_ds = xr.open_dataset(REPO_ROOT / CFG["cache"])
d_samples = mcmc_ds["d"].values[..., 0].ravel()
n_samples = len(d_samples)
print(f"Loaded {n_samples} posterior samples")

# Intercepts are at x = 0; shape (n_samples, K) after pooling chains.
K = mcmc_ds.sizes["component"]
a_samples = mcmc_ds["intercept"].values.reshape(-1, K)
b_samples = mcmc_ds["slope"].values.reshape(-1, K)
print(f"K={K} components")

# Compute posterior means for plotting
a_mean = a_samples.mean(axis=0)
b_mean = b_samples.mean(axis=0)
d_mean = d_samples.mean()

print(f"\nPosterior mean d: {d_mean:.4f}")
print(f"Posterior mean intercepts: {a_mean}")
print(f"Posterior mean slopes: {b_mean}")

# The posterior orders components by predicted magnitude; the data label
# points by simulation component. Match fitted lines to the simulation truth
# (Hungarian on intercept and slope) so each line gets its points' color.
truth_a = read_table(REPO_ROOT / CFG["truth_a"])
truth_ab = truth_a[["a", "b"]].to_numpy(float)
cost = ((np.column_stack([a_mean, b_mean])[:, None, :] - truth_ab[None, :, :]) ** 2).sum(-1)
fit_idx, sim_idx = linear_sum_assignment(cost)
sim_of_fit = np.empty(K, dtype=int)
sim_of_fit[fit_idx] = sim_idx

# Load v8a data
print("\nLoading v8a dataset...")
v8a_data = read_table(REPO_ROOT / CFG["data_a"])
x_obs_v8a = v8a_data["log_period_obs"].values
y_obs_v8a = v8a_data["abs_magnitude_obs"].values
sigma_x_v8a = v8a_data["sigma_x"].values
sigma_y_v8a = v8a_data["sigma_y"].values
component_v8a = v8a_data["component"].values
is_bg_v8a = v8a_data["is_background"].values.astype(bool)

# Load v8b data
print("Loading v8b dataset...")
v8b_data = read_table(REPO_ROOT / CFG["data_b"])
x_obs_v8b = v8b_data["log_period_obs"].values
y_obs_v8b = v8b_data["abs_magnitude_obs"].values
sigma_x_v8b = v8b_data["sigma_x"].values
sigma_y_v8b = v8b_data["sigma_y"].values
component_v8b = v8b_data["component"].values
is_bg_v8b = v8b_data["is_background"].values.astype(bool)

# True offset
d_true = float(mcmc_ds.attrs["true_d"])  # checked against runs.toml

# Create figure with custom layout
fig = plt.figure(figsize=(14, 8))

# Use GridSpec for custom layout
gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1, 1.2], hspace=0.3, wspace=0.3)

# Left panel: posterior of d (spans both rows)
ax_d = fig.add_subplot(gs[:, 0])

# Right panels: v8a (top) and v8b (bottom)
ax_v8a = fig.add_subplot(gs[0, 1])
ax_v8b = fig.add_subplot(gs[1, 1])

# ============================================================================
# LEFT PANEL: Posterior distribution of d
# ============================================================================
ax_d.hist(d_samples, bins=50, density=True, alpha=0.7, color="steelblue", edgecolor="black")
ax_d.axvline(
    d_mean, color="red", linestyle="--", linewidth=2, label=f"Posterior mean: {d_mean:.3f}"
)
ax_d.axvline(d_true, color="green", linestyle="-", linewidth=2, label=f"True: {d_true:.3f}")
ax_d.set_xlabel("Distance modulus offset $d$ (mag)", fontsize=12)
ax_d.set_ylabel("Posterior density", fontsize=12)
ax_d.set_title("Posterior distribution of $d$", fontsize=13, fontweight="bold")
ax_d.legend(fontsize=10)
ax_d.grid(alpha=0.3)

# Compute and display credible interval
# Same percentile rule as the caption (generate_paper_numbers.py).
ci_lower, ci_upper = np.percentile(d_samples, [2.5, 97.5])
ax_d.axvspan(
    ci_lower,
    ci_upper,
    alpha=0.2,
    color="steelblue",
    label=f"95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]",
)

# Legend/textbox removed per user request

# ============================================================================
# RIGHT TOP PANEL: Dataset 1 (v8a) fit
# ============================================================================
colors = ["blue", "orange", "green", "red"]

# Plot v8a data points colored by true component
for k in range(K):
    mask = (component_v8a == k) & (~is_bg_v8a)
    if mask.sum() > 0:
        ax_v8a.errorbar(
            x_obs_v8a[mask],
            y_obs_v8a[mask],
            yerr=sigma_y_v8a[mask],
            fmt="o",
            color=colors[k],
            alpha=0.5,
            markersize=4,
            elinewidth=0.8,
            capsize=0,
            label=f"Line {k + 1}",
        )

# Plot spurious points
if is_bg_v8a.sum() > 0:
    ax_v8a.errorbar(
        x_obs_v8a[is_bg_v8a],
        y_obs_v8a[is_bg_v8a],
        yerr=sigma_y_v8a[is_bg_v8a],
        fmt="x",
        color="gray",
        alpha=0.3,
        markersize=3,
        elinewidth=0.5,
        capsize=0,
        label="Spurious",
    )

# Plot fitted lines (posterior means)
x_plot = np.linspace(x_obs_v8a.min(), x_obs_v8a.max(), 200)
for k in range(K):
    y_plot = a_mean[k] + b_mean[k] * x_plot
    ax_v8a.plot(x_plot, y_plot, "-", color=colors[sim_of_fit[k]], linewidth=2, alpha=0.8)

ax_v8a.set_xlabel("$x$ (log Period)", fontsize=11)
ax_v8a.set_ylabel("$y$ (Apparent magnitude)", fontsize=11)
ax_v8a.set_title("Dataset 1", fontsize=12, fontweight="bold")
ax_v8a.legend(fontsize=8, loc="best")
ax_v8a.grid(alpha=0.3)
ax_v8a.invert_yaxis()

# ============================================================================
# RIGHT BOTTOM PANEL: Dataset 2 (v8b) fit with offset d
# ============================================================================

# Plot v8b data points colored by true component
for k in range(K):
    mask = (component_v8b == k) & (~is_bg_v8b)
    if mask.sum() > 0:
        ax_v8b.errorbar(
            x_obs_v8b[mask],
            y_obs_v8b[mask],
            yerr=sigma_y_v8b[mask],
            fmt="o",
            color=colors[k],
            alpha=0.5,
            markersize=4,
            elinewidth=0.8,
            capsize=0,
            label=f"Line {k + 1}",
        )

# Plot spurious points
if is_bg_v8b.sum() > 0:
    ax_v8b.errorbar(
        x_obs_v8b[is_bg_v8b],
        y_obs_v8b[is_bg_v8b],
        yerr=sigma_y_v8b[is_bg_v8b],
        fmt="x",
        color="gray",
        alpha=0.3,
        markersize=3,
        elinewidth=0.5,
        capsize=0,
        label="Spurious",
    )

# Plot fitted lines with offset d (posterior mean)
x_plot = np.linspace(x_obs_v8b.min(), x_obs_v8b.max(), 200)
for k in range(K):
    y_plot = (a_mean[k] + d_mean) + b_mean[k] * x_plot
    ax_v8b.plot(x_plot, y_plot, "-", color=colors[sim_of_fit[k]], linewidth=2, alpha=0.8)

ax_v8b.set_xlabel("$x$ (log Period)", fontsize=11)
ax_v8b.set_ylabel("$y$ (Apparent magnitude)", fontsize=11)
ax_v8b.set_title("Dataset 2", fontsize=12, fontweight="bold")
ax_v8b.legend(fontsize=8, loc="best")
ax_v8b.grid(alpha=0.3)
ax_v8b.invert_yaxis()

plt.tight_layout()

# Save figures
output_dir = Path("writeup/figures")
output_dir.mkdir(parents=True, exist_ok=True)

fig5_path_png = output_dir / "fig5_distance_modulus.png"
fig5_path_pdf = output_dir / "fig5_distance_modulus.pdf"

plt.savefig(fig5_path_png, dpi=300, bbox_inches="tight")
plt.savefig(fig5_path_pdf, bbox_inches="tight")
write_provenance(fig5_path_pdf)
print(f"\nFigure saved to {fig5_path_png} and {fig5_path_pdf}")
