#!/usr/bin/env python3
"""Generate Figure 2 for the MultiLine paper.

Shows successful parameter recovery using the new parallel tempering sampler.
- Left panel: data with posterior fitted lines
- Right panel: corner plot showing marginals and parameter correlations

The new sampler includes:
- Parallel tempering for better exploration (L=5 temperature rungs)
- Longer MCMC chains for better convergence (10000 iterations)
- Improved initialization with K-means
"""

import sys
from pathlib import Path

# Add parent directory to path for multiline imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.cluster import KMeans

from multiline.cache_utils import cached_computation
from multiline.io_utils import load_mcmc_results, save_mcmc_results
from multiline.mcmc import parallel_tempering
from multiline.simulations import make_rnorms, sim_multilinear

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runconfig import REPO_ROOT, load_run, write_provenance  # noqa: E402

CFG = load_run("fig2")  # settings: figures_and_tables/runs.toml
CACHE = REPO_ROOT / CFG["cache"]
# The renderer (two colors, two-line truth) assumes K = 2.
if CFG["K"] != 2:
    raise SystemExit(f"fig2 expects K=2 (two-line illustration); runs.toml has K={CFG['K']}")

# Try to import corner, fall back to custom implementation
try:
    import corner

    HAS_CORNER = True
except ImportError:
    HAS_CORNER = False
    print("Warning: corner package not available, using custom corner plot")


def simulate_data(n=2000, rseed=42):
    """Simulate data for Figure 2.

    Creates a two-component mixture with well-separated lines.

    Parameters
    ----------
    n : int
        Number of observations
    rseed : int
        Random seed for reproducibility

    Returns
    -------
    dict
        Dictionary with 'data' and 'pars' keys, plus 'X_matrix' for regression
    """
    np.random.seed(rseed)

    # Two groups with different intercepts/slopes
    a = np.array([1.0, 3.5])
    b = np.array([0.8, 0.2])
    p = np.array([0.4, 0.6])
    sd = np.array([0.1, 0.15])  # Reduced scatter (was 0.2, 0.3)

    # X-values centered at different locations
    loc = np.array([0.0, 2.5])
    g = make_rnorms(loc=loc, sd=np.array([1.0, 1.0]))

    # Simulate
    data = sim_multilinear(n=n, a=a, b=b, g=g, p=p, sd=sd, verbose=False)

    # Scale data by medians for numerical stability
    x_raw = data["data"]["X"]
    y_raw = data["data"]["y"]

    x_median = np.median(x_raw)
    y_median = np.median(y_raw)

    # Store scaling factors
    data["scaling"] = {"x_median": x_median, "y_median": y_median}

    # Scale x and y
    x_scaled = x_raw / x_median
    y_scaled = y_raw / y_median

    # Store both raw and scaled versions
    data["data"]["X_raw"] = x_raw
    data["data"]["y_raw"] = y_raw
    data["data"]["X"] = x_scaled
    data["data"]["y"] = y_scaled

    # Create design matrix for regression with scaled data
    X_matrix = np.column_stack([np.ones_like(x_scaled), x_scaled])
    data["X_matrix"] = X_matrix

    # Transform true parameters to scaled space
    # Original: y = a + b*x
    # Scaled: (y/y_med) = a_scaled + b_scaled*(x/x_med)
    # So: y = y_med*a_scaled + (y_med/x_med)*b_scaled*x
    # Therefore: a = y_med*a_scaled, b = (y_med/x_med)*b_scaled
    # Inverse: a_scaled = a/y_med, b_scaled = b*(x_med/y_med)

    data["pars"]["a_scaled"] = a / y_median
    data["pars"]["b_scaled"] = b * (x_median / y_median)
    data["pars"]["sigma_sq_scaled"] = (sd**2) / (y_median**2)

    return data


def initialize_with_kmeans(y, X, K=2, rseed=None):  # noqa: N803
    """Initialize parameters using K-means clustering.

    Parameters
    ----------
    y : array
        Response values
    X : array
        Design matrix (n, d)
    K : int
        Number of components
    rseed : int, optional
        Random seed

    Returns
    -------
    dict
        Initial state with beta, sigma2, p, Z
    """
    if rseed is not None:
        np.random.seed(rseed)

    # Cluster on (x, y) space
    n = len(y)
    x_raw = X[:, 1]  # Extract raw x (not the intercept column)
    kmeans = KMeans(n_clusters=K, random_state=rseed, n_init=10)
    labels = kmeans.fit_predict(np.column_stack([x_raw, y]))

    # Convert to one-hot
    Z = np.zeros((n, K), dtype=int)
    Z[np.arange(n), labels] = 1

    # Initialize parameters from clusters
    beta = np.zeros((K, X.shape[1]))
    sigma2 = np.zeros(K)
    for k in range(K):
        mask = Z[:, k] == 1
        if mask.sum() > X.shape[1]:
            # OLS for this cluster
            Xk = X[mask]
            yk = y[mask]
            beta[k] = np.linalg.lstsq(Xk, yk, rcond=None)[0]
            resid = yk - Xk @ beta[k]
            sigma2[k] = np.var(resid)
        else:
            beta[k] = np.random.normal(scale=0.1, size=X.shape[1])
            sigma2[k] = 1.0

    p = Z.sum(axis=0) / n

    return {"beta": beta, "sigma2": sigma2, "p": p, "Z": Z}


# Define code dependencies for MCMC caching
mcmc_code_deps = [
    Path("multiline/mcmc.py"),
    Path("multiline/distributions.py"),
    Path("multiline/utils.py"),  # Used by mcmc.py for TemperatureLadder, logsumexp
    Path("figures_and_tables/generate_figure2.py"),  # K-means initializer lives here
]


@cached_computation(
    cache_dir=CACHE.parent,
    cache_name=CACHE.stem,
    code_dependencies=mcmc_code_deps,
    verbose=True,
)
def fit_model_mcmc_cached(
    y,
    X,  # noqa: N803
    K,  # noqa: N803
    L,  # noqa: N803
    iters,
    burnin,
    swap_every,
    rseed,
    t_max,
):
    """Fit the multiline model using parallel tempering MCMC with caching.

    Parameters
    ----------
    y : array
        Response values
    X : array
        Design matrix (intercept + x)
    K : int
        Number of mixture components
    L : int
        Number of temperature rungs (1 = no tempering)
    iters : int
        Number of MCMC iterations
    burnin : int
        Iterations discarded before draws are stored
    swap_every : int
        Swap-attempt interval
    rseed : int
        Random seed (sampler and K-means initialization)
    t_max : float
        Hottest temperature of the ladder

    Returns
    -------
    Path
        Path to cached MCMC results file
    """
    print(f"Running MCMC (L={L}, {iters} iterations, burn-in {burnin})...")
    init = initialize_with_kmeans(y, X, K=K, rseed=rseed)
    out = parallel_tempering(
        y=y,
        X=X,
        K=K,
        L=L,
        iters=iters,
        burnin=burnin,
        swap_every=swap_every,
        priors={"alpha0": np.ones(K)},
        seed=rseed,
        t_max=t_max,
        init_params=init,
    )

    all_samples = out["samples"]
    print(f"MCMC completed: {len(all_samples)} post-burnin samples in {out['runtime_s']:.0f} s")
    print(f"Swap rates: {out['swap_rates']}")

    # Save MCMC results to NetCDF
    mcmc_filepath = CACHE
    mcmc_filepath.parent.mkdir(exist_ok=True, parents=True)

    # Extract x values from design matrix
    x_vals = X[:, 1]  # Second column is x (first is intercept)
    n_obs = len(y)

    # Create tiny measurement errors (not used in this simulation, but required by
    # save_mcmc_results API which expects sigma_x/sigma_y arrays for NetCDF storage)
    sigma_x = np.full(n_obs, 0.001)
    sigma_y = np.full(n_obs, 0.001)

    save_mcmc_results(
        all_samples,
        mcmc_filepath,
        data_dict={"y_obs": y, "x_obs": x_vals, "sigma_x": sigma_x, "sigma_y": sigma_y},
        data_info={
            "filename": "simulated_two_line_data",
            "n_obs": len(y),
            "K": K,
            "description": "Two-line mixture for Fig 2",
        },
        metadata={
            "purpose": "figure2_paper",
            "L": str(L),
            "iters": str(iters),
            "seed": str(rseed),
            "t_max": str(t_max),
            "burnin": str(burnin),
            "thin": "1",
            "chains": "1",
            "swap_every": str(swap_every),
            "swap_rates": json.dumps(out["swap_rates"].tolist()),
            "runtime_s": f"{out['runtime_s']:.1f}",
        },
        burnin=0,
        thin=1,
    )
    print(f"MCMC results saved to {mcmc_filepath}")

    return mcmc_filepath


def load_mcmc_samples(mcmc_filepath):
    """Load MCMC samples from NetCDF file.

    Parameters
    ----------
    mcmc_filepath : Path
        Path to NetCDF file

    Returns
    -------
    dict
        Dictionary with 'p', 'beta', 'sigma2', 'swap_rates' keys
    """
    idata = load_mcmc_results(mcmc_filepath)
    posterior = idata.posterior

    # Extract samples (flatten chains dimension)
    p_samples = posterior["p"].values.reshape(-1, posterior["p"].shape[-1])
    beta_samples = np.stack(
        [posterior["intercept"].values, posterior["slope"].values], axis=-1
    ).reshape(-1, posterior["intercept"].shape[-1], 2)
    sigma2_samples = posterior["sigma2"].values.reshape(-1, posterior["sigma2"].shape[-1])

    swap_rates = json.loads(posterior.attrs.get("meta_swap_rates", "[]"))

    return {
        "p": p_samples,
        "beta": beta_samples,
        "sigma2": sigma2_samples,
        "swap_rates": swap_rates,
    }


def sort_samples_by_slope(samples, X):  # noqa: N803
    """Sort mixture components by predicted value at median x.

    This resolves label switching in MCMC output.
    """
    n_samples = len(samples["p"])

    # Get median x value (excluding intercept column)
    x_median = np.median(X[:, 1])

    # Sort each sample
    for i in range(n_samples):
        beta = samples["beta"][i]
        # Predicted y at median x for each component
        y_pred = beta[:, 0] + beta[:, 1] * x_median
        order = np.argsort(y_pred)

        # Reorder all parameters
        samples["p"][i] = samples["p"][i, order]
        samples["beta"][i] = samples["beta"][i, order]
        samples["sigma2"][i] = samples["sigma2"][i, order]

    return samples


def plot_data_and_fits(ax, data, samples, title="", show_truth=True):
    """Plot data with posterior samples of fitted lines.

    Points are colored by their assignment probability:
    - Red: high probability for component 1
    - Green: high probability for component 2
    - Gray: uncertain (probability near 0.5)

    Parameters
    ----------
    ax : matplotlib axis
        Axis to plot on
    data : dict
        Simulated data (with scaling info)
    samples : dict
        Posterior samples with keys 'p', 'beta', 'sigma2' (in SCALED space)
    title : str
        Plot title
    show_truth : bool
        Whether to show true lines
    """
    # Use raw (unscaled) data for plotting
    X_raw = data["data"]["X_raw"]
    y_raw = data["data"]["y_raw"]

    # Get scaling factors
    x_median = data["scaling"]["x_median"]
    y_median = data["scaling"]["y_median"]

    # Get posterior samples
    n_draws = len(samples["p"])
    K = samples["p"].shape[1]

    # Compute posterior mean assignment probabilities
    # Use the scaled data that matches the samples
    y_scaled = data["data"]["y"]
    X_matrix = data["X_matrix"]  # Design matrix with intercept

    # Compute responsibilities using posterior mean parameters
    beta_mean = samples["beta"].mean(axis=0)  # (K, 2)
    sigma2_mean = samples["sigma2"].mean(axis=0)  # (K,)
    p_mean = samples["p"].mean(axis=0)  # (K,)

    # Compute fitted values and responsibilities
    mu = X_matrix @ beta_mean.T  # (n, K)

    # Gaussian log-likelihood for each component
    loglik = -0.5 * np.log(2 * np.pi * sigma2_mean)[None, :] - 0.5 * (
        (y_scaled[:, None] - mu) ** 2 / sigma2_mean[None, :]
    )

    # Responsibilities (assignment probabilities)
    logp = np.log(p_mean + 1e-12)[None, :]
    logits = logp + loglik
    from multiline.utils import logsumexp

    log_norm = logsumexp(logits, axis=1)
    log_resp = logits - log_norm[:, None]
    resp = np.exp(log_resp)  # (n, K)

    # For K=2, color by probability of first component
    # resp[:, 0] is probability of component 0
    # Red (component 0) -> Gray (0.5) -> Green (component 1)
    prob_comp0 = resp[:, 0]

    # Create color map: interpolate between green (0) -> gray (0.5) -> red (1)
    colors_cmap = LinearSegmentedColormap.from_list(
        "assignment",
        ["#2ca02c", "#808080", "#d62728"],  # Green -> Gray -> Red
        N=256,
    )

    # Plot data points colored by assignment probability
    ax.scatter(
        X_raw,
        y_raw,
        c=prob_comp0,
        cmap=colors_cmap,
        vmin=0,
        vmax=1,
        alpha=0.5,
        s=25,  # Smaller points
        edgecolors="none",
    )

    # Add colorbar with explicit settings for PDF compatibility

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.12)
    norm = Normalize(vmin=0, vmax=1)
    cbar = ColorbarBase(cax, cmap=colors_cmap, norm=norm, orientation="vertical")
    cbar.set_label("P(Component 1)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    # Rasterize the gradient in vector backends to avoid PDF offset artifacts
    try:
        if hasattr(cbar, "solids") and cbar.solids is not None:
            cbar.solids.set_rasterized(True)
        for coll in getattr(cbar.ax, "collections", []):
            coll.set_rasterized(True)
    except Exception:
        # Ignore errors during rasterization; this is a non-critical visual optimization.
        pass

    # Define line colors for both main plot and inset
    line_colors = ["#d62728", "#2ca02c"]  # Red for comp 0, Green for comp 1

    # Create inset zoom of overlap region (bottom right corner)
    # Create inset axes in bottom right corner, positioned higher to avoid axis overlap
    ax_inset = inset_axes(
        ax,
        width="35%",
        height="35%",
        loc="lower right",
        bbox_to_anchor=(0, 0.15, 0.98, 0.98),
        bbox_transform=ax.transAxes,
        borderpad=1,
    )

    # Zoom region centered at (4.0, 4.25) as requested
    # X: 3.5 to 5.0, Y: 3.75 to 4.95
    x_overlap_min = 3.5
    x_overlap_max = 5.0
    y_overlap_min = 3.75
    y_overlap_max = 4.95

    # Filter points in overlap region
    overlap_mask = (
        (X_raw >= x_overlap_min)
        & (X_raw <= x_overlap_max)
        & (y_raw >= y_overlap_min)
        & (y_raw <= y_overlap_max)
    )

    # Compute uncertainty for each point (max uncertainty at p=0.5)
    # Uncertainty = 1 - |p - 0.5| * 2, so uncertainty is 1 at p=0.5 and 0 at p=0 or p=1
    prob_overlap = prob_comp0[overlap_mask]
    uncertainty = 1.0 - 2.0 * np.abs(prob_overlap - 0.5)

    # Map uncertainty to point size: uncertain points (p≈0.5) are large, certain points (p≈0 or p≈1) are small
    s_min = 8
    s_max = 25
    point_sizes = s_min + (s_max - s_min) * uncertainty

    # Plot zoomed data points with uncertainty-based sizes
    ax_inset.scatter(
        X_raw[overlap_mask],
        y_raw[overlap_mask],
        c=prob_overlap,
        cmap=colors_cmap,
        vmin=0,
        vmax=1,
        alpha=0.7,
        s=point_sizes,
        edgecolors="none",
    )

    # Plot the lines in the inset (using posterior mean)
    x_zoom = np.linspace(x_overlap_min, x_overlap_max, 50)
    for j in range(K):
        beta_mean = samples["beta"].mean(axis=0)
        a_scaled = beta_mean[j, 0]
        b_scaled = beta_mean[j, 1]
        a_raw = y_median * a_scaled
        b_raw = (y_median / x_median) * b_scaled
        y_pred = a_raw + b_raw * x_zoom
        ax_inset.plot(x_zoom, y_pred, c=line_colors[j], linewidth=2, linestyle="--", alpha=0.8)

    # Format inset
    ax_inset.set_xlim(x_overlap_min, x_overlap_max)
    ax_inset.set_ylim(y_overlap_min, y_overlap_max)
    ax_inset.grid(True, alpha=0.3, linewidth=0.5)
    ax_inset.tick_params(labelsize=7)
    ax_inset.set_xlabel("X", fontsize=8)
    ax_inset.set_ylabel("Y", fontsize=8)

    # Add box to highlight zoom region on main plot
    rect = Rectangle(
        (x_overlap_min, y_overlap_min),
        x_overlap_max - x_overlap_min,
        y_overlap_max - y_overlap_min,
        linewidth=1.5,
        edgecolor="black",
        facecolor="none",
        linestyle="--",
        alpha=0.5,
    )
    ax.add_patch(rect)

    # Plot 100 posterior samples for each line to show uncertainty (draw first, keep behind points)
    x_range = np.linspace(X_raw.min(), X_raw.max(), 100)
    n_posterior_samples = min(100, n_draws)
    sample_indices = np.linspace(0, n_draws - 1, n_posterior_samples, dtype=int)

    for j in range(K):
        for idx in sample_indices:
            # Beta is in scaled space: [a_scaled, b_scaled]
            beta_scaled = samples["beta"][idx, j]
            a_scaled = beta_scaled[0]
            b_scaled = beta_scaled[1]

            # Transform back to original space
            # y_raw = y_median * (a_scaled + b_scaled * (x_raw / x_median))
            # y_raw = y_median * a_scaled + (y_median / x_median) * b_scaled * x_raw
            a_raw = y_median * a_scaled
            b_raw = (y_median / x_median) * b_scaled

            y_pred = a_raw + b_raw * x_range
            ax.plot(
                x_range,
                y_pred,
                c=line_colors[j],
                alpha=0.10,
                linewidth=0.25,
                zorder=8,
            )

    # Plot true lines on top of posterior draws for reference
    if show_truth and "pars" in data:
        for j in range(K):
            a_true = data["pars"]["a"][j]
            b_true = data["pars"]["b"][j]
            y_true = a_true + b_true * x_range
            ax.plot(
                x_range,
                y_true,
                c=line_colors[j],
                linewidth=2.5,
                linestyle="--",
                label=f"True line {j + 1}",
                alpha=0.8,
                zorder=15,
            )

    ax.set_xlabel("X", fontsize=11)
    ax.set_ylabel("Y", fontsize=11)
    ax.set_title(title, fontsize=12)
    if show_truth:
        ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)


def plot_corner(samples, data, figsize=(12, 12)):
    """Create corner plot showing marginals and correlations.

    Parameters
    ----------
    samples : dict
        Posterior samples with keys 'p', 'beta', 'sigma2' (in SCALED space)
    data : dict
        Simulated data (with scaling info and true values)
    figsize : tuple
        Figure size

    Returns
    -------
    matplotlib.figure.Figure
        Corner plot figure
    """
    # Extract parameters and flatten for both components (in SCALED space)
    # For K=2: [p1, p2, a1_scaled, a2_scaled, b1_scaled, b2_scaled, sigma1^2_scaled, sigma2^2_scaled]
    a_samples_scaled = samples["beta"][:, :, 0]  # (n_samples, K)
    b_samples_scaled = samples["beta"][:, :, 1]  # (n_samples, K)

    # Stack all parameters (all in scaled space)
    all_samples = np.column_stack(
        [
            samples["p"][:, 0],
            samples["p"][:, 1],
            a_samples_scaled[:, 0],
            a_samples_scaled[:, 1],
            b_samples_scaled[:, 0],
            b_samples_scaled[:, 1],
            samples["sigma2"][:, 0],
            samples["sigma2"][:, 1],
        ]
    )

    # Labels for parameters (indicate scaled space)
    labels = [
        r"$p_1$",
        r"$p_2$",
        r"$a_1$ (scaled)",
        r"$a_2$ (scaled)",
        r"$b_1$ (scaled)",
        r"$b_2$ (scaled)",
        r"$\sigma^2_1$ (scaled)",
        r"$\sigma^2_2$ (scaled)",
    ]

    # True values (in SCALED space)
    truths = None
    if "pars" in data and "a_scaled" in data["pars"]:
        truths = [
            data["pars"]["p"][0],
            data["pars"]["p"][1],
            data["pars"]["a_scaled"][0],
            data["pars"]["a_scaled"][1],
            data["pars"]["b_scaled"][0],
            data["pars"]["b_scaled"][1],
            data["pars"]["sigma_sq_scaled"][0],
            data["pars"]["sigma_sq_scaled"][1],
        ]

    if HAS_CORNER:
        # Use corner package if available
        fig = corner.corner(
            all_samples,
            labels=labels,
            truths=truths,
            truth_color="red",
            quantiles=[0.16, 0.5, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 10},
            label_kwargs={"fontsize": 11},
            fig=plt.figure(figsize=figsize),
        )
    else:
        # Custom corner plot implementation
        fig = create_custom_corner_plot(all_samples, labels, truths, figsize)

    return fig


def create_custom_corner_plot(samples, labels, truths, figsize):
    """Create a custom corner plot using matplotlib.

    Parameters
    ----------
    samples : array
        (n_samples, n_params) array of posterior samples
    labels : list
        Parameter labels
    truths : list or None
        True parameter values
    figsize : tuple
        Figure size

    Returns
    -------
    matplotlib.figure.Figure
        Corner plot figure
    """
    n_params = samples.shape[1]
    fig, axes = plt.subplots(n_params, n_params, figsize=figsize)

    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]

            if i < j:
                # Upper triangle: hide
                ax.axis("off")
            elif i == j:
                # Diagonal: 1D histogram
                ax.hist(samples[:, i], bins=30, density=True, alpha=0.7, color="steelblue")
                if truths is not None:
                    ax.axvline(truths[i], color="red", linestyle="--", linewidth=2, label="True")
                ax.set_yticks([])
                if i < n_params - 1:
                    ax.set_xticks([])
                else:
                    ax.set_xlabel(labels[i], fontsize=10)
            else:
                # Lower triangle: 2D contours
                ax.hist2d(samples[:, j], samples[:, i], bins=30, cmap="Blues", density=True)
                if truths is not None:
                    ax.plot(truths[j], truths[i], "r+", markersize=15, markeredgewidth=2)

                if j == 0:
                    ax.set_ylabel(labels[i], fontsize=10)
                else:
                    ax.set_yticks([])

                if i == n_params - 1:
                    ax.set_xlabel(labels[j], fontsize=10)
                else:
                    ax.set_xticks([])

            ax.tick_params(labelsize=8)

    plt.tight_layout()
    return fig


def generate_figure2(output_dir="writeup/figures"):
    """Generate Figure 2 for the paper.

    Shows successful parameter recovery using the new parallel tempering sampler.
    Left panel: data with posterior fitted lines
    Right panel: trace plots showing convergence

    Parameters
    ----------
    output_dir : str
        Directory to save output figures (relative to project root)
    """
    print("=" * 70)
    print("GENERATING FIGURE 2: Successful Parameter Recovery")
    print("=" * 70)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Simulate data
    print("\n[1/3] Simulating data...")
    cfg = CFG
    data = simulate_data(n=cfg["n"], rseed=cfg["data_seed"])
    y = data["data"]["y"]
    X = data["X_matrix"]
    print(f"  → Generated {len(y)} observations")
    print(f"  → True parameters: a={data['pars']['a']}, b={data['pars']['b']}")

    # Fit model with parallel tempering (with caching)
    print(
        f"\n[2/3] Fitting model with parallel tempering (L={cfg['L']}, {cfg['iters']} iterations)..."
    )
    mcmc_filepath = fit_model_mcmc_cached(
        y=y,
        X=X,
        K=cfg["K"],
        L=cfg["L"],
        iters=cfg["iters"],
        burnin=cfg["burnin"],
        swap_every=cfg["swap_every"],
        rseed=cfg["mcmc_seed"],
        t_max=cfg["t_max"],
    )

    # Load samples from cache
    samples = load_mcmc_samples(mcmc_filepath)
    samples = sort_samples_by_slope(samples, X)
    print("  → Model fit complete")
    print(f"  → Swap rates: {samples['swap_rates']}")

    # Compute posterior means in scaled space
    a_est_scaled = samples["beta"][:, :, 0].mean(axis=0)
    b_est_scaled = samples["beta"][:, :, 1].mean(axis=0)
    p_est = samples["p"].mean(axis=0)

    # Transform back to original space for reporting
    x_median = data["scaling"]["x_median"]
    y_median = data["scaling"]["y_median"]
    a_est = y_median * a_est_scaled
    b_est = (y_median / x_median) * b_est_scaled

    print(f"  → Scaling: x_median={x_median:.3f}, y_median={y_median:.3f}")
    print(f"  → Posterior means (original space): a={a_est}, b={b_est}, p={p_est}")

    # Create Figure 2
    print("\n[3/3] Creating figure panels...")

    # Panel 1: Data and fitted lines
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    plot_data_and_fits(
        ax1,
        data,
        samples,
        title="",  # Remove title - caption in paper will explain
        show_truth=True,
    )
    # Don't use tight_layout as it conflicts with inset axes
    output_file_1_png = output_path / "fig2_mcmc_two_line.png"
    output_file_1_pdf = output_path / "fig2_mcmc_two_line.pdf"
    fig1.savefig(output_file_1_png, dpi=150, bbox_inches="tight", format="png")
    print(f"  → Saved {output_file_1_png}")
    # Avoid bbox_inches="tight" for PDF to prevent colorbar misplacement
    fig1.savefig(output_file_1_pdf, format="pdf")
    write_provenance(output_file_1_pdf)
    print(f"  → Saved {output_file_1_pdf}")
    plt.close(fig1)

    # Panel 2: Corner plot (save as both PNG and PDF)
    fig2 = plot_corner(samples, data, figsize=(12, 12))

    # Save as PNG
    output_file_2_png = output_path / "sim_01_corner.png"
    fig2.savefig(output_file_2_png, dpi=150, bbox_inches="tight")
    print(f"  → Saved {output_file_2_png}")

    # Save as PDF
    output_file_2_pdf = output_path / "sim_01_corner.pdf"
    fig2.savefig(output_file_2_pdf, bbox_inches="tight")
    print(f"  → Saved {output_file_2_pdf}")

    plt.close(fig2)

    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)
    print("Scaling factors:")
    print(f"  x_median: {x_median:.4f}")
    print(f"  y_median: {y_median:.4f}")

    print("\nTrue parameters (original space):")
    print(f"  a: {data['pars']['a']}")
    print(f"  b: {data['pars']['b']}")
    print(f"  p: {data['pars']['p']}")
    print(f"  σ²: {data['pars']['sigma_sq']}")

    print("\nTrue parameters (scaled space):")
    print(f"  a_scaled: {data['pars']['a_scaled']}")
    print(f"  b_scaled: {data['pars']['b_scaled']}")
    print(f"  σ²_scaled: {data['pars']['sigma_sq_scaled']}")

    print("\nPosterior means (original space):")
    print(f"  a: {a_est}")
    print(f"  b: {b_est}")
    print(f"  p: {p_est}")
    sigma_est_scaled = samples["sigma2"].mean(axis=0)
    sigma_est = sigma_est_scaled * (y_median**2)
    print(f"  σ²: {sigma_est}")

    print("\nPosterior means (scaled space):")
    print(f"  a_scaled: {a_est_scaled}")
    print(f"  b_scaled: {b_est_scaled}")
    print(f"  σ²_scaled: {sigma_est_scaled}")

    print("\nParameter recovery error (original space):")
    print(f"  a: {np.abs(a_est - data['pars']['a'])}")
    print(f"  b: {np.abs(b_est - data['pars']['b'])}")
    print(f"  p: {np.abs(p_est - data['pars']['p'])}")

    print("\n" + "=" * 70)
    print("FIGURE 2 GENERATION COMPLETE")
    print("=" * 70)
    print(f"\nOutput files saved to {output_path}/:")
    print("  - fig2_mcmc_two_line.png (data and posterior fitted lines PNG)")
    print("  - fig2_mcmc_two_line.pdf (data and posterior fitted lines PDF)")
    print("  - sim_01_corner.png (corner plot PNG)")
    print("  - sim_01_corner.pdf (corner plot PDF)")
    print("\nSimulation settings:")
    print(f"  - Sample size: {len(y)} observations")
    print("  - True scatter: σ = [0.1, 0.15]")
    print("\nMCMC diagnostics:")
    print(f"  - Total iterations: {cfg['iters']:,}")
    print(f"  - Discarded: {cfg['iters'] - len(samples['p']):,}")
    print(f"  - Posterior samples: {len(samples['p'])}")
    print(f"  - Temperature rungs: L={cfg['L']}, t_max={cfg['t_max']}")
    print(f"  - Swap acceptance rates: {samples['swap_rates']}")


def main():
    """Main entry point."""
    generate_figure2(output_dir="writeup/figures")


if __name__ == "__main__":
    main()
