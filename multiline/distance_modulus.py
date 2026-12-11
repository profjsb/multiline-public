"""Utility functions for distance modulus estimation.

This module centralizes helper routines shared across EM and MCMC scripts
for estimating the distance modulus offset between the LMC and SMC.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import stats
from scipy.optimize import minimize_scalar


def load_region_definitions(regions_file: Path | str) -> list[dict]:
    """Load region definitions stored in JSON format."""
    regions_path = Path(regions_file)
    with regions_path.open() as f:
        data = json.load(f)
    return data["regions"]


def create_region_mask_functions(regions: Sequence[dict]) -> list[callable]:
    """Return mask functions for polygonal regions."""
    mask_fns: list[callable] = []

    for region in regions:
        polygon_points = np.asarray(region["points"])
        path = MplPath(polygon_points)

        def make_mask_fn(path_obj: MplPath):
            def mask_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
                pts = np.column_stack([np.asarray(x), np.asarray(y)])
                return path_obj.contains_points(pts)

            return mask_fn

        mask_fns.append(make_mask_fn(path))

    return mask_fns


def log_likelihood_mixture(
    y: np.ndarray,
    x: np.ndarray,
    sigma_y: np.ndarray,
    beta: np.ndarray,
    sigma2: np.ndarray,
    p_smc: np.ndarray,
    delta_mu: float,
    region_masks: Iterable[callable] | None = None,
    sigma_x: np.ndarray | None = None,
) -> float:
    """Compute the log-likelihood of SMC data given an offset delta_mu.

    Uses marginalized total variance:
        var_k,i = sigma2[k] + sigma_y[i]^2 + (beta[k,1]^2) * sigma_x[i]^2
    """
    K = len(p_smc)
    n = len(y)
    if sigma_x is None:
        sigma_x = np.zeros_like(x)

    log_likes = np.zeros((n, K))

    for k in range(K):
        mean_k = (beta[k, 0] + delta_mu) + beta[k, 1] * x
        var_k = sigma2[k] + sigma_y**2 + (beta[k, 1] ** 2) * (sigma_x**2)

        log_likes[:, k] = np.log(p_smc[k] + 1e-10) + stats.norm.logpdf(
            y, loc=mean_k, scale=np.sqrt(var_k)
        )

        if region_masks is not None:
            inside_k = region_masks[k](x, y)
            log_likes[~inside_k, k] = -np.inf

    max_ll = np.max(log_likes, axis=1)
    valid_mask = np.isfinite(max_ll)

    if not np.all(valid_mask):
        max_ll[~valid_mask] = -1e10
        log_likes[~valid_mask, :] = -1e10

    shifted = log_likes - max_ll[:, None]
    likes = np.exp(np.clip(shifted, a_min=-700, a_max=None))
    ll = np.sum(max_ll + np.log(np.sum(likes, axis=1)))

    return float(ll)


def log_prior(delta_mu: float, mean: float = 0.5, sd: float = 0.2) -> float:
    """Gaussian prior on the distance modulus."""
    return stats.norm.logpdf(delta_mu, loc=mean, scale=sd)


def log_posterior(
    delta_mu: float,
    y: np.ndarray,
    x: np.ndarray,
    sigma_y: np.ndarray,
    beta: np.ndarray,
    sigma2: np.ndarray,
    p_smc: np.ndarray,
    region_masks: Iterable[callable] | None = None,
    prior_mean: float = 0.5,
    prior_sd: float = 0.2,
    sigma_x: np.ndarray | None = None,
) -> float:
    """Posterior up to a constant: log-likelihood plus log-prior."""
    ll = log_likelihood_mixture(
        y, x, sigma_y, beta, sigma2, p_smc, delta_mu, region_masks, sigma_x=sigma_x
    )
    lp = log_prior(delta_mu, mean=prior_mean, sd=prior_sd)
    return ll + lp


def estimate_delta_map(
    y: np.ndarray,
    x: np.ndarray,
    sigma_y: np.ndarray,
    beta: np.ndarray,
    sigma2: np.ndarray,
    p_smc: np.ndarray,
    region_masks: Iterable[callable] | None = None,
    bounds: tuple[float, float] = (0.1, 0.9),
    prior_mean: float = 0.5,
    prior_sd: float = 0.2,
    tol: float = 1e-6,
    sigma_x: np.ndarray | None = None,
) -> dict:
    """Maximum a-posteriori estimate of the distance modulus."""

    def neg_log_post(delta: float) -> float:
        return -log_posterior(
            delta,
            y,
            x,
            sigma_y,
            beta,
            sigma2,
            p_smc,
            region_masks,
            prior_mean,
            prior_sd,
            sigma_x=sigma_x,
        )

    result = minimize_scalar(
        neg_log_post,
        bounds=bounds,
        method="bounded",
        options={"xatol": tol},
    )

    delta_hat = float(result.x)
    logp_hat = -float(result.fun)

    # curvature-based std estimate
    eps = 1e-3
    f_plus = -neg_log_post(delta_hat + eps)
    f_minus = -neg_log_post(delta_hat - eps)
    second_deriv = (f_plus - 2 * logp_hat + f_minus) / (eps**2)
    std = np.sqrt(-1.0 / second_deriv) if second_deriv < 0 else np.nan

    return {
        "delta_hat": delta_hat,
        "std": float(std),
        "success": bool(result.success),
        "log_posterior": logp_hat,
        "nfev": int(result.nfev),
    }
