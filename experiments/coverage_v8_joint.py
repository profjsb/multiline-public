#!/usr/bin/env python3
"""Calibration of the joint offset d on simulated v8-like pairs (Sec. 6).

Each replicate draws a fresh pair with the v8 recipe
(experiments/generate_v8_datasets.py): four lines with the v8 slopes,
mixing proportions and intrinsic scatters; 350 and 250 line points with 5%
uniform background; x in [1.3, 3.3] with sigma_x = 0.005; magnitude-dependent
sigma_y from 0.01 to 0.25 mag (+-20%); dataset b offset by d = 2. Each pair is
fit exactly as Fig. 5 (``fit_joint_offset``, Student-t, per-dataset scatter),
started from the true lines with a 0.05 mag jitter (the question here is the
calibration of the posterior, not the initializer). Coverage is the fraction
of replicates whose central 68% and 95% intervals contain the true d.

A second study asks what happens when the straight-line model is wrong
([fig5_coverage_curved]): every line gets the same curvature about the middle
of the x range, and dataset b covers only the upper part of that range (two
galaxies need not populate the same periods). Each pair is fit twice: with
straight lines (misspecified) and with the quadratic term (``quadratic=True``).

Settings: figures_and_tables/runs.toml [fig5_coverage] and
[fig5_coverage_curved] (fit settings from [fig5]). Outputs: their caches.
Usage: python experiments/coverage_v8_joint.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures_and_tables"))

from runconfig import load_run  # noqa: E402

from multiline.cache_utils import cached_computation  # noqa: E402
from multiline.joint import JointData, fit_joint_offset, relabel_by_prediction  # noqa: E402

CFG = load_run("fig5_coverage")
CURVED = load_run("fig5_coverage_curved")
FIT = load_run("fig5")
FITS = ("straight", "quadratic")  # the two fits of the curved study
A = np.array([22.0, 19.5, 17.0, 20.5])
B = np.array([-2.76, -2.95, -3.47, -1.18])
P = np.array([0.256, 0.385, 0.231, 0.128])
SIG = np.array([0.061, 0.12, 0.079, 0.12])
CODE_DEPS = [
    Path("multiline/joint.py"),
    Path("multiline/mcmc.py"),
    Path("multiline/utils.py"),
    Path("experiments/coverage_v8_joint.py"),
]


def simulate_dataset(rng, intercepts, n_real, bg_frac=0.05, curvature=None, x_lo=1.3):
    """One v8-recipe dataset: (x_obs, y_obs, sigma_x, sigma_y).

    ``curvature`` = (c, x_pivot) adds c (x - x_pivot)^2 to every line;
    ``x_lo`` is the lower end of the x range (1.3 in the v8 recipe).
    """
    n_total = int(n_real / (1 - bg_frac))
    n_lines = n_total - int(n_total * bg_frac)
    counts = (n_lines * P / P.sum()).astype(int)
    k = np.repeat(np.arange(4), counts)
    x = rng.uniform(x_lo, 3.3, k.size)
    y = intercepts[k] + B[k] * x + rng.normal(0.0, SIG[k])
    if curvature is not None:
        y = y + curvature[0] * (x - curvature[1]) ** 2
    n_bg = n_total - k.size
    x = np.concatenate([x, rng.uniform(x_lo, 3.3, n_bg)])
    y = np.concatenate([y, rng.uniform(y.min(), y.max(), n_bg)])
    ynorm = (y - y.min()) / (y.max() - y.min())
    sy = (0.01 + 0.24 * ynorm) * rng.uniform(0.8, 1.2, y.size)
    sx = np.full(y.size, 0.005)
    return x + rng.normal(0, sx), y + rng.normal(0, sy), sx, sy


def _one(i, seed, settings):
    rng = np.random.default_rng([seed, i])
    d_true = settings["d_true"]
    xa, ya, sxa, sya = simulate_dataset(rng, A, 350)
    xb, yb, sxb, syb = simulate_dataset(rng, A + d_true, 250)
    data = JointData(
        np.r_[ya, yb],
        np.r_[xa, xb],
        np.r_[sxa, sxb],
        np.r_[sya, syb],
        np.r_[np.zeros(ya.size, int), np.ones(yb.size, int)],
        K=4,
    )
    init = {
        "beta": np.column_stack([A + rng.normal(0, 0.05, 4), B]),
        "d": d_true + rng.normal(0, 0.05),
        "sigma2": 0.02,
    }
    r = fit_joint_offset(
        data,
        init,
        L=1,
        iters=settings["iters"],
        burnin=settings["burnin"],
        nu=settings["nu"],
        sigma_mode=settings["sigma_mode"],
        chains=settings["chains"],
        seed=int(rng.integers(2**31)),
        n_jobs=1,
    )
    r = relabel_by_prediction(r, 2.3)
    d = r["d"][..., 0].ravel()
    q = np.percentile(d, [2.5, 16, 50, 84, 97.5])
    return d.mean(), d.std(ddof=1), q


@cached_computation(
    cache_dir=(ROOT / CFG["cache"]).parent,
    cache_name=Path(CFG["cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def run_coverage(settings):
    n = settings["n_pairs"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(_one, range(n), [settings["seed"]] * n, [settings] * n))
    mean = np.array([o[0] for o in out])
    sd = np.array([o[1] for o in out])
    q = np.array([o[2] for o in out])
    d_true = settings["d_true"]
    return xr.Dataset(
        {
            "d_mean": (("replicate",), mean),
            "d_sd": (("replicate",), sd),
            "d_quantiles": (("replicate", "quantile"), q),
        },
        coords={"replicate": np.arange(n), "quantile": [0.025, 0.16, 0.5, 0.84, 0.975]},
        attrs={
            **{f"setting_{k}": v for k, v in settings.items()},
            "coverage68": float(np.mean((q[:, 1] <= d_true) & (d_true <= q[:, 3]))),
            "coverage95": float(np.mean((q[:, 0] <= d_true) & (d_true <= q[:, 4]))),
        },
    )


def _one_curved(i, seed, settings):
    """One curved pair, fit with straight lines and with the quadratic term."""
    rng = np.random.default_rng([seed, i])
    d_true = settings["d_true"]
    curv = (settings["curvature"], settings["x_pivot"])
    xa, ya, sxa, sya = simulate_dataset(rng, A, 350, curvature=curv)
    xb, yb, sxb, syb = simulate_dataset(
        rng, A + d_true, 250, curvature=curv, x_lo=settings["x_lo_b"]
    )
    y, x = np.r_[ya, yb], np.r_[xa, xb]
    sx, sy = np.r_[sxa, sxb], np.r_[sya, syb]
    sample = np.r_[np.zeros(ya.size, int), np.ones(yb.size, int)]
    # Start at the tangent lines of the true curves (their straight part).
    init = {
        "beta": np.column_stack([A + rng.normal(0, 0.05, 4), B]),
        "d": d_true + rng.normal(0, 0.05),
        "sigma2": 0.02,
    }
    fit_seed = int(rng.integers(2**31))
    out = []
    for fit in FITS:
        quad = {"quadratic": True, "x_pivot": settings["x_pivot"]} if fit == "quadratic" else {}
        r = fit_joint_offset(
            JointData(y, x, sx, sy, sample, K=4, **quad),
            init,
            L=1,
            iters=settings["iters"],
            burnin=settings["burnin"],
            nu=settings["nu"],
            sigma_mode=settings["sigma_mode"],
            chains=settings["chains"],
            seed=fit_seed,
            n_jobs=1,
        )
        d = r["d"][..., 0].ravel()
        out.append((d.mean(), d.std(ddof=1), np.percentile(d, [2.5, 16, 50, 84, 97.5])))
    return out


@cached_computation(
    cache_dir=(ROOT / CURVED["cache"]).parent,
    cache_name=Path(CURVED["cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def run_coverage_curved(settings):
    n = settings["n_pairs"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(_one_curved, range(n), [settings["seed"]] * n, [settings] * n))
    mean = np.array([[o[f][0] for o in out] for f in range(len(FITS))])
    sd = np.array([[o[f][1] for o in out] for f in range(len(FITS))])
    q = np.array([[o[f][2] for o in out] for f in range(len(FITS))])
    d_true = settings["d_true"]
    return xr.Dataset(
        {
            "d_mean": (("fit", "replicate"), mean),
            "d_sd": (("fit", "replicate"), sd),
            "d_quantiles": (("fit", "replicate", "quantile"), q),
            "coverage68": (
                ("fit",),
                np.mean((q[..., 1] <= d_true) & (d_true <= q[..., 3]), axis=1),
            ),
            "coverage95": (
                ("fit",),
                np.mean((q[..., 0] <= d_true) & (d_true <= q[..., 4]), axis=1),
            ),
        },
        coords={
            "fit": list(FITS),
            "replicate": np.arange(n),
            "quantile": [0.025, 0.16, 0.5, 0.84, 0.975],
        },
        attrs={f"setting_{k}": v for k, v in settings.items()},
    )


def curved_settings():
    keys = ("n_pairs", "chains", "iters", "burnin", "seed", "curvature", "x_pivot", "x_lo_b")
    settings = {k: CURVED[k] for k in keys}
    settings.update({k: FIT[k] for k in ("d_true", "nu", "sigma_mode")})
    return settings


def main():
    settings = {k: CFG[k] for k in ("n_pairs", "chains", "iters", "burnin", "seed")}
    settings.update({k: FIT[k] for k in ("d_true", "nu", "sigma_mode")})
    path = run_coverage(settings)
    with xr.open_dataset(path) as ds:
        z = (ds["d_mean"].values - settings["d_true"]) / ds["d_sd"].values
        print(
            f"{settings['n_pairs']} pairs: 68% coverage {ds.attrs['coverage68']:.2f}, "
            f"95% coverage {ds.attrs['coverage95']:.2f}; "
            f"mean bias {np.mean(ds['d_mean'].values - settings['d_true']):+.4f}, "
            f"z mean {z.mean():+.2f}, z sd {z.std(ddof=1):.2f}"
        )
    settings = curved_settings()
    path = run_coverage_curved(settings)
    with xr.open_dataset(path) as ds:
        for fit in FITS:
            row = ds.sel(fit=fit)
            bias = row["d_mean"].values - settings["d_true"]
            print(
                f"curved truth, {fit} fit: 68% coverage {float(row['coverage68']):.2f}, "
                f"95% coverage {float(row['coverage95']):.2f}; mean bias {bias.mean():+.4f} "
                f"(posterior sd {row['d_sd'].values.mean():.4f})"
            )


if __name__ == "__main__":
    main()
