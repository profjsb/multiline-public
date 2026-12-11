#!/usr/bin/env python3
"""Region-free experiment on the OGLE LPVs: does a mixture without regions find the sequences?

Every star in one period-magnitude box enters (no polygons): K lines shared
by the LMC and the SMC, one offset d, a background uniform in W over the box,
and mixing proportions per galaxy and per bin of log P (a sequence exists
only over part of the period range; ``multiline.joint.x_bin_groups``). The
likelihood is truncated to the box.

For each K, EM (``multiline.joint_em.fit_joint_em``) is run from several
starting points on a random part of the stars and scored on the rest
(held-out log-likelihood); BIC is stored as well. A fit ends when it
converges, when an update lowers the likelihood ("stalled": the M-step is
approximate under truncation) or at the iteration limit. Starting points are
parallel lines of one slope, through quantiles of W - slope * log P
("quantile") or through the most prominent peaks of its density ("peak").

The experiment asks whether the fits agree, across starts and K, on the
sequences and on d. They do not (Sec. 6.1, docs/decisions.md), which is why
the paper's fit keeps the regions.

Settings: ``figures_and_tables/runs.toml`` [lmc_smc_ungated] (catalogs and
Wesenheit coefficient from [lmc_smc]). Output: its cache.
Usage: python experiments/ungated_ogle_scan.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures_and_tables"))

from runconfig import load_run, sha256_file  # noqa: E402

from multiline.cache_utils import cached_computation  # noqa: E402
from multiline.joint import JointData, x_bin_groups  # noqa: E402
from multiline.joint_em import (  # noqa: E402
    fit_joint_em,
    held_out_loglik,
    joint_em_n_parameters,
    quantile_start,
)
from multiline.ogle import load_ogle_table  # noqa: E402

CFG = load_run("lmc_smc_ungated")
OGLE = load_run("lmc_smc")
GALAXIES = ("lmc", "smc")
START_KINDS = ("quantile", "peak")
SETTING_KEYS = (
    "box_logp",
    "box_w",
    "bin_width",
    "K",
    "start_slopes",
    "max_iter",
    "tol",
    "test_fraction",
    "seed",
)
CODE_DEPS = [
    Path("multiline/joint.py"),
    Path("multiline/joint_em.py"),
    Path("multiline/ogle.py"),
    Path("multiline/mcmc.py"),
    Path("multiline/utils.py"),
    Path("experiments/ungated_ogle_scan.py"),
]
# Histogram bin (mag), smoothing (bins) and minimum prominence (in log(1 +
# count)) of the density peaks that the "peak" starts go through.
PEAK_BIN, PEAK_SMOOTH, PEAK_PROMINENCE = 0.02, 2.0, 0.05
PEAK_SIGMA2 = 0.015  # starting scatter (mag^2) of the "peak" starts


def scan_settings():
    """Every setting the scan depends on (all of it is in the cache key)."""
    out = {k: CFG[k] for k in SETTING_KEYS}
    out.update(w_coef=OGLE["w_coef"], nu=OGLE["nu"], sigma_mode=OGLE["sigma_mode"])
    return out


def input_fingerprint():
    """{role: "path:sha256"} of the two catalogs."""
    return {
        f"data_{g}": f"{OGLE[f'data_{g}']}:{sha256_file(ROOT / OGLE[f'data_{g}'])}"
        for g in GALAXIES
    }


def load_box(inputs, settings):
    """x, W, sigma_W and sample (0 = LMC) of every star inside the box."""
    (x_lo, x_hi), (w_lo, w_hi) = settings["box_logp"], settings["box_w"]
    parts = []
    for s, g in enumerate(GALAXIES):
        t = load_ogle_table(ROOT / inputs[f"data_{g}"].rsplit(":", 1)[0], settings["w_coef"])
        t = t[t["x"].between(x_lo, x_hi) & t["w"].between(w_lo, w_hi)]
        cols = [t[c].to_numpy() for c in ("x", "w", "sigma_w")]
        parts.append((*cols, np.full(len(t), s)))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def make_data(x, y, sy, sample, K, settings):
    """The ungated model's data: background and truncation over the box, binned weights."""
    box_w = settings["box_w"]
    x_lo, x_hi = settings["box_logp"]
    width = settings["bin_width"]
    edges = np.arange(x_lo + width, x_hi - 1e-9, width)
    return JointData(
        y,
        x,
        0.0,
        sy,
        sample,
        K=K,
        background=box_w,
        bounds=np.broadcast_to(np.asarray(box_w, float), (len(y), K, 2)),
        weight_group=x_bin_groups(x, sample, edges),
    )


def peak_start(data, slope):
    """Parallel lines through the K most prominent density peaks of y - slope * x.

    Peaks of the smoothed histogram of the reference sample; if there are
    fewer than K, the remaining lines go through the quantile-start
    intercepts farthest from the peaks.
    """
    K = data.K
    start = quantile_start(data, slope)
    u = (data.y - slope * data.x)[data.sample == 0]
    edges = np.arange(u.min(), u.max() + PEAK_BIN, PEAK_BIN)
    counts = np.histogram(u, edges)[0].astype(float)
    idx, prop = find_peaks(
        np.log1p(gaussian_filter1d(counts, PEAK_SMOOTH)), prominence=PEAK_PROMINENCE
    )
    top = idx[np.argsort(-prop["prominences"], kind="stable")][:K]
    a = 0.5 * (edges[top] + edges[top + 1])
    if len(a) < K:
        rest = start["beta"][:, 0]
        if len(a):
            rest = rest[
                np.argsort(-np.min(np.abs(rest[:, None] - a[None, :]), axis=1), kind="stable")
            ]
        a = np.concatenate([a, rest[: K - len(a)]])
    start["beta"] = np.column_stack([np.sort(a), np.full(K, float(slope))])
    start["sigma2"] = np.full(K, PEAK_SIGMA2)
    return start


def weights_for(fit, train, G):
    """The fit's mixing proportions (lines, background) for data with G weight groups.

    A data set's number of weight groups is its highest occupied group plus
    one, so the training and held-out stars can differ in it. A group with
    no training star (inside or beyond the training data's range) gets equal
    weights for the lines and the background: the fit says nothing about it.
    """
    K = fit["p"].shape[1]
    rows = max(G, train.G)
    p = np.full((rows, K), 1.0 / (K + 1))
    p_bg = np.full(rows, 1.0 / (K + 1))
    seen = np.flatnonzero(np.bincount(train.wgroup, minlength=train.G) > 0)
    p[seen], p_bg[seen] = fit["p"][seen], fit["p_bg"][seen]
    return p[:G], p_bg[:G]


def split_mask(n, settings):
    """True for the held-out stars (the same split for every fit)."""
    return np.random.default_rng(settings["seed"]).random(n) < settings["test_fraction"]


def _one(job):
    K, kind, slope, inputs, settings = job
    x, y, sy, sample = load_box(inputs, settings)
    test = split_mask(len(y), settings)
    train = make_data(x[~test], y[~test], sy[~test], sample[~test], K, settings)
    held = make_data(x[test], y[test], sy[test], sample[test], K, settings)
    start = quantile_start(train, slope) if kind == "quantile" else peak_start(train, slope)
    fit = fit_joint_em(
        train,
        start,
        nu=settings["nu"],
        sigma_mode=settings["sigma_mode"],
        max_iter=settings["max_iter"],
        tol=settings["tol"],
    )
    n_par = joint_em_n_parameters(train, settings["sigma_mode"])
    p, p_bg = weights_for(fit, train, held.G)
    return {
        "K": K,
        "kind": kind,
        "slope0": slope,
        "train_ll": fit["log_lik"],
        "test_ll": held_out_loglik(held, {**fit, "p": p, "p_bg": p_bg}, settings["nu"]),
        "n_par": n_par,
        "bic": -2 * fit["log_lik"] + n_par * np.log(train.n),
        "d": float(fit["d"][0]),
        "n_iter": fit["n_iter"],
        "converged": bool(fit["converged"]),
        "stalled": bool(fit["stalled"]),
        "beta": fit["beta"],
        "sigma2": fit["sigma2"],
        # Expected number of training stars per line, and in the background.
        "n_line": fit["resp"][:, :K].sum(axis=0),
        "n_background": float(fit["resp"][:, K].sum()),
        "n_train": train.n,
        "n_test": held.n,
        "n_sample": np.bincount(sample, minlength=2),
    }


@cached_computation(
    cache_dir=(ROOT / CFG["cache"]).parent,
    cache_name=Path(CFG["cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def run_scan(fingerprint, settings):
    """EM fits for every K, start kind and start slope; returns an xarray Dataset."""
    jobs = [
        (K, kind, slope, fingerprint, settings)
        for K in settings["K"]
        for kind in START_KINDS
        for slope in settings["start_slopes"]
    ]
    with ProcessPoolExecutor(max_workers=CFG["workers"]) as pool:
        out = list(pool.map(_one, jobs))
    k_max = max(settings["K"])

    def padded(key, shape):
        arr = np.full((len(out), *shape), np.nan)
        for i, o in enumerate(out):
            arr[i, ..., : o["K"]] = o[key]
        return arr

    beta = np.full((len(out), k_max, 2), np.nan)
    for i, o in enumerate(out):
        beta[i, : o["K"]] = o["beta"]

    def scalar(key):
        return ("fit",), np.array([o[key] for o in out])

    return xr.Dataset(
        {
            **{k: scalar(k) for k in ("K", "kind", "slope0", "train_ll", "test_ll", "n_par")},
            **{k: scalar(k) for k in ("bic", "d", "n_iter", "converged", "stalled")},
            "n_background": scalar("n_background"),
            "intercept": (("fit", "component"), beta[..., 0]),  # at x = 0
            "slope": (("fit", "component"), beta[..., 1]),
            "sigma2": (("fit", "sample", "component"), padded("sigma2", (2, k_max))),
            "n_line": (("fit", "component"), padded("n_line", (k_max,))),
        },
        coords={
            "fit": np.arange(len(out)),
            "component": np.arange(k_max),
            "sample": ["LMC", "SMC"],
        },
        attrs={
            "n_lmc": int(out[0]["n_sample"][0]),
            "n_smc": int(out[0]["n_sample"][1]),
            "n_train": int(out[0]["n_train"]),
            "n_test": int(out[0]["n_test"]),
            "intercepts_at": "x=0",
            "cache_settings": json.dumps(settings, sort_keys=True),
            "inputs_by_role": json.dumps(fingerprint, sort_keys=True),
        },
    )


def scan_arguments():
    """Arguments of the cached scan (everything its cache key depends on)."""
    return input_fingerprint(), scan_settings()


def main():
    path = run_scan(*scan_arguments())
    with xr.open_dataset(path) as ds:
        print(f"{ds.attrs['n_lmc']} LMC and {ds.attrs['n_smc']} SMC stars in the box")
        for i in np.argsort(ds["K"].values, kind="stable"):
            row = ds.isel(fit=i)
            print(
                f"  K={int(row.K):2d} {str(row.kind.values):8s} slope0={float(row.slope0):.1f} "
                f"iters={int(row.n_iter):4d}{'*' if bool(row.stalled) else ' '} "
                f"train={float(row.train_ll):.1f} "
                f"held-out={float(row.test_ll):.1f} BIC={float(row.bic):.0f} d={float(row.d):.4f}"
            )


if __name__ == "__main__":
    main()
