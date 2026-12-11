#!/usr/bin/env python3
"""Joint LMC-SMC fit of the OGLE classical Cepheids, without regions (Sec. 6.3).

A cross-check of the LPV result on an independent tracer, and a test of the
model with no region selection: every Cepheid with a period, I and V inside
one period-magnitude box enters. K lines (the fundamental and first-overtone
sequences) are shared by the two galaxies, the SMC is shifted by d, the
scatter and mixing proportions are per galaxy, and a background component
uniform in W_I over the box takes the stars on neither sequence. The
likelihood is truncated to the box. The OGLE pulsation-mode labels are not
used by the fit; they are stored to compare with the fitted allocations.

Starting point: EM (``multiline.joint_em.fit_joint_em``) from parallel lines
through quantiles of W - slope * log P for several slopes; the EM fit with
the highest likelihood starts every chain. The spread of d over the EM starts
is stored (they must agree for the fit to be called region-free).

Outputs (cached; every setting is in the cache key):

* ``[cepheids] cache``: the primary posterior (periods above
  ``logp_min``), with allocation probabilities, the data and the OGLE modes.
* ``[cepheids] variants_cache``: d under alternative choices (all periods,
  quadratic term, per-sequence offsets, nu, shared scatter, box, Wesenheit
  coefficient).

Settings: ``figures_and_tables/runs.toml`` [cepheids].
Usage: python experiments/fit_cepheid_joint.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures_and_tables"))

from runconfig import load_run, sha256_file  # noqa: E402

from multiline.cache_utils import cached_computation  # noqa: E402
from multiline.cepheids import load_ogle_cepheids  # noqa: E402
from multiline.joint import JointData, fit_joint_offset, results_to_dataset  # noqa: E402
from multiline.joint_em import fit_joint_em, quantile_start  # noqa: E402

CFG = load_run("cepheids")
GALAXIES = ("lmc", "smc")
SAMPLE_NAMES = ["LMC", "SMC"]
CODE_DEPS = [
    Path("multiline/joint.py"),
    Path("multiline/joint_em.py"),
    Path("multiline/cepheids.py"),
    Path("multiline/mcmc.py"),
    Path("multiline/utils.py"),
    Path("experiments/fit_cepheid_joint.py"),
]
MODEL_KEYS = (
    "K",
    "w_coef",
    "nu",
    "sigma_mode",
    "thin",
    "box_w",
    "logp_min",
    "em_start_slopes",
    "em_max_iter",
    "em_tol",
    "logp_ref",
)


def _path(rel):
    return ROOT / rel


def primary_settings():
    """Every setting the primary fit depends on (all of it is in the cache key)."""
    return {k: CFG[k] for k in ("chains", "iters", "burnin", "seed", *MODEL_KEYS)}


def variant_settings():
    """Settings shared by the variant fits; each variant's own changes are in its spec."""
    out = {k: CFG[k] for k in ("seed", *MODEL_KEYS)}
    out.update(
        chains=CFG["variant_chains"], iters=CFG["variant_iters"], burnin=CFG["variant_burnin"]
    )
    return out


def input_fingerprint():
    """{role: "path:sha256"} of the two catalogs."""
    return {
        f"data_{g}": f"{CFG[f'data_{g}']}:{sha256_file(_path(CFG[f'data_{g}']))}" for g in GALAXIES
    }


def load_stars(inputs, w_coef, box_w, logp_min):
    """x, W, sample (0 = LMC) and OGLE mode of the stars inside the box.

    The box is ``box_w`` in W and, when ``logp_min`` is not None, periods of
    at least 10^logp_min days.
    """
    parts = []
    for s, g in enumerate(GALAXIES):
        t = load_ogle_cepheids(_path(inputs[f"data_{g}"].rsplit(":", 1)[0]), w_coef)
        m = t["w"].between(*box_w)
        if logp_min is not None:
            m &= t["x"] >= logp_min
        t = t[m]
        parts.append(
            (t["x"].to_numpy(), t["w"].to_numpy(), np.full(len(t), s), t["mode"].to_numpy())
        )
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def build_data(inputs, settings, w_coef=None, box_w=None, logp_min="config", quadratic=False):
    """The region-free model's data and the OGLE modes of its stars."""
    w_coef = settings["w_coef"] if w_coef is None else w_coef
    box_w = settings["box_w"] if box_w is None else box_w
    logp_min = settings["logp_min"] if logp_min == "config" else logp_min
    x, y, sample, mode = load_stars(inputs, w_coef, box_w, logp_min)
    K = settings["K"]
    data = JointData(
        y,
        x,
        0.0,
        0.0,
        sample,
        K=K,
        background=box_w,
        bounds=np.broadcast_to(np.asarray(box_w, float), (len(y), K, 2)),
        quadratic=quadratic,
    )
    return data, mode


def em_start(data, settings, nu=None, sigma_mode=None, box_w=None):
    """Best EM fit over the starting slopes, and d of every start.

    The EM model has straight lines; a quadratic fit starts from them
    (``box_w``: the box the data were built with, the configured one by
    default).
    """
    box_w = settings["box_w"] if box_w is None else box_w
    straight = data
    if data.quadratic:
        straight = JointData(
            data.y,
            data.x,
            0.0,
            0.0,
            data.sample,
            K=data.K,
            background=box_w,
            bounds=np.broadcast_to(np.asarray(box_w, float), (data.n, data.K, 2)),
        )
    fits = [
        fit_joint_em(
            straight,
            quantile_start(straight, slope),
            nu=settings["nu"] if nu is None else nu,
            sigma_mode=settings["sigma_mode"] if sigma_mode is None else sigma_mode,
            max_iter=settings["em_max_iter"],
            tol=settings["em_tol"],
        )
        for slope in settings["em_start_slopes"]
    ]
    best = max(fits, key=lambda f: f["log_lik"])
    init = {k: best[k] for k in ("beta", "d", "sigma2", "p", "p_bg")}
    return init, np.array([f["d"][0] for f in fits]), np.array([f["log_lik"] for f in fits])


def _fit(data, init, settings, fit_kw, n_jobs):
    kw = {
        "L": 1,
        "iters": settings["iters"],
        "burnin": settings["burnin"],
        "thin": settings["thin"],
        "nu": settings["nu"],
        "sigma_mode": settings["sigma_mode"],
        "chains": settings["chains"],
        "seed": settings["seed"],
        "n_jobs": n_jobs,
    }
    kw.update(fit_kw)
    return fit_joint_offset(data, init, **kw)


@cached_computation(
    cache_dir=_path(CFG["cache"]).parent,
    cache_name=Path(CFG["cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def fit_primary(fingerprint, settings):
    """The primary region-free fit; returns an xarray Dataset."""
    data, mode = build_data(fingerprint, settings)
    init, em_d, em_ll = em_start(data, settings)
    r = _fit(data, init, settings, {}, None)
    n = np.bincount(data.sample, minlength=2)
    ds = results_to_dataset(
        r,
        SAMPLE_NAMES,
        {
            "n_lmc": int(n[0]),
            "n_smc": int(n[1]),
            "intercepts_at": "x=0",
            "cache_settings": json.dumps(settings, sort_keys=True),
            "inputs_by_role": json.dumps(fingerprint, sort_keys=True),
        },
    )
    # The stars, their OGLE modes (not used by the fit) and the EM starts.
    ds["x"] = (("observation",), data.x)
    ds["w"] = (("observation",), data.y)
    ds["galaxy"] = (("observation",), data.sample.astype(np.int64))
    ds["ogle_mode"] = (("observation",), mode.astype(str))
    ds["em_start_d"] = (("em_start",), em_d)
    ds["em_start_loglik"] = (("em_start",), em_ll)
    return ds


# [name, group, build_data kwargs, fit kwargs]; JSON (lists, no tuples).
def variant_specs():
    w0, dw = CFG["w_coef"], CFG["w_coef_delta"]
    lo, hi = CFG["box_w"]
    pad = CFG["box_w_pad"]
    return [
        ["all_periods", "period", {"logp_min": None}, {}],
        ["all_periods_quadratic", "period", {"logp_min": None, "quadratic": True}, {}],
        ["quadratic", "curvature", {"quadratic": True}, {}],
        ["per_sequence", "offsets", {}, {"offset_mode": "per_component"}],
        ["nu_low", "nu", {}, {"nu": CFG["nu_alt"][0]}],
        ["nu_high", "nu", {}, {"nu": CFG["nu_alt"][1]}],
        ["shared_sigma", "sigma_mode", {}, {"sigma_mode": "shared"}],
        ["box_wide", "box", {"box_w": [lo - pad, hi + pad]}, {}],
        ["wcoef_low", "wcoef", {"w_coef": w0 - dw}, {}],
        ["wcoef_high", "wcoef", {"w_coef": w0 + dw}, {}],
    ]


def sequence_offset_summary(d, delta, order):
    """Per-sequence offsets d + delta_k from the draws of a per-sequence fit.

    ``d`` is (chain, draw), ``delta`` (chain, draw, K) and ``order`` the
    sequences from brightest to faintest. Returns the mean and s.d. of each
    sequence's offset, each chain's means (chains that settle on different
    sequence offsets with the same mean d differ here), and the mean and s.d.
    of the brightest-minus-faintest difference from paired draws. The two
    offsets share d, so the uncertainty of their difference is not the
    quadrature of their separate uncertainties.
    """
    dk = (d[..., None] + delta)[..., order]  # (chain, draw, sequence)
    diff = dk[..., 0] - dk[..., -1]
    return {
        "offsets": dk.mean(axis=(0, 1)),
        "offsets_sd": dk.std(axis=(0, 1)),
        "offsets_chain": dk.mean(axis=1),
        "offsets_diff": float(diff.mean()),
        "offsets_diff_sd": float(diff.std(ddof=1)),
    }


def _run_variant(spec, settings, inputs):
    name, group, data_kw, fit_kw = spec
    data, _ = build_data(inputs, settings, **data_kw)
    init, em_d, _ = em_start(
        data,
        settings,
        nu=fit_kw.get("nu"),
        sigma_mode=fit_kw.get("sigma_mode"),
        box_w=data_kw.get("box_w"),
    )
    r = _fit(data, init, settings, fit_kw, 1)
    d = r["d"][..., 0]
    K = data.K
    # Per-sequence offsets d + delta_k (NaN for a shared offset), ordered by
    # brightness at the reference period so the columns mean the same
    # sequence in every variant: brightest (overtone) first.
    sequences = {
        "offsets": np.full(K, np.nan),
        "offsets_sd": np.full(K, np.nan),
        "offsets_chain": np.full((d.shape[0], K), np.nan),
        "offsets_diff": np.nan,
        "offsets_diff_sd": np.nan,
    }
    if "delta" in r:
        beta = r["beta"].mean(axis=(0, 1))
        order = np.argsort(beta[:, 0] + beta[:, 1] * settings["logp_ref"])
        sequences = sequence_offset_summary(d, r["delta"][:, :, 0, :], order)
    return {
        "name": name,
        "group": group,
        "d_mean": float(d.mean()),
        "d_sd": float(d.std(ddof=1)),
        "d_chain_means": d.mean(axis=1),
        "d_chain_sds": d.std(axis=1, ddof=1),
        "n_draws": d.shape[1],
        "n_obs_sample": np.bincount(data.sample, minlength=2),
        "em_d_range": float(np.ptp(em_d)),
        **sequences,
    }


@cached_computation(
    cache_dir=_path(CFG["variants_cache"]).parent,
    cache_name=Path(CFG["variants_cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def fit_variants(fingerprint, settings, specs):
    """d under every alternative analysis choice; returns an xarray Dataset."""
    with ProcessPoolExecutor(max_workers=CFG["variant_workers"]) as pool:
        n = len(specs)
        out = list(pool.map(_run_variant, specs, [settings] * n, [fingerprint] * n))

    def col(key):
        return np.array([o[key] for o in out])

    return xr.Dataset(
        {
            "group": (("variant",), col("group")),
            "d_mean": (("variant",), col("d_mean")),
            "d_sd": (("variant",), col("d_sd")),
            "d_chain_means": (("variant", "chain"), col("d_chain_means")),
            "d_chain_sds": (("variant", "chain"), col("d_chain_sds")),
            "n_draws": (("variant",), col("n_draws")),
            "n_obs_sample": (("variant", "sample"), col("n_obs_sample")),
            "em_d_range": (("variant",), col("em_d_range")),
            "sequence_offset": (("variant", "sequence"), col("offsets")),
            "sequence_offset_sd": (("variant", "sequence"), col("offsets_sd")),
            "sequence_offset_chain_means": (
                ("variant", "chain", "sequence"),
                col("offsets_chain"),
            ),
            # Brightest minus faintest sequence, from paired draws.
            "sequence_offset_diff": (("variant",), col("offsets_diff")),
            "sequence_offset_diff_sd": (("variant",), col("offsets_diff_sd")),
        },
        coords={
            "variant": [o["name"] for o in out],
            "chain": np.arange(settings["chains"]),
            "sample": SAMPLE_NAMES,
            "sequence": np.arange(settings["K"]),  # brightest first
        },
        attrs={
            "cache_settings": json.dumps(settings, sort_keys=True),
            "variant_specs": json.dumps(specs, sort_keys=True),
            "inputs_by_role": json.dumps(fingerprint, sort_keys=True),
        },
    )


def fit_arguments():
    """Arguments of the two cached fits (everything their cache keys depend on)."""
    fp = input_fingerprint()
    return (fp, primary_settings()), (fp, variant_settings(), variant_specs())


def main():
    primary_args, variant_args = fit_arguments()
    print("Primary region-free Cepheid fit:")
    path = fit_primary(*primary_args)
    with xr.open_dataset(path) as ds:
        d = ds["d"].values[..., 0]
        print(
            f"  d = {d.mean():.4f} +- {d.std(ddof=1):.4f} ({ds.attrs['n_lmc']} LMC, "
            f"{ds.attrs['n_smc']} SMC); EM starts: d from {float(ds['em_start_d'].min()):.4f} "
            f"to {float(ds['em_start_d'].max()):.4f}"
        )
    print("Variants:")
    vpath = fit_variants(*variant_args)
    with xr.open_dataset(vpath) as vs:
        for v in vs.variant.values:
            row = vs.sel(variant=v)
            print(f"  {v:22s} d = {float(row.d_mean):.4f} +- {float(row.d_sd):.4f}")


if __name__ == "__main__":
    main()
