#!/usr/bin/env python3
"""Joint LMC-SMC fit of the OGLE long-period-variable sequences (Sec. 6.1).

One model for both galaxies (``multiline.joint.fit_joint_offset``): every
sequence k has one line shared by the LMC and the SMC, the SMC is shifted by
an offset, and the intrinsic scatter and mixing proportions are per galaxy.
Stars enter the analysis only inside the region polygons, so the likelihood
is truncated to each region's slice of W.

The primary fit gives every sequence its own offset d + delta_k, with
delta_k ~ N(0, tau^2) (``offset_mode = "per_component"``): d is the mean
offset of the sequences and its posterior width includes their spread tau.
The variants use one offset for all sequences (``variant_offset_mode =
"shared"``), whose statistical error (about 0.002 mag) is small enough to
measure the shift each analysis choice causes.

Outputs (cached; refit only when data, regions, settings or code change).
Every setting a fit depends on is an argument of the cached function, so it
is part of the cache key: the model settings (K, w_coef, nu, sigma_mode,
thin, offset_mode), the run lengths and seed, and for the variants the full
specification of each variant (so changing polygon_scale, nu_alt, logp_trim
or w_coef_delta in runs.toml refits):

* ``[lmc_smc] cache``: the primary posterior (Table 2, Fig. 6, Sec. 6.1).
* ``[lmc_smc] variants_cache``: d under the alternative analysis choices
  (Table 3): the shared-offset baseline, polygons +-10%, the agent-drawn
  regions, nu, period range, Wesenheit coefficient, shared scatter, the
  untruncated (gating only) model, oxygen-rich stars only, halves of each
  galaxy on the sky, a quadratic term, and the per-sequence-offset model on
  the oxygen-rich stars.

Settings: ``figures_and_tables/runs.toml`` [lmc_smc].
Usage: python experiments/fit_ogle_joint.py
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
from multiline.joint import (  # noqa: E402
    JointData,
    default_joint_priors,
    fit_joint_offset,
    results_to_dataset,
)
from multiline.ogle import (  # noqa: E402
    SKY_HALVES,
    load_ogle_table,
    load_polygons,
    select_in_regions,
    sky_half,
)

CFG = load_run("lmc_smc")
GALAXIES = ("lmc", "smc")
SAMPLE_NAMES = ["LMC", "SMC"]
X0 = np.log10(30.0)  # P = 30 d, where Table 2 quotes intercepts
CODE_DEPS = [
    Path("multiline/joint.py"),
    Path("multiline/ogle.py"),
    Path("multiline/mcmc.py"),
    Path("multiline/utils.py"),
    Path("experiments/fit_ogle_joint.py"),
]


MODEL_KEYS = ("K", "w_coef", "nu", "sigma_mode", "thin")
SUBSETS = ("orich", *SKY_HALVES)  # star subsets a variant may select


def _path(rel):
    return ROOT / rel


def primary_settings():
    """Every setting the primary fit depends on (all of it is in the cache key)."""
    return {k: CFG[k] for k in ("chains", "iters", "burnin", "seed", "offset_mode", *MODEL_KEYS)}


def variant_settings():
    """Settings shared by the variant fits; each variant's own changes are in its spec.

    The number of worker processes is not a setting: it does not change the
    results, so it is not part of the cache key.
    """
    out = {k: CFG[k] for k in ("seed", *MODEL_KEYS)}
    out.update(
        chains=CFG["variant_chains"],
        iters=CFG["variant_iters"],
        burnin=CFG["variant_burnin"],
        offset_mode=CFG["variant_offset_mode"],
    )
    return out


INPUT_ROLES = (
    *(f"data_{g}" for g in GALAXIES),
    *(f"regions_{g}" for g in GALAXIES),
    *(f"agent_regions_{g}" for g in GALAXIES),
    "em_lmc_cache",
    "em_smc_cache",
)


def input_fingerprint():
    """{role: "path:sha256"} for every input file (catalogs, region sets, EM starts).

    Keyed by the role a file plays (its runs.toml key), so pointing two roles
    at each other's files changes the cache key. The fits read their inputs
    through this mapping (``_input``), never from the config.
    """
    return {role: f"{CFG[role]}:{sha256_file(_path(CFG[role]))}" for role in INPUT_ROLES}


def _input(inputs, role):
    return _path(inputs[role].rsplit(":", 1)[0])


def em_init(inputs):
    """Initial state from the region EM fits (intercepts at x = 0)."""
    el = xr.open_dataset(_input(inputs, "em_lmc_cache"))
    es = xr.open_dataset(_input(inputs, "em_smc_cache"))
    beta = el["beta"].values
    sigma2 = np.vstack([el["sigma2"].values, es["sigma2"].values])
    p = np.vstack([el["p"].values, es["p"].values])
    a30 = es["beta"].values[:, 0] + es["beta"].values[:, 1] * X0 - (beta[:, 0] + beta[:, 1] * X0)
    d = float(np.median(a30))  # data-driven start, no literature value
    return {"beta": beta, "sigma2": sigma2, "p": p, "d": d}


def build_data(
    inputs,
    w_coef,
    regions="hand",
    factor=1.0,
    logp=None,
    truncate=True,
    subset=None,
    quadratic=False,
):
    """Stack both galaxies' in-region stars into a JointData.

    ``subset`` keeps part of each galaxy's catalog before the region
    selection: "orich" (OGLE spectral type O, i.e. no carbon-rich stars) or a
    half of the galaxy on the sky ("east", "west", "inner", "outer";
    ``multiline.ogle.sky_half``, medians over the galaxy's usable stars).
    ``quadratic`` adds a curvature term to every line.
    """
    if subset is not None and subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
    parts = []
    for s, g in enumerate(GALAXIES):
        t = load_ogle_table(_input(inputs, f"data_{g}"), w_coef)
        m = np.ones(len(t), bool)
        if subset == "orich":
            m &= (t["spectral_type"] == "O").to_numpy()
        elif subset is not None:
            m &= sky_half(t["ra"].to_numpy(), t["dec"].to_numpy(), subset)
        x, w, sw = (t[c].to_numpy()[m] for c in ("x", "w", "sigma_w"))
        if logp is not None:
            m = (x >= logp[0]) & (x <= logp[1])
            x, w, sw = x[m], w[m], sw[m]
        key = f"regions_{g}" if regions == "hand" else f"agent_regions_{g}"
        polys = load_polygons(_input(inputs, key))
        keep, b, gate = select_in_regions(x, w, polys, factor)
        parts.append((x[keep], w[keep], sw[keep], np.full(keep.sum(), s), b, gate))
    x, y, sy, sample, b, gate = (np.concatenate([p[i] for p in parts]) for i in range(6))
    return JointData(
        y, x, 0.0, sy, sample, gate=gate, bounds=b if truncate else None, quadratic=quadratic
    )


# Each variant changes one analysis choice relative to the primary fit.
# [name, budget group, build_data kwargs, fit kwargs]. The specs are an
# argument of ``fit_variants`` (so they are in its cache key) and are stored
# as JSON in the cache, hence lists rather than tuples.
def variant_specs():
    w0, dw = CFG["w_coef"], CFG["w_coef_delta"]
    lo, hi = CFG["logp_trim"]
    hier = {
        "offset_mode": "per_component",
        "iters": CFG["hier_variant_iters"],
        "burnin": CFG["hier_variant_burnin"],
    }
    return [
        # The same data as the primary fit with one offset for all sequences:
        # the reference the other shared-offset variants are compared with.
        ["shared_offset", "baseline", {}, {}],
        ["polygons_narrow", "polygons", {"factor": 1 - CFG["polygon_scale"]}, {}],
        ["polygons_wide", "polygons", {"factor": 1 + CFG["polygon_scale"]}, {}],
        ["agent_regions", "regions", {"regions": "agent"}, {}],
        ["nu_low", "nu", {}, {"nu": CFG["nu_alt"][0]}],
        ["nu_high", "nu", {}, {"nu": CFG["nu_alt"][1]}],
        ["period_trim", "period", {"logp": [lo, hi]}, {}],
        ["wcoef_low", "wcoef", {"w_coef": w0 - dw}, {}],
        ["wcoef_high", "wcoef", {"w_coef": w0 + dw}, {}],
        ["shared_sigma", "sigma_mode", {}, {"sigma_mode": "shared"}],
        ["no_truncation", "robustness", {"truncate": False}, {}],
        ["orich", "population", {"subset": "orich"}, {}],
        *([f"sky_{half}", "sky", {"subset": half}, {}] for half in SKY_HALVES),
        ["quadratic", "curvature", {"quadratic": True}, {}],
        # Per-sequence offsets without the carbon-rich stars: does their
        # spread (tau) come from the carbon stars?
        ["hier_orich", "hier", {"subset": "orich"}, hier],
        # The primary model with the half-Cauchy scale of tau halved / doubled.
        *(
            [f"hier_tau_prior_{name}", "hier_prior", {}, {**hier, "tau_scale_factor": factor}]
            for name, factor in zip(("low", "high"), CFG["tau_scale_factors"], strict=True)
        ),
    ]


def _fit(data, init, settings, fit_kw, n_jobs):
    """One joint fit; ``fit_kw`` overrides the model settings (a variant's change).

    ``tau_scale_factor`` in ``fit_kw`` multiplies the default half-Cauchy
    scale of tau (per-sequence offsets only).
    """
    kw = {
        "L": 1,
        "iters": settings["iters"],
        "burnin": settings["burnin"],
        "thin": settings["thin"],
        "nu": settings["nu"],
        "sigma_mode": settings["sigma_mode"],
        "offset_mode": settings["offset_mode"],
        "chains": settings["chains"],
        "seed": settings["seed"],
        "n_jobs": n_jobs,
    }
    kw.update(fit_kw)
    factor = kw.pop("tau_scale_factor", None)
    if factor is not None:
        kw["priors"] = {"tau_scale": tau_prior_scale(data) * factor}
    return fit_joint_offset(data, init, **kw)


def tau_prior_scale(data):
    """Default half-Cauchy scale of tau, the spread of the per-sequence offsets (mag)."""
    return float(default_joint_priors(data)["tau_scale"][0])


def _check_n_lines(data, settings):
    if settings["K"] != data.K:
        raise ValueError(f"runs.toml K = {settings['K']} but the region files define {data.K}")


@cached_computation(
    cache_dir=_path(CFG["cache"]).parent,
    cache_name=Path(CFG["cache"]).stem,
    code_dependencies=CODE_DEPS,
)
def fit_primary(fingerprint, settings):
    """The primary joint fit; returns an xarray Dataset."""
    data = build_data(fingerprint, settings["w_coef"])
    _check_n_lines(data, settings)
    r = _fit(data, em_init(fingerprint), settings, {}, None)
    n = [int(np.sum(data.sample == s)) for s in range(2)]
    # input_<i> = "path:sha256", sorted by path (what the generator checks).
    attrs = {f"input_{i}": v for i, v in enumerate(sorted(fingerprint.values()))}
    attrs.update(
        {
            "n_lmc": n[0],
            "n_smc": n[1],
            "w_coef": settings["w_coef"],
            "prior_tau_scale": tau_prior_scale(data),
            "intercepts_at": "x=0",
            "cache_settings": json.dumps(settings, sort_keys=True),
            "inputs_by_role": json.dumps(fingerprint, sort_keys=True),
        }
    )
    ds = results_to_dataset(r, SAMPLE_NAMES, attrs)
    return ds.drop_vars("alloc_prob")  # 82k x K; not needed downstream


def _run_variant(spec, settings, inputs):
    name, group, data_kw, fit_kw = spec
    data = build_data(inputs, **{"w_coef": settings["w_coef"], **data_kw})
    _check_n_lines(data, settings)
    r = _fit(data, em_init(inputs), settings, fit_kw, 1)
    d = r["d"][..., 0]
    tau = r["tau"][..., 0] if "tau" in r else np.full(d.shape, np.nan)
    return {
        "name": name,
        "group": group,
        "d_mean": float(d.mean()),
        "d_sd": float(d.std(ddof=1)),
        "d_chain_means": d.mean(axis=1),
        "n_draws": d.shape[1],
        "tau_mean": float(tau.mean()),
        "tau_sd": float(tau.std(ddof=1)),
        "tau_chain_means": tau.mean(axis=1),
        "n_obs": data.n,
        "n_obs_sample": np.bincount(data.sample, minlength=2),
        "acceptance_block": float(np.nanmean(r["acceptance_block"])),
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
    names = [o["name"] for o in out]
    chains = settings["chains"]
    return xr.Dataset(
        {
            "group": (("variant",), np.array([o["group"] for o in out])),
            "d_mean": (("variant",), np.array([o["d_mean"] for o in out])),
            "d_sd": (("variant",), np.array([o["d_sd"] for o in out])),
            "d_chain_means": (("variant", "chain"), np.array([o["d_chain_means"] for o in out])),
            # Retained draws per chain (a variant may override the run length).
            "n_draws": (("variant",), np.array([o["n_draws"] for o in out])),
            # Spread of the per-sequence offsets; NaN for a shared-offset fit.
            "tau_mean": (("variant",), np.array([o["tau_mean"] for o in out])),
            "tau_sd": (("variant",), np.array([o["tau_sd"] for o in out])),
            "tau_chain_means": (
                ("variant", "chain"),
                np.array([o["tau_chain_means"] for o in out]),
            ),
            "n_obs": (("variant",), np.array([o["n_obs"] for o in out])),
            "n_obs_sample": (("variant", "sample"), np.array([o["n_obs_sample"] for o in out])),
            "acceptance_block": (("variant",), np.array([o["acceptance_block"] for o in out])),
        },
        coords={"variant": names, "chain": np.arange(chains), "sample": SAMPLE_NAMES},
        attrs={
            **{f"setting_{k}": v for k, v in settings.items()},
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
    print("Primary joint fit:")
    path = fit_primary(*primary_args)
    with xr.open_dataset(path) as ds:
        d = ds["d"].values[..., 0]
        print(
            f"  d = {d.mean():.4f} +- {d.std(ddof=1):.4f} ({ds.attrs['n_lmc']} LMC, {ds.attrs['n_smc']} SMC)"
        )
        if "tau" in ds:
            tau = ds["tau"].values[..., 0]
            dk = ds["d_component"].values[:, :, 0]
            print(f"  tau = {tau.mean():.4f} +- {tau.std(ddof=1):.4f}")
            print("  per-sequence offsets:", np.round(dk.mean(axis=(0, 1)), 3))
    print("Error-budget variants:")
    vpath = fit_variants(*variant_args)
    with xr.open_dataset(vpath) as vs:
        for v in vs.variant.values:
            row = vs.sel(variant=v)
            tau = "" if np.isnan(row.tau_mean) else f", tau = {float(row.tau_mean):.4f}"
            print(f"  {v:16s} d = {float(row.d_mean):.4f} +- {float(row.d_sd):.4f}{tau}")


if __name__ == "__main__":
    main()
