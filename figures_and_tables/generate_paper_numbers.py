#!/usr/bin/env python
"""Generate every number the paper reports from cached results.

Outputs (in ``writeup/generated/``):

* ``numbers.tex``     -- ``\\newcommand`` macros used throughout Distance.tex
* ``table1_rows.tex`` -- body rows of Table 1 (four-line convergence table)
* ``table2_rows.tex`` -- body rows of Table 2 (LMC/SMC joint-fit sequences)
* ``table3_rows.tex`` -- body rows of Table 3 (error budget of d)
* ``provenance.csv``  -- every macro, table and figure of the paper, with the
  code that made it and each file it was computed from (SHA-256)

Run settings come from ``figures_and_tables/runs.toml``; results come from the
caches named there. The script also checks invariants (e.g. ESS cannot exceed
the number of retained draws) and exits non-zero if any fail, unless run with
``--no-check``.

Usage::

    uv run python figures_and_tables/generate_paper_numbers.py [--outdir DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runconfig import (  # noqa: E402
    REPO_ROOT,
    configured_caches,
    data_fingerprint,
    fmt,
    fmt_int,
    load_runs,
    read_table,
    render_macros,
    require_real_caches,
    sha256_file,
    write_generated,
)

from multiline.conventions import LOG_P_REF, intercept_at  # noqa: E402
from multiline.io_utils import relabel_posterior  # noqa: E402
from multiline.judge.sims import MIN_SEPARATION  # noqa: E402

# ESS policy. ArviZ ESS can exceed the number of draws N when the chain is
# antithetic (negative lag-1 autocorrelation), but only slightly for the
# samplers used here. Any reported ESS (bulk or tail) above N * ESS_SLACK is
# treated as a broken chain or a bookkeeping error.
ESS_SLACK = 1.05
# Largest R-hat accepted for a scatter (sigma^2) of the OGLE fit; every other
# parameter must be below 1.01.
RHAT_SCATTER_MAX = 1.02

# Settings of the LMC-SMC cache written before caches recorded them (the
# library defaults at the time). Do not change: they describe a past run.
LEGACY_LMC_SMC = {"proposal_sd": 0.01, "prior_mean": 0.5, "prior_sd": 0.2}


@dataclass
class Report:
    """Accumulates macros, table fragments and invariant failures."""

    macros: dict[str, str] = field(default_factory=dict)
    tables: dict[str, str] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    # Failures that leave required macros undefined: nothing can be written,
    # with or without --no-check.
    fatal: list[str] = field(default_factory=list)
    # (kind, name) -> (section function, repo-relative files it read).
    sources: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = field(default_factory=dict)

    def check(self, ok: bool, message: str) -> None:
        if not ok:
            self.failures.append(message)


# Repo-relative paths read by the section being computed (see _section). Every
# file a section reads goes through _path, so this is its list of sources.
_READ: set[str] | None = None


def _path(rel: str) -> Path:
    path = REPO_ROOT / rel
    if _READ is not None:
        _READ.add(path.resolve().relative_to(REPO_ROOT).as_posix())
    return path


def geweke_z(samples: np.ndarray, first: float = 0.1, last: float = 0.5) -> float:
    """Geweke z-score comparing the first ``first`` and last ``last`` fractions.

    Each segment's standard error is the Monte Carlo standard error of its
    raw mean (ArviZ ``mcse(method="mean")``), which accounts for
    autocorrelation as Geweke's spectral estimate does. Returns NaN for a
    constant trace, where the statistic is undefined.
    """
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    a = samples[: int(n * first)]
    b = samples[-int(n * last) :]
    scale = max(1.0, float(np.abs(samples).max()))
    if np.std(a) <= 1e-12 * scale or np.std(b) <= 1e-12 * scale:
        return float("nan")
    se = np.hypot(mcse_mean(a), mcse_mean(b))
    return float((a.mean() - b.mean()) / se)


def ess_1d(draws: np.ndarray, method: str = "bulk") -> float:
    """ArviZ ESS for a single chain of scalar draws."""
    return float(az.ess(np.asarray(draws)[None, :], method=method))


def mcse_mean(draws: np.ndarray) -> float:
    """ArviZ Monte Carlo standard error of the mean of one chain."""
    return float(az.mcse(np.asarray(draws, dtype=float)[None, :], method="mean"))


def check_trace(rep: Report, name: str, draws: np.ndarray) -> float:
    """Check a scalar trace is finite and varies; return its bulk ESS.

    A constant trace means the sampler never moved, and ArviZ then reports
    ESS equal to the number of draws, so the ESS bound alone cannot catch it.
    """
    draws = np.asarray(draws, dtype=float)
    rep.check(bool(np.all(np.isfinite(draws))), f"{name}: non-finite draws")
    rep.check(
        float(np.std(draws)) > 1e-12 * max(1.0, float(np.abs(draws).max())),
        f"{name}: draws are constant (sampler did not move)",
    )
    ess = ess_1d(draws)
    rep.check(ess <= len(draws) * ESS_SLACK, f"{name}: ESS > retained draws")
    return ess


def swap_range(swap: np.ndarray) -> str:
    """Adjacent-pair swap acceptance range as LaTeX, or "none" for one rung."""
    if swap.size == 0:
        return "none (single rung)"
    return f"{fmt(swap.min(), 2)}--{fmt(swap.max(), 2)}"


def effective_tmax(cfg: dict) -> str:
    """Hottest temperature actually used (a single rung is t = 1)."""
    return "1" if cfg["L"] == 1 else f"{cfg['t_max']:g}"


def relabel_by_prediction(intercept: np.ndarray, slope: np.ndarray, x_ref: float):
    """Resolve label switching draw by draw.

    ``intercept`` and ``slope`` are (n_draws, K). Components are sorted in
    each draw by their predicted value at ``x_ref``, the same rule
    ``generate_figure2.sort_samples_by_slope`` uses for the plotted lines.
    """
    order = np.argsort(intercept + slope * x_ref, axis=1)
    return (np.take_along_axis(intercept, order, axis=1), np.take_along_axis(slope, order, axis=1))


def match_components(est: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hungarian matching on (intercept, slope) squared distance.

    ``est`` and ``truth`` are (K, 2) arrays of [intercept, slope].
    Returns (est_index, truth_index).
    """
    cost = ((est[:, None, :] - truth[None, :, :]) ** 2).sum(axis=-1)
    return linear_sum_assignment(cost)


# ---------------------------------------------------------------------------
# Section 4.1: two-line illustration (Figure 2)
# ---------------------------------------------------------------------------
def fig2_numbers(cfg: dict, rep: Report) -> None:
    from generate_figure2 import simulate_data

    post = xr.open_dataset(_path(cfg["cache"]), group="posterior")
    attrs = post.attrs
    n_draws = post.sizes["draw"] * post.sizes["chain"]
    iters = int(cfg["iters"])
    swap = np.array(json.loads(attrs["meta_swap_rates"]))

    rep.check(int(attrs["meta_iters"]) == iters, "fig2: cache iters != runs.toml iters")
    rep.check(int(attrs["meta_burnin"]) == cfg["burnin"], "fig2: cache burnin != runs.toml")
    rep.check(
        int(attrs["meta_swap_every"]) == cfg["swap_every"], "fig2: cache swap_every != runs.toml"
    )
    rep.check(int(attrs["meta_L"]) == cfg["L"], "fig2: cache L != runs.toml L")
    rep.check(float(attrs["meta_t_max"]) == cfg["t_max"], "fig2: cache t_max != runs.toml t_max")
    rep.check(int(attrs["meta_seed"]) == cfg["mcmc_seed"], "fig2: cache seed != runs.toml seed")
    rep.check(post.sizes["chain"] == 1, "fig2: expected one chain")
    rep.check(int(attrs.get("thin", 1)) == 1, "fig2: expected no thinning")
    rep.check(len(range(cfg["burnin"], iters)) == n_draws, "fig2: iters - burnin != retained draws")
    rep.check(len(swap) == cfg["L"] - 1, "fig2: one swap rate per adjacent rung pair")
    rep.check(bool(np.all(np.isfinite(swap))), "fig2: a rung pair was never attempted")
    rep.check(int(attrs["data_n_obs"]) == cfg["n"], "fig2: cache n_obs != runs.toml n")
    rep.check(
        int(attrs["K"]) == cfg["K"] == post.sizes["component"], "fig2: cache K != runs.toml K"
    )

    data = simulate_data(n=cfg["n"], rseed=cfg["data_seed"])
    obs = xr.open_dataset(_path(cfg["cache"]), group="observed_data")
    rep.check(
        obs.sizes["observation"] == cfg["n"]
        # Tight tolerance, not bit equality: libm differs across platforms.
        and np.allclose(obs["x_obs"].values, data["X_matrix"][:, 1], rtol=1e-9, atol=1e-12)
        and np.allclose(obs["y_obs"].values, data["data"]["y"], rtol=1e-9, atol=1e-12),
        "fig2: cache was fitted to different data than runs.toml data_seed/n simulate",
    )
    truth = np.column_stack([data["pars"]["a_scaled"], data["pars"]["b_scaled"]])
    # Relabel each draw before averaging, exactly as Figure 2 does.
    k = post.sizes["component"]
    a_draws, b_draws = relabel_by_prediction(
        post["intercept"].values.reshape(-1, k),
        post["slope"].values.reshape(-1, k),
        float(np.median(data["X_matrix"][:, 1])),
    )
    for j in range(k):
        check_trace(rep, f"fig2: intercept[{j}]", a_draws[:, j])
        check_trace(rep, f"fig2: slope[{j}]", b_draws[:, j])
    est = np.column_stack([a_draws.mean(axis=0), b_draws.mean(axis=0)])
    ei, ti = match_components(est, truth)
    max_err = float(np.abs(est[ei] - truth[ti]).max())
    rep.check(max_err < 0.05, f"fig2: posterior means miss truth by {max_err:.3f} (> 0.05)")

    m = rep.macros
    m["figTwoN"] = fmt_int(cfg["n"])
    m["figTwoIters"] = fmt_int(iters)
    m["figTwoRungs"] = str(cfg["L"])
    m["figTwoTmax"] = effective_tmax(cfg)
    m["figTwoBurnin"] = fmt_int(cfg["burnin"])
    m["figTwoDraws"] = fmt_int(n_draws)
    m["figTwoSwapRange"] = swap_range(swap)
    m["figTwoMaxErr"] = fmt(max_err, 3)


# ---------------------------------------------------------------------------
# Section 5: four-line example (Figures 3-4, Table 1)
# ---------------------------------------------------------------------------
def fig34_numbers(cfg: dict, rep: Report) -> None:
    data = pd.read_csv(_path(cfg["data"]))
    truth = pd.read_csv(_path(cfg["truth"]))
    # netCDF4 engine: CI's h5netcdf/HDF5 build cannot read these dimension scales.
    idata = az.from_netcdf(_path(cfg["cache"]), engine="netcdf4")
    # Draw-by-draw y(x_med) ordering, as Figs. 3-4 use (chain axis kept).
    post = relabel_posterior(idata.posterior, float(np.median(data["log_period_obs"])))
    attrs = post.attrs

    n_chains = post.sizes["chain"]
    n_draws = post.sizes["draw"] * n_chains
    iters = int(cfg["iters"])
    swap = np.array(json.loads(attrs["meta_swap_rates"]))  # (chains, L - 1)
    for key in ("iters", "burnin", "thin", "chains", "L", "swap_every"):
        rep.check(int(attrs[f"meta_{key}"]) == cfg[key], f"fig3_4: cache {key} != runs.toml")
    rep.check(float(attrs["meta_t_max"]) == cfg["t_max"], "fig3_4: cache t_max != runs.toml")
    rep.check(int(attrs["meta_seed"]) == cfg["mcmc_seed"], "fig3_4: cache seed != runs.toml")
    rep.check(n_chains == cfg["chains"], "fig3_4: stored chains != runs.toml chains")
    per_chain = len(range(cfg["burnin"], iters, cfg["thin"]))
    rep.check(post.sizes["draw"] == per_chain, "fig3_4: draws per chain != burnin/thin bookkeeping")
    swap = swap.reshape(n_chains, -1)
    rep.check(swap.shape == (n_chains, cfg["L"] - 1), "fig3_4: swap rates shape")
    rep.check(bool(np.all(np.isfinite(swap))), "fig3_4: a rung pair was never attempted")
    rep.check(abs(truth["p"].sum() - 1.0) < 1e-9, "fig3_4: true mixing proportions != 1")
    rep.check(float(attrs["meta_nu"]) == cfg["nu"], "fig3_4: MCMC cache nu != runs.toml nu")
    rep.check(int(attrs["data_n_obs"]) == len(data), "fig3_4: MCMC cache n_obs != data rows")
    with xr.open_dataset(_path(cfg["em_cache"])) as em:
        rep.check(float(em.attrs["meta_nu"]) == cfg["nu"], "fig3_4: EM cache nu != runs.toml nu")
        rep.check(
            int(em.attrs["meta_n_starts"]) == cfg["em_n_starts"],
            "fig3_4: EM cache n_starts != runs.toml em_n_starts",
        )
        rep.check(
            int(em.attrs.get("meta_maxiter", -1)) == cfg["em_maxiter"],
            "fig3_4: EM cache maxiter != runs.toml em_maxiter",
        )
        rep.check(int(em.attrs["data_n_obs"]) == len(data), "fig3_4: EM cache n_obs != data rows")

    # --- parameter recovery (Hungarian matching on intercept/slope) ---
    est_a = post["intercept"].mean(("chain", "draw")).values
    est_b = post["slope"].mean(("chain", "draw")).values
    est_s = np.sqrt(post["sigma2"]).mean(("chain", "draw")).values  # posterior mean of sigma
    est_p = post["p"].mean(("chain", "draw")).values
    ei, ti = match_components(np.column_stack([est_a, est_b]), truth[["a", "b"]].to_numpy())
    mae = {
        "Intercept": np.abs(est_a[ei] - truth["a"].to_numpy()[ti]).mean(),
        "Slope": np.abs(est_b[ei] - truth["b"].to_numpy()[ti]).mean(),
        "Sigma": np.abs(est_s[ei] - truth["sigma_intrinsic"].to_numpy()[ti]).mean(),
        "Mix": np.abs(est_p[ei] - truth["p"].to_numpy()[ti]).mean(),
    }
    for var in ("intercept", "slope", "sigma2", "p"):
        sd = post[var].std(("chain", "draw")).values
        rep.check(
            bool(np.all(sd > 1e-12 * np.abs(post[var].mean(("chain", "draw")).values).max())),
            f"fig3_4: {var} draws are constant (sampler did not update {var})",
        )
    sd_a = post["intercept"].std(("chain", "draw")).values.mean()
    sd_b = post["slope"].std(("chain", "draw")).values.mean()

    # --- convergence diagnostics ---
    rows = []
    min_bulk = np.inf
    groups = [
        ("Intercept", "intercept", True, mae["Intercept"], " mag"),
        ("Slope", "slope", True, mae["Slope"], ""),
        ("$\\sigma^2$ (variance)", "sigma2", True, None, ""),
        ("Mixing $\\vp$", "p", True, mae["Mix"], ""),
    ]
    geweke_max = {}
    for label, var, tail, mae_val, unit in groups:
        bulk = az.ess(post, var_names=[var], method="bulk")[var].values
        min_bulk = min(min_bulk, bulk.min())
        # Geweke within each chain (not across concatenated chains).
        per = post[var].values.reshape(n_chains, post.sizes["draw"], -1)
        scores = np.array(
            [abs(geweke_z(per[c, :, k])) for c in range(n_chains) for k in range(per.shape[2])]
        )
        rep.check(
            bool(np.all(np.isfinite(scores))), f"fig3_4: Geweke undefined for some {var} trace"
        )
        gz = float(scores[np.isfinite(scores)].max()) if np.isfinite(scores).any() else np.nan
        geweke_max[var] = gz
        gz_str = "---" if np.isnan(gz) else f"{gz:.2f}"
        rep.check(bulk.max() <= n_draws * ESS_SLACK, f"fig3_4: bulk ESS({var}) > retained draws")
        tail_str = "---"
        if tail:
            tl = az.ess(post, var_names=[var], method="tail")[var].values
            rep.check(tl.max() <= n_draws * ESS_SLACK, f"fig3_4: tail ESS({var}) > retained draws")
            tail_str = f"{tl.min():.0f} / {tl.mean():.0f}"
        mae_str = "---" if mae_val is None else f"{mae_val:.3f}{unit}"
        rows.append(
            f"    {label} & {bulk.min():.0f} / {bulk.mean():.0f} & {tail_str} & "
            f"{gz_str} & {mae_str} \\\\"
        )
    rows.append(f"    $\\sigma$ (scatter) & --- & --- & --- & {mae['Sigma']:.3f} mag \\\\")
    rhat = max(
        float(az.rhat(post, var_names=[v])[v].max()) for v in ("intercept", "slope", "sigma2", "p")
    )
    rep.check(rhat < 1.01, f"fig3_4: max rank-normalized R-hat {rhat:.3f} >= 1.01")
    rep.tables["table1_rows.tex"] = "\n".join(rows) + "\n"

    sig_y = data["sigma_y"].to_numpy()
    m = rep.macros
    m["fourN"] = fmt_int(len(data))
    m["fourBgPct"] = f"{100 * data['is_background'].mean():.0f}"
    m["fourSigIntMin"] = fmt(truth["sigma_intrinsic"].min(), 3)
    m["fourSigIntMax"] = fmt(truth["sigma_intrinsic"].max(), 2)
    m["fourSigYMin"] = fmt(sig_y.min(), 3)
    m["fourSigYMax"] = fmt(sig_y.max(), 2)
    m["fourTrueP"] = ", ".join(f"{v:.3f}" for v in sorted(truth["p"], reverse=True))
    m["fourNu"] = f"{cfg['nu']:g}"
    m["fourEMStarts"] = str(cfg["em_n_starts"])
    m["fourIters"] = fmt_int(iters)
    m["fourRungs"] = str(cfg["L"])
    m["fourBurnin"] = fmt_int(cfg["burnin"])
    m["fourDraws"] = fmt_int(n_draws)
    m["fourThinNote"] = "no thinning" if cfg["thin"] == 1 else f"thinned by {cfg['thin']}"
    m["fourChains"] = str(n_chains)
    m["fourTmax"] = effective_tmax(cfg)
    m["fourSwapRange"] = swap_range(swap)
    m["fourRhatMax"] = fmt(rhat, 3)
    m["fourMinBulkESS"] = fmt_int(round(min_bulk))
    m["fourMAEIntercept"] = fmt(mae["Intercept"], 3)
    m["fourMAESlope"] = fmt(mae["Slope"], 3)
    m["fourMAESigma"] = fmt(mae["Sigma"], 3)
    m["fourMAEMix"] = fmt(mae["Mix"], 3)
    m["fourSDIntercept"] = fmt(sd_a, 3)
    m["fourSDSlope"] = fmt(sd_b, 3)
    m["fourGewekeIntercept"] = (
        "---" if np.isnan(geweke_max["intercept"]) else fmt(geweke_max["intercept"], 2)
    )
    m["fourGewekeSlope"] = "---" if np.isnan(geweke_max["slope"]) else fmt(geweke_max["slope"], 2)
    m["fourGewekeSigma"] = "---" if np.isnan(geweke_max["sigma2"]) else fmt(geweke_max["sigma2"], 2)
    m["fourGewekeMix"] = "---" if np.isnan(geweke_max["p"]) else fmt(geweke_max["p"], 2)


# ---------------------------------------------------------------------------
# Joint offset fits (multiline.joint): shared helpers
# ---------------------------------------------------------------------------
def chain_ess_rhat(draws: np.ndarray) -> tuple[float, float]:
    """Bulk ESS and rank-normalized R-hat of a (chains, draws) scalar trace."""
    x = np.asarray(draws, dtype=float)
    return float(az.ess(x)), float(az.rhat(x))


VARIANT_RHAT_MAX = 1.05  # 2 short chains per variant


def variant_rhat(chain_means: np.ndarray, pooled_sd: np.ndarray, n: int) -> np.ndarray:
    """Classical R-hat per variant from stored moments.

    ``chain_means`` (V, m), ``pooled_sd`` (V,) is the s.d. (ddof=1) of all
    m*n retained draws, ``n`` the retained draws per chain. The total sum of
    squares splits as (mn-1)T = m(n-1)W + n(m-1)var(means), which recovers the
    within-chain variance W; then var+ = (n-1)/n W + var(means) and
    R-hat = sqrt(var+ / W). Chains stuck at different values give W ~= 0.
    """
    m = chain_means.shape[1]
    var_means = chain_means.var(axis=1, ddof=1)
    within = ((m * n - 1) * pooled_sd**2 - n * (m - 1) * var_means) / (m * (n - 1))
    var_plus = (n - 1) / n * within + var_means
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(within > 0, np.sqrt(var_plus / within), np.inf)


def check_settings(rep: Report, name: str, attrs: dict, expected: dict) -> None:
    """Each ``setting_<key>`` attribute of a joint cache equals runs.toml."""
    for key, val in expected.items():
        got = attrs.get(f"setting_{key}")
        if key == "nu" and (val is None or val == 0):
            # Gaussian errors: runs.toml says 0; the joint fit stores "none",
            # the coverage study stores 0. A missing attribute fails.
            ok = got is not None and (str(got).lower() == "none" or str(got) in ("0", "0.0"))
        elif isinstance(val, str):
            ok = str(got) == val
        elif isinstance(val, (bool, int, np.integer)):
            # Seeds, counts: exact (np.isclose would accept seed + 1).
            ok = got is not None and float(got).is_integer() and int(got) == int(val)
        else:
            ok = got is not None and np.isclose(float(got), float(val), rtol=1e-12, atol=0)
        rep.check(ok, f"{name}: cache setting {key} ({got}) != runs.toml ({val})")


def load_experiment(name: str, **config):
    """Import experiments/<name>.py (it reads runs.toml and runs no fit).

    ``config`` replaces module-level settings tables (``CFG=...``), so the
    script builds its fit arguments from the tables this generator was given.
    """
    path = REPO_ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_paper_numbers_{name}", path)
    module = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    for key, value in config.items():
        setattr(module, key, value)
    return module


def check_stored_arguments(rep: Report, name: str, attrs: dict, script: str, **expected) -> None:
    """The arguments stored with a cached fit equal those its script builds now.

    A cache made with other settings (a variant's specification, a prior
    scale, an input file) must be refit, not relabelled with the new ones.
    """
    for key, value in expected.items():
        stored = attrs.get(key)
        ok = stored is not None and json.loads(stored) == json.loads(json.dumps(value))
        rep.check(ok, f"{name}: stored {key} != the current settings; rerun {script}")


def n_stored(iters: int, burnin: int, thin: int) -> int:
    """Draws kept per chain: iteration i is stored if i >= burnin and (i - burnin) % thin == 0."""
    return len(range(burnin, iters, thin))


# ---------------------------------------------------------------------------
# Section 6.1: simulated two-sample distance modulus (Figure 5)
# ---------------------------------------------------------------------------
def fig5_numbers(cfg: dict, cov: dict, curved: dict, rep: Report) -> None:
    ds = xr.open_dataset(_path(cfg["cache"]))
    d2 = ds["d"].values[..., 0]
    d = d2.ravel()
    a = ds.attrs
    check_settings(
        rep,
        "fig5",
        a,
        {k: cfg[k] for k in ("iters", "burnin", "thin", "chains", "nu", "sigma_mode", "seed")}
        | {"L": cfg["n_temperatures"]},
    )
    rep.check(
        d2.shape == (cfg["chains"], n_stored(cfg["iters"], cfg["burnin"], cfg["thin"])),
        "fig5: draw count != chains x stored iterations",
    )
    # true_d is set from runs.toml by the fit; compare exactly.
    rep.check(float(a["true_d"]) == cfg["d_true"], "fig5: true d mismatch")
    # d_true must be what the two truth tables imply: same slopes, and every
    # intercept of sample b offset by d_true from sample a.
    ta = read_table(_path(cfg["truth_a"]))
    tb = read_table(_path(cfg["truth_b"]))
    rep.check(
        np.allclose(ta["b"], tb["b"]) and np.allclose(tb["a"] - ta["a"], cfg["d_true"]),
        "fig5: d_true does not match the v8 truth tables",
    )
    rep.check(ds.sizes["component"] == cfg["K"], "fig5: cache K != runs.toml K")
    check_trace(rep, "fig5: d", d)
    ess, rhat = chain_ess_rhat(d2)
    rep.check(ess <= d.size * ESS_SLACK, "fig5: ESS > retained draws")
    rep.check(rhat < 1.01, f"fig5: R-hat(d) {rhat:.3f} >= 1.01")

    da = read_table(_path(cfg["data_a"]))
    db = read_table(_path(cfg["data_b"]))
    # Sample sizes recorded by the fit must match the configured data files.
    rep.check(int(a["n_dataset1"]) == len(da), "fig5: cache n_dataset1 != data_a rows")
    rep.check(int(a["n_dataset2"]) == len(db), "fig5: cache n_dataset2 != data_b rows")
    # The fit records a fingerprint of the stacked observations and hashes of
    # the truth tables (experiments/fit_v8_joint.py); new data with the same
    # row count must not pass.
    cols = ["log_period_obs", "abs_magnitude_obs", "sigma_x", "sigma_y"]
    xs, ys, sxs, sys_ = (np.concatenate([f[c].to_numpy(float) for f in (da, db)]) for c in cols)
    # read_table parses floats exactly, so the fingerprint is portable.
    rep.check(
        a.get("input_data_fingerprint") == data_fingerprint(xs, ys, sxs, sys_),
        "fig5: v8 data changed since the joint fit; rerun experiments/fit_v8_joint.py",
    )
    for t in ("truth_a", "truth_b"):
        rep.check(
            a.get(f"input_{t}") == sha256_file(_path(cfg[t])),
            f"fig5: {cfg[t]} changed since the joint fit; rerun experiments/fit_v8_joint.py",
        )
    lo, hi = np.percentile(d, [2.5, 97.5])
    m = rep.macros
    m["fiveNa"] = fmt_int(len(da))
    m["fiveNb"] = fmt_int(len(db))
    m["fiveBgPct"] = (
        f"{100 * (da['is_background'].sum() + db['is_background'].sum()) / (len(da) + len(db)):.0f}"
    )
    m["fiveDTrue"] = fmt(cfg["d_true"], 3)
    m["fiveChains"] = str(cfg["chains"])
    m["fiveIters"] = fmt_int(cfg["iters"])
    m["fiveBurnin"] = fmt_int(cfg["burnin"])
    m["fiveDraws"] = fmt_int(d.size)
    m["fiveRungs"] = str(cfg["n_temperatures"])
    m["fiveNu"] = f"{cfg['nu']:g}"
    m["fiveESS"] = fmt_int(round(ess))
    m["fiveRhat"] = fmt(rhat, 3)
    m["fiveDMean"] = fmt(d.mean(), 3)
    m["fiveDSD"] = fmt(d.std(ddof=1), 3)
    m["fiveDLo"] = fmt(lo, 3)
    m["fiveDHi"] = fmt(hi, 3)
    rep.check(cfg["d_true"] != 0, "fig5: d_true = 0; the paper reports a percentage error")
    if cfg["d_true"] != 0:
        m["fiveDErrPct"] = f"{100 * (d.mean() - cfg['d_true']) / cfg['d_true']:+.1f}"

    # Calibration on fresh v8-like pairs (experiments/coverage_v8_joint.py).
    cv = xr.open_dataset(_path(cov["cache"]))
    check_settings(
        rep,
        "fig5_coverage",
        cv.attrs,
        {k: cov[k] for k in ("n_pairs", "chains", "iters", "burnin", "seed")}
        | {k: cfg[k] for k in ("d_true", "nu", "sigma_mode")},
    )
    rep.check(cv.sizes["replicate"] == cov["n_pairs"], "fig5_coverage: replicate count")
    q = cv["d_quantiles"].values
    c68 = float(np.mean((q[:, 1] <= cfg["d_true"]) & (cfg["d_true"] <= q[:, 3])))
    c95 = float(np.mean((q[:, 0] <= cfg["d_true"]) & (cfg["d_true"] <= q[:, 4])))
    rep.check(np.isclose(c68, cv.attrs["coverage68"]), "fig5_coverage: stored 68% coverage")
    rep.check(np.isclose(c95, cv.attrs["coverage95"]), "fig5_coverage: stored 95% coverage")
    sd = cv["d_sd"].values
    rep.check(cov["n_pairs"] >= 2, "fig5_coverage: need >= 2 replicates for the z spread")
    rep.check(bool(np.all(np.isfinite(sd) & (sd > 0))), "fig5_coverage: non-positive posterior sd")
    z = (cv["d_mean"].values - cfg["d_true"]) / sd
    rep.check(bool(np.all(np.isfinite(z))), "fig5_coverage: non-finite standardized error")
    m["fiveCovPairs"] = str(cov["n_pairs"])
    m["fiveCovSixtyEight"] = f"{100 * c68:.0f}"
    m["fiveCovNinetyFive"] = f"{100 * c95:.0f}"
    m["fiveCovZsd"] = fmt(z.std(ddof=1), 2)
    m["fiveCovBias"] = fmt(float(np.mean(cv["d_mean"].values - cfg["d_true"])), 4)

    # The same test with curved sequences, fit with straight lines and with
    # the quadratic term (experiments/coverage_v8_joint.py).
    cc = xr.open_dataset(_path(curved["cache"]))
    keys = ("n_pairs", "chains", "iters", "burnin", "seed", "curvature", "x_pivot", "x_lo_b")
    check_settings(
        rep,
        "fig5_coverage_curved",
        cc.attrs,
        {k: curved[k] for k in keys} | {k: cfg[k] for k in ("d_true", "nu", "sigma_mode")},
    )
    rep.check(cc.sizes["replicate"] == curved["n_pairs"], "fig5_coverage_curved: replicates")
    rep.check(
        list(cc["fit"].values.astype(str)) == ["straight", "quadratic"],
        "fig5_coverage_curved: fits are not (straight, quadratic)",
    )
    for fit, tag in (("straight", "Straight"), ("quadratic", "Quad")):
        row = cc.sel(fit=fit)
        qf = row["d_quantiles"].values
        c68 = float(np.mean((qf[:, 1] <= cfg["d_true"]) & (cfg["d_true"] <= qf[:, 3])))
        c95 = float(np.mean((qf[:, 0] <= cfg["d_true"]) & (cfg["d_true"] <= qf[:, 4])))
        rep.check(
            np.isclose(c68, float(row["coverage68"])) and np.isclose(c95, float(row["coverage95"])),
            f"fig5_coverage_curved: stored coverage of the {fit} fit",
        )
        bias = float(np.mean(row["d_mean"].values - cfg["d_true"]))
        m[f"fiveCurv{tag}Bias"] = fmt(bias, 3)
        m[f"fiveCurv{tag}CovSixtyEight"] = f"{100 * c68:.0f}"
        m[f"fiveCurv{tag}CovNinetyFive"] = f"{100 * c95:.0f}"
        m[f"fiveCurv{tag}SD"] = fmt(float(row["d_sd"].values.mean()), 3)
        m[f"fiveCurv{tag}BiasSigma"] = fmt(abs(bias) / float(row["d_sd"].values.mean()), 1)
    # The text says the straight-line fit is biased and under-covers while
    # the quadratic fit is calibrated: at both levels the quadratic coverage
    # is within three binomial standard errors of nominal, and the straight
    # coverage is below that range.
    check_curved_coverage(
        rep,
        cc.sizes["replicate"],
        {
            fit: (float(cc.sel(fit=fit)["coverage68"]), float(cc.sel(fit=fit)["coverage95"]))
            for fit in ("straight", "quadratic")
        },
    )
    m["fiveCurvPairs"] = str(curved["n_pairs"])
    m["fiveCurvature"] = f"{curved['curvature']:g}"
    m["fiveCurvPivot"] = f"{curved['x_pivot']:g}"
    m["fiveCurvXloB"] = f"{curved['x_lo_b']:g}"


# ---------------------------------------------------------------------------
# Section 6.2: OGLE LMC/SMC (Table 2, Table 3, Figure 6)
# ---------------------------------------------------------------------------
# Error-budget groups (variants of experiments/fit_ogle_joint.py). The
# variants use one offset for all sequences, so each systematic term is the
# largest |shift| of the group's variants from the shared-offset fit of the
# primary data (variant BASELINE). The spread of the per-sequence offsets is
# not a variant: it is part of the primary posterior of d.
BASELINE = "shared_offset"
BUDGET = [  # (group, Table 3 label; formatted with the [lmc_smc] settings)
    ("polygons", "Region polygons $\\pm${pct}\\%"),
    ("regions", "Independent region set"),
    ("nu", "Student-$t$ $\\nu = {nu_lo}, {nu_hi}$"),
    ("period", "Period range ${p_lo} \\le \\log P \\le {p_hi}$"),
    ("wcoef", "Wesenheit coefficient $\\pm${dw}"),
    ("sigma_mode", "Shared vs.\\ per-galaxy scatter"),
]


def variant_d(vs: xr.Dataset, name: str) -> float:
    """Posterior-mean d of one named variant."""
    sel = vs["d_mean"].values[vs.variant.values.astype(str) == name]
    if sel.size != 1:
        raise ValueError(f"expected one variant named {name}, found {sel.size}")
    return float(sel[0])


def budget_terms(vs: xr.Dataset) -> dict[str, float]:
    """Systematic terms: largest |shift| of each group from the shared-offset baseline."""
    groups = vs["group"].values.astype(str)
    dm = vs["d_mean"].values
    ref = variant_d(vs, BASELINE)
    out = {}
    for g, _ in BUDGET:
        sel = dm[groups == g]
        if sel.size == 0:
            raise ValueError(f"no variants in budget group {g}")
        out[g] = float(np.max(np.abs(sel - ref)))
    return out


# Robustness rows of Table 3 that use the shared-offset model: (variant,
# label). Their shifts are from the shared-offset baseline.
ROBUST_SHARED = [
    ("no_truncation", "No truncation correction"),
    ("orich", "Oxygen-rich stars only"),
    ("sky_east", "Eastern halves of both galaxies"),
    ("sky_west", "Western halves"),
    ("sky_inner", "Inner halves"),
    ("sky_outer", "Outer halves"),
    ("quadratic", "Quadratic term in every sequence"),
]
# Robustness rows that use the per-sequence-offset model (shifts from the
# primary fit): (variant, label; formatted with the tau-prior factors).
ROBUST_HIER = [
    ("hier_orich", "Oxygen-rich stars only"),
    ("hier_tau_prior_low", "Prior scale of $\\tau$ $\\times {f_lo}$"),
    ("hier_tau_prior_high", "Prior scale of $\\tau$ $\\times {f_hi}$"),
]


def conditional_row(cfg: dict, rep: Report) -> np.ndarray:
    """d draws of the previous method (LMC lines fixed; robustness row only)."""
    mc = xr.open_dataset(_path(cfg["cache"]))
    d = mc["samples"].values
    a = mc.attrs
    for key in ("n_iter", "burnin", "thin"):
        rep.check(int(a[key]) == cfg[key], f"lmc_smc_conditional: cache {key} != runs.toml")
    rep.check(
        len(range(cfg["burnin"], cfg["n_iter"], cfg["thin"])) == d.size,
        "lmc_smc_conditional: draw count",
    )
    # The committed cache predates recorded priors; it used LEGACY_LMC_SMC.
    for key, legacy in LEGACY_LMC_SMC.items():
        used = float(a.get(key, legacy))
        rep.check(used == cfg[key], f"lmc_smc_conditional: cache {key} ({used:g}) != runs.toml")
    # The conditional fit fixes the LMC lines and scatter and the SMC mixing at
    # the region EM values; they must still match the configured EM caches.
    with (
        xr.open_dataset(_path(cfg["em_lmc_cache"])) as el,
        xr.open_dataset(_path(cfg["em_smc_cache"])) as es,
    ):
        fixed = (
            ("beta_lmc", el["beta"].values),
            ("sigma2_lmc", el["sigma2"].values),
            ("p_smc", es["p"].values),
        )
        for name, em in fixed:
            got = mc[name].values
            rep.check(
                got.shape == em.shape and np.allclose(got, em, rtol=1e-10, atol=1e-12),
                f"lmc_smc_conditional: cached {name} != EM cache; rerun "
                "experiments/fit_distance_modulus_mcmc_cached.py",
            )
    check_trace(rep, "lmc_smc_conditional: d", d)
    return d


def lmc_smc_numbers(cfg: dict, cond: dict, rep: Report) -> None:
    ds = xr.open_dataset(_path(cfg["cache"]))
    vs = xr.open_dataset(_path(cfg["variants_cache"]))
    a = ds.attrs
    K = cfg["K"]
    check_settings(
        rep,
        "lmc_smc",
        a,
        {k: cfg[k] for k in ("iters", "burnin", "thin", "chains", "nu", "sigma_mode", "seed")}
        | {"L": 1, "truncated": 1, "offset_mode": cfg["offset_mode"]},
    )
    check_settings(
        rep,
        "lmc_smc variants",
        vs.attrs,
        {
            "chains": cfg["variant_chains"],
            "iters": cfg["variant_iters"],
            "burnin": cfg["variant_burnin"],
            "seed": cfg["seed"],
            "offset_mode": cfg["variant_offset_mode"],
        },
    )
    # Every argument of the two cached fits, as the fit script builds them
    # from runs.toml now (each variant's specification included, so a changed
    # tau prior factor or polygon scale is a refit, not a relabelled row).
    fit_script = "experiments/fit_ogle_joint.py"
    (fp, primary), (_, variant, specs) = load_experiment("fit_ogle_joint", CFG=cfg).fit_arguments()
    check_stored_arguments(rep, "lmc_smc", a, fit_script, cache_settings=primary, inputs_by_role=fp)
    check_stored_arguments(
        rep,
        "lmc_smc variants",
        vs.attrs,
        fit_script,
        cache_settings=variant,
        variant_specs=specs,
        inputs_by_role=fp,
    )
    if list(vs.variant.values) != [spec[0] for spec in specs]:
        # Table 3 and the budget index the variants by name.
        rep.fatal.append(
            "lmc_smc variants: cache rows != the variants of experiments/fit_ogle_joint.py; "
            "rerun `uv run python experiments/fit_ogle_joint.py`"
        )
        return
    # The paper describes the primary fit as per-sequence offsets and the
    # variants as shared-offset fits; other settings need new text.
    rep.check(cfg["offset_mode"] == "per_component", "lmc_smc: primary fit is not per-sequence")
    rep.check(cfg["variant_offset_mode"] == "shared", "lmc_smc: variants are not shared-offset")
    if not {"d_component", "tau", "delta"} <= set(ds.data_vars):
        # Every headline number needs these variables.
        rep.fatal.append(
            "lmc_smc: cache has no per-sequence offsets; "
            "rerun `uv run python experiments/fit_ogle_joint.py`"
        )
        return
    rep.check(np.isclose(float(a["w_coef"]), cfg["w_coef"]), "lmc_smc: cache w_coef != runs.toml")
    rep.check(ds.sizes["component"] == K, "lmc_smc: cache K != runs.toml K")
    d2 = ds["d"].values[..., 0]
    d = d2.ravel()
    rep.check(
        d2.shape == (cfg["chains"], n_stored(cfg["iters"], cfg["burnin"], cfg["thin"])),
        "lmc_smc: draw count != chains x stored iterations",
    )
    check_trace(rep, "lmc_smc: d", d)
    ess, rhat = chain_ess_rhat(d2)
    rep.check(ess <= d.size * ESS_SLACK, "lmc_smc: ESS > retained draws")
    rep.check(rhat < 1.01, f"lmc_smc: R-hat(d) {rhat:.3f} >= 1.01")
    post = ds[["intercept", "slope", "sigma2", "p", "d", "tau", "d_component", "delta"]]
    rhats = az.rhat(post)
    # Every reported parameter needs a finite R-hat (a constant trace gives NaN,
    # which max() would silently skip); the published maximum includes d.
    undefined = [v for v in rhats.data_vars if not np.all(np.isfinite(rhats[v].values))]
    rep.check(not undefined, f"lmc_smc: undefined R-hat for {', '.join(undefined)}")
    rhat_of = {v: float(np.nanmax(rhats[v].values)) for v in rhats.data_vars}
    rhat_all = max(rhat_of.values())
    # The offsets, lines and weights must be below 1.01. The scatters, updated
    # by a random walk, mix more slowly; the largest R-hat is printed in the
    # paper next to that of the offsets.
    rhat_offsets = max(rhat_of[v] for v in ("d", "tau", "d_component", "delta"))
    rhat_rest = max(r for v, r in rhat_of.items() if v != "sigma2")
    rep.check(rhat_rest < 1.01, f"lmc_smc: max R-hat (all but sigma2) {rhat_rest:.3f} >= 1.01")
    rep.check(
        rhat_of["sigma2"] < RHAT_SCATTER_MAX,
        f"lmc_smc: max R-hat of sigma2 {rhat_of['sigma2']:.3f} >= {RHAT_SCATTER_MAX}",
    )
    # The primary fit records SHA-256 hashes of its inputs (input_<i> =
    # "path:sha"). Compare the full path -> hash mapping with the inputs the
    # current runs.toml names (as experiments/fit_ogle_joint.py builds it), so
    # a changed file *or* a changed path means a refit.
    recorded = dict(str(v).rsplit(":", 1) for k, v in a.items() if k.startswith("input_"))
    expected_paths = [
        cfg[f"{kind}_{g}"] for kind in ("data", "regions", "agent_regions") for g in ("lmc", "smc")
    ] + [cfg["em_lmc_cache"], cfg["em_smc_cache"]]
    for rel in sorted(set(recorded) | set(expected_paths)):
        if rel not in expected_paths:
            rep.check(False, f"lmc_smc: fit used {rel}, which runs.toml no longer names; refit")
        elif rel not in recorded:
            rep.check(False, f"lmc_smc: runs.toml input {rel} was not used by the fit; refit")
        else:
            rep.check(
                sha256_file(_path(rel)) == recorded[rel],
                f"lmc_smc: input {rel} changed since the fit; rerun experiments/fit_ogle_joint.py",
            )
    rep.check(
        np.isclose(float(a.get("w_coef", np.nan)), cfg["w_coef"]),
        f"lmc_smc: cache w_coef ({a.get('w_coef')}) != runs.toml ({cfg['w_coef']})",
    )
    # Variant mixing: classical R-hat recovered from the stored moments. The
    # per-sequence variants override the run length; each variant records its
    # retained draws per chain.
    names = vs.variant.values.astype(str)
    groups = vs["group"].values.astype(str)
    is_hier = np.isin(groups, ["hier", "hier_prior"])
    n_draws = vs["n_draws"].values
    n_var = n_stored(cfg["variant_iters"], cfg["variant_burnin"], cfg["thin"])
    n_hier = n_stored(cfg["hier_variant_iters"], cfg["hier_variant_burnin"], cfg["thin"])
    rep.check(
        bool(np.all(n_draws == np.where(is_hier, n_hier, n_var))),
        "lmc_smc variants: draw counts != runs.toml run lengths",
    )
    rep.check(
        bool(np.all(np.isfinite(vs["tau_mean"].values) == is_hier)),
        "lmc_smc variants: tau must be recorded for the per-sequence variants only",
    )
    for quantity in ("d", "tau"):
        use = is_hier if quantity == "tau" else np.ones(len(names), bool)
        vrhat = np.array(
            [
                variant_rhat(
                    vs[f"{quantity}_chain_means"].values[[i]],
                    vs[f"{quantity}_sd"].values[[i]],
                    int(n_draws[i]),
                )[0]
                for i in np.flatnonzero(use)
            ]
        )
        bad = names[use][~(vrhat < VARIANT_RHAT_MAX)]
        rep.check(
            bad.size == 0,
            f"lmc_smc variants: R-hat({quantity}) >= {VARIANT_RHAT_MAX} ({', '.join(bad)})",
        )
    # Every Table 3 row must be a stored variant.
    wanted = [BASELINE] + [v for v, _ in ROBUST_SHARED + ROBUST_HIER]
    missing = [v for v in wanted if v not in names]
    rep.check(not missing, f"lmc_smc variants: missing {', '.join(missing)}")

    d0, stat = float(d.mean()), float(d.std(ddof=1))
    d_shared = variant_d(vs, BASELINE)
    terms = budget_terms(vs)
    sys_tot = float(np.sqrt(sum(v**2 for v in terms.values())))
    # Sec. 6.2 and the conclusions say the region choice is the largest term.
    rep.check(max(terms, key=terms.get) == "regions", "lmc_smc: regions no longer dominate")
    tot = float(np.hypot(stat, sys_tot))
    lo, hi = np.percentile(d, [2.5, 97.5])

    # Per-sequence offsets d_j = d + delta_j and their spread tau.
    tau2 = ds["tau"].values[..., 0]
    tau = tau2.ravel()
    check_trace(rep, "lmc_smc: tau", tau)
    tau_ess, _ = chain_ess_rhat(tau2)
    rep.check(tau_ess <= tau.size * ESS_SLACK, "lmc_smc: ESS(tau) > retained draws")
    tau_lo, tau_med, tau_hi = np.percentile(tau, [16, 50, 84])
    dk = ds["d_component"].values[:, :, 0, :]  # (C, D, K)
    dk_mean, dk_sd = dk.mean(axis=(0, 1)), dk.std(axis=(0, 1))
    # d is the mean of the population the offsets are drawn from; the average
    # of the K fitted offsets must agree with it within its posterior width.
    rep.check(
        abs(float(dk_mean.mean()) - d0) < stat,
        "lmc_smc: mean of the per-sequence offsets is not within 1 s.d. of d",
    )

    # Table 2: shared lines (intercepts at P = 30 d), per-galaxy scatter and
    # mixing, and each sequence's own offset.
    a30 = intercept_at(ds["intercept"].values, ds["slope"].values, LOG_P_REF)  # (C, D, K)
    slope = ds["slope"].values
    sig = np.sqrt(ds["sigma2"].values)  # (C, D, S, K)
    p = ds["p"].values
    rows = []
    for k in range(K):
        rows.append(
            f"    {k + 1} & ${a30[..., k].mean():.3f} \\pm {a30[..., k].std():.3f}$ & "
            f"${slope[..., k].mean():.3f} \\pm {slope[..., k].std():.3f}$ & "
            f"{sig[:, :, 0, k].mean():.3f} & {sig[:, :, 1, k].mean():.3f} & "
            f"{p[:, :, 0, k].mean():.3f} & {p[:, :, 1, k].mean():.3f} & "
            f"${dk_mean[k]:.3f} \\pm {dk_sd[k]:.3f}$ \\\\"
        )
    rep.tables["table2_rows.tex"] = "\n".join(rows) + "\n"

    # Table 3: error budget, then robustness rows that are not added in.
    lit, lit_err = cfg["lit_delta_mu"], cfg["lit_delta_mu_err"]
    d_cond = conditional_row(cond, rep)
    d_untr = variant_d(vs, "no_truncation")
    budget = [
        f"    Posterior s.d.\\ of $d$ (statistical and sequence-to-sequence) & {stat:.3f} \\\\"
    ]
    labels = {
        "pct": f"{100 * cfg['polygon_scale']:g}",
        "nu_lo": f"{cfg['nu_alt'][0]:g}",
        "nu_hi": f"{cfg['nu_alt'][1]:g}",
        "p_lo": f"{cfg['logp_trim'][0]:.1f}",
        "p_hi": f"{cfg['logp_trim'][1]:.1f}",
        "dw": f"{cfg['w_coef_delta']:g}",
        "f_lo": f"{cfg['tau_scale_factors'][0]:g}",
        "f_hi": f"{cfg['tau_scale_factors'][1]:g}",
    }
    budget += [f"    {label.format(**labels)} & {terms[g]:.3f} \\\\" for g, label in BUDGET]
    budget += [
        "    \\midrule",
        f"    Total systematic & {sys_tot:.3f} \\\\",
        f"    Total & {tot:.3f} \\\\",
        "    \\midrule",
        "    \\multicolumn{2}{l}{\\emph{Robustness, one shared offset (not included):}} \\\\",
        f"    One offset for all sequences ($d = {d_shared:.3f}$) & {fmt(d_shared - d0, 3)} \\\\",
    ]
    for name, label in ROBUST_SHARED:
        dv = variant_d(vs, name)
        budget.append(f"    {label} ($d = {dv:.3f}$) & {fmt(dv - d_shared, 3)} \\\\")
    budget += [
        f"    LMC lines fixed, conditional MH ($d = {d_cond.mean():.3f}$) & {fmt(d_cond.mean() - d_shared, 3)} \\\\",
        "    \\midrule",
        "    \\multicolumn{2}{l}{\\emph{Robustness, per-sequence offsets (not included):}} \\\\",
    ]
    tau_var = dict(zip(names, vs["tau_mean"].values, strict=True))
    for name, label in ROBUST_HIER:
        dv = variant_d(vs, name)
        budget.append(
            f"    {label.format(**labels)} ($d = {dv:.3f}$, $\\tau = {tau_var[name]:.3f}$) & "
            f"{fmt(dv - d0, 3)} \\\\"
        )
    rep.tables["table3_rows.tex"] = "\n".join(budget) + "\n"

    m = rep.macros
    m["lmcN"] = fmt_int(int(a["n_lmc"]))
    m["smcN"] = fmt_int(int(a["n_smc"]))
    m["lmcK"] = str(K)
    m["lmcChains"] = str(cfg["chains"])
    m["lmcIters"] = fmt_int(cfg["iters"])
    m["lmcBurnin"] = fmt_int(cfg["burnin"])
    m["lmcDraws"] = fmt_int(d.size)
    m["lmcESS"] = fmt_int(round(ess))
    m["lmcRhat"] = fmt(rhat_all, 3)
    m["lmcRhatOffsets"] = fmt(rhat_offsets, 3)
    m["lmcAcceptBlock"] = f"{100 * float(np.mean(ds['acceptance_block'].values)):.0f}"
    m["lmcNu"] = f"{cfg['nu']:g}"
    m["lmcWcoef"] = f"{cfg['w_coef']:g}"
    m["lmcVariantChains"] = str(cfg["variant_chains"])
    m["lmcVariantIters"] = fmt_int(cfg["variant_iters"])
    m["lmcVariantBurnin"] = fmt_int(cfg["variant_burnin"])
    m["lmcHierVariantIters"] = fmt_int(cfg["hier_variant_iters"])
    m["lmcHierVariantBurnin"] = fmt_int(cfg["hier_variant_burnin"])
    # Per-sequence offsets and their spread.
    m["lmcTau"] = fmt(float(tau.mean()), 3)
    m["lmcTauSD"] = fmt(float(tau.std(ddof=1)), 3)
    m["lmcTauMed"] = fmt(float(tau_med), 3)
    m["lmcTauLo"] = fmt(float(tau_lo), 3)
    m["lmcTauHi"] = fmt(float(tau_hi), 3)
    m["lmcTauPlus"] = fmt(float(tau_hi - tau_med), 3)
    m["lmcTauMinus"] = fmt(float(tau_med - tau_lo), 3)
    m["lmcTauESS"] = fmt_int(round(tau_ess))
    m["lmcTauPriorScale"] = fmt(float(a["prior_tau_scale"]), 3)
    m["lmcTauFactorLo"] = f"{cfg['tau_scale_factors'][0]:g}"
    m["lmcTauFactorHi"] = f"{cfg['tau_scale_factors'][1]:g}"
    m["lmcSeqOffsetMin"] = fmt(float(dk_mean.min()), 3)
    m["lmcSeqOffsetMax"] = fmt(float(dk_mean.max()), 3)
    m["dShared"] = fmt(d_shared, 3)
    m["dSharedErr"] = fmt(float(vs["d_sd"].values[names == BASELINE][0]), 3)
    m["dSharedShift"] = fmt(abs(d_shared - d0), 3)
    for name, macro in (
        ("orich", "dOrich"),
        ("sky_east", "dSkyEast"),
        ("sky_west", "dSkyWest"),
        ("sky_inner", "dSkyInner"),
        ("sky_outer", "dSkyOuter"),
        ("quadratic", "dQuadratic"),
    ):
        m[macro] = fmt(variant_d(vs, name), 3)
        m[macro + "Shift"] = fmt(abs(variant_d(vs, name) - d_shared), 3)
    m["dSkyInnerOuterDiff"] = fmt(abs(variant_d(vs, "sky_outer") - variant_d(vs, "sky_inner")), 3)
    m["dSkyEastWestDiff"] = fmt(abs(variant_d(vs, "sky_east") - variant_d(vs, "sky_west")), 3)
    n_sample = vs["n_obs_sample"].values
    m["lmcOrichN"] = fmt_int(int(n_sample[names == "orich"][0][0]))
    m["smcOrichN"] = fmt_int(int(n_sample[names == "orich"][0][1]))
    m["lmcCrichPct"] = f"{100 * (1 - n_sample[names == 'orich'][0][0] / int(a['n_lmc'])):.0f}"
    m["smcCrichPct"] = f"{100 * (1 - n_sample[names == 'orich'][0][1] / int(a['n_smc'])):.0f}"
    for name, macro in (
        ("hier_orich", "HierOrich"),
        ("hier_tau_prior_low", "HierTauLo"),
        ("hier_tau_prior_high", "HierTauHi"),
    ):
        i = int(np.flatnonzero(names == name)[0])
        m["d" + macro] = fmt(float(vs["d_mean"].values[i]), 3)
        m["d" + macro + "Err"] = fmt(float(vs["d_sd"].values[i]), 3)
        m["tau" + macro] = fmt(float(vs["tau_mean"].values[i]), 3)
        m["tau" + macro + "Err"] = fmt(float(vs["tau_sd"].values[i]), 3)
    # The text calls the oxygen-rich shift of the per-sequence model comparable
    # to (not larger than twice) the posterior s.d. of d.
    i_ho = int(np.flatnonzero(names == "hier_orich")[0])
    hier_orich_shift = float(vs["d_mean"].values[i_ho]) - d.mean()
    rep.check(
        abs(hier_orich_shift) < 2 * d.std(ddof=1),
        "lmc_smc: per-sequence oxygen-rich fit shifts d by more than 2 posterior s.d.",
    )
    m["dHierOrichShift"] = fmt(hier_orich_shift, 3)
    # Monte Carlo error of that difference of posterior means (not the
    # posterior width): the primary mean from its ESS, the variant mean from
    # the spread of its chain means. With two chains per variant that spread
    # is itself very noisy, so it is pooled over the three per-sequence
    # variants (same model, same chain length).
    hier = np.flatnonzero(np.char.startswith(names.astype(str), "hier_"))
    chain_means = vs["d_chain_means"].values[hier]
    n_chains = chain_means.shape[1]
    mcse_variant = float(np.sqrt(np.mean(np.var(chain_means, axis=1, ddof=1)) / n_chains))
    mcse_shift = float(np.hypot(d.std(ddof=1) / np.sqrt(ess), mcse_variant))
    # The text says the Monte Carlo error is far below the shift.
    rep.check(
        abs(hier_orich_shift) > 10 * mcse_shift,
        "lmc_smc: per-sequence oxygen-rich shift is not resolved by the chains",
    )
    m["dHierOrichShiftMcse"] = fmt(mcse_shift, 4)
    m["dHierMcse"] = fmt(mcse_variant, 4)
    m["dLMCSMC"] = fmt(d0, 3)
    m["dLMCSMCerr"] = fmt(stat, 3)
    m["dLMCSMCsys"] = fmt(sys_tot, 3)
    m["dLMCSMCtot"] = fmt(tot, 3)
    m["dLMCSMCfine"] = fmt(d0, 4)
    m["dLMCSMCerrFine"] = fmt(stat, 4)
    m["dLMCSMCciLo"] = fmt(lo, 3)
    m["dLMCSMCciHi"] = fmt(hi, 3)
    m["dNoTrunc"] = fmt(d_untr, 3)
    m["dNoTruncShift"] = fmt(abs(d_untr - d_shared), 3)
    m["dAgentRegions"] = fmt(variant_d(vs, "agent_regions"), 3)
    m["dConditional"] = fmt(float(d_cond.mean()), 3)
    m["dConditionalErr"] = fmt(float(d_cond.std(ddof=1)), 3)
    m["sysRegions"] = fmt(terms["regions"], 3)
    m["sysPolygons"] = fmt(terms["polygons"], 3)
    m["litDelta"] = fmt(lit, 3)
    m["litDeltaErr"] = fmt(lit_err, 3)
    m["dMinusLit"] = fmt(d0 - lit, 3)
    m["dTension"] = fmt(abs(d0 - lit) / np.hypot(tot, lit_err), 1)
    m["dLitTotErr"] = fmt(float(np.hypot(tot, lit_err)), 3)
    m["lmcPolygonPct"] = f"{100 * cfg['polygon_scale']:.0f}"
    m["lmcLogPLo"] = f"{cfg['logp_trim'][0]:g}"
    m["lmcLogPHi"] = f"{cfg['logp_trim'][1]:g}"
    m["lmcNuLo"] = f"{cfg['nu_alt'][0]:g}"
    m["lmcNuHi"] = f"{cfg['nu_alt'][1]:g}"
    m["lmcWdelta"] = f"{cfg['w_coef_delta']:g}"
    tension = abs(d0 - lit) / np.hypot(tot, lit_err)
    m["dLitVerdict"] = (
        "consistent with"
        if tension < 2
        else ("in mild tension with" if tension < 3 else "in tension with")
    )

    # The region EM fits that initialize the joint sampler (Sec. 6.2).
    el = xr.open_dataset(_path(cfg["em_lmc_cache"]))
    es = xr.open_dataset(_path(cfg["em_smc_cache"]))
    m["lmcEMN"] = fmt_int(int(el.attrs["data_n_obs"]))
    m["smcEMN"] = fmt_int(int(es.attrs["data_n_obs"]))
    # Completed EM iterations (log-likelihood history), not the configured cap.
    it_l, it_s = len(el["ll_history"]), len(es["ll_history"])
    m["lmcEMMaxiter"] = str(it_l) if it_l == it_s else f"{it_l} (LMC) and {it_s} (SMC)"


def check_curved_coverage(rep: Report, n_rep: int, coverage: dict) -> None:
    """Check the paper's reading of the curved-truth coverage study.

    ``coverage[fit]`` is the (68%, 95%) coverage of the "straight" and
    "quadratic" fits over ``n_rep`` replicates. The quadratic fit must be
    within three binomial standard errors of nominal at both levels and the
    straight fit below that range.
    """
    for i, level in enumerate((0.68, 0.95)):
        tol = 3 * np.sqrt(level * (1 - level) / n_rep)
        quad, straight = coverage["quadratic"][i], coverage["straight"][i]
        rep.check(
            abs(quad - level) <= tol,
            f"fig5_coverage_curved: quadratic fit covers {quad:.2f} at the {level:.0%} level",
        )
        rep.check(
            straight < level - tol,
            f"fig5_coverage_curved: straight fit no longer under-covers at the {level:.0%} level",
        )


# ---------------------------------------------------------------------------
# Section 6.2: region-free experiment (experiments/ungated_ogle_scan.py)
# ---------------------------------------------------------------------------
FLAT_SLOPE = -2.0  # a "line" shallower than this (mag/dex) is not a PL sequence


def ungated_numbers(cfg: dict, ogle: dict, rep: Report) -> None:
    ds = xr.open_dataset(_path(cfg["cache"]))
    script = "experiments/ungated_ogle_scan.py"
    fp, settings = load_experiment("ungated_ogle_scan", CFG=cfg, OGLE=ogle).scan_arguments()
    check_stored_arguments(
        rep, "lmc_smc_ungated", ds.attrs, script, cache_settings=settings, inputs_by_role=fp
    )
    k_values = np.array(cfg["K"])
    k_fit = ds["K"].values
    per_k = 2 * len(cfg["start_slopes"])  # quantile and peak starts of each slope
    # Exactly one row for every K, start kind and start slope of runs.toml.
    expected = sorted(
        (int(k), kind, float(slope))
        for k in cfg["K"]
        for kind in ("quantile", "peak")
        for slope in cfg["start_slopes"]
    )
    cached = sorted(
        zip(
            (int(k) for k in k_fit),
            ds["kind"].values.astype(str).tolist(),
            (float(v) for v in ds["slope0"].values),
            strict=True,
        )
    )
    if len(set(cfg["K"])) < 2:
        rep.fatal.append(
            "lmc_smc_ungated: the paper compares at least two values of K; runs.toml lists fewer"
        )
        return
    complete = cached == expected
    if not complete:
        # Every number below needs every row: without them the macros of
        # Sec. 6.2 would be missing from numbers.tex.
        rep.fatal.append(
            "lmc_smc_ungated: the cache does not hold every K x start of runs.toml; "
            f"rerun `uv run python {script}`"
        )
        return
    d, test = ds["d"].values, ds["test_ll"].values
    rep.check(bool(np.all(np.isfinite(d) & np.isfinite(test))), "lmc_smc_ungated: non-finite fit")
    best = np.array([np.flatnonzero(k_fit == k)[np.argmax(test[k_fit == k])] for k in k_values])
    # The text says that the best held-out likelihood rises at every step in
    # K, that BIC's preference is weaker than the differences between starts,
    # and that the best fit of every K uses flat lines.
    best_test = test[best]
    rep.check(
        bool(np.all(np.diff(best_test) > 0)),
        "lmc_smc_ungated: best held-out log-likelihood no longer increases with K",
    )
    bic = ds["bic"].values
    bic_k = np.array([bic[k_fit == k].min() for k in k_values])
    bic_spread = np.array([np.ptp(bic[k_fit == k]) for k in k_values])
    bic_sorted = np.sort(bic_k)
    bic_margin = float(bic_sorted[1] - bic_sorted[0])
    rep.check(
        bic_margin < np.median(bic_spread),
        "lmc_smc_ungated: BIC now separates the values of K by more than the starts differ",
    )
    slope = ds["slope"].values
    n_flat = np.array([int(np.sum(slope[i, : k_fit[i]] > FLAT_SLOPE)) for i in best])
    rep.check(bool(np.all(n_flat >= 1)), "lmc_smc_ungated: a best fit has no flat component")
    spread = np.array([test[k_fit == k].max() - test[k_fit == k].min() for k in k_values])
    converged, stalled = ds["converged"].values.astype(bool), ds["stalled"].values.astype(bool)
    rep.check(not np.any(converged & stalled), "lmc_smc_ungated: a fit both converged and stalled")
    at_limit = ~converged & ~stalled
    rep.check(
        bool(np.all(ds["n_iter"].values[at_limit] == cfg["max_iter"])),
        "lmc_smc_ungated: an unfinished fit stopped before the iteration limit",
    )
    m = rep.macros
    m["ungLmcN"] = fmt_int(int(ds.attrs["n_lmc"]))
    m["ungSmcN"] = fmt_int(int(ds.attrs["n_smc"]))
    m["ungKlist"] = ", ".join(str(k) for k in k_values[:-1]) + f", and {k_values[-1]}"
    m["ungBicBestK"] = str(int(k_values[np.argmin(bic_k)]))
    m["ungBicNextK"] = str(int(k_values[np.argsort(bic_k)[1]]))
    m["ungBicMargin"] = fmt_int(round(bic_margin))
    m["ungBicSpread"] = fmt_int(round(float(np.median(bic_spread))))
    m["ungKmin"] = str(k_values.min())
    m["ungKmax"] = str(k_values.max())
    m["ungStartsPerK"] = str(per_k)
    m["ungFits"] = str(ds.sizes["fit"])
    m["ungDMin"] = fmt(float(d.min()), 2)
    m["ungDMax"] = fmt(float(d.max()), 2)
    m["ungBestDMin"] = fmt(float(d[best].min()), 3)
    m["ungBestDMax"] = fmt(float(d[best].max()), 3)
    m["ungFlatMin"] = str(n_flat.min())
    m["ungFlatMax"] = str(n_flat.max())
    m["ungFlatSlope"] = f"{FLAT_SLOPE:g}"
    m["ungTestPct"] = f"{100 * cfg['test_fraction']:.0f}"
    m["ungTrainPct"] = f"{100 * (1 - cfg['test_fraction']):.0f}"
    m["ungHeldOutGain"] = fmt_int(round(float(best_test[-1] - best_test[0])))
    m["ungHeldOutSpread"] = fmt_int(round(float(np.median(spread))))
    m["ungBoxPLo"] = f"{cfg['box_logp'][0]:g}"
    m["ungBoxPHi"] = f"{cfg['box_logp'][1]:g}"
    m["ungBoxWLo"] = f"{cfg['box_w'][0]:g}"
    m["ungBoxWHi"] = f"{cfg['box_w'][1]:g}"
    m["ungBinWidth"] = f"{cfg['bin_width']:g}"
    m["ungMaxIter"] = fmt_int(cfg["max_iter"])
    m["ungConverged"] = str(int(converged.sum()))
    m["ungStalled"] = str(int(stalled.sum()))
    m["ungAtLimit"] = str(int(at_limit.sum()))


# ---------------------------------------------------------------------------
# Section 6.3: classical Cepheids (experiments/fit_cepheid_joint.py)
# ---------------------------------------------------------------------------
# Systematic groups of the Cepheid cross-check (variants of
# experiments/fit_cepheid_joint.py): largest shift of d from the primary fit.
CEPHEID_BUDGET = [("nu", "Nu"), ("sigma_mode", "Sigma"), ("box", "Box"), ("wcoef", "W")]
# Published SMC - LMC distance-modulus differences, as printed by each paper.
LITERATURE_TABLE = "data/literature_delta_mu.toml"


# \cite, \citet, \citep, \citealt, ... and the AASTeX aliases; optional
# arguments and white space (line breaks included) may precede the keys.
_CITE = re.compile(r"\\(?:cite[a-zA-Z]*|textcite|onlinecite)\*?\s*(?:\[[^\]]*\]\s*)*\{([^}]*)\}")


def cited_keys(tex: str) -> set[str]:
    """BibTeX keys of the citation commands of ``tex`` that are not commented out."""
    active = re.sub(r"(?<!\\)%.*", "", tex)
    return {key.strip() for keys in _CITE.findall(active) for key in keys.split(",")}


def load_literature() -> list[dict]:
    """Rows of the table of published offsets (tracer, label, key, value, err, where)."""
    with _path(LITERATURE_TABLE).open("rb") as f:
        return tomllib.load(f)["measurement"]


DEB_KEY = "2020ApJ...904...13G"  # Graczyk et al. (2020), the benchmark


def row_complete(r: dict) -> bool:
    return {"tracer", "label", "key", "value", "err", "where"} <= set(r) and r["err"] > 0


def literature_benchmark(rows: list[dict], lit_delta_mu: float) -> dict:
    """The eclipsing-binary row Figure 8 draws as its band: the first row.

    Raises ``ValueError`` unless the first row is complete and is the
    benchmark the text compares with (``lit_delta_mu`` of runs.toml).
    """
    first = rows[0] if rows else {}
    if not (row_complete(first) and first["key"] == DEB_KEY and first["value"] == lit_delta_mu):
        raise ValueError(
            f"{LITERATURE_TABLE}: the first row must be the eclipsing-binary benchmark "
            f"({DEB_KEY}, {lit_delta_mu} mag)"
        )
    return first


def check_literature(rep: Report, rows: list[dict]) -> bool:
    """Every row is complete and has a BibTeX entry; False if a row is incomplete."""
    bib = _path("writeup/references.bib").read_text()
    for r in rows:
        ok = row_complete(r)
        rep.check(ok, f"literature table: incomplete row {r}")
        rep.check(
            "{" + r.get("key", "?") + "," in bib,
            f"literature table: no BibTeX entry for {r.get('key')}",
        )
    return all(row_complete(r) for r in rows)


def cepheid_numbers(cfg: dict, lpv: dict, rep: Report) -> None:
    """The region-free Cepheid cross-check (Sec. 6.3)."""
    ds = xr.open_dataset(_path(cfg["cache"]))
    vs = xr.open_dataset(_path(cfg["variants_cache"]))
    fit_script = "experiments/fit_cepheid_joint.py"
    (fp, primary), (_, variant, specs) = load_experiment(
        "fit_cepheid_joint", CFG=cfg
    ).fit_arguments()
    check_stored_arguments(
        rep, "cepheids", ds.attrs, fit_script, cache_settings=primary, inputs_by_role=fp
    )
    check_stored_arguments(
        rep,
        "cepheids variants",
        vs.attrs,
        fit_script,
        cache_settings=variant,
        variant_specs=specs,
        inputs_by_role=fp,
    )
    names = vs.variant.values
    rep.check(
        list(names) == [spec[0] for spec in specs],
        "cepheids variants: cache rows != the variants of experiments/fit_cepheid_joint.py",
    )
    K = cfg["K"]
    rep.check(K == 2, "cepheids: the text describes two sequences (fundamental, first overtone)")
    d2 = ds["d"].values[..., 0]
    d = d2.ravel()
    rep.check(
        d2.shape == (cfg["chains"], n_stored(cfg["iters"], cfg["burnin"], cfg["thin"])),
        "cepheids: draw count != chains x stored iterations",
    )
    check_trace(rep, "cepheids: d", d)
    ess, rhat = chain_ess_rhat(d2)
    rep.check(ess <= d.size * ESS_SLACK, "cepheids: ESS > retained draws")
    rhats = az.rhat(ds[["intercept", "slope", "sigma2", "p", "p_background", "d"]])
    # A constant trace gives an undefined R-hat, which nanmax would skip.
    undefined = [v for v in rhats.data_vars if not np.all(np.isfinite(rhats[v].values))]
    rep.check(not undefined, f"cepheids: undefined R-hat for {', '.join(undefined)}")
    rhat_all = max(float(np.nanmax(rhats[v].values)) for v in rhats.data_vars)
    rep.check(np.isfinite(rhat_all) and rhat_all < 1.01, f"cepheids: max R-hat {rhat_all:.3f}")
    # The region-free claim: every EM start reaches the same offset.
    em_d = ds["em_start_d"].values
    rep.check(len(em_d) == len(cfg["em_start_slopes"]), "cepheids: EM starts != runs.toml")
    em_spread = float(np.ptp(em_d))
    rep.check(em_spread < 1e-3, f"cepheids: EM starts disagree on d by {em_spread:.4f} mag")
    # ... and the same likelihood (the text says the same offset and likelihood).
    em_ll_spread = float(np.ptp(ds["em_start_loglik"].values))
    rep.check(
        em_ll_spread < 1e-3,
        f"cepheids: EM starts disagree on the log-likelihood by {em_ll_spread:.3g}",
    )

    # Sequences ordered by brightness at the reference period: overtone first.
    a = ds["intercept"].values.reshape(-1, K)
    b = ds["slope"].values.reshape(-1, K)
    order = np.argsort((a + b * cfg["logp_ref"]).mean(axis=0))
    fo, fu = (int(k) for k in order)
    sig = np.sqrt(ds["sigma2"].values.reshape(-1, 2, K).mean(axis=0))  # (sample, component)
    # Agreement of the most probable component with the OGLE mode label.
    prob = np.column_stack([ds["alloc_prob"].values, ds["alloc_prob_background"].values])
    best = np.argmax(prob, axis=1)
    mode, gal = ds["ogle_mode"].values.astype(str), ds["galaxy"].values
    expected = np.where(mode == "1O", fo, np.where(mode == "F", fu, -1))
    labelled = expected >= 0
    agree = []
    for s, galaxy in enumerate(("LMC", "SMC")):
        use = labelled & (gal == s)
        # An empty selection would give NaN, which min() can hide.
        rep.check(bool(use.any()), f"cepheids: no {galaxy} star has an OGLE mode label")
        rate = float(np.mean(best[use] == expected[use])) if use.any() else float("nan")
        rep.check(
            np.isfinite(rate) and rate > 0.9,
            f"cepheids: {galaxy} allocations agree with OGLE modes for {rate:.3f}",
        )
        agree.append(rate)
    n_s = np.bincount(gal, minlength=2)
    rep.check(
        (int(n_s[0]), int(n_s[1])) == (int(ds.attrs["n_lmc"]), int(ds.attrs["n_smc"])),
        "cepheids: stored star counts != stored data",
    )

    def vd(name):
        i = int(np.flatnonzero(names == name)[0])
        return float(vs["d_mean"].values[i]), float(vs["d_sd"].values[i])

    # Variant chains must agree (two chains each: compare their means with the
    # posterior s.d.) and their EM starts must agree, except where the text
    # says otherwise.
    needed = {"d_chain_sds", "sequence_offset_chain_means", "sequence_offset_diff"}
    if not needed <= set(vs.data_vars):
        rep.fatal.append(
            "cepheids: variants cache has no per-chain summaries; "
            "rerun `uv run python experiments/fit_cepheid_joint.py`"
        )
        return
    for i, name in enumerate(names):
        means = vs["d_chain_means"].values[i]
        sds = vs["d_chain_sds"].values[i]
        sd_i = float(vs["d_sd"].values[i])
        # A frozen chain can agree with the others trivially: every chain's
        # draws must vary.
        rep.check(
            means.size >= 2
            and bool(np.all(np.isfinite(means)))
            # Scale-aware, as in check_trace: rounding gives a constant
            # chain a tiny positive s.d.
            and bool(np.all(np.isfinite(sds)))
            and bool(np.all(sds > 1e-12 * max(1.0, float(np.abs(means).max())))),
            f"cepheids variant {name}: needs two chains whose draws vary "
            f"(chain means {means}, chain s.d. {sds})",
        )
        rep.check(
            np.ptp(means) < max(0.5 * sd_i, 1e-3),
            f"cepheids variant {name}: chains disagree on d ({means})",
        )
    groups = vs["group"].values.astype(str)
    terms = {
        g: float(np.max(np.abs(vs["d_mean"].values[groups == g] - d.mean())))
        for g, _ in CEPHEID_BUDGET
    }
    sys_tot = float(np.sqrt(sum(v**2 for v in terms.values())))
    rep.check(
        max(terms, key=terms.get) == "sigma_mode",
        "cepheids: the shared-scatter term no longer dominates the systematic",
    )
    stat = float(d.std(ddof=1))
    tot = float(np.hypot(stat, sys_tot))
    d_all, d_all_err = vd("all_periods")
    d_all_quad, d_all_quad_err = vd("all_periods_quadratic")
    d_quad, _ = vd("quadratic")
    # The text says the all-period fit is shifted by many formal errors and
    # that a quadratic term does not remove the shift.
    all_shift = d_all - d.mean()
    rep.check(abs(all_shift) > 5 * stat, "cepheids: all-period shift is no longer significant")
    rep.check(
        abs(d_all_quad - d.mean()) > 0.8 * abs(all_shift),
        "cepheids: the quadratic term now removes the all-period shift",
    )
    i_seq = int(np.flatnonzero(names == "per_sequence")[0])
    off = vs["sequence_offset"].values[i_seq]  # overtone first
    off_sd = vs["sequence_offset_sd"].values[i_seq]
    rep.check(bool(np.all(np.isfinite(off))), "cepheids: per-sequence offsets missing")
    # The chains must agree on each sequence's offset, not only on the mean d.
    chain_off = vs["sequence_offset_chain_means"].values[i_seq]  # (chain, sequence)
    for k, seq in enumerate(("first-overtone", "fundamental")):
        rep.check(
            np.ptp(chain_off[:, k]) < max(0.5 * float(off_sd[k]), 1e-3),
            f"cepheids per-sequence: chains disagree on the {seq} offset ({chain_off[:, k]})",
        )
    # Overtone minus fundamental, from paired draws. The text says the
    # difference is suggested but not established: between 1 and 3 standard
    # deviations.
    seq_diff = float(vs["sequence_offset_diff"].values[i_seq])
    seq_diff_sd = float(vs["sequence_offset_diff_sd"].values[i_seq])
    rep.check(
        np.isclose(seq_diff, off[0] - off[1], atol=1e-9),
        "cepheids per-sequence: stored difference != difference of the stored offsets",
    )
    diff_ok = bool(np.isfinite(seq_diff) and np.isfinite(seq_diff_sd) and seq_diff_sd > 0)
    rep.check(
        diff_ok,
        f"cepheids per-sequence: degenerate paired difference ({seq_diff} +- {seq_diff_sd})",
    )
    seq_diff_sigma = abs(seq_diff) / seq_diff_sd if diff_ok else float("nan")
    rep.check(
        not diff_ok or 1 < seq_diff_sigma < 3,
        f"cepheids per-sequence: the offsets now differ by {seq_diff_sigma:.1f} sigma; "
        "the text calls the difference suggested but not established",
    )

    # Published Cepheid offsets (each with the uncertainty its paper prints).
    literature = load_literature()
    if not check_literature(rep, literature):
        # The rows are read below: stop before a missing field raises.
        rep.fatal.append(f"cepheids: {LITERATURE_TABLE} has an incomplete row")
        return
    lit_cep = [r for r in literature if r["tracer"] == "Classical Cepheids"]
    # The same Wesenheit index on OGLE-II photometry: the closest in
    # construction, and quoted in the text. Without it (or without any
    # Cepheid row) macros of Sec. 6.3 would be undefined: fatal.
    same_index = [r for r in lit_cep if r["key"] == "1999AcA....49..201U"]
    if len(same_index) != 1:
        rep.fatal.append(
            f"cepheids: {LITERATURE_TABLE} needs exactly one classical-Cepheid row "
            "for 1999AcA....49..201U (the text quotes it)"
        )
        return
    rep.check(len(lit_cep) >= 3, "cepheids: fewer than three published Cepheid offsets")
    cited = cited_keys(_path("writeup/Distance.tex").read_text())
    for r in lit_cep:
        rep.check(r["key"] in cited, f"cepheids: Distance.tex does not cite {r['key']}")

    # Comparison with the LPV result (its total uncertainty) and the benchmark.
    with xr.open_dataset(_path(lpv["cache"])) as lds:
        d_lpv = lds["d"].values[..., 0].ravel()
    with xr.open_dataset(_path(lpv["variants_cache"])) as lvs:
        lpv_sys = float(np.sqrt(sum(v**2 for v in budget_terms(lvs).values())))
    lpv_tot = float(np.hypot(d_lpv.std(ddof=1), lpv_sys))
    lit, lit_err = lpv["lit_delta_mu"], lpv["lit_delta_mu_err"]
    lpv_tension = abs(d.mean() - d_lpv.mean()) / np.hypot(tot, lpv_tot)
    cep_lit_tension = max(abs(d.mean() - r["value"]) / np.hypot(tot, r["err"]) for r in lit_cep)
    # "within two standard deviations of each published Cepheid value".
    rep.check(cep_lit_tension < 2, "cepheids: no longer within 2 sigma of every published value")
    lit_tension = abs(d.mean() - lit) / np.hypot(tot, lit_err)
    # "agrees with": below 2 sigma for both.
    rep.check(lpv_tension < 2 and lit_tension < 2, "cepheids: no longer agrees with LPVs / DEBs")

    n_all = vs["n_obs_sample"].values[int(np.flatnonzero(names == "all_periods")[0])]
    # Why the period cut matters: below it, fundamental-mode stars (OGLE
    # label) against the fundamental line of the primary fit, extrapolated.
    from multiline.cepheids import load_ogle_cepheids

    short = []
    for s, name in enumerate(("lmc", "smc")):
        cat = load_ogle_cepheids(_path(cfg[f"data_{name}"]), cfg["w_coef"])
        sel = ((cat["mode"] == "F") & (cat["x"] < cfg["logp_min"])).to_numpy()
        line = a[:, fu].mean() + b[:, fu].mean() * cat["x"].to_numpy()[sel] + s * d.mean()
        short.append(float(np.median(cat["w"].to_numpy()[sel] - line)))
    # The text says the SMC stars are fainter than the line and the LMC stars follow it.
    rep.check(
        short[1] > 0.05 and abs(short[0]) < 0.03,
        f"cepheids: short-period fundamental-mode residuals {short} no longer show an SMC bend",
    )
    m = rep.macros
    m["cepShortResidLmc"] = fmt(short[0], 2)
    m["cepShortResidSmc"] = fmt(short[1], 2)
    m["cepLmcN"] = fmt_int(int(n_s[0]))
    m["cepSmcN"] = fmt_int(int(n_s[1]))
    m["cepAllLmcN"] = fmt_int(int(n_all[0]))
    m["cepAllSmcN"] = fmt_int(int(n_all[1]))
    m["cepK"] = str(K)
    m["cepWcoef"] = f"{cfg['w_coef']:g}"
    m["cepWdelta"] = f"{cfg['w_coef_delta']:g}"
    m["cepBoxLo"] = f"{cfg['box_w'][0]:g}"
    m["cepBoxHi"] = f"{cfg['box_w'][1]:g}"
    m["cepBoxPad"] = f"{cfg['box_w_pad']:g}"
    m["cepLogPMin"] = f"{cfg['logp_min']:g}"
    m["cepPMin"] = f"{10 ** cfg['logp_min']:.1f}"
    m["cepNu"] = f"{cfg['nu']:g}"
    m["cepNuLo"] = f"{cfg['nu_alt'][0]:g}"
    m["cepNuHi"] = f"{cfg['nu_alt'][1]:g}"
    m["cepChains"] = str(cfg["chains"])
    m["cepIters"] = fmt_int(cfg["iters"])
    m["cepBurnin"] = fmt_int(cfg["burnin"])
    m["cepEmStarts"] = str(len(em_d))
    m["cepEmSpread"] = "0.001"  # the check above: the starts agree to better than this
    m["cepRhat"] = fmt(rhat_all, 3)
    m["cepESS"] = fmt_int(round(ess))
    m["cepD"] = fmt(d.mean(), 3)
    m["cepDErr"] = fmt(stat, 3)
    m["cepDSys"] = fmt(sys_tot, 3)
    m["cepDTot"] = fmt(tot, 3)
    for g, macro in CEPHEID_BUDGET:
        m["cepSys" + macro] = fmt(terms[g], 3)
    m["cepSlopeFO"] = fmt(b[:, fo].mean(), 2)
    m["cepSlopeFOErr"] = fmt(b[:, fo].std(ddof=1), 2)
    m["cepSlopeF"] = fmt(b[:, fu].mean(), 2)
    m["cepSlopeFErr"] = fmt(b[:, fu].std(ddof=1), 2)
    m["cepSigmaLmc"] = fmt(sig[0, fu], 2)
    m["cepSigmaSmc"] = fmt(sig[1, fu], 2)
    m["cepAgreeLmcPct"] = f"{100 * agree[0]:.0f}"
    m["cepAgreeSmcPct"] = f"{100 * agree[1]:.0f}"
    m["cepBgN"] = str(int(np.sum(best == K)))
    m["cepQuadShift"] = fmt(d_quad - d.mean(), 3)
    m["cepDAll"] = fmt(d_all, 3)
    m["cepDAllErr"] = fmt(d_all_err, 3)
    m["cepAllShift"] = fmt(all_shift, 3)
    m["cepAllShiftSigma"] = f"{abs(all_shift) / stat:.0f}"
    m["cepDAllQuad"] = fmt(d_all_quad, 3)
    m["cepDAllQuadErr"] = fmt(d_all_quad_err, 3)
    m["cepOffsetFO"] = fmt(off[0], 3)
    m["cepOffsetFOErr"] = fmt(off_sd[0], 3)
    m["cepOffsetF"] = fmt(off[1], 3)
    m["cepOffsetFErr"] = fmt(off_sd[1], 3)
    m["cepOffsetDiff"] = fmt(seq_diff, 3)
    m["cepOffsetDiffErr"] = fmt(seq_diff_sd, 3)
    m["cepOffsetDiffSigma"] = f"{seq_diff_sigma:.1f}"
    m["cepPubLo"] = fmt(min(r["value"] for r in lit_cep), 2)
    m["cepPubHi"] = fmt(max(r["value"] for r in lit_cep), 2)
    m["cepPubMaxTension"] = f"{cep_lit_tension:.1f}"
    if same_index:
        m["cepPubWesenheit"] = fmt(same_index[0]["value"], 2)
        m["cepPubWesenheitErr"] = fmt(same_index[0]["err"], 2)
    m["cepMinusLpv"] = fmt(d.mean() - d_lpv.mean(), 3)
    m["cepLpvTension"] = f"{lpv_tension:.1f}"
    m["cepMinusLit"] = fmt(d.mean() - lit, 3)
    m["cepLitTension"] = f"{lit_tension:.1f}"


# ---------------------------------------------------------------------------
# Section 6.4: published offsets by tracer (Figure 8)
# ---------------------------------------------------------------------------
def lpv_result(cfg: dict) -> tuple[float, float, float]:
    """Mean, statistical and total uncertainty of the LPV offset (Table 3)."""
    with xr.open_dataset(_path(cfg["cache"])) as ds:
        d = ds["d"].values[..., 0].ravel()
    with xr.open_dataset(_path(cfg["variants_cache"])) as vs:
        sys_tot = float(np.sqrt(sum(v**2 for v in budget_terms(vs).values())))
    stat = float(d.std(ddof=1))
    return float(d.mean()), stat, float(np.hypot(stat, sys_tot))


def cepheid_result(cfg: dict) -> tuple[float, float, float]:
    """Mean, statistical and total uncertainty of the Cepheid offset (Sec. 6.3)."""
    with xr.open_dataset(_path(cfg["cache"])) as ds:
        d = ds["d"].values[..., 0].ravel()
    with xr.open_dataset(_path(cfg["variants_cache"])) as vs:
        groups = vs["group"].values.astype(str)
        shifts = np.abs(vs["d_mean"].values - d.mean())
        terms = [float(shifts[groups == g].max()) for g, _ in CEPHEID_BUDGET]
    stat = float(d.std(ddof=1))
    return float(d.mean()), stat, float(np.hypot(stat, np.sqrt(np.sum(np.square(terms)))))


NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}
# Published LPV offsets the text discusses: macro tag -> BibTeX key.
LPV_PUBLISHED = {"Kiss": "2004MNRAS.347L..83K", "Tabur": "Tabur2010"}


def tracer_numbers(lpv_cfg: dict, cep_cfg: dict, rep: Report) -> None:
    """Published offsets by tracer (Figure 8) against the two results of this paper."""
    rows = load_literature()
    m = rep.macros
    # Problems that would leave a macro of Sec. 6.4 undefined, or a row
    # unreadable, are fatal: no file is written, with or without --no-check.
    if not all(row_complete(r) for r in rows):
        rep.fatal.append(f"tracers: {LITERATURE_TABLE} has an incomplete row")
        return
    try:
        deb = literature_benchmark(rows, lpv_cfg["lit_delta_mu"])
    except ValueError as err:
        rep.fatal.append(f"tracers: {err}")
        return
    by_key = {r["key"]: r for r in rows if r["tracer"] == "Long-period variables"}
    absent = sorted(set(LPV_PUBLISHED.values()) - set(by_key))
    if absent:
        rep.fatal.append(f"tracers: the text discusses {', '.join(absent)}; its row is missing")
        return
    d_lpv, _, lpv_tot = lpv_result(lpv_cfg)
    d_cep, _, cep_tot = cepheid_result(cep_cfg)
    # Figure 8 draws these two functions' values; they must be the paper's.
    rep.check(
        (fmt(d_lpv, 3), fmt(lpv_tot, 3)) == (m.get("dLMCSMC"), m.get("dLMCSMCtot")),
        "tracers: the LPV value drawn in Figure 8 != Table 3",
    )
    rep.check(
        (fmt(d_cep, 3), fmt(cep_tot, 3)) == (m.get("cepD"), m.get("cepDTot")),
        "tracers: the Cepheid value drawn in Figure 8 != Sec. 6.3",
    )
    # Every plotted measurement is cited in the paper.
    cited = cited_keys(_path("writeup/Distance.tex").read_text())
    for r in rows:
        rep.check(r["key"] in cited, f"tracers: Distance.tex does not cite {r['key']}")
    # The band of Figure 8 is the first row (``deb``): the eclipsing-binary
    # value the text compares with, with the uncertainty its paper prints.
    kinds = list(dict.fromkeys(r["tracer"] for r in rows))
    rep.check(len(kinds) in NUMBER_WORDS, "tracers: no word for the number of tracers")
    rep.check(set(by_key) == set(LPV_PUBLISHED.values()), "tracers: published LPV rows changed")
    for tag, key in LPV_PUBLISHED.items():
        r = by_key[key]
        tension = (d_lpv - r["value"]) / np.hypot(lpv_tot, r["err"])
        # The text says ours is higher than each and prints the difference.
        rep.check(tension > 0, f"tracers: LPV offset is not above {key} ({tension:.1f} sigma)")
        m[f"lpvPub{tag}"] = fmt(r["value"], 2)
        m[f"lpvPub{tag}Err"] = fmt(r["err"], 2)
        m[f"lpvPub{tag}Diff"] = fmt(d_lpv - r["value"], 3)
        m[f"lpvPub{tag}Tension"] = f"{tension:.1f}"
    m["tracerN"] = str(len(rows))
    m["tracerKinds"] = NUMBER_WORDS.get(len(kinds), str(len(kinds)))
    m["tracerLo"] = fmt(min(r["value"] for r in rows), 2)
    m["tracerHi"] = fmt(max(r["value"] for r in rows), 2)
    m["debPrintedErr"] = fmt(deb["err"], 3)


# Largest difference of log-likelihood at which two EM runs count as having
# ended at the same likelihood (the differences are below 0.001 or above 0.01).
JUDGE_EM_SAME = 0.001
# Kinds of simulated plane the text of Sec. 3.2 names; a change of the suite
# has to change the text.
JUDGE_KINDS = (
    "four_lines",
    "four_lines_pair",
    "background_only",
    "bulk_only",
    "one_line",
    "crossing",
    "parallel_5sigma",
    "parallel_2sigma",
    "cepheid_like",
    "lpv_like",
)


def judge_numbers(cfg: dict, rep: Report) -> None:
    """The visual choice of K and of the starting lines, validated on simulations (Sec. 3.2).

    Reads the scores of both attempts (JSON written by
    ``experiments/judge_score_sims.py`` from the committed records; no API
    is called) and checks every statement the text makes about them.
    """
    m = rep.macros
    scorer = load_experiment("judge_score_sims")
    res = json.loads(_path(cfg["cache"]).read_text())
    sims = res["simulations"]

    def check(ok, message):
        rep.check(bool(ok), f"judge: {message}")

    def word(n):
        check(n in NUMBER_WORDS, f"no word for the number {n}")
        return NUMBER_WORDS.get(n, str(n))

    # The scores belong to the configured procedure and to the records on disk.
    for key, value in scorer.load_driver().procedure(cfg).items():
        check(res.get(key) == value, f"scores were made with another {key}")
    check(
        res.get("records_sha256") == scorer.records_sha256(_path(cfg["records"])),
        "scores are not those of the records on disk; rerun experiments/judge_score_sims.py",
    )
    # ...to the code that scores as it is now...
    stored = res.get("code_sha256") or {}
    edited = [name for name, h in scorer.code_sha256().items() if stored.get(name) != h]
    check(
        not edited,
        f"the scoring code changed since the scores were made ({', '.join(edited)}); "
        "rerun experiments/judge_score_sims.py",
    )
    # ...and to the simulations as the code makes them now (points and truth).
    suite = scorer.simulation_suite(cfg["sim_seed"], cfg["realizations"])
    check([s.name for s in suite] == list(sims), "the suite of simulations is not the scored one")
    changed = [
        s.name
        for s in suite
        if sims.get(s.name, {}).get("inputs_sha256") != scorer.simulation_sha256(s)
    ]
    check(
        not changed,
        f"simulations changed since they were scored ({', '.join(changed)}); make their runs "
        "again (experiments/judge_propose.py --redo-stale) and rerun experiments/judge_score_sims.py",
    )
    for part, keys in (("bar", scorer.BAR_SETTINGS), ("scoring", scorer.SCORING_SETTINGS)):
        check(
            res.get(part) == {k: cfg[k] for k in keys},
            f"scores were made with other settings ({part}); rerun experiments/judge_score_sims.py",
        )
    # The pictures: every record was made with the configured bin sizes
    # (checked by the scorer, which stores them with the scores).
    check(res.get("bins") == sorted(cfg["bins"]), "scores were made from other bin sizes")
    check(not cfg["second_role"], "the text describes runs without a second role")
    check(cfg["min_support"] == 0.5, "the text says a line needs half of the runs")
    check(cfg["alt_support"] == 0.5, "the text says half of the runs must name the true K")
    check(cfg["consensus_line_sigma"] == 1.0, "the text says within one intrinsic scatter")

    runs, real = cfg["runs"], cfg["realizations"]
    kinds = res["kinds"]
    check(tuple(kinds) == JUDGE_KINDS, "the kinds of simulation are not those the text names")
    check(len(sims) == len(kinds) * real, "datasets != kinds x realizations")
    check(res["complete"] and all(s["n_runs"] == runs for s in sims.values()), "runs are missing")
    check(res["meets_bar"] is True, "the text says the bar is met")
    usable = sum(s.get("n_usable", 0) for s in sims.values())
    check(usable == len(sims) * runs, "the text says every run returned a proposal")
    # A dataset on which no run returned a proposal has no consensus.
    for n, s in sims.items():
        check("consensus" in s, f"{n} has no consensus (no run returned a usable proposal)")

    def consensus_of(s):
        return s.get("consensus") or {}

    sep = {n: s for n, s in sims.items() if s["separable"]}
    insep = {n: s for n, s in sims.items() if not s["separable"]}
    check({s["kind"] for s in insep.values()} == {"parallel_2sigma"}, "inseparable kinds changed")
    check(res["n_separable"] == len(sep), "count of separable datasets")
    right = [n for n, s in sep.items() if s["consensus_right"]]
    check(res["n_separable_right"] == len(right), "count of separable datasets that are right")
    need = int(np.ceil(cfg["suite_pass_rate"] * len(sep) - 1e-9))
    kind_need = int(np.ceil(cfg["kind_pass_rate"] * real - 1e-9))

    # The one miss, as the text describes it: a cloud with no line on which
    # the runs split, the consensus still having no line.
    wrong = [s for n, s in sep.items() if n not in right]
    check(len(wrong) == 1 and wrong[0]["kind"] == "bulk_only", "the text describes one miss")
    miss = wrong[0] if wrong else next(iter(sep.values()))
    miss_votes = {int(k): v for k, v in miss["k_votes"].items()}
    check(set(miss_votes) == {0, 1}, "the miss: runs gave K = 0 or 1")
    check(consensus_of(miss).get("k") == 0, "the miss: the consensus has no line")

    # Lines and offsets of the consensus.
    cons = [consensus_of(s) for s in sep.values()]
    line_errors = [c["line_error_max"] for c in cons if c.get("line_error_max") is not None]
    line_max = max(line_errors, default=np.nan)
    check(line_max <= cfg["consensus_line_sigma"], "a consensus line is further than the bar")
    check(
        all(consensus_of(s).get("n_found", 0) == s["k_true"] for s in sep.values()),
        "the text says no true line is missed",
    )
    offsets = [abs(c["offset_error"]) for c in cons if c.get("offset_error") is not None]
    pairs = [s for s in sep.values() if s["n_panels"] == 2]
    check(
        all(s["k_true"] > 0 and consensus_of(s).get("offset_error") is not None for s in pairs),
        "the text gives an offset for every separable dataset with two samples",
    )
    offset_bound = np.ceil(max(offsets, default=np.nan) * 100) / 100

    # The pair of lines that cannot be told apart by eye.
    check(all(set(s["k_votes"]) == {"1"} for s in insep.values()), "inseparable: every run K = 1")
    check(all(s["confidence"]["high"] == runs for s in insep.values()), "inseparable: confidence")
    naming = min(s["n_naming_true_k"] for s in insep.values())
    check(naming >= cfg["alt_support"] * runs, "inseparable: the true K is not named")

    # Single runs.
    by_kind = {
        k: sum(s["k_true_votes"] for s in sep.values() if s["kind"] == k)
        for k in kinds
        if kinds[k]["separable"]
    }
    per_kind = real * runs
    partial = {k: v for k, v in by_kind.items() if v != per_kind}
    check(set(partial) == {"bulk_only", "lpv_like"}, "single runs: the kinds with a wrong K")

    # EM from the consensus against EM from the truth.
    # The text counts the separable datasets that have a line (the scores
    # may hold comparisons of other datasets too; they are not counted).
    em = {n: consensus_of(s).get("em") or {} for n, s in sep.items() if s["k_true"] > 0}
    gaps = {}
    for n, e in em.items():
        gap = e.get("log_lik_gap")
        if gap is not None and np.isfinite(gap):
            gaps[n] = gap
        else:
            check(False, f"EM comparison of {n} was not made: {e.get('unavailable', 'missing')}")
    differ = {n: g for n, g in gaps.items() if abs(g) > JUDGE_EM_SAME}
    check(all(sims[n]["kind"] == "lpv_like" for n in differ), "EM differs outside lpv_like")
    check(all(abs(g) > 0.01 for g in differ.values()), "EM: a difference between 0.001 and 0.01")

    m["judgeModel"] = cfg["model"]
    m["judgeBins"] = word(len(cfg["bins"]))
    m["judgeMaxZooms"] = word(cfg["max_zooms"])
    m["judgeMatchTolPct"] = f"{100 * cfg['match_tol']:g}"
    m["judgeRuns"] = word(runs)
    m["judgeKinds"] = word(len(kinds))
    m["judgeRealizations"] = word(real)
    m["judgeNDatasets"] = str(len(sims))
    m["judgeNRuns"] = str(len(sims) * runs)
    m["judgeMinSep"] = f"{MIN_SEPARATION:g}"
    m["judgeSuitePct"] = f"{100 * cfg['suite_pass_rate']:g}"
    m["judgeNSeparable"] = str(len(sep))
    m["judgeNSeparableNeed"] = str(need)
    m["judgeKindNeed"] = word(kind_need)
    m["judgeNSeparableRight"] = str(len(right))
    m["judgeMissLineRuns"] = word(miss_votes.get(1, 0))
    m["judgeWorstLine"] = fmt(line_max, 2)
    m["judgeOffsetBound"] = fmt(offset_bound, 2)
    m["judgeInsepNamingMin"] = word(naming)
    m["judgeSingleRight"] = str(sum(by_kind.values()))
    m["judgeSingleN"] = str(len(sep) * runs)
    m["judgeSinglePerKind"] = str(per_kind)
    m["judgeSingleBulkRight"] = str(by_kind.get("bulk_only", 0))
    m["judgeSingleLpvRight"] = str(by_kind.get("lpv_like", 0))
    m["judgeEmTol"] = f"{JUDGE_EM_SAME:g}"
    m["judgeEmN"] = str(len(gaps))
    m["judgeEmSame"] = str(len(gaps) - len(differ))
    m["judgeEmDiffer"] = word(len(differ))
    m["judgeEmHigher"] = word(sum(g > 0 for g in differ.values()))

    # The first attempt (frozen): what the text says failed.
    first = json.loads(_path(cfg["first_scores"]).read_text())
    fsims = first["simulations"]
    check(
        first["complete"] and first["meets_bar"] is False, "the text says the first attempt failed"
    )
    check(first["model"] == cfg["model"], "the two attempts used different models")
    fsep = {n: s for n, s in fsims.items() if s["separable"]}
    failed = {n: s for n, s in fsep.items() if not s["meets_bar"]}
    check(set(failed) == {"bulk_only", "lpv_like"}, "the first attempt's failed cases")
    f_runs = {s["n_runs_required"] for s in fsims.values()}
    check(f_runs == {runs}, "the first attempt's runs per case")

    def k_right(s):  # runs of a first-attempt case that gave the true K
        return s["k_votes"].get(str(s["k_true"]), 0)

    clean = [n for n, s in fsep.items() if k_right(s) == runs]
    check(len(clean) == len(fsep) - len(failed), "the first attempt's other cases: K right in all")
    f_right = {k_right(s) for s in failed.values()}
    check(len(f_right) == 1, "the first attempt: the two failed cases have the same count")
    m["judgeFirstCases"] = word(len(fsims))
    m["judgeFirstNRuns"] = str(len(fsims) * runs)
    m["judgeFirstFailRight"] = word(min(f_right))
    m["judgeFirstClean"] = word(len(clean))


# ---------------------------------------------------------------------------
# Provenance (writeup/generated/provenance.csv)

RUNS_REL = "figures_and_tables/runs.toml"
THIS_REL = "figures_and_tables/generate_paper_numbers.py"
# Read only to learn which papers the text cites (Sec. 6.4); hashing them would
# make every edit of the prose stale the provenance table.
UNHASHED = {"writeup/Distance.tex", "writeup/references.bib"}
# Script that renders each figure of the paper (stems of runconfig._FIGURE_INPUTS).
FIGURE_SCRIPTS = {
    "fig2_mcmc_two_line": "figures_and_tables/generate_figure2.py",
    "fig3_em_mcmc_comparison": "figures_and_tables/generate_figure3_and_4.py",
    "fig4_corner_plot": "figures_and_tables/generate_figure3_and_4.py",
    "fig5_distance_modulus": "figures_and_tables/generate_figure5.py",
    "fig6_lmc_smc_distance": "figures_and_tables/generate_figure6.py",
    "fig7_cepheid_distance": "figures_and_tables/generate_figure7.py",
    "fig8_tracer_comparison": "figures_and_tables/generate_figure8.py",
}
PROVENANCE_COLUMNS = ("kind", "name", "value", "code", "source", "source_sha256")


def _section(rep: Report, func, *args) -> None:
    """Run one section and record, for each macro and table it makes, what it read."""
    global _READ
    macros, tables = dict(rep.macros), set(rep.tables)
    _READ = set()
    try:
        func(*args, rep)
        read = tuple(sorted(_READ | {RUNS_REL}))
    finally:
        _READ = None
    made = [("macro", k) for k, v in rep.macros.items() if macros.get(k) != v]
    made += [("table", k) for k in rep.tables if k not in tables]
    for key in made:
        rep.sources[key] = (func.__name__, read)


def source_sha256(rel: str) -> str:
    """SHA-256 of a file, or one fingerprint of every file under a directory."""
    if rel in UNHASHED:
        return ""
    path = REPO_ROOT / rel
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    files = (q for q in path.rglob("*") if q.is_file())
    # Skip hidden files (.DS_Store and the like): they are not committed.
    for f in sorted(
        q for q in files if not any(part.startswith(".") for part in q.relative_to(path).parts)
    ):
        digest.update(f.relative_to(path).as_posix().encode())
        digest.update(bytes.fromhex(sha256_file(f)))
    return digest.hexdigest()


def render_provenance(rep: Report, figures_dir: Path | None = None) -> str:
    """One row per (value, source file): the paper's numbers, tables and figures.

    Macros and tables: ``value`` is the text the paper prints, ``code`` the
    section of this script that computed it, ``source`` a file it read (every
    section also reads runs.toml). Figures: ``value`` is the SHA-256 of the
    PDF and ``source``/``source_sha256`` are the inputs its renderer recorded
    in ``<figure>.provenance.json`` (scripts/check_paper_consistency.py checks
    those against the files on disk).
    """
    figures_dir = REPO_ROOT / "writeup" / "figures" if figures_dir is None else figures_dir
    rows = []
    hashes: dict[str, str] = {}
    for (kind, name), (func, read) in sorted(rep.sources.items()):
        value = rep.macros[name] if kind == "macro" else ""
        if kind == "table":
            value = hashlib.sha256(rep.tables[name].encode()).hexdigest()
        for rel in read:
            if rel not in hashes:
                hashes[rel] = source_sha256(rel)
            rows.append((kind, name, value, f"{THIS_REL}::{func}", rel, hashes[rel]))
    for stem, script in sorted(FIGURE_SCRIPTS.items()):
        record_path = figures_dir / f"{stem}.provenance.json"
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text())
        for rel, digest in sorted(record["inputs"].items()):
            rows.append(("figure", f"{stem}.pdf", record["output"], script, rel, digest))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(PROVENANCE_COLUMNS)
    writer.writerows(rows)
    return out.getvalue()


def compute_all() -> Report:
    runs = load_runs()
    require_real_caches(configured_caches(runs))
    rep = Report()
    _section(rep, fig2_numbers, runs["fig2"])
    _section(rep, fig34_numbers, runs["fig3_4"])
    _section(rep, fig5_numbers, runs["fig5"], runs["fig5_coverage"], runs["fig5_coverage_curved"])
    _section(rep, lmc_smc_numbers, runs["lmc_smc"], runs["lmc_smc_conditional"])
    _section(rep, ungated_numbers, runs["lmc_smc_ungated"], runs["lmc_smc"])
    _section(rep, cepheid_numbers, runs["cepheids"], runs["lmc_smc"])
    _section(rep, tracer_numbers, runs["lmc_smc"], runs["cepheids"])
    _section(rep, judge_numbers, runs["judge"])
    return rep


def write_all(rep: Report, outdir: Path | None = None) -> list[Path]:
    header = "Numbers reported in Distance.tex.\nRegenerate: uv run python figures_and_tables/generate_paper_numbers.py"
    paths = [write_generated("numbers.tex", render_macros(rep.macros, header), outdir)]
    for name, text in rep.tables.items():
        paths.append(
            write_generated(name, "% AUTO-GENERATED FILE -- DO NOT EDIT BY HAND.\n" + text, outdir)
        )
    paths.append(write_generated("provenance.csv", render_provenance(rep), outdir))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=None, help="output directory")
    parser.add_argument(
        "--no-check", action="store_true", help="write the files even if an invariant fails"
    )
    args = parser.parse_args(argv)

    rep = compute_all()
    if rep.fatal:
        print("\nCANNOT GENERATE THE NUMBERS:", file=sys.stderr)
        for msg in rep.fatal + rep.failures:
            print(f"  - {msg}", file=sys.stderr)
        print("nothing written", file=sys.stderr)
        return 1
    if rep.failures:
        print("\nINVARIANT FAILURES:", file=sys.stderr)
        for msg in rep.failures:
            print(f"  - {msg}", file=sys.stderr)
        if not args.no_check:
            # A failed check can mean a cache made with other settings: do not
            # write numbers that mix the two.
            print("nothing written (--no-check writes anyway)", file=sys.stderr)
            return 1
    for path in write_all(rep, args.outdir):
        print(f"wrote {path}")
    if not rep.failures:
        print("all invariants hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
