#!/usr/bin/env python
"""Figure 6: joint LMC-SMC fit of the OGLE LPV sequences (Sec. 6.2).

Left: posterior of the relative distance modulus d (all chains of the
primary fit, experiments/fit_ogle_joint.py; d is the mean of the
per-sequence offsets) with its posterior s.d. and the total (with the
analysis systematics of Table 3), the eclipsing-binary value, and each
sequence's own offset (posterior mean and s.d.).
Right: the LMC (top) and SMC (bottom) period-Wesenheit planes. Stars are
colored by the region (sequence) they fall in; the curves are the shared
lines (posterior means) drawn over each region's period range, shifted by
each sequence's posterior-mean offset d + delta_j for the SMC.

Intercepts in the cache are at x = log10(P) = 0: y = a + b x.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_paper_numbers import budget_terms  # noqa: E402
from runconfig import (  # noqa: E402
    REPO_ROOT,
    load_run,
    provenance_snapshot,
    render_locked,
    write_provenance,
)

from multiline.ogle import load_ogle_lpvs, load_polygons, select_in_regions  # noqa: E402

CFG = load_run("lmc_smc")
# tab10 without its gray (index 7): gray marks stars outside every region.
COLORS = plt.cm.tab10([0, 1, 2, 3, 4, 5, 6, 8, 9])


@render_locked("fig6_lmc_smc_distance")
def main():
    snapshot = provenance_snapshot("fig6_lmc_smc_distance", {"lmc_smc": CFG})
    ds = xr.open_dataset(REPO_ROOT / CFG["cache"])
    d = ds["d"].values[..., 0].ravel()
    K = ds.sizes["component"]
    a = ds["intercept"].values.reshape(-1, K).mean(axis=0)
    b = ds["slope"].values.reshape(-1, K).mean(axis=0)
    d_mean = d.mean()

    # The error budget's total (Table 3), computed from the variants cache the
    # same way generate_paper_numbers.py does, so the figure never depends on
    # a stale numbers.tex.
    with xr.open_dataset(REPO_ROOT / CFG["variants_cache"]) as vs:
        terms = budget_terms(vs)
    sys_tot = float(np.sqrt(sum(v**2 for v in terms.values())))
    stat = d.std(ddof=1)

    fig = plt.figure(figsize=(13, 7.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1, 1.4], hspace=0.08, wspace=0.25)
    ax_post = fig.add_subplot(gs[:, 0])
    ax_smc = fig.add_subplot(gs[1, 1])
    ax_lmc = fig.add_subplot(gs[0, 1], sharex=ax_smc)

    ax_post.hist(d, bins=60, density=True, color="steelblue", alpha=0.75, edgecolor="none")
    ax_post.axvline(d_mean, color="k", lw=1.5, label=f"$d = {d_mean:.3f}$")
    ymax = ax_post.get_ylim()[1]
    ax_post.set_ylim(0, 1.42 * ymax)  # room above the histogram for the bars and the legend
    ax_post.errorbar(
        d_mean,
        1.10 * ymax,
        xerr=stat,
        fmt="none",
        ecolor="k",
        capsize=4,
        lw=2,
        label="posterior s.d.",
    )
    if sys_tot is not None:
        tot = np.hypot(stat, sys_tot)
        ax_post.errorbar(
            d_mean,
            1.04 * ymax,
            xerr=tot,
            fmt="none",
            ecolor="0.4",
            capsize=4,
            lw=1.5,
            label="with analysis systematics",
        )
        lit_lo = CFG["lit_delta_mu"] - CFG["lit_delta_mu_err"] - 0.01
        lit_hi = CFG["lit_delta_mu"] + CFG["lit_delta_mu_err"] + 0.01
    # Each sequence's own offset d + delta_j, in the sequence's color.
    dk = ds["d_component"].values[:, :, 0, :].reshape(-1, K)
    if sys_tot is not None:  # wide enough for the posterior, the benchmark and every sequence
        seq_lo = float(np.min(dk.mean(axis=0) - dk.std(axis=0))) - 0.01
        seq_hi = float(np.max(dk.mean(axis=0) + dk.std(axis=0))) + 0.015
        ax_post.set_xlim(
            min(d_mean - 3.2 * tot, lit_lo, seq_lo), max(d_mean + 3.2 * tot, lit_hi, seq_hi)
        )
    for k in range(K):
        ax_post.errorbar(
            dk[:, k].mean(),
            (0.70 - 0.07 * k) * ymax,
            xerr=dk[:, k].std(),
            fmt="o",
            ms=4,
            color=COLORS[k],
            ecolor=COLORS[k],
            capsize=2,
            lw=1.2,
            label="sequence offsets" if k == 0 else None,
        )
        ax_post.annotate(
            str(k + 1),
            (dk[:, k].mean() + dk[:, k].std(), (0.70 - 0.07 * k) * ymax),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=COLORS[k],
        )
    lit, lit_err = CFG["lit_delta_mu"], CFG["lit_delta_mu_err"]
    ax_post.axvspan(lit - lit_err, lit + lit_err, color="darkorange", alpha=0.3, lw=0)
    ax_post.axvline(lit, color="darkorange", lw=1.5, label="eclipsing binaries")
    ax_post.set_xlabel("Relative distance modulus $d$ (mag)", fontsize=12)
    ax_post.set_ylabel("Posterior density", fontsize=12)
    ax_post.legend(fontsize=9, loc="upper center", ncol=2)

    offsets = dk.mean(axis=0)  # per-sequence SMC - LMC offsets
    for ax, gal, shift in ((ax_lmc, "lmc", np.zeros(K)), (ax_smc, "smc", offsets)):
        x, w, _ = load_ogle_lpvs(REPO_ROOT / CFG[f"data_{gal}"], CFG["w_coef"])
        polys = load_polygons(REPO_ROOT / CFG[f"regions_{gal}"])
        keep, _, gate = select_in_regions(x, w, polys)
        ax.scatter(x, w, s=0.3, c="0.8", rasterized=True, lw=0)
        k_of = np.argmax(gate, axis=1)
        for k in range(K):
            m = k_of == k
            ax.scatter(
                x[keep][m], w[keep][m], s=0.6, color=COLORS[k], alpha=0.35, lw=0, rasterized=True
            )
            xs = np.linspace(polys[k][:, 0].min(), polys[k][:, 0].max(), 50)
            ax.plot(xs, a[k] + b[k] * xs + shift[k], color="k", lw=1.6)
            ax.plot(xs, a[k] + b[k] * xs + shift[k], color=COLORS[k], lw=1.0)
        ax.set_ylim(15.0 if gal == "lmc" else 15.5, 7.0 if gal == "lmc" else 7.5)
        ax.set_ylabel(f"$W_{{JK}}$ ({gal.upper()}, mag)", fontsize=11)
        ax.set_xlim(0.6, 3.3)
    ax_smc.set_xlabel(r"$\log_{10}(P/\mathrm{day})$", fontsize=11)
    plt.setp(ax_lmc.get_xticklabels(), visible=False)

    out_png = REPO_ROOT / "writeup" / "figures" / "fig6_lmc_smc_distance.png"
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=150, bbox_inches="tight")
    write_provenance(out_pdf, snapshot=snapshot)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
