#!/usr/bin/env python
"""Figure 7: region-free joint fit of the OGLE classical Cepheids (Sec. 6.3).

Left: posterior of the SMC - LMC offset d of the primary fit
(experiments/fit_cepheid_joint.py: periods above the configured minimum, one
offset for both sequences), the eclipsing-binary value, the LPV result with
its total uncertainty (Table 3), and the offsets of the two sequences from
the per-sequence variant.
Right: the LMC (top) and SMC (bottom) period-Wesenheit planes. Stars in the
fit are colored by their most probable component (the two lines or the
background); stars at shorter periods, not in the primary fit, are gray. The
lines are the posterior means, shifted by d for the SMC (dashed where they are
extrapolated below the period cut).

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

from multiline.cepheids import load_ogle_cepheids  # noqa: E402

CFG = load_run("cepheids")
LPV = load_run("lmc_smc")
LINE_COLORS = ("tab:blue", "tab:red")  # brighter (overtone) sequence first
BACKGROUND_COLOR = "0.25"


def lpv_result():
    """Mean, posterior s.d. and total uncertainty of the LPV offset (as in Table 3)."""
    with xr.open_dataset(REPO_ROOT / LPV["cache"]) as ds:
        d = ds["d"].values[..., 0].ravel()
    with xr.open_dataset(REPO_ROOT / LPV["variants_cache"]) as vs:
        sys_tot = float(np.sqrt(sum(v**2 for v in budget_terms(vs).values())))
    return float(d.mean()), float(np.hypot(d.std(ddof=1), sys_tot))


@render_locked("fig7_cepheid_distance")
def main():
    snapshot = provenance_snapshot("fig7_cepheid_distance", {"cepheids": CFG, "lmc_smc": LPV})
    ds = xr.open_dataset(REPO_ROOT / CFG["cache"])
    vs = xr.open_dataset(REPO_ROOT / CFG["variants_cache"])
    K = ds.sizes["component"]
    d = ds["d"].values[..., 0].ravel()
    a = ds["intercept"].values.reshape(-1, K).mean(axis=0)
    b = ds["slope"].values.reshape(-1, K).mean(axis=0)
    # Brighter sequence first, so the colors mean the same in both panels.
    order = np.argsort(a + b * CFG["logp_ref"])

    fig = plt.figure(figsize=(13, 7.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1, 1.4], hspace=0.08, wspace=0.25)
    ax_post = fig.add_subplot(gs[:, 0])
    ax_smc = fig.add_subplot(gs[1, 1])
    ax_lmc = fig.add_subplot(gs[0, 1], sharex=ax_smc)

    ax_post.hist(d, bins=50, density=True, color="steelblue", alpha=0.75, edgecolor="none")
    ax_post.axvline(d.mean(), color="k", lw=1.5, label=f"Cepheids: $d = {d.mean():.3f}$")
    ymax = ax_post.get_ylim()[1]
    ax_post.set_ylim(0, 1.6 * ymax)  # room above the histogram for the bars and the legend
    lit, lit_err = LPV["lit_delta_mu"], LPV["lit_delta_mu_err"]
    ax_post.axvspan(lit - lit_err, lit + lit_err, color="darkorange", alpha=0.3, lw=0)
    ax_post.axvline(lit, color="darkorange", lw=1.5, label="eclipsing binaries")
    lpv, lpv_tot = lpv_result()
    ax_post.errorbar(
        lpv,
        1.17 * ymax,
        xerr=lpv_tot,
        fmt="s",
        ms=5,
        color="0.3",
        capsize=4,
        lw=1.5,
        label="LPVs (total uncertainty)",
    )
    seq = vs.sel(variant="per_sequence")
    names = ("first-overtone", "fundamental")  # sequence 0 is the brighter one
    for j in range(K):
        ax_post.errorbar(
            float(seq["sequence_offset"][j]),
            (1.09 - 0.06 * j) * ymax,
            xerr=float(seq["sequence_offset_sd"][j]),
            fmt="o",
            ms=4,
            color=LINE_COLORS[j],
            capsize=3,
            lw=1.2,
            label=f"{names[j]} offset",
        )
    ax_post.set_xlabel("Relative distance modulus $d$ (mag)", fontsize=12)
    ax_post.set_ylabel("Posterior density", fontsize=12)
    ax_post.legend(fontsize=8.5, loc="upper center", ncol=2, columnspacing=1.0)

    x, w, gal = ds["x"].values, ds["w"].values, ds["galaxy"].values
    # Most probable component: the lines, then the background.
    prob = np.column_stack([ds["alloc_prob"].values, ds["alloc_prob_background"].values])
    best = np.argmax(prob, axis=1)
    xs = np.array([CFG["logp_min"], 2.15])
    xs_short = np.array([-0.65, CFG["logp_min"]])  # extrapolation below the period cut
    for ax, s, name in ((ax_lmc, 0, "lmc"), (ax_smc, 1, "smc")):
        every = load_ogle_cepheids(REPO_ROOT / CFG[f"data_{name}"], CFG["w_coef"])
        ax.scatter(every["x"], every["w"], s=1.5, c="0.8", lw=0, rasterized=True)
        m = gal == s
        ax.scatter(
            x[m & (best == K)], w[m & (best == K)], s=5, c=BACKGROUND_COLOR, marker="x", lw=0.6
        )
        for j, k in enumerate(order):
            sel = m & (best == k)
            ax.scatter(x[sel], w[sel], s=2.5, color=LINE_COLORS[j], alpha=0.5, lw=0)
            ax.plot(xs, a[k] + b[k] * xs + s * d.mean(), color="k", lw=1.2)
            ax.plot(xs_short, a[k] + b[k] * xs_short + s * d.mean(), color="k", lw=0.8, ls="--")
        ax.axvline(CFG["logp_min"], color="0.5", lw=0.8, ls=":")
        ax.set_ylim(18.2 if s == 0 else 18.7, 9.0 if s == 0 else 9.5)
        ax.set_ylabel(f"$W_I$ ({name.upper()}, mag)", fontsize=11)
        ax.set_xlim(-0.65, 2.2)
    ax_smc.set_xlabel(r"$\log_{10}(P/\mathrm{day})$", fontsize=11)
    plt.setp(ax_lmc.get_xticklabels(), visible=False)

    out_png = REPO_ROOT / "writeup" / "figures" / "fig7_cepheid_distance.png"
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=150, bbox_inches="tight")
    write_provenance(out_pdf, snapshot=snapshot)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
