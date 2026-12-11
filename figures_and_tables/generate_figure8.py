#!/usr/bin/env python
"""Figure 8: the SMC - LMC distance-modulus difference by tracer.

Published determinations (data/literature_delta_mu.toml: the value and the
uncertainty each paper prints for the difference) and the two results of this
paper with their total uncertainties: the long-period variables (Table 3) and
the classical Cepheids (Sec. 6.3). The band is the eclipsing-binary value of
the first row of the table, as printed there.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_paper_numbers import (  # noqa: E402
    cepheid_result,
    literature_benchmark,
    load_literature,
    lpv_result,
)
from runconfig import (  # noqa: E402
    REPO_ROOT,
    load_run,
    provenance_snapshot,
    render_locked,
    write_provenance,
)

TRACER_COLORS = {
    "Eclipsing binaries": "darkorange",
    "Classical Cepheids": "tab:blue",
    "Type II Cepheids": "tab:cyan",
    "RR Lyrae": "tab:green",
    "Tip of the red giant branch": "tab:brown",
    "Red clump": "tab:purple",
    "Long-period variables": "tab:red",
}


def entries(rows, ours):
    """(tracer, label, value, err, ours?) in plotting order.

    Tracers in the order of the table; within a tracer the published values
    in table order, then this paper's.
    """
    out = []
    for tracer in dict.fromkeys(r["tracer"] for r in rows):
        out += [
            (tracer, r["label"], r["value"], r["err"], False) for r in rows if r["tracer"] == tracer
        ]
        out += [(tracer, label, value, err, True) for t, label, value, err in ours if t == tracer]
    return out


def our_results(lpv_cfg: dict, cep_cfg: dict) -> list[tuple]:
    """(tracer, label, value, total uncertainty) of the two results of this paper."""
    lpv, _, lpv_tot = lpv_result(lpv_cfg)
    cep, _, cep_tot = cepheid_result(cep_cfg)
    return [
        ("Classical Cepheids", "This work (region-free)", cep, cep_tot),
        ("Long-period variables", "This work", lpv, lpv_tot),
    ]


def draw(rows, ours, benchmark):
    """The figure: ``rows`` and ``ours`` by tracer, the band at ``benchmark``."""
    items = entries(rows, ours)

    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(items) + 1.6))
    ax.axvspan(
        benchmark["value"] - benchmark["err"],
        benchmark["value"] + benchmark["err"],
        color=TRACER_COLORS[benchmark["tracer"]],
        alpha=0.18,
        lw=0,
    )
    ax.axvline(benchmark["value"], color=TRACER_COLORS[benchmark["tracer"]], lw=1.0)
    y, positions, last = 0.0, [], None
    for tracer, _, value, err, mine in items:
        if last is not None and tracer != last:
            y -= 0.6  # a gap between tracers
        last = tracer
        color = TRACER_COLORS[tracer]
        ax.errorbar(
            value,
            y,
            xerr=err,
            fmt="s" if mine else "o",
            ms=7 if mine else 5,
            color=color,
            mfc=color if mine else "white",
            capsize=3,
            lw=1.6 if mine else 1.1,
        )
        positions.append(y)
        y -= 1.0
    ax.set_yticks(positions)
    ax.set_yticklabels([label for _, label, *_ in items], fontsize=9)
    for tick, (*_, mine) in zip(ax.get_yticklabels(), items, strict=True):
        if mine:
            tick.set_fontweight("bold")
    # Tracer names at the right edge, once per group.
    xmax = max(v + e for _, _, v, e, _ in items) + 0.01
    seen = set()
    for (tracer, *_), pos in zip(items, positions, strict=True):
        if tracer not in seen:
            seen.add(tracer)
            ax.text(xmax + 0.005, pos, tracer, fontsize=9, color=TRACER_COLORS[tracer], va="center")
    ax.set_xlim(min(v - e for _, _, v, e, _ in items) - 0.02, xmax + 0.16)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlabel(r"$\mu_{\rm SMC} - \mu_{\rm LMC}$ (mag)", fontsize=11)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return fig, ax


@render_locked("fig8_tracer_comparison")
def main():
    lpv_cfg, cep_cfg = load_run("lmc_smc"), load_run("cepheids")
    snapshot = provenance_snapshot(
        "fig8_tracer_comparison", {"lmc_smc": lpv_cfg, "cepheids": cep_cfg}
    )
    rows = load_literature()
    # The band is the eclipsing-binary value of the first row, as printed
    # there; refuse to draw any other row as the benchmark.
    benchmark = literature_benchmark(rows, lpv_cfg["lit_delta_mu"])
    fig, _ = draw(rows, our_results(lpv_cfg, cep_cfg), benchmark)

    out_png = REPO_ROOT / "writeup" / "figures" / "fig8_tracer_comparison.png"
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=150, bbox_inches="tight")
    write_provenance(out_pdf, snapshot=snapshot)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
