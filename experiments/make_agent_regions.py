#!/usr/bin/env python
"""Write the agent-selected OGLE LPV regions (an independent second selection).

The hand-drawn polygons (experiments/em_initial_regions_{lmc,smc}.json) were
clicked in the interactive tools; the SMC set was made by shifting the LMC set vertically.
This script records a second, independent selection made by an AI agent
(Claude) from gridded log-density images of each galaxy's period-luminosity
plane (log10 P vs W_JK), without reference to the hand-drawn polygons and
drawing the SMC separately from the LMC.

Each region is a band around a ridge the agent identified by eye: a
centerline (a straight segment, or two segments for the bending Mira ridge)
and a half-width in W_JK. Ridges are split at the tip of the red giant branch
(TRGB; W_JK ~ 11.25 in the LMC, ~ 11.95 in the SMC), where the sequences change
slope. Region k is the same sequence in both galaxies, because the joint model
shares slope k between them. The polygons are written in the format the
analysis reads (``points`` plus bounding box), with the reasoning for each.

Usage:
    python experiments/make_agent_regions.py
Outputs:
    experiments/regions/lmc_agent.json, experiments/regions/smc_agent.json
"""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "regions"

# (name, reasoning, centerline [(x, W), ...], half-width in W)
LMC = [
    (
        "A' (below TRGB)",
        "Faint ridge parallel to and ~0.14 dex shorter in period than the dominant "
        "sequence-A ridge; clearest at log P 0.8-1.25.",
        [(0.78, 13.55), (1.30, 11.50)],
        0.20,
    ),
    (
        "A (below TRGB)",
        "Densest ridge in the diagram, W from 13.25 at log P 1.0 to the TRGB at log P 1.48.",
        [(1.00, 13.25), (1.48, 11.33)],
        0.22,
    ),
    (
        "A (above TRGB)",
        "Continuation of the A ridge above the TRGB, slightly steeper, fading by log P 1.76.",
        [(1.48, 11.15), (1.76, 9.96)],
        0.18,
    ),
    (
        "B (below TRGB)",
        "Second dense ridge, ~0.2 dex longer in period than A, ending at the TRGB near log P 1.69.",
        [(1.30, 12.85), (1.69, 11.29)],
        0.22,
    ),
    (
        "C' (above TRGB)",
        "Shallower ridge continuing B above the TRGB (slope ~ -2.5) to log P 2.02.",
        [(1.69, 11.275), (2.02, 10.45)],
        0.14,
    ),
    (
        "C (Mira)",
        "Ridge just brighter than C' at log P 1.76-2.02 that steepens and continues to "
        "W 8.55 at log P 2.38; two segments follow the bend.",
        [(1.76, 10.80), (2.02, 10.15), (2.38, 8.55)],
        0.15,
    ),
    (
        "Long-period bright ridge",
        "Isolated steep ridge from (log P 2.25, W 10.75) to (2.78, 7.95), separated from "
        "the Mira ridge by an empty gap.",
        [(2.22, 10.91), (2.80, 7.84)],
        0.20,
    ),
    (
        "D (long secondary periods)",
        "Broad clump at log P 2.4-2.7, W 11.3-13 and its narrower extension to "
        "(3.1, 9.4); wider band because the clump is broad.",
        [(2.38, 13.01), (3.12, 9.24)],
        0.40,
    ),
]

SMC = [
    (
        "A' (below TRGB)",
        "Faint left wing of the A ridge at log P 0.85-1.25, offset ~0.14 dex as in the LMC; "
        "weaker and less separated than in the LMC.",
        [(0.85, 13.535), (1.25, 12.135)],
        0.18,
    ),
    (
        "A (below TRGB)",
        "Densest SMC ridge, through (1.25, 12.63), ending at the SMC TRGB (W ~ 12.0) near log P 1.42.",
        [(0.98, 13.57), (1.42, 12.03)],
        0.20,
    ),
    (
        "A (above TRGB)",
        "Sparse continuation of A above the TRGB to log P 1.68.",
        [(1.42, 11.95), (1.68, 10.86)],
        0.18,
    ),
    (
        "B (below TRGB)",
        "Second dense ridge through (1.48, 12.5), ending at the TRGB near log P 1.62.",
        [(1.33, 13.055), (1.62, 11.98)],
        0.20,
    ),
    (
        "C' (above TRGB)",
        "Shallow ridge (slope ~ -2.5) continuing B above the TRGB to log P 2.02.",
        [(1.66, 11.85), (2.02, 10.95)],
        0.13,
    ),
    (
        "C (Mira)",
        "Ridge just brighter than C' that steepens past log P 2.03 and continues to W 9.05 "
        "at log P 2.38; overlaps C' more than in the LMC, so both bands are narrow.",
        [(1.78, 11.28), (2.03, 10.62), (2.38, 9.05)],
        0.14,
    ),
    (
        "Long-period bright ridge",
        "Steep isolated ridge through (2.4, 10.4) and (2.6, 9.3).",
        [(2.28, 11.04), (2.74, 8.60)],
        0.20,
    ),
    (
        "D (long secondary periods)",
        "Broad clump at log P 2.45-2.7, W 11.5-13 with an extension to (3.05, 10.2).",
        [(2.40, 13.16), (3.10, 9.94)],
        0.40,
    ),
]


def band_polygon(centerline, hw):
    """Polygon of the band within +-hw (in W) of a piecewise-linear centerline."""
    c = np.asarray(centerline, float)
    upper = [(x, w - hw) for x, w in c]  # brighter edge (smaller W)
    lower = [(x, w + hw) for x, w in c[::-1]]
    return [[round(float(x), 4), round(float(w), 4)] for x, w in upper + lower]


def region_entry(k, name, why, centerline, hw):
    pts = band_polygon(centerline, hw)
    xs, ws = zip(*pts, strict=True)
    c = np.asarray(centerline, float)
    slope = (c[-1, 1] - c[0, 1]) / (c[-1, 0] - c[0, 0])
    return {
        "region_number": k + 1,
        "sequence": name,
        "reasoning": why,
        "centerline": [[float(x), float(w)] for x, w in c],
        "half_width_mag": hw,
        "points": pts,
        "x_min": min(xs),
        "x_max": max(xs),
        "y_min": min(ws),
        "y_max": max(ws),
        "slope_estimate": round(float(slope), 4),
        "intercept_estimate": round(float(c[0, 1] - slope * c[0, 0]), 4),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for gal, spec in (("lmc", LMC), ("smc", SMC)):
        regions = [region_entry(k, *r) for k, r in enumerate(spec)]
        doc = {
            "galaxy": gal.upper(),
            "n_regions": len(regions),
            "selected_by": "AI agent (Claude), from gridded log-density images; see make_agent_regions.py",
            "independent_of": f"experiments/em_initial_regions_{gal}.json",
            "regions": regions,
        }
        path = OUT / f"{gal}_agent.json"
        path.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {path} ({len(regions)} regions)")


if __name__ == "__main__":
    main()
