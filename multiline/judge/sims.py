"""Simulated planes with known truth for the visual judge, and the scores against it.

Each simulation is a set of panels (one or two "galaxies"), the lines that
made them and whether a person could be expected to separate those lines by
eye. The suite has ten *kinds*: the easy cases (shaped like the paper's own
simulated datasets), the cases where the right answer is "none" or "I cannot
tell", and two planes shaped like the real ones. Each kind is drawn several
times (*realizations*) with its own random numbers and with its counts,
scatter, slopes and background varied around the kind's nominal values.

Intercepts are at x = 0. A line's height in panel s is a + offset_s + b x.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from .consensus import match_lines, trace_gap
from .render import panels_sha256
from .schema import Line, Proposal, Trace

__all__ = [
    "MIN_SEPARATION",
    "Simulation",
    "TruthLine",
    "Variation",
    "draw_variation",
    "em_from_start",
    "score_proposal",
    "simulation_suite",
]

# Neighbouring lines of a kind that counts as separable are at least this many
# scatters apart in the kind's better panel, measured at the middle of the
# range of x they share (two scatters is the kind that cannot be separated).
# Lines of different slope may come closer at one end: lines 1 and 4 of
# ``four_lines`` converge toward small x, as in the paper's benchmark, and are
# told apart over the rest of the range. With the unequal weights of the LPV-like plane (0.36
# next to 0.16) the dip between two crests is about 10% of the lower crest at
# 3 scatters, which counting noise hides, and about 37% at 3.5.
MIN_SEPARATION = 3.5


@dataclass(frozen=True)
class TruthLine:
    """A true line: y = a + offset_s + b x in panel s, with stars over ``x_range``.

    ``sigma[s]`` is the total vertical scatter in panel s (intrinsic and
    measurement together); ``panels`` lists the panels that contain the line.
    """

    label: str
    a: float
    b: float
    sigma: tuple[float, ...]
    x_range: tuple[float, float]
    panels: tuple[int, ...]


@dataclass(frozen=True)
class Simulation:
    name: str
    description: str
    panels: tuple
    offsets: tuple[float, ...]
    lines: tuple[TruthLine, ...]
    separable: bool
    kind: str = ""

    @property
    def k(self) -> int:
        return len(self.lines)

    @property
    def n_panels(self) -> int:
        return len(self.panels)

    def truth_line(self, line: TruthLine) -> Line:
        traces = []
        for s in line.panels:
            lo, hi = line.x_range
            y = [line.a + self.offsets[s] + line.b * x for x in (lo, hi)]
            traces.append(Trace(s, ((lo, y[0]), (hi, y[1])), 2 * line.sigma[s], 2 * line.sigma[s]))
        return Line(line.label, tuple(traces), "high")

    def truth_proposal(self) -> Proposal:
        """The truth in the form a run returns (data coordinates; widths of two sigma)."""
        return Proposal(tuple(self.truth_line(ln) for ln in self.lines), "high")


def simulation_sha256(sim: Simulation, decimals=6) -> str:
    """A hash of what a simulation is scored against: its points and its truth.

    Scores stored with this hash can be told from scores of a suite that has
    changed since (other points, other true lines, another offset). Numbers
    are rounded as in ``panels_sha256``.
    """

    def r(values):
        return [round(float(v), decimals) + 0.0 for v in values]

    truth = {
        "offsets": r(sim.offsets),
        "separable": bool(sim.separable),
        "lines": [
            [ln.label, *r([ln.a, ln.b]), r(ln.sigma), r(ln.x_range), [int(s) for s in ln.panels]]
            for ln in sim.lines
        ],
    }
    h = hashlib.sha256(panels_sha256(sim.panels, decimals).encode())
    h.update(json.dumps(truth, sort_keys=True).encode())
    return h.hexdigest()


def _line_points(rng, n, a, b, sigma, x_range, crowd=None):
    """n points on a line, uniform in x, or crowded toward low x without a pile-up at the end.

    With ``crowd`` the position along the range is Beta(1.5, 1.5 * crowd):
    the density rises from zero, peaks early and falls off.
    """
    u = rng.random(n) if crowd is None else rng.beta(1.5, 1.5 * crowd, n)
    x = x_range[0] + (x_range[1] - x_range[0]) * u
    return x, a + b * x + sigma * rng.standard_normal(n)


def _uniform(rng, n, box):
    return rng.uniform(box[0], box[1], n), rng.uniform(box[2], box[3], n)


def _truncated_exponential(rng, n, scale, upper):
    """n draws from an exponential of the given scale, cut off (not piled up) at ``upper``."""
    return -scale * np.log1p(-rng.random(n) * (1.0 - np.exp(-upper / scale)))


def _stack(parts):
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


@dataclass(frozen=True)
class Variation:
    """Factors on a kind's nominal settings for one realization (1 is nominal)."""

    counts: float = 1.0
    scatter: float = 1.0
    slope: float = 1.0
    background: float = 1.0


def draw_variation(rng) -> Variation:
    """Counts and background within a factor sqrt(2) either way, scatter within 30%, slopes within 10%."""
    half = 0.5 * np.log(2.0)
    return Variation(
        counts=float(np.exp(rng.uniform(-half, half))),
        scatter=float(rng.uniform(0.7, 1.3)),
        slope=float(rng.uniform(0.9, 1.1)),
        background=float(np.exp(rng.uniform(-half, half))),
    )


def _count(n, factor=1.0) -> int:
    return max(int(round(n * factor)), 1)


def _scatter_factor(v, gap, sigma_best) -> float:
    """The scatter factor of a realization, held down so that lines ``gap`` apart
    stay ``MIN_SEPARATION`` scatters apart in the panel with scatter ``sigma_best``."""
    return min(v.scatter, gap / (MIN_SEPARATION * sigma_best))


# The paper's benchmark (data/sim_4line_v7*): height at x = 2.3, slope, share
# of the line points, total vertical scatter.
_FOUR = (
    (-9.35, -2.76, 0.256, 0.157),
    (-12.29, -2.95, 0.385, 0.188),
    (-15.98, -3.47, 0.231, 0.165),
    (-7.21, -1.18, 0.128, 0.188),
)
_FOUR_X = (1.31, 3.30)


def _four_lines(rng, v, sizes=(1000,), offsets=(0.0,), bg=0.05):
    """Four well-separated lines of unequal weight with a uniform background, as in the paper."""
    pivot = 2.3
    specs = [
        (h - b * v.slope * pivot, b * v.slope, share, s * v.scatter) for h, b, share, s in _FOUR
    ]
    ends = [a + b * x for a, b, _, _ in specs for x in _FOUR_X]
    y_lo, y_hi = min(ends) - 1.0, max(ends) + 1.0
    frac_bg = min(bg * v.background, 0.5)
    panels = []
    for n, off in zip(sizes, offsets, strict=True):
        n = _count(n, v.counts)
        n_bg = int(round(frac_bg * n))
        parts = [
            _line_points(rng, _count(share * (n - n_bg)), a + off, b, s, _FOUR_X)
            for a, b, share, s in specs
        ]
        parts.append(_uniform(rng, n_bg, (*_FOUR_X, y_lo + off, y_hi + off)))
        panels.append(_stack(parts))
    lines = tuple(
        TruthLine(f"T{k + 1}", a, b, (s,) * len(sizes), _FOUR_X, tuple(range(len(sizes))))
        for k, (a, b, _, s) in enumerate(specs)
    )
    if len(sizes) == 1:
        text = (
            f"Four lines of unequal weight, {frac_bg:.0%} background, {len(panels[0][0])} points."
        )
    else:
        text = (
            f"The same four lines in two panels ({len(panels[0][0])} and {len(panels[1][0])} "
            f"points) offset by {offsets[1]:g}, {frac_bg:.0%} background."
        )
    return Simulation("four_lines", text, tuple(panels), tuple(offsets), lines, True)


def _background_only(rng, v):
    n = _count(1500, v.counts)
    return Simulation(
        "background_only",
        f"{n} points uniform in the box. There is no line.",
        (_uniform(rng, n, (0.0, 2.0, 0.0, 10.0)),),
        (0.0,),
        (),
        True,
    )


def _bulk_only(rng, v):
    """A cloud with a blurred lower edge and a smooth fall-off above it (cut off, not piled up)."""
    n = _count(4000, v.counts)
    depth = 1.5 * rng.uniform(0.75, 1.33)
    x = rng.normal(1.0, 0.35 * v.scatter, n)
    y = (
        3.0
        + _truncated_exponential(rng, n, depth, 4.0 * depth)
        + 0.3 * v.scatter * rng.standard_normal(n)
    )
    return Simulation(
        "bulk_only",
        f"A smooth blob of {n} points (broad in x, a one-sided fall-off in y). There is no line.",
        ((x, y),),
        (0.0,),
        (),
        True,
    )


def _one_line(rng, v):
    n = _count(1200, v.counts)
    frac_bg = min(0.10 * v.background, 0.5)
    n_bg = int(round(frac_bg * n))
    b, sigma, xr = -3.0 * v.slope, 0.25 * v.scatter, (0.2, 1.8)
    a = 5.0 - b * 1.0
    return Simulation(
        "one_line",
        f"One line (scatter {sigma:.2f}) with {frac_bg:.0%} uniform background, {n} points.",
        (_stack([_line_points(rng, n - n_bg, a, b, sigma, xr), _uniform(rng, n_bg, _BOX)]),),
        (0.0,),
        (TruthLine("T1", a, b, (sigma,), xr, (0,)),),
        True,
    )


_BOX = (0.0, 2.0, 0.0, 10.0)


def _two_lines(rng, v, name, text, specs, sigma, separable, bg=0.05):
    """Two lines of 950 points each (nominal) in one panel, with a uniform background."""
    m = _count(950, v.counts)
    frac_bg = min(bg * v.background, 0.5)
    n_bg = int(round(frac_bg * 2 * m / (1.0 - frac_bg)))
    xr = (0.2, 1.8)
    parts = [_line_points(rng, m, a, b, sigma, xr) for a, b in specs]
    parts.append(_uniform(rng, n_bg, _BOX))
    lines = tuple(
        TruthLine(f"T{k + 1}", a, b, (sigma,), xr, (0,)) for k, (a, b) in enumerate(specs)
    )
    return Simulation(
        name,
        f"{text}, scatter {sigma:.2f}, {frac_bg:.0%} background, {2 * m + n_bg} points.",
        (_stack(parts),),
        (0.0,),
        lines,
        separable,
    )


def _crossing(rng, v):
    """Two lines that cross at (1, 5), in the middle of the range."""
    slopes = (-1.0 * v.slope, -4.0 * v.slope)
    return _two_lines(
        rng,
        v,
        "crossing",
        f"Two lines that cross in the middle of the range (slopes {slopes[0]:.2f} and {slopes[1]:.2f})",
        [(5.0 - b, b) for b in slopes],
        0.2 * v.scatter,
        True,
    )


def _parallel(rng, v, gap):
    """Two parallel lines ``gap`` scatters apart; below ``MIN_SEPARATION`` they make one ridge."""
    sigma, b = 0.2 * v.scatter, -3.0 * v.slope
    a = 5.0 - b
    separable = gap >= MIN_SEPARATION
    return _two_lines(
        rng,
        v,
        f"parallel_{gap:g}sigma",
        f"Two parallel lines {gap:g} scatters apart"
        + ("" if separable else " (their sum has one flat-topped crest, not two)"),
        [(a, b), (a + gap * sigma, b)],
        sigma,
        separable,
    )


def _cepheid_like(rng, v):
    """Two sequences half a magnitude apart with different period ranges, two panels."""
    pivot = 0.4  # the middle of the range of x the two share
    nominal = [
        ("T1", 15.9, -3.31, (0.0, 1.5), 0.58, 2.2),
        ("T2", 15.4, -3.43, (-0.3, 0.8), 0.40, 1.6),
    ]
    seqs = [
        (lab, a + b * pivot - b * v.slope * pivot, b * v.slope, xr, frac, crowd)
        for lab, a, b, xr, frac, crowd in nominal
    ]
    gap = abs((seqs[0][1] + seqs[0][2] * pivot) - (seqs[1][1] + seqs[1][2] * pivot))
    factor = _scatter_factor(v, gap, 0.08)
    sigmas, offsets = (0.08 * factor, 0.15 * factor), (0.0, 0.5)
    frac_bg = min(0.02 * v.background, 0.5)
    sizes = tuple(_count(n, v.counts) for n in (4500, 4800))
    box = (-0.4, 1.6, 9.5, 18.0)
    panels = []
    for n, sigma, off in zip(sizes, sigmas, offsets, strict=True):
        parts = [
            _line_points(rng, _count(frac * n), a + off, b, sigma, xr, crowd)
            for _, a, b, xr, frac, crowd in seqs
        ]
        parts.append(_uniform(rng, int(round(frac_bg * n)), box))
        panels.append(_stack(parts))
    lines = tuple(TruthLine(lab, a, b, sigmas, xr, (0, 1)) for lab, a, b, xr, _, _ in seqs)
    return Simulation(
        "cepheid_like",
        f"Two nearly parallel sequences {gap:.2f} apart (scatter {sigmas[0]:.2f} and "
        f"{sigmas[1]:.2f}), the upper one only at short periods, {frac_bg:.0%} background, two "
        f"panels of {len(panels[0][0])} and {len(panels[1][0])} points offset by 0.5.",
        tuple(panels),
        offsets,
        lines,
        True,
    )


def _lpv_like(rng, v):
    """Five steep sequences crowded toward a faint bulk, in two panels of unequal size.

    The scatter about a sequence is shared between x and y, so the drop in
    density at the tip is not a vertical wall.
    """
    tip, faint, bright = 12.0, 14.2, 9.5
    nominal = [  # (x at the tip, slope, fraction of the panel, fraction above the tip)
        (1.20, -3.6, 0.16, 0.02),
        (1.42, -3.8, 0.36, 0.05),
        (1.66, -4.0, 0.22, 0.10),
        (1.92, -4.1, 0.10, 0.45),
        (2.20, -4.3, 0.08, 0.70),
    ]
    seqs = [(x_tip, b * v.slope, frac, above) for x_tip, b, frac, above in nominal]
    gap = min(
        0.5 * (abs(b0) + abs(b1)) * (x1 - x0)
        for (x0, b0, _, _), (x1, b1, _, _) in zip(seqs, seqs[1:], strict=False)
    )
    factor = _scatter_factor(v, gap, 0.22)
    sigmas, offsets = (0.22 * factor, 0.28 * factor), (0.0, 0.45)
    frac_bg = min(0.08 * v.background, 0.5)
    sizes = tuple(_count(n, v.counts) for n in (30000, 8000))
    panels, members = [], [[] for _ in seqs]
    for n, sigma, off in zip(sizes, sigmas, offsets, strict=True):
        parts = []
        for k, (x_tip, b, frac, above) in enumerate(seqs):
            m = _count(frac * n)
            up = rng.random(m) < above
            y = np.where(
                up,
                tip - rng.uniform(0.0, tip - bright, m),
                tip + _truncated_exponential(rng, m, 0.9, faint + 3 * sigma - tip),
            )
            # Half of the variance about the line along each axis.
            x_obs = x_tip + (y - tip) / b + sigma / (np.sqrt(2.0) * abs(b)) * rng.standard_normal(m)
            y_obs = y + sigma / np.sqrt(2.0) * rng.standard_normal(m)
            seen = y_obs <= faint  # the faint limit acts on the observed magnitude
            parts.append((x_obs[seen], y_obs[seen] + off))
            members[k].append(x_obs[seen])
        m = int(round(frac_bg * n))
        y = tip + _truncated_exponential(rng, m, 0.9, faint + 0.9 - tip)
        y -= (rng.random(m) < 0.2) * rng.uniform(0, 2, m)
        y_obs = y + 0.3 * rng.standard_normal(m)
        seen = y_obs <= faint
        parts.append((rng.uniform(0.9, 2.9, m)[seen], y_obs[seen] + off))
        panels.append(_stack(parts))
    lines = []
    for k, (x_tip, b, _, _) in enumerate(seqs):
        x = np.concatenate(members[k])
        lines.append(
            TruthLine(
                f"T{k + 1}",
                tip - b * x_tip,
                b,
                sigmas,
                (float(np.quantile(x, 0.01)), float(np.quantile(x, 0.99))),
                (0, 1),
            )
        )
    return Simulation(
        "lpv_like",
        f"Five steep sequences at least {gap / sigmas[0]:.1f} scatters apart, most stars in a "
        f"faint bulk below a tip, {frac_bg:.0%} diffuse background, a faint limit, two panels "
        f"({len(panels[0][0])} and {len(panels[1][0])} points) offset by 0.45.",
        tuple(panels),
        offsets,
        tuple(lines),
        True,
    )


KINDS = (
    ("four_lines", _four_lines),
    ("four_lines_pair", partial(_four_lines, sizes=(368, 263), offsets=(0.0, 2.0))),
    ("background_only", _background_only),
    ("bulk_only", _bulk_only),
    ("one_line", _one_line),
    ("crossing", _crossing),
    ("parallel_5sigma", partial(_parallel, gap=5.0)),
    ("parallel_2sigma", partial(_parallel, gap=2.0)),
    ("cepheid_like", _cepheid_like),
    ("lpv_like", _lpv_like),
)


def simulation_suite(seed=20261205, realizations=5) -> list[Simulation]:
    """The validation suite, the same for a given seed: ``realizations`` of each kind.

    The kinds: four lines in one panel and in two (shaped like the paper's
    simulated datasets), no line, a blob, one line, crossing lines, parallel
    lines five and two scatters apart, and two planes shaped like the Cepheid
    and LPV data. Realization r of a kind is named ``<kind>_r<r>``; it has
    its own random numbers and its own ``Variation`` of the kind's settings.
    """
    sims = []
    for i, (kind, make) in enumerate(KINDS):
        for r in range(realizations):
            rng = np.random.default_rng([seed, i, r])
            sim = make(rng, draw_variation(rng))
            sims.append(replace(sim, name=f"{kind}_r{r}", kind=kind))
    return sims


def score_proposal(proposal: Proposal, sim: Simulation, match_sigma=3.0) -> dict:
    """Compare a proposal (data coordinates) with the truth of a simulation.

    Each true line is paired with a proposed line (least total gap). The
    error of a pair is the mean vertical gap over the true line's range of x,
    in units of that line's scatter, averaged over the panels both are traced
    in. A true line is *found* if its error is at most ``match_sigma``.

    The pairing is made before the cutoff is applied, so it can count fewer
    lines as found than another pairing would, never more: the count errs
    against the proposal.

    Returns
    -------
    dict
        ``k_true``, ``k_found`` (lines proposed), ``k_correct``,
        ``errors`` ({true label: error or None when unpaired}),
        ``n_found``, ``max_error`` (None when no line is paired), and, for
        two panels, ``offset_error`` (proposed minus true offset of panel 1,
        from the paired lines traced in both; None if there is none).
    """
    truth = [sim.truth_line(ln) for ln in sim.lines]

    def error(true_line, other):
        t = sim.lines[truth.index(true_line)]
        gaps = [
            trace_gap(tt, ot, t.x_range) / t.sigma[tt.panel]
            for tt in true_line.traces
            if (ot := other.trace(tt.panel)) is not None
        ]
        return float(np.mean(gaps)) if gaps else float("inf")

    pairs = match_lines(truth, list(proposal.lines), distance=error)
    errors = {t.label: None for t in sim.lines}
    offsets = []
    for r, c in pairs.items():
        errors[sim.lines[r].label] = error(truth[r], proposal.lines[c])
        p0, p1 = proposal.lines[c].trace(0), proposal.lines[c].trace(1)
        if sim.n_panels == 2 and p0 is not None and p1 is not None:
            mid = 0.5 * sum(sim.lines[r].x_range)
            offsets.append(float(p1.at(mid) - p0.at(mid)) - sim.offsets[1])
    found = [e for e in errors.values() if e is not None]
    out = {
        "k_true": sim.k,
        "k_found": proposal.n_lines,
        "k_correct": proposal.n_lines == sim.k,
        "errors": errors,
        "n_found": sum(e <= match_sigma for e in found),
        "max_error": max(found) if found else None,
    }
    if sim.n_panels == 2:
        out["offset_error"] = float(np.median(offsets)) if offsets else None
    return out


def em_from_start(sim: Simulation, start, nu=5.0, max_iter=2000, tol=1e-6):
    """Region-free EM on a simulation from a starting point (``schema.em_start`` form).

    Lines with Student-t scatter plus a uniform background over the range of
    y. With two panels this is the model of the Cepheid fit
    (``fit_joint_em``: lines shared by the panels, an offset and scatters per
    panel); with one panel it is ``em_with_lane.run_em``.

    Returns
    -------
    dict
        ``log_lik``, ``beta`` (K, 2), ``d`` (empty for one panel), ``n_iter``.
    """
    x = np.concatenate([p[0] for p in sim.panels])
    y = np.concatenate([p[1] for p in sim.panels])
    pad = 0.01 * (y.max() - y.min())
    y_box = (float(y.min() - pad), float(y.max() + pad))
    K = len(start["beta"])
    if sim.n_panels == 1:
        from multiline.em_with_lane import run_em

        fit = run_em(
            y,
            np.column_stack([np.ones_like(x), x]),
            K=K,
            nu=nu,
            tol=tol,
            maxiter=max_iter,
            background={"type": "uniform", "y_min": y_box[0], "y_max": y_box[1]},
            init_method="manual",
            init_params={
                "beta": np.array(start["beta"], float),
                "sigma2": np.array(start["sigma2"], float),
                # K line weights: run_em adds the weight of the background itself.
                "p": np.full(K, 1.0 / K),
            },
            verbose=False,
        )
        return {
            "log_lik": float(fit["ll_history"][-1]),
            "beta": fit["beta"],
            "d": np.zeros(0),
            "n_iter": len(fit["ll_history"]),
        }
    from multiline.joint import JointData
    from multiline.joint_em import fit_joint_em

    sample = np.concatenate([np.full(len(p[0]), s) for s, p in enumerate(sim.panels)])
    data = JointData(y, x, 0.0, 0.0, sample, K=K, background=y_box)
    fit = fit_joint_em(data, start, nu=nu, max_iter=max_iter, tol=tol)
    return {
        "log_lik": float(fit["log_lik"]),
        "beta": fit["beta"],
        "d": fit["d"],
        "n_iter": fit["n_iter"],
    }
