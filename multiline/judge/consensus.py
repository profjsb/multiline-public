"""Combine several visual-judge runs into one set of lines, with its spread.

A single run cannot be pinned (the models take no seed), so the unit of
evidence is a set of independent runs on different pictures of the same data.
``consensus`` takes their proposals in data coordinates and returns the lines
most runs agree on, the median of each, and how much the runs scatter.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schema import Line, Proposal, Trace

__all__ = ["Consensus", "ConsensusLine", "consensus", "line_distance", "match_lines", "robust_sd"]


def robust_sd(values) -> float:
    """1.4826 x the median absolute deviation (NaN for fewer than two values)."""
    v = np.asarray(values, float)
    if v.size < 2:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def trace_gap(a: Trace, b: Trace, x_range=None, n=33) -> float:
    """Mean |a - b| of two traces' fitted lines over ``x_range``.

    Default range: where both are visible, or, if they share no x, the span
    of the two together.
    """
    if x_range is None:
        lo, hi = max(a.x_range[0], b.x_range[0]), min(a.x_range[1], b.x_range[1])
        if hi <= lo:
            lo, hi = min(a.x_range[0], b.x_range[0]), max(a.x_range[1], b.x_range[1])
    else:
        lo, hi = x_range
    x = np.linspace(lo, hi, n)
    return float(np.mean(np.abs(a.at(x) - b.at(x))))


def line_distance(a: Line, b: Line) -> float:
    """Mean vertical gap of two lines, averaged over the panels both are traced in (inf if none)."""
    gaps = [trace_gap(ta, tb) for ta in a.traces if (tb := b.trace(ta.panel)) is not None]
    return float(np.mean(gaps)) if gaps else float("inf")


def match_lines(reference, lines, tol=np.inf, distance=line_distance) -> dict[int, int]:
    """One-to-one matching {reference index: line index}.

    Only pairs at a finite distance of at most ``tol`` can be matched. The
    matching has as many such pairs as possible and, among the matchings
    with that many, the least total distance.
    """
    if not reference or not lines:
        return {}
    cost = np.array([[distance(r, ln) for ln in lines] for r in reference], float)
    ok = np.isfinite(cost) & (cost <= tol)
    if not ok.any():
        return {}
    # A pair that may not be matched costs more than all the others together,
    # so the assignment first avoids such pairs and then minimizes distance.
    penalty = 1.0 + float(cost[ok].sum())
    rows, cols = linear_sum_assignment(np.where(ok, cost, penalty))
    return {int(r): int(c) for r, c in zip(rows, cols, strict=True) if ok[r, c]}


@dataclass(frozen=True)
class ConsensusLine:
    """A line most runs found: the median trace per panel and the runs' scatter.

    ``spread[panel]`` holds ``sd_mid`` (robust s.d. of the runs' heights at
    the middle of the line), ``sd_slope`` and ``n`` (runs with a trace there).
    """

    label: str
    support: float
    line: Line
    spread: dict


@dataclass(frozen=True)
class Consensus:
    n_runs: int
    k_votes: dict
    k_modal: int
    k_tied: bool
    lines: tuple[ConsensusLine, ...]
    dropped: tuple[tuple[str, float], ...]
    n_extra: int

    @property
    def k(self) -> int:
        """Number of lines kept (may be below ``k_modal`` when support is thin)."""
        return len(self.lines)

    @property
    def proposal(self) -> Proposal:
        """The kept lines as a ``Proposal`` in data coordinates."""
        return Proposal(tuple(c.line for c in self.lines))


def _median_trace(panel, traces):
    """Median of matched traces in one panel, and the spread of the runs."""
    x_lo = float(np.median([t.x_range[0] for t in traces]))
    x_hi = float(np.median([t.x_range[1] for t in traces]))
    y_lo = float(np.median([t.at(x_lo) for t in traces]))
    y_hi = float(np.median([t.at(x_hi) for t in traces]))
    widths = []
    for key in ("width_above", "width_below"):
        vals = [getattr(t, key) for t in traces if getattr(t, key) is not None]
        widths.append(float(np.median(vals)) if vals else None)
    mid = 0.5 * (x_lo + x_hi)
    spread = {
        "sd_mid": robust_sd([t.at(mid) for t in traces]),
        "sd_slope": robust_sd([t.fit()[1] for t in traces]),
        "n": len(traces),
    }
    return Trace(panel, ((x_lo, y_lo), (x_hi, y_hi)), *widths), spread


def consensus(proposals, y_scale, match_tol=0.03, min_support=0.5, n_runs=None) -> Consensus:
    """The lines a set of runs agrees on.

    Parameters
    ----------
    proposals : list of Proposal
        One per run, in data coordinates.
    y_scale : float
        Height of the plotted box in data units. Two runs' lines are the same
        line if their mean vertical gap is at most ``match_tol * y_scale``.
    min_support : float
        A line is kept if at least this fraction of *all* runs found it.
    n_runs : int, optional
        The number of runs made, when some returned no proposal (default: the
        number of proposals). Support is a fraction of this number, so a run
        without a proposal counts as a run that found no line. It has no vote
        on K.

    Notes
    -----
    K is the most common number of lines (the smaller one on a tie, flagged
    by ``k_tied``). Among the runs with that K the reference run is the one
    closest to the others. Every run's lines, whatever its K, are matched to
    the reference lines; a kept line's trace in a panel is the median of the
    matched traces there (the panel is left out if fewer than half of the
    matched runs trace it; a line left with no panel is dropped). Lines of
    other runs that match nothing are counted in ``n_extra``.
    """
    proposals = list(proposals)
    if not proposals:
        raise ValueError("consensus needs at least one run")
    n_runs = len(proposals) if n_runs is None else int(n_runs)
    if n_runs < len(proposals):
        raise ValueError("n_runs is smaller than the number of proposals")
    tol = match_tol * y_scale
    votes = Counter(p.n_lines for p in proposals)
    top = max(votes.values())
    tied = sorted(k for k, v in votes.items() if v == top)
    k_modal = tied[0]
    k_votes = dict(sorted(votes.items()))
    if k_modal == 0:
        n_extra = sum(p.n_lines for p in proposals)
        return Consensus(n_runs, k_votes, 0, len(tied) > 1, (), (), n_extra)
    candidates = [p for p in proposals if p.n_lines == k_modal]

    def total_gap(ref):
        out = 0.0
        for other in candidates:
            m = match_lines(ref.lines, other.lines, tol)
            out += sum(line_distance(ref.lines[r], other.lines[c]) for r, c in m.items())
            out += 2.0 * tol * (k_modal - len(m))
        return out

    reference = min(candidates, key=total_gap)
    matched = [[] for _ in reference.lines]
    n_extra = 0
    for p in proposals:
        m = match_lines(reference.lines, p.lines, tol)
        for r, c in m.items():
            matched[r].append(p.lines[c])
        n_extra += p.n_lines - len(m)
    kept, dropped = [], []
    for ref_line, group in zip(reference.lines, matched, strict=True):
        support = len(group) / n_runs
        if support < min_support:
            dropped.append((ref_line.label, support))
            continue
        traces, spread = [], {}
        for panel in sorted({t.panel for ln in group for t in ln.traces}):
            here = [t for ln in group if (t := ln.trace(panel)) is not None]
            if 2 * len(here) < len(group):
                continue
            trace, spread[panel] = _median_trace(panel, here)
            traces.append(trace)
        if not traces:
            # Enough runs found the line, but no panel has half of them tracing
            # it there (possible with three or more panels): there is no line to return.
            dropped.append((ref_line.label, support))
            continue
        kept.append(
            ConsensusLine(ref_line.label, support, Line(ref_line.label, tuple(traces)), spread)
        )
    return Consensus(n_runs, k_votes, k_modal, len(tied) > 1, tuple(kept), tuple(dropped), n_extra)
