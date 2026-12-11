"""The record a visual-judge run returns, its checks, and its conversions.

A *proposal* lists the ridges the model sees. Each ridge ("line") has one
*trace* per panel that shows it: anchor points along the ridge, whose first
and last mark where the ridge is visible, and the vertical distance to the
valley on either side. The model answers in plot coordinates; the code maps
the record to data coordinates and does all the arithmetic a fit depends on:
slopes and intercepts (at x = 0, as everywhere in this package), EM starting
points and region polygons.

A *verdict* is the second role's answer about a proposal drawn on the data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

__all__ = [
    "CONFIDENCE",
    "PROPOSAL_SCHEMA",
    "VERDICT_SCHEMA",
    "Line",
    "Proposal",
    "RecordError",
    "Trace",
    "Verdict",
    "em_start",
    "overlay_of",
    "parse_proposal",
    "parse_verdict",
    "proposal_to_json",
    "proposal_to_data",
    "regions_document",
    "trace_polygon",
]

CONFIDENCE = ("low", "medium", "high")
FLAG_KINDS = ("break", "exclude", "other")


def _obj(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


_NUM = {"type": "number"}
_INT = {"type": "integer"}
_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_WIDTH = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_POINT = _obj({"x": _NUM, "y": _NUM})

#: JSON schema of a proposal (plot coordinates). No numeric ranges: the API's
#: structured outputs do not take them, so ``parse_proposal`` checks them.
PROPOSAL_SCHEMA = _obj(
    {
        "n_lines": _INT,
        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
        "alternatives": {"type": "array", "items": _obj({"n_lines": _INT, "reason": _STR})},
        "lines": {
            "type": "array",
            "items": _obj(
                {
                    "label": _STR,
                    "traces": {
                        "type": "array",
                        "items": _obj(
                            {
                                "panel": _INT,
                                "anchors": {"type": "array", "items": _POINT},
                                "width_above": _WIDTH,
                                "width_below": _WIDTH,
                            }
                        ),
                    },
                    "confidence": {"type": "string", "enum": list(CONFIDENCE)},
                    "reasoning": _STR,
                }
            ),
        },
        "background": _obj({"present": _BOOL, "fraction": _NUM}),
        "flags": {
            "type": "array",
            "items": _obj(
                {
                    "kind": {"type": "string", "enum": list(FLAG_KINDS)},
                    "panel": _INT,
                    "x_lo": _NUM,
                    "x_hi": _NUM,
                    "note": _STR,
                }
            ),
        },
    }
)

#: JSON schema of a verdict on a proposal drawn over the data.
VERDICT_SCHEMA = _obj(
    {
        "lines": {
            "type": "array",
            "items": _obj(
                {
                    "label": _STR,
                    "on_ridge": _BOOL,
                    "crosses_empty_space": _BOOL,
                    "widths_reach_valleys": _BOOL,
                    "correction": _STR,
                }
            ),
        },
        "missing_ridges": {
            "type": "array",
            "items": _obj({"panel": _INT, "x": _NUM, "y": _NUM, "note": _STR}),
        },
        "comment": _STR,
    }
)


class RecordError(ValueError):
    """A record that breaks the rules; ``problems`` lists every one found."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Trace:
    """One ridge in one panel: anchors sorted by x, and the widths to the valleys."""

    panel: int
    anchors: tuple[tuple[float, float], ...]
    width_above: float | None = None
    width_below: float | None = None

    @property
    def x_range(self) -> tuple[float, float]:
        return self.anchors[0][0], self.anchors[-1][0]

    def fit(self) -> tuple[float, float]:
        """(intercept at x = 0, slope) of the least-squares line through the anchors."""
        x, y = np.asarray(self.anchors, float).T
        slope, intercept = np.polyfit(x, y, 1)
        return float(intercept), float(slope)

    def at(self, x):
        a, b = self.fit()
        return a + b * np.asarray(x, float)


@dataclass(frozen=True)
class Line:
    label: str
    traces: tuple[Trace, ...]
    confidence: str = "medium"
    reasoning: str = ""

    def trace(self, panel) -> Trace | None:
        return next((t for t in self.traces if t.panel == panel), None)


@dataclass(frozen=True)
class Proposal:
    lines: tuple[Line, ...]
    confidence: str = "medium"
    alternatives: tuple[tuple[int, str], ...] = ()
    background_present: bool = False
    background_fraction: float = 0.0
    flags: tuple[dict, ...] = ()

    @property
    def n_lines(self) -> int:
        return len(self.lines)


@dataclass(frozen=True)
class Verdict:
    """Per-line answers of the second role; ``passed`` is computed here, not by the model."""

    lines: tuple[dict, ...]
    missing_ridges: tuple[dict, ...]
    comment: str = ""

    def line_passes(self, label) -> bool:
        v = next(v for v in self.lines if v["label"] == label)
        return v["on_ridge"] and not v["crosses_empty_space"] and v["widths_reach_valleys"]

    @property
    def passed(self) -> bool:
        return not self.missing_ridges and all(self.line_passes(v["label"]) for v in self.lines)


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse_proposal(obj, n_panels, box=None, box_tol=0.02) -> Proposal:
    """Check a proposal as returned by the model and build a ``Proposal``.

    A value of the wrong kind anywhere inside (a list where an object is
    expected, a null entry) is a ``RecordError`` like any other problem.
    See ``_parse_proposal`` for the checks.
    """
    try:
        return _parse_proposal(obj, n_panels, box, box_tol)
    except (AttributeError, TypeError, KeyError, IndexError) as err:
        raise RecordError([f"the record is malformed: {err}"]) from err


def _parse_proposal(obj, n_panels, box=None, box_tol=0.02) -> Proposal:
    """Check a proposal as returned by the model and build a ``Proposal``.

    Parameters
    ----------
    obj : dict
        The decoded JSON, in the coordinates of ``box``.
    n_panels : int
        Number of panels in the picture; trace panels must be 0..n_panels-1.
    box : (x_lo, x_hi, y_lo, y_hi), optional
        Axis limits of the picture. Anchors further outside than ``box_tol``
        of a side are a problem (the model read the grid wrong).

    Raises
    ------
    RecordError
        With every problem found, so one retry can fix them all.
    """
    problems = []
    lines_in = obj.get("lines")
    if not isinstance(lines_in, list):
        raise RecordError(["'lines' must be a list"])
    if obj.get("n_lines") != len(lines_in):
        problems.append(f"n_lines is {obj.get('n_lines')!r} but {len(lines_in)} lines are listed")
    if obj.get("confidence") not in CONFIDENCE:
        problems.append(f"confidence must be one of {CONFIDENCE}")
    lines, labels = [], set()
    for i, ln in enumerate(lines_in):
        label = str(ln.get("label", "")).strip()
        where = f"line {i} ({label or 'no label'})"
        if not label:
            problems.append(f"{where}: empty label")
        if label in labels:
            problems.append(f"{where}: label used twice")
        labels.add(label)
        if ln.get("confidence") not in CONFIDENCE:
            problems.append(f"{where}: confidence must be one of {CONFIDENCE}")
        traces, panels = [], set()
        for tr in ln.get("traces") or []:
            panel = tr.get("panel")
            if not isinstance(panel, int) or isinstance(panel, bool) or not 0 <= panel < n_panels:
                problems.append(f"{where}: panel {panel!r} is not one of 0..{n_panels - 1}")
                continue
            if panel in panels:
                problems.append(f"{where}: two traces in panel {panel}")
                continue
            panels.add(panel)
            pts = [(p.get("x"), p.get("y")) for p in tr.get("anchors") or []]
            if len(pts) < 2 or not all(_finite(c) for p in pts for c in p):
                problems.append(f"{where}, panel {panel}: needs two or more finite anchors")
                continue
            pts = tuple(sorted((float(x), float(y)) for x, y in pts))
            if not pts[-1][0] > pts[0][0]:
                problems.append(f"{where}, panel {panel}: anchors do not span a range of x")
                continue
            if box is not None:
                mx, my = box_tol * (box[1] - box[0]), box_tol * (box[3] - box[2])
                if any(
                    not (box[0] - mx <= x <= box[1] + mx and box[2] - my <= y <= box[3] + my)
                    for x, y in pts
                ):
                    problems.append(f"{where}, panel {panel}: an anchor lies outside the axes")
            widths = []
            for key in ("width_above", "width_below"):
                w = tr.get(key)
                if w is not None and not (_finite(w) and w > 0):
                    problems.append(f"{where}, panel {panel}: {key} must be positive or null")
                    w = None
                widths.append(None if w is None else float(w))
            traces.append(Trace(panel, pts, *widths))
        if not traces:
            problems.append(f"{where}: no usable trace")
        lines.append(
            Line(label, tuple(traces), ln.get("confidence", "medium"), str(ln.get("reasoning", "")))
        )
    bg = obj.get("background") or {}
    frac = bg.get("fraction", 0.0)
    if not (_finite(frac) and 0.0 <= frac <= 1.0):
        problems.append("background.fraction must be between 0 and 1")
        frac = 0.0
    alternatives = []
    for alt in obj.get("alternatives") or []:
        k = alt.get("n_lines")
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            problems.append("an alternative n_lines must be a non-negative integer")
        elif k == len(lines_in):
            problems.append("an alternative n_lines repeats n_lines")
        else:
            alternatives.append((k, str(alt.get("reason", ""))))
    flags = []
    for fl in obj.get("flags") or []:
        if fl.get("kind") not in FLAG_KINDS:
            problems.append(f"flag kind must be one of {FLAG_KINDS}")
        elif not (_finite(fl.get("x_lo")) and _finite(fl.get("x_hi")) and fl["x_hi"] >= fl["x_lo"]):
            problems.append("a flag needs x_lo <= x_hi")
        else:
            flags.append(dict(fl))
    if problems:
        raise RecordError(problems)
    return Proposal(
        tuple(lines),
        obj["confidence"],
        tuple(alternatives),
        bool(bg.get("present", False)),
        float(frac),
        tuple(flags),
    )


def parse_verdict(obj, labels) -> Verdict:
    """Check a verdict: one entry per proposed line, booleans where expected."""
    problems = []
    entries = obj.get("lines")
    if not isinstance(entries, list):
        raise RecordError(["'lines' must be a list"])
    seen = [e.get("label") for e in entries]
    if sorted(map(str, seen)) != sorted(labels):
        problems.append(f"verdict covers lines {seen!r}, proposal has {sorted(labels)!r}")
    keys = ("on_ridge", "crosses_empty_space", "widths_reach_valleys")
    for e in entries:
        if not all(isinstance(e.get(k), bool) for k in keys):
            problems.append(f"line {e.get('label')!r}: {keys} must be true or false")
    missing = obj.get("missing_ridges") or []
    for m in missing:
        if not (_finite(m.get("x")) and _finite(m.get("y")) and isinstance(m.get("panel"), int)):
            problems.append("a missing ridge needs a panel and finite x, y")
    if problems:
        raise RecordError(problems)
    return Verdict(
        tuple(dict(e) for e in entries),
        tuple(dict(m) for m in missing),
        str(obj.get("comment", "")),
    )


def proposal_to_data(proposal: Proposal, blind_map) -> Proposal:
    """The proposal in data coordinates (anchors, widths and flag ranges mapped back).

    Where the map flips y, "above" and "below" change places.
    """
    lines = []
    for ln in proposal.lines:
        traces = []
        for tr in ln.traces:
            x, y = blind_map.to_data(*np.asarray(tr.anchors, float).T)
            widths = [
                None if w is None else float(blind_map.height_to_data(w))
                for w in (tr.width_above, tr.width_below)
            ]
            if blind_map.flips_y:
                widths.reverse()
            anchors = tuple(sorted(zip(x.tolist(), y.tolist(), strict=True)))
            traces.append(Trace(tr.panel, anchors, *widths))
        lines.append(replace(ln, traces=tuple(traces)))
    flags = []
    for fl in proposal.flags:
        x, _ = blind_map.to_data([fl["x_lo"], fl["x_hi"]], [0.0, 0.0])
        flags.append({**fl, "x_lo": float(x[0]), "x_hi": float(x[1])})
    return replace(proposal, lines=tuple(lines), flags=tuple(flags))


def proposal_to_json(proposal: Proposal) -> dict:
    """The proposal as a dict of the shape ``PROPOSAL_SCHEMA`` describes.

    ``parse_proposal`` of the result gives the proposal back, so this is how
    records store a proposal (in whichever coordinates it is in).
    """
    return {
        "n_lines": proposal.n_lines,
        "confidence": proposal.confidence,
        "alternatives": [{"n_lines": k, "reason": why} for k, why in proposal.alternatives],
        "lines": [
            {
                "label": ln.label,
                "traces": [
                    {
                        "panel": t.panel,
                        "anchors": [{"x": x, "y": y} for x, y in t.anchors],
                        "width_above": t.width_above,
                        "width_below": t.width_below,
                    }
                    for t in ln.traces
                ],
                "confidence": ln.confidence,
                "reasoning": ln.reasoning,
            }
            for ln in proposal.lines
        ],
        "background": {
            "present": proposal.background_present,
            "fraction": proposal.background_fraction,
        },
        "flags": [dict(f) for f in proposal.flags],
    }


def overlay_of(proposal: Proposal) -> list[dict]:
    """The proposal in the form ``render_panels(overlay=...)`` draws."""
    return [
        {
            "label": ln.label,
            "traces": [
                {
                    "panel": t.panel,
                    "anchors": [list(p) for p in t.anchors],
                    "width_above": t.width_above,
                    "width_below": t.width_below,
                }
                for t in ln.traces
            ],
        }
        for ln in proposal.lines
    ]


def em_start(proposal: Proposal, n_panels, default_sigma=None):
    """A starting point for ``multiline.joint_em.fit_joint_em`` from a proposal in data coordinates.

    Panel 0 is the reference sample. The offset of each other panel is the
    median, over the lines traced in both, of the difference between the two
    traces at the middle of their common range of x. A line's slope and
    intercept come from its reference trace, or, for a line seen only in
    another panel, from that trace moved back by the panel's offset. The
    starting scatter is half the smaller width (``default_sigma`` where a
    line gives no width).

    Returns
    -------
    dict
        ``beta`` (K, 2) with intercepts at x = 0, ``d`` (n_panels - 1,) and
        ``sigma2`` (K,).
    """
    if proposal.n_lines == 0:
        raise ValueError("a proposal with no lines gives no start")
    d = np.zeros(n_panels - 1)
    for panel in range(1, n_panels):
        diffs = []
        for ln in proposal.lines:
            ref, other = ln.trace(0), ln.trace(panel)
            if ref is None or other is None:
                continue
            lo = max(ref.x_range[0], other.x_range[0])
            hi = min(ref.x_range[1], other.x_range[1])
            if hi <= lo:  # no common range: compare at the middle of the union
                lo, hi = (
                    min(ref.x_range[0], other.x_range[0]),
                    max(ref.x_range[1], other.x_range[1]),
                )
            mid = 0.5 * (lo + hi)
            diffs.append(float(other.at(mid) - ref.at(mid)))
        if not diffs:
            raise ValueError(f"no line is traced in both panel 0 and panel {panel}")
        d[panel - 1] = np.median(diffs)
    beta, sigma2 = [], []
    for ln in proposal.lines:
        tr = ln.trace(0) or ln.traces[0]
        a, b = tr.fit()
        if tr.panel != 0:
            a -= d[tr.panel - 1]
        beta.append((a, b))
        widths = [w for t in ln.traces for w in (t.width_above, t.width_below) if w is not None]
        if widths:
            sigma2.append((min(widths) / 2) ** 2)
        elif default_sigma is not None:
            sigma2.append(float(default_sigma) ** 2)
        else:
            raise ValueError(f"line {ln.label!r} has no width and no default_sigma was given")
    return {"beta": np.array(beta), "d": d, "sigma2": np.array(sigma2)}


def trace_polygon(trace: Trace, default_width=None):
    """Vertices of the band around a trace: its anchors moved down, then up (reversed)."""
    above = trace.width_above if trace.width_above is not None else default_width
    below = trace.width_below if trace.width_below is not None else default_width
    if above is None or below is None:
        raise ValueError("the trace lacks a width and no default_width was given")
    pts = np.asarray(trace.anchors, float)
    lower = pts - [0.0, below]
    upper = pts[::-1] + [0.0, above]
    return np.vstack([lower, upper])


def regions_document(proposal: Proposal, panel, default_width=None, galaxy=None) -> dict:
    """Region polygons of one panel in the JSON form ``multiline.ogle.load_polygons`` reads.

    Region k is line k of the proposal, so two panels' documents list the
    same sequences in the same order (the joint model shares slope k between
    samples). A line with no trace in this panel is an error.
    """
    regions = []
    for i, ln in enumerate(proposal.lines):
        tr = ln.trace(panel)
        if tr is None:
            raise ValueError(f"line {ln.label!r} has no trace in panel {panel}")
        pts = trace_polygon(tr, default_width)
        a, b = tr.fit()
        regions.append(
            {
                "region_number": i + 1,
                "sequence": ln.label,
                "reasoning": ln.reasoning,
                "points": [[round(float(x), 6), round(float(y), 6)] for x, y in pts],
                "x_min": float(pts[:, 0].min()),
                "x_max": float(pts[:, 0].max()),
                "y_min": float(pts[:, 1].min()),
                "y_max": float(pts[:, 1].max()),
                "slope_estimate": round(b, 6),
                "intercept_estimate": round(a, 6),
            }
        )
    return {
        "galaxy": galaxy,
        "n_regions": len(regions),
        "selected_by": "visual judge (multiline.judge)",
        "regions": regions,
    }
