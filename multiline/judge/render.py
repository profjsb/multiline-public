"""Pictures for the visual judge, and the blind map of the coordinates.

The judge reads coordinates off a labelled grid, so every picture has one.
By default the pictures are blind: the axes are called "x" and "y", there is
no title, and the data go through a random linear map (``BlindMap``) that the
code undoes afterwards. A model that has read the literature then cannot
recognise a slope or a magnitude range; it has to read the picture.

Coordinates here come in two kinds. *Data* coordinates are those of the
catalog (x = log10 P, y = magnitude). *Plot* coordinates are what the judge
sees and answers in.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "IDENTITY",
    "BlindMap",
    "data_box",
    "panels_sha256",
    "random_blind_map",
    "render_panels",
]


@dataclass(frozen=True)
class BlindMap:
    """The linear map u = sx * x + tx, v = sy * y + ty (sy < 0 flips y)."""

    sx: float
    tx: float
    sy: float
    ty: float

    def __post_init__(self):
        if not (np.isfinite([self.sx, self.tx, self.sy, self.ty]).all() and self.sx > 0):
            raise ValueError("a blind map needs finite terms and sx > 0")
        if self.sy == 0:
            raise ValueError("a blind map needs sy != 0")

    @property
    def flips_y(self) -> bool:
        return self.sy < 0

    def to_plot(self, x, y):
        return self.sx * np.asarray(x, float) + self.tx, self.sy * np.asarray(y, float) + self.ty

    def to_data(self, u, v):
        return (np.asarray(u, float) - self.tx) / self.sx, (
            np.asarray(v, float) - self.ty
        ) / self.sy

    def line_to_data(self, intercept, slope):
        """(a, b) of y = a + b x from (A, B) of v = A + B u."""
        return (intercept + slope * self.tx - self.ty) / self.sy, slope * self.sx / self.sy

    def height_to_data(self, dv):
        """A vertical distance in plot units, in data units (always positive)."""
        return abs(dv / self.sy)

    def box_to_plot(self, box):
        """A data box (x_lo, x_hi, y_lo, y_hi) as a plot box with ordered edges."""
        u, v = self.to_plot(box[:2], box[2:])
        return (float(u[0]), float(u[1]), float(min(v)), float(max(v)))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d) -> BlindMap:
        return cls(**{k: float(d[k]) for k in ("sx", "tx", "sy", "ty")})


IDENTITY = BlindMap(1.0, 0.0, 1.0, 0.0)


def data_box(panels, pad=0.03):
    """(x_lo, x_hi, y_lo, y_hi) holding every panel's points, padded by ``pad`` of the range."""
    x = np.concatenate([np.asarray(p[0], float) for p in panels])
    y = np.concatenate([np.asarray(p[1], float) for p in panels])
    if x.size == 0:
        raise ValueError("no points to draw")
    out = []
    for v in (x, y):
        lo, hi = float(v.min()), float(v.max())
        span = hi - lo if hi > lo else 1.0
        out += [lo - pad * span, hi + pad * span]
    return tuple(out)


def panels_sha256(panels, decimals=6) -> str:
    """A hash of the points of every panel, to tell whether a stored run saw these data.

    The coordinates are rounded to ``decimals`` places first, so that the
    last bits of a simulation, which may differ between machines, do not
    change the hash.
    """
    h = hashlib.sha256()
    for panel in panels:
        for v in panel[:2]:
            a = np.round(np.asarray(v, float), decimals) + 0.0  # + 0.0: no negative zero
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def random_blind_map(rng, box, span=(2.0, 200.0), origin=(-100.0, 100.0)):
    """A random blind map for a data box.

    The box lands on a rectangle whose sides are log-uniform in ``span`` and
    whose lower-left corner is uniform in ``origin``; y is flipped half the
    time. So neither slopes, nor zero points, nor which way is "brighter"
    survive.
    """
    x_lo, x_hi, y_lo, y_hi = box
    wu, wv = np.exp(rng.uniform(np.log(span[0]), np.log(span[1]), 2))
    u0, v0 = rng.uniform(origin[0], origin[1], 2)
    sx = wu / (x_hi - x_lo)
    sy = wv / (y_hi - y_lo)
    if rng.random() < 0.5:  # flipped: y_hi lands on v0
        return BlindMap(sx, u0 - sx * x_lo, -sy, v0 + sy * y_hi)
    return BlindMap(sx, u0 - sx * x_lo, sy, v0 - sy * y_lo)


# Colours of the overlay (one per line, cycled); chosen to stand out on grey.
_OVERLAY_COLORS = (
    "#d62728",
    "#1f77b4",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#e377c2",
    "#8c564b",
)


def _draw_overlay(ax, panel, overlay):
    """Lines of a proposal on one panel: ridge (solid), widths (dashed), label."""
    for i, line in enumerate(overlay):
        color = _OVERLAY_COLORS[i % len(_OVERLAY_COLORS)]
        for trace in line["traces"]:
            if trace["panel"] != panel:
                continue
            pts = np.asarray(trace["anchors"], float)
            ax.plot(pts[:, 0], pts[:, 1], "-", color=color, lw=1.6)
            ax.plot(pts[:, 0], pts[:, 1], "o", color=color, ms=3.5)
            for width, sign in ((trace.get("width_above"), 1.0), (trace.get("width_below"), -1.0)):
                if width is not None:
                    ax.plot(pts[:, 0], pts[:, 1] + sign * width, "--", color=color, lw=1.0)
            ax.annotate(
                line["label"],
                pts[-1],
                xytext=(4, 4),
                textcoords="offset points",
                color=color,
                fontsize=10,
                fontweight="bold",
                # The label is the model's text, drawn as it is: "$" starts no formula.
                parse_math=False,
            )


def render_panels(
    panels,
    box,
    kind="density",
    bins=80,
    overlay=None,
    labels=("x", "y"),
    panel_names=None,
    size=6.0,
    dpi=120,
):
    """A PNG (bytes) of the panels side by side on shared axes.

    Parameters
    ----------
    panels : list of (u, v) arrays
        Points in plot coordinates, one pair per panel.
    box : (u_lo, u_hi, v_lo, v_hi)
        Axis limits of every panel.
    kind : "density" or "scatter"
        Log-scaled counts in ``bins`` x ``bins`` cells (white is empty, each
        panel scaled to its own maximum), or the points themselves.
    overlay : list of dict, optional
        Lines to draw on top, in plot coordinates: ``{"label", "traces":
        [{"panel", "anchors", "width_above", "width_below"}]}``.
    labels : (str, str)
        Axis labels; the blind default says nothing about the quantities.
    panel_names : list of str, optional
        Default "panel 0", "panel 1", ...
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    if kind not in ("density", "scatter"):
        raise ValueError(f"kind must be 'density' or 'scatter', got {kind!r}")
    u_lo, u_hi, v_lo, v_hi = (float(b) for b in box)
    if not (u_hi > u_lo and v_hi > v_lo):
        raise ValueError("box edges must be ordered")
    n = len(panels)
    names = panel_names or [f"panel {i}" for i in range(n)]
    fig, axes = plt.subplots(1, n, figsize=(size * n + 0.6, size), dpi=dpi, squeeze=False)
    for i, (ax, (u, v)) in enumerate(zip(axes[0], panels, strict=True)):
        u, v = np.asarray(u, float), np.asarray(v, float)
        if kind == "density":
            counts, _, _ = np.histogram2d(u, v, bins=bins, range=[[u_lo, u_hi], [v_lo, v_hi]])
            img = np.log1p(counts.T)
            ax.imshow(
                img,
                origin="lower",
                extent=(u_lo, u_hi, v_lo, v_hi),
                aspect="auto",
                cmap="Greys",
                vmin=0.0,
                vmax=max(float(img.max()), 1e-9),
                interpolation="nearest",
            )
        else:
            alpha = float(np.clip(40.0 / np.sqrt(max(u.size, 1)), 0.08, 0.9))
            ax.plot(u, v, ".", color="black", ms=2.5, alpha=alpha)
        ax.set_xlim(u_lo, u_hi)
        ax.set_ylim(v_lo, v_hi)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=10))
            axis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(True, which="major", color="#3b7dd8", lw=0.5, alpha=0.55)
        ax.grid(True, which="minor", color="#3b7dd8", lw=0.3, alpha=0.25)
        ax.tick_params(labelsize=8, top=True, right=True, which="both")
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(names[i], fontsize=10)
        if overlay:
            _draw_overlay(ax, i, overlay)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()
