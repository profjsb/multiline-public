"""OGLE LMC/SMC long-period variables: loading, region selection and bounds.

The analysis plane is x = log10(P / day) against the Wesenheit magnitude
W_JK = K - c (J - K) (Sec. 6.1; c = 0.686 by default). Stars enter the
analysis only if they fall inside one of the region polygons, so the
selection is on W; ``select_in_regions`` returns the per-component truncation
bounds that ``multiline.joint`` needs to correct for that.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .joint import region_bounds

W_COEF = 0.686

__all__ = [
    "W_COEF",
    "dedupe_ogle_matches",
    "load_ogle_lpvs",
    "load_ogle_table",
    "load_polygons",
    "scale_bounds",
    "select_in_regions",
    "sky_half",
]

# Catalog columns, in order of preference. The LMC and SMC OGLE-III tables
# name the spectral type differently (``SpT`` and ``Sp``). ``ra``/``dec`` are
# the positions of the matched 2MASS/AllWISE source (degrees), ``_RAJ2000``/
# ``_DEJ2000`` the OGLE positions (degrees); they agree to within the match
# radius.
_RA_COLUMNS = ("ra", "_RAJ2000")
_DEC_COLUMNS = ("dec", "_DEJ2000")
_SPECTRAL_COLUMNS = ("SpT", "Sp")
_VAR_TYPE_COLUMNS = ("Type",)


def _first_column(d, names):
    return next((d[c] for c in names if c in d.columns), None)


def _numeric(d, names):
    col = _first_column(d, names)
    if col is None:
        return np.full(len(d), np.nan)
    return pd.to_numeric(col, errors="coerce").to_numpy(float)


def _label(d, names):
    """Stripped string labels; a missing column or value gives ""."""
    col = _first_column(d, names)
    if col is None:
        return np.full(len(d), "", dtype=object)
    return col.astype("string").str.strip().fillna("").to_numpy(object)


def dedupe_ogle_matches(d):
    """One row per OGLE star: its nearest cross-match counterpart.

    Rows are kept in catalog order. A catalog without ``Star`` and ``angDist``
    columns is returned unchanged.
    """
    if "Star" not in d.columns or "angDist" not in d.columns:
        return d
    nearest = d.sort_values("angDist", kind="stable").drop_duplicates("Star", keep="first")
    return d.loc[d.index.isin(nearest.index)]


def load_ogle_table(path, w_coef=W_COEF):
    """One row per star with a period and J, K photometry.

    Columns: ``x`` = log10(P1 / day); ``w``, the Wesenheit magnitude
    recomputed from J and K with coefficient ``w_coef``; ``sigma_w``, its
    error propagated from the 2MASS J and K errors, sigma_W^2 = (1 + c)^2
    sigma_K^2 + c^2 sigma_J^2 (the catalog column ``e_W_JK`` used c^2
    sigma_J^2 + (1 - c)^2 sigma_K^2, about 3x too small; it is not used);
    ``ra``, ``dec`` (degrees, J2000); ``spectral_type``, the OGLE flag "O"
    (oxygen-rich) or "C" (carbon-rich); ``var_type`` (OSARG, SRV or Mira).

    The star selection depends only on the period and the photometry, so a
    catalog without positions or types gives the same rows, with NaN
    positions and "" labels.

    An OGLE star (``Star``) with more than one AllWISE counterpart within the
    match radius appears once per counterpart; only the nearest (smallest
    ``angDist``) is kept, before the photometry is required, so a star is
    identified by position and never by which counterpart has J and K.
    """
    d = dedupe_ogle_matches(pd.read_parquet(path))
    ok = d["Per1"].notna() & d["Jmag"].notna() & d["Kmag"].notna()
    ok &= d["e_Jmag"].notna() & d["e_Kmag"].notna() & (d["Per1"] > 0)
    v = d[ok]
    J, K = v["Jmag"].to_numpy(float), v["Kmag"].to_numpy(float)
    eJ, eK = v["e_Jmag"].to_numpy(float), v["e_Kmag"].to_numpy(float)
    return pd.DataFrame(
        {
            "x": np.log10(v["Per1"].to_numpy(float)),
            "w": K - w_coef * (J - K),
            "sigma_w": np.sqrt(((1 + w_coef) * eK) ** 2 + (w_coef * eJ) ** 2),
            "ra": _numeric(v, _RA_COLUMNS),
            "dec": _numeric(v, _DEC_COLUMNS),
            "spectral_type": _label(v, _SPECTRAL_COLUMNS),
            "var_type": _label(v, _VAR_TYPE_COLUMNS),
        }
    )


SKY_HALVES = ("east", "west", "inner", "outer")


def sky_half(ra, dec, which):
    """Boolean mask of one half of a galaxy's stars on the sky.

    ``east``/``west`` split at the median right ascension (east is larger
    RA); ``inner``/``outer`` split at the median angular distance from the
    median position (flat-sky distance, RA scaled by cos(dec) at the median
    declination; fine over a few degrees). Positions in degrees; the RA range
    must not wrap through 0 (it does not for either Cloud). Stars exactly at
    a median go to ``east`` and ``inner``.
    """
    if which not in SKY_HALVES:
        raise ValueError(f"which must be one of {SKY_HALVES}, got {which!r}")
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("a sky split needs a finite position for every star")
    if ra.size and ra.max() - ra.min() > 180:
        raise ValueError("right ascensions wrap through 0; shift them first")
    ra0, dec0 = np.median(ra), np.median(dec)
    if which in ("east", "west"):
        east = ra >= ra0
        return east if which == "east" else ~east
    r = np.hypot((ra - ra0) * np.cos(np.radians(dec0)), dec - dec0)
    inner = r <= np.median(r)
    return inner if which == "inner" else ~inner


def load_ogle_lpvs(path, w_coef=W_COEF):
    """x = log10(P1), W and sigma_W as arrays (see ``load_ogle_table``)."""
    t = load_ogle_table(path, w_coef)
    return t["x"].to_numpy(), t["w"].to_numpy(), t["sigma_w"].to_numpy()


def load_polygons(path):
    """Polygon vertex arrays from a region JSON file ({"regions": [{"points": ...}]})."""
    with Path(path).open() as f:
        regions = json.load(f)["regions"]
    return [np.asarray(r["points"], dtype=np.float64) for r in regions]


def scale_bounds(bounds, factor):
    """Widen (factor > 1) or narrow each slice about its midpoint; NaN stays NaN."""
    lo, hi = bounds[..., 0], bounds[..., 1]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    return np.stack([mid - factor * half, mid + factor * half], axis=-1)


def select_in_regions(x, y, polygons, factor=1.0):
    """Stars inside at least one (scaled) region.

    Returns ``keep`` (n_all,) and, for the kept stars, ``bounds`` (n, K, 2)
    and ``gate`` (n, K) (star inside region k's slice).
    """
    b = scale_bounds(region_bounds(polygons, x), factor)
    with np.errstate(invalid="ignore"):
        gate = (b[..., 0] <= y[:, None]) & (y[:, None] <= b[..., 1])
    keep = gate.any(axis=1)
    return keep, b[keep], gate[keep]
