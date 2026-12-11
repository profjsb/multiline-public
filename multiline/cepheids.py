"""OGLE classical Cepheids of the LMC and SMC: loading for the joint fit.

The analysis plane is x = log10(P / day) against the optical Wesenheit
magnitude W_I = I - c (V - I) (c = 1.55 by default, the OGLE convention).
The OGLE pulsation-mode label of each star is carried along; the fit does
not use it, and the paper compares the fitted allocations with it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

W_COEF_VI = 1.55

__all__ = ["W_COEF_VI", "load_ogle_cepheids"]


def load_ogle_cepheids(path, w_coef=W_COEF_VI):
    """One row per Cepheid with a period and mean I and V magnitudes.

    Columns: ``x`` = log10(period / day), where ``period`` is the catalog's
    primary period (single-mode stars; multi-mode stars are listed without
    one and are dropped); ``w`` = I - ``w_coef`` (V - I); ``mode``, the OGLE
    pulsation mode ("F", "1O", "2O", ...); ``ra``, ``dec`` (degrees). The
    catalog has no per-star photometric errors.
    """
    d = pd.read_parquet(path)
    ok = d["period"].notna() & d["I_mag"].notna() & d["V_mag"].notna() & (d["period"] > 0)
    v = d[ok]
    i_mag, v_mag = v["I_mag"].to_numpy(float), v["V_mag"].to_numpy(float)
    return pd.DataFrame(
        {
            "x": np.log10(v["period"].to_numpy(float)),
            "w": i_mag - w_coef * (v_mag - i_mag),
            "mode": v["mode"].astype("string").str.strip().fillna("").to_numpy(object),
            "ra": v["RA"].to_numpy(float),
            "dec": v["Dec"].to_numpy(float),
        }
    )
