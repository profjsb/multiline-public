"""Coordinate conventions for line parameters.

Every fit in this package stores lines as ``y = a + b * x`` with the
intercept ``a`` at ``x = 0`` (for the OGLE data, ``x = log10(P / day)``, so
``a`` is the magnitude at P = 1 d). The paper quotes intercepts at the
reference period P = 30 d. Use :func:`intercept_at` to move between the two;
never subtract the reference point from ``x`` when predicting with stored
parameters.
"""

from __future__ import annotations

import numpy as np

__all__ = ["LOG_P_REF", "intercept_at", "predict"]

#: log10 of the reference period (30 d) at which the paper quotes intercepts.
LOG_P_REF = float(np.log10(30.0))


def intercept_at(intercept, slope, x_ref, x_origin=0.0):
    """Re-express the intercept of ``y = a + b (x - x_origin)`` at ``x = x_ref``.

    Parameters
    ----------
    intercept, slope : array_like
        Line parameters, broadcast against each other (e.g. posterior draws
        of shape ``(chain, draw, K)``).
    x_ref : float
        Where the returned intercept is evaluated.
    x_origin : float, optional
        Where ``intercept`` is currently defined. Stored fits use 0.

    Returns
    -------
    ndarray
        ``intercept + slope * (x_ref - x_origin)``.

    Examples
    --------
    >>> round(float(intercept_at(16.758, -4.197, LOG_P_REF)), 3)
    10.559
    """
    return np.asarray(intercept) + np.asarray(slope) * (x_ref - x_origin)


def predict(intercept, slope, x):
    """``y = a + b x`` for parameters stored with the intercept at ``x = 0``."""
    return np.asarray(intercept) + np.asarray(slope) * np.asarray(x)
