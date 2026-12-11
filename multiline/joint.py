"""Joint multi-sample mixture of lines with shared slopes and distance offsets.

Model (Sec. 6 of the paper)
---------------------------
Observation i belongs to sample s_i (s = 0 is the reference sample, e.g. the
LMC) and to component z_i = k. Every component has one line shared by all
samples; sample s is shifted vertically by an offset d_s (d_0 = 0):

    y_i ~ N(beta_k0 + beta_k1 x_i + d_{s_i},  V_ik / lambda_i),
    V_ik = sigma2_{s_i k} + sigma_y,i^2 + beta_k1^2 sigma_x,i^2.

The x-errors are marginalized (they inflate the variance through the slope).
With ``nu`` set, lambda_i ~ Gamma(nu/2, nu/2), so the marginal errors are
Student-t; with ``nu=None`` lambda_i = 1. The intrinsic scatter sigma2 is
per sample and component (``sigma_mode="per_sample"``, the default) or shared
by all samples (``"shared"``). Mixing proportions p_s are per sample.

Gating. An optional boolean ``gate`` (n, K) restricts each observation to the
components it is allowed in (e.g. the polygon regions of the OGLE analysis).
It multiplies the mixture weights, p(z_i = k) ∝ p_{s_i k} gate_ik, without
renormalizing over the allowed set. This is the gating the region EM uses
(responsibilities are zero outside a component's region). Observations
allowed in no component must be removed by the caller.

Truncation. When the observations were *selected* by region (a star enters
the analysis only if it falls inside a polygon), the selection is on the
response y and the untruncated likelihood is biased toward the region's
centerline: the fitted offsets then follow where the polygons were drawn.
Optional ``bounds`` (n, K, 2) give, for each observation and component, the
interval [lo, hi] of y that region k admits at that observation's x (the
vertical slice of the polygon; see ``region_bounds``). Each component density
is then normalized over its slice,

    p(y_i | z_i = k, theta) = t_nu(y_i | mu_ik, V_ik) / T_ik,
    T_ik = P_{t_nu(mu_ik, V_ik)}(lo_ik <= y <= hi_ik)

(the normal CDF for ``nu=None``). The truncation is applied to the marginal
(lambda-integrated) density, so T does not depend on lambda and the lambda
conditional stays conjugate. Infinite bounds (the default) give T = 1.

Priors: p_s ~ Dirichlet(alpha0); beta_k ~ N(beta0_k, V0_k); each sigma ~
half-Cauchy(0, A) (or sigma2 ~ InvGamma(a0, b0) if a0/b0 are given), as in
``multiline.mcmc``; d_s ~ N(d0, d_sd^2).

Optional extensions (all off by default)
----------------------------------------
Background. With ``background=(lo, hi)`` each sample has one more mixture
component, uniform in y over [lo_i, hi_i] (density 1 / (hi_i - lo_i)), with
its own weight per sample (``alpha_bg`` is its Dirichlet parameter). It
absorbs stars that belong to no line, so an ungated fit over one selection
box needs no hand-drawn regions: pass the box as ``background`` and, to
truncate the lines to the same box, as ``bounds``. The background has no
Student-t scale: lambda_i exists only for line allocations, so its tempered
mass at rung t is [p_bg / (hi_i - lo_i)]^(1/t).

Per-component offsets (``offset_mode="per_component"``). The offset of
sample s for component k becomes d_s + delta_sk with delta_sk ~ N(0, tau_s^2)
and tau_s ~ half-Cauchy(0, ``tau_scale``) (restricted to tau_s >= 1e-100 for
numerical reasons; ``tau_scale`` must be >= 1e-50). d_s is then the population mean
offset, tau_s the spread between components (e.g. population effects that
shift sequences differently), and d_s + delta_sk the offset of component k.
tau_s = 0 is the shared-offset model.

Weight groups (``weight_group``). By default the mixing proportions are per
sample. With ``weight_group`` (an integer label per observation) they are per
group instead: p_g with g = weight_group_i. Groups that are bins of x within
each sample let a component's weight depend on x, which is what a sequence
that exists only over part of the x range needs: with one weight per sample,
a line would have to carry the same share of the stars at every x. The lines,
offsets and scatter stay per sample; only the weights use the groups.

Quadratic term (``quadratic=True``). Each line gains a curvature shared by
all samples: mu = beta_k0 + beta_k1 x + beta_k2 (x - x_pivot)^2. So
(beta_k0, beta_k1) is the tangent line of the curve at x_pivot, with its
intercept at x = 0 as for straight lines; the curve itself passes through
beta_k0 + beta_k2 x_pivot^2 at x = 0. Use ``line_values`` to evaluate the
lines. With x-errors the variance uses the local slope beta_k1 + 2 beta_k2
(x - x_pivot) (a first-order approximation; exact when sigma_x = 0).

Sampler
-------
Exact parallel tempering with the construction of ``multiline.mcmc``: rung l
targets [p(y, Z, lambda | theta)]^(1/t_l) pi(theta).

* (z_i, lambda_i) | theta: z_i with lambda_i integrated out, then lambda_i.
* p_s | Z ~ Dirichlet(alpha0 + N_sk / t).
* (beta, d) jointly, as one Gaussian block of 2K + S - 1 coefficients (the
  intercepts and offsets are strongly correlated, so they move together;
  with the extensions the block also holds the curvatures and the delta_sk). The
  proposal is the exact tempered conditional with the variances evaluated at
  the current slopes. With truncation, -log T is added to it as a
  second-order expansion about the current state (a Newton-type proposal).
  With x-errors (V then depends on the slopes) or truncation, a
  Metropolis-Hastings correction keeps the update exact; otherwise the draw
  is exact Gibbs.
* sigma2: random-walk Metropolis on log sigma2, an independent accept/reject
  per (sample, component) group; step sizes adapt during burn-in only.
* tau (per-component offsets only): tau_s^2 | delta by Gibbs, through the
  inverse-gamma scale mixture of the half-Cauchy; then a Metropolis move that
  rescales (delta_s, tau_s) together, which lets tau move when the delta_sk
  are well determined by the data. Step sizes adapt during burn-in only.

Swaps exchange theta between adjacent rungs with the ratio of the exact
theta-marginals of the rung targets (Z and lambda summed/integrated out).
Cold-chain draws are stored before swapping.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import gammaln, ndtr, stdtr

from .mcmc import (
    _inv_gamma,
    _log_weights,
    default_priors,
    log_prior_sigma2,
    sample_allocations,
    tempered_allocation_logits,
)
from .utils import TemperatureLadder, logsumexp

__all__ = [
    "JointData",
    "default_joint_priors",
    "fit_joint_offset",
    "joint_marginal_loglik",
    "line_values",
    "polygon_bounds",
    "region_bounds",
    "relabel_by_prediction",
    "results_to_dataset",
    "x_bin_groups",
]


def polygon_bounds(points, x):
    """Vertical slice [lo, hi] of a polygon at each x.

    Parameters
    ----------
    points : (m, 2) array of polygon vertices (x, y), in order.
    x : (n,) array.

    Returns
    -------
    lo, hi : (n,) arrays; NaN where x is outside the polygon's x range.

    Raises ValueError if some vertical line crosses the boundary more than
    twice (the slice would not be one interval).
    """
    P = np.asarray(points, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    x0, y0 = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    xa, xb = np.minimum(x0, x1), np.maximum(x0, x1)
    # Half-open [xa, xb) per edge so a vertex is counted once; vertical edges skipped.
    hit = (x[:, None] >= xa) & (x[:, None] < xb) & (xb > xa)
    with np.errstate(invalid="ignore", divide="ignore"):
        yy = y0 + (y1 - y0) * (x[:, None] - x0) / (x1 - x0)
    n_hit = hit.sum(axis=1)
    if np.any(n_hit > 2):
        raise ValueError("polygon slice is not a single interval (not vertically convex)")
    lo = np.where(hit, yy, np.inf).min(axis=1)
    hi = np.where(hit, yy, -np.inf).max(axis=1)
    bad = n_hit < 2
    return np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


def region_bounds(polygons, x):
    """(n, K, 2) truncation bounds from K polygons (NaN where x is outside one)."""
    out = np.empty((len(x), len(polygons), 2))
    for k, pts in enumerate(polygons):
        out[:, k, 0], out[:, k, 1] = polygon_bounds(pts, x)
    return out


class JointData:
    """Stacked observations of all samples.

    Parameters
    ----------
    y, x, sigma_x, sigma_y : (n,) arrays
        Measurement errors may be scalars (broadcast).
    sample : (n,) int array
        Sample index of each observation, 0..S-1 (0 = reference, no offset).
    gate : (n, K) bool array, optional
        Components each observation may belong to (default: all, or, with
        ``bounds``, those whose interval contains y).
    K : int, optional
        Number of components (required without ``gate`` or ``bounds``).
    bounds : (n, K, 2) array, optional
        Truncation interval [lo, hi] of y for each observation and component
        (e.g. from ``region_bounds``); NaN or infinite entries mean no bound
        on that side. Used only where the gate allows the component.
    background : (2,) or (n, 2) array, optional
        Adds a background component, uniform in y over [lo, hi] at each
        observation (every y must lie inside). With a background an
        observation need not be allowed in any line.
    quadratic : bool
        Add a curvature term beta_k2 (x - x_pivot)^2 to every line.
    x_pivot : float, optional
        Pivot of the quadratic term (default: the mean of x).
    weight_group : (n,) int array, optional
        Group 0..G-1 whose mixing proportions each observation uses (default:
        its sample). E.g. bins of x within each sample (``x_bin_groups``).
    """

    def __init__(
        self,
        y,
        x,
        sigma_x,
        sigma_y,
        sample,
        gate=None,
        K=None,
        bounds=None,
        background=None,
        quadratic=False,
        x_pivot=None,
        weight_group=None,
    ):
        self.y = np.asarray(y, dtype=np.float64)
        n = self.y.shape[0]
        self.x = np.asarray(x, dtype=np.float64)
        self.sigma_x = np.broadcast_to(np.asarray(sigma_x, dtype=np.float64), (n,)).copy()
        self.sigma_y = np.broadcast_to(np.asarray(sigma_y, dtype=np.float64), (n,)).copy()
        self.sample = np.asarray(sample)
        if self.y.ndim != 1 or self.x.shape != (n,) or self.sample.shape != (n,):
            raise ValueError("y, x and sample must be 1-D with one entry per observation")
        if not np.issubdtype(self.sample.dtype, np.integer):
            raise ValueError("sample must be an integer array")
        self.sample = self.sample.astype(np.intp)
        if n == 0 or self.sample.min() != 0:
            raise ValueError("sample indices must start at 0 (the reference sample)")
        self.S = int(self.sample.max()) + 1
        if self.S < 2:
            raise ValueError("need at least two samples (an offset needs a second sample)")
        if np.unique(self.sample).size != self.S:
            raise ValueError("every sample index 0..S-1 must have observations")
        self.grouped = weight_group is not None
        if self.grouped:
            wg = np.asarray(weight_group)
            if wg.shape != (n,) or not np.issubdtype(wg.dtype, np.integer) or wg.min() < 0:
                raise ValueError("weight_group must be an (n,) array of integers >= 0")
            self.wgroup = wg.astype(np.intp)
        else:
            self.wgroup = self.sample
        self.G = int(self.wgroup.max()) + 1  # number of weight groups (S by default)
        if bounds is not None:
            bounds = np.array(bounds, dtype=np.float64)
            if bounds.ndim != 3 or bounds.shape[0] != n or bounds.shape[2] != 2:
                raise ValueError(f"bounds must have shape ({n}, K, 2)")
            lo = np.where(np.isnan(bounds[..., 0]), -np.inf, bounds[..., 0])
            hi = np.where(np.isnan(bounds[..., 1]), np.inf, bounds[..., 1])
            inside = (lo <= self.y[:, None]) & (self.y[:, None] <= hi)
            # A slice that is NaN on both sides means x is outside the region.
            inside &= ~np.isnan(bounds).all(axis=2)
            if gate is None:
                gate = inside
            elif np.any(np.asarray(gate, dtype=bool) & ~inside):
                raise ValueError("gate allows a component whose bounds exclude the observation")
        if gate is None:
            if K is None:
                raise ValueError("K is required when no gate or bounds are given")
            gate = np.ones((n, int(K)), bool)
        self.gate = np.asarray(gate, dtype=bool)
        if self.gate.ndim != 2 or self.gate.shape[0] != n:
            raise ValueError(f"gate must have shape ({n}, K)")
        self.K = self.gate.shape[1]
        if self.K < 1:
            raise ValueError("need at least one line component")
        if K is not None and int(K) != self.K:
            raise ValueError(f"K={K} does not match a gate with {self.K} columns")
        if not np.all(np.isfinite(self.y) & np.isfinite(self.x)):
            raise ValueError("y and x must be finite")
        errs = np.concatenate([self.sigma_x, self.sigma_y])
        if not np.all(np.isfinite(errs) & (errs >= 0)):
            raise ValueError("measurement errors must be finite and >= 0")
        self.log_bg = None
        if background is not None:
            bg = np.asarray(background, dtype=np.float64)
            if bg.shape not in ((2,), (n, 2)):
                raise ValueError(f"background must have shape (2,) or ({n}, 2)")
            bg = np.broadcast_to(bg, (n, 2))
            with np.errstate(over="ignore"):  # an overflowing width is rejected below
                width = bg[:, 1] - bg[:, 0]
            if not (np.all(np.isfinite(bg)) and np.all(np.isfinite(width) & (width > 0))):
                raise ValueError("background intervals must be finite with hi > lo")
            if np.any((self.y < bg[:, 0]) | (self.y > bg[:, 1])):
                raise ValueError("every y must lie inside its background interval")
            self.log_bg = -np.log(width)
        self.has_bg = self.log_bg is not None
        if not self.has_bg and not self.gate.any(axis=1).all():
            raise ValueError("every observation must be allowed in at least one component")
        self.n = n
        self.quadratic = bool(quadratic)
        if x_pivot is None:
            x_pivot = float(np.mean(self.x)) if self.quadratic else 0.0
        self.x_pivot = float(x_pivot)
        if not np.isfinite(self.x_pivot):
            raise ValueError("x_pivot must be finite")
        cols = [np.ones(n), self.x]
        if self.quadratic:
            cols.append((self.x - self.x_pivot) ** 2)
        self.X = np.column_stack(cols)
        self.P = self.X.shape[1]  # coefficients per line
        self.dq = 2.0 * (self.x - self.x_pivot)  # d/dx of the quadratic column
        self.sx2 = self.sigma_x**2
        self.sy2 = self.sigma_y**2
        with np.errstate(divide="ignore"):
            self.log_gate = np.log(self.gate.astype(np.float64))
        self.has_x_err = bool(np.any(self.sigma_x > 0))
        self.lo = np.full((n, self.K), -np.inf)
        self.hi = np.full((n, self.K), np.inf)
        if bounds is not None:
            if bounds.shape[1] != self.K:
                raise ValueError(f"bounds has {bounds.shape[1]} components, gate has {self.K}")
            # Outside the gate the component is never used: leave it untruncated.
            self.lo = np.where(self.gate, lo, -np.inf)
            self.hi = np.where(self.gate, hi, np.inf)
        self.truncated = bool(np.any(np.isfinite(self.lo)) or np.any(np.isfinite(self.hi)))


# ---------------------------------------------------------------------------
# Priors and state
# ---------------------------------------------------------------------------
def default_joint_priors(data, d0=0.0, d_sd=10.0):
    """Weakly informative priors (``mcmc.default_priors`` on the reference sample)."""
    ref = data.sample == 0
    base = default_priors(data.y[ref], data.X[ref], data.K)
    return {
        "alpha0": np.ones(data.K),
        "beta0": base["beta0"],
        "V0_inv": base["V0_inv"],
        "sigma_scale": base["sigma_scale"],
        "d0": np.full(data.S - 1, float(d0)),
        "d_sd": np.full(data.S - 1, float(d_sd)),
        "alpha_bg": 1.0,  # Dirichlet parameter of the background weight
        "tau_scale": np.full(data.S - 1, base["sigma_scale"]),  # half-Cauchy scale of tau
    }


def _resolve_priors(data, priors, offset_mode="shared"):
    out = default_joint_priors(data)
    priors = dict(priors or {})
    if "a0" in priors or "b0" in priors:  # inverse-gamma prior on sigma2
        if not ("a0" in priors and "b0" in priors):
            raise ValueError("an inverse-gamma sigma2 prior needs both a0 and b0")
        out.pop("sigma_scale")
        out["a0"] = out["b0"] = None
    for key, val in priors.items():
        if key not in out:
            raise ValueError(f"unknown prior key {key!r}")
        out[key] = val
    K, S, P = data.K, data.S, data.P
    out["alpha0"] = np.broadcast_to(np.asarray(out["alpha0"], float), (K,)).copy()
    out["beta0"] = np.broadcast_to(np.asarray(out["beta0"], float), (K, P)).copy()
    out["V0_inv"] = np.broadcast_to(np.asarray(out["V0_inv"], float), (K, P, P)).copy()
    out["d0"] = np.broadcast_to(np.asarray(out["d0"], float), (S - 1,)).copy()
    out["d_sd"] = np.broadcast_to(np.asarray(out["d_sd"], float), (S - 1,)).copy()
    out["tau_scale"] = np.broadcast_to(np.asarray(out["tau_scale"], float), (S - 1,)).copy()
    out["alpha_bg"] = float(out["alpha_bg"])
    scales = [out["sigma_scale"]] if "sigma_scale" in out else [out["a0"], out["b0"]]
    scales = [float(v) for v in scales]
    if np.any(out["alpha0"] <= 0) or np.any(out["d_sd"] <= 0) or min(scales) <= 0:
        raise ValueError("alpha0, d_sd and the sigma prior parameters must be > 0")
    # tau is bounded below at 1e-100 (see _TAU2_FLOOR); a scale this far above
    # the bound keeps the excluded prior mass negligible, and its square finite.
    # The shared-offset model has no tau, so its (default) scale is not checked.
    scale = out["tau_scale"]
    if offset_mode == "per_component" and not np.all(
        np.isfinite(scale**2) & (scale >= _TAU_SCALE_MIN)
    ):
        raise ValueError(f"tau_scale must be finite and >= {_TAU_SCALE_MIN:g}")
    if not (np.isfinite(out["alpha_bg"]) and out["alpha_bg"] > 0):
        raise ValueError("alpha_bg must be finite and > 0")
    for k in range(K):
        if np.any(np.linalg.eigvalsh((out["V0_inv"][k] + out["V0_inv"][k].T) / 2) <= 0):
            raise ValueError(f"V0_inv[{k}] must be positive definite")
    return out


def _initial_state(data, init, sigma_mode, offset_mode="shared", pri=None):
    K, S, P, G = data.K, data.S, data.P, data.G
    if init is None or "beta" not in init:
        raise ValueError("init must provide beta (K, 2); e.g. from EM fits")
    beta = np.array(init["beta"], float)
    if P == 3 and beta.shape == (K, 2):  # start a quadratic fit from straight lines
        beta = np.column_stack([beta, np.zeros(K)])
    if beta.shape != (K, P):
        raise ValueError(f"init beta must have shape ({K}, {P}), got {beta.shape}")
    d = np.broadcast_to(np.asarray(init.get("d", 0.0), float), (S - 1,)).copy()
    sigma2 = np.broadcast_to(np.asarray(init.get("sigma2", np.full(K, 0.01)), float), (S, K)).copy()
    if sigma_mode == "shared":
        sigma2[:] = sigma2.mean(axis=0)
    if not np.all(np.isfinite(sigma2) & (sigma2 > 0)):
        raise ValueError(f"initial sigma2 must be finite and > 0, got {sigma2}")
    p = np.broadcast_to(np.asarray(init.get("p", np.ones(K) / K), float), (G, K)).copy()
    if np.any(p < 0) or np.any(p.sum(axis=1) <= 0):
        raise ValueError("initial p must be >= 0 with a positive sum per sample")
    p /= p.sum(axis=1, keepdims=True)
    if data.has_bg:  # last column: the background weight
        p_bg = np.broadcast_to(np.asarray(init.get("p_bg", 0.05), float), (G,))
        if not np.all((p_bg > 0) & (p_bg < 1)):
            raise ValueError("initial p_bg must be in (0, 1)")
        p = np.column_stack([p * (1 - p_bg[:, None]), p_bg])
    if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(d)):
        raise ValueError("initial beta and d must be finite")
    # Per-component offsets: delta (S-1, K) about d, with spread tau. In the
    # shared mode delta stays zero and tau2 is None.
    delta = np.zeros((S - 1, K))
    tau2 = None
    if offset_mode == "per_component":
        delta = np.broadcast_to(np.asarray(init.get("delta", 0.0), float), (S - 1, K)).copy()
        default_tau = pri["tau_scale"] if pri is not None else 0.1
        tau = np.broadcast_to(np.asarray(init.get("tau", default_tau), float), (S - 1,))
        tau2 = tau**2  # a tiny tau can square to zero
        tau_ok = np.isfinite(tau2) & (tau > 0) & (tau2 >= _TAU2_FLOOR)
        if not np.all(np.isfinite(delta)) or not np.all(tau_ok):
            raise ValueError(
                "initial delta must be finite and tau finite and > 0 (tau^2 >= 1e-200)"
            )
    return {
        "beta": beta,
        "d": d,
        "delta": delta,
        "tau2": tau2,
        "tau_aux": None if tau2 is None else tau2.copy(),
        "sigma2": sigma2,
        "p": p,
        "k": np.zeros(data.n, np.intp),
        "lam": np.ones(data.n),
        "_step": np.full((S, K), 0.3),
        "_tau_step": np.full(S - 1, 0.3),
    }


# ---------------------------------------------------------------------------
# Likelihood pieces
# ---------------------------------------------------------------------------
def _offset_matrix(d, delta):
    """(S, K) vertical offset of every sample and component (row 0, the reference, is 0)."""
    return np.vstack([np.zeros((1, delta.shape[1])), d[:, None] + delta])


def _slope2(data, beta):
    """Squared local slope of every line at every observation, broadcastable to (n, K)."""
    if data.P == 2:
        return beta[None, :, 1] ** 2
    return (beta[None, :, 1] + beta[None, :, 2] * data.dq[:, None]) ** 2


def _slope_alloc(data, beta, k):
    """Local slope of each observation's line k_i, (n,)."""
    if data.P == 2:
        return beta[k, 1]
    return beta[k, 1] + beta[k, 2] * data.dq


def _mu_alloc(data, beta, k):
    """Line value of each observation's line k_i (without the offset), (n,)."""
    mu = beta[k, 0] + beta[k, 1] * data.x
    if data.P == 3:
        mu = mu + beta[k, 2] * data.X[:, 2]
    return mu


def _line_alloc(data, state):
    """Component index clipped to the lines, and the mask of line allocations.

    With a background, allocation K means "background": such observations
    carry no information about the lines, so they are masked out (the mask
    is None without a background).
    """
    k = state["k"]
    if not data.has_bg:
        return k, None
    return np.minimum(k, data.K - 1), k < data.K


def _masked(values, on):
    return values if on is None else np.where(on, values, 0.0)


def _std_cdf_pdf_h(a, nu):
    """CDF F, density f and h = -f'/f of the standardized error law at a."""
    finite = np.isfinite(a)
    af = np.where(finite, a, 0.0)
    if nu is None:
        F = ndtr(a)
        f = np.exp(-0.5 * af**2) / np.sqrt(2 * np.pi)
        h = af
    else:
        F = stdtr(nu, a)
        logc = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
        f = np.exp(logc - 0.5 * (nu + 1) * np.log1p(af**2 / nu))
        h = (nu + 1) * af / (nu + af**2)
    return F, np.where(finite, f, 0.0), np.where(finite, h, 0.0)


def _log_trunc_mass(lo, hi, mu, V, nu, derivs=False):
    """log T = log P(lo <= y <= hi) for y ~ t_nu(mu, V) (normal if nu is None).

    With ``derivs``, also returns d log T / d mu and d^2 log T / d mu^2.
    """
    s = np.sqrt(V)
    al = (lo - mu) / s
    au = (hi - mu) / s
    flip = al > 0  # both bounds in the upper tail: use the lower tail instead
    Fu, fu, hu = _std_cdf_pdf_h(np.where(flip, -al, au), nu)
    Fl, fl, hl = _std_cdf_pdf_h(np.where(flip, -au, al), nu)
    T = np.maximum(Fu - Fl, 1e-300)
    logT = np.log(T)
    if not derivs:
        return logT
    # f and h*f at the unflipped bounds (f is even, h is odd).
    f_u = np.where(flip, fl, fu)
    f_l = np.where(flip, fu, fl)
    hf_u = np.where(flip, -hl * fl, hu * fu)
    hf_l = np.where(flip, -hu * fu, hl * fl)
    g = f_u - f_l
    d1 = -g / (s * T)
    d2 = -(hf_u - hf_l) / (V * T) - d1**2
    return logT, d1, d2


def _mean_var_logw(data, state, nu):
    """mu, V and log mixture weights (including -log T) of the lines, each (n, K)."""
    d = np.asarray(state["d"], float)
    delta = state.get("delta")  # absent in hand-built states: shared offsets
    if delta is None or not np.any(delta):  # one offset per observation, broadcast
        off = np.concatenate([[0.0], d])[data.sample][:, None]
    else:
        off = _offset_matrix(d, delta)[data.sample]
    mu = data.X @ state["beta"].T + off
    V = (
        state["sigma2"][data.sample]
        + data.sy2[:, None]
        + _slope2(data, state["beta"]) * data.sx2[:, None]
    )
    logw = _log_weights(state["p"][:, : data.K])[data.wgroup] + data.log_gate
    if data.truncated:
        logw = logw - _log_trunc_mass(data.lo, data.hi, mu, V, nu)
    return mu, V, logw


def _rung_logits(data, state, nu, t):
    """Allocation logits at temperature t: (n, K) lines, then the background column.

    Also returns A and log_B of the Student-t scale conditional (lines only).
    """
    mu, V, logw = _mean_var_logw(data, state, nu)
    logits, A, log_B = tempered_allocation_logits((data.y[:, None] - mu) ** 2, V, logw, nu, t)
    if data.has_bg:
        log_bg = (_log_weights(state["p"][:, -1])[data.wgroup] + data.log_bg) / t
        logits = np.column_stack([logits, log_bg])
    return logits, A, log_B


def joint_marginal_loglik(data, state, nu, temperature=1.0):
    """log of the theta-marginal of the rung target, minus the log prior.

    At temperature 1 this is the observed-data log-likelihood log p(y | theta).

    ``state`` holds ``beta``, ``d``, ``sigma2``, ``p`` and, for per-component
    offsets, ``delta``: a sampler state or one stored draw. With a background,
    ``p`` is either (G, K + 1) with the background weight last (the sampler's
    form) or the line weights (G, K) together with ``p_bg`` (G,) (the form
    ``fit_joint_offset`` returns); G is the number of weight groups (the
    number of samples by default).
    """
    G, K = data.G, data.K
    p = np.asarray(state["p"], float)
    if data.has_bg and p.shape == (G, K):
        if state.get("p_bg") is None:
            raise ValueError("with a background, p must be (G, K + 1) or come with p_bg (G,)")
        p = np.column_stack([p, np.broadcast_to(np.asarray(state["p_bg"], float), (G,))])
    elif p.shape != (G, K + data.has_bg):
        raise ValueError(f"p must have shape ({G}, {K + data.has_bg}), got {p.shape}")
    if p is not state["p"]:  # a list, or p and p_bg apart
        state = {**state, "p": p}
    logits, _, _ = _rung_logits(data, state, nu, temperature)
    return float(np.sum(logsumexp(logits, axis=1)))


# ---------------------------------------------------------------------------
# Updates
# ---------------------------------------------------------------------------
def _pack(theta, hier):
    """Coefficient vector of the block: beta, d and (per-component offsets) delta."""
    beta, d, delta = theta
    parts = [beta.ravel(), d]
    if hier:
        parts.append(delta.ravel())
    return np.concatenate(parts)


def _unpack(data, v, hier):
    K, S, P = data.K, data.S, data.P
    nb = K * P
    beta = v[:nb].reshape(K, P)
    d = v[nb : nb + S - 1]
    delta = v[nb + S - 1 :].reshape(S - 1, K) if hier else np.zeros((S - 1, K))
    return beta, d, delta


def _block_system(data, state, lin, t, pri, nu, expand=True):
    """Mean and Cholesky factor of the precision of the (beta, d, delta) proposal.

    ``lin`` = (beta, d, delta) is the expansion point: the variances are
    evaluated at its slopes and, with truncation (and ``expand``), -log T / t
    is replaced by its second-order expansion in the means about it. Returns
    None if that makes the precision indefinite.
    """
    K, S, P = data.K, data.S, data.P
    beta_lin, d_lin, delta_lin = lin
    s, lam = data.sample, state["lam"]
    k, on = _line_alloc(data, state)
    hier = state["tau2"] is not None
    V = state["sigma2"][s, k] + data.sy2 + _slope_alloc(data, beta_lin, k) ** 2 * data.sx2
    w = lam / (t * V)
    wy = w * data.y
    if data.truncated and expand:
        idx = np.arange(data.n)
        mu0 = _mu_alloc(data, beta_lin, k) + _offset_matrix(d_lin, delta_lin)[s, k]
        _, d1, d2 = _log_trunc_mass(data.lo[idx, k], data.hi[idx, k], mu0, V, nu, derivs=True)
        # -logT/t ~ const - (d1/t)(mu - mu0) - (d2/(2t))(mu - mu0)^2
        w = w + d2 / t
        wy = wy - d1 / t + (d2 / t) * mu0
    w, wy = _masked(w, on), _masked(wy, on)  # background allocations carry no weight
    nb = K * P
    m = nb + (S - 1) + ((S - 1) * K if hier else 0)
    Pm = np.zeros((m, m))
    rhs = np.zeros(m)
    # Weighted sums of products of the design columns (1, x[, (x - x_pivot)^2]).
    cols = [None] + [data.X[:, a] for a in range(1, P)]
    wc = [w] + [w * cols[a] for a in range(1, P)]
    G = np.empty((P, P, K))
    r = np.empty((P, K))
    for a in range(P):
        r[a] = np.bincount(k, wy if a == 0 else wy * cols[a], K)
        for b in range(a, P):
            G[a, b] = G[b, a] = np.bincount(k, wc[a] if b == 0 else wc[a] * cols[b], K)
    for j in range(K):
        blk = slice(P * j, P * j + P)
        Pm[blk, blk] = G[:, :, j] + pri["V0_inv"][j]
        rhs[blk] = r[:, j] + pri["V0_inv"][j] @ pri["beta0"][j]
    comp = np.arange(K)
    for ss in range(1, S):
        c = nb + ss - 1
        in_s = s == ss
        ks = k[in_s]
        ws = [np.bincount(ks, wc[a][in_s], K) for a in range(P)]
        for a in range(P):
            Pm[a:nb:P, c] = ws[a]
            Pm[c, a:nb:P] = ws[a]
        prec_d = 1.0 / pri["d_sd"][ss - 1] ** 2
        Pm[c, c] = ws[0].sum() + prec_d
        rhs[c] = np.sum(wy[in_s]) + prec_d * pri["d0"][ss - 1]
        if hier:  # delta_sk: indicator of (sample ss, component k); prior N(0, tau2)
            e = nb + (S - 1) + (ss - 1) * K + comp
            Pm[e, e] = ws[0] + 1.0 / state["tau2"][ss - 1]
            Pm[e, c] = ws[0]
            Pm[c, e] = ws[0]
            for a in range(P):
                Pm[P * comp + a, e] = ws[a]
                Pm[e, P * comp + a] = ws[a]
            rhs[e] = np.bincount(ks, wy[in_s], K)
    try:
        C = np.linalg.cholesky(Pm)
        mean = np.linalg.solve(Pm, rhs)
    except np.linalg.LinAlgError:
        return None
    return mean, C


def _proposal_system(data, state, lin, t, pri, nu):
    """Newton-type proposal at a point; falls back to the untruncated conditional.

    The choice depends only on the expansion point, so the reverse proposal
    in the MH ratio is computed the same way.
    """
    sys_ = _block_system(data, state, lin, t, pri, nu)
    if sys_ is None:
        sys_ = _block_system(data, state, lin, t, pri, nu, expand=False)
    if sys_ is None:
        # The untruncated conditional precision is positive definite in exact
        # arithmetic. It fails only when the priors are ~1e16 times weaker than
        # the likelihood: e.g. with per-component offsets, d and delta are
        # separated only by their priors (d_sd and tau).
        raise np.linalg.LinAlgError(
            "the (beta, d, delta) conditional precision is numerically singular; "
            "use tighter priors (V0_inv, d_sd, tau_scale) or rescale the data"
        )
    return sys_


def _block_logtarget(data, state, theta, t, pri, nu):
    """Tempered log target of (beta, d, delta) given Z, lambda, sigma2 and tau (up to a constant)."""
    beta, d, delta = theta
    s, lam = data.sample, state["lam"]
    k, on = _line_alloc(data, state)
    V = state["sigma2"][s, k] + data.sy2 + _slope_alloc(data, beta, k) ** 2 * data.sx2
    mu = _mu_alloc(data, beta, k) + _offset_matrix(d, delta)[s, k]
    r = data.y - mu
    ll = -0.5 * np.sum(_masked(np.log(V) + lam * r**2 / V, on))
    if data.truncated:
        idx = np.arange(data.n)
        ll -= np.sum(_masked(_log_trunc_mass(data.lo[idx, k], data.hi[idx, k], mu, V, nu), on))
    db = beta - pri["beta0"]
    lp = -0.5 * np.einsum("ki,kij,kj->", db, pri["V0_inv"], db)
    lp += -0.5 * np.sum(((d - pri["d0"]) / pri["d_sd"]) ** 2)
    if state["tau2"] is not None:
        lp += -0.5 * np.sum(delta**2 / state["tau2"][:, None])
    return ll / t + lp


def _mvn_logpdf_chol(v, mean, C):
    """log N(v | mean, P^-1) with P = C C^T, up to the 2*pi constant."""
    z = C.T @ (v - mean)
    return np.sum(np.log(np.diag(C))) - 0.5 * z @ z


def _update_block(data, state, t, pri, nu, rng, stats):
    hier = state["tau2"] is not None
    cur_t = (state["beta"], state["d"], state["delta"])
    mean, C = _proposal_system(data, state, cur_t, t, pri, nu)
    prop = mean + np.linalg.solve(C.T, rng.standard_normal(len(mean)))
    prop_t = _unpack(data, prop, hier)
    if not (data.has_x_err or data.truncated):  # exact conditional: Gibbs draw
        state["beta"], state["d"], state["delta"] = prop_t
        return
    cur = _pack(cur_t, hier)
    mean_r, C_r = _proposal_system(data, state, prop_t, t, pri, nu)
    log_a = (
        _block_logtarget(data, state, prop_t, t, pri, nu)
        - _block_logtarget(data, state, cur_t, t, pri, nu)
        + _mvn_logpdf_chol(cur, mean_r, C_r)
        - _mvn_logpdf_chol(prop, mean, C)
    )
    accepted = bool(np.log(rng.random()) < log_a)
    if accepted:
        state["beta"], state["d"], state["delta"] = prop_t
    if stats is not None:
        stats["block"] += (1, int(accepted))


def _update_sigma2(data, state, t, pri, nu, rng, adapt, sigma_mode, stats):
    """Random-walk MH on log sigma2, one accept/reject per group (vectorized)."""
    K, S = data.K, data.S
    s, lam, beta = data.sample, state["lam"], state["beta"]
    k, on = _line_alloc(data, state)
    mu = _mu_alloc(data, beta, k) + _offset_matrix(state["d"], state["delta"])[s, k]
    r2 = (data.y - mu) ** 2
    rest = data.sy2 + _slope_alloc(data, beta, k) ** 2 * data.sx2
    if data.truncated:
        idx = np.arange(data.n)
        lo, hi = data.lo[idx, k], data.hi[idx, k]
    if sigma_mode == "shared":
        group, n_groups = k, K
        cur = state["sigma2"][0].copy()
        step = state["_step"][0].copy()
    else:
        group, n_groups = s * K + k, S * K
        cur = state["sigma2"].ravel().copy()
        step = state["_step"].ravel().copy()
    new = cur * np.exp(step * rng.standard_normal(n_groups))

    def group_ll(s2):
        V = s2[group] + rest
        ll = -0.5 * (np.log(V) + lam * r2 / V)
        if data.truncated:
            ll = ll - _log_trunc_mass(lo, hi, mu, V, nu)
        return np.bincount(group, _masked(ll, on), n_groups)

    log_a = (
        (group_ll(new) - group_ll(cur)) / t
        + log_prior_sigma2(new, pri)
        - log_prior_sigma2(cur, pri)
        + np.log(new)
        - np.log(cur)  # Jacobian of the log transform
    )
    acc = np.log(rng.random(n_groups)) < log_a
    out = np.where(acc, new, cur)
    if adapt:  # Robbins-Monro toward 44% acceptance (burn-in only)
        step = step * np.exp(0.05 * (acc.astype(float) - 0.44))
    if sigma_mode == "shared":
        state["sigma2"] = np.tile(out, (S, 1))
        state["_step"] = np.tile(step, (S, 1))
    else:
        state["sigma2"] = out.reshape(S, K)
        state["_step"] = step.reshape(S, K)
    if stats is not None:
        stats["sigma2"][:, 0] += 1
        stats["sigma2"][:, 1] += acc


# tau is restricted to tau >= 1e-100 so that 1 / tau^2 stays finite: the prior
# is the half-Cauchy truncated there. Scales below _TAU_SCALE_MIN are refused,
# so the excluded prior mass is below 1e-50 and the bound is never reached in
# practice.
_TAU2_FLOOR = 1e-200
_TAU_SCALE_MIN = 1e-50


def _update_tau(data, state, t, pri, nu, rng, adapt, stats):
    """Spread tau_s of the per-component offsets (one per non-reference sample).

    1. tau_s^2 | delta_s by Gibbs. tau ~ half-Cauchy(0, A) is the scale
       mixture tau2 | a ~ InvGamma(1/2, 1/a), a ~ InvGamma(1/2, 1/A^2), so
       a | tau2 ~ InvGamma(1, 1/tau2 + 1/A^2) and
       tau2 | delta, a ~ InvGamma((K + 1)/2, sum(delta^2)/2 + 1/a).
    2. A Metropolis move (delta_s, tau_s) -> (g delta_s, g tau_s) with
       log g ~ N(0, step^2). The prior of delta given tau is invariant up to
       the Jacobian, so only the likelihood and the prior of tau enter:
       log a = dloglik / t - log g - (g^-2 - 1) / (a tau2).
       The Gibbs step alone moves tau slowly when the data pin down delta.

    tau2 >= _TAU2_FLOOR throughout: a Gibbs draw below the bound is set to it
    and a scale proposal that crosses it is rejected (see _TAU2_FLOOR).
    """
    K, S = data.K, data.S
    A2 = pri["tau_scale"] ** 2
    size = (S - 1,)
    state["tau_aux"] = _inv_gamma(1.0, 1.0 / state["tau2"] + 1.0 / A2, rng, size)
    scale = 0.5 * np.sum(state["delta"] ** 2, axis=1) + 1.0 / state["tau_aux"]
    state["tau2"] = np.maximum(_inv_gamma((K + 1) / 2, scale, rng, size), _TAU2_FLOOR)

    s, lam, beta = data.sample, state["lam"], state["beta"]
    k, on = _line_alloc(data, state)
    V = state["sigma2"][s, k] + data.sy2 + _slope_alloc(data, beta, k) ** 2 * data.sx2
    mu = _mu_alloc(data, beta, k) + _offset_matrix(state["d"], state["delta"])[s, k]
    log_g = state["_tau_step"] * rng.standard_normal(S - 1)
    g = np.exp(log_g)
    shift = np.vstack([np.zeros((1, K)), (g - 1.0)[:, None] * state["delta"]])[s, k]
    if data.truncated:
        idx = np.arange(data.n)
        lo, hi = data.lo[idx, k], data.hi[idx, k]

    def sample_ll(m):
        ll = -0.5 * lam * (data.y - m) ** 2 / V
        if data.truncated:
            ll = ll - _log_trunc_mass(lo, hi, m, V, nu)
        return np.bincount(s, _masked(ll, on), S)[1:]

    log_a = (
        (sample_ll(mu + shift) - sample_ll(mu)) / t
        - log_g
        - np.expm1(-2.0 * log_g) / (state["tau_aux"] * state["tau2"])
    )
    new_tau2 = g**2 * state["tau2"]
    acc = (np.log(rng.random(S - 1)) < log_a) & (new_tau2 >= _TAU2_FLOOR)
    state["delta"] = np.where(acc[:, None], g[:, None] * state["delta"], state["delta"])
    state["tau2"] = np.where(acc, new_tau2, state["tau2"])
    if adapt:
        state["_tau_step"] = state["_tau_step"] * np.exp(0.05 * (acc.astype(float) - 0.44))
    if stats is not None:
        stats["tau"][:, 0] += 1
        stats["tau"][:, 1] += acc


def _sweep(data, state, t, pri, nu, rng, adapt, sigma_mode, stats=None):
    """One sweep at temperature t (allocations, p, (beta, d, delta), sigma2, tau)."""
    logits, A, log_B = _rung_logits(data, state, nu, t)
    k = np.argmax(sample_allocations(logits, 1.0, rng), axis=1)
    n, K = data.n, data.K
    state["k"] = k
    kl, on = _line_alloc(data, state)
    state["lam"] = np.ones(n) if nu is None else rng.gamma(A, np.exp(-log_B[np.arange(n), kl]))
    if on is not None:
        state["lam"][~on] = 1.0  # the background has no Student-t scale
    if not np.all(np.isfinite(state["lam"]) & (state["lam"] > 0)):
        raise FloatingPointError("Student-t scale lambda not representable")
    Kp = K + int(data.has_bg)
    G = data.G
    counts = np.bincount(data.wgroup * Kp + k, minlength=G * Kp).reshape(G, Kp)
    alpha = np.append(pri["alpha0"], pri["alpha_bg"]) if data.has_bg else pri["alpha0"]
    state["p"] = np.vstack([rng.dirichlet(alpha + counts[g] / t) for g in range(G)])
    _update_block(data, state, t, pri, nu, rng, stats)
    _update_sigma2(data, state, t, pri, nu, rng, adapt, sigma_mode, stats)
    if state["tau2"] is not None:
        _update_tau(data, state, t, pri, nu, rng, adapt, stats)
    return state


def _new_stats(data, sigma_mode):
    n_groups = data.K if sigma_mode == "shared" else data.S * data.K
    return {
        "block": np.zeros(2, int),
        "sigma2": np.zeros((n_groups, 2), int),
        "tau": np.zeros((data.S - 1, 2), int),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _run_chain(
    data, L, t_max, iters, burnin, thin, swap_every, nu, sigma_mode, pri, init, seed, offset_mode
):
    rng = np.random.default_rng(seed)
    ladder = TemperatureLadder(L=L, t_max=t_max)
    rungs = [_initial_state(data, init, sigma_mode, offset_mode, pri) for _ in range(L)]
    hier = offset_mode == "per_component"
    swaps = np.zeros(max(L - 1, 0), int)
    attempts = np.zeros(max(L - 1, 0), int)
    draws = {"beta": [], "d": [], "sigma2": [], "p": [], "log_lik": []}
    if hier:
        draws.update({"delta": [], "tau": []})
    alloc_counts = np.zeros((data.n, data.K + int(data.has_bg)), np.int64)
    cold_stats = _new_stats(data, sigma_mode)
    t0 = time.perf_counter()
    for it in range(iters):
        adapt = it < burnin
        for r in range(L):
            stats = cold_stats if (r == 0 and not adapt) else None
            rungs[r] = _sweep(data, rungs[r], ladder.t[r], pri, nu, rng, adapt, sigma_mode, stats)
        if it >= burnin and (it - burnin) % thin == 0:  # store before swapping
            c = rungs[0]
            draws["beta"].append(c["beta"].copy())
            draws["d"].append(c["d"].copy())
            draws["sigma2"].append(c["sigma2"].copy())
            draws["p"].append(c["p"].copy())
            if hier:
                draws["delta"].append(c["delta"].copy())
                draws["tau"].append(np.sqrt(c["tau2"]))
            draws["log_lik"].append(joint_marginal_loglik(data, c, nu, 1.0))
            alloc_counts[np.arange(data.n), c["k"]] += 1
        if L > 1 and (it + 1) % swap_every == 0:
            for r in range(L - 1):
                a, b = rungs[r], rungs[r + 1]
                tl, th = ladder.t[r], ladder.t[r + 1]
                log_r = (
                    joint_marginal_loglik(data, b, nu, tl)
                    + joint_marginal_loglik(data, a, nu, th)
                    - joint_marginal_loglik(data, a, nu, tl)
                    - joint_marginal_loglik(data, b, nu, th)
                )
                attempts[r] += 1
                if np.log(rng.random()) < log_r:
                    rungs[r], rungs[r + 1] = b, a
                    swaps[r] += 1

    def rate(counts):  # NaN where never tried (exact Gibbs)
        tried, acc = counts[..., 0], counts[..., 1]
        return np.where(tried > 0, acc / np.maximum(tried, 1), np.nan)

    out = {key: np.array(val) for key, val in draws.items()}
    if data.has_bg:  # split the background weight off the line weights
        out["p_bg"] = out["p"][..., data.K]
        out["p"] = out["p"][..., : data.K]
    if hier:
        out["acceptance_tau"] = rate(cold_stats["tau"])
    out.update(
        {
            "alloc_prob": alloc_counts / max(len(out["d"]), 1),
            "swap_rates": swaps / np.maximum(attempts, 1),
            "acceptance_block": float(rate(cold_stats["block"])),
            "acceptance_sigma2": rate(cold_stats["sigma2"]),
            "temperatures": ladder.t.copy(),
            "runtime_s": time.perf_counter() - t0,
        }
    )
    return out


def fit_joint_offset(
    data,
    init,
    *,
    L=4,
    t_max=2.0,
    iters=4000,
    burnin=None,
    thin=1,
    swap_every=5,
    nu=5.0,
    sigma_mode="per_sample",
    offset_mode="shared",
    priors=None,
    chains=1,
    seed=0,
    n_jobs=None,
):
    """Fit the joint shared-slope offset model with exact parallel tempering.

    Parameters
    ----------
    data : JointData
    init : dict
        Starting values for every rung: ``beta`` (K, 2) with intercepts at
        x = 0 (or (K, 3) with a quadratic term: intercept, slope and
        curvature about ``data.x_pivot``), and optionally ``d`` (S-1,),
        ``sigma2`` ((S,) K), ``p`` ((S,) K) (line weights), ``p_bg`` ((S,),
        background weight), ``delta`` ((S-1,) K) and ``tau`` (S-1,).
    L, t_max : int, float
        Geometric temperature ladder from 1 to ``t_max`` (L = 1: no tempering).
    iters, burnin, thin : int
        Iterations per chain; the first ``burnin`` (default ``iters // 2``)
        are discarded, then every ``thin``-th is kept.
    swap_every : int
        Attempt adjacent-rung swaps every this many iterations.
    nu : float or None
        Student-t degrees of freedom (None or <= 0: Gaussian errors).
    sigma_mode : {"per_sample", "shared"}
        Intrinsic scatter per (sample, component) or per component.
    offset_mode : {"shared", "per_component"}
        One offset d_s per sample, or d_s + delta_sk per component with
        delta_sk ~ N(0, tau_s^2) (see the module docstring).
    priors : dict, optional
        Overrides for ``default_joint_priors`` (alpha0, beta0, V0_inv,
        sigma_scale, d0, d_sd, alpha_bg, tau_scale; or a0 and b0 for an
        inverse-gamma sigma2 prior).
    chains : int
        Independent chains, seeded from ``numpy.random.SeedSequence(seed)``.
    n_jobs : int, optional
        Worker processes for the chains (default: one per chain, at most 8).

    Returns
    -------
    dict
        Draws stacked on a leading chain axis: ``beta`` (C, D, K, 2)
        (intercept at x = 0, slope), or (C, D, K, 3) with a quadratic term
        (curvature last; see ``line_values``), ``d`` (C, D, S-1), ``sigma2``
        (C, D, S, K), ``p`` (C, D, G, K) (G weight groups; G = S by default),
        ``log_lik`` (C, D) (observed-data log-likelihood); ``alloc_prob``
        (n, K) posterior allocation probabilities pooled over chains;
        ``swap_rates`` (C, L-1); acceptance rates; ``temperatures``;
        ``settings``; ``priors``.
        With a background: ``p_bg`` (C, D, G), and ``alloc_prob`` has a last
        background column (``p`` then sums to 1 - p_bg). With per-component
        offsets: ``delta`` (C, D, S-1, K), ``tau`` (C, D, S-1) and
        ``acceptance_tau``; the offset of component k is d + delta_k.
    """
    if sigma_mode not in ("per_sample", "shared"):
        raise ValueError(f"sigma_mode must be 'per_sample' or 'shared', got {sigma_mode!r}")
    if offset_mode not in ("shared", "per_component"):
        raise ValueError(f"offset_mode must be 'shared' or 'per_component', got {offset_mode!r}")
    iters, L, thin, swap_every, chains = map(int, (iters, L, thin, swap_every, chains))
    burnin = iters // 2 if burnin is None else int(burnin)
    if not 0 <= burnin < iters:
        raise ValueError(f"burnin must be in [0, iters); got {burnin} for iters={iters}")
    if min(thin, swap_every, chains, L) < 1:
        raise ValueError("L, thin, swap_every and chains must be >= 1")
    nu = None if nu is None or nu <= 0 else float(nu)
    pri = _resolve_priors(data, priors, offset_mode)
    _initial_state(data, init, sigma_mode, offset_mode, pri)  # validate before spawning workers
    seeds = np.random.SeedSequence(seed).spawn(chains)
    args = [
        (
            data,
            L,
            t_max,
            iters,
            burnin,
            thin,
            swap_every,
            nu,
            sigma_mode,
            pri,
            init,
            sq,
            offset_mode,
        )
        for sq in seeds
    ]
    if chains == 1 or n_jobs == 1:
        runs = [_run_chain(*a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs or min(chains, 8)) as pool:
            runs = list(pool.map(_run_chain, *zip(*args, strict=True)))
    keys = ["beta", "d", "sigma2", "p", "log_lik"]
    keys += ["p_bg"] if data.has_bg else []
    keys += ["delta", "tau", "acceptance_tau"] if offset_mode == "per_component" else []
    out = {key: np.stack([r[key] for r in runs]) for key in keys}
    out["alloc_prob"] = np.mean([r["alloc_prob"] for r in runs], axis=0)
    out["swap_rates"] = np.stack([r["swap_rates"] for r in runs])
    out["acceptance_block"] = np.array([r["acceptance_block"] for r in runs])
    out["acceptance_sigma2"] = np.stack([r["acceptance_sigma2"] for r in runs])
    out["runtime_s"] = np.array([r["runtime_s"] for r in runs])
    out["temperatures"] = runs[0]["temperatures"]
    out["settings"] = {
        "L": L,
        "t_max": float(t_max),
        "iters": iters,
        "burnin": burnin,
        "thin": thin,
        "swap_every": swap_every,
        "nu": nu,
        "sigma_mode": sigma_mode,
        "chains": chains,
        "seed": seed,
        "truncated": data.truncated,
        "offset_mode": offset_mode,
        "background": data.has_bg,
        "quadratic": data.quadratic,
        "x_pivot": data.x_pivot,
        "weight_groups": data.G if data.grouped else 0,
    }
    out["priors"] = pri
    return out


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------
def x_bin_groups(x, sample, edges):
    """Weight groups that are bins of x within each sample.

    ``edges`` are the interior bin edges (B - 1 increasing values for B
    bins; the first and last bin are open-ended). Returns the group of each
    observation, ``sample * B + bin``, for ``JointData(weight_group=...)``.
    """
    edges = np.asarray(edges, float)
    if edges.ndim != 1 or np.any(np.diff(edges) <= 0) or not np.all(np.isfinite(edges)):
        raise ValueError("edges must be a finite, strictly increasing 1-D array")
    n_bins = len(edges) + 1
    return np.asarray(sample, np.intp) * n_bins + np.searchsorted(edges, x, side="right")


def line_values(beta, x, x_pivot=0.0):
    """Line values at x for the reference sample (no offsets).

    ``beta`` (..., 2) or (..., 3) with intercepts at x = 0; with a quadratic
    term the value is beta0 + beta1 x + beta2 (x - x_pivot)^2, where
    ``x_pivot`` is the fit's pivot (``result["settings"]["x_pivot"]``, the
    dataset attribute ``setting_x_pivot``). ``x`` broadcasts against the
    leading dimensions of ``beta``.
    """
    beta = np.asarray(beta, float)
    x = np.asarray(x, float)
    out = beta[..., 0] + beta[..., 1] * x
    if beta.shape[-1] == 3:
        out = out + beta[..., 2] * (x - x_pivot) ** 2
    return out


def relabel_by_prediction(result, x_ref):
    """Order components in every draw by the line value at ``x_ref`` (ascending).

    For ungated fits only: with a gate, component k is tied to gate column k
    and must not be permuted. Returns a new dict; ``alloc_prob`` is dropped
    because it was accumulated under the sampler's labels. The ordering uses
    the reference sample's lines (without offsets).
    """
    beta = result["beta"]
    x_pivot = result["settings"]["x_pivot"] if beta.shape[-1] == 3 else 0.0
    order = np.argsort(line_values(beta, x_ref, x_pivot), axis=-1)  # (C, D, K)
    out = dict(result)
    out["beta"] = np.take_along_axis(beta, order[..., None], axis=-2)
    for key in ("sigma2", "p", "delta"):
        if key in result:
            out[key] = np.take_along_axis(result[key], order[:, :, None, :], axis=-1)
    out.pop("alloc_prob", None)
    return out


def results_to_dataset(result, sample_names=None, attrs=None):
    """Posterior draws as an xarray Dataset (dims chain, draw, component, sample).

    Intercepts are at x = 0. ``d`` has one entry per non-reference sample.
    Optional variables: ``curvature`` (quadratic term: the line is intercept
    + slope x + curvature (x - x_pivot)^2 with x_pivot the attribute
    ``setting_x_pivot``; see ``line_values``); ``p_background`` and
    ``alloc_prob_background``;
    ``delta``, ``d_component`` (= d + delta, the offset of each component)
    and ``tau`` for per-component offsets.
    """
    import xarray as xr

    C, D, K, P = result["beta"].shape
    S = result["sigma2"].shape[2]
    names = list(sample_names) if sample_names is not None else [f"s{i}" for i in range(S)]
    if len(names) != S:
        raise ValueError(f"need {S} sample names, got {len(names)}")
    # Mixing proportions are per sample, or per weight group when groups were given.
    grouped = bool(result.get("settings", {}).get("weight_groups", 0))
    wdim = "weight_group" if grouped else "sample"
    coords = {
        "chain": np.arange(C),
        "draw": np.arange(D),
        "component": np.arange(K),
        "sample": names,
        "offset_sample": names[1:],
    }
    if grouped:
        coords["weight_group"] = np.arange(result["p"].shape[2])
    data_vars = {
        "intercept": (("chain", "draw", "component"), result["beta"][..., 0]),
        "slope": (("chain", "draw", "component"), result["beta"][..., 1]),
        "d": (("chain", "draw", "offset_sample"), result["d"]),
        "sigma2": (("chain", "draw", "sample", "component"), result["sigma2"]),
        "p": (("chain", "draw", wdim, "component"), result["p"]),
        "log_lik": (("chain", "draw"), result["log_lik"]),
        "swap_rates": (("chain", "pair"), result["swap_rates"]),
        "acceptance_sigma2": (("chain", "group"), result["acceptance_sigma2"]),
        "acceptance_block": (("chain",), result["acceptance_block"]),
        "temperatures": (("rung",), result["temperatures"]),
    }
    if P == 3:
        data_vars["curvature"] = (("chain", "draw", "component"), result["beta"][..., 2])
    if "p_bg" in result:
        data_vars["p_background"] = (("chain", "draw", wdim), result["p_bg"])
    if "delta" in result:
        dims = ("chain", "draw", "offset_sample", "component")
        data_vars["delta"] = (dims, result["delta"])
        data_vars["d_component"] = (dims, result["d"][..., None] + result["delta"])
        data_vars["tau"] = (("chain", "draw", "offset_sample"), result["tau"])
        data_vars["acceptance_tau"] = (("chain", "offset_sample"), result["acceptance_tau"])
    if "alloc_prob" in result:
        alloc = result["alloc_prob"]
        data_vars["alloc_prob"] = (("observation", "component"), alloc[:, :K])
        if alloc.shape[1] > K:
            data_vars["alloc_prob_background"] = (("observation",), alloc[:, K])
    ds = xr.Dataset(data_vars, coords=coords)
    for key, val in result["settings"].items():  # netCDF attrs: no None or bool
        ds.attrs[f"setting_{key}"] = (
            "none" if val is None else (int(val) if isinstance(val, bool) else val)
        )
    ds.attrs["runtime_s"] = float(np.sum(result["runtime_s"]))
    ds.attrs["prior_d0"] = float(result["priors"]["d0"][0])
    ds.attrs["prior_d_sd"] = float(result["priors"]["d_sd"][0])
    ds.attrs.update(attrs or {})
    return ds
