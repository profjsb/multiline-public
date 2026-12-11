"""EM point estimates for the joint multi-sample mixture of lines.

``fit_joint_em`` finds a mode of the model of ``multiline.joint`` (shared
lines, one offset per non-reference sample, per-sample scatter, mixing
proportions per weight group, optional background, truncation and quadratic
term). It is used to start the sampler and to compare numbers of components
(held-out likelihood, BIC); the paper's numbers come from the sampler.

The E-step is exact: responsibilities from the model's marginal mixture
(Student-t scale integrated out, truncation included), and the expected
Student-t scale E[lambda | z = k]. The M-step maximizes the complete-data
objective *without* the truncation normalization (weighted least squares for
the lines and offsets, a fixed-point step for the scatter), so with
truncation it is an approximation: the observed-data log-likelihood, which is
always evaluated exactly, need not increase at every step. The iterate with
the highest log-likelihood is returned, and a step that lowers it by more
than the tolerance ends the run as "stalled", not converged. Per-component
offsets are not fitted (delta = 0).

Errors in x are not supported: with sigma_x > 0 the variance of a line
depends on its slope, which the weighted-least-squares update of the lines
ignores, so its fixed point need not be a likelihood mode. ``fit_joint_em``
raises for data with x-errors (the sampler handles them).
"""

from __future__ import annotations

import numpy as np

from .joint import JointData, _resolve_priors, _rung_logits, _slope2, joint_marginal_loglik
from .utils import logsumexp

__all__ = ["fit_joint_em", "held_out_loglik", "joint_em_n_parameters", "quantile_start"]

_P_FLOOR = 1e-10  # keeps the log weights finite for an empty component
_MAX_HALVINGS = 30  # of an overshooting scatter step


def _e_step(data: JointData, state, nu):
    """Responsibilities (n, K [+1]), expected scale (n, K) and the log-likelihood."""
    logits, A, log_B = _rung_logits(data, state, nu, 1.0)
    norm = logsumexp(logits, axis=1)
    resp = np.exp(logits - norm[:, None])
    lam = np.ones((data.n, data.K)) if nu is None else A * np.exp(-log_B)
    return resp, lam, float(np.sum(norm))


def _log_prior(state, pri):
    """Log of the Gaussian priors of the lines and offsets, up to a constant.

    The ridge of the M-step: EM increases the log-likelihood plus this term.
    """
    dev = state["beta"] - pri["beta0"]
    lp = -0.5 * np.einsum("kp,kpq,kq->", dev, pri["V0_inv"], dev)
    lp -= 0.5 * np.sum(((state["d"] - pri["d0"]) / pri["d_sd"]) ** 2)
    return float(lp)


def _mean_var(data: JointData, state):
    """mu and V of the lines, each (n, K), for shared offsets (delta = 0).

    The same arithmetic as ``multiline.joint._mean_var_logw`` without the
    mixture weights, whose truncation normalization the M-step does not use.
    """
    off = np.concatenate([[0.0], state["d"]])[data.sample][:, None]
    mu = data.X @ state["beta"].T + off
    V = (
        state["sigma2"][data.sample]
        + data.sy2[:, None]
        + _slope2(data, state["beta"]) * data.sx2[:, None]
    )
    return mu, V


def _m_step(data: JointData, state, resp, lam, pri, sigma_mode, sigma2_floor):
    K, S, P, G = data.K, data.S, data.P, data.G
    Kp = resp.shape[1]
    # Mixing proportions per weight group.
    counts = np.zeros((G, Kp))
    np.add.at(counts, data.wgroup, resp)
    p = counts + _P_FLOOR
    p /= p.sum(axis=1, keepdims=True)

    # Lines and offsets: weighted least squares with weights r * E[lambda] / V.
    _, V = _mean_var(data, state)
    r = resp[:, :K]
    W = r * lam / V
    m = K * P + S - 1
    Pm = np.zeros((m, m))
    rhs = np.zeros(m)
    in_s = [data.sample == ss for ss in range(1, S)]
    for k in range(K):
        Xw = data.X * W[:, k, None]
        blk = slice(P * k, P * k + P)
        Pm[blk, blk] = data.X.T @ Xw + pri["V0_inv"][k]
        rhs[blk] = Xw.T @ data.y + pri["V0_inv"][k] @ pri["beta0"][k]
        for j, sel in enumerate(in_s):
            c = K * P + j
            col = Xw[sel].sum(axis=0)
            Pm[blk, c] = col
            Pm[c, blk] = col
    for j, sel in enumerate(in_s):
        c = K * P + j
        prec = 1.0 / pri["d_sd"][j] ** 2
        Pm[c, c] = W[sel].sum() + prec
        rhs[c] = (W[sel] * data.y[sel, None]).sum() + prec * pri["d0"][j]
    sol = np.linalg.solve(Pm, rhs)
    beta = sol[: K * P].reshape(K, P)
    d = sol[K * P :]

    # Scatter: one fixed-point step of sum r (lam res^2 - V) / V^2 = 0. The
    # step is exact without measurement errors. With them it can overshoot
    # (even below zero), so it is halved until the expected complete-data
    # log-likelihood of the scatter, q, does not decrease.
    new = {**state, "beta": beta, "d": d, "p": p}
    mu, V = _mean_var(data, new)
    res2 = (data.y[:, None] - mu) ** 2
    old = new["sigma2"]
    v_meas = V - old[data.sample]  # the measurement part of V, (n, K)
    num_i = r * (lam * res2 - v_meas) / V**2
    den_i = r / V**2
    num = np.zeros((S, K))
    den = np.zeros((S, K))
    np.add.at(num, data.sample, num_i)
    np.add.at(den, data.sample, den_i)
    if sigma_mode == "shared":
        num, den = np.tile(num.sum(axis=0), (S, 1)), np.tile(den.sum(axis=0), (S, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma2 = np.where(den > 0, num / den, old)
    sigma2 = np.maximum(sigma2, sigma2_floor)

    def q(s2):
        Vq = s2[data.sample] + v_meas
        qi = -0.5 * r * (np.log(Vq) + lam * res2 / Vq)
        out = np.array([qi[data.sample == ss].sum(axis=0) for ss in range(S)])
        return np.tile(out.sum(axis=0), (S, 1)) if sigma_mode == "shared" else out

    if np.any(v_meas > 0):
        q_old = q(old)
        q_min = q_old - 1e-12 * (1.0 + np.abs(q_old))  # rounding is not a decrease
        step = sigma2 - old
        for _ in range(_MAX_HALVINGS):
            worse = q(sigma2) < q_min
            if not worse.any():
                break
            step = np.where(worse, 0.5 * step, step)
            sigma2 = np.where(worse, old + step, sigma2)
        else:
            sigma2 = np.where(q(sigma2) < q_min, old, sigma2)
    new["sigma2"] = sigma2
    return new


def fit_joint_em(
    data: JointData,
    init,
    nu=5.0,
    sigma_mode="per_sample",
    priors=None,
    max_iter=500,
    tol=1e-3,
    sigma2_floor=1e-6,
):
    """EM for the joint model from one starting point.

    Parameters
    ----------
    data : JointData
        Without errors in x (``sigma_x = 0``); a ValueError otherwise.
    init : dict
        ``beta`` (K, P) with intercepts at x = 0; optionally ``d`` (S-1,),
        ``sigma2`` ((S,) K), ``p`` ((G,) K) and, with a background, ``p_bg``
        (scatters and weights positive, ``p_bg`` below 1).
    nu : float or None
        Student-t degrees of freedom (None: Gaussian).
    priors : dict, optional
        As in ``fit_joint_offset``; only the (weak) Gaussian priors of the
        lines and offsets are used, as a ridge. The objective EM increases
        is the log-likelihood plus the log of these priors.
    max_iter, tol : int, float
        At most ``max_iter`` EM updates. The run has converged when an update
        changes the best objective so far by less than ``tol``. An update
        that lowers it by ``tol`` or more (possible only with truncation,
        where the M-step is approximate) ends the run as stalled. The
        estimate returned is the iterate with the highest objective.
        "Converged" is a statement about the change of the objective only:
        the parameters may still be moving, and with truncation the M-step
        ignores the truncation normalization (the E-step and the objective
        include it), so it does not certify a stationary point of the
        truncated likelihood.
    sigma2_floor : float
        Lower bound of every scatter; starting scatters below it are raised
        to it.

    Returns
    -------
    dict
        ``beta``, ``d``, ``sigma2`` (S, K), ``p`` (G, K), ``p_bg`` (G,) with a
        background, ``log_lik`` (observed-data log-likelihood of the returned
        estimate, without the prior term), ``objective`` (``log_lik`` plus
        the log prior), ``trace`` (log-likelihood of the starting point and
        after every update), ``n_iter`` (number of updates), ``converged``,
        ``stalled`` and ``resp`` (n, K [+1]) responsibilities at the
        estimate.
    """
    if sigma_mode not in ("per_sample", "shared"):
        raise ValueError(f"sigma_mode must be 'per_sample' or 'shared', got {sigma_mode!r}")
    if np.any(data.sx2 > 0):
        raise ValueError("fit_joint_em does not support errors in x (sigma_x must be 0)")
    nu = None if nu is None or nu <= 0 else float(nu)
    pri = _resolve_priors(data, priors)
    K, S, P, G = data.K, data.S, data.P, data.G
    beta = np.array(init["beta"], float)
    if P == 3 and beta.shape == (K, 2):
        beta = np.column_stack([beta, np.zeros(K)])
    if beta.shape != (K, P):
        raise ValueError(f"init beta must have shape ({K}, {P}), got {beta.shape}")
    p = np.broadcast_to(np.asarray(init.get("p", np.ones(K) / K), float), (G, K)).copy()
    if not np.all(np.isfinite(p) & (p > 0)):
        raise ValueError("init p must be finite and positive")
    p /= p.sum(axis=1, keepdims=True)
    if data.has_bg:
        p_bg = np.broadcast_to(np.asarray(init.get("p_bg", 0.05), float), (G,))
        if not np.all(np.isfinite(p_bg) & (p_bg > 0) & (p_bg < 1)):
            raise ValueError("init p_bg must be strictly between 0 and 1")
        p = np.column_stack([p * (1 - p_bg[:, None]), p_bg])
    sigma2 = np.broadcast_to(np.asarray(init.get("sigma2", np.full(K, 0.01)), float), (S, K)).copy()
    if not np.all(np.isfinite(sigma2) & (sigma2 > 0)):
        raise ValueError("init sigma2 must be finite and positive")
    # Every later scatter lies between the previous one and a proposal that
    # respects the floor, so the start must respect it too.
    sigma2 = np.maximum(sigma2, sigma2_floor)
    if sigma_mode == "shared":
        sigma2[:] = sigma2.mean(axis=0)
    state = {
        "beta": beta,
        "d": np.broadcast_to(np.asarray(init.get("d", 0.0), float), (S - 1,)).copy(),
        "sigma2": sigma2,
        "p": p,
    }
    resp, lam, ll = _e_step(data, state, nu)
    if not np.isfinite(ll):
        raise FloatingPointError("the log-likelihood of the starting point is not finite")
    # The update, the stopping rule and the choice of the returned iterate
    # all use the same objective: the log-likelihood plus the log prior.
    obj = ll + _log_prior(state, pri)
    best, best_obj, best_ll, trace = (state, resp), obj, ll, [ll]
    converged = stalled = False
    for _ in range(max_iter):
        state = _m_step(data, state, resp, lam, pri, sigma_mode, sigma2_floor)
        resp, lam, ll = _e_step(data, state, nu)
        trace.append(ll)
        obj = ll + _log_prior(state, pri)
        if not np.isfinite(obj):
            stalled = True
            break
        change = obj - best_obj
        if change > 0:
            best, best_obj, best_ll = (state, resp), obj, ll
        if abs(change) < tol:
            converged = True
            break
        if change < 0:  # the approximate M-step went past the maximum
            stalled = True
            break
    state, resp = best
    out = {
        "beta": state["beta"],
        "d": state["d"],
        "sigma2": state["sigma2"],
        "p": state["p"][:, :K],
        "log_lik": best_ll,
        "objective": best_obj,
        "trace": np.array(trace),
        "n_iter": len(trace) - 1,
        "converged": converged,
        "stalled": stalled,
        "resp": resp,
    }
    if data.has_bg:
        out["p_bg"] = state["p"][:, K]
    return out


def joint_em_n_parameters(data: JointData, sigma_mode="per_sample"):
    """Number of free parameters of the model ``fit_joint_em`` fits (for BIC).

    Mixing proportions are counted for the weight groups that hold
    observations: the weights of an empty group do not enter the likelihood.
    """
    K, S, P = data.K, data.S, data.P
    n_sigma = K if sigma_mode == "shared" else S * K
    n_weights = len(np.unique(data.wgroup)) * (K + int(data.has_bg) - 1)
    return K * P + (S - 1) + n_sigma + n_weights


def quantile_start(data: JointData, slope, rng=None, jitter=0.0):
    """A starting point: parallel lines through quantiles of y - slope * x.

    The K intercepts are the (k + 1/2) / K quantiles of the reference
    sample's y - slope * x (moved by up to ``jitter`` of the spacing in
    quantile when ``rng`` is given); the offsets start at the difference of
    the samples' medians of y - slope * x; the scatter at the squared
    quarter-spacing of the intercepts.
    """
    K, S = data.K, data.S
    u = data.y - slope * data.x
    ref = u[data.sample == 0]
    q = (np.arange(K) + 0.5) / K
    if rng is not None and jitter > 0:
        q = np.clip(q + jitter * rng.uniform(-0.5, 0.5, K) / K, 0.001, 0.999)
    a = np.sort(np.quantile(ref, q))
    spacing = np.median(np.diff(a)) if K > 1 else np.std(ref)
    d = np.array([np.median(u[data.sample == ss]) - np.median(ref) for ss in range(1, S)])
    return {
        "beta": np.column_stack([a, np.full(K, float(slope))]),
        "d": d,
        "sigma2": np.full(K, max((spacing / 4) ** 2, 1e-4)),
    }


def held_out_loglik(data_test: JointData, fit, nu=5.0):
    """Observed-data log-likelihood of ``data_test`` at an EM estimate."""
    state = {key: fit[key] for key in ("beta", "d", "sigma2", "p") if key in fit}
    if "p_bg" in fit:
        state["p_bg"] = fit["p_bg"]
    return joint_marginal_loglik(data_test, state, None if nu is None or nu <= 0 else float(nu))
