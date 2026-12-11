"""Parallel-tempering Gibbs/Metropolis sampler for mixtures of linear regressions.

Model
-----
For observation i in component k (z_i = k),

    y_i ~ N(x_i beta_k, V_ik / lambda_i),   V_ik = sigma2_k + sigma_y,i^2 + beta_k1^2 sigma_x,i^2

where sigma_x, sigma_y are known measurement errors (the x-errors are
marginalized, so they inflate the variance by beta_k1^2 sigma_x^2; see
``loglik_components_marginal_errors``). With ``nu`` set, lambda_i ~
Gamma(nu/2, nu/2), which makes the marginal likelihood Student-t with nu
degrees of freedom; with ``nu=None`` lambda_i = 1 (Gaussian).

Priors: p ~ Dirichlet(alpha0); beta_k ~ N(beta0, V0); sigma_k ~ half-Cauchy(0, A)
(the default; nearly flat below A, heavy-tailed above) or, if ``a0``/``b0``
are given, sigma2_k ~ InvGamma(a0, b0). ``default_priors`` gives weakly
informative, scale-aware defaults.

Exact parallel tempering
------------------------
Rung l targets

    pi_l(theta, Z, lambda) ∝ [p(y, Z, lambda | theta)]^(1/t_l) pi(theta),

i.e. the *complete-data* likelihood (including log p_{z_i} and the
Gamma density of lambda_i) is raised to 1/t_l, and the prior is not. Every
update below leaves pi_l invariant:

* (z_i, lambda_i) are drawn jointly: z_i from its tempered conditional with
  lambda_i integrated out analytically (``tempered_allocation_logits``), then
  lambda_i | z_i from its Gamma conditional.
* p | Z ~ Dirichlet(alpha0 + N_k / t).
* beta_k: Gaussian proposal from the tempered weighted-regression conditional
  at the current slope, with a Metropolis-Hastings correction (the proposal
  is exact Gibbs when there are no x-errors).
* sigma2_k: random-walk Metropolis on log sigma2 (step size adapted during
  burn-in only); an exact inverse-gamma draw instead when the prior is
  inverse-gamma and there are no measurement errors.

Swaps. Each sweep starts by redrawing (Z, lambda) given theta alone, so
between sweeps the Markov state of a rung is theta, and its stationary
distribution is the theta-marginal of pi_l:

    pi_l(theta) ∝ pi(theta) prod_i sum_k ∫ [p_k N(y_i | mu_ik, V_ik/lambda) Ga(lambda)]^(1/t_l) dlambda,

computed exactly by ``tempered_marginal_loglik``. Adjacent rungs swap theta
with the Metropolis ratio of these marginals (the untempered prior cancels).
This is exact and, because Z and lambda are summed/integrated out, accepts
far more often than swapping on the complete-data likelihood. Stored cold
samples are taken after the sweep and before the swaps, so each stored Z
was drawn at t = 1.
"""

import logging
import time
import warnings

import numpy as np
from scipy.special import gammaln

from .utils import TemperatureLadder, logsumexp

logger = logging.getLogger(__name__)


def _log_weights(p):
    """log p_k, with log 0 = -inf (a zero weight excludes its component).

    The same weights enter the allocation, swap and complete-data densities, so
    every conditional sees one likelihood (no floors).
    """
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(p, float))


def _as_rng(rng):
    """Return a numpy Generator from a Generator, a seed, or None."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


# ---------------------------------------------------------------------------
# Likelihood pieces
# ---------------------------------------------------------------------------
def sample_x_true(x_obs, y_obs, beta, sigma2, sigma_x, sigma_y, Z, rng=None):
    """Sample latent true x values given data, parameters and assignments.

    For observation i in component j, x_true[i] has the Gaussian full
    conditional of the linear-Gaussian measurement-error model.
    """
    rng = _as_rng(rng)
    j = np.argmax(Z, axis=1)
    b0, b1 = beta[j, 0], beta[j, 1]
    sx2, v = sigma_x**2, sigma2[j] + sigma_y**2
    post_var = 1.0 / (1.0 / sx2 + b1**2 / v)
    post_mean = post_var * (x_obs / sx2 + b1 * (y_obs - b0) / v)
    return rng.normal(post_mean, np.sqrt(post_var))


def loglik_components_with_errors(y_obs, x_true, beta, sigma2, p, sigma_y, nu=None):
    """log p(y_obs | x_true, z=k) + log p_k, shape (n, K), with y-errors only."""
    n = len(y_obs)
    nu = nu if nu is not None and nu > 0 else None  # nu <= 0 means Gaussian
    return loglik_components_marginal_errors(
        y_obs, x_true, beta, sigma2, p, np.zeros(n), sigma_y, nu=nu
    )


def total_variance(x_obs_or_X, beta, sigma2, sigma_x, sigma_y):
    """V_ik = sigma2_k + sigma_y,i^2 + beta_k1^2 sigma_x,i^2, shape (n, K)."""
    b1 = beta[None, :, 1] if beta.shape[1] > 1 else 0.0
    return sigma2[None, :] + sigma_y[:, None] ** 2 + (b1**2) * (sigma_x[:, None] ** 2)


def loglik_components_marginal_errors(y_obs, x_obs, beta, sigma2, p, sigma_x, sigma_y, nu=None):
    """log p(y_i | z_i=k) + log p_k with x- and y-errors marginalized, (n, K).

    V_k = sigma2_k + sigma_y^2 + beta1_k^2 sigma_x^2 is the Gaussian variance of
    y | z=k at lambda = 1; with ``nu`` the density is Student-t with squared
    scale V_k (variance V_k nu / (nu - 2) for nu > 2).
    """
    n = len(y_obs)
    X = np.column_stack([np.ones(n), x_obs])
    return _loglik_components(y_obs, X, beta, sigma2, p, sigma_x, sigma_y, nu)


def loglik_components(y, X, beta, sigma2, p, nu=None):
    """log p(y_i | z_i=k) + log p_k for a general design matrix, (n, K)."""
    n = len(y)
    z = np.zeros(n)
    return _loglik_components(y, X, beta, sigma2, p, z, z, nu)


def _loglik_components(y, X, beta, sigma2, p, sigma_x, sigma_y, nu):
    mu = X @ beta.T
    V = total_variance(X, beta, sigma2, sigma_x, sigma_y)
    r2 = (y[:, None] - mu) ** 2
    logp = _log_weights(p)[None, :]
    if nu is None:
        return logp - 0.5 * np.log(2 * np.pi * V) - 0.5 * r2 / V
    log_nu_v = np.log(nu) + np.log(V)  # nu * V can underflow
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * (np.log(np.pi) + log_nu_v)
    with np.errstate(divide="ignore"):  # log1p(r2 / (nu V)) without overflow
        log_q = np.logaddexp(0.0, np.log(r2) - log_nu_v)
    return logp + c - ((nu + 1) / 2) * log_q


def tempered_allocation_logits(r2, V, logp, nu, temperature):
    """Tempered allocation logits with lambda integrated out.

    Returns ``(logits, A, log_B)``: ``logits[i, k]`` is log of
    integral [p_k N(y_i | mu_ik, V_ik/lambda) Ga(lambda | nu/2, nu/2)]^(1/t) dlambda
    (up to a constant shared by all k), and lambda_i | z_i=k ~ Gamma(A, rate=B[i, k])
    with B returned as its logarithm (r2 / V can overflow for tiny V).
    For ``nu=None`` (Gaussian, lambda = 1) A and log_B are None.
    """
    t = float(temperature)
    if nu is None:
        logits = (logp - 0.5 * np.log(2 * np.pi * V) - 0.5 * r2 / V) / t
        return logits, None, None
    log_c = -0.5 * np.log(2 * np.pi * V) + (nu / 2) * np.log(nu / 2) - gammaln(nu / 2)
    A = (nu - 1) / (2 * t) + 1.0
    with np.errstate(divide="ignore"):  # r2 = 0 -> log r2 = -inf is fine
        log_B = np.logaddexp(np.log(nu), np.log(r2) - np.log(V)) - np.log(2 * t)
    logits = (logp + log_c) / t + gammaln(A) - A * log_B
    return logits, A, log_B


def complete_data_loglik(y, X, state, sigma_x, sigma_y, nu=None):
    """log p(y, Z, lambda | theta): the quantity tempered at each rung.

    Sum over observations of log p_{z_i} + log N(y_i | mu, V/lambda_i)
    (+ log Gamma(lambda_i | nu/2, nu/2) for Student-t).
    """
    k = np.argmax(state["Z"], axis=1)
    beta, sigma2, p = state["beta"], state["sigma2"], state["p"]
    mu = np.sum(X * beta[k], axis=1)
    b1 = beta[k, 1] if beta.shape[1] > 1 else 0.0
    V = sigma2[k] + sigma_y**2 + (b1**2) * sigma_x**2
    lam = state.get("lambda_i")
    if nu is None or lam is None:
        lam = np.ones(len(y))
    ll = _log_weights(p[k]) - 0.5 * np.log(2 * np.pi * V / lam) - 0.5 * lam * (y - mu) ** 2 / V
    if nu is not None:
        ll = ll + (
            (nu / 2) * np.log(nu / 2) - gammaln(nu / 2) + (nu / 2 - 1) * np.log(lam) - nu * lam / 2
        )
    return float(np.sum(ll))


def tempered_marginal_loglik(y, X, sigma_x, sigma_y, state, nu, temperature):
    """log of the theta-marginal of rung ``temperature``'s target, minus log prior.

    Sum over i of log sum_k ∫ [p_k N(y_i | mu_ik, V_ik/lambda) Ga(lambda)]^(1/t) dlambda.
    At t = 1 this is the observed-data log-likelihood log p(y | theta).
    """
    mu = X @ state["beta"].T
    V = total_variance(X, state["beta"], state["sigma2"], sigma_x, sigma_y)
    r2 = (y[:, None] - mu) ** 2
    logits, _, _ = tempered_allocation_logits(
        r2, V, _log_weights(state["p"])[None, :], nu, temperature
    )
    return float(np.sum(logsumexp(logits, axis=1)))


def swap_log_ratio(y, X, sigma_x, sigma_y, state_a, state_b, t_a, t_b, nu):
    """Log acceptance ratio for exchanging the states of rungs t_a and t_b.

    log [M_a(theta_b) M_b(theta_a) / (M_a(theta_a) M_b(theta_b))], with M_t the
    theta-marginal of rung t's target (``tempered_marginal_loglik``); the
    untempered prior cancels.
    """

    def m(state, t):
        return tempered_marginal_loglik(y, X, sigma_x, sigma_y, state, nu, t)

    return m(state_b, t_a) + m(state_a, t_b) - m(state_a, t_a) - m(state_b, t_b)


def sample_allocations(log_comp, temperature=1.0, rng=None):
    """Draw one-hot allocations from softmax(log_comp / temperature), vectorized."""
    rng = _as_rng(rng)
    logits = log_comp / temperature
    norm = logsumexp(logits, axis=1)
    if not np.all(np.isfinite(norm)):
        bad = np.flatnonzero(~np.isfinite(norm))[:5]
        raise FloatingPointError(f"no component has positive allocation mass for rows {bad}")
    resp = np.exp(logits - norm[:, None])
    cum = np.cumsum(resp, axis=1)
    u = rng.random(len(resp))[:, None] * cum[:, -1:]
    # First component whose cumulative probability exceeds u (skips leading
    # zero-probability components even when u == 0).
    k = np.minimum((cum <= u).sum(axis=1), resp.shape[1] - 1)
    out = np.zeros(resp.shape, dtype=int)
    out[np.arange(len(k)), k] = 1
    return out


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------
def default_priors(y, X, K):
    """Weakly informative, scale-aware priors.

    * alpha0 = 1 (uniform Dirichlet).
    * beta_k ~ N(beta_ols, 100 * var(y) * (X'X / n)^-1): centred on the pooled
      least-squares fit with prior s.d. about 10x the data scale per unit of
      each covariate.
    * sigma_k ~ half-Cauchy(0, 0.1 sd(y)). The scale is set by the spread of
      *all* y, which includes the separation between lines, so the prior must
      be nearly flat below it: an inverse-gamma prior tied to var(y) (the old
      default, InvGamma(1, 0.01 var(y))) put its mode at sigma ~ 0.07 sd(y)
      and biased small intrinsic scatters upward.
      Because the half-Cauchy density is positive at sigma = 0, the posterior
      can be improper when a line fits some observations exactly and their
      total variance vanishes with sigma (sigma_y = 0; a sigma_x term vanishes
      too if the exact fit is horizontal), e.g. three collinear points or
      tied y values. For continuous data with sigma_y > 0 this cannot happen.
      ``parallel_tempering*`` warns when responses with sigma_y = 0 are tied
      (typical of rounded data); pass a0, b0 for an inverse-gamma prior then.
    """
    X = np.asarray(X, dtype=np.float64)  # integer/float32 designs: avoid overflow/precision loss
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    vy = float(np.var(y)) if n > 1 else 1.0
    vy = vy if vy > 0 else 1.0
    beta_ols = np.linalg.lstsq(X, y, rcond=None)[0] if n >= d else np.zeros(d)
    xtx = X.T @ X / max(n, 1)
    # Floor eigenvalues in column-scaled coordinates, so redundant columns of
    # any magnitude keep the precision positive definite while columns in very
    # different units (intercept vs x ~ 1e8) are not over-regularized.
    s = np.sqrt(np.diag(xtx))
    s = np.where(s > 0, s, 1.0)
    C = xtx / np.outer(s, s)
    w, U = np.linalg.eigh((C + C.T) / 2)
    w = np.maximum(w, 1e-8 * max(float(w.max()), 1.0))
    V0_inv = np.outer(s, s) * ((U * w) @ U.T) / (100.0 * vy)
    return {
        "alpha0": np.ones(K),
        "beta0": np.tile(beta_ols, (K, 1)),
        "V0_inv": np.tile(V0_inv, (K, 1, 1)),
        "sigma_scale": 0.1 * np.sqrt(vy),
    }


def _resolve_priors(y, X, K, priors):
    out = default_priors(y, X, K)
    priors = dict(priors or {})
    if "a0" in priors or "b0" in priors:  # inverse-gamma prior on sigma2
        if not ("a0" in priors and "b0" in priors):
            raise ValueError("an inverse-gamma sigma2 prior needs both a0 and b0")
        out.pop("sigma_scale")
    for key, val in priors.items():
        out[key] = val
    if "sigma_scale" in out and not out["sigma_scale"] > 0:
        raise ValueError("sigma_scale must be > 0")
    if "a0" in out and not (out["a0"] > 0 and out["b0"] > 0):
        raise ValueError("a0 and b0 must be > 0")
    out["alpha0"] = np.broadcast_to(np.asarray(out["alpha0"], float), (K,)).copy()
    d = X.shape[1]
    beta0 = np.asarray(out["beta0"], float)
    out["beta0"] = np.broadcast_to(beta0, (K, d)).copy()
    V0_inv = np.asarray(out["V0_inv"], float)
    out["V0_inv"] = np.broadcast_to(V0_inv, (K, d, d)).copy()
    return out


# ---------------------------------------------------------------------------
# One sweep
# ---------------------------------------------------------------------------
def log_prior_sigma2(s2, pri):
    """Log prior density of sigma2 (up to a constant), elementwise."""
    s2 = np.asarray(s2, float)
    if "a0" in pri:  # InvGamma(a0, b0)
        return -(pri["a0"] + 1) * np.log(s2) - pri["b0"] / s2
    # sigma ~ half-Cauchy(0, A)  =>  p(sigma2) ∝ sigma2^(-1/2) / (1 + sigma2 / A^2)
    log_s2 = np.log(s2)
    return -0.5 * log_s2 - np.logaddexp(0.0, log_s2 - 2 * np.log(pri["sigma_scale"]))


def _inv_gamma(shape, scale, rng, size=None):
    """scale / Gamma(shape, 1), computed in log space.

    For small shapes a Gamma draw can underflow to 0, so use
    Gamma(a) = Gamma(a + 1) * U^(1/a). Raises FloatingPointError when the
    variance is not representable (shape far too small for float64).
    """
    log_g = np.log(rng.gamma(shape + 1.0, size=size)) + np.log1p(-rng.random(size)) / shape
    with np.errstate(over="ignore"):
        out = np.exp(np.log(scale) - log_g)
    if not np.all(np.isfinite(out) & (out > 0)):
        raise FloatingPointError(
            f"inverse-gamma draw not representable (shape={shape}, scale={scale}); use a larger a0"
        )
    return out


def sample_prior_sigma2(pri, rng, size=None):
    """Draw sigma2 from its prior."""
    if "a0" in pri:
        return _inv_gamma(pri["a0"], pri["b0"], rng, size)
    with np.errstate(over="ignore"):
        out = (pri["sigma_scale"] * np.abs(rng.standard_cauchy(size=size))) ** 2
    if not np.all(np.isfinite(out) & (out > 0)):
        raise FloatingPointError(
            f"half-Cauchy sigma2 draw not representable (sigma_scale={pri['sigma_scale']})"
        )
    return out


def _component_loglik(Xk, yk, lamk, sxk2, syk2, beta_k, s2_k, t):
    """Tempered complete-data log-likelihood of component k's rows (up to const)."""
    b1 = beta_k[1] if beta_k.shape[0] > 1 else 0.0
    V = s2_k + syk2 + b1**2 * sxk2
    r = yk - Xk @ beta_k
    return -0.5 * np.sum(np.log(V) + lamk * r**2 / V) / t


def _beta_proposal(Xk, yk, lamk, sxk2, syk2, b1, s2_k, t, b0, V0i):
    """Gaussian tempered conditional of beta with variances fixed at slope b1.

    Returns the mean and a lower-triangular C with precision P = C C^T. C comes
    from a QR factorization of the stacked weighted design and prior square
    root, so the prior still regularizes when the data Gram matrix is huge or
    rank deficient (forming X'WX + V0^-1 explicitly can round the prior away).
    """
    V = s2_k + syk2 + b1**2 * sxk2
    sw = np.sqrt(lamk) / np.sqrt(V) / np.sqrt(t)  # roots first: no over/underflow
    L0 = np.linalg.cholesky(V0i)  # V0^-1 = L0 L0^T
    A = np.vstack([sw[:, None] * Xk, L0.T])
    rhs = np.concatenate([sw * yk, L0.T @ b0])
    Q, R = np.linalg.qr(A, mode="reduced")
    sign = np.where(np.diag(R) < 0, -1.0, 1.0)
    R = sign[:, None] * R  # positive diagonal; P = R^T R
    # Q^T rhs straight from the factorization: forming A^T rhs instead can
    # round the prior's share of the right-hand side away.
    mean = np.linalg.solve(R, sign * (Q.T @ rhs))
    return mean, R.T


def _mvn_logpdf_prec_chol(x, mean, C):
    """log N(x | mean, P^-1) with P = C C^T (up to the 2*pi constant)."""
    z = C.T @ (x - mean)
    return np.sum(np.log(np.diag(C))) - 0.5 * z @ z


def _update_component(k, Xk, yk, lamk, sxk2, syk2, state, t, pri, rng, adapt, stats):
    """Update (beta_k, sigma2_k); add MH (tried, accepted) counts to ``stats``."""
    beta = state["beta"]
    sigma2 = state["sigma2"]
    b0, V0i = pri["beta0"][k], pri["V0_inv"][k]
    has_x_err = bool(np.any(sxk2 > 0))
    has_y_err = bool(np.any(syk2 > 0))

    # --- beta_k ---
    slope = beta[k, 1] if beta.shape[1] > 1 else 0.0
    mean, C = _beta_proposal(Xk, yk, lamk, sxk2, syk2, slope, sigma2[k], t, b0, V0i)
    prop = mean + np.linalg.solve(C.T, rng.standard_normal(len(mean)))
    if not has_x_err:
        beta[k] = prop  # exact Gibbs draw
    else:
        cur = beta[k].copy()
        mean_r, C_r = _beta_proposal(Xk, yk, lamk, sxk2, syk2, prop[1], sigma2[k], t, b0, V0i)
        # Only terms that depend on beta (the sigma2 prior cancels exactly).
        d_prop, d_cur = prop - b0, cur - b0
        log_a = (
            _component_loglik(Xk, yk, lamk, sxk2, syk2, prop, sigma2[k], t)
            - _component_loglik(Xk, yk, lamk, sxk2, syk2, cur, sigma2[k], t)
            - 0.5 * d_prop @ V0i @ d_prop
            + 0.5 * d_cur @ V0i @ d_cur
            + _mvn_logpdf_prec_chol(cur, mean_r, C_r)
            - _mvn_logpdf_prec_chol(prop, mean, C)
        )
        accepted = np.log(rng.random()) < log_a
        if accepted:
            beta[k] = prop
        stats["beta"][k] += (1, int(accepted))

    # --- sigma2_k ---
    if "a0" in pri and not (has_x_err or has_y_err):  # conjugate: exact draw
        r = yk - Xk @ beta[k]
        shape = pri["a0"] + len(yk) / (2 * t)
        rate = pri["b0"] + np.sum(lamk * r**2) / (2 * t)
        sigma2[k] = _inv_gamma(shape, rate, rng)
    else:
        step = state["_step_s2"][k]
        cur = sigma2[k]
        new = cur * np.exp(step * rng.standard_normal())
        log_a = (
            _component_loglik(Xk, yk, lamk, sxk2, syk2, beta[k], new, t)
            - _component_loglik(Xk, yk, lamk, sxk2, syk2, beta[k], cur, t)
            + log_prior_sigma2(new, pri)
            - log_prior_sigma2(cur, pri)
            + np.log(new)
            - np.log(cur)  # Jacobian of the log transform
        )
        accepted = np.log(rng.random()) < log_a
        if accepted:
            sigma2[k] = new
        stats["sigma2"][k] += (1, int(accepted))
        if adapt:  # Robbins-Monro toward 44% acceptance (burn-in only)
            state["_step_s2"][k] = step * np.exp(0.05 * (float(accepted) - 0.44))


def _new_stats(K):
    return {"beta": np.zeros((K, 2), int), "sigma2": np.zeros((K, 2), int)}


def _sweep(y, X, sigma_x, sigma_y, state, t, pri, nu, rng, adapt, stats=None):
    """One full sweep at temperature t; MH counts are added to ``stats``."""
    n, d = X.shape
    K = state["beta"].shape[0]
    mu = X @ state["beta"].T
    V = total_variance(X, state["beta"], state["sigma2"], sigma_x, sigma_y)
    r2 = (y[:, None] - mu) ** 2
    logits, A, log_B = tempered_allocation_logits(r2, V, _log_weights(state["p"])[None, :], nu, t)
    Z = sample_allocations(logits, temperature=1.0, rng=rng)
    k_of = np.argmax(Z, axis=1)
    lam = np.ones(n) if nu is None else rng.gamma(A, np.exp(-log_B[np.arange(n), k_of]))
    if not np.all(np.isfinite(lam) & (lam > 0)):
        raise FloatingPointError(
            "Student-t scale lambda not representable (a variance is near the float64 "
            "limit); rescale the data or bound the variances away from zero"
        )
    Nk = Z.sum(axis=0)
    state["p"] = rng.dirichlet(pri["alpha0"] + Nk / t)
    sx2, sy2 = sigma_x**2, sigma_y**2
    stats = _new_stats(K) if stats is None else stats
    for k in range(K):
        idx = k_of == k
        if not idx.any():
            # Empty component: its conditional is the prior.
            Cov = np.linalg.inv(pri["V0_inv"][k])
            state["beta"][k] = rng.multivariate_normal(pri["beta0"][k], Cov)
            state["sigma2"][k] = sample_prior_sigma2(pri, rng)
            continue
        _update_component(
            k, X[idx], y[idx], lam[idx], sx2[idx], sy2[idx], state, t, pri, rng, adapt, stats
        )
    state["Z"] = Z
    state["lambda_i"] = lam
    return state


def _new_state(K, d, n, rng, init=None):
    init = init or {}
    beta = np.array(init["beta"], float) if "beta" in init else rng.normal(scale=0.1, size=(K, d))
    sigma2 = np.array(init["sigma2"], float) if "sigma2" in init else np.ones(K)
    p = np.array(init["p"], float) if "p" in init else np.ones(K) / K
    for name, arr, shape in (("beta", beta, (K, d)), ("sigma2", sigma2, (K,)), ("p", p, (K,))):
        if arr.shape != shape:
            raise ValueError(f"initial {name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(sigma2) & (sigma2 > 0)):
        raise ValueError(f"initial sigma2 must be finite and > 0, got {sigma2}")
    if not (np.all(np.isfinite(p) & (p >= 0)) and p.max() > 0):
        raise ValueError(f"initial p must be finite, >= 0 and not all zero, got {p}")
    p = p / p.max()  # scale first so the sum cannot overflow
    p = p / p.sum()
    if "Z" in init:
        Z = np.array(init["Z"], int)
        if Z.shape != (n, K):
            raise ValueError(f"initial Z must have shape {(n, K)}, got {Z.shape}")
    else:
        Z = np.eye(K, dtype=int)[rng.integers(0, K, size=n)]
    return {
        "beta": beta.copy(),
        "sigma2": sigma2.copy(),
        "p": p.copy(),
        "Z": Z.copy(),
        "lambda_i": np.ones(n),
        "_step_s2": np.full(K, 0.3),
    }


def gibbs_sweep(y, X, state, temperature=1.0, priors=None, nu=None, rng=None):
    """One sweep for a general design matrix X (no measurement errors).

    Leaves the tempered target [p(y, Z, lambda | theta)]^(1/temperature) pi(theta)
    invariant. ``state`` needs keys beta (K, d), sigma2 (K,), p (K,), Z (n, K).
    """
    rng = _as_rng(rng)
    n, d = X.shape
    K = state["beta"].shape[0]
    full = _new_state(K, d, n, rng, state)
    full.update({k: v for k, v in state.items() if k.startswith("_") or k == "lambda_i"})
    pri = _resolve_priors(y, X, K, priors)
    z = np.zeros(n)
    out = _sweep(y, X, z, z, full, temperature, pri, nu, rng, adapt=False)
    state.update(out)
    return state


def gibbs_sweep_with_errors(
    y_obs, x_obs, sigma_x, sigma_y, state, temperature=1.0, priors=None, nu=None, rng=None
):
    """One sweep with known x/y measurement errors (x-errors marginalized)."""
    rng = _as_rng(rng)
    n = len(y_obs)
    X = np.column_stack([np.ones(n), x_obs])
    K = state["beta"].shape[0]
    full = _new_state(K, 2, n, rng, state)
    full.update({k: v for k, v in state.items() if k.startswith("_") or k == "lambda_i"})
    pri = _resolve_priors(y_obs, X, K, priors)
    out = _sweep(y_obs, X, sigma_x, sigma_y, full, temperature, pri, nu, rng, adapt=False)
    state.update(out)
    return state


# ---------------------------------------------------------------------------
# Parallel tempering driver
# ---------------------------------------------------------------------------
def _run_pt(
    y,
    X,
    sigma_x,
    sigma_y,
    K,
    L,
    iters,
    swap_every,
    priors,
    nu,
    seed,
    t_max,
    init_params,
    burnin,
    thin,
):
    rng = _as_rng(seed)
    n, d = X.shape
    ladder = TemperatureLadder(L=L, t_max=t_max)
    pri = _resolve_priors(y, X, K, priors)
    if "sigma_scale" in pri:
        exact = y[np.broadcast_to(sigma_y, y.shape) == 0]
        if exact.size != np.unique(exact).size:
            warnings.warn(
                "tied y values with sigma_y = 0: the half-Cauchy sigma prior can give an "
                "improper posterior for exactly fitted points; consider priors a0, b0",
                stacklevel=3,
            )
    burnin = iters // 2 if burnin is None else int(burnin)
    if isinstance(thin, bool) or int(thin) != thin or thin < 1:
        raise ValueError(f"thin must be a positive integer, got {thin}")
    thin = int(thin)
    if not 0 <= burnin < iters:
        raise ValueError(f"burnin must be in [0, iters); got {burnin} for iters={iters}")
    chains = [_new_state(K, d, n, rng, init_params) for _ in range(L)]
    swaps = np.zeros(max(L - 1, 0), int)
    attempts = np.zeros(max(L - 1, 0), int)
    samples, log_lik = [], []
    rung_stats = [_new_stats(K) for _ in range(L)]  # post-burn-in MH counts per rung
    t0 = time.perf_counter()

    for it in range(iters):
        adapt = it < burnin
        for l in range(L):
            stats = None if adapt else rung_stats[l]
            chains[l] = _sweep(
                y, X, sigma_x, sigma_y, chains[l], ladder.t[l], pri, nu, rng, adapt, stats
            )
        # Store before swapping, so the stored Z was drawn at t = 1.
        if it >= burnin and (it - burnin) % thin == 0:
            c = chains[0]
            samples.append(
                {
                    "beta": c["beta"].copy(),
                    "sigma2": c["sigma2"].copy(),
                    "p": c["p"].copy(),
                    "Z": c["Z"].copy(),
                }
            )
            log_lik.append(tempered_marginal_loglik(y, X, sigma_x, sigma_y, c, nu, 1.0))
        if L > 1 and (it + 1) % swap_every == 0:
            for l in range(L - 1):
                a, b = chains[l], chains[l + 1]
                log_r = swap_log_ratio(
                    y, X, sigma_x, sigma_y, a, b, ladder.t[l], ladder.t[l + 1], nu
                )
                attempts[l] += 1
                if np.log(rng.random()) < log_r:
                    chains[l], chains[l + 1] = b, a
                    swaps[l] += 1

    cold = rung_stats[0]

    def rate(counts):  # NaN where the update was exact Gibbs (never tried)
        tried, acc = counts[:, 0], counts[:, 1]
        return np.where(tried > 0, acc / np.maximum(tried, 1), np.nan)

    return {
        "samples": samples,
        "log_lik": np.array(log_lik),
        # NaN for a rung pair that was never attempted (e.g. swap_every > iters).
        "swap_rates": np.where(attempts > 0, swaps / np.maximum(attempts, 1), np.nan),
        "swap_attempts": attempts,
        "temperatures": ladder.t.copy(),
        "nu": nu,
        "burnin": burnin,
        "thin": thin,
        "iters": iters,
        "runtime_s": time.perf_counter() - t0,
        "acceptance_sigma2": rate(cold["sigma2"]),  # cold rung, post-burn-in
        "acceptance_beta": rate(cold["beta"]),
        "priors": pri,
    }


def parallel_tempering(
    y,
    X,
    K=2,
    L=6,
    iters=2000,
    swap_every=10,
    priors=None,
    nu=None,
    seed=0,
    t_max=10.0,
    init_params=None,
    burnin=None,
    thin=1,
):
    """Exact parallel tempering for a mixture of linear regressions.

    Parameters
    ----------
    y : (n,) array
    X : (n, d) array
        Design matrix (include a column of ones for an intercept).
    K : int
        Number of mixture components.
    L : int
        Number of temperature rungs (1 = no tempering).
    iters : int
        Total iterations.
    swap_every : int
        Attempt adjacent swaps every this many iterations.
    priors : dict, optional
        Overrides for ``default_priors`` (alpha0, beta0, V0_inv, sigma_scale; or
        a0 and b0 for an inverse-gamma sigma2 prior).
    nu : float, optional
        Student-t degrees of freedom; None for Gaussian errors.
    seed : int or numpy.random.Generator
        All randomness comes from this generator.
    t_max : float
        Hottest temperature (geometric ladder).
    init_params : dict, optional
        Initial beta, sigma2, p, Z for every rung.
    burnin : int, optional
        Iterations discarded before storing (default ``iters // 2``).
    thin : int
        Store every ``thin``-th post-burn-in iteration.

    Returns
    -------
    dict
        ``samples`` (cold-chain states), ``log_lik`` (observed-data
        log-likelihood log p(y | theta) of each stored state), ``swap_rates`` (accepted / attempted per
        adjacent pair), ``swap_attempts``, ``temperatures``, ``runtime_s``,
        acceptance rates and the resolved ``priors``.
    """
    n = len(y)
    z = np.zeros(n)
    return _run_pt(
        y, X, z, z, K, L, iters, swap_every, priors, nu, seed, t_max, init_params, burnin, thin
    )


def parallel_tempering_with_errors(
    y_obs,
    x_obs,
    sigma_x,
    sigma_y,
    K=2,
    L=6,
    iters=2000,
    swap_every=10,
    priors=None,
    nu=None,
    seed=0,
    init_params=None,
    t_max=10.0,
    burnin=None,
    thin=1,
):
    """Exact parallel tempering with known x/y measurement errors.

    x-errors are marginalized: V_k = sigma2_k + sigma_y^2 + beta1_k^2 sigma_x^2 is the
    Gaussian variance of y | z=k at lambda = 1 (the Student-t squared scale).
    Other arguments and the return value are as in ``parallel_tempering``.
    """
    n = len(y_obs)
    X = np.column_stack([np.ones(n), np.asarray(x_obs, float)])
    return _run_pt(
        np.asarray(y_obs, float),
        X,
        np.asarray(sigma_x, float),
        np.asarray(sigma_y, float),
        K,
        L,
        iters,
        swap_every,
        priors,
        nu,
        seed,
        t_max,
        init_params,
        burnin,
        thin,
    )
