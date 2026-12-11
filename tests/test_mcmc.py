"""Correctness tests for the exact parallel-tempering sampler (multiline.mcmc)."""

import warnings

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import gammaln

from multiline import mcmc
from multiline.utils import TemperatureLadder


def _two_line_data(n=400, seed=0, sigma_x=0.0, sigma_y=0.0):
    rng = np.random.default_rng(seed)
    x_true = rng.uniform(0, 2, n)
    z = rng.random(n) < 0.4
    y = np.where(z, 1.0 + 2.0 * x_true, 4.0 - 1.0 * x_true) + rng.normal(0, 0.15, n)
    sx = np.full(n, sigma_x)
    sy = np.full(n, sigma_y)
    x_obs = x_true + rng.normal(0, 1, n) * sx
    y_obs = y + rng.normal(0, 1, n) * sy
    return x_obs, y_obs, sx, sy


def test_ladder_single_rung():
    assert np.allclose(TemperatureLadder(L=1).t, [1.0])
    t = TemperatureLadder(L=4, t_max=8.0).t
    assert t[0] == 1.0 and np.isclose(t[-1], 8.0) and np.all(np.diff(t) > 0)


def test_sample_allocations_matches_softmax():
    rng = np.random.default_rng(1)
    logits = np.log(np.array([[0.2, 0.5, 0.3]] * 20000))
    Z = mcmc.sample_allocations(logits, rng=rng)
    assert np.all(Z.sum(axis=1) == 1)
    assert np.allclose(Z.mean(axis=0), [0.2, 0.5, 0.3], atol=0.015)


@pytest.mark.parametrize(
    ("t", "V", "r2", "p"),
    [(1.0, 0.7, 1.3, 0.4), (2.5, 0.7, 1.3, 0.4), (2.5, 1e-4, 3e-4, 1e-6)],
)
def test_tempered_allocation_logits_integrate_lambda(t, V, r2, p):  # noqa: N803
    """logits = log of the tempered complete-data density with lambda integrated out."""
    nu = 5.0

    def integrand(lam):
        lognorm = -0.5 * np.log(2 * np.pi * V / lam) - 0.5 * lam * r2 / V
        loggam = (
            (nu / 2) * np.log(nu / 2) - gammaln(nu / 2) + (nu / 2 - 1) * np.log(lam) - nu * lam / 2
        )
        return np.exp((np.log(p) + lognorm + loggam) / t)

    numeric = np.log(integrate.quad(integrand, 0, np.inf, epsabs=0, limit=200)[0])
    logits, A, B = mcmc.tempered_allocation_logits(
        np.array([[r2]]), np.array([[V]]), np.log([[p]]), nu, t
    )
    assert np.isclose(logits[0, 0], numeric, atol=1e-6)
    if t == 1.0:  # untempered: Student-t density times p
        student = stats.t.logpdf(np.sqrt(r2), df=nu, scale=np.sqrt(V)) + np.log(p)
        assert np.isclose(logits[0, 0], student)


def test_complete_data_loglik_matches_manual_sum():
    rng = np.random.default_rng(2)
    n, K, nu = 50, 2, 4.0
    x, y, sx, sy = _two_line_data(n, sigma_x=0.05, sigma_y=0.1)
    X = np.column_stack([np.ones(n), x])
    state = {
        "beta": np.array([[1.0, 2.0], [4.0, -1.0]]),
        "sigma2": np.array([0.02, 0.03]),
        "p": np.array([0.4, 0.6]),
        "Z": np.eye(K, dtype=int)[rng.integers(0, K, n)],
        "lambda_i": rng.gamma(2.0, 0.5, n),
    }
    k = state["Z"].argmax(1)
    b = state["beta"][k]
    V = state["sigma2"][k] + sy**2 + b[:, 1] ** 2 * sx**2
    lam = state["lambda_i"]
    manual = np.sum(
        np.log(state["p"][k])
        + stats.norm.logpdf(y, b[:, 0] + b[:, 1] * x, np.sqrt(V / lam))
        + stats.gamma.logpdf(lam, nu / 2, scale=2 / nu)
    )
    assert np.isclose(mcmc.complete_data_loglik(y, X, state, sx, sy, nu), manual)


def test_same_seed_same_samples():
    x, y, sx, sy = _two_line_data(200, sigma_x=0.02, sigma_y=0.05)
    kw = {"K": 2, "L": 3, "iters": 60, "burnin": 20, "nu": 5.0, "seed": 7}
    a = mcmc.parallel_tempering_with_errors(y, x, sx, sy, **kw)
    b = mcmc.parallel_tempering_with_errors(y, x, sx, sy, **kw)
    assert np.array_equal(a["log_lik"], b["log_lik"])
    assert np.array_equal(a["samples"][-1]["beta"], b["samples"][-1]["beta"])


def test_burnin_thin_and_swap_rates():
    x, y, sx, sy = _two_line_data(150)
    out = mcmc.parallel_tempering(
        y,
        np.column_stack([np.ones(len(x)), x]),
        K=2,
        L=3,
        iters=100,
        burnin=40,
        thin=3,
        swap_every=5,
        seed=3,
    )
    assert len(out["samples"]) == len(range(40, 100, 3))
    assert np.all(out["swap_attempts"] == 100 // 5)
    assert np.all((out["swap_rates"] >= 0) & (out["swap_rates"] <= 1))


def test_recovers_two_lines_and_sigma2_moves():
    x, y, sx, sy = _two_line_data(500, seed=4, sigma_x=0.03, sigma_y=0.05)
    init = {"beta": np.array([[1.2, 1.8], [3.8, -0.8]]), "sigma2": np.array([0.05, 0.05])}
    out = mcmc.parallel_tempering_with_errors(
        y, x, sx, sy, K=2, L=3, iters=1500, burnin=500, nu=None, seed=5, init_params=init
    )
    beta = np.array([s["beta"] for s in out["samples"]])
    s2 = np.array([s["sigma2"] for s in out["samples"]])
    order = np.argsort(beta[:, :, 0].mean(0))
    est = beta.mean(0)[order]
    assert np.allclose(est, [[1.0, 2.0], [4.0, -1.0]], atol=0.08)
    assert np.all(s2.std(0) > 0)  # sigma2 is actually sampled
    assert np.allclose(np.sqrt(s2.mean(0))[order], 0.15, atol=0.04)
    acc = out["acceptance_beta"]
    assert np.all((acc > 0.2) & (acc <= 1.0))


@pytest.mark.slow
def test_tempering_leaves_cold_chain_target_unchanged():
    """Cold-chain posterior with L=4 matches L=1 (exact tempering).

    One component, Student-t errors and x/y errors, so the beta and sigma2
    updates are Metropolis-Hastings and lambda is tempered. If the hot rungs
    targeted the wrong distribution, swaps would bias the cold chain.
    """
    rng = np.random.default_rng(8)
    n = 60
    x = rng.uniform(0, 1, n)
    sx = np.full(n, 0.1)
    sy = np.full(n, 0.2)
    y = 0.5 + 1.5 * x + rng.standard_t(5, n) * 0.3
    kw = {"K": 1, "iters": 6000, "burnin": 1000, "nu": 5.0, "swap_every": 2}
    one = mcmc.parallel_tempering_with_errors(y, x, sx, sy, L=1, seed=1, **kw)
    many = mcmc.parallel_tempering_with_errors(y, x, sx, sy, L=4, t_max=4.0, seed=2, **kw)
    for key, f in (("beta", lambda s: s["beta"][0]), ("sigma2", lambda s: s["sigma2"])):
        a = np.array([f(s) for s in one["samples"]]).reshape(len(one["samples"]), -1)
        b = np.array([f(s) for s in many["samples"]]).reshape(len(many["samples"]), -1)
        for j in range(a.shape[1]):
            # Means agree within ~4 Monte Carlo standard errors (ESS ~ n/10).
            se = np.sqrt(a[:, j].var() / (len(a) / 10) + b[:, j].var() / (len(b) / 10))
            assert abs(a[:, j].mean() - b[:, j].mean()) < 4 * se, (key, j)
    assert np.all(many["swap_rates"] > 0.2)


def test_gibbs_sweep_general_design_keeps_api():
    x, y, _, _ = _two_line_data(100)
    X = np.column_stack([np.ones(len(x)), x])
    state = {
        "beta": np.array([[1.0, 2.0], [4.0, -1.0]]),
        "sigma2": np.array([0.1, 0.1]),
        "p": np.array([0.5, 0.5]),
        "Z": np.eye(2, dtype=int)[np.zeros(len(x), int)],
    }
    out = mcmc.gibbs_sweep(y, X, state, temperature=2.0, rng=np.random.default_rng(0))
    assert out["beta"].shape == (2, 2) and out["Z"].shape == (len(x), 2)
    assert np.isclose(out["p"].sum(), 1.0)


def test_tempered_marginal_at_t1_is_observed_loglik():
    x, y, sx, sy = _two_line_data(80, sigma_x=0.05, sigma_y=0.1)
    X = np.column_stack([np.ones(len(x)), x])
    state = {
        "beta": np.array([[1.0, 2.0], [4.0, -1.0]]),
        "sigma2": np.array([0.02, 0.03]),
        "p": np.array([0.4, 0.6]),
    }
    for nu in (None, 5.0):
        obs = np.sum(
            mcmc.logsumexp(
                mcmc.loglik_components_marginal_errors(
                    y, x, state["beta"], state["sigma2"], state["p"], sx, sy, nu=nu
                ),
                axis=1,
            )
        )
        assert np.isclose(mcmc.tempered_marginal_loglik(y, X, sx, sy, state, nu, 1.0), obs)


def test_default_prior_positive_definite_for_redundant_columns():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 200) * 1e4
    X = np.column_stack([np.ones(200), x, x])
    y = 1.0 + 1e-4 * x + rng.normal(0, 0.1, 200)
    pri = mcmc.default_priors(y, X, 2)
    assert np.all(np.linalg.eigvalsh(pri["V0_inv"][0]) > 0)
    out = mcmc.parallel_tempering(y, X, K=2, L=1, iters=30, burnin=10, seed=1)
    assert np.all(np.isfinite([s["beta"] for s in out["samples"]]))


def test_zero_initial_sigma2_rejected():
    x, y, sx, sy = _two_line_data(50, sigma_y=0.05)
    with pytest.raises(ValueError, match="sigma2"):
        mcmc.parallel_tempering_with_errors(
            y, x, sx, sy, K=1, L=1, iters=5, burnin=1, init_params={"sigma2": np.zeros(1)}
        )


def test_invalid_initial_p_rejected_and_partial_zero_allowed():
    x, y, sx, sy = _two_line_data(50, sigma_y=0.05)
    kw = {"K": 2, "L": 1, "iters": 5, "burnin": 1}
    big = np.array([1e308, 1e308])
    out = mcmc.parallel_tempering_with_errors(y, x, sx, sy, init_params={"p": big}, **kw)
    assert np.all(np.isfinite([s["p"] for s in out["samples"]]))
    for bad in (np.zeros(2), np.array([-0.5, 1.5]), np.array([np.nan, 1.0])):
        with pytest.raises(ValueError, match="initial p"):
            mcmc.parallel_tempering_with_errors(y, x, sx, sy, init_params={"p": bad}, **kw)
    out = mcmc.parallel_tempering_with_errors(
        y, x, sx, sy, init_params={"p": np.array([0.0, 2.0])}, **kw
    )
    assert np.all(np.isfinite([s["p"] for s in out["samples"]]))


def test_tied_error_free_responses_warn_under_half_cauchy():
    x, y, sx, sy = _two_line_data(60)
    X = np.column_stack([np.ones(len(x)), x])
    kw = {"K": 2, "L": 1, "iters": 4, "burnin": 1, "seed": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mcmc.parallel_tempering(y, X, **kw)  # continuous, untied: no warning
    y_tied = np.round(y, 1)
    with pytest.warns(UserWarning, match="tied y values"):
        mcmc.parallel_tempering(y_tied, X, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # inverse-gamma prior: no warning
        mcmc.parallel_tempering(y_tied, X, priors={"a0": 1.0, "b0": 0.01}, **kw)


@pytest.mark.parametrize("nu", [None, 4.0])
def test_swap_log_ratio_two_components_unequal_weights(nu):
    """Swap ratio against an independent quadrature of the tempered marginals."""
    rng = np.random.default_rng(3)
    n = 6
    x = rng.uniform(0, 2, n)
    sx, sy = np.full(n, 0.1), np.full(n, 0.2)
    y = 1.0 + 0.5 * x + rng.normal(0, 0.3, n)
    X = np.column_stack([np.ones(n), x])

    def state(b, s2, p):
        return {"beta": np.array(b), "sigma2": np.array(s2), "p": np.array(p)}

    a = state([[1.0, 0.5], [2.0, -0.3]], [0.05, 0.2], [0.8, 0.2])
    b = state([[0.8, 0.7], [1.5, 0.1]], [0.1, 0.03], [0.3, 0.7])
    ta, tb = 1.0, 2.5

    def marginal(st, t):
        total = 0.0
        for i in range(n):
            terms = []
            for k in range(2):
                mu = st["beta"][k] @ X[i]
                V = st["sigma2"][k] + sy[i] ** 2 + st["beta"][k, 1] ** 2 * sx[i] ** 2
                if nu is None:
                    terms.append((st["p"][k] * stats.norm.pdf(y[i], mu, np.sqrt(V))) ** (1 / t))
                else:

                    def f(lam, mu=mu, var=V, k=k, yi=y[i]):
                        dens = stats.norm.pdf(yi, mu, np.sqrt(var / lam))
                        dens *= stats.gamma.pdf(lam, nu / 2, scale=2 / nu)
                        return (st["p"][k] * dens) ** (1 / t)

                    terms.append(integrate.quad(f, 0, np.inf, limit=200)[0])
            total += np.log(sum(terms))
        return total

    expected = marginal(b, ta) + marginal(a, tb) - marginal(a, ta) - marginal(b, tb)
    got = mcmc.swap_log_ratio(y, X, sx, sy, a, b, ta, tb, nu)
    assert np.isclose(got, expected, rtol=1e-6, atol=1e-8)
    # The mixing weights matter: equal weights give a different ratio.
    a_eq, b_eq = dict(a, p=np.array([0.5, 0.5])), dict(b, p=np.array([0.5, 0.5]))
    assert not np.isclose(mcmc.swap_log_ratio(y, X, sx, sy, a_eq, b_eq, ta, tb, nu), got)


def test_invalid_thin_and_init_shapes_rejected():
    x, y, sx, sy = _two_line_data(40, sigma_y=0.05)
    kw = {"K": 2, "L": 1, "iters": 5, "burnin": 1}
    for thin in (0, -5, 1.5):
        with pytest.raises(ValueError, match="thin"):
            mcmc.parallel_tempering_with_errors(y, x, sx, sy, thin=thin, **kw)
    bad = [
        {"beta": np.zeros((1, 2))},
        {"sigma2": np.ones(1)},
        {"p": np.ones(1)},
        {"Z": np.ones((40, 1), int)},
    ]
    for init in bad:
        with pytest.raises(ValueError, match="shape"):
            mcmc.parallel_tempering_with_errors(y, x, sx, sy, init_params=init, **kw)


def test_inverse_gamma_tiny_shape_is_stable():
    rng = np.random.default_rng(0)
    pri = {"a0": 1e-3, "b0": 1e-3}
    with pytest.raises(FloatingPointError, match="not representable"):
        for _ in range(200):  # some draws at shape 1e-3 overflow float64
            mcmc.sample_prior_sigma2(pri, rng)
    draws = mcmc.sample_prior_sigma2({"a0": 0.5, "b0": 1.0}, rng, size=5000)
    assert np.all(np.isfinite(draws) & (draws > 0))
    # scale / Gamma(0.5): median = 1 / Gamma(0.5).median
    assert np.isclose(np.median(draws), 1 / stats.gamma.median(0.5), rtol=0.1)


def test_tiny_variance_student_t_allocations_stay_finite():
    """r2 / V overflows for V = 1e-310; logits must still favor the live component."""
    r2 = np.array([[1.0, 4.0]])
    V = np.array([[1e-310, 1.0]])
    logp = np.log(np.array([[0.5, 0.5]]))
    logits, _, log_B = mcmc.tempered_allocation_logits(r2, V, logp, 4.0, 1.0)
    assert np.all(np.isfinite(logits)) and np.all(np.isfinite(log_B))
    assert logits[0, 1] > logits[0, 0]
    y = np.array([1.0, 2.0, 3.0])
    X = np.column_stack([np.ones(3), np.arange(3.0)])
    init = {"beta": np.zeros((2, 2)), "sigma2": np.full(2, 1e-310), "p": np.array([0.0, 1.0])}
    out = mcmc.parallel_tempering(
        y, X, K=2, L=1, iters=2, burnin=0, nu=5.0, init_params=init, seed=0
    )
    assert np.all(np.argmax(out["samples"][0]["Z"], axis=1) == 1)


def test_unrepresentable_lambda_raises():
    y = np.array([0.0, 100.0, 50.0])
    X = np.column_stack([np.ones(3), np.zeros(3)])
    init = {"beta": np.zeros((1, 2)), "sigma2": np.array([1e-320]), "p": np.ones(1)}
    with pytest.raises(FloatingPointError, match="lambda"):
        mcmc.parallel_tempering(y, X, K=1, L=1, iters=2, burnin=0, nu=5.0, init_params=init)


def test_tiny_variance_beta_proposal_and_loglik_finite():
    rng = np.random.default_rng(0)
    y, X = np.zeros(1), np.ones((1, 1))
    mean, C = mcmc._beta_proposal(
        X, y, np.ones(1), np.zeros(1), np.zeros(1), 0.0, 1e-310, 1.0, np.zeros(1), np.eye(1)
    )
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(C))
    ll = mcmc.loglik_components(
        np.array([1.0]), X, np.zeros((1, 1)), np.array([1e-310]), np.ones(1), nu=5.0
    )
    assert np.isfinite(ll[0, 0])
    with pytest.raises(FloatingPointError, match="half-Cauchy"):
        mcmc.sample_prior_sigma2({"sigma_scale": 1e155}, rng, size=200)


def test_sample_allocations_rejects_rows_without_mass():
    logits = np.array([[0.0, 1.0], [-np.inf, -np.inf]])
    with pytest.raises(FloatingPointError, match="allocation mass"):
        mcmc.sample_allocations(logits, rng=np.random.default_rng(0))


def test_half_cauchy_log_prior_huge_scale():
    lp = mcmc.log_prior_sigma2(np.array([0.5, 2.0]), {"sigma_scale": 1e155})
    assert np.all(np.isfinite(lp))
    assert np.allclose(lp, -0.5 * np.log([0.5, 2.0]), atol=1e-12)
    small = mcmc.log_prior_sigma2(np.array([0.3]), {"sigma_scale": 0.7})
    assert np.isclose(small[0], -0.5 * np.log(0.3) - np.log1p(0.3 / 0.49))


def test_unattempted_swaps_are_nan():
    x, y, sx, sy = _two_line_data(60)
    X = np.column_stack([np.ones(len(x)), x])
    out = mcmc.parallel_tempering(y, X, K=2, L=3, iters=10, burnin=2, swap_every=50, seed=0)
    assert np.all(out["swap_attempts"] == 0)
    assert np.all(np.isnan(out["swap_rates"]))


def test_nonpositive_nu_is_gaussian():
    x, y, _, sy = _two_line_data(20, sigma_y=0.05)
    args = (y, x, np.array([[1.0, 2.0]]), np.array([0.1]), np.array([1.0]), sy)
    assert np.allclose(
        mcmc.loglik_components_with_errors(*args, nu=0),
        mcmc.loglik_components_with_errors(*args, nu=None),
    )


def test_default_prior_not_overregularized_in_mixed_units():
    """A large-unit predictor must not make the intercept prior tight."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1e8, 300)
    X = np.column_stack([np.ones(300), x])
    y = rng.normal(0, 1, 300)
    V0 = np.linalg.inv(mcmc.default_priors(y, X, 1)["V0_inv"][0])
    assert np.sqrt(V0[0, 0]) > 1.0  # intercept prior s.d. >> data scale (var(y) ~ 1)


def test_default_priors_integer_and_float32_designs():
    """Integer designs match float64 (no overflow); redundant float32 stays PD."""
    x = np.tile(np.array([-256, 256], dtype=np.int16), 50)
    X16 = np.column_stack([np.ones_like(x), x]).astype(np.int16)
    y = np.linspace(0, 1, len(x))
    p16 = mcmc.default_priors(y, X16, 2)
    p64 = mcmc.default_priors(y, X16.astype(np.float64), 2)
    assert np.allclose(p16["V0_inv"], p64["V0_inv"])
    X32 = np.ones((40, 4), dtype=np.float32)  # four identical columns
    V0_inv = mcmc.default_priors(np.arange(40.0), X32, 1)["V0_inv"][0]
    assert np.all(np.linalg.eigvalsh(V0_inv) > 0)
    assert np.all(np.isfinite(np.linalg.inv(V0_inv)))


def test_hot_rung_dirichlet_uses_counts_over_temperature():
    """At t=4, p | Z ~ Dirichlet(alpha0 + N_k / t) with unequal counts.

    Two far-apart, very tight lines make the allocations deterministic (30 vs
    10 points), so p[0] ~ Beta(1 + 30/4, 1 + 10/4). Without the 1/t divisor it
    would be Beta(31, 11), with a variance 3.5 times smaller.
    """
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 40)
    y = np.where(np.arange(40) < 30, 0.0, 100.0) + 1e-3 * rng.standard_normal(40)
    X = np.column_stack([np.ones(40), x])
    t = 4.0
    draws = []
    for i in range(3000):
        state = {
            "beta": np.array([[0.0, 0.0], [100.0, 0.0]]),
            "sigma2": np.array([1e-4, 1e-4]),
            "p": np.array([0.5, 0.5]),
            "Z": np.eye(2, dtype=int)[(np.arange(40) >= 30).astype(int)],
        }
        mcmc.gibbs_sweep(y, X, state, temperature=t, rng=np.random.default_rng(i))
        draws.append(state["p"][0])
    draws = np.array(draws)
    ref = stats.beta(1 + 30 / t, 1 + 10 / t)
    assert abs(draws.mean() - ref.mean()) < 4 * ref.std() / np.sqrt(len(draws))
    assert 0.85 < draws.var() / ref.var() < 1.15


def test_sample_allocations_skips_leading_zero_probability():
    class ZeroRng(np.random.Generator):
        def __init__(self):
            super().__init__(np.random.PCG64(0))

        def random(self, n):  # every uniform draw is exactly 0
            return np.zeros(n)

    logits = np.log(np.array([[0.0, 0.3, 0.7]]) + 0.0)
    with np.errstate(divide="ignore"):
        k = np.argmax(mcmc.sample_allocations(logits, rng=ZeroRng()), axis=1)
    assert k[0] == 1


def test_beta_proposal_regularized_with_huge_weights():
    """Redundant columns and a tiny variance: the prior still makes P PD."""
    rng = np.random.default_rng(0)
    X = np.ones((64, 2))
    y = rng.standard_normal(64)
    V0i = np.eye(2) * 0.01
    mean, C = mcmc._beta_proposal(
        X, y, np.ones(64), np.zeros(64), np.zeros(64), 0.0, 2.0**-44, 1.0, np.zeros(2), V0i
    )
    assert np.all(np.isfinite(mean)) and np.all(np.diag(C) > 0)


def test_beta_proposal_mean_keeps_prior_direction_with_huge_weights():
    """Identical columns: the data fix b0 + b1, only the prior sets b0 - b1."""
    rng = np.random.default_rng(1)
    X = np.ones((64, 2))
    y = 3.0 + 0.1 * rng.standard_normal(64)
    b0 = np.array([1.0, -1.0])
    mean, _ = mcmc._beta_proposal(
        X, y, np.ones(64), np.zeros(64), np.zeros(64), 0.0, 2.0**-36, 1.0, b0, np.eye(2) * 0.01
    )
    # (Forming A^T rhs instead of Q^T rhs gives a difference of 1.82 here.)
    assert mean.sum() == pytest.approx(y.mean(), abs=1e-9)
    # Platform LAPACK gives 2.000-2.002; the old A^T rhs mean gave 1.82.
    assert mean[0] - mean[1] == pytest.approx(2.0, abs=0.02)


def test_beta_mh_ignores_sigma2_prior_scale():
    """A tiny sigma2 with x-errors must not swamp the beta acceptance ratio."""
    x, y, sx, sy = _two_line_data(50, sigma_x=0.05, sigma_y=0.1)
    out = mcmc.parallel_tempering_with_errors(
        y,
        x,
        sx,
        sy,
        K=1,
        L=1,
        iters=200,
        burnin=100,
        seed=0,
        init_params={"sigma2": np.array([2.0**-70]), "beta": np.array([[2.0, 0.5]])},
    )
    betas = np.array([s["beta"][0] for s in out["samples"]])
    assert np.all(np.isfinite(betas))


def test_half_cauchy_default_prior_does_not_inflate_small_scatter():
    """Lines far apart (large var(y)) with small scatter: sigma is recovered."""
    rng = np.random.default_rng(5)
    n = 600
    x = rng.uniform(0, 1, n)
    z = rng.random(n) < 0.5
    y = np.where(z, 0.0, 10.0) + x + rng.normal(0, 0.05, n)
    sy = np.full(n, 0.02)
    out = mcmc.parallel_tempering_with_errors(
        y,
        x,
        np.zeros(n),
        sy,
        K=2,
        L=1,
        iters=1500,
        burnin=500,
        seed=1,
        init_params={"beta": np.array([[0.0, 1.0], [10.0, 1.0]]), "sigma2": np.array([0.01, 0.01])},
    )
    sig = np.sqrt(np.array([s["sigma2"] for s in out["samples"]])).mean(axis=0)
    assert np.allclose(sig, 0.05, atol=0.01)


def test_inverse_gamma_prior_still_supported():
    x, y, _, _ = _two_line_data(100)
    X = np.column_stack([np.ones(len(x)), x])
    out = mcmc.parallel_tempering(
        y, X, K=2, L=1, iters=50, burnin=10, priors={"a0": 2.0, "b0": 0.1}
    )
    assert "a0" in out["priors"] and "sigma_scale" not in out["priors"]
    with pytest.raises(ValueError, match="a0 and b0"):
        mcmc.parallel_tempering(y, X, K=2, L=1, iters=5, burnin=1, priors={"a0": 2.0})
