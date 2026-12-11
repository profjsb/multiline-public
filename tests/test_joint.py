"""Tests for the joint multi-sample offset model (multiline.joint)."""

import numpy as np
import pytest
from scipy import stats

from multiline.joint import (
    JointData,
    _log_trunc_mass,
    fit_joint_offset,
    joint_marginal_loglik,
    line_values,
    polygon_bounds,
    region_bounds,
    relabel_by_prediction,
    results_to_dataset,
    x_bin_groups,
)

BETA = np.array([[14.0, -3.5], [16.0, -3.8]])
SIG = np.array([0.15, 0.2])


def simulate(rng, n=(1500, 700), d=0.5, sigma_y=0.02, sigma_x=0.0):
    xs, ys, ss, ks = [], [], [], []
    for s, ns in enumerate(n):
        x = rng.uniform(1.0, 2.0, ns)
        k = rng.integers(0, 2, ns)
        y = BETA[k, 0] + BETA[k, 1] * x + d * s + SIG[k] * rng.standard_normal(ns)
        y = y + sigma_y * rng.standard_normal(ns)
        xs.append(x + sigma_x * rng.standard_normal(ns))
        ys.append(y)
        ss.append(np.full(ns, s))
        ks.append(k)
    return tuple(map(np.concatenate, (xs, ys, ss, ks)))


def init():
    return {"beta": BETA + 0.05, "d": 0.3, "sigma2": 0.03}


# ---------------------------------------------------------------------------
# Data validation and regions
# ---------------------------------------------------------------------------
def test_jointdata_validation():
    y = np.zeros(4)
    x = np.arange(4.0)
    with pytest.raises(ValueError, match="two samples"):
        JointData(y, x, 0, 0, np.zeros(4, int), K=2)
    with pytest.raises(ValueError, match="start at 0"):
        JointData(y, x, 0, 0, np.array([1, 1, 2, 2]), K=2)
    with pytest.raises(ValueError, match="integer"):
        JointData(y, x, 0, 0, np.array([0, 0, 1, 1.0]), K=2)
    with pytest.raises(ValueError, match="K is required"):
        JointData(y, x, 0, 0, np.array([0, 0, 1, 1]))
    gate = np.array([[1, 0], [0, 1], [0, 0], [1, 1]], bool)
    with pytest.raises(ValueError, match="at least one component"):
        JointData(y, x, 0, 0, np.array([0, 0, 1, 1]), gate=gate)
    with pytest.raises(ValueError, match="errors"):
        JointData(y, x, -1.0, 0, np.array([0, 0, 1, 1]), K=2)


def test_bounds_define_gate_and_reject_inconsistent_gate():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    x = np.zeros(4)
    s = np.array([0, 0, 1, 1])
    b = np.array([[[-1, 0.5], [np.nan, np.nan]]] * 4)
    b[1:, 1] = [0.5, 5]
    data = JointData(y, x, 0, 0, s, bounds=b)
    np.testing.assert_array_equal(data.gate, [[1, 0], [0, 1], [0, 1], [0, 1]])
    assert data.truncated
    assert np.isinf(data.lo[0, 1]) and np.isinf(data.hi[0, 1])  # gated out: untruncated
    with pytest.raises(ValueError, match="bounds exclude"):
        JointData(y, x, 0, 0, s, gate=np.ones((4, 2), bool), bounds=b)
    with pytest.raises(ValueError, match="shape"):
        JointData(y, x, 0, 0, s, bounds=b[:, :, :1])


def test_polygon_bounds_parallelogram_and_nonconvex():
    pts = [[0, 0], [1, 1], [1, 2], [0, 1]]
    lo, hi = polygon_bounds(pts, np.array([-0.5, 0.0, 0.5, 1.5]))
    np.testing.assert_allclose(lo[1:3], [0.0, 0.5])
    np.testing.assert_allclose(hi[1:3], [1.0, 1.5])
    assert np.isnan(lo[0]) and np.isnan(hi[3])
    # A "C" opening to the right: a vertical line through the gap crosses four edges.
    c = [[0, 0], [3, 0], [3, 1], [1, 1], [1, 2], [3, 2], [3, 3], [0, 3]]
    with pytest.raises(ValueError, match="single interval"):
        polygon_bounds(c, np.array([2.0]))
    rb = region_bounds([pts, [[0, 5], [1, 5], [1, 6], [0, 6]]], np.array([0.5]))
    np.testing.assert_allclose(rb[0], [[0.5, 1.5], [5.0, 6.0]])


@pytest.mark.parametrize("nu", [None, 5.0])
def test_log_trunc_mass_and_derivatives(nu):
    cases = [(-1, 1, 0.3), (2, 3, 0.0), (-np.inf, 0.5, 1.0), (-3, -2.5, 4.0), (8, 9, 0.0)]
    V = 0.7
    for lo, hi, mu in cases:
        dist = stats.norm(mu, np.sqrt(V)) if nu is None else stats.t(nu, mu, np.sqrt(V))
        ref = np.log(dist.sf(lo) - dist.sf(hi)) if lo > mu else np.log(dist.cdf(hi) - dist.cdf(lo))
        args = (np.array([lo]), np.array([hi]))
        lT, d1, d2 = _log_trunc_mass(*args, np.array([mu]), np.array([V]), nu, derivs=True)
        assert lT[0] == pytest.approx(ref, abs=1e-9)

        def f(m, args=args):
            return _log_trunc_mass(*args, np.array([m]), np.array([V]), nu)[0]

        e = 1e-4
        assert d1[0] == pytest.approx((f(mu + e) - f(mu - e)) / (2 * e), abs=1e-5)
        assert d2[0] == pytest.approx((f(mu + e) - 2 * f(mu) + f(mu - e)) / e**2, abs=1e-3)
    lT, d1, d2 = _log_trunc_mass(
        np.array([-np.inf]), np.array([np.inf]), np.array([0.0]), np.array([1.0]), nu, derivs=True
    )
    assert lT[0] == 0 and d1[0] == 0 and d2[0] == 0


def test_marginal_loglik_matches_direct_truncated_mixture():
    rng = np.random.default_rng(0)
    x, y, s, _ = simulate(rng, n=(40, 30))
    b = np.stack([y - 0.3 - rng.random(70), y + 0.3 + rng.random(70)], axis=1)
    bounds = np.stack([b, b + np.array([-1.0, 1.0])], axis=1)
    data = JointData(y, x, 0.0, 0.05, s, bounds=bounds)
    state = {
        "beta": BETA,
        "d": np.array([0.4]),
        "sigma2": np.array([[0.02, 0.05], [0.03, 0.04]]),
        "p": np.array([[0.3, 0.7], [0.6, 0.4]]),
    }
    nu = 5.0
    ll = joint_marginal_loglik(data, state, nu)
    mu = BETA[:, 0][None] + BETA[:, 1][None] * x[:, None] + np.where(s == 1, 0.4, 0.0)[:, None]
    sd = np.sqrt(state["sigma2"][s] + 0.05**2)
    dens = stats.t.pdf(y[:, None], nu, mu, sd)
    T = stats.t.cdf(bounds[..., 1], nu, mu, sd) - stats.t.cdf(bounds[..., 0], nu, mu, sd)
    direct = np.sum(np.log(np.sum(state["p"][s] * dens / T, axis=1)))
    assert ll == pytest.approx(direct, rel=1e-10)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------
def test_recovers_offset_without_truncation_exact_gibbs():
    rng = np.random.default_rng(1)
    x, y, s, _ = simulate(rng)
    data = JointData(y, x, 0.0, 0.02, s, K=2)
    r = fit_joint_offset(data, init(), L=1, iters=400, burnin=150, chains=2, seed=0, n_jobs=1)
    d = r["d"][..., 0]
    assert abs(d.mean() - 0.5) < 4 * d.std() + 0.01
    assert np.all(np.isnan(r["acceptance_block"]))  # exact Gibbs, no MH
    rel = relabel_by_prediction(r, 1.5)
    np.testing.assert_allclose(rel["beta"].mean((0, 1)), BETA, atol=0.1)
    sig = np.sqrt(rel["sigma2"].mean((0, 1)))
    np.testing.assert_allclose(sig, np.tile(SIG, (2, 1)), atol=0.05)


@pytest.mark.slow
def test_truncation_removes_region_placement_bias():
    """Bands placed off the lines, differently per sample, bias the untruncated fit."""
    rng = np.random.default_rng(3)
    x, y, s, k = simulate(rng, n=(3000, 1500))
    shift = np.where(s == 0, -0.08, 0.10)
    cen = BETA[:, 0][None] + BETA[:, 1][None] * x[:, None] + (0.5 * s + shift)[:, None]
    hw = np.array([0.25, 0.3])
    bounds = np.stack([cen - hw, cen + hw], axis=2)
    bounds[np.arange(len(y)), 1 - k] = np.nan  # each star only in its own band
    lo, hi = bounds[np.arange(len(y)), k, 0], bounds[np.arange(len(y)), k, 1]
    keep = (lo <= y) & (y <= hi)
    out = {}
    for trunc in (False, True):
        b = bounds[keep]
        data = JointData(
            y[keep],
            x[keep],
            0.0,
            0.02,
            s[keep],
            gate=~np.isnan(b).any(axis=2),
            bounds=b if trunc else None,
        )
        r = fit_joint_offset(data, init(), L=1, iters=500, burnin=200, chains=1, seed=0)
        out[trunc] = r
    d_raw = out[False]["d"][..., 0]
    d_tr = out[True]["d"][..., 0]
    assert d_raw.mean() - 0.5 > 6 * d_raw.std()  # biased toward the band offset
    assert abs(d_tr.mean() - 0.5) < 4 * d_tr.std()
    assert out[True]["acceptance_block"][0] > 0.5
    np.testing.assert_allclose(
        np.sqrt(out[True]["sigma2"].mean((0, 1))), np.tile(SIG, (2, 1)), atol=0.05
    )


def test_x_errors_use_mh_and_recover():
    rng = np.random.default_rng(2)
    x, y, s, _ = simulate(rng, sigma_x=0.01)
    data = JointData(y, x, 0.01, 0.02, s, K=2)
    r = fit_joint_offset(data, init(), L=1, iters=300, burnin=100, chains=1, seed=0)
    assert 0.3 < r["acceptance_block"][0] <= 1.0
    d = r["d"][..., 0]
    assert abs(d.mean() - 0.5) < 4 * d.std() + 0.01


def test_seeded_runs_reproduce_and_tempering_bookkeeping():
    rng = np.random.default_rng(4)
    x, y, s, _ = simulate(rng, n=(300, 200))
    data = JointData(y, x, 0.0, 0.02, s, K=2)
    kw = {
        "L": 3,
        "t_max": 1.5,
        "iters": 60,
        "burnin": 20,
        "chains": 2,
        "seed": 7,
        "n_jobs": 1,
        "swap_every": 2,
    }
    a = fit_joint_offset(data, init(), **kw)
    b = fit_joint_offset(data, init(), **kw)
    np.testing.assert_array_equal(a["d"], b["d"])
    assert a["swap_rates"].shape == (2, 2)
    assert np.all((a["swap_rates"] >= 0) & (a["swap_rates"] <= 1))
    assert a["d"].shape == (2, 40, 1) and a["sigma2"].shape == (2, 40, 2, 2)


def test_shared_sigma_mode_keeps_samples_equal():
    rng = np.random.default_rng(5)
    x, y, s, _ = simulate(rng, n=(300, 200))
    data = JointData(y, x, 0.0, 0.02, s, K=2)
    r = fit_joint_offset(data, init(), L=1, iters=60, burnin=20, sigma_mode="shared", seed=0)
    np.testing.assert_array_equal(r["sigma2"][:, :, 0], r["sigma2"][:, :, 1])


def test_results_to_dataset():
    rng = np.random.default_rng(6)
    x, y, s, _ = simulate(rng, n=(200, 100))
    b = np.stack([y - 1, y + 1], axis=1)
    data = JointData(y, x, 0.0, 0.02, s, bounds=np.stack([b, b], axis=1))
    r = fit_joint_offset(data, init(), L=1, iters=30, burnin=10, seed=0)
    ds = results_to_dataset(r, ["LMC", "SMC"], attrs={"note": "x"})
    assert ds.d.dims == ("chain", "draw", "offset_sample")
    assert list(ds.offset_sample.values) == ["SMC"]
    assert ds.attrs["setting_truncated"] == 1 and ds.attrs["setting_burnin"] == 10
    assert ds.attrs["note"] == "x"
    with pytest.raises(ValueError, match="sample names"):
        results_to_dataset(r, ["LMC"])


# ---------------------------------------------------------------------------
# Background component
# ---------------------------------------------------------------------------
BOX = (6.0, 14.0)


def simulate_background(rng, n=(900, 600), d=0.5, f_bg=0.15):
    """Two lines per sample, with a fraction f_bg replaced by uniform background."""
    x, y, s, _ = simulate(rng, n=n, d=d)
    is_bg = rng.random(len(y)) < f_bg
    y = np.where(is_bg, rng.uniform(*BOX, len(y)), y)
    return x, y, s, is_bg


def test_background_validation():
    y = np.array([8.0, 9.0, 10.0])
    x = np.array([1.0, 1.5, 2.0])
    s = np.array([0, 0, 1])
    with pytest.raises(ValueError, match="inside its background"):
        JointData(y, x, 0.0, 0.1, s, K=2, background=(8.5, 12.0))
    with pytest.raises(ValueError, match="hi > lo"):
        JointData(y, x, 0.0, 0.1, s, K=2, background=(12.0, 6.0))
    with pytest.raises(ValueError, match="hi > lo"):  # the width overflows
        JointData(y, x, 0.0, 0.1, s, K=2, background=(-1e308, 1e308))
    with pytest.raises(ValueError, match="shape"):
        JointData(y, x, 0.0, 0.1, s, K=2, background=np.zeros((2, 2)))
    # With a background an observation may be allowed in no line.
    gate = np.array([[True, False], [False, False], [False, True]])
    data = JointData(y, x, 0.0, 0.1, s, gate=gate, background=BOX)
    assert data.has_bg and data.log_bg == pytest.approx(-np.log(8.0))
    with pytest.raises(ValueError, match="at least one component"):
        JointData(y, x, 0.0, 0.1, s, gate=gate)
    with pytest.raises(ValueError, match="at least one line"):
        JointData(y, x, 0.0, 0.1, s, K=0, background=BOX)


def test_marginal_loglik_with_background_matches_direct_mixture():
    rng = np.random.default_rng(3)
    x, y, s, _ = simulate_background(rng, n=(40, 30))
    lo = np.full(len(y), BOX[0])
    hi = BOX[1] + 0.5 * x  # an interval that varies with x
    data = JointData(y, x, 0.0, 0.05, s, K=2, background=np.column_stack([lo, hi]))
    nu = 5.0
    state = {
        "beta": BETA,
        "d": np.array([0.4]),
        "sigma2": np.array([[0.02, 0.03], [0.04, 0.05]]),
        "p": np.array([[0.5, 0.3, 0.2], [0.3, 0.6, 0.1]]),  # last column: background
    }
    dens = np.zeros(len(y))
    for k in range(2):
        mu = BETA[k, 0] + BETA[k, 1] * x + 0.4 * s
        sd = np.sqrt(state["sigma2"][s, k] + 0.05**2)
        dens += state["p"][s, k] * stats.t.pdf((y - mu) / sd, nu) / sd
    dens += state["p"][s, 2] / (hi - lo)
    assert joint_marginal_loglik(data, state, nu) == pytest.approx(np.sum(np.log(dens)), rel=1e-10)
    as_lists = {key: np.asarray(val).tolist() for key, val in state.items()}
    as_lists["beta"] = BETA  # arrays where the model needs them; p as nested lists
    as_lists["sigma2"] = state["sigma2"]
    assert joint_marginal_loglik(data, as_lists, nu) == joint_marginal_loglik(data, state, nu)


def test_tempered_marginal_with_background_matches_numerical_integral():
    """Hot rung: sum_k int [p_k N(y | mu, V/lam) Ga(lam)]^(1/t) dlam + [p_bg u]^(1/t)."""
    from scipy.integrate import quad
    from scipy.special import gammaln

    rng = np.random.default_rng(4)
    x, y, s, _ = simulate_background(rng, n=(5, 4), f_bg=0.3)
    data = JointData(y, x, 0.0, 0.05, s, K=2, background=BOX)
    nu, t = 5.0, 2.5
    state = {
        "beta": BETA,
        "d": np.array([0.45]),
        "sigma2": np.array([[0.02, 0.03], [0.04, 0.05]]),
        "p": np.array([[0.5, 0.3, 0.2], [0.3, 0.6, 0.1]]),
    }
    log_gamma_norm = 0.5 * nu * np.log(nu / 2) - gammaln(nu / 2)

    def powered_line(r2, var, p):  # int over lam of the joint density to the power 1/t
        def f(lam):
            log_joint = (
                np.log(p)
                + 0.5 * np.log(lam / (2 * np.pi * var))
                - 0.5 * lam * r2 / var
                + log_gamma_norm
                + (nu / 2 - 1) * np.log(lam)
                - 0.5 * nu * lam
            )
            return np.exp(log_joint / t)

        return quad(f, 0, np.inf, epsabs=0, epsrel=1e-11, limit=200)[0]

    total = 0.0
    for i in range(len(y)):
        dens = (state["p"][s[i], 2] / (BOX[1] - BOX[0])) ** (1 / t)
        for k in range(2):
            mu = BETA[k, 0] + BETA[k, 1] * x[i] + 0.45 * s[i]
            var = state["sigma2"][s[i], k] + 0.05**2
            dens += powered_line((y[i] - mu) ** 2, var, state["p"][s[i], k])
        total += np.log(dens)
    assert joint_marginal_loglik(data, state, nu, temperature=t) == pytest.approx(total, rel=1e-8)


def test_background_absorbs_outliers_and_recovers_offset():
    rng = np.random.default_rng(0)
    x, y, s, is_bg = simulate_background(rng)
    # One selection box: lines truncated to it, background uniform over it, no gates.
    data = JointData(
        y, x, 0.0, 0.02, s, K=2, background=BOX, bounds=np.broadcast_to(BOX, (len(y), 2, 2))
    )
    r = fit_joint_offset(data, init(), L=1, iters=700, burnin=250, chains=2, seed=1, n_jobs=1)
    d = r["d"][..., 0]
    assert abs(d.mean() - 0.5) < 4 * d.std() < 0.08
    p_bg = r["p_bg"].mean(axis=(0, 1))
    np.testing.assert_allclose(p_bg, 0.15, atol=0.05)
    np.testing.assert_allclose(r["p"].sum(axis=-1) + r["p_bg"], 1.0)
    alloc_bg = r["alloc_prob"][:, 2]  # last column: background
    assert alloc_bg[is_bg].mean() > 0.5 and alloc_bg[~is_bg].mean() < 0.1
    # The scatter is not inflated to cover the background stars.
    sig = np.sqrt(r["sigma2"].mean(axis=(0, 1)))
    np.testing.assert_allclose(sig, np.tile(SIG, (2, 1)), rtol=0.25)
    # A stored draw (line weights p and p_bg apart) reproduces its stored log_lik.
    draw = {key: r[key][1, -1] for key in ("beta", "d", "sigma2", "p", "p_bg")}
    assert joint_marginal_loglik(data, draw, 5.0) == pytest.approx(r["log_lik"][1, -1], rel=1e-12)
    with pytest.raises(ValueError, match="come with p_bg"):
        joint_marginal_loglik(data, {**draw, "p_bg": None}, 5.0)
    with pytest.raises(ValueError, match="p must have shape"):
        joint_marginal_loglik(data, {**draw, "p": draw["p"][:, :1]}, 5.0)
    ds = results_to_dataset(r, ["A", "B"])
    assert ds["p_background"].dims == ("chain", "draw", "sample")
    assert ds["alloc_prob"].shape == (len(y), 2) and "alloc_prob_background" in ds
    assert ds.attrs["setting_background"] == 1


# ---------------------------------------------------------------------------
# Per-component offsets
# ---------------------------------------------------------------------------
K5 = 5
BETA5 = np.column_stack([10.0 + 1.5 * np.arange(K5), np.full(K5, -3.5)])


def simulate_offsets(rng, delta, n=(1200, 1200), d=0.5, sig=0.12):
    xs, ys, ss = [], [], []
    for s, ns in enumerate(n):
        x = rng.uniform(1.0, 2.0, ns)
        k = rng.integers(0, K5, ns)
        y = BETA5[k, 0] + BETA5[k, 1] * x + s * (d + delta[k]) + sig * rng.standard_normal(ns)
        xs.append(x)
        ys.append(y)
        ss.append(np.full(ns, s))
    return tuple(map(np.concatenate, (xs, ys, ss)))


def fit_offsets(x, y, s, **kw):
    data = JointData(y, x, 0.0, 0.02, s, K=K5)
    start = {"beta": BETA5 + 0.03, "d": 0.4, "sigma2": 0.02}
    kw = {"L": 1, "iters": 1200, "burnin": 400, "chains": 2, "seed": 2, "n_jobs": 1, **kw}
    return fit_joint_offset(data, start, **kw)


def test_per_component_offsets_recover_each_offset_and_their_spread():
    rng = np.random.default_rng(5)
    delta = np.array([-0.07, 0.05, -0.02, 0.08, -0.04])
    x, y, s = simulate_offsets(rng, delta)
    r = fit_offsets(x, y, s, offset_mode="per_component", priors={"tau_scale": 0.1})
    d_k = (r["d"][..., None] + r["delta"])[:, :, 0, :]
    assert np.all(np.abs(d_k.mean(axis=(0, 1)) - (0.5 + delta)) < 4 * d_k.std(axis=(0, 1)))
    assert np.all(d_k.std(axis=(0, 1)) < 0.03)
    tau = r["tau"][..., 0]
    assert 0.03 < np.median(tau) < 0.15  # true spread: sd(delta) = 0.055
    # The population mean offset carries the spread between components: its
    # error is of order tau / sqrt(K), far above the shared-offset error.
    d = r["d"][..., 0]
    shared = fit_offsets(x, y, s)["d"][..., 0]
    assert d.std() > 3 * shared.std()
    assert abs(d.mean() - (0.5 + delta.mean())) < 3 * d.std()
    assert np.all(np.isfinite(r["acceptance_tau"]))
    ds = results_to_dataset(r, ["A", "B"])
    np.testing.assert_allclose(ds["d_component"].values, r["d"][..., None] + r["delta"])
    assert ds["tau"].dims == ("chain", "draw", "offset_sample")
    assert ds.attrs["setting_offset_mode"] == "per_component"


def test_per_component_offsets_shrink_to_shared_offset():
    """With one true offset, tau is small and d is as well determined as in the shared model."""
    rng = np.random.default_rng(6)
    x, y, s = simulate_offsets(rng, np.zeros(K5))
    r = fit_offsets(x, y, s, offset_mode="per_component", priors={"tau_scale": 0.1})
    d = r["d"][..., 0]
    assert np.median(r["tau"]) < 0.03
    assert abs(d.mean() - 0.5) < 4 * d.std() < 0.08
    assert "delta" not in fit_offsets(x, y, s, iters=20, burnin=5, chains=1)


def test_tau_prior_is_recovered_when_the_data_do_not_inform_the_offsets():
    """Flat likelihood for the second sample: tau must follow its half-Cauchy prior."""
    rng = np.random.default_rng(9)
    n0, n1, A = 150, 12, 0.1
    b3 = np.array([[10.0, -3.5], [12.0, -3.5], [14.0, -3.5]])
    x = rng.uniform(1.0, 2.0, n0 + n1)
    s = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    k = rng.integers(0, 3, n0 + n1)
    y = b3[k, 0] + b3[k, 1] * x + 0.1 * rng.standard_normal(n0 + n1)
    data = JointData(y, x, 0.0, np.where(s == 0, 0.02, 1e5), s, K=3)
    r = fit_joint_offset(
        data,
        {"beta": b3, "d": 0.0, "sigma2": 0.01},
        L=1,
        iters=14000,
        burnin=1000,
        nu=None,
        seed=4,
        offset_mode="per_component",
        priors={"tau_scale": A, "d_sd": 1.0},
    )
    tau = r["tau"][0, :, 0]
    expected = A * np.tan(np.pi * np.array([0.25, 0.5, 0.75]) / 2)  # half-Cauchy quantiles
    np.testing.assert_allclose(np.quantile(tau, [0.25, 0.5, 0.75]), expected, rtol=0.25)
    z = r["delta"][0, :, 0, :] / tau[:, None]  # delta | tau ~ N(0, tau^2)
    np.testing.assert_allclose(z.std(axis=0), 1.0, rtol=0.1)


def test_numerically_singular_block_raises_a_clear_error():
    """d and delta are separated only by their priors; priors 1e16 weaker than the data fail."""
    y = np.array([1.0, 2.0, 1.5, 1.6])
    x = np.array([0.0, 1.0, 0.2, 0.7])
    s = np.array([0, 0, 1, 1])
    data = JointData(y, x, 0.0, 1e-5, s, K=1)
    start = {"beta": np.array([[1.0, 1.0]]), "sigma2": 1e-8, "tau": 1e4}
    with pytest.raises(np.linalg.LinAlgError, match="numerically singular"):
        fit_joint_offset(
            data,
            start,
            iters=5,
            nu=None,
            offset_mode="per_component",
            priors={"d_sd": 1e4, "tau_scale": 1e4},
            chains=1,
        )


def test_relabel_keeps_per_component_offsets_with_their_lines():
    beta = np.array([[12.0, -3.0], [10.0, -3.0], [11.0, -3.0]])  # order at x = 1: 1, 2, 0
    delta = np.array([[0.3, 0.1, 0.2]])
    result = {
        "beta": np.tile(beta, (1, 2, 1, 1)),
        "d": np.full((1, 2, 1), 0.5),
        "delta": np.tile(delta, (1, 2, 1, 1)),
        "sigma2": np.tile([[0.3, 0.1, 0.2], [0.6, 0.4, 0.5]], (1, 2, 1, 1)),
        "p": np.tile([[0.5, 0.2, 0.3], [0.1, 0.6, 0.3]], (1, 2, 1, 1)),
        "alloc_prob": np.zeros((4, 3)),
        "settings": {"x_pivot": 0.0},
    }
    out = relabel_by_prediction(result, x_ref=1.0)
    order = [1, 2, 0]
    np.testing.assert_array_equal(out["beta"][0, 0], beta[order])
    np.testing.assert_array_equal(out["delta"][0, 1], delta[:, order])
    d_k = (out["d"][..., None] + out["delta"])[0, 0]  # offsets follow their lines
    np.testing.assert_array_equal(d_k, 0.5 + delta[:, order])
    np.testing.assert_array_equal(out["sigma2"][0, 0, 1], np.array([0.4, 0.5, 0.6]))
    np.testing.assert_array_equal(out["p"][0, 0, 0], np.array([0.2, 0.3, 0.5]))
    assert "alloc_prob" not in out and result["delta"][0, 0, 0, 0] == 0.3  # input untouched


def test_offset_mode_and_new_prior_validation():
    rng = np.random.default_rng(1)
    x, y, s, _ = simulate(rng, n=(60, 40))
    data = JointData(y, x, 0.0, 0.02, s, K=2)
    with pytest.raises(ValueError, match="offset_mode"):
        fit_joint_offset(data, init(), iters=10, offset_mode="hierarchical")
    hier = {"iters": 10, "offset_mode": "per_component"}
    for scale in (0.0, -0.1, 1e-200, 1e-60, np.inf):  # too close to the bound on tau
        with pytest.raises(ValueError, match="tau_scale"):
            fit_joint_offset(data, init(), priors={"tau_scale": scale}, **hier)
    # The shared-offset model has no tau: its scale is not checked.
    fit_joint_offset(data, init(), iters=10, priors={"tau_scale": 1e-60}, n_jobs=1)
    with pytest.raises(ValueError, match="alpha_bg"):
        fit_joint_offset(data, init(), iters=10, priors={"alpha_bg": -1.0})
    for tau in (0.0, -0.1, 1e-200):  # 1e-200 is positive but squares to zero
        with pytest.raises(ValueError, match="tau finite"):
            fit_joint_offset(data, {**init(), "tau": tau}, iters=10, offset_mode="per_component")


# ---------------------------------------------------------------------------
# Quadratic term
# ---------------------------------------------------------------------------
CURV = np.array([0.8, 0.6])
PIVOT = 1.5


def simulate_curved(rng, n=(1200, 800), d=0.5):
    """Curved lines; the second sample covers only the top quarter of x."""
    xs, ys, ss = [], [], []
    for s, ns in enumerate(n):
        x = rng.uniform(1.0, 2.0, ns) if s == 0 else rng.uniform(1.75, 2.0, ns)
        k = rng.integers(0, 2, ns)
        y = BETA[k, 0] + BETA[k, 1] * x + CURV[k] * (x - PIVOT) ** 2 + d * s
        y = y + SIG[k] * rng.standard_normal(ns) + 0.02 * rng.standard_normal(ns)
        xs.append(x)
        ys.append(y)
        ss.append(np.full(ns, s))
    return tuple(map(np.concatenate, (xs, ys, ss)))


def test_quadratic_term_recovers_curvature_and_offset():
    rng = np.random.default_rng(8)
    x, y, s = simulate_curved(rng)
    kw = {"L": 1, "iters": 900, "burnin": 300, "chains": 2, "seed": 3, "n_jobs": 1}
    data = JointData(y, x, 0.0, 0.02, s, K=2, quadratic=True, x_pivot=PIVOT)
    assert data.P == 3 and data.X.shape == (len(y), 3)
    r = fit_joint_offset(data, init(), **kw)  # (K, 2) start: curvature starts at 0
    curv = r["beta"][..., 2]
    assert r["beta"].shape[-1] == 3
    assert np.all(np.abs(curv.mean(axis=(0, 1)) - CURV) < 4 * curv.std(axis=(0, 1)))
    d = r["d"][..., 0]
    assert abs(d.mean() - 0.5) < 4 * d.std() < 0.08
    # Straight lines cannot follow the curvature, and because the samples
    # cover different x ranges the misfit leaks into the offset.
    straight = fit_joint_offset(JointData(y, x, 0.0, 0.02, s, K=2), init(), **kw)["d"][..., 0]
    assert straight.mean() - 0.5 > 3 * straight.std()
    ds = results_to_dataset(r, ["A", "B"])
    assert ds["curvature"].dims == ("chain", "draw", "component")
    assert ds.attrs["setting_quadratic"] == 1 and ds.attrs["setting_x_pivot"] == PIVOT
    # Ordering by prediction uses the curved lines.
    flipped = {**r, "beta": r["beta"][..., ::-1, :]}
    rl = relabel_by_prediction(flipped, x_ref=1.2)
    np.testing.assert_array_equal(rl["beta"], r["beta"])
    # Convention: (intercept, slope) is the tangent line at the pivot, with
    # its intercept at x = 0; line_values adds the curvature about the pivot.
    xg = np.array([1.0, 1.5, 2.0])
    truth = BETA[:, 0] + BETA[:, 1] * xg[:, None] + CURV * (xg[:, None] - PIVOT) ** 2
    post = np.stack([ds[v].values for v in ("intercept", "slope", "curvature")], axis=-1)
    fitted = line_values(post[:, :, None], xg[:, None], ds.attrs["setting_x_pivot"])  # (C, D, 3, K)
    assert fitted.shape == (2, 600, 3, 2)
    np.testing.assert_allclose(fitted.mean(axis=(0, 1)), truth, atol=0.05)
    np.testing.assert_allclose(line_values(BETA, 1.3), BETA[:, 0] + 1.3 * BETA[:, 1])


def test_relabel_orders_by_the_curve_not_its_tangent():
    """At x_ref = 1 the tangent lines are ordered (0, 1) but the curves (1, 0)."""
    beta = np.array([[10.0, 0.0, 0.0], [10.5, 0.0, -1.0]])
    np.testing.assert_allclose(line_values(beta, 1.0, 0.0), [10.0, 9.5])
    result = {"beta": beta[None, None], "settings": {"x_pivot": 0.0}}
    np.testing.assert_array_equal(relabel_by_prediction(result, 1.0)["beta"][0, 0], beta[::-1])
    # About a pivot at x_ref the curvature vanishes there and the order stays.
    result = {"beta": beta[None, None], "settings": {"x_pivot": 1.0}}
    np.testing.assert_array_equal(relabel_by_prediction(result, 1.0)["beta"][0, 0], beta)


def test_quadratic_default_pivot_and_init_shape():
    rng = np.random.default_rng(2)
    x, y, s = simulate_curved(rng, n=(80, 60))
    data = JointData(y, x, 0.0, 0.02, s, K=2, quadratic=True)
    assert data.x_pivot == pytest.approx(x.mean())
    np.testing.assert_allclose(data.X[:, 2], (x - x.mean()) ** 2)
    with pytest.raises(ValueError, match=r"shape \(2, 3\)"):
        fit_joint_offset(data, {"beta": np.zeros((2, 4))}, iters=10)


# ---------------------------------------------------------------------------
# All extensions together
# ---------------------------------------------------------------------------
def test_all_extensions_together_are_reproducible_and_temper():
    """Background + per-component offsets + quadratic + truncation + x-errors, tempered."""
    rng = np.random.default_rng(12)
    x, y, s = simulate_curved(rng, n=(500, 400))
    is_bg = rng.random(len(y)) < 0.1
    y = np.where(is_bg, rng.uniform(*BOX, len(y)), y)
    data = JointData(
        y,
        x,
        0.02,
        0.02,
        s,
        K=2,
        background=BOX,
        bounds=np.broadcast_to(BOX, (len(y), 2, 2)),
        quadratic=True,
        x_pivot=PIVOT,
    )
    kw = {"L": 2, "t_max": 1.5, "iters": 300, "burnin": 100, "chains": 2, "n_jobs": 1}
    kw.update(offset_mode="per_component", priors={"tau_scale": 0.05})
    a = fit_joint_offset(data, init(), seed=7, **kw)
    b = fit_joint_offset(data, init(), seed=7, **kw)
    for key in ("beta", "d", "delta", "tau", "sigma2", "p", "p_bg", "log_lik"):
        np.testing.assert_array_equal(a[key], b[key])
        assert np.all(np.isfinite(a[key]))
    assert a["delta"].shape == (2, 200, 1, 2) and a["tau"].shape == (2, 200, 1)
    assert np.all((a["swap_rates"] >= 0) & (a["swap_rates"] <= 1))
    d_k = (a["d"][..., None] + a["delta"])[:, :, 0, :]
    assert np.all(np.abs(d_k.mean(axis=(0, 1)) - 0.5) < 0.15)
    # A stored draw (with its delta, curvature and background weight) reproduces log_lik.
    draw = {key: a[key][0, 5] for key in ("beta", "d", "delta", "sigma2", "p", "p_bg")}
    assert joint_marginal_loglik(data, draw, 5.0) == pytest.approx(a["log_lik"][0, 5], rel=1e-12)
    ds = results_to_dataset(a, ["A", "B"])
    for var in ("curvature", "p_background", "delta", "d_component", "tau", "acceptance_tau"):
        assert var in ds


# ---------------------------------------------------------------------------
# Weight groups (mixing proportions that depend on x)
# ---------------------------------------------------------------------------
def simulate_partial_lines(rng, n=(2500, 1500), d=0.5):
    """Line 0 exists only at x < 1.5, line 1 only at x > 1.4, plus 10% background."""
    xs, ys, ss, ks = [], [], [], []
    for s, ns in enumerate(n):
        k = rng.integers(0, 2, ns)
        x = np.where(k == 0, rng.uniform(1.0, 1.5, ns), rng.uniform(1.4, 2.0, ns))
        y = BETA[k, 0] + BETA[k, 1] * x + d * s + SIG[k] * rng.standard_normal(ns)
        bg = rng.random(ns) < 0.1
        x = np.where(bg, rng.uniform(1.0, 2.0, ns), x)
        y = np.where(bg, rng.uniform(*BOX, ns), y)
        xs.append(x)
        ys.append(y)
        ss.append(np.full(ns, s))
        ks.append(np.where(bg, 2, k))
    return tuple(map(np.concatenate, (xs, ys, ss, ks)))


def test_x_bin_groups():
    x = np.array([0.5, 1.0, 1.2, 1.5, 9.0])
    s = np.array([0, 0, 1, 1, 1])
    np.testing.assert_array_equal(x_bin_groups(x, s, [1.0, 1.5]), [0, 1, 4, 5, 5])
    with pytest.raises(ValueError, match="increasing"):
        x_bin_groups(x, s, [1.5, 1.0])
    with pytest.raises(ValueError, match="weight_group"):
        JointData(x, x, 0.0, 0.1, s, K=2, weight_group=np.array([0, 1, -1, 0, 0]))
    with pytest.raises(ValueError, match="weight_group"):
        JointData(x, x, 0.0, 0.1, s, K=2, weight_group=np.zeros(5))


def test_weight_groups_let_a_line_exist_over_part_of_x():
    rng = np.random.default_rng(21)
    x, y, s, k_true = simulate_partial_lines(rng)
    kw = {"L": 1, "iters": 600, "burnin": 200, "chains": 2, "seed": 5, "n_jobs": 1}
    box = {"background": BOX, "bounds": np.broadcast_to(BOX, (len(y), 2, 2))}
    edges = np.arange(1.1, 2.0, 0.1)  # 10 bins of x per sample
    data = JointData(y, x, 0.0, 0.02, s, K=2, weight_group=x_bin_groups(x, s, edges), **box)
    assert data.G == 20 and data.grouped
    r = fit_joint_offset(data, init(), **kw)
    assert r["p"].shape == (2, 400, 20, 2) and r["p_bg"].shape == (2, 400, 20)
    np.testing.assert_allclose(r["p"].sum(axis=-1) + r["p_bg"], 1.0)
    d = r["d"][..., 0]
    assert abs(d.mean() - 0.5) < 4 * d.std() < 0.08
    p = r["p"].mean(axis=(0, 1)).reshape(2, 10, 2)  # (sample, bin, line)
    assert np.all(p[:, :3, 0] > 0.8) and np.all(p[:, :3, 1] < 0.05)  # x < 1.3: line 0 only
    assert np.all(p[:, 6:, 1] > 0.8) and np.all(p[:, 6:, 0] < 0.05)  # x > 1.6: line 1 only
    p_bg = r["p_bg"].mean(axis=(0, 1))  # per bin (150-250 stars each)
    assert abs(p_bg.mean() - 0.1) < 0.02 and np.all(np.abs(p_bg - 0.1) < 0.1)
    alloc = np.argmax(r["alloc_prob"], axis=1)
    assert np.mean(alloc == k_true) > 0.95
    # One weight per sample would give line 0 half of the stars at every x:
    # the fit is much worse where only one line exists.
    flat = fit_joint_offset(JointData(y, x, 0.0, 0.02, s, K=2, **box), init(), **kw)
    assert r["log_lik"].mean() - flat["log_lik"].mean() > 500
    # A stored draw reproduces its log-likelihood; the dataset names the dimension.
    draw = {key: r[key][0, -1] for key in ("beta", "d", "sigma2", "p", "p_bg")}
    assert joint_marginal_loglik(data, draw, 5.0) == pytest.approx(r["log_lik"][0, -1], rel=1e-12)
    ds = results_to_dataset(r, ["A", "B"])
    assert ds["p"].dims == ("chain", "draw", "weight_group", "component")
    assert ds["p_background"].dims == ("chain", "draw", "weight_group")
    assert ds["sigma2"].dims == ("chain", "draw", "sample", "component")
    assert ds.attrs["setting_weight_groups"] == 20
    assert results_to_dataset(flat, ["A", "B"]).attrs["setting_weight_groups"] == 0
