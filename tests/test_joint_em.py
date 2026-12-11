"""multiline.joint_em: EM point estimates of the joint model (starts, model comparison)."""

import numpy as np
import pytest

from multiline.joint import JointData, joint_marginal_loglik, x_bin_groups
from multiline.joint_em import (
    fit_joint_em,
    held_out_loglik,
    joint_em_n_parameters,
    quantile_start,
)

BETA = np.array([[14.0, -3.0], [16.0, -3.5]])
SIG = np.array([0.10, 0.15])
BOX = (6.0, 14.0)


def simulate(rng, n=(1500, 1000), d=0.5, sigma_y=0.0):
    xs, ys, ss = [], [], []
    for s, ns in enumerate(n):
        x = rng.uniform(1.0, 2.0, ns)
        k = rng.integers(0, 2, ns)
        y = BETA[k, 0] + BETA[k, 1] * x + d * s + SIG[k] * rng.standard_normal(ns)
        y = y + sigma_y * rng.standard_normal(ns)
        xs.append(x)
        ys.append(y)
        ss.append(np.full(ns, s))
    return tuple(map(np.concatenate, (xs, ys, ss)))


def start():
    return {"beta": BETA + np.array([[0.15, 0.1], [-0.15, -0.1]]), "d": 0.3, "sigma2": 0.05}


@pytest.mark.parametrize("nu", [None, 5.0])
def test_em_recovers_lines_and_offset_and_increases_the_likelihood(nu):
    """Without measurement errors or truncation the M-step is exact: EM is monotone."""
    rng = np.random.default_rng(1)
    x, y, s = simulate(rng)
    data = JointData(y, x, 0.0, 0.0, s, K=2)
    fit = fit_joint_em(data, start(), nu=nu, tol=1e-8)
    assert fit["converged"] and np.all(np.diff(fit["trace"]) > -1e-7)
    np.testing.assert_allclose(fit["beta"], BETA, atol=0.08)
    assert abs(fit["d"][0] - 0.5) < 0.02
    scale = 1.0 if nu is None else 0.85  # the t scale is below the Gaussian sd
    np.testing.assert_allclose(np.sqrt(fit["sigma2"]), np.tile(SIG * scale, (2, 1)), rtol=0.2)
    np.testing.assert_allclose(fit["p"], 0.5, atol=0.05)
    state = {key: fit[key] for key in ("beta", "d", "sigma2", "p")}
    assert fit["log_lik"] == pytest.approx(joint_marginal_loglik(data, state, nu), rel=1e-12)
    assert fit["resp"].shape == (len(y), 2)
    np.testing.assert_allclose(fit["resp"].sum(axis=1), 1.0)


def test_em_with_errors_background_truncation_and_weight_groups():
    """Line 0 only at x < 1.5, line 1 only at x > 1.4, 10% background, heteroscedastic errors."""
    rng = np.random.default_rng(3)
    xs, ys, ss = [], [], []
    for s, ns in enumerate((3000, 2000)):
        k = rng.integers(0, 2, ns)
        x = np.where(k == 0, rng.uniform(1.0, 1.5, ns), rng.uniform(1.4, 2.0, ns))
        y = BETA[k, 0] + BETA[k, 1] * x + 0.5 * s + SIG[k] * rng.standard_normal(ns)
        bg = rng.random(ns) < 0.1
        xs.append(np.where(bg, rng.uniform(1.0, 2.0, ns), x))
        ys.append(np.where(bg, rng.uniform(*BOX, ns), y))
        ss.append(np.full(ns, s))
    x, y, s = map(np.concatenate, (xs, ys, ss))
    sy = rng.uniform(0.02, 0.08, len(y))
    groups = x_bin_groups(x, s, np.arange(1.1, 2.0, 0.1))
    data = JointData(
        y,
        x,
        0.0,
        sy,
        s,
        K=2,
        background=BOX,
        bounds=np.broadcast_to(BOX, (len(y), 2, 2)),
        weight_group=groups,
    )
    fit = fit_joint_em(data, start(), tol=1e-6)
    assert fit["converged"]
    np.testing.assert_allclose(fit["beta"], BETA, atol=0.1)
    assert abs(fit["d"][0] - 0.5) < 0.02
    assert fit["p"].shape == (20, 2) and fit["p_bg"].shape == (20,)
    np.testing.assert_allclose(fit["p"].sum(axis=1) + fit["p_bg"], 1.0)
    p = fit["p"].reshape(2, 10, 2)
    assert np.all(p[:, :3, 0] > 0.8) and np.all(p[:, 6:, 1] > 0.8)
    assert abs(fit["p_bg"].mean() - 0.1) < 0.03
    # The returned estimate is the best iterate, scored with the exact likelihood.
    assert fit["log_lik"] == pytest.approx(fit["trace"].max())
    assert fit["log_lik"] == pytest.approx(held_out_loglik(data, fit), rel=1e-12)
    assert joint_em_n_parameters(data) == 2 * 2 + 1 + 2 * 2 + 20 * 2
    assert joint_em_n_parameters(data, "shared") == 2 * 2 + 1 + 2 + 20 * 2


def test_quadratic_shared_scatter_and_parameter_count():
    rng = np.random.default_rng(5)
    x, y, s = simulate(rng, sigma_y=0.02)
    curv = np.array([0.8, 0.6])
    k = np.argmin(np.abs(y[:, None] - (BETA[:, 0] + BETA[:, 1] * x[:, None] + 0.5 * s[:, None])), 1)
    y = y + curv[k] * (x - 1.5) ** 2
    data = JointData(y, x, 0.0, 0.02, s, K=2, quadratic=True, x_pivot=1.5)
    fit = fit_joint_em(data, start(), sigma_mode="shared", tol=1e-6)  # (K, 2) start is padded
    assert fit["beta"].shape == (2, 3)
    np.testing.assert_allclose(fit["beta"][:, 2], curv, atol=0.1)
    np.testing.assert_array_equal(fit["sigma2"][0], fit["sigma2"][1])
    assert joint_em_n_parameters(data, "shared") == 2 * 3 + 1 + 2 + 2 * 1
    assert joint_em_n_parameters(JointData(y, x, 0.0, 0.02, s, K=2)) == 4 + 1 + 4 + 2


def test_quantile_start_and_input_checks():
    rng = np.random.default_rng(7)
    x, y, s = simulate(rng, n=(400, 300))
    data = JointData(y, x, 0.0, 0.0, s, K=2)
    st = quantile_start(data, -3.2)
    assert st["beta"].shape == (2, 2) and np.all(st["beta"][:, 1] == -3.2)
    assert np.all(np.diff(st["beta"][:, 0]) > 0) and st["sigma2"].shape == (2,)
    assert abs(st["d"][0] - 0.5) < 0.2  # difference of the samples' medians
    jit = quantile_start(data, -3.2, np.random.default_rng(0), jitter=1.0)
    assert not np.allclose(jit["beta"], st["beta"])
    fit = fit_joint_em(data, st)
    assert abs(fit["d"][0] - 0.5) < 0.03
    with pytest.raises(ValueError, match="sigma_mode"):
        fit_joint_em(data, st, sigma_mode="other")
    with pytest.raises(ValueError, match="shape"):
        fit_joint_em(data, {"beta": np.zeros((3, 2))})
    with pytest.raises(FloatingPointError, match="starting point"):
        fit_joint_em(data, {"beta": np.full((2, 2), np.nan)})


def test_every_update_is_scored_and_the_iteration_count_is_the_number_of_updates():
    rng = np.random.default_rng(11)
    x, y, s = simulate(rng, n=(400, 300))
    data = JointData(y, x, 0.0, 0.0, s, K=2)
    one = fit_joint_em(data, start(), max_iter=1, tol=1e-8)
    # One update from a poor start improves the likelihood and is returned.
    assert one["n_iter"] == 1 and len(one["trace"]) == 2
    assert one["trace"][1] > one["trace"][0] and one["log_lik"] == one["trace"][1]
    assert not one["converged"] and not one["stalled"]
    assert not np.allclose(one["beta"], start()["beta"])
    none = fit_joint_em(data, start(), max_iter=0)
    assert none["n_iter"] == 0 and none["log_lik"] == none["trace"][0]
    np.testing.assert_array_equal(none["beta"], start()["beta"])


def test_a_drop_larger_than_the_tolerance_is_stalled_not_converged(monkeypatch):
    """An update that lowers the likelihood ends the run; the best iterate is returned."""
    import multiline.joint_em as em

    rng = np.random.default_rng(13)
    x, y, s = simulate(rng, n=(400, 300))
    data = JointData(y, x, 0.0, 0.0, s, K=2)
    real = em._m_step
    calls = []

    def bad_third_step(data, state, *args):
        calls.append(1)
        new = real(data, state, *args)
        if len(calls) == 3:  # push the lines away: the likelihood drops
            new["beta"] = new["beta"] + np.array([[1.0, 0.0], [-1.0, 0.0]])
        return new

    monkeypatch.setattr(em, "_m_step", bad_third_step)
    fit = fit_joint_em(data, start(), tol=1e-8)
    assert fit["stalled"] and not fit["converged"] and fit["n_iter"] == 3
    assert fit["trace"][3] < fit["trace"][2] == fit["log_lik"]


def test_parameter_count_skips_empty_weight_groups():
    rng = np.random.default_rng(17)
    x, y, s = simulate(rng, n=(400, 300))
    groups = np.where(s == 0, 0, 2)  # group 1 holds no observation
    data = JointData(y, x, 0.0, 0.0, s, K=2, weight_group=groups)
    assert data.G == 3
    assert joint_em_n_parameters(data) == 2 * 2 + 1 + 2 * 2 + 2 * 1
    fit = fit_joint_em(data, start())
    assert fit["p"].shape == (3, 2)
    np.testing.assert_allclose(fit["p"][1], 0.5)  # an empty group gets equal weights


def test_x_errors_and_invalid_starting_values_are_rejected():
    rng = np.random.default_rng(19)
    x, y, s = simulate(rng, n=(200, 150))
    with pytest.raises(ValueError, match="errors in x"):
        fit_joint_em(JointData(y, x, 0.05, 0.1, s, K=2), start())
    data = JointData(y, x, 0.0, 0.2, s, K=2)
    # A negative intrinsic variance can leave the total variance positive: still invalid.
    for bad in (-0.01, 0.0, np.nan):
        with pytest.raises(ValueError, match="sigma2"):
            fit_joint_em(data, {**start(), "sigma2": bad}, max_iter=0)
    for bad in ([0.5, -0.5], [1.0, 0.0], [np.nan, 1.0]):
        with pytest.raises(ValueError, match="init p "):
            fit_joint_em(data, {**start(), "p": bad}, max_iter=0)
    box = (0.0, 30.0)
    with_bg = JointData(
        y, x, 0.0, 0.2, s, K=2, background=box, bounds=np.broadcast_to(box, (len(y), 2, 2))
    )
    for bad in (0.0, 1.0, -0.1, np.nan):
        with pytest.raises(ValueError, match="p_bg"):
            fit_joint_em(with_bg, {**start(), "p_bg": bad}, max_iter=0)
    ok = fit_joint_em(with_bg, {**start(), "p_bg": 0.1, "p": [2.0, 1.0]}, max_iter=0)
    np.testing.assert_allclose(ok["p_bg"], 0.1)
    np.testing.assert_allclose(ok["p"], np.tile([0.6, 0.3], (2, 1)))


def test_a_tight_prior_is_part_of_the_objective():
    """The stopping rule uses the penalized objective the M-step increases.

    Starting at the maximum-likelihood estimate with a tight offset prior
    centered elsewhere, the first update lowers the likelihood and raises the
    objective. The run must follow the prior, not stop at the start.
    """
    rng = np.random.default_rng(17)
    x, y, s = simulate(rng, n=(400, 300))
    data = JointData(y, x, 0.0, 0.0, s, K=2)
    ml = fit_joint_em(data, start(), tol=1e-9, max_iter=2000)
    init = {k: ml[k] for k in ("beta", "d", "sigma2", "p")}
    pulled = fit_joint_em(data, init, priors={"d0": 0.0, "d_sd": 0.01}, tol=1e-9, max_iter=2000)
    assert pulled["converged"] and not pulled["stalled"] and pulled["n_iter"] > 1
    assert pulled["d"][0] < ml["d"][0] - 0.05  # moved toward the prior mean
    assert pulled["log_lik"] < ml["log_lik"]  # at a cost in likelihood
    assert pulled["objective"] < pulled["log_lik"]  # the prior term is negative
    # With the default (weak) priors the objective and the likelihood agree closely.
    assert abs(ml["objective"] - ml["log_lik"]) < 1.0


def test_scatter_update_does_not_overshoot_with_unequal_measurement_errors():
    """The fixed-point scatter step is halved until it improves the fit.

    Two residuals of +-sqrt(0.5) without measurement error and 16 zero
    residuals with measurement variance 1, per sample, starting at scatter 1:
    the full step is negative (clipped to the floor), which lowers the
    likelihood. The update must move to a smaller scatter that raises it.
    """
    res = np.concatenate([[np.sqrt(0.5), -np.sqrt(0.5)], np.zeros(16)])
    sy = np.concatenate([[0.0, 0.0], np.ones(16)])
    x = np.concatenate([[1.0, 1.0], np.linspace(0.0, 2.0, 16)])
    data = JointData(
        np.tile(res, 2), np.tile(x, 2), 0.0, np.tile(sy, 2), np.repeat([0, 1], 18), K=1
    )
    init = {"beta": np.zeros((1, 2)), "sigma2": np.ones(1), "d": 0.0}
    one = fit_joint_em(data, init, nu=None, max_iter=1, tol=1e-12)
    assert not one["stalled"] and one["trace"][1] > one["trace"][0]
    assert np.all(one["sigma2"] < 1.0) and np.all(one["sigma2"] > 1e-3)
    fit = fit_joint_em(data, init, nu=None, max_iter=500, tol=1e-10)
    assert fit["converged"] and not fit["stalled"]
    assert np.all(np.diff(fit["trace"]) > -1e-9)


def test_starting_scatter_below_the_floor_is_raised_to_it():
    """No returned scatter is below sigma2_floor, whatever the start."""
    res = np.concatenate([[np.sqrt(0.5), -np.sqrt(0.5)], np.zeros(16)])
    sy = np.concatenate([[0.0, 0.0], np.ones(16)])
    x = np.concatenate([[1.0, 1.0], np.linspace(0.0, 2.0, 16)])
    data = JointData(
        np.tile(res, 2), np.tile(x, 2), 0.0, np.tile(sy, 2), np.repeat([0, 1], 18), K=1
    )
    init = {"beta": np.zeros((1, 2)), "sigma2": np.full(1, 1e-9), "d": 0.0}
    for max_iter in (0, 1, 50):
        fit = fit_joint_em(data, init, nu=None, max_iter=max_iter, sigma2_floor=1e-3)
        assert np.all(fit["sigma2"] >= 1e-3)
