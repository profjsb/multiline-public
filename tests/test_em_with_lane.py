"""
Test suite for em_with_lane module.

Tests the robust EM implementation with:
1. Student-t errors
2. Measurement errors in both coordinates
3. Multiple random starts
4. Intrinsic variance floor handling
"""

import numpy as np
import pytest

from multiline.em_with_lane import run_em_robust, run_em_with_errors


@pytest.fixture
def simple_data():
    """Create simple synthetic data for testing."""
    np.random.seed(42)

    # Generate data from two linear relationships
    n1, n2 = 50, 50
    n = n1 + n2

    # True parameters
    a_true = np.array([1.0, 3.0])
    b_true = np.array([0.5, -0.5])
    sigma_true = np.array([0.1, 0.15])
    p_true = np.array([0.5, 0.5])

    # Generate data
    x = np.concatenate([np.random.uniform(0, 5, n1), np.random.uniform(0, 5, n2)])
    component = np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)])

    y = np.zeros(n)
    for k in range(2):
        mask = component == k
        y[mask] = a_true[k] + b_true[k] * x[mask] + np.random.normal(0, sigma_true[k], mask.sum())

    return {
        "x": x,
        "y": y,
        "component": component,
        "a_true": a_true,
        "b_true": b_true,
        "sigma_true": sigma_true,
        "p_true": p_true,
        "K": 2,
        "n": n,
    }


@pytest.fixture
def data_with_errors():
    """Create data with measurement errors."""
    np.random.seed(123)

    n = 100
    K = 2

    # True values
    x_true = np.random.uniform(0, 10, n)
    a_true = np.array([1.0, 3.0])
    b_true = np.array([0.5, -0.5])
    sigma_intrinsic_true = np.array([0.1, 0.15])

    # Generate component assignments
    component = np.random.choice(K, n, p=[0.6, 0.4])

    # Generate true y values
    y_true = np.array(
        [
            a_true[k] + b_true[k] * x_true[i] + np.random.normal(0, sigma_intrinsic_true[k])
            for i, k in enumerate(component)
        ]
    )

    # Add measurement errors
    sigma_x = np.random.uniform(0.01, 0.05, n)
    sigma_y = np.random.uniform(0.02, 0.1, n)

    x_obs = x_true + np.random.normal(0, sigma_x)
    y_obs = y_true + np.random.normal(0, sigma_y)

    return {
        "x_obs": x_obs,
        "y_obs": y_obs,
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
        "x_true": x_true,
        "y_true": y_true,
        "component": component,
        "a_true": a_true,
        "b_true": b_true,
        "sigma_intrinsic_true": sigma_intrinsic_true,
        "K": K,
        "n": n,
    }


class TestRunEMRobust:
    """Test run_em_robust with multiple random starts."""

    def test_basic_run(self, simple_data):
        """Test basic run with default parameters."""
        # Create small measurement errors (required by run_em_robust)
        n = simple_data["n"]
        sigma_x = np.full(n, 0.001)  # Tiny measurement errors
        sigma_y = np.full(n, 0.001)

        result = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            K=simple_data["K"],
            nu=5.0,
            n_starts=3,
            maxiter=100,
            verbose=False,
        )

        # Check output structure
        assert "beta" in result
        assert "sigma2" in result
        assert "p" in result
        assert "resp" in result
        assert "log_likelihood" in result

        # Check shapes
        assert result["beta"].shape == (simple_data["K"], 2)  # (K, 2) for intercept + slope
        assert result["sigma2"].shape == (simple_data["K"],)
        assert result["p"].shape == (simple_data["K"],)
        assert result["resp"].shape == (simple_data["n"], simple_data["K"])

        # Check valid ranges
        assert np.all(result["sigma2"] > 0), "Variances must be positive"
        assert np.allclose(result["p"].sum(), 1.0), "Mixing proportions must sum to 1"
        assert np.all(result["p"] > 0) and np.all(result["p"] < 1), (
            "Mixing proportions must be in (0, 1)"
        )
        assert np.allclose(result["resp"].sum(axis=1), 1.0), "Responsibilities must sum to 1"

    def test_multiple_starts_finds_better_solution(self, simple_data):
        """Test that multiple starts improve likelihood."""
        n = simple_data["n"]
        sigma_x = np.full(n, 0.001)
        sigma_y = np.full(n, 0.001)

        result_1_start = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            K=simple_data["K"],
            nu=5.0,
            n_starts=1,
            maxiter=100,
            verbose=False,
        )

        result_5_starts = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            K=simple_data["K"],
            nu=5.0,
            n_starts=5,
            maxiter=100,
            verbose=False,
        )

        # Multiple starts should find at least as good a solution
        assert result_5_starts["log_likelihood"] >= result_1_start["log_likelihood"] - 1e-6

    def test_parameter_recovery(self, simple_data):
        """Test that EM recovers true parameters reasonably well."""
        n = simple_data["n"]
        sigma_x = np.full(n, 0.001)
        sigma_y = np.full(n, 0.001)

        result = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            K=simple_data["K"],
            nu=5.0,
            n_starts=5,
            maxiter=200,
            verbose=False,
        )

        # Sort by intercept to match true component order
        order = np.argsort(result["beta"][:, 0])
        a_est = result["beta"][order, 0]
        b_est = result["beta"][order, 1]
        sigma_est = np.sqrt(result["sigma2"][order])
        p_est = result["p"][order]

        # Check parameter recovery (within reasonable tolerance)
        np.testing.assert_allclose(a_est, simple_data["a_true"], atol=0.2)
        np.testing.assert_allclose(b_est, simple_data["b_true"], atol=0.2)
        np.testing.assert_allclose(sigma_est, simple_data["sigma_true"], atol=0.1)
        np.testing.assert_allclose(p_est, simple_data["p_true"], atol=0.15)


class TestRunEMWithErrors:
    """Test run_em_with_errors handling measurement errors."""

    def test_basic_run_with_errors(self, data_with_errors):
        """Test basic run with measurement errors."""
        result = run_em_with_errors(
            y_obs=data_with_errors["y_obs"],
            x_obs=data_with_errors["x_obs"],
            sigma_x=data_with_errors["sigma_x"],
            sigma_y=data_with_errors["sigma_y"],
            K=data_with_errors["K"],
            nu=5.0,
            maxiter=100,
            verbose=False,
        )

        # Check output structure
        assert "beta" in result
        assert "sigma2" in result
        assert "p" in result
        assert "resp" in result

        # Check shapes
        assert result["beta"].shape == (data_with_errors["K"], 2)
        assert result["sigma2"].shape == (data_with_errors["K"],)
        assert result["p"].shape == (data_with_errors["K"],)
        assert result["resp"].shape == (data_with_errors["n"], data_with_errors["K"])

        # Check valid ranges
        assert np.all(result["sigma2"] > 0), "Intrinsic variances must be positive"
        assert np.allclose(result["p"].sum(), 1.0), "Mixing proportions must sum to 1"

    def test_errors_vs_no_errors(self, data_with_errors):
        """Test that including measurement errors changes the fit appropriately."""
        # Run without measurement errors (treating sigma as intrinsic variance)
        result_no_errors = run_em_with_errors(
            y_obs=data_with_errors["y_obs"],
            x_obs=data_with_errors["x_obs"],
            sigma_x=None,
            sigma_y=None,
            K=data_with_errors["K"],
            nu=5.0,
            maxiter=100,
            verbose=False,
        )

        # Run with measurement errors
        result_with_errors = run_em_with_errors(
            y_obs=data_with_errors["y_obs"],
            x_obs=data_with_errors["x_obs"],
            sigma_x=data_with_errors["sigma_x"],
            sigma_y=data_with_errors["sigma_y"],
            K=data_with_errors["K"],
            nu=5.0,
            maxiter=100,
            verbose=False,
        )

        # With measurement errors accounted for, intrinsic variance should be smaller
        # (since some variance is attributed to measurement error)
        assert np.mean(result_with_errors["sigma2"]) < np.mean(result_no_errors["sigma2"])

    def test_intrinsic_variance_floor(self, data_with_errors):
        """Test that intrinsic variance floor is applied correctly."""
        # Create data where measurement errors are very large relative to intrinsic scatter
        y_obs = data_with_errors["y_obs"]
        x_obs = data_with_errors["x_obs"]
        # Make measurement errors much larger than intrinsic scatter
        sigma_x = np.full(data_with_errors["n"], 0.5)
        sigma_y = np.full(data_with_errors["n"], 1.0)

        result = run_em_with_errors(
            y_obs=y_obs,
            x_obs=x_obs,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            K=data_with_errors["K"],
            nu=5.0,
            maxiter=100,
            verbose=False,
        )

        # Even with large measurement errors, intrinsic variance should be floored at 1e-4
        assert np.all(result["sigma2"] >= 1e-4), "Intrinsic variance should be floored at 1e-4"


class TestStudentTRobustness:
    """Test Student-t error model for robustness to outliers."""

    def test_robustness_to_outliers(self, simple_data):
        """Test that Student-t is robust to outliers."""
        # Add outliers
        y_with_outliers = simple_data["y"].copy()
        n_outliers = 5
        outlier_indices = np.random.choice(len(y_with_outliers), n_outliers, replace=False)
        y_with_outliers[outlier_indices] += np.random.normal(0, 5, n_outliers)  # Large outliers

        # Fit with Student-t (nu=5, moderately heavy tails)
        result_robust = run_em_robust(
            y_obs=y_with_outliers,
            x_obs=simple_data["x"],
            sigma_x=None,
            sigma_y=None,
            K=simple_data["K"],
            nu=5.0,  # Heavy tails
            n_starts=3,
            maxiter=200,
            verbose=False,
        )

        # Fit with Gaussian (nu=large, light tails)
        result_gaussian = run_em_robust(
            y_obs=y_with_outliers,
            x_obs=simple_data["x"],
            sigma_x=None,
            sigma_y=None,
            K=simple_data["K"],
            nu=1000.0,  # Approximately Gaussian
            n_starts=3,
            maxiter=200,
            verbose=False,
        )

        # Student-t should give outliers low responsibility (downweight them)
        # Gaussian should give outliers higher responsibility
        # Check that Student-t assigns lower max responsibility to outliers
        resp_outliers_robust = result_robust["resp"][outlier_indices, :].max(axis=1)
        resp_outliers_gaussian = result_gaussian["resp"][outlier_indices, :].max(axis=1)

        # At least some outliers should have lower responsibility with Student-t
        assert np.mean(resp_outliers_robust) < np.mean(resp_outliers_gaussian) + 0.1


class TestConvergence:
    """Test EM convergence behavior."""

    def test_likelihood_increases(self, simple_data):
        """Test that log-likelihood is non-decreasing (EM property)."""
        # We can't easily test this without modifying the function to return iteration history
        # But we can test that EM converges to a reasonable solution
        result = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=None,
            sigma_y=None,
            K=simple_data["K"],
            nu=5.0,
            n_starts=1,
            maxiter=500,
            verbose=False,
        )

        # Check that final log-likelihood is finite and reasonable
        assert np.isfinite(result["log_likelihood"])
        assert result["log_likelihood"] > -1e6  # Shouldn't be pathologically bad

    def test_maxiter_respected(self, simple_data):
        """Test that maxiter parameter is respected."""
        # This would require modifying the function to return iteration count
        # For now, just check that it runs successfully with different maxiter
        result_10 = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=None,
            sigma_y=None,
            K=simple_data["K"],
            nu=5.0,
            n_starts=1,
            maxiter=10,
            verbose=False,
        )

        result_100 = run_em_robust(
            y_obs=simple_data["y"],
            x_obs=simple_data["x"],
            sigma_x=None,
            sigma_y=None,
            K=simple_data["K"],
            nu=5.0,
            n_starts=1,
            maxiter=100,
            verbose=False,
        )

        # More iterations should give better or equal likelihood
        assert result_100["log_likelihood"] >= result_10["log_likelihood"] - 1e-6


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_component(self):
        """Test with K=1 (single component, no mixture)."""
        np.random.seed(42)
        n = 50
        x = np.random.uniform(0, 10, n)
        y = 2.0 + 0.5 * x + np.random.normal(0, 0.1, n)

        result = run_em_robust(
            y_obs=y,
            x_obs=x,
            sigma_x=None,
            sigma_y=None,
            K=1,
            nu=5.0,
            n_starts=1,
            maxiter=100,
            verbose=False,
        )

        # Should return valid results for K=1
        assert result["beta"].shape == (1, 2)
        assert result["p"].shape == (1,)
        assert np.allclose(result["p"], [1.0])  # Only one component

    def test_very_small_dataset(self):
        """Test with very small dataset."""
        np.random.seed(42)
        n = 10  # Very small
        K = 2
        x = np.random.uniform(0, 10, n)
        y = np.where(x < 5, 1.0 + 0.5 * x, 3.0 - 0.5 * x) + np.random.normal(0, 0.1, n)

        # Should still run without crashing
        result = run_em_robust(
            y_obs=y,
            x_obs=x,
            sigma_x=None,
            sigma_y=None,
            K=K,
            nu=5.0,
            n_starts=2,
            maxiter=50,
            verbose=False,
        )

        assert result["beta"].shape == (K, 2)
        assert np.all(np.isfinite(result["beta"]))


class TestBroadcastingFix:
    """Regression tests for broadcasting fix in e_step_gaussian and e_step_student.

    Tests for the fix to PR 57 where gating + background components caused
    shape mismatch errors when concatenating log-probabilities.
    Issue: logp_bg was (1, 1) but needed to be (n, 1) to concatenate with logp (n, K).
    """

    def test_e_step_gaussian_with_gating_and_background(self):
        """Test e_step_gaussian with both gating and background component."""
        from multiline.em_with_lane import e_step_gaussian

        np.random.seed(42)
        n, K = 100, 3

        # Create synthetic data
        X = np.column_stack([np.ones(n), np.linspace(0, 10, n)])
        beta = np.array([[1.0, 0.5], [2.0, -0.3], [0.5, 0.8]])
        sigma2 = np.array([0.1, 0.15, 0.12])
        p = np.array([0.3, 0.05, 0.4, 0.25])  # K+1 including background

        y = X @ beta.T[:, 0]  # Dummy y

        # Define gating function that restricts components to x ranges
        def gate_fn(x):
            """All-ones gating for simplicity."""
            return np.ones_like(x)

        # This should not raise shape mismatch error
        resp, log_resp, mu, tau = e_step_gaussian(
            y=y,
            X=X,
            beta=beta,
            sigma2=sigma2,
            p=p,
            temperature=1.0,
            background={"type": "uniform", "y_min": -1.0, "y_max": 1.0},
            gate_fn=gate_fn,
        )

        # Check shapes
        assert resp.shape == (n, K + 1), f"Expected (n, K+1) but got {resp.shape}"
        assert log_resp.shape == (n, K + 1)
        assert mu.shape == (n, K)
        assert tau.shape == (n, K + 1)

        # Check responsibilities sum to 1
        assert np.allclose(resp.sum(axis=1), 1.0)

    def test_e_step_student_with_gating_and_background(self):
        """Test e_step_student with both gating and background component."""
        from multiline.em_with_lane import e_step_student

        np.random.seed(42)
        n, K = 100, 3

        # Create synthetic data
        X = np.column_stack([np.ones(n), np.linspace(0, 10, n)])
        beta = np.array([[1.0, 0.5], [2.0, -0.3], [0.5, 0.8]])
        sigma2 = np.array([0.1, 0.15, 0.12])
        p = np.array([0.3, 0.05, 0.4, 0.25])  # K+1 including background

        y = X @ beta.T[:, 0]  # Dummy y

        # Define gating function
        def gate_fn(x):
            """All-ones gating for simplicity."""
            return np.ones_like(x)

        # This should not raise shape mismatch error
        resp, log_resp, mu, tau = e_step_student(
            y=y,
            X=X,
            beta=beta,
            sigma2=sigma2,
            p=p,
            nu=5.0,
            temperature=1.0,
            background={"type": "uniform", "y_min": -1.0, "y_max": 1.0},
            gate_fn=gate_fn,
        )

        # Check shapes
        assert resp.shape == (n, K + 1), f"Expected (n, K+1) but got {resp.shape}"
        assert log_resp.shape == (n, K + 1)
        assert mu.shape == (n, K)
        assert tau.shape == (n, K + 1)

        # Check responsibilities sum to 1
        assert np.allclose(resp.sum(axis=1), 1.0)

    def test_e_step_student_with_errors_no_gating(self):
        """Test e_step_student_with_errors without gating (baseline)."""
        from multiline.em_with_lane import e_step_student_with_errors

        np.random.seed(42)
        n, K = 50, 2

        # Create synthetic data with measurement errors
        x_obs = np.linspace(0, 10, n)
        y_obs = 1.0 + 0.5 * x_obs + np.random.normal(0, 0.1, n)
        sigma_x = np.ones(n) * 0.05
        sigma_y = np.ones(n) * 0.08

        beta = np.array([[1.0, 0.5], [2.0, -0.3]])
        sigma2 = np.array([0.1, 0.15])
        p = np.array([0.5, 0.5])

        # Without gating and background
        resp, log_resp, mu, tau = e_step_student_with_errors(
            y_obs=y_obs,
            x_obs=x_obs,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            beta=beta,
            sigma2=sigma2,
            p=p,
            nu=5.0,
        )

        assert resp.shape == (n, K)
        assert np.allclose(resp.sum(axis=1), 1.0)

    def test_e_step_student_with_errors_with_background(self):
        """Test e_step_student_with_errors with background component."""
        from multiline.em_with_lane import e_step_student_with_errors

        np.random.seed(42)
        n, K = 50, 2

        # Create synthetic data with measurement errors
        x_obs = np.linspace(0, 10, n)
        y_obs = 1.0 + 0.5 * x_obs + np.random.normal(0, 0.1, n)
        sigma_x = np.ones(n) * 0.05
        sigma_y = np.ones(n) * 0.08

        beta = np.array([[1.0, 0.5], [2.0, -0.3]])
        sigma2 = np.array([0.1, 0.15])
        p = np.array([0.1, 0.45, 0.45])  # K+1 with background

        # With background
        resp, log_resp, mu, tau = e_step_student_with_errors(
            y_obs=y_obs,
            x_obs=x_obs,
            sigma_x=sigma_x,
            sigma_y=sigma_y,
            beta=beta,
            sigma2=sigma2,
            p=p,
            nu=5.0,
            background={"type": "student", "nu": 3.0, "scale": 1.0},
        )

        assert resp.shape == (n, K + 1)
        assert np.allclose(resp.sum(axis=1), 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_log_t_pdf_per_observation_variance_matches_scipy():
    """(n, K) variances give an (n, K) density (not (1, n, K))."""
    from scipy.stats import t

    from multiline.em_with_lane import _log_t_pdf

    rng = np.random.default_rng(1)
    n, K, nu = 7, 3, 5.0
    resid = rng.normal(size=(n, K))
    var = rng.uniform(0.1, 2.0, size=(n, K))
    out = _log_t_pdf(resid**2 / var, var, nu)
    assert out.shape == (n, K)
    np.testing.assert_allclose(out, t.logpdf(resid, df=nu, scale=np.sqrt(var)))
    # Per-component (K,) variances still broadcast.
    v = var[0]
    np.testing.assert_allclose(
        _log_t_pdf(resid**2 / v, v, nu), t.logpdf(resid, df=nu, scale=np.sqrt(v))
    )


def test_em_with_errors_reports_mixture_loglik():
    """The convergence/selection score is the mixture log-likelihood."""
    from scipy.special import logsumexp
    from scipy.stats import t

    rng = np.random.default_rng(3)
    n = 400
    x = rng.uniform(0, 2, n)
    z = rng.integers(0, 2, n)
    sx, sy = np.full(n, 0.05), rng.uniform(0.05, 0.2, n)
    y = np.where(z == 0, 1.0 + 0.5 * x, 3.0 - 0.8 * x) + rng.normal(0, 0.1, n)
    y += rng.normal(0, sy)
    x_obs = x + rng.normal(0, sx)
    nu = 5.0
    r = run_em_with_errors(y, x_obs, sx, sy, K=2, nu=nu, maxiter=50, verbose=False)
    b = r["beta"]
    var = r["sigma2"][None, :] + sy[:, None] ** 2 + b[:, 1][None, :] ** 2 * sx[:, None] ** 2
    resid = y[:, None] - (b[:, 0][None, :] + b[:, 1][None, :] * x_obs[:, None])
    comp = np.log(r["p"] + 1e-12)[None, :] + t.logpdf(resid, df=nu, scale=np.sqrt(var))
    expected = logsumexp(comp, axis=1).sum()
    assert r["ll_history"][-1] == pytest.approx(expected, abs=1e-6)


def test_em_with_errors_gaussian_limit_runs_and_scores():
    """nu=None (Gaussian errors) runs and reports the Gaussian mixture loglik."""
    from scipy.special import logsumexp
    from scipy.stats import norm

    rng = np.random.default_rng(4)
    n = 300
    x = rng.uniform(0, 2, n)
    z = rng.integers(0, 2, n)
    sx, sy = np.full(n, 0.05), np.full(n, 0.1)
    y = np.where(z == 0, 1.0 + 0.5 * x, 3.0 - 0.8 * x) + rng.normal(0, 0.15, n)
    r = run_em_with_errors(y, x, sx, sy, K=2, nu=None, maxiter=50, verbose=False)
    b = r["beta"]
    var = r["sigma2"][None, :] + sy[:, None] ** 2 + b[:, 1][None, :] ** 2 * sx[:, None] ** 2
    mu = b[:, 0][None, :] + b[:, 1][None, :] * x[:, None]
    comp = np.log(r["p"] + 1e-12)[None, :] + norm.logpdf(y[:, None], mu, np.sqrt(var))
    assert r["ll_history"][-1] == pytest.approx(logsumexp(comp, axis=1).sum(), abs=1e-6)


def test_em_with_errors_score_includes_background_and_gates():
    """With a background and gates the score is the E-step's mixture likelihood."""
    from scipy.special import logsumexp

    from multiline.em_with_lane import _mixture_logits_with_errors

    rng = np.random.default_rng(5)
    n = 300
    x = rng.uniform(0, 2, n)
    z = rng.integers(0, 2, n)
    sx, sy = np.full(n, 0.05), np.full(n, 0.1)
    y = np.where(z == 0, 1.0 + 0.5 * x, 3.0 - 0.8 * x) + rng.normal(0, 0.15, n)
    bg = {"type": "uniform", "y_min": -2.0, "y_max": 6.0}
    gates = [lambda xx: (xx < 1.8).astype(float) + 0.01, lambda xx: np.ones_like(xx)]
    r = run_em_with_errors(
        y, x, sx, sy, K=2, nu=5.0, maxiter=30, background=bg, gate_fn=gates, verbose=False
    )
    assert len(r["p"]) == 3
    logits, _, _ = _mixture_logits_with_errors(
        y, x, sx, sy, r["beta"], r["sigma2"], r["p"], 5.0, bg, gates
    )
    assert r["ll_history"][-1] == pytest.approx(logsumexp(logits, axis=1).sum(), rel=1e-12)


@pytest.mark.parametrize("method", ["kmeans", "quantile"])
def test_run_em_init_methods_run(method):
    """The documented 'kmeans' and 'quantile' starts exist and fit."""
    from multiline.em_with_lane import run_em

    rng = np.random.default_rng(6)
    n = 400
    x = rng.uniform(0, 2, n)
    z = rng.integers(0, 2, n)
    y = np.where(z == 0, 1.0 + 0.5 * x, 4.0 + 0.5 * x) + rng.normal(0, 0.1, n)
    X = np.column_stack([np.ones(n), x])
    r = run_em(y, X, K=2, init_method=method, maxiter=50, seed=0, verbose=False)
    assert r["beta"].shape == (2, 2)
    assert np.all(np.isfinite(r["ll_history"]))
    if method == "kmeans":
        np.testing.assert_allclose(np.sort(r["beta"][:, 0]), [1.0, 4.0], atol=0.1)


def _two_lines(seed=0, n=300):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 2, n)
    k = rng.integers(0, 2, n)
    y = np.where(k == 0, 1.0 + 2.0 * x, 4.0 - 1.0 * x) + rng.standard_t(5, n) * 0.1
    return x, y


def test_run_em_student_without_lanes_keeps_t_responsibilities():
    """The Gaussian E-step must not overwrite the Student-t one (old misplaced else)."""
    from multiline.em_with_lane import e_step_student, run_em

    x, y = _two_lines()
    X = np.column_stack([np.ones_like(x), x])
    # At convergence the returned responsibilities are the Student-t E-step
    # at the final parameters (the Gaussian ones differ for these t errors).
    r = run_em(y, X, K=2, nu=5.0, maxiter=200, seed=3)
    resp_t, *_ = e_step_student(y, X, r["beta"], r["sigma2"], r["p"], nu=5.0)
    assert np.allclose(r["resp"], resp_t, atol=1e-3)


def test_run_em_with_errors_gaussian_no_errors_with_lanes():
    from multiline.em_with_lane import run_em_with_errors

    x, y = _two_lines(1)
    r = run_em_with_errors(y, x, None, None, K=2, nu=None, lane_mode="fwbw", maxiter=5, seed=0)
    assert np.all(np.isfinite(r["beta"]))
    assert np.allclose(r["resp"].sum(axis=1), 1.0)


def test_run_em_score_counts_background():
    """The no-error score includes the background density, as the E-step does."""
    from scipy.special import logsumexp

    from multiline.em_with_lane import _mixture_logits_with_errors, run_em

    x, y = _two_lines(2)
    X = np.column_stack([np.ones_like(x), x])
    bg = {"type": "uniform"}
    r = run_em(y, X, K=2, nu=5.0, maxiter=50, seed=1, background=bg)
    z = np.zeros_like(x)
    logits, _, _ = _mixture_logits_with_errors(
        y, x, z, z, r["beta"], r["sigma2"], r["p"], 5.0, bg, None
    )
    assert r["ll_history"][-1] == pytest.approx(float(np.sum(logsumexp(logits, axis=1))), rel=1e-6)


def test_equal_tiny_gates_preserve_weights():
    from multiline.em_with_lane import apply_x_gating

    p = np.array([0.3, 0.7])
    x = np.array([0.0, 1.0])
    g = apply_x_gating(p, x, [lambda t: np.full_like(t, 1e-15), lambda t: np.full_like(t, 1e-15)])
    np.testing.assert_allclose(g, np.tile(p, (2, 1)))
    zero = apply_x_gating(p, x, [lambda t: np.zeros_like(t), lambda t: np.zeros_like(t)])
    assert np.all(zero == 0)


def test_zero_gate_rows_are_excluded_or_rejected():
    from multiline.em_with_lane import _mixture_logits_with_errors

    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 3.0])
    z = np.zeros(3)
    beta = np.array([[1.0, 1.0], [0.0, 1.0]])
    gates = [lambda t: (t < 1.5).astype(float), lambda t: (t > 0.5).astype(float)]
    logits, _, _ = _mixture_logits_with_errors(
        y, x, z, z, beta, np.ones(2), np.array([0.5, 0.5]), 5.0, None, gates
    )
    assert np.isneginf(logits[0, 1]) and np.isneginf(logits[2, 0])
    assert np.all(np.isfinite(logits[1]))
    none = [lambda t: np.zeros_like(t), lambda t: np.zeros_like(t)]
    with pytest.raises(ValueError, match="zero probability"):
        _mixture_logits_with_errors(
            y, x, z, z, beta, np.ones(2), np.array([0.5, 0.5]), 5.0, None, none
        )


def test_run_em_score_uses_the_design_matrix():
    """A two-column design without an intercept column is scored as fitted."""
    from scipy.special import logsumexp

    from multiline.em_with_lane import _mixture_logits_with_errors, run_em

    x, y = _two_lines(4)
    X = np.column_stack([x, x**2])
    r = run_em(y, X, K=2, nu=5.0, maxiter=30, seed=0)
    z = np.zeros_like(x)
    logits, _, _ = _mixture_logits_with_errors(
        y, x**2, z, z, r["beta"], r["sigma2"], r["p"], 5.0, None, None, mu=X @ r["beta"].T
    )
    assert r["ll_history"][-1] == pytest.approx(float(np.sum(logsumexp(logits, axis=1))), rel=1e-6)


def test_gated_log_weights_exact_for_subnormal_and_zero():
    from multiline.em_with_lane import _log_gated_weights

    w = np.array([1e-320, 0.0, 0.5])
    lw = _log_gated_weights(w)
    assert lw[0] == pytest.approx(np.log(1e-320)) and np.isneginf(lw[1])
    assert lw[2] == pytest.approx(np.log(0.5))


def test_gating_float_and_tiny_equal_gates():
    from multiline.em_with_lane import apply_x_gating

    x = np.array([0.0, 1.0])
    g = apply_x_gating(np.array([1, 0]), x, [lambda t: t >= 0, lambda t: t >= 0])
    np.testing.assert_allclose(g, [[1, 0], [1, 0]])
    tiny = np.finfo(float).tiny * np.finfo(float).eps  # smallest subnormal
    g = apply_x_gating(np.array([0.5, 0.5]), x, [lambda t: np.full_like(t, tiny)] * 2)
    np.testing.assert_allclose(g, 0.5)


def test_line_gated_out_everywhere_stays_finite():
    from multiline.em_with_lane import run_em

    x, y = _two_lines(5)
    X = np.column_stack([np.ones_like(x), x])
    gates = [lambda t: np.ones_like(t), lambda t: np.zeros_like(t), lambda t: np.ones_like(t)]
    r = run_em(y, X, K=3, nu=5.0, maxiter=20, seed=0, gate_fn=gates)
    assert np.all(np.isfinite(r["beta"])) and np.all(np.isfinite(r["sigma2"]))
    assert np.all(np.isfinite(r["ll_history"]))
    assert np.all(r["resp"][:, 1] == 0)


def test_background_only_row_gets_full_weight():
    from scipy.special import logsumexp

    from multiline.em_with_lane import _mixture_logits_with_errors

    x = np.array([0.0, 2.0])
    y = np.array([1.0, 3.0])
    z = np.zeros(2)
    beta = np.array([[1.0, 1.0]])
    bg = {"type": "uniform", "y_min": 0.0, "y_max": 4.0}
    gate = [lambda t: (t < 1).astype(float)]
    logits, _, _ = _mixture_logits_with_errors(
        y, x, z, z, beta, np.ones(1), np.array([0.2, 0.8]), 5.0, bg, gate
    )
    # Row 1 (x = 2) is outside the only gate: density is the background's.
    assert logsumexp(logits[1]) == pytest.approx(np.log(1 / 4.0))


def test_gating_keeps_tiny_product_next_to_zero_weight_line():
    from multiline.em_with_lane import apply_x_gating

    tiny = np.finfo(float).tiny * np.finfo(float).eps
    gates = [lambda t: np.ones_like(t), lambda t: np.full_like(t, tiny), lambda t: np.zeros_like(t)]
    g = apply_x_gating(np.array([0.0, 0.5, 0.5]), np.array([0.0]), gates)
    np.testing.assert_allclose(g, [[0.0, 1.0, 0.0]])


def test_quantile_init_through_origin_design():
    from multiline.initialization import quantile_based_init

    rng = np.random.default_rng(0)
    x = rng.uniform(1, 2, 200)
    y = np.where(x < 1.5, 2 * x, 3 * x)
    out = quantile_based_init(y, x[:, None], 2)
    assert np.all(np.isfinite(out["beta"]))
    with pytest.raises(ValueError, match="intercept-only"):
        quantile_based_init(y, np.ones((200, 1)), 2)
