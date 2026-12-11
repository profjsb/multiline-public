import numpy as np

from .utils import logsumexp


def hard_labels(resp, threshold=None):
    """
    Compute hard label assignments from responsibilities.

    Parameters
    ----------
    resp : (n, K) array
        Responsibility matrix (line-assignment probabilities)
    threshold : float, optional
        Minimum probability threshold. If max(resp[i,:]) < threshold,
        assign observation i to label -1 (unassigned).

    Returns
    -------
    labels : (n,) array of int
        Hard label assignments. Values are in {0, 1, ..., K-1} or -1 if unassigned.
    """
    labels = np.argmax(resp, axis=1)
    if threshold is not None:
        max_resp = np.max(resp, axis=1)
        labels[max_resp < threshold] = -1
    return labels


SIGMA2_FLOOR = 1e-10  # no-error M-step variance floor (mag^2)


def _log_gated_weights(w):
    """Log line weights after gating; a weight a gate sets to zero is -inf."""
    w = np.asarray(w, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(w > 0, np.log(np.where(w > 0, w, 1.0)), -np.inf)


def _background_only_rows(logp_bg, logp_lines):
    """Rows no line gate admits: the (positive-weight) background takes all mass.

    Without this the background's share p0 < 1 would make such a row's
    density integrate to p0.
    """
    closed = np.all(np.isneginf(logp_lines), axis=1, keepdims=True)
    return np.where(closed & np.isfinite(logp_bg), 0.0, logp_bg)


def _require_mass(logits):
    """Raise if some observation has zero probability under every component."""
    bad = np.all(np.isneginf(logits), axis=1)
    if np.any(bad):
        raise ValueError(
            f"{int(bad.sum())} observation(s) have zero probability under every "
            "component (outside every gate and the background); first index "
            f"{int(np.flatnonzero(bad)[0])}"
        )


def _log_uniform_pdf(y, y_min, y_max):
    """
    Log-pdf of uniform distribution over [y_min, y_max].

    Parameters
    ----------
    y : (n,) array
        Observations
    y_min, y_max : float
        Range of uniform distribution

    Returns
    -------
    log_pdf : (n,) array
        Log-densities
    """
    y = np.asarray(y, dtype=float)
    range_width = y_max - y_min
    inside = (y >= y_min) & (y <= y_max)
    return np.where(inside, -np.log(range_width), -np.inf)


def _log_student_pdf(y, nu, scale):
    """
    Log-pdf of Student's t distribution with given degrees of freedom and scale.

    Parameters
    ----------
    y : (n,) array
        Observations
    nu : float
        Degrees of freedom
    scale : float
        Scale parameter

    Returns
    -------
    log_pdf : (n,) array
        Log-densities
    """
    from scipy.stats import t

    return t.logpdf(y, df=nu, scale=scale)


def _log_t_pdf(resid2_over_sigma2, sigma2, nu):
    """Student-t log density with squared scale ``sigma2``, shape (n, K).

    ``resid2_over_sigma2`` is (n, K): (y - mu)^2 / sigma2. ``sigma2`` is
    either per component, (K,), or per observation and component, (n, K)
    (the measurement-error variance). log c_nu - 0.5 log(sigma2)
    - (nu + 1)/2 log(1 + resid2 / (nu sigma2)).
    """
    nK = resid2_over_sigma2
    sigma2 = np.asarray(sigma2, dtype=float)
    # (K,) -> (1, K); an (n, K) array is used as is. (Adding a leading axis
    # to an (n, K) array made the result (1, n, K), and the mixture
    # log-sum-exp then ran over observations instead of components.)
    s2 = sigma2[None, :] if sigma2.ndim == 1 else sigma2
    from scipy.special import gammaln

    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - 0.5 * np.log(s2)
    return c + -((nu + 1) / 2) * np.log1p(nK / nu)


def apply_x_gating(p, x, gate_fn):
    """
    Apply range-aware gating to prior mixing proportions.

    Parameters
    ----------
    p : (K,) array
        Mixing proportions
    x : (n,) array
        Covariate values
    gate_fn : callable or (K,) array-like of callables
        Gating function(s) g_j(x) in [0,1]. Can be:
        - Single callable applied to all components
        - List/array of K callables, one per component

    Returns
    -------
    p_gated : (n, K) array
        x-dependent gated mixing proportions, normalized so sum_j p_gated[i,j] = 1
    """
    K = len(p)

    if callable(gate_fn):
        # Same gate for all components
        gates = np.array([gate_fn(x) for _ in range(K)]).T  # (n, K)
    else:
        # Different gate per component
        gates = np.array([g(x) for g in gate_fn]).T  # (n, K)

    # Modulate by gates, p_j(x_i) = p_j * g_j(x_i), in log space so tiny
    # positive products do not underflow before normalization; exact zeros
    # (zero weight or a closed gate) stay zero.
    p = np.asarray(p, dtype=float)
    gates = np.asarray(gates, dtype=float)
    with np.errstate(divide="ignore"):
        logw = np.log(p)[None, :] + np.log(gates)  # (n, K); -inf where zero
    m = logw.max(axis=1, keepdims=True)
    ok = np.isfinite(m)
    p_gated = np.where(ok, np.exp(logw - np.where(ok, m, 0.0)), 0.0)

    # Normalize rows with positive gated mass; a row no gate admits keeps
    # zero weight on every line (only a background can explain it).
    total = p_gated.sum(axis=1, keepdims=True)
    p_gated = np.divide(p_gated, total, out=np.zeros_like(p_gated), where=total > 0)

    return p_gated


def e_step_student(y, X, beta, sigma2, p, nu=5.0, temperature=1.0, background=None, gate_fn=None):
    """
    E-step for Student-t mixture model.

    Parameters
    ----------
    y : (n,) array
        Response values
    X : (n, d) array
        Design matrix
    beta : (K, d) array
        Regression coefficients
    sigma2 : (K,) array
        Component variances
    p : (K,) array or (K+1,) array if background
        Mixing proportions (includes p_0 for background if used)
    nu : float
        Degrees of freedom for Student-t
    temperature : float
        Temperature for tempering
    background : dict or None
        If dict, must contain 'type' key ('uniform' or 'student') and parameters.
        For 'uniform': {'type': 'uniform', 'y_min': float, 'y_max': float}
        For 'student': {'type': 'student', 'nu': float, 'scale': float}
    gate_fn : callable or list of callables, optional
        Gating functions for range-aware assignments

    Returns
    -------
    resp : (n, K) or (n, K+1) array
        Responsibilities (includes background component if used)
    log_resp : (n, K) or (n, K+1) array
        Log-responsibilities
    mu : (n, K) array
        Fitted values
    tau : (n, K) or (n, K+1) array
        Scale mixture weights
    """
    n, d = X.shape
    K = beta.shape[0]
    mu = X @ beta.T  # (n,K)
    resid2 = (y[:, None] - mu) ** 2  # (n,K)

    # Handle gating if provided
    if gate_fn is not None:
        x = X[:, 1]  # Assume second column is x (first is intercept)
        p_gated = apply_x_gating(p[-K:] if background else p, x, gate_fn)
        if background:
            p_gated = p_gated * np.sum(p[-K:])  # keep the background's share
        logp = _log_gated_weights(p_gated)
    else:
        logp = np.log((p[-K:] if background else p) + 1e-12)[None, :]

    # Component log-likelihoods
    loglik = _log_t_pdf(resid2 / sigma2[None, :], sigma2, nu)

    # Add background component if specified
    if background is not None:
        p0 = p[0]
        if background["type"] == "uniform":
            y_min = background.get("y_min", y.min())
            y_max = background.get("y_max", y.max())
            loglik_bg = _log_uniform_pdf(y, y_min, y_max)[:, None]
        elif background["type"] == "student":
            nu_bg = background.get("nu", 5.0)
            scale_bg = background.get("scale", 1.0)
            sigma2_bg = scale_bg**2
            mu_bg = 0.0  # Center at 0 or could use mean(y)
            resid2_bg = (y - mu_bg) ** 2
            loglik_bg = _log_t_pdf(resid2_bg[:, None] / sigma2_bg, sigma2_bg, nu_bg)
        else:
            raise ValueError(f"Unknown background type: {background['type']}")

        # Concatenate background likelihood
        loglik = np.concatenate([loglik_bg, loglik], axis=1)  # (n, K+1)
        p_full = np.concatenate([[p0], p[-K:]])
        logp_full = np.log(p_full + 1e-12)[None, :]
        if gate_fn is None:
            logp = logp_full
        else:
            # When concatenating background + gating, expand logp_bg to (n, 1) for proper broadcasting
            logp_bg = np.full((n, 1), _log_gated_weights(p_full[0]))  # (n, 1)
            logp_bg = _background_only_rows(logp_bg, logp)
            logp = np.concatenate([logp_bg, logp], axis=1)  # (n, K+1)

    # Compute responsibilities
    logits = (logp + loglik) / temperature
    _require_mass(logits)
    log_norm = logsumexp(logits, axis=1)
    log_resp = logits - log_norm[:, None]
    resp = np.exp(log_resp)

    # Expected local scales (scale mixture) lambda_ik
    if background is not None:
        # Background component gets tau=1 (no reweighting)
        tau_components = (nu + 1.0) / (nu + (resid2 / (sigma2[None, :] + 1e-12)))
        tau_bg = np.ones((n, 1))
        tau = np.concatenate([tau_bg, tau_components], axis=1)
    else:
        tau = (nu + 1.0) / (nu + (resid2 / (sigma2[None, :] + 1e-12)))

    return resp, log_resp, mu, tau


def e_step_gaussian(y, X, beta, sigma2, p, temperature=1.0, background=None, gate_fn=None):
    """
    E-step for Gaussian mixture model.

    Parameters
    ----------
    y : (n,) array
        Response values
    X : (n, d) array
        Design matrix
    beta : (K, d) array
        Regression coefficients
    sigma2 : (K,) array
        Component variances
    p : (K,) array or (K+1,) array if background
        Mixing proportions (includes p_0 for background if used)
    temperature : float
        Temperature for tempering
    background : dict or None
        If dict, must contain 'type' key ('uniform' or 'student') and parameters.
    gate_fn : callable or list of callables, optional
        Gating functions for range-aware assignments

    Returns
    -------
    resp : (n, K) or (n, K+1) array
        Responsibilities (includes background component if used)
    log_resp : (n, K) or (n, K+1) array
        Log-responsibilities
    mu : (n, K) array
        Fitted values
    tau : (n, K) or (n, K+1) array
        Scale mixture weights (all ones for Gaussian)
    """
    n, d = X.shape
    K = beta.shape[0]
    mu = X @ beta.T  # (n,K)

    # Handle gating if provided
    if gate_fn is not None:
        x = X[:, 1]  # Assume second column is x (first is intercept)
        p_gated = apply_x_gating(p[-K:] if background else p, x, gate_fn)
        if background:
            p_gated = p_gated * np.sum(p[-K:])  # keep the background's share
        logp = _log_gated_weights(p_gated)
    else:
        logp = np.log((p[-K:] if background else p) + 1e-12)[None, :]

    # Component log-likelihoods
    loglik = -0.5 * np.log(2 * np.pi * sigma2)[None, :] - 0.5 * (
        (y[:, None] - mu) ** 2 / sigma2[None, :]
    )

    # Add background component if specified
    if background is not None:
        p0 = p[0]
        if background["type"] == "uniform":
            y_min = background.get("y_min", y.min())
            y_max = background.get("y_max", y.max())
            loglik_bg = _log_uniform_pdf(y, y_min, y_max)[:, None]
        elif background["type"] == "student":
            nu_bg = background.get("nu", 5.0)
            scale_bg = background.get("scale", 1.0)
            sigma2_bg = scale_bg**2
            mu_bg = 0.0
            resid2_bg = (y - mu_bg) ** 2
            loglik_bg = _log_t_pdf(resid2_bg[:, None] / sigma2_bg, sigma2_bg, nu_bg)
        else:
            raise ValueError(f"Unknown background type: {background['type']}")

        # Concatenate background likelihood
        loglik = np.concatenate([loglik_bg, loglik], axis=1)  # (n, K+1)
        p_full = np.concatenate([[p0], p[-K:]])
        logp_full = np.log(p_full + 1e-12)[None, :]
        if gate_fn is None:
            logp = logp_full
        else:
            # When concatenating background + gating, expand logp_bg to (n, 1) for proper broadcasting
            logp_bg = np.full((n, 1), _log_gated_weights(p_full[0]))  # (n, 1)
            logp_bg = _background_only_rows(logp_bg, logp)
            logp = np.concatenate([logp_bg, logp], axis=1)  # (n, K+1)

    # Compute responsibilities
    logits = (logp + loglik) / temperature
    _require_mass(logits)
    log_norm = logsumexp(logits, axis=1)
    log_resp = logits - log_norm[:, None]
    resp = np.exp(log_resp)
    tau = np.ones_like(resp)
    return resp, log_resp, mu, tau


def m_step(
    y,
    X,
    resp,
    tau,
    huber_c=None,
    has_background=False,
    dirichlet_alpha=None,
    repulsive_rho=None,
    repulsive_tau=1.0,
    sigma2_regularization=None,
    beta_current=None,
    sigma2_current=None,
):
    """
    M-step for mixture of linear regressions with optional priors.

    A line with zero total weight (e.g. gated out everywhere) keeps
    ``beta_current``/``sigma2_current`` when given, else the pooled
    least-squares line and var(y).

    Parameters
    ----------
    y : (n,) array
        Response values
    X : (n, d) array
        Design matrix
    resp : (n, K) or (n, K+1) array
        Responsibilities (may include background component)
    tau : (n, K) or (n, K+1) array
        Scale mixture weights
    huber_c : float, optional
        Huber constant (not currently used)
    has_background : bool
        If True, first column of resp is background component
    dirichlet_alpha : float, optional
        Dirichlet prior parameter for mixing proportions (α > 1 discourages mode collapse)
    repulsive_rho : float, optional
        Strength of repulsive prior on line parameters (ρ > 0 pushes similar lines apart)
    repulsive_tau : float, optional
        Length scale for repulsive prior (default 1.0)
    sigma2_regularization : float, optional
        Strength of regularization to keep sigma² similar across components (0-1 range).
        0 = no regularization, 1 = full pooling to mean. Shrinks each sigma² toward mean(sigma²).

    Returns
    -------
    p : (K,) or (K+1,) array
        Updated mixing proportions
    beta : (K, d) array
        Updated regression coefficients (background not included)
    sigma2 : (K,) array
        Updated variances (background not included)
    """
    n, d = X.shape
    K_total = resp.shape[1]

    if has_background:
        # Split off background component
        resp_comp = resp[:, 1:]
        tau_comp = tau[:, 1:]
        K = K_total - 1
    else:
        resp_comp = resp
        tau_comp = tau
        K = K_total

    # Effective weights
    Wk = resp_comp * tau_comp  # (n,K)
    Nk_all = np.sum(resp, axis=0) + 1e-12

    # Update mixing proportions with Dirichlet prior (MAP estimate)
    if dirichlet_alpha is not None and dirichlet_alpha > 0:
        # MAP estimate: p_k ∝ (N_k + α - 1)
        # For α > 1, this mildly discourages components from having zero weight
        p = (Nk_all + dirichlet_alpha - 1) / (np.sum(Nk_all) + K_total * (dirichlet_alpha - 1))
        p = np.maximum(p, 1e-12)  # Numerical stability
        p = p / np.sum(p)  # Re-normalize
    else:
        # ML estimate
        p = Nk_all / np.sum(Nk_all)

    beta = np.zeros((K, d))
    sigma2 = np.zeros(K)
    frozen = np.zeros(K, dtype=bool)
    for k in range(K):
        w = Wk[:, k]
        if not np.sum(w) > 0:
            frozen[k] = True
            if beta_current is not None and sigma2_current is not None:
                beta[k], sigma2[k] = beta_current[k], sigma2_current[k]
            else:
                beta[k] = np.linalg.lstsq(X, y, rcond=None)[0]
                sigma2[k] = float(np.var(y))
            continue
        # weighted least squares
        # avoid huge dense diag by forming normal equations with weights
        wx = X * w[:, None]
        XtX = X.T @ wx
        Xty = X.T @ (w * y)
        beta[k] = np.linalg.solve(XtX + 1e-8 * np.eye(d), Xty)
        resid = y - X @ beta[k]
        # For Student-t EM: denominator should use sum(Wk) = sum(resp * tau), not Nk = sum(resp)
        # This accounts for the tau weighting in the variance calculation
        # Floor: a line fitted exactly to one gated-in point would otherwise
        # get zero variance and a NaN density.
        sigma2[k] = max((w @ (resid**2)) / np.sum(Wk[:, k]), SIGMA2_FLOOR)

    # Apply repulsive prior on line parameters (MAP tweak)
    if repulsive_rho is not None and repulsive_rho > 0 and K > 1:
        # Compute repulsive gradient: -∂/∂β_j Σ_{k≠j} ρ exp(-||β_j - β_k||²/τ²)
        # Gradient: (2ρ/τ²) Σ_{k≠j} (β_j - β_k) exp(-||β_j - β_k||²/τ²)
        step_size = 0.01  # Small step for gradient ascent (proximal update)
        for j in range(K):
            grad = np.zeros(d)
            for k in range(K):
                if j == k:
                    continue
                diff = beta[j] - beta[k]
                dist2 = np.sum(diff**2)
                weight = np.exp(-dist2 / repulsive_tau**2)
                grad += (2 * repulsive_rho / repulsive_tau**2) * diff * weight
            # Proximal gradient step (push away from similar lines)
            beta[j] = beta[j] + step_size * grad

    # Apply sigma² regularization (shrinkage toward mean)
    if sigma2_regularization is not None and sigma2_regularization > 0 and K > 1:
        # Shrink sigma² values toward their mean
        # sigma²_new = (1 - λ) * sigma²_ML + λ * mean(sigma²)
        # This encourages similar noise levels across components
        mean_sigma2 = np.mean(sigma2)
        sigma2 = (1 - sigma2_regularization) * sigma2 + sigma2_regularization * mean_sigma2

    # Zero-weight lines are not moved by the priors either.
    if np.any(frozen) and beta_current is not None and sigma2_current is not None:
        beta[frozen] = np.asarray(beta_current)[frozen]
        sigma2[frozen] = np.asarray(sigma2_current)[frozen]

    return p, beta, sigma2


def _mixture_logits_with_errors(
    y_obs, x_obs, sigma_x, sigma_y, beta, sigma2, p, nu, background, gate_fn, mu=None
):
    """Untempered log(p_k f_k(y_i)) for the measurement-error mixture.

    Returns ``(logits, mu, total_var)``: logits (n, K) or (n, K+1) with the
    background first. Shared by the E-step and the observed-data score, so
    convergence and start selection use exactly the fitted likelihood
    (gates and background included).
    """
    import numpy as np
    from scipy.special import gammaln

    n = len(y_obs)
    K = beta.shape[0]

    # gating
    if gate_fn is not None:
        p_comp = apply_x_gating(p[-K:] if background is not None else p, x_obs, gate_fn)
        if background is not None:
            # apply_x_gating normalizes over the K lines; keep the
            # background's share so the weights sum to one with p[0].
            p_comp = p_comp * np.sum(p[-K:])
    else:
        p_comp = p[-K:] if background is not None else p
    p_comp = np.asarray(p_comp, dtype=float)

    # Means and total variances for components (no background)
    X_obs = np.column_stack([np.ones(n), x_obs])
    if mu is None:  # straight lines; a caller with another design passes mu
        mu = X_obs @ beta.T
    b = beta[:, 1][None, :] if beta.shape[1] > 1 else np.zeros((1, K))
    total_var = sigma2[None, :] + sigma_y[:, None] ** 2 + (b**2) * (sigma_x[:, None] ** 2)

    # Student-t or Gaussian log-likelihoods
    if nu is None:
        loglik_comp = -0.5 * np.log(2 * np.pi * total_var) - 0.5 * (y_obs[:, None] - mu) ** 2 / (
            total_var
        )
    else:
        resid2 = (y_obs[:, None] - mu) ** 2
        c = (
            gammaln((nu + 1) / 2)
            - gammaln(nu / 2)
            - 0.5 * np.log(nu * np.pi)
            - 0.5 * np.log(total_var)
        )
        loglik_comp = c - ((nu + 1) / 2) * np.log1p(resid2 / (nu * total_var))

    # Handle gated vs non-gated mixing proportions
    # p_comp is (n, K) from apply_x_gating when gated, otherwise (K,)
    logp_comp = (
        _log_gated_weights(p_comp) if gate_fn is not None else np.log(p_comp + 1e-12)[None, :]
    )
    comp_logits = logp_comp + loglik_comp  # (n, K)

    # Optional background
    if background is not None:
        if background["type"] == "uniform":
            y_min = background.get("y_min", float(np.min(y_obs)))
            y_max = background.get("y_max", float(np.max(y_obs)))
            loglik_bg = _log_uniform_pdf(y_obs, y_min, y_max)[:, None]
        elif background["type"] == "student":
            nu_bg = background.get("nu", 5.0)
            scale_bg = background.get("scale", 1.0)
            loglik_bg = _log_student_pdf(y_obs, nu_bg, scale_bg)[:, None]
        else:
            raise ValueError("Unknown background type.")
        # With gates, a zero background weight must stay -inf so that a
        # star outside every gate is rejected rather than given to it.
        if gate_fn is not None:
            logp0 = _background_only_rows(np.full((n, 1), _log_gated_weights(p[0])), logp_comp)
        else:
            logp0 = np.log(p[0] + 1e-12)
        bg_logits = logp0 + loglik_bg
        logits = np.concatenate([bg_logits, comp_logits], axis=1)
    else:
        logits = comp_logits

    _require_mass(logits)
    return logits, mu, total_var


def e_step_student_with_errors(
    y_obs,
    x_obs,
    sigma_x,
    sigma_y,
    beta,
    sigma2,
    p,
    nu=5.0,
    temperature=1.0,
    background=None,
    gate_fn=None,
):
    """
    E-step for Student-t mixture model with measurement errors **without latent x_true**.

    Computes responsibilities using the marginalized likelihood:
        Var(y | z=k) = sigma2_k + sigma_y^2 + (beta1_k^2) * sigma_x^2

    Parameters
    ----------
    y_obs : (n,) array
    x_obs : (n,) array
    sigma_x : (n,) array
    sigma_y : (n,) array
    beta : (K, 2) array
    sigma2 : (K,) array
    p : (K,) array or (K+1,) if background is used
    nu : float or None
    temperature : float
    background : dict or None
    gate_fn : callable or list of callables, optional

    Returns
    -------
    resp : (n, K) or (n, K+1) array
        Responsibilities (may include background component in first column)
    log_resp : (n, K) or (n, K+1) array
        Log-responsibilities (for lane decoders)
    mu : (n, K) array
        Component means at observed x (excludes background)
    tau : (n, K) or (n, K+1) array
        Student-t local scale factors (all-ones if nu is None)
    """
    import numpy as np

    n = len(y_obs)
    logits, mu, total_var = _mixture_logits_with_errors(
        y_obs, x_obs, sigma_x, sigma_y, beta, sigma2, p, nu, background, gate_fn
    )

    # Tempered responsibilities
    logits_t = logits / max(temperature, 1e-6)
    log_norm = logsumexp(logits_t, axis=1)
    log_resp = logits_t - log_norm[:, None]
    resp = np.exp(log_resp)

    # Student-t local scales
    if nu is not None:
        # For tau, use component variances; background set to ones
        tau_comp = (nu + 1.0) / (nu + ((y_obs[:, None] - mu) ** 2 / (total_var + 1e-12)))
        if background is not None:
            tau = np.concatenate([np.ones((n, 1)), tau_comp], axis=1)
        else:
            tau = tau_comp
    else:
        tau = np.ones_like(resp)

    return resp, log_resp, mu, tau


def m_step_with_errors(
    y_obs,
    x_obs,
    sigma_x,
    sigma_y,
    resp,
    tau,
    beta_current,
    sigma2_current,
    has_background=False,
    dirichlet_alpha=None,
    repulsive_rho=None,
    repulsive_tau=1.0,
    sigma2_regularization=None,
):
    """
    M-step for mixture of linear regressions with measurement errors (no latent x_true).

    Uses observed x with total variance:
        var_tot_{i,k} = sigma2_k + sigma_y_i^2 + (beta1_k^2) * sigma_x_i^2

    Weighted least squares per component with weights:
        w_{i,k} = resp_{i,k} * tau_{i,k} / var_tot_{i,k}

    Variance update subtracts measurement terms inside the weighted residual MS:
        sigma2_k <- max( epsilon, sum_i w_{i,k} * (resid_{i,k}^2 - sigma_y_i^2 - beta1_k^2 * sigma_x_i^2) / sum_i w_{i,k} )
    """
    import numpy as np

    n = len(y_obs)
    X_obs = np.column_stack([np.ones(n), x_obs])

    # Split out background
    resp_comp = resp[:, 1:] if has_background else resp
    tau_comp = tau[:, 1:] if has_background else tau
    K = resp_comp.shape[1]

    # Update mixing proportions (with optional Dirichlet prior)
    Nk = resp.sum(axis=0) + 1e-12
    if dirichlet_alpha is not None and dirichlet_alpha > 0:
        alpha = np.full_like(Nk, fill_value=dirichlet_alpha, dtype=float)
        p = (Nk + alpha - 1.0) / np.sum(Nk + alpha - 1.0)
    else:
        p = Nk / np.sum(Nk)

    beta = beta_current.copy()
    sigma2 = np.array(sigma2_current, dtype=float).copy()

    # Per-component IRLS updates
    frozen = np.zeros(K, dtype=bool)
    for k in range(K):
        w_base = (resp_comp[:, k] * tau_comp[:, k]).astype(float)
        if not np.sum(w_base) > 0:
            frozen[k] = True
            continue  # zero-weight line (gated out): keep its parameters
        # Iterate a couple of times because var_tot depends on beta1
        b = float(beta[k, 1])
        for _ in range(3):
            var_tot = sigma2[k] + sigma_y**2 + (b**2) * (sigma_x**2)
            w = w_base / (var_tot + 1e-12)
            XtWX = X_obs.T @ (w[:, None] * X_obs)
            XtWy = X_obs.T @ (w * y_obs)
            beta[k] = np.linalg.solve(XtWX + 1e-8 * np.eye(2), XtWy)
            b = float(beta[k, 1])

        # Final weights with updated slope for variance update
        var_tot = sigma2[k] + sigma_y**2 + (b**2) * (sigma_x**2)
        w = w_base / (var_tot + 1e-12)
        resid = y_obs - (beta[k, 0] + beta[k, 1] * x_obs)
        num = np.sum(w * (resid**2 - sigma_y**2 - (b**2) * (sigma_x**2)))
        den = np.sum(w) + 1e-12
        sigma2[k] = max(num / den, 1e-4)

    # Repulsive prior on lines (optional)
    if repulsive_rho is not None and repulsive_rho > 0 and K > 1:
        # Push slopes/intercepts apart slightly
        step_size = 1e-3
        for j in range(K):
            grad = np.zeros(2)
            for k in range(K):
                if j == k:
                    continue
                diff = beta[j] - beta[k]
                weight = np.exp(-np.linalg.norm(diff) / repulsive_tau)
                grad += (2 * repulsive_rho / repulsive_tau**2) * diff * weight
            beta[j] = beta[j] + step_size * grad

    # Optional shrinkage of sigma2 toward mean
    if sigma2_regularization is not None and sigma2_regularization > 0 and K > 1:
        mean_sigma2 = np.mean(sigma2)
        sigma2 = (1 - sigma2_regularization) * sigma2 + sigma2_regularization * mean_sigma2

    # Zero-weight lines are not moved by the priors either.
    beta[frozen] = np.asarray(beta_current)[frozen]
    sigma2[frozen] = np.asarray(sigma2_current, dtype=float)[frozen]

    return p, beta, sigma2


def harden_responsibilities(resp, mode="hard", threshold=0.8):
    """
    Convert soft responsibilities to hard or thresholded assignments.

    Parameters
    ----------
    resp : (n, K) array
        Soft responsibilities
    mode : str
        'hard' - convert to one-hot encoding (argmax)
        'threshold' - hard assign if max > threshold, else keep soft
        'soft' - no change (identity)
    threshold : float
        Confidence threshold for 'threshold' mode

    Returns
    -------
    resp_modified : (n, K) array
        Modified responsibilities
    """
    if mode == "soft":
        return resp
    elif mode == "hard":
        # Convert to hard assignments
        resp_hard = np.zeros_like(resp)
        resp_hard[np.arange(len(resp)), resp.argmax(axis=1)] = 1.0
        return resp_hard
    elif mode == "threshold":
        # Hard assign confident points, keep soft for ambiguous
        resp_modified = resp.copy()
        max_resp = resp.max(axis=1)
        confident = max_resp > threshold
        resp_modified[confident] = 0
        rows = np.where(confident)[0]
        cols = resp[confident].argmax(axis=1)
        resp_modified[rows, cols] = 1.0
        return resp_modified
    else:
        raise ValueError(f"Unknown mode: {mode}")


def run_em(
    y,
    X,
    K=2,
    nu=5.0,
    robust="student",
    huber_c=None,
    tol=1e-6,
    maxiter=200,
    seed=0,
    background=None,
    gate_fn=None,
    assignment_mode="soft",
    confidence_threshold=0.8,
    temperature_schedule=None,
    lane_mode=None,
    lane_gamma=0.0,
    lane_lambda=0.0,
    lane_adjacent_only=False,
    lane_mf_iters=3,
    lane_scale="perpoint",
    lane_schedule=None,
    dirichlet_alpha=None,
    repulsive_rho=None,
    repulsive_tau=1.0,
    sigma2_regularization=None,
    init_method="random",
    init_params=None,
    verbose=True,
):
    """
    EM for mixture of linear regressions with flexible assignment strategies.

    Parameters
    ----------
    y : (n,) array
        Response values
    X : (n, d) array
        Design matrix
    K : int
        Number of mixture components (excluding background)
    nu : float
        Degrees of freedom for Student-t (if robust='student')
    robust : str
        'student' for Student-t errors, 'gaussian' for Gaussian errors
    huber_c : float, optional
        Huber constant (not currently used)
    tol : float
        Convergence tolerance
    maxiter : int
        Maximum number of iterations
    seed : int
        Random seed
    background : dict or None
        Background component specification. If provided, must contain 'type' key.
        Examples:
        - {'type': 'uniform'} - uniform over observed y-range
        - {'type': 'uniform', 'y_min': 0, 'y_max': 10} - uniform over [0,10]
        - {'type': 'student', 'nu': 5.0, 'scale': 2.0} - Student-t background
    gate_fn : callable or list of callables, optional
        Gating functions for range-aware assignments. Each function should map
        x values to [0,1] gating weights.
    assignment_mode : str
        'soft' - standard EM with soft responsibilities (default for backward compatibility)
        'threshold' - RECOMMENDED: hard assign confident points (max_resp > confidence_threshold)
        'annealed' - alternative: start soft, gradually harden via temperature schedule
        'hard' - NOT RECOMMENDED: hard-EM with one-hot assignments (prone to poor local optima)
    confidence_threshold : float
        Threshold for 'threshold' mode (default 0.8)
    temperature_schedule : array-like or None
        Temperature values for 'annealed' mode. If None and mode='annealed',
        uses default: linspace(1.0, 0.01, maxiter)
    init_method : str
        Initialization method: 'random' (default), 'quantile', 'kmeans', or 'manual'.
        - 'random': Initialize parameters randomly (may be far from truth)
        - 'quantile': Partition data by x-quantiles, fit OLS in each region
        - 'kmeans': K-means clustering followed by OLS fits
        - 'manual': Use init_params (must provide init_params dict)
    init_params : dict or None
        Manual initialization parameters. Required if init_method='manual'.
        Must contain keys: 'beta', 'sigma2', 'p'. Optional: 'Z' for initial assignments.
    verbose : bool
        Print progress messages (default True)

    Returns
    -------
    dict with keys:
        'p' : (K,) or (K+1,) array - mixing proportions (includes background if used)
        'beta' : (K, d) array - regression coefficients
        'sigma2' : (K,) array - component variances
        'll_history' : list - log-likelihood at each iteration
        'resp' : (n, K) or (n, K+1) array - final responsibilities (Q matrix)
        'hard_labels' : (n,) array - hard label assignments (argmax of resp)
        'assignment_mode' : str - which assignment strategy was used

    Notes
    -----
    Assignment strategies and when to use them:
    - 'soft' (default): Classic EM, uses probabilistic weights. Best for well-separated
      components. Points in overlap regions contribute to ALL components with fractional
      weights, which can bias fits when lines cross.
    - 'hard': Hard-EM, assigns each point to single component. Better for crossing lines
      or overlapping components. May get stuck in local optima.
    - 'threshold': Hybrid approach - hard assign confident points, soft for ambiguous.
      Good compromise for moderate overlap.
    - 'annealed': Starts soft (exploratory), gradually hardens (decisive). Best overall
      performance for crossing lines. Recommended as default for challenging geometries.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape

    # Initialize parameters
    if init_method == "quantile":
        from .initialization import quantile_based_init

        init_params_dict = quantile_based_init(y, X, K, seed=seed)
        beta = init_params_dict["beta"]
        sigma2 = init_params_dict["sigma2"]
        p = init_params_dict["p"]
    elif init_method == "kmeans":
        from .initialization import kmeans_regression_init

        init_params_dict = kmeans_regression_init(y, X, K, seed=seed)
        beta = init_params_dict["beta"]
        sigma2 = init_params_dict["sigma2"]
        p = init_params_dict["p"]
    elif init_method == "manual":
        if init_params is None:
            raise ValueError("init_params must be provided when init_method='manual'")
        beta = init_params["beta"]
        sigma2 = init_params["sigma2"]
        p = init_params["p"]
        if verbose:
            print("Using manual initialization:")
            print(f"  beta:\n{beta}")
            print(f"  sigma2: {sigma2}")
            print(f"  p: {p}")
    else:  # init_method == "random" or other
        beta = rng.normal(scale=0.1, size=(K, d))
        sigma2 = np.ones(K)
        p = np.ones(K) / K

    # Adjust for background if specified
    if background is not None:
        # Reserve some weight for background (e.g., 5%)
        p_bg = 0.05
        p = p * (1 - p_bg)  # Scale down existing proportions
        p = np.concatenate([[p_bg], p])

    # Setup temperature schedule for annealed mode
    if assignment_mode == "annealed":
        if temperature_schedule is None:
            temperature_schedule = np.linspace(1.0, 0.01, maxiter)
        else:
            temperature_schedule = np.asarray(temperature_schedule)
    else:
        temperature_schedule = np.ones(maxiter)  # Fixed temperature = 1.0

    prev_ll = -np.inf
    history = []
    for it in range(maxiter):
        # Determine temperature for this iteration
        temp = temperature_schedule[min(it, len(temperature_schedule) - 1)]

        # Determine effective lane penalties (scaled and scheduled)
        _lane_scale = 1.0
        if lane_scale == "perpoint":
            _lane_scale = 1.0 / max(1, (n - 1))
        elif isinstance(lane_scale, (int, float)) and lane_scale > 0:
            _lane_scale = float(lane_scale)
        _sched = 1.0
        if lane_schedule is not None and len(lane_schedule) > 0:
            _sched = lane_schedule[min(it, len(lane_schedule) - 1)]
        _gamma_eff = lane_gamma * _lane_scale * _sched
        _lambda_eff = lane_lambda * _lane_scale * _sched

        # E-step: compute responsibilities
        if robust == "student":
            resp, log_resp, mu, tau = e_step_student(
                y,
                X,
                beta,
                sigma2,
                p,
                nu=nu,
                temperature=temp,
                background=background,
                gate_fn=gate_fn,
            )
        else:
            resp, log_resp, mu, tau = e_step_gaussian(
                y, X, beta, sigma2, p, temperature=temp, background=background, gate_fn=gate_fn
            )

        # Lane-regularization (optional)
        if lane_mode in ("viterbi", "mrf", "fwbw", "chain") and resp.shape[1] >= 2:
            # define chain order
            try:
                x_vals = X[:, 1]
            except Exception:
                x_vals = np.arange(n)
            order = np.argsort(x_vals)
            inv = np.empty_like(order)
            inv[order] = np.arange(n)
            # component means (n,K)
            mu_comp = mu
            ranks = _rank_components(mu_comp[order])
            base = (
                log_resp
                if "log_resp" in locals() and log_resp.shape == resp.shape
                else np.log(resp + 1e-12)
            )
            base_sorted = base[order]
            bg = (background is not None) and (resp.shape[1] == mu_comp.shape[1] + 1)
            if lane_mode == "viterbi":
                resp_sorted, _ = _viterbi_lane(
                    base_sorted,
                    ranks,
                    gamma=_gamma_eff,
                    lam=_lambda_eff,
                    background=bg,
                    adjacent_only=lane_adjacent_only,
                )
            elif lane_mode == "mrf":
                resp_sorted = _mean_field_lane(
                    base_sorted,
                    ranks,
                    gamma=_gamma_eff,
                    lam=_lambda_eff,
                    background=bg,
                    iters=lane_mf_iters,
                )
            else:  # fwbw or chain
                logT = _build_log_transitions(
                    ranks, _gamma_eff, _lambda_eff, background=bg, adjacent_only=lane_adjacent_only
                )
                resp_sorted = _forward_backward_lane(base_sorted, logT)
            resp = resp_sorted[inv]

        # Apply assignment strategy (harden if needed)
        if assignment_mode in ["hard", "threshold"]:
            resp_for_m = harden_responsibilities(
                resp, mode=assignment_mode, threshold=confidence_threshold
            )
        elif assignment_mode == "annealed":
            # Temperature already applied in E-step, but we can still apply threshold sharpening
            # at very low temperatures if desired. For now, just use soft assignments.
            resp_for_m = resp
        else:  # 'soft'
            resp_for_m = resp

        # M-step: update parameters using (possibly hardened) responsibilities
        p, beta, sigma2 = m_step(
            y,
            X,
            resp_for_m,
            tau,
            huber_c=huber_c,
            has_background=(background is not None),
            dirichlet_alpha=dirichlet_alpha,
            repulsive_rho=repulsive_rho,
            repulsive_tau=repulsive_tau,
            sigma2_regularization=sigma2_regularization,
            beta_current=beta,
            sigma2_current=sigma2,
        )

        # Observed-data log-likelihood from the same mixture terms as the
        # E-step (design X, gated weights and background included); the
        # measurement-error score with zero errors.
        zeros = np.zeros(n)
        logits, _, _ = _mixture_logits_with_errors(
            y,
            X[:, 1] if X.shape[1] > 1 else zeros,  # the E-step gates on X[:, 1]
            zeros,
            zeros,
            beta,
            sigma2,
            p,
            nu if robust == "student" else None,
            background,
            gate_fn,
            mu=X @ beta.T,
        )
        ll = float(np.sum(logsumexp(logits, axis=1)))
        history.append(ll)
        if it > 0 and abs(ll - prev_ll) < tol * (1 + abs(prev_ll)):
            break
        prev_ll = ll

    # Compute hard labels from final responsibilities
    hard_labels_result = hard_labels(resp)

    return {
        "p": p,
        "beta": beta,
        "sigma2": sigma2,
        "ll_history": history,
        "resp": resp,
        "Q": resp,  # Alias for clarity (line-assignment matrix)
        "hard_labels": hard_labels_result,
        "assignment_mode": assignment_mode,
    }


def run_em_with_errors(
    y_obs,
    x_obs,
    sigma_x,
    sigma_y,
    K=2,
    nu=5.0,
    tol=1e-6,
    maxiter=500,
    seed=42,
    assignment_mode="soft",
    confidence_threshold=0.8,
    temperature_schedule=None,
    lane_mode=None,
    lane_gamma=0.0,
    lane_lambda=0.0,
    lane_adjacent_only=False,
    lane_mf_iters=3,
    lane_scale="perpoint",
    lane_schedule=None,
    background=None,
    gate_fn=None,
    dirichlet_alpha=None,
    repulsive_rho=None,
    repulsive_tau=1.0,
    sigma2_regularization=None,
    init_method="random",
    init_params=None,
    verbose=True,
):
    """
    EM for mixture of linear regressions with measurement errors.

    Parameters
    ----------
    y_obs : (n,) array
        Observed y values
    x_obs : (n,) array
        Observed x values
    sigma_x : (n,) array
        Known measurement error std dev in x
    sigma_y : (n,) array
        Known measurement error std dev in y
    K : int
        Number of mixture components
    nu : float
        Degrees of freedom for Student-t (robust estimation)
    tol : float
        Convergence tolerance
    maxiter : int
        Maximum number of iterations
    seed : int
        Random seed
    assignment_mode : str
        'soft', 'threshold', 'annealed', or 'hard'
    confidence_threshold : float
        Threshold for 'threshold' mode (default 0.8)
    temperature_schedule : array-like or None
        Temperature values for 'annealed' mode
    background : dict or None
        Background component specification (same format as in run_em)
    gate_fn : callable or list of callables, optional
        Gating functions for range-aware assignments
    init_method : str, default='random'
        Initialization method: 'random' or 'manual'
        - 'random': Random initialization (default)
        - 'manual': Use provided init_params
    init_params : dict or None
        Manual initialization parameters. Required if init_method='manual'.
        Must contain keys: 'beta', 'sigma2', 'p'. Optional: 'I' for initial hard assignments.
    verbose : bool, default True
        Print progress information during initialization/iterations.

    Returns
    -------
    dict with keys:
        'p' : (K,) array - mixing proportions
        'beta' : (K, 2) array - regression coefficients
        'sigma2' : (K,) array - intrinsic variances
        'll_history' : list - log-likelihood at each iteration
        'resp' : (n, K) array - final responsibilities
        'hard_labels' : (n,) array - hard label assignments
        'assignment_mode' : str - which assignment strategy was used

    """
    rng = np.random.default_rng(seed)
    y_obs = np.asarray(y_obs, dtype=float)
    x_obs = np.asarray(x_obs, dtype=float)
    n = len(y_obs)

    if sigma_x is None and sigma_y is None:
        X = np.column_stack([np.ones(n), x_obs])
        result = run_em(
            y_obs,
            X,
            K=K,
            robust="gaussian" if nu is None else "student",
            nu=nu,
            tol=tol,
            maxiter=maxiter,
            seed=seed,
            background=background,
            gate_fn=gate_fn,
            assignment_mode=assignment_mode,
            confidence_threshold=confidence_threshold,
            temperature_schedule=temperature_schedule,
            lane_mode=lane_mode,
            lane_gamma=lane_gamma,
            lane_lambda=lane_lambda,
            lane_adjacent_only=lane_adjacent_only,
            lane_mf_iters=lane_mf_iters,
            lane_scale=lane_scale,
            lane_schedule=lane_schedule,
            dirichlet_alpha=dirichlet_alpha,
            repulsive_rho=repulsive_rho,
            repulsive_tau=repulsive_tau,
            sigma2_regularization=sigma2_regularization,
            init_method=init_method,
            init_params=init_params,
            verbose=verbose,
        )
        result.setdefault("Q", result.get("resp"))
        result["x_obs"] = x_obs.copy()
        return result

    sigma_x = np.zeros(n, dtype=float) if sigma_x is None else np.asarray(sigma_x, dtype=float)
    sigma_y = np.zeros(n, dtype=float) if sigma_y is None else np.asarray(sigma_y, dtype=float)

    # Initialize parameters
    if init_method == "manual":
        if init_params is None:
            raise ValueError("init_params must be provided when init_method='manual'")
        beta = init_params["beta"].copy()
        sigma2 = init_params["sigma2"].copy()
        p = init_params["p"].copy()
        if verbose:
            print("Using manual initialization:")
            print(f"  beta:\n{beta}")
            print(f"  sigma2: {sigma2}")
            print(f"  p: {p}")
    else:  # random initialization
        # Initialize with simple estimates
        beta = rng.normal(scale=0.1, size=(K, 2))
        sigma2 = np.ones(K)

        # Initialize mixing proportions
        if background is not None:
            # Reserve some weight for background (e.g., 5%)
            p_bg = 0.05
            p = np.concatenate([[p_bg], np.ones(K) * (1 - p_bg) / K])
        else:
            p = np.ones(K) / K

    # Setup temperature schedule for annealed mode
    if assignment_mode == "annealed":
        if temperature_schedule is None:
            temperature_schedule = np.linspace(1.0, 0.01, maxiter)
    else:
        temperature_schedule = [1.0] * maxiter

    history = []
    prev_ll = -np.inf

    for it in range(maxiter):
        # Get temperature for this iteration
        if temperature_schedule is not None and it < len(temperature_schedule):
            temp = temperature_schedule[it]
        else:
            temp = 1.0

        # Compute effective lane penalties for this iteration
        if lane_scale == "perpoint":
            _lane_scale = 1.0 / max(1, (n - 1))
        elif isinstance(lane_scale, (int, float)) and lane_scale > 0:
            _lane_scale = float(lane_scale)
        else:
            _lane_scale = 1.0
        _sched = 1.0
        if lane_schedule is not None and len(lane_schedule) > 0:
            _sched = lane_schedule[min(it, len(lane_schedule) - 1)]
        _gamma_eff = lane_gamma * _lane_scale * _sched
        _lambda_eff = lane_lambda * _lane_scale * _sched

        # E-step with measurement errors
        resp, log_resp, mu, tau = e_step_student_with_errors(
            y_obs,
            x_obs,
            sigma_x,
            sigma_y,
            beta,
            sigma2,
            p,
            nu=nu,
            temperature=temp,
            background=background,
            gate_fn=gate_fn,
        )

        # Lane-regularization (optional)
        if lane_mode in ("viterbi", "mrf", "fwbw", "chain") and resp.shape[1] >= 2:
            # Compute predicted values for ranking
            X_obs = np.column_stack([np.ones(n), x_obs])
            mu = X_obs @ beta.T  # (n, K)

            # define chain order by x_obs
            order = np.argsort(x_obs)
            inv = np.empty_like(order)
            inv[order] = np.arange(n)

            # component means (n,K)
            mu_sorted = mu[order]
            ranks = _rank_components(mu_sorted)

            # Get log responsibilities
            log_resp_sorted = log_resp[order]

            bg = (background is not None) and (resp.shape[1] == mu.shape[1] + 1)
            if lane_mode == "viterbi":
                resp_sorted, _ = _viterbi_lane(
                    log_resp_sorted,
                    ranks,
                    gamma=_gamma_eff,
                    lam=_lambda_eff,
                    background=bg,
                    adjacent_only=lane_adjacent_only,
                )
            elif lane_mode == "mrf":
                resp_sorted = _mean_field_lane(
                    log_resp_sorted,
                    ranks,
                    gamma=_gamma_eff,
                    lam=_lambda_eff,
                    background=bg,
                    iters=lane_mf_iters,
                )
            else:  # fwbw or chain
                logT = _build_log_transitions(
                    ranks, _gamma_eff, _lambda_eff, background=bg, adjacent_only=lane_adjacent_only
                )
                resp_sorted = _forward_backward_lane(log_resp_sorted, logT)
            resp = resp_sorted[inv]

        # Apply assignment hardening if requested
        if assignment_mode == "threshold" and it > maxiter // 4:
            resp = harden_responsibilities(resp, mode="threshold", threshold=confidence_threshold)
        elif assignment_mode == "hard":
            resp = harden_responsibilities(resp, mode="hard")

        # M-step with measurement errors
        # Use x_obs (not x_true!) with proper errors-in-variables variance
        p, beta, sigma2 = m_step_with_errors(
            y_obs,
            x_obs,
            sigma_x,
            sigma_y,
            resp,
            tau,
            beta,  # current beta
            sigma2,
            has_background=(background is not None),
            dirichlet_alpha=dirichlet_alpha,
            repulsive_rho=repulsive_rho,
            repulsive_tau=repulsive_tau,
            sigma2_regularization=sigma2_regularization,
        )

        # Compute log-likelihood for convergence check
        # Use OBSERVED x (x_obs), not latent x_true
        # Observed-data mixture log-likelihood at the new parameters, with
        # the same gates and background as the E-step.
        logits, _, _ = _mixture_logits_with_errors(
            y_obs, x_obs, sigma_x, sigma_y, beta, sigma2, p, nu, background, gate_fn
        )
        ll = float(np.sum(logsumexp(logits, axis=1)))
        history.append(ll)

        if it > 0 and abs(ll - prev_ll) < tol * (1 + abs(prev_ll)):
            break
        prev_ll = ll

    # Compute hard labels from final responsibilities
    hard_labels_result = hard_labels(resp)

    return {
        "p": p,
        "beta": beta,
        "sigma2": sigma2,
        "ll_history": history,
        "resp": resp,
        "Q": resp,
        "hard_labels": hard_labels_result,
        "assignment_mode": assignment_mode,
        "x_obs": x_obs,
    }


# === Lane regularization helpers ===
def _rank_components(mu: np.ndarray) -> np.ndarray:
    """Return ordinal ranks (0..K-1) of component means per row.
    Lowest mean has rank 0. mu shape (n, K).
    """
    return np.argsort(np.argsort(mu, axis=1), axis=1)


def _viterbi_lane(
    emissions_log: np.ndarray,
    ranks: np.ndarray,
    gamma: float = 0.0,
    lam: float = 0.0,
    background: bool = False,
    adjacent_only: bool = False,
):
    """
    Viterbi decode with lane penalty.
    emissions_log: (n, K') log-emissions per state (row-wise constants OK).
    ranks: (n, K) integer ranks for components only (exclude background).
    If background=True, state 0 is treated as background (no rank cost, change cost = gamma).
    Returns (resp_onehot (n,K'), path (n,))
    """
    n, Kp = emissions_log.shape
    comp_start = 1 if background else 0
    K = Kp - comp_start

    score = np.full((n, Kp), -np.inf)
    backp = np.zeros((n, Kp), dtype=np.int32)
    score[0] = emissions_log[0]

    BIG = 1e9
    for i in range(1, n):
        if background:
            r_prev = ranks[i - 1]
            r_next = ranks[i]
            gap = np.abs(r_prev[:, None] - r_next[None, :])
            Ccc = gamma * (1 - np.eye(K)) + lam * gap
            if adjacent_only:
                Ccc = np.where(gap > 1, BIG, Ccc)
            C = np.zeros((Kp, Kp))
            C[1:, 1:] = Ccc
            C[0, 0] = 0.0
            C[0, 1:] = gamma
            C[1:, 0] = gamma
        else:
            r_prev = ranks[i - 1]
            r_next = ranks[i]
            gap = np.abs(r_prev[:, None] - r_next[None, :])
            C = gamma * (1 - np.eye(Kp)) + lam * gap
            if adjacent_only:
                C = np.where(gap > 1, BIG, C)

        prev = score[i - 1][:, None] - C
        backp[i] = np.argmax(prev, axis=0)
        score[i] = emissions_log[i] + prev.max(axis=0)

    path = np.zeros(n, dtype=int)
    path[-1] = np.argmax(score[-1])
    for i in range(n - 2, -1, -1):
        path[i] = backp[i + 1, path[i + 1]]

    resp = np.zeros_like(emissions_log)
    resp[np.arange(n), path] = 1.0
    return resp, path


def _mean_field_lane(
    log_resp: np.ndarray,
    ranks: np.ndarray,
    gamma: float = 0.0,
    lam: float = 0.0,
    background: bool = False,
    iters: int = 3,
):
    """
    Mean-field smoothing with lane penalty.
    log_resp: (n, K')
    ranks: (n, K) for components only.
    """
    n, Kp = log_resp.shape
    comp_start = 1 if background else 0
    K = Kp - comp_start

    lr = log_resp - log_resp.max(axis=1, keepdims=True)
    resp = np.exp(lr)
    resp /= resp.sum(axis=1, keepdims=True)

    for _ in range(max(1, iters)):
        for i in range(n):
            penalty = np.zeros(Kp)
            for nb in (i - 1, i + 1):
                if nb < 0 or nb >= n:
                    continue
                penalty += gamma * (1.0 - resp[nb])
                if K > 0:
                    r_i = ranks[i]
                    r_nb = ranks[nb]
                    if background:
                        gaps = np.zeros(Kp)
                        exp_gap = (
                            np.abs(r_i[:, None] - r_nb[None, :]) * resp[nb, 1:][None, :]
                        ).sum(axis=1)
                        gaps[1:] = exp_gap
                        penalty += lam * gaps
                    else:
                        exp_gap = (np.abs(r_i[:, None] - r_nb[None, :]) * resp[nb][None, :]).sum(
                            axis=1
                        )
                        penalty += lam * exp_gap
            logits = log_resp[i] - penalty
            logits -= logits.max()
            q = np.exp(logits)
            q /= q.sum()
            resp[i] = q
    return resp


def _build_log_transitions(ranks, gamma, lam, background=False, adjacent_only=False):
    """
    Build log-transition matrices for forward-backward algorithm.

    Parameters
    ----------
    ranks : (n, K) array
        Integer ranks for components only (exclude background)
    gamma : float
        Penalty for changing components (transition cost)
    lam : float
        Penalty per rank-gap crossed
    background : bool
        If True, include background as state 0
    adjacent_only : bool
        If True, only allow transitions to adjacent ranks

    Returns
    -------
    logT : list of (K', K') arrays
        Log-transition matrices for each step i→i+1
    """
    n, K = ranks.shape
    Kp = K + (1 if background else 0)
    BIG = 1e12
    logT = []

    for i in range(n - 1):
        if background:
            C = np.zeros((Kp, Kp))  # rows: prev, cols: next
            gap = np.abs(ranks[i][:, None] - ranks[i + 1][None, :])  # (K, K)
            C[1:, 1:] = gamma * (1 - np.eye(K)) + lam * gap
            if adjacent_only:
                C[1:, 1:] = np.where(gap > 1, BIG, C[1:, 1:])
            # Background transitions only pay gamma (no rank penalty)
            C[0, 0] = 0.0
            C[0, 1:] = gamma
            C[1:, 0] = gamma
        else:
            gap = np.abs(ranks[i][:, None] - ranks[i + 1][None, :])
            C = gamma * (1 - np.eye(K)) + lam * gap
            if adjacent_only:
                C = np.where(gap > 1, BIG, C)
        logT.append(-C)

    return logT


def _forward_backward_lane(logE, logT):
    """
    Forward-backward algorithm (exact chain posterior) with lane penalty.

    Computes exact marginal posteriors q_ij for Markov chain model with:
    - Emissions: log p(y_i | z_i=j) from Student-t mixture
    - Transitions: log T_i(j→k) = -γ·1{j≠k} - λ·|rank_j - rank_k|

    This avoids Viterbi's hard assignments (which cause mode collapse) while
    being exact unlike mean-field (which is approximate).

    Parameters
    ----------
    logE : (n, K') array
        Log-emissions (log-space)
    logT : list of (K', K') arrays
        Log-transitions for each step i→i+1 (log-space)

    Returns
    -------
    Q : (n, K') array
        Soft responsibilities (marginal posteriors), rows sum to 1
    """
    n, Kp = logE.shape

    # Forward pass
    alpha = np.empty((n, Kp))
    alpha[0] = logE[0]
    for i in range(1, n):
        # alpha[i-1] shape (Kp,), logT[i-1] shape (Kp, Kp)
        alpha[i] = logE[i] + np.logaddexp.reduce(alpha[i - 1][:, None] + logT[i - 1], axis=0)

    # Backward pass
    beta = np.zeros((n, Kp))
    for i in range(n - 2, -1, -1):
        beta[i] = np.logaddexp.reduce(logT[i] + (logE[i + 1] + beta[i + 1])[None, :], axis=1)

    # Compute posteriors
    logQ = alpha + beta
    logQ -= logQ.max(axis=1, keepdims=True)  # Prevent overflow
    Q = np.exp(logQ)
    Q /= Q.sum(axis=1, keepdims=True)

    return Q


def _sort_by_slope(p, beta, sigma2):
    """
    Sort mixture components by slope (breaking label symmetry).

    Enforces identifiability constraint: β₁,₁ ≤ β₁,₂ ≤ ... ≤ β₁,K

    Parameters
    ----------
    p : (K,) array
        Mixing proportions
    beta : (K, 2) array
        Regression coefficients [intercept, slope]
    sigma2 : (K,) array
        Variances

    Returns
    -------
    p_sorted, beta_sorted, sigma2_sorted : sorted by slope
    """
    if beta.shape[1] < 2:
        return p, beta, sigma2

    # Sort by slope (second column)
    order = np.argsort(beta[:, 1])
    return p[order], beta[order], sigma2[order]


def _repulsive_prior_gradient(beta, tau=1.0):
    """
    Compute gradient of repulsive prior on regression coefficients.

    Prior: -log p(β) = Σⱼ≠k exp(-||βⱼ - βk||²/τ²)

    This penalizes components that are too similar, preventing merging
    of nearly parallel lines.

    Parameters
    ----------
    beta : (K, d) array
        Regression coefficients
    tau : float
        Length scale (smaller = stronger repulsion)

    Returns
    -------
    grad : (K, d) array
        Gradient of penalty w.r.t. beta
    """
    K, d = beta.shape
    grad = np.zeros_like(beta)

    for j in range(K):
        for k in range(K):
            if j == k:
                continue
            diff = beta[j] - beta[k]
            dist2 = np.sum(diff**2)
            # Gradient of exp(-dist²/τ²) w.r.t. β_j
            weight = np.exp(-dist2 / tau**2)
            grad[j] += (-2 / tau**2) * diff * weight

    return grad


def run_em_robust(
    y_obs, x_obs, sigma_x, sigma_y, K=2, nu=5.0, n_starts=10, seeds=None, verbose=True, **kwargs
):
    """
    Run EM with multiple random starts and select best model.

    This is the RECOMMENDED interface for fitting mixture of linear
    regressions with observational errors, as it mitigates local optima.

    Parameters
    ----------
    y_obs : (n,) array
        Observed y values
    x_obs : (n,) array
        Observed x values
    sigma_x : (n,) array
        Known measurement error std dev in x
    sigma_y : (n,) array
        Known measurement error std dev in y
    K : int, default=2
        Number of mixture components
    nu : float, default=5.0
        Degrees of freedom for Student-t (robust estimation)
        nu=5 recommended for moderate outlier robustness
    n_starts : int, default=10
        Number of random initializations to try
        Use 1 for well-separated components, 10-20 for difficult cases
    seeds : list of int, optional
        Random seeds to use for each start
        If None, uses [42, 43, 44, ..., 42+n_starts-1]
    verbose : bool, default=True
        Print progress information
    **kwargs : dict
        Additional arguments passed to run_em_with_errors()

    Returns
    -------
    result : dict
        Best result (by log-likelihood) with keys:
        - 'beta' : (K, 2) array of [intercept, slope] for each component
        - 'sigma2' : (K,) array of intrinsic variances
        - 'p' : (K,) array of mixing proportions
        - 'resp' : (n, K) array of responsibilities
        - 'log_likelihood' : float, final log-likelihood
        - 'all_results' : list of all results from different starts
        - 'all_lls' : list of all log-likelihoods
        - 'best_seed' : int, seed that gave best result

    Notes
    -----
    - Multiple random starts help avoid poor local optima
    - Use LL range (max - min) as diagnostic:
        - Range < 5: Single mode, additional starts unnecessary
        - Range > 10: Multi-modal, more starts beneficial
    - For well-separated components (>2 mag), n_starts=1 sufficient
    - For close spacing (<1.5 mag), use n_starts=15-20

    Examples
    --------
    >>> # Standard usage with moderate difficulty
    >>> result = run_em_robust(y_obs, x_obs, sigma_x, sigma_y, K=4, n_starts=10)
    >>> beta = result['beta']  # (4, 2) array
    >>>
    >>> # Easy case (well-separated), single start
    >>> result = run_em_robust(y_obs, x_obs, sigma_x, sigma_y, K=4, n_starts=1)
    >>>
    >>> # Hard case (close spacing), many starts
    >>> result = run_em_robust(y_obs, x_obs, sigma_x, sigma_y, K=4, n_starts=20)
    >>> ll_range = max(result['all_lls']) - min(result['all_lls'])
    >>> if ll_range > 10:
    >>>     print("Warning: Multi-modal, consider more starts")
    """
    if seeds is None:
        seeds = list(range(42, 42 + n_starts))

    if verbose:
        print(f"Running EM with {n_starts} random starts (nu={nu})...")

    results = []
    for i, seed in enumerate(seeds):
        if verbose and n_starts > 1:
            print(f"  Start {i + 1}/{n_starts} (seed={seed})...", end="")

        inner_kwargs = dict(kwargs)
        inner_kwargs.setdefault("verbose", verbose)
        result = run_em_with_errors(
            y_obs, x_obs, sigma_x, sigma_y, K=K, nu=nu, seed=seed, **inner_kwargs
        )

        # Get final log-likelihood from history
        ll = result["ll_history"][-1] if result["ll_history"] else -np.inf
        result["log_likelihood"] = ll  # Add for convenience

        if verbose and n_starts > 1:
            print(f" LL={ll:.2f}")

        results.append(result)

    # Select best by log-likelihood
    lls = [r["log_likelihood"] for r in results]
    best_idx = np.argmax(lls)
    best_result = results[best_idx]

    # Add diagnostics
    best_result["all_results"] = results
    best_result["all_lls"] = lls
    best_result["best_seed"] = seeds[best_idx]
    best_result["ll_range"] = max(lls) - min(lls) if len(lls) > 1 else 0.0

    # Add hard assignments (argmax of responsibilities)
    if "resp" in best_result:
        best_result["assignments"] = np.argmax(best_result["resp"], axis=1)

    if verbose:
        if n_starts > 1:
            print(
                f"\nBest: Seed {best_result['best_seed']}, LL={best_result['log_likelihood']:.2f}"
            )
            print(f"LL range: [{min(lls):.2f}, {max(lls):.2f}], Δ={best_result['ll_range']:.2f}")
            if best_result["ll_range"] > 10:
                print("⚠️  Warning: Large LL range suggests multi-modality")
                print("   Consider using more random starts (n_starts=15-20)")
            elif best_result["ll_range"] < 5:
                print("✅ Small LL range indicates consistent convergence")
        else:
            print(f"LL={best_result['log_likelihood']:.2f}")

    return best_result
