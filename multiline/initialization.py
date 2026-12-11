"""Initialization utilities for MultiLine mixture models.

Manual initialization from user-specified lines, and the 'kmeans' and
'quantile' starts that ``em_with_lane.run_em`` documents.
"""

import numpy as np


def manual_init(y, X, K, intercepts, slopes, x_ranges=None, sigma2=None, p=None, seed=None):
    """Manual initialization with user-specified parameters for each component.

    Parameters
    ----------
    y : (n,) array
        Response values
    X : (n, d) array
        Design matrix (typically [1, x])
    K : int
        Number of components
    intercepts : array-like, shape (K,)
        Starting intercept for each line
    slopes : array-like, shape (K,)
        Starting slope for each line
    x_ranges : list of tuples or None
        List of (x_min, x_max) for each component. If provided, used to create
        initial hard assignments based on x-proximity. If None, uses uniform assignment.
    sigma2 : array-like or None
        Starting variance for each component. If None, uses 0.1 for all.
    p : array-like or None
        Mixing proportions. If None, uses uniform 1/K.
    seed : int or None
        Random seed

    Returns
    -------
    params : dict
        Initial parameters: {'beta', 'sigma2', 'p', 'Z'}

    Examples
    --------
    >>> # Initialize 3 lines with specific slopes and intercepts
    >>> init = manual_init(
    ...     y, X, K=3,
    ...     intercepts=[-4.0, -3.5, -5.0],
    ...     slopes=[-2.8, -3.0, -1.5],
    ...     x_ranges=[(1.0, 1.5), (1.5, 2.5), (2.5, 3.5)],
    ...     sigma2=[0.1, 0.1, 0.1],
    ...     p=[0.3, 0.5, 0.2]
    ... )
    """
    if seed is not None:
        np.random.seed(seed)

    n, d = X.shape
    intercepts = np.asarray(intercepts)
    slopes = np.asarray(slopes)

    if len(intercepts) != K or len(slopes) != K:
        raise ValueError(f"intercepts and slopes must have length K={K}")

    # Construct beta matrix
    if d == 2:
        # [intercept, slope]
        beta_init = np.column_stack([intercepts, slopes])
    else:
        # For higher dimensions, use intercepts as first column, slopes as second
        beta_init = np.zeros((K, d))
        beta_init[:, 0] = intercepts
        if d > 1:
            beta_init[:, 1] = slopes

    # Set variances
    if sigma2 is None:
        sigma2_init = np.full(K, 0.1)
    else:
        sigma2_init = np.asarray(sigma2)
        if len(sigma2_init) != K:
            raise ValueError(f"sigma2 must have length K={K}")

    # Set mixing proportions
    if p is None:
        p_init = np.ones(K) / K
    else:
        p_init = np.asarray(p)
        if len(p_init) != K:
            raise ValueError(f"p must have length K={K}")
        p_init = p_init / p_init.sum()  # Normalize

    # Initialize assignments
    Z_init = np.zeros((n, K))

    if x_ranges is not None:
        # Assign points to components based on x-ranges
        x_vals = X[:, 1] if d > 1 else np.zeros(n)

        for i in range(n):
            x_i = x_vals[i]
            # Find which component(s) this point could belong to
            in_range = np.zeros(K, dtype=bool)
            for k, (x_min, x_max) in enumerate(x_ranges):
                if x_min <= x_i <= x_max:
                    in_range[k] = True

            if in_range.any():
                # Assign to component with best fit (smallest residual)
                residuals = np.abs(y[i] - (beta_init[:, 0] + beta_init[:, 1] * x_i))
                residuals[~in_range] = np.inf
                best_k = np.argmin(residuals)
                Z_init[i, best_k] = 1.0
            else:
                # Point not in any range - assign uniformly
                Z_init[i, :] = 1.0 / K
    else:
        # No x-ranges specified - use soft uniform assignment
        Z_init[:, :] = 1.0 / K

    return {
        "beta": beta_init,
        "sigma2": sigma2_init,
        "p": p_init,
        "Z": Z_init,
    }


def _ols_by_group(y, X, labels, K):
    """Per-group least-squares lines, residual variances and group fractions."""
    n, d = X.shape
    beta = np.zeros((K, d))
    sigma2 = np.ones(K)
    p = np.zeros(K)
    fallback = np.linalg.lstsq(X, y, rcond=None)[0]
    for k in range(K):
        m = labels == k
        p[k] = m.mean()
        if m.sum() >= d:
            beta[k] = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
            r = y[m] - X[m] @ beta[k]
            sigma2[k] = max(float(np.var(r)), 1e-4)
        else:
            beta[k] = fallback
    p = np.maximum(p, 1e-3)
    return {"beta": beta, "sigma2": sigma2, "p": p / p.sum()}


def kmeans_regression_init(y, X, K, seed=None):
    """K-means on standardized (x, y), then a least-squares line per cluster.

    ``X`` is the design matrix with the intercept column first; clustering
    uses the remaining columns and y.
    """
    from sklearn.cluster import KMeans

    feats = np.column_stack([X[:, 1:], y])
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-12)
    labels = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(feats)
    return _ols_by_group(y, X, labels, K)


def quantile_based_init(y, X, K, seed=None):
    """Split the data into K bins of the first covariate; one line per bin.

    The covariate is column 1 of an [intercept, x, ...] design, or column 0
    of a one-column (through-origin) design.
    """
    if X.shape[1] == 1:
        if np.allclose(X[:, 0], X[0, 0]):
            raise ValueError("quantile init needs a covariate; X is intercept-only")
        x = X[:, 0]
    else:
        x = X[:, 1]
    edges = np.quantile(x, np.linspace(0, 1, K + 1))
    labels = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, K - 1)
    return _ols_by_group(y, X, labels, K)
