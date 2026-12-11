#!/usr/bin/env python2
"""Simulation of data from mixture models of curves."""

__author__ = "Paul Baines and Nick Ulle"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def sim_multiline(n, f, g, p, sd, verbose=False):
    """Simulate a mixture of curves.

    Args:
        n           number of points to simulate
        f           functions defining the lines
        g           functions to simulate x values
        p           probabilities of line memberships
        sd          standard deviation of Gaussian errors per line
        verbose     whether to give verbose output
    """
    # TODO: Add error-checking.
    n_classes = len(p)
    y = np.empty(n)
    x = np.empty(n)

    # Simulate memberships:
    I = np.random.multinomial(1, p, size=n)
    m = np.sum(I, axis=0)  # colsums

    # Simulate x's:
    for j in range(n_classes):
        # Simulate m[j] samples of x from g[j].
        tmp_x = g[j](m[j])

        # Compute y.
        tmp_y = f[j](tmp_x) + np.random.normal(loc=0.0, scale=sd[j], size=m[j])

        # Store the results.
        ixes = I[:, j].astype("bool")
        x[ixes] = tmp_x
        y[ixes] = tmp_y

    if verbose:
        print("Mixture memberships:")
        print(m)

    # Return:
    return {"data": {"X": x, "y": y}, "pars": {"I": I, "p": p, "sigma_sq": sd**2}}


def sim_multilinear(n, a, b, g, p, sd, verbose=False):
    """Simulate a mixture of lines.

    This is a linear version of sim_multiline(), which accepts a vector of
    intercepts and a vector of slopes (of the same length).

    Args:
        n           number of points to simulate
        a           intercepts of the lines
        b           slopes of the lines
        g           functions to simulate x values
        p           probabilities of line memberships
        sd          standard deviation of Gaussian errors per line
        verbose     whether to give verbose output
    """
    # Simulate with sim_multiine().
    f = make_lines(a, b)
    ret = sim_multiline(n=n, f=f, g=g, p=p, sd=sd, verbose=verbose)

    # Append a and parameters:
    ret["pars"]["a"] = a
    ret["pars"]["b"] = b

    return ret


def sim_multilinear_with_errors(
    n, a, b, g, p, sd, sigma_x_frac=0.005, sigma_y_frac=0.02, verbose=False
):
    """Simulate a mixture of lines with measurement errors in both x and y.

    This extends sim_multilinear() to include known measurement errors.
    The intrinsic scatter is controlled by 'sd', while measurement errors
    are specified as fractions of the range of x and y values.

    Args:
        n               number of points to simulate
        a               intercepts of the lines
        b               slopes of the lines
        g               functions to simulate x values
        p               probabilities of line memberships
        sd              standard deviation of intrinsic Gaussian errors per line
        sigma_x_frac    measurement error in x as fraction of x range (default: 0.005 = 0.5%)
        sigma_y_frac    measurement error in y as fraction of y range (default: 0.02 = 2%)
        verbose         whether to give verbose output

    Returns:
        Dictionary with:
            data: dict with keys X_obs, y_obs, sigma_x, sigma_y, X_true, y_true
            pars: dict with keys I, p, sigma_sq, a, b
    """
    # First simulate true values
    ret = sim_multilinear(n=n, a=a, b=b, g=g, p=p, sd=sd, verbose=verbose)

    # Extract true values
    x_true = ret["data"]["X"]
    y_true = ret["data"]["y"]

    # Compute ranges for scaling measurement errors
    x_range = np.max(x_true) - np.min(x_true)
    y_range = np.max(y_true) - np.min(y_true)

    # Generate measurement error standard deviations
    # These could be constant or vary per observation
    sigma_x = np.full(n, sigma_x_frac * x_range)
    sigma_y = np.full(n, sigma_y_frac * y_range)

    # Add measurement errors to get observed values
    x_obs = x_true + np.random.normal(0, sigma_x)
    y_obs = y_true + np.random.normal(0, sigma_y)

    # Update return dictionary
    ret["data"] = {
        "X_obs": x_obs,
        "y_obs": y_obs,
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
        "X_true": x_true,
        "y_true": y_true,
    }

    if verbose:
        print(f"Intrinsic scatter (sd): {sd}")
        print(f"Measurement error in x: {sigma_x_frac * 100:.2f}% of x range = {sigma_x[0]:.4f}")
        print(f"Measurement error in y: {sigma_y_frac * 100:.2f}% of y range = {sigma_y[0]:.4f}")
        print(f"Ratio sigma_y / sigma_j: {sigma_y[0] / sd[0]:.2f} (component 1)")

    return ret


def make_lines(a, b):
    """Make linear functions.

    Args:
        a   intercepts of the lines
        b   slopes of the lines

    Returns:
        A list of linear functions.
    """
    n_classes = len(a)
    if len(b) != n_classes:
        raise Exception("'a' and 'b' must have same length.")

    # Use a factory function to make each function.
    def make_f(a, b):
        def f(x):
            return a + b * x

        return f

    f = []
    for j in range(n_classes):
        f.append(make_f(a=a[j], b=b[j]))

    return f


def make_rnorms(loc, sd=None):
    """Make random normal generators.

    Args:
    """
    n_classes = len(loc)
    if sd is None:
        sd = np.repeat(1.0, n_classes)
    elif len(sd) != n_classes:
        raise Exception("'loc' and 'sd' must have same length.")

    def make_f(loc, sd):
        def f(n):
            return np.random.normal(loc, sd, size=n)

        return f

    f = []
    for j in range(n_classes):
        f.append(make_f(loc=loc[j], sd=sd[j]))

    return f


def same_data(x, y, verbose=True):
    """Check if two simulated data sets are the same."""
    if x.keys() != ["pars", "data"]:
        raise Exception(
            "'x' is not a simulated mixture " + "(use 'sim_multiline' or 'sim_multilinear'"
        )
    if y.keys() != ["pars", "data"]:
        raise Exception(
            "'y' is not a simulated mixture " + "(use 'sim_multiline' or 'sim_multilinear'"
        )
    for key in x:
        if y[key].keys() != x[key].keys():
            raise Exception("'x' and 'y' do not have matching keys")
    # Compare pars:
    for inner_key in x[key]:
        # inner elements are np arrays
        if np.any(x[key][inner_key] != y[key][inner_key]):
            if verbose:
                print("Elements differ at ['" + key + "']['" + inner_key + "']")
            return False
    # All good.
    return True


def main():
    n = 1000
    K = 2  # only 2 or 3 or work (TODO: Generalize...)

    # Make a+b*xbar roughly constant (with b roughly constant too)
    # So a = c - b*xbar
    means = np.array([0.0, 2.5, 5.0])
    c = 3.0
    b = np.repeat(0.6, 3)
    a = c - b * means

    f = make_lines(a, b)
    g = make_rnorms(means)

    f = f[0:K]
    a = a[0:K]
    b = b[0:K]
    g = g[0:K]

    sd = np.array([0.25, 0.18, 0.24])[0:K]
    if K == 2:
        p = np.array([0.4, 0.6])
    elif K == 3:
        p = np.array([0.4, 0.4, 0.2])
    else:
        raise Exception("'K' must be 2 or 3")

    verbose = True

    # Set the seed:
    rseed = 232480
    np.random.seed(rseed)

    # Simulate from the linear multiline model:
    data = sim_multilinear(n=n, a=a, b=b, g=g, p=p, sd=sd, verbose=verbose)

    # An equivalent method of generating the data, using the
    # more flexible simulation function:
    np.random.seed(rseed)
    dat = sim_multiline(n=n, f=f, g=g, p=p, sd=sd, verbose=verbose)
    # Append coefficients:
    dat["pars"]["a"] = a
    dat["pars"]["b"] = b

    ###########################################################
    # Verify that both methods generated the same data:
    if same_data(dat, data):
        print("Passed: both datasets generated are equivalent")
    else:
        raise Exception("Mismatch between 'sim_multiline' and 'sim_multilinear'")
    ###########################################################

    plt.scatter(dat["data"]["X"], dat["data"]["y"])
    for j in range(0, K):
        ixes = dat["pars"]["I"][:, j].astype(bool)
        plt.plot(dat["data"]["X"][ixes], a[j] + (b[j] * dat["data"]["X"][ixes]), c="r")
    plt.show()

    plt.scatter(data["data"]["X"], data["data"]["y"])
    for j in range(0, K):
        ixes = data["pars"]["I"][:, j].astype(bool)
        plt.plot(data["data"]["X"][ixes], a[j] + (b[j] * data["data"]["X"][ixes]), c="r")
    plt.show()

    # Print stufff
    print("x range: " + str(np.min(dat["data"]["X"])) + " -- " + str(np.max(dat["data"]["X"])))
    print("y range: " + str(np.min(dat["data"]["y"])) + " -- " + str(np.max(dat["data"]["y"])))
    print("a:")
    print(a)
    print("b:")
    print(b)
    print("p:")
    print(p)
    print("v:")
    print(v)
    print("sigma_sq:")
    print(v**2)

    # Write data to file:
    df = pd.DataFrame(dat["data"])
    df.to_csv("data/sim_data_K_" + str(K) + ".txt", index=False)

    # Write slopes/intercepts to file:
    ab = {k: dat["pars"][k] for k in ("a", "b", "p", "sigma_sq")}
    ab = pd.DataFrame(ab)
    ab.to_csv("data/sim_pars_K_" + str(K) + ".txt", index=False)

    # Write membership indicators to file:
    Ivals = pd.DataFrame(dat["pars"]["I"])
    Ivals.to_csv("data/sim_ind_K_" + str(K) + ".txt", index=False)


if __name__ == "__main__":
    main()
