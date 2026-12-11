"""
Created on Fri Feb 28 12:51:27 2014

@author: paul
"""

import numpy as np

# General distributions/utility functions not specific to the
# multiline problem.


def rinvchisq(nu, scale, size=None):
    if size is None:
        size = [1]
    return (nu * scale) / np.random.chisquare(df=nu, size=size)


def dinvchisq_noconst(x, nu, scale, log_scale=False):
    # Density of Inverse-chi^{2} ignoring normalizing constant:
    if log_scale:
        ret = -(0.5 * scale + 1.0) * np.log(x) - 0.5 * nu * scale / x
    else:
        ret = (x ** (-(0.5 * scale + 1.0))) * np.exp(-0.5 * nu * scale / x)
    return ret
