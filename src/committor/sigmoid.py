"""Cluster size to committor: the anchored sigmoid fitted for LGCS and FK.

sigmoid(x) is a logistic in x shifted and rescaled so that sigmoid(0) = 0 and
sigmoid(x) -> 1 as x -> inf. It is fitted to the true committor by least
squares, on the same configurations it is then evaluated on.
"""

import numpy as np
from scipy.optimize import curve_fit


def sigmoid(x, k, x0):
    base = 1.0 / (1.0 + np.exp(-k * (x - x0)))
    base0 = 1.0 / (1.0 + np.exp(k * x0))
    return (base - base0) / (1.0 - base0 + 1e-10)


def fit_sigmoid(x, y):
    """Least-squares (k, x0) of sigmoid(x) to y; (0.1, median x) if the fit fails."""
    p0 = [0.1, float(np.median(x))]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            k, x0 = curve_fit(sigmoid, x, y, p0=p0, maxfev=10000)[0]
            return float(k), float(x0)
        except RuntimeError:
            return tuple(p0)


def fitted(x, y):
    """sigmoid(x) with parameters fitted to y."""
    return sigmoid(x, *fit_sigmoid(x, y))
