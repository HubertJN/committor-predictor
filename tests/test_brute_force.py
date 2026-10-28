"""Tests for committor.brute_force."""

import numpy as np
import pytest

from committor import brute_force, paths
from conftest import require


def test_fit_lambda_recovers_rate_of_exponential_data():
    """With K(t) = n (1 - exp(-lam t)) exactly, the fit returns lam."""
    n, lam = 3328, 2e-4
    t = np.arange(0, 20000, 100.0)
    K = n * (1 - np.exp(-lam * t))
    fit, se, converged = brute_force.fit_lambda(n, t, K)
    assert converged
    assert fit == pytest.approx(lam, rel=1e-6)
    assert se > 0


def test_fit_lambda_rejects_unsorted_times():
    with pytest.raises(ValueError):
        brute_force.fit_lambda(10, np.array([0.0, 2.0, 1.0]), np.array([0, 1, 2]))


def test_rate_from_fraction_reproduces_stored_rate():
    d = brute_force.read(require(paths.nucleation_file("0.550_0.070")))
    fit = brute_force.rate_from_fraction(d["frac"], d["n"], d["L"], d["sample_interval"])
    assert fit["rate"] == pytest.approx(d["rate_per_site"], rel=1e-10)
