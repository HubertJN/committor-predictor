"""Tests for committor.fidelity."""

import numpy as np
import pytest

from committor import fidelity


def test_bins_have_equal_occupancy_and_keep_ties_together():
    labels = fidelity.equal_occupancy_bins(np.arange(100.0), 10)
    assert np.array_equal(np.bincount(labels), np.full(10, 10))
    assert np.all(np.diff(labels) >= 0)
    tied = np.repeat([1.0, 2.0, 3.0], [50, 25, 25])
    labels = fidelity.equal_occupancy_bins(tied, 10)
    for value in (1.0, 2.0, 3.0):
        assert np.unique(labels[tied == value]).size == 1


def test_coordinate_that_determines_y_has_unit_eta2():
    q = np.repeat(np.arange(20.0), 50)
    s = fidelity.conditional_stats(q, q / 19, 20)
    assert s["eta2"] == pytest.approx(1.0)
    assert s["omega2"] == pytest.approx(1.0)
    # SS_within is a difference of sums, so only zero to rounding
    assert s["rms_residual"] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(s["mean"], np.arange(20) / 19)


def test_statistics_are_invariant_under_monotonic_relabelling():
    rng = np.random.default_rng(0)
    q = rng.uniform(0, 1, 2000)
    y = np.clip(q + rng.normal(0, 0.1, q.size), 0, 1)
    a = fidelity.conditional_stats(q, y, 20)
    b = fidelity.conditional_stats(np.exp(5 * q), y, 20)
    for key in ("eta2", "omega2", "rms_residual"):
        assert a[key] == pytest.approx(b[key])
    assert np.allclose(a["mean"], b["mean"])


def test_anova_decomposition():
    rng = np.random.default_rng(1)
    q = rng.uniform(0, 1, 1000)
    y = q**2 + rng.normal(0, 0.2, q.size)
    s = fidelity.conditional_stats(q, y, 20)
    n, k = y.size, s["counts"].size
    ss_total = np.sum((y - y.mean()) ** 2)
    ss_within = np.sum((s["counts"] - 1) * s["var"])
    assert s["eta2"] == pytest.approx(1 - ss_within / ss_total)
    assert s["rms_residual"] == pytest.approx(np.sqrt(ss_within / n))
    ms_within = ss_within / (n - k)
    expected = (ss_total - ss_within - (k - 1) * ms_within) / (ss_total + ms_within)
    assert s["omega2"] == pytest.approx(expected)
    assert s["omega2"] < s["eta2"]


def test_omega2_is_near_zero_for_an_unrelated_coordinate():
    rng = np.random.default_rng(2)
    s = fidelity.conditional_stats(rng.uniform(size=5000), rng.uniform(size=5000), 20)
    assert s["eta2"] > 0
    assert abs(s["omega2"]) < 0.01


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(3)
    q = rng.uniform(0, 1, 1000)
    y = q + rng.normal(0, 0.2, q.size)
    omega2 = fidelity.conditional_stats(q, y, 20)["omega2"]
    low, high = fidelity.bootstrap_omega2(q, y, 20, 100, np.random.default_rng(4))
    assert low < omega2 < high
    assert np.isnan(fidelity.bootstrap_omega2(q, y, 20, 0)).all()
