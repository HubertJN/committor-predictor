"""Tests for committor.training_data."""

import numpy as np

from committor import training_data


def test_uniform_subset_is_balanced():
    pb = np.random.default_rng(0).beta(0.3, 0.3, size=20000)
    rows = training_data.uniform_subset(pb)
    counts = np.histogram(pb[rows], bins=np.linspace(0, 1, 11))[0]
    assert np.all(counts == counts[1])
    assert np.array_equal(rows, np.unique(rows))


def test_test_positions_size_and_determinism():
    a = training_data.test_positions(1001)
    assert a.size == 201 and np.unique(a).size == 201
    assert np.array_equal(a, training_data.test_positions(1001))
