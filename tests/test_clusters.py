"""Tests for committor.clusters."""

import numpy as np

from committor import clusters


def _grid_with_wrapping_strip(L=8):
    """Up spins in columns 0 and L-1: one cluster of 2L if periodic, two of L if open."""
    g = -np.ones((1, L, L), dtype=np.int8)
    g[0, :, 0] = 1
    g[0, :, -1] = 1
    return g


def test_lgcs_periodic_joins_across_boundary():
    g = _grid_with_wrapping_strip()
    assert clusters.lgcs(g, periodic=True)[0] == 16
    assert clusters.lgcs(g, periodic=False)[0] == 8


def test_lgcs_all_down_and_all_up():
    g = np.stack([-np.ones((8, 8), np.int8), np.ones((8, 8), np.int8)])
    assert np.array_equal(clusters.lgcs(g, periodic=True), [0, 64])
    assert np.array_equal(clusters.lgcs(g, periodic=False), [0, 64])


def test_fk_bounded_by_lgcs_open():
    """An FK cluster is a subset of a geometric cluster, so the mean largest
    FK cluster never exceeds the open-boundary LGCS."""
    rng = np.random.default_rng(1)
    g = np.where(rng.random((4, 16, 16)) < 0.6, 1, -1).astype(np.int8)
    fk = clusters.fk(g, 0.55, 0.07, n_draws=4)
    assert np.all(fk <= clusters.lgcs(g, periodic=False) + 1e-12)
    assert np.all(fk > 0)


def test_fk_parallel_matches_serial():
    """Seeding by global index makes the split across processes irrelevant."""
    rng = np.random.default_rng(2)
    g = np.where(rng.random((300, 8, 8)) < 0.5, 1, -1).astype(np.int8)
    idx = np.arange(1000, 1300)
    serial = clusters.fk(g, 0.55, 0.07, indices=idx, n_draws=2)
    parallel = clusters.fk_parallel(g, 0.55, 0.07, indices=idx, n_draws=2, workers=3)
    assert np.array_equal(serial, parallel)
