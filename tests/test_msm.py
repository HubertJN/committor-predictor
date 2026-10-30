"""Tests for committor.msm."""

import numpy as np
import pytest

from committor import msm
from conftest import OLD_DATA, require


def test_assign_states_puts_out_of_range_values_in_end_states():
    edges = msm.state_edges(0.0, 1.0, 4)
    s = msm.assign_states(np.array([-0.5, 0.0, 0.1, 0.99, 1.0, 1.5]), edges)
    assert s[0] == 0 and s[-1] == len(edges)
    assert np.all(np.diff(s) >= 0)


def test_counts_from_values_totals():
    rng = np.random.default_rng(0)
    seeds, frames = rng.random(10), rng.random((10, 4, 3))
    C = msm.counts_from_values(seeds, frames, [8, 16, 32], msm.state_edges(0.1, 0.9, 5))
    assert sorted(C) == [8, 16, 32]
    assert all(c.sum() == 40 for c in C.values())


def test_transition_matrix_rows():
    T = msm.transition_matrix(np.array([[1, 3], [0, 0]]))
    assert np.allclose(T, [[0.25, 0.75], [0.0, 0.0]])


@pytest.mark.parametrize("cv, threshold", [("cnn", 0.1), ("fk", 0.2)])
def test_analyse_reproduces_stored_analysis(cv, threshold):
    """Selected lag, rate and CI match the stored deeptime analysis at (0.550, 0.070)."""
    c_file = require(OLD_DATA / f"C_matrices_0.550_0.070_{cv}.npz")
    stored = np.load(require(OLD_DATA / f"msm_analysis_0.550_0.070_{cv}.npz"))
    with np.load(c_file) as C:
        counts = {int(k[3:]): C[k] for k in C.files}
    with pytest.warns(Warning):
        r = msm.analyse(counts, 64, np.random.default_rng(0), plateau_threshold=threshold)
    i = list(r["lags"]).index(r["selected_lag"])
    assert r["selected_lag"] == int(stored["selected_m"])
    assert r["rate"][i] == pytest.approx(float(stored["nucleation_rate"]), rel=1e-12)
    assert r["rate_low"][i] == pytest.approx(float(stored["nucleation_rate_ci_low"]), rel=1e-12)
    assert r["rate_high"][i] == pytest.approx(float(stored["nucleation_rate_ci_high"]), rel=1e-12)


def test_merge_empty_states():
    """Empty interior states merge with a neighbour; q_A, q_B and occupied edges stay."""
    edges = msm.state_edges(0.0, 1.0, 5)  # interior states span 0.2-wide bins
    full = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    assert np.array_equal(msm.merge_empty_states(full, edges), edges)

    middle_empty = np.array([0.1, 0.3, 0.7, 0.9])  # state 3, [0.4, 0.6), empty
    assert np.allclose(msm.merge_empty_states(middle_empty, edges), [0.0, 0.2, 0.4, 0.8, 1.0])

    last_empty = np.array([0.1, 0.3, 0.5, 0.7])  # last interior state, [0.8, 1.0), empty
    merged = msm.merge_empty_states(last_empty, edges)
    assert np.allclose(merged, [0.0, 0.2, 0.4, 0.6, 1.0])
    C = msm.counts_from_values(last_empty, np.tile(last_empty[:, None, None], (1, 2, 1)), [8], merged)
    assert np.all(C[8][1:-1].sum(axis=1) > 0)
