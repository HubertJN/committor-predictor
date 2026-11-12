"""Markov state models on a one-dimensional coordinate: states, counts, rates and lag selection.

States
------
A coordinate value q is assigned to one of n_bins + 2 states using
edges = linspace(q_A, q_B, n_bins + 1):
    state 0            q < q_A         (parent basin A)
    states 1..n_bins   q_A <= q <= q_B (np.digitize(q, edges))
    state n_bins + 1   q > q_B or q == q_B (stable basin B)

Interior states that no trajectory starts in are merged with a neighbour
(merge_empty_states), so every row of C is populated.

Counts
------
C[i, j] at lag m counts trajectories that start in state i and are in state j
m sweeps later. Every trajectory contributes one count per lag.

Rate
----
For each lag the first n states are lumped into A, choosing the smallest n
whose lumped self-retention exceeds 0.5. The row-normalised transition matrix
gives the mean first passage time from A to the last state, with the last state
as absorbing target (its own row does not enter; if no trajectory starts in
the last state its row is set to stay there), and the rate per site is
1 / (MFPT * L^2). The MFPT is deeptime's solve for the MFPT of every state, not
MarkovStateModel.mfpt, which weights the origin by the stationary distribution
and so returns NaN once the last state traps all of it. Its confidence interval
comes from resampling each row of C from a multinomial with that row's total
and frequencies.

Lag selection
-------------
The selected lag is the smallest lag inside a plateau of the slowest implied
timescale (relative spread over three consecutive lags <= PLATEAU_THRESHOLD).
If there is none, it is the lag with the smallest Chapman-Kolmogorov error
||T(m)^2 - T(2m)|| among the lags with a finite slowest timescale. (At a lag too
short for any trajectory to reach B the timescale is infinite, the error is
trivially small and the rate is zero.)
"""

import numpy as np
from deeptime.markov.msm import MarkovStateModel
from deeptime.markov.tools.analysis import mfpt

CNN_BINS = 40
CLUSTER_BINS = 20
BASIN_QUANTILE = 0.85
BASIN_LAG = 8
CNN_QA_FLOOR = 0.01
CNN_QB = 0.995
RETENTION_THRESHOLD = 0.5
PLATEAU_THRESHOLD = 0.1


# ---------------------------------------------------------------- states

def parent_basin_bound(basin_values, floor=None):
    """q_A: the BASIN_QUANTILE quantile of the coordinate BASIN_LAG sweeps after an all-down start.

    Parameters
    ----------
    basin_values : numpy.ndarray
        Coordinate of the basin reference frames at lag BASIN_LAG.
    floor : float, optional
        Lower limit on q_A (CNN_QA_FLOOR for the learned committor).
    """
    q_A = float(np.quantile(basin_values, BASIN_QUANTILE))
    return max(q_A, floor) if floor is not None else q_A


def state_edges(q_A, q_B, n_bins):
    return np.linspace(q_A, q_B, n_bins + 1)


def merge_empty_states(start_values, edges):
    """Remove interior edges until at least one trajectory starts in every interior state.

    A state no trajectory starts in has an empty row of C, and the transition
    matrix is then not stochastic. Each such state is merged with the state
    above it (by dropping its upper edge), or with the state below if it is
    the last interior state. q_A and q_B are never moved, so with no empty
    states the edges are returned unchanged.

    Parameters
    ----------
    start_values : numpy.ndarray
        Coordinate at the start of each trajectory.
    edges : numpy.ndarray
        From state_edges.

    Returns
    -------
    numpy.ndarray, a subset of edges with the same first and last entries.
    """
    edges = np.asarray(edges, dtype=float)
    while len(edges) > 2:
        occupied = np.bincount(assign_states(start_values, edges), minlength=len(edges) + 1)
        empty = np.flatnonzero(occupied[1:len(edges)] == 0) + 1
        if empty.size == 0:
            break
        i = empty[0]
        edges = np.delete(edges, i if i < len(edges) - 1 else i - 1)
    return edges


def assign_states(values, edges):
    """Map coordinate values to states 0 .. len(edges); see the module docstring."""
    values = np.asarray(values)
    states = np.digitize(values, edges)
    states[values < edges[0]] = 0
    states[values > edges[-1]] = len(edges)
    return states


def count_matrix(start_states, end_states, n_states):
    """C[i, j] = number of (start, end) pairs with start state i and end state j.

    Parameters
    ----------
    start_states, end_states : numpy.ndarray of int, same shape
    n_states : int

    Returns
    -------
    numpy.ndarray of int64, shape (n_states, n_states)
    """
    flat = np.ravel(start_states) * n_states + np.ravel(end_states)
    return np.bincount(flat, minlength=n_states**2).reshape(n_states, n_states)


def counts_from_values(values, lags, edges):
    """Count matrices at every lag from the coordinate along each trajectory.

    Parameters
    ----------
    values : numpy.ndarray, shape (n_trajectories, n_lags + 1)
        Coordinate at the start of each trajectory, then after each of `lags`.
    lags : sequence of int, length n_lags
    edges : numpy.ndarray
        From state_edges.

    Returns
    -------
    dict of int -> numpy.ndarray of int64, shape (len(edges) + 1,) * 2
    """
    n_states = len(edges) + 1
    states = assign_states(values, edges)
    return {
        int(lag): count_matrix(states[:, 0], states[:, k + 1], n_states)
        for k, lag in enumerate(lags)
    }


# ---------------------------------------------------------------- one lag

def transition_matrix(C):
    """Row-normalise C; empty rows stay zero."""
    C = np.asarray(C, dtype=float)
    rows = C.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rows > 0, C / rows, 0.0)


def lump_parent_basin(C, threshold=RETENTION_THRESHOLD):
    """Lump the first n states of C into one, for the smallest n whose
    self-retention C[:n, :n].sum() / C[:n].sum() exceeds `threshold`.

    Returns
    -------
    C_lumped : numpy.ndarray
    n : int
        Number of states lumped (1 if none qualified).
    retention : float
    """
    C = np.asarray(C)
    for n in range(1, C.shape[0]):
        total = C[:n].sum()
        retention = C[:n, :n].sum() / total if total > 0 else np.nan
        if np.isfinite(retention) and retention > threshold:
            break
    else:
        n = 1
        retention = C[0, 0] / C[0].sum() if C[0].sum() > 0 else np.nan
    if n == 1:
        return C.copy(), 1, float(retention)
    m = C.shape[0] - n + 1
    out = np.zeros((m, m), dtype=C.dtype)
    out[0, 0] = C[:n, :n].sum()
    out[0, 1:] = C[:n, n:].sum(axis=0)
    out[1:, 0] = C[n:, :n].sum(axis=1)
    out[1:, 1:] = C[n:, n:]
    return out, n, float(retention)


def rate_from_transition_matrix(T, lag, L):
    """Rate per site: 1 / (MFPT from the first to the last state) / L^2.

    NaN if the MFPT equations are singular, which happens when the last state
    cannot be reached from some state.
    """
    try:
        return 1.0 / mfpt(T, target=[T.shape[0] - 1], tau=lag)[0] / (L * L)
    except np.linalg.LinAlgError:
        return np.nan


def rate_interval(C, lag, L, rng, n_samples=1000, confidence=0.95):
    """Bootstrap interval on the rate by multinomial resampling of each row of C."""
    C = np.asarray(C, dtype=float)
    T = transition_matrix(C)
    row_totals = C.sum(axis=1).astype(int)
    rates = []
    for _ in range(n_samples):
        sample = np.zeros_like(C)
        for i, n in enumerate(row_totals):
            if n > 0:
                sample[i] = rng.multinomial(n, T[i])
        rate = rate_from_transition_matrix(transition_matrix(sample), lag, L)
        if np.isfinite(rate):
            rates.append(rate)
    if not rates:
        return np.nan, np.nan
    alpha = 1.0 - confidence
    low, high = np.quantile(rates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


# ---------------------------------------------------------------- all lags

def plateau_score(slowest_its):
    """Relative spread (max - min) / mean of three consecutive slowest timescales."""
    its = np.asarray(slowest_its, dtype=float)
    if its.size < 3 or not np.all(np.isfinite(its)):
        return np.inf
    return float((its.max() - its.min()) / max(float(np.mean(np.abs(its))), 1e-300))


def select_lag(lags, plateau, ck_error, threshold=PLATEAU_THRESHOLD):
    """Pick a lag as described in the module docstring.

    Parameters
    ----------
    lags : sequence of int, increasing
    plateau, ck_error : dict of lag -> float

    Returns
    -------
    lag : int
    has_plateau : bool
    """
    scores = [(plateau[lag], ck_error[lag], lag) for lag in lags]
    in_plateau = [s for s in scores if s[0] <= threshold]
    if in_plateau:
        return int(min(in_plateau, key=lambda s: (s[2], s[0], s[1]))[2]), True
    return int(min((s[1], s[2]) for s in scores)[1]), False


def timescales(counts, plateau_threshold=PLATEAU_THRESHOLD):
    """Implied timescales at every lag and the selected lag, without the rates.

    Parameters
    ----------
    counts : dict of int -> numpy.ndarray
    plateau_threshold : float

    Returns
    -------
    dict with lags, timescales (n_lags, 3), selected_lag and has_plateau.
    """
    result = _lag_analysis(counts, plateau_threshold)
    return {key: result[key] for key in ("lags", "timescales", "selected_lag", "has_plateau")}


def _lag_analysis(counts, plateau_threshold):
    """Lumping, transition matrices, timescales, plateau, CK error and lag selection."""
    lags = sorted(counts)
    lumped, n_lumped, retention, T, its = {}, {}, {}, {}, {}
    for lag in lags:
        lumped[lag], n_lumped[lag], retention[lag] = lump_parent_basin(counts[lag])
        T[lag] = transition_matrix(lumped[lag])
        if not T[lag][-1].any():
            T[lag][-1, -1] = 1.0  # no trajectory starts in B: it only absorbs
        msm = MarkovStateModel(transition_matrix=T[lag], lagtime=lag, reversible=False)
        its[lag] = np.full(3, np.nan)
        ts = np.asarray(msm.timescales()[:3], dtype=float)
        its[lag][: ts.size] = ts

    plateau = {lag: np.inf for lag in lags}
    for i in range(1, len(lags) - 1):
        plateau[lags[i]] = plateau_score([its[lag][0] for lag in lags[i - 1:i + 2]])

    ck_error = {}
    for lag in lags:
        twice = 2 * lag
        if twice in T and T[twice].shape == T[lag].shape and np.isfinite(its[lag][0]):
            ck_error[lag] = float(np.linalg.norm(T[lag] @ T[lag] - T[twice]))
        else:
            ck_error[lag] = np.inf

    selected, has_plateau = select_lag(
        lags, plateau, ck_error, threshold=plateau_threshold
    )
    return {
        "lags": np.asarray(lags),
        "lumped": lumped,
        "T": T,
        "timescales": np.asarray([its[lag] for lag in lags]),
        "plateau": np.asarray([plateau[lag] for lag in lags]),
        "ck_error": np.asarray([ck_error[lag] for lag in lags]),
        "n_lumped": np.asarray([n_lumped[lag] for lag in lags]),
        "retention": np.asarray([retention[lag] for lag in lags]),
        "selected_lag": selected,
        "has_plateau": has_plateau,
    }


def analyse(counts, L, rng, n_bootstrap=1000, plateau_threshold=PLATEAU_THRESHOLD):
    """Rate and diagnostics at every lag, and the selected lag.

    Parameters
    ----------
    counts : dict of int -> numpy.ndarray
        Count matrix for each lag.
    L : int
    rng : numpy.random.Generator
        Used for the bootstrap, lag by lag in increasing order.
    n_bootstrap : int
    plateau_threshold : float

    Returns
    -------
    dict with per-lag arrays (lags, rate, rate_low, rate_high, timescales,
    plateau, ck_error, n_lumped, retention) and selected_lag, has_plateau.
    """
    result = _lag_analysis(counts, plateau_threshold)
    lumped, T = result.pop("lumped"), result.pop("T")
    rate, low, high = [], [], []
    for lag in result["lags"]:
        rate.append(rate_from_transition_matrix(T[lag], lag, L))
        lo, hi = rate_interval(lumped[lag], lag, L, rng, n_samples=n_bootstrap)
        low.append(lo)
        high.append(hi)
    return {
        "lags": result["lags"],
        "rate": np.asarray(rate),
        "rate_low": np.asarray(low),
        "rate_high": np.asarray(high),
        **{key: result[key] for key in ("timescales", "plateau", "ck_error", "n_lumped",
                                        "retention", "selected_lag", "has_plateau")},
    }
