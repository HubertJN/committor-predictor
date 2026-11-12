"""Nonparametric committor fidelity of a coordinate: E[p_B|q], Var[p_B|q] and omega^2.

The coordinate q is cut into equal-occupancy bins and the brute-force committor
y is averaged within each bin. The correlation ratio

    eta^2 = SS_between / SS_total = Var(E[y|q]) / Var(y)

is invariant under any monotonic relabelling of q. With k bins eta^2 is
biased upwards, so it is also reported bin-corrected as

    omega^2 = (SS_between - (k - 1) MS_within) / (SS_total + MS_within),
    MS_within = SS_within / (n - k).

The residual scatter sqrt(SS_within / n) = sqrt(E[Var(y|q)]) is the RMS error
of the best possible committor estimate that is a function of q alone.

Every coordinate of a condition is scored on the same configurations: the
held-out test set of its CNN (committor.database.test_set), which no model was
trained or selected on.
"""

import numpy as np
import pandas as pd

from committor import coordinates, database

N_BINS = 20
N_BOOT = 200
BOOT_SEED = 12345


def equal_occupancy_bins(values, n_bins):
    """Bin of each value, with bins of roughly equal occupancy.

    The edges are the quantiles of `values`; repeated edges are merged, so tied
    values always share a bin and there can be fewer than n_bins bins.

    Parameters
    ----------
    values : array_like, shape (n,)
    n_bins : int

    Returns
    -------
    numpy.ndarray of int, shape (n,)
        Bin labels 0..k-1, increasing with value.
    """
    values = np.asarray(values, dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        return np.zeros(values.size, dtype=int)
    return np.clip(np.digitize(values, edges[1:-1]), 0, edges.size - 2)


def conditional_stats(q, y, n_bins=20):
    """Conditional mean and variance of y given q, and the fidelity scalars.

    Bins holding fewer than two points (possible only with heavy ties) are
    dropped from every sum.

    Parameters
    ----------
    q : array_like, shape (n,)
        Coordinate.
    y : array_like, shape (n,)
        Committor labels.
    n_bins : int

    Returns
    -------
    dict
        centres, mean, var (ddof=1), counts: per-bin arrays of the mean q,
        mean y, variance of y and occupancy; eta2, omega2, rms_residual: floats.
    """
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    labels = equal_occupancy_bins(q, n_bins)
    counts = np.bincount(labels)
    kept = np.flatnonzero(counts >= 2)
    mask = np.isin(labels, kept)
    q, y, labels = q[mask], y[mask], labels[mask]
    counts = counts[kept]

    centres = np.array([q[labels == b].mean() for b in kept])
    means = np.array([y[labels == b].mean() for b in kept])
    variances = np.array([y[labels == b].var(ddof=1) for b in kept])

    n, k = y.size, kept.size
    ss_total = float(np.sum((y - y.mean()) ** 2)) if n else 0.0
    ss_between = float(np.sum(counts * (means - y.mean()) ** 2)) if n else 0.0
    ss_within = ss_total - ss_between
    eta2 = ss_between / ss_total if ss_total > 0 else np.nan
    if ss_total > 0 and n > k > 1:
        ms_within = ss_within / (n - k)
        omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
    else:
        omega2 = np.nan
    return {
        "centres": centres,
        "mean": means,
        "var": variances,
        "counts": counts,
        "eta2": float(eta2),
        "omega2": float(omega2),
        "rms_residual": float(np.sqrt(ss_within / n)) if n else np.nan,
    }


def prediction_scores(z, pb, n_bins=20):
    """How well predicted log-odds z match committor labels pb.

    Returns
    -------
    dict with omega2 and rms_residual (conditional_stats of pb against z),
    rmse_p (RMSE of sigmoid(z) against pb) and logodds_rmse (RMSE of z against
    logit(pb) over labels with 0.01 < p_B < 0.99).
    """
    z, pb = np.asarray(z, dtype=float), np.asarray(pb, dtype=float)
    stats = conditional_stats(z, pb, n_bins)
    inner = (pb > 0.01) & (pb < 0.99)
    return {"omega2": stats["omega2"], "rms_residual": stats["rms_residual"],
            "rmse_p": float(np.sqrt(np.mean((1.0 / (1.0 + np.exp(-z)) - pb) ** 2))),
            "logodds_rmse": float(np.sqrt(np.mean(
                (z[inner] - np.log(pb[inner] / (1 - pb[inner]))) ** 2)))}


def bootstrap_omega2(q, y, n_bins=20, n_boot=200, rng=None, level=0.95):
    """Percentile bootstrap interval of omega^2, resampling (q, y) pairs.

    The bins are recomputed for every resample.

    Parameters
    ----------
    q, y : array_like, shape (n,)
    n_bins : int
    n_boot : int
    rng : numpy.random.Generator, optional
    level : float

    Returns
    -------
    (float, float)
        Lower and upper bounds; (nan, nan) if n_boot <= 0.
    """
    if n_boot <= 0:
        return np.nan, np.nan
    rng = np.random.default_rng() if rng is None else rng
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        values.append(conditional_stats(q[idx], y[idx], n_bins)["omega2"])
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return float(low), float(high)


def summary(conditions, names=coordinates.NAMES, n_bins=N_BINS, n_boot=N_BOOT, seed=BOOT_SEED):
    """Fidelity of every coordinate at every condition, on the test set.

    One generator is shared by all bootstraps, in the order condition then
    coordinate.

    Parameters
    ----------
    conditions : sequence of committor.conditions.Condition
    names : sequence of str
        Coordinates, columns of the labelled table.
    n_bins, n_boot, seed : int

    Returns
    -------
    pandas.DataFrame, one row per condition and coordinate, with columns beta,
    h, regime, coordinate, n (test configurations), eta2, omega2, omega2_low,
    omega2_high (95% bootstrap interval) and rms_residual.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in conditions:
        table = database.test_set(c.tag)[1]
        pb = table["pb"].to_numpy()
        for name in names:
            q = table[name].to_numpy()
            stats = conditional_stats(q, pb, n_bins)
            low, high = bootstrap_omega2(q, pb, n_bins, n_boot, rng)
            rows.append({
                "beta": c.beta, "h": c.h, "regime": c.regime, "coordinate": name, "n": len(pb),
                "eta2": stats["eta2"], "omega2": stats["omega2"], "omega2_low": low,
                "omega2_high": high, "rms_residual": stats["rms_residual"],
            })
    return pd.DataFrame(rows)
