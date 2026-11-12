"""MSM rates for one condition and coordinate, from the trajectory table.

This is the glue between committor.database and committor.msm: the state bounds
of each coordinate, the counts, and where the results are written.

State bounds
------------
q_A, the edge of the parent basin, is measured for every coordinate: the
BASIN_QUANTILE quantile of the coordinate BASIN_LAG sweeps after an all-down
start (committor.msm.parent_basin_bound), with a floor for cnn.

q_B, the edge of the stable basin, holds the basin separation fixed across the
coordinates by tying each to the LGCS bound lgcs_qB of config/conditions.csv:
    cnn            CNN_QB
    lgcs           lgcs_qB
    size_perimeter, size_perimeter_its, fk, magnetisation
                   the mean of the coordinate over the labelled configurations
                   whose LGCS is within WINDOW * lgcs_qB of lgcs_qB if there are
                   at least MIN_DIRECT of them, otherwise a straight line of the
                   coordinate against LGCS, fitted over the labelled
                   configurations with LGCS at or above the median, at lgcs_qB
"""

import numpy as np
import pandas as pd

from committor import brute_force, conditions, database, msm, paths

N_BINS = {"cnn": msm.CNN_BINS}
WINDOW = 0.1
MIN_DIRECT = 20
SCAN_LAMBDAS = np.round(np.linspace(-1.0, 3.0, 41), 2)


def stable_basin_bound(condition, name, labelled_values=None):
    """q_B of coordinate `name`; see the module docstring.

    labelled_values, the coordinate on every labelled configuration, defaults to
    the labelled table's column `name`.
    """
    if name == "cnn":
        return msm.CNN_QB
    if name == "lgcs":
        return condition.lgcs_qB
    labelled = database.read_labelled(condition.tag)
    lgcs = labelled["lgcs"].to_numpy()
    values = labelled[name].to_numpy() if labelled_values is None else np.asarray(labelled_values)
    near = np.abs(lgcs - condition.lgcs_qB) <= WINDOW * condition.lgcs_qB
    if near.sum() >= MIN_DIRECT:
        return float(values[near].mean())
    upper = lgcs >= np.median(lgcs)
    slope, intercept = np.polyfit(lgcs[upper], values[upper], 1)
    return float(slope * condition.lgcs_qB + intercept)


def state_bounds(condition, name, basin_values, labelled_values=None):
    """(q_A, q_B) of coordinate `name`.

    Parameters
    ----------
    condition : committor.conditions.Condition
    name : str
    basin_values : numpy.ndarray
        The coordinate BASIN_LAG sweeps after an all-down start.
    labelled_values : numpy.ndarray, optional
        See stable_basin_bound.
    """
    floor = msm.CNN_QA_FLOOR if name == "cnn" else None
    return (msm.parent_basin_bound(basin_values, floor=floor),
            stable_basin_bound(condition, name, labelled_values))


def counts(condition, name):
    """Count matrices at every stored lag, and the state bounds used.

    Returns
    -------
    counts : dict of int -> numpy.ndarray
    q_A, q_B : float
    """
    return counts_from_trajectories(condition, name, *database.read_trajectories(condition.tag, name))


def counts_from_trajectories(condition, name, lags, seeded, basin, labelled_values=None):
    """As counts, from the coordinate along the trajectories (database.read_trajectories)."""
    q_A, q_B = state_bounds(condition, name, basin[:, list(lags).index(msm.BASIN_LAG)],
                            labelled_values)
    if not q_A < q_B:
        raise ValueError(f"{name} of {condition.tag}: q_A = {q_A:.4g} is not below q_B = {q_B:.4g}")
    edges = msm.state_edges(q_A, q_B, N_BINS.get(name, msm.CLUSTER_BINS))
    edges = msm.merge_empty_states(seeded[:, 0], edges)
    return msm.counts_from_values(seeded, lags[1:], edges), q_A, q_B


def scan_size_perimeter(condition, lambdas=SCAN_LAMBDAS):
    """Slowest implied timescale of the MSM on n + lambda P, for each lambda.

    n is the lgcs column and P the perimeter column of both tables. Every MSM
    is built as for any other coordinate (20 states; q_A from the basin runs,
    q_B by the rule for fk and magnetisation). The timescales are compared
    around one reference lag, the lag selected for lambda = 0 (the LGCS up to
    its q_B rule), since a timescale grows with the lag it is measured at: its
    is the mean slowest timescale over that lag and its two neighbours (the
    lags of the plateau test), which damps the noise of a single lag. No
    committor or brute-force rate is used.

    Returns
    -------
    pandas.DataFrame with lambda, its (NaN where the state bounds cannot be
    set) and ref_lag.
    """
    lags, n_seeded, n_basin = database.read_trajectories(condition.tag, "lgcs")
    _, p_seeded, p_basin = database.read_trajectories(condition.tag, "perimeter")
    labelled = database.read_labelled(condition.tag)

    def timescales(lam):
        C, _, _ = counts_from_trajectories(
            condition, "size_perimeter_its", lags, n_seeded + lam * p_seeded,
            n_basin + lam * p_basin, labelled["lgcs"] + lam * labelled["perimeter"])
        return msm.timescales(C)

    reference = timescales(0.0)
    k = list(reference["lags"]).index(reference["selected_lag"])
    around = slice(max(k - 1, 0), k + 2)
    its = []
    for lam in lambdas:
        try:
            its.append(float(np.mean(timescales(lam)["timescales"][around, 0])))
        except ValueError:  # q_A not below q_B
            its.append(np.nan)
    return pd.DataFrame({"lambda": lambdas, "its": its,
                         "ref_lag": int(reference["selected_lag"])})


def choose_lambda(scan):
    """lambda with the longest timescale after a 3-point running mean over lambda.

    The running mean keeps a single noisy lambda from deciding; NaNs are ignored.

    Returns
    -------
    float, and the smoothed timescales as a numpy.ndarray in the order of scan.
    """
    its = scan["its"].to_numpy()
    smoothed = pd.Series(its).rolling(3, center=True, min_periods=2).mean().to_numpy(copy=True)
    smoothed[np.isnan(its)] = np.nan
    return float(scan["lambda"].iloc[int(np.nanargmax(smoothed))]), smoothed


def run(condition, name, rng_seed=0, n_bootstrap=1000, plateau_threshold=msm.PLATEAU_THRESHOLD,
        save=True):
    """Build counts, analyse every lag and optionally save both.

    Returns
    -------
    dict as from msm.analyse, plus q_A and q_B.
    """
    C, q_A, q_B = counts(condition, name)
    L = database.lattice_size(condition.tag)
    result = msm.analyse(C, L, np.random.default_rng(rng_seed), n_bootstrap, plateau_threshold)
    result.update(q_A=q_A, q_B=q_B)
    if save:
        out = paths.count_matrix_file(condition.tag, name)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, lags=np.array(sorted(C)), **{f"C_m{m}": C[m] for m in C})
        np.savez(paths.msm_file(condition.tag, name), **result)
    return result


def brute_force_rate(tag):
    """Brute-force fit of the GASP nucleation file of `tag` (committor.brute_force.fit)."""
    return brute_force.fit(paths.nucleation_file(tag))


def condition(tag):
    return next(c for c in conditions.load_conditions() if c.tag == tag)
