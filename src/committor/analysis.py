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
    fk, magnetisation
                   the mean of the coordinate over the labelled configurations
                   whose LGCS is within WINDOW * lgcs_qB of lgcs_qB if there are
                   at least MIN_DIRECT of them, otherwise a straight line of the
                   coordinate against LGCS, fitted over the labelled
                   configurations with LGCS at or above the median, at lgcs_qB
    neg_energy     the STABLE_QUANTILE quantile over the trajectory frames whose
                   LGCS exceeds half the lattice. It cannot be tied to lgcs_qB:
                   the energy rises as a nucleus forms and falls again only once
                   the up phase has taken over, so near-critical configurations
                   have a lower neg_energy than the parent basin.
"""

import numpy as np
import pandas as pd

from committor import conditions, database, msm, paths

N_BINS = {"cnn": msm.CNN_BINS}
WINDOW = 0.1
MIN_DIRECT = 20
STABLE_QUANTILE = 0.15


def stable_basin_bound(condition, name):
    """q_B of coordinate `name`; see the module docstring."""
    if name == "cnn":
        return msm.CNN_QB
    if name == "lgcs":
        return condition.lgcs_qB
    if name == "neg_energy":
        table = pd.read_parquet(paths.coordinates_file(condition.tag), columns=["lgcs", name])
        flipped = table[name][table["lgcs"] > 0.5 * database.lattice_size(condition.tag) ** 2]
        if flipped.empty:
            raise ValueError(f"no trajectory frame of {condition.tag} reaches the stable phase")
        return float(flipped.quantile(STABLE_QUANTILE))
    labelled = database.read_labelled(condition.tag)
    lgcs, values = labelled["lgcs"].to_numpy(), labelled[name].to_numpy()
    near = np.abs(lgcs - condition.lgcs_qB) <= WINDOW * condition.lgcs_qB
    if near.sum() >= MIN_DIRECT:
        return float(values[near].mean())
    upper = lgcs >= np.median(lgcs)
    slope, intercept = np.polyfit(lgcs[upper], values[upper], 1)
    return float(slope * condition.lgcs_qB + intercept)


def state_bounds(condition, name, basin_values):
    """(q_A, q_B) of coordinate `name`.

    Parameters
    ----------
    condition : committor.conditions.Condition
    name : str
    basin_values : numpy.ndarray
        The coordinate BASIN_LAG sweeps after an all-down start.
    """
    floor = msm.CNN_QA_FLOOR if name == "cnn" else None
    return msm.parent_basin_bound(basin_values, floor=floor), stable_basin_bound(condition, name)


def counts(condition, name):
    """Count matrices at every stored lag, and the state bounds used.

    Returns
    -------
    counts : dict of int -> numpy.ndarray
    q_A, q_B : float
    """
    lags, seeded, basin = database.read_trajectories(condition.tag, name)
    q_A, q_B = state_bounds(condition, name, basin[:, list(lags).index(msm.BASIN_LAG)])
    if not q_A < q_B:
        raise ValueError(f"{name} of {condition.tag}: q_A = {q_A:.4g} is not below q_B = {q_B:.4g}")
    edges = msm.state_edges(q_A, q_B, N_BINS.get(name, msm.CLUSTER_BINS))
    edges = msm.merge_empty_states(seeded[:, 0], edges)
    return msm.counts_from_values(seeded, lags[1:], edges), q_A, q_B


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
    """Brute-force nucleation rate per site per sweep from the GASP nucleation file."""
    with np.load(paths.nucleation_file(tag)) as d:
        return float(np.atleast_1d(d["rate_per_site"])[0])


def condition(tag):
    return next(c for c in conditions.load_conditions() if c.tag == tag)
