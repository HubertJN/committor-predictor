"""MSM rates for one condition and coordinate, from the trajectory table.

This is the glue between committor.database and committor.msm: the state bounds
of each coordinate, the counts, and where the results are written.

Every coordinate is built the same way: msm.N_BINS equal-width states between
q_A and q_B, in the coordinate's MSM scale (msm_scale). That is its own units,
except for a committor estimate in (0, 1), cnn, which is used as its log-odds
logit(p) (clipped to [LOGIT_EPS, 1 - LOGIT_EPS]), the argument of the sigmoid
as in likelihood-maximised reaction coordinates; size_perimeter is already a
log-odds. Equal-width states in p itself would put the whole pre-barrier region,
where p stays near 0, into one or two states. The tables keep p; only the MSM
and the bounds below use the log-odds, and q_A and q_B in rates.csv are in it.

State bounds
------------
q_A, the edge of the parent basin, is measured for every coordinate: the
BASIN_QUANTILE quantile of the coordinate BASIN_LAG sweeps after an all-down
start (committor.msm.parent_basin_bound).

q_B, the edge of the stable basin, holds the basin separation fixed across the
coordinates by tying each to the LGCS bound lgcs_qB of config/conditions.csv
(the brute-force rate counts a nucleation by the largest cluster too):
    lgcs           lgcs_qB
    every other    the mean of the coordinate over the labelled configurations
                   whose LGCS is within WINDOW * lgcs_qB of lgcs_qB if there are
                   at least MIN_DIRECT of them, otherwise a straight line of the
                   coordinate against LGCS, fitted over the labelled
                   configurations with LGCS at or above the median, at lgcs_qB
"""

import numpy as np

from committor import brute_force, conditions, database, msm, paths

LOGIT = ("cnn",)
LOGIT_EPS = 1e-6
WINDOW = 0.1
MIN_DIRECT = 20


def msm_scale(name, values):
    """The coordinate in the scale its MSM is built on: log-odds for LOGIT, else unchanged."""
    if name not in LOGIT:
        return values
    p = np.clip(np.asarray(values, dtype=np.float64), LOGIT_EPS, 1.0 - LOGIT_EPS)
    return np.log(p / (1.0 - p))


def stable_basin_bound(condition, name):
    """q_B of coordinate `name`, in its MSM scale; see the module docstring."""
    if name == "lgcs":
        return condition.lgcs_qB
    labelled = database.read_labelled(condition.tag)
    lgcs, values = labelled["lgcs"].to_numpy(), msm_scale(name, labelled[name].to_numpy())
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
        The coordinate BASIN_LAG sweeps after an all-down start, in its MSM scale.
    """
    return msm.parent_basin_bound(basin_values), stable_basin_bound(condition, name)


def counts(condition, name):
    """Count matrices at every stored lag, and the state bounds used.

    Returns
    -------
    counts : dict of int -> numpy.ndarray
    q_A, q_B : float
    """
    lags, seeded, basin = database.read_trajectories(condition.tag, name)
    seeded, basin = msm_scale(name, seeded), msm_scale(name, basin)
    q_A, q_B = state_bounds(condition, name, basin[:, list(lags).index(msm.BASIN_LAG)])
    if not q_A < q_B:
        raise ValueError(f"{name} of {condition.tag}: q_A = {q_A:.4g} is not below q_B = {q_B:.4g}")
    edges = msm.state_edges(q_A, q_B, msm.N_BINS)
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
    """Brute-force fit of the GASP nucleation file of `tag` (committor.brute_force.fit)."""
    return brute_force.fit(paths.nucleation_file(tag))


def condition(tag):
    return next(c for c in conditions.load_conditions() if c.tag == tag)
