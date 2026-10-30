"""MSM rates for one condition and CV, from the CV database.

This is the glue between committor.database and committor.msm: which stored
values a CV uses, how its state bounds are set, and where results are written.

CV names accepted here are those of committor.database plus
lgcs_legacy  seeds from periodic LGCS, frames and basin from open-boundary
             LGCS: the mixture the original markov.py used. Kept only to
             reproduce published rates; use lgcs (periodic throughout).
"""

import numpy as np

from committor import conditions, database, msm, paths

N_BINS = {"cnn": msm.CNN_BINS}


def cv_data(tag, cv):
    """Lags and seed, frame and basin values of `cv` (see the module docstring)."""
    if cv == "lgcs_legacy":
        data = database.read_cv(tag, "lgcs_open")
        data["seeds"] = database.read_cv(tag, "lgcs")["seeds"]
        return data
    return database.read_cv(tag, cv)


def state_bounds(condition, cv, basin_values):
    """(q_A, q_B) for `cv`: q_A from the basin reference run, q_B fixed or tabulated."""
    if cv == "cnn":
        return msm.parent_basin_bound(basin_values, floor=msm.CNN_QA_FLOOR), msm.CNN_QB
    q_B = condition.fk_qB if cv == "fk" else condition.lgcs_qB
    return msm.parent_basin_bound(basin_values), q_B


def counts(condition, cv):
    """Count matrices at every stored lag, and the state bounds used.

    Returns
    -------
    counts : dict of int -> numpy.ndarray
    q_A, q_B : float
    """
    data = cv_data(condition.tag, cv)
    lags = list(data["lags"])
    basin = data["basin"][:, :, lags.index(msm.BASIN_LAG)].ravel()
    q_A, q_B = state_bounds(condition, cv, basin)
    edges = msm.state_edges(q_A, q_B, N_BINS.get(cv, msm.CLUSTER_BINS))
    edges = msm.merge_empty_states(data["seeds"], edges)
    return msm.counts_from_values(data["seeds"], data["frames"], lags, edges), q_A, q_B


def run(condition, cv, rng_seed=0, n_bootstrap=1000, plateau_threshold=msm.PLATEAU_THRESHOLD,
        save=True):
    """Build counts, analyse every lag and optionally save both.

    Returns
    -------
    dict as from msm.analyse, plus q_A and q_B.
    """
    C, q_A, q_B = counts(condition, cv)
    L = int(database.read_attrs(condition.tag)["L"])
    result = msm.analyse(C, L, np.random.default_rng(rng_seed), n_bootstrap, plateau_threshold)
    result.update(q_A=q_A, q_B=q_B)
    if save:
        out = paths.count_matrix_file(condition.tag, cv)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, lags=np.array(sorted(C)), **{f"C_m{m}": C[m] for m in C})
        np.savez(paths.msm_file(condition.tag, cv), **result)
    return result


def brute_force_rate(tag):
    """Brute-force nucleation rate per site per sweep from the GASP nucleation file."""
    with np.load(paths.nucleation_file(tag)) as d:
        return float(np.atleast_1d(d["rate_per_site"])[0])


def condition(tag):
    return next(c for c in conditions.load_conditions() if c.tag == tag)
