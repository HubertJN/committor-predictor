"""Brute-force nucleation rates from the nucleated fraction of a GASP swarm.

Model
-----
After an induction time t_ind, every unnucleated system nucleates at rate
lambda, so the cumulative count is K(t) = n (1 - exp(-lambda (t - t_ind))).
t_ind is the last sample before the first nucleation. Rates per site are
lambda / L^2.

Likelihood
----------
Sample i is taken dt_i after sample i-1. Of the R_i systems still unnucleated
at sample i-1, k_i nucleate in that interval, each independently with
probability p_i = 1 - exp(-lambda dt_i), so k_i ~ Binomial(R_i, p_i). Write
dp_i for the derivative of p_i with respect to lambda, dt_i exp(-lambda dt_i).
The log-likelihood

    log L(lambda) = sum_i [k_i log p_i + (R_i - k_i) log(1 - p_i)]

has the score (its derivative)

    U(lambda) = sum_i dp_i (k_i - R_i p_i) / (p_i (1 - p_i)).

Fisher scoring
--------------
lambda is the root of U = 0, found by Fisher scoring: Newton-Raphson on U, but
with the expected information in place of the observed one (minus the second
derivative of log L). The expected information of a binomial count is

    I(lambda) = sum_i R_i dp_i^2 / (p_i (1 - p_i)),

and each iteration sets lambda <- lambda + U(lambda) / I(lambda). It needs only
first derivatives of p_i, and I > 0 always, so the step goes uphill in log L.
The start is the lambda that matches the final nucleated fraction,
-log(1 - K_end / n) / t_end. A step that would make lambda <= 0 is replaced by
halving lambda, and the iteration stops when lambda changes by less than a
relative tol.

Uncertainty
-----------
At the maximum, Var(lambda) is approximately 1 / I(lambda), so the standard
error is 1 / sqrt(I) (expected, not observed, information) and the interval
is lambda +- 1.96 se, the normal 95% one.

Input files (nucleation_{tag}.npz) are written by GASP; this module only fits.
"""

import numpy as np
from scipy.optimize import minimize_scalar


def fit_lambda(n, times, K):
    """Maximum-likelihood nucleation rate lambda from cumulative event counts.

    Each of the n systems nucleates at a constant rate lambda, so a system that
    has survived to the start of interval i nucleates within it with
    probability p_i = 1 - exp(-lambda dt_i). The new events dK_i are then
    Binomial(remaining_i, p_i), and the log-likelihood is

        sum_i dK_i log p_i - (remaining_i - dK_i) lambda dt_i.

    It is maximised over log(lambda), which keeps lambda positive. The standard
    error is 1 / sqrt(I), with I the Fisher information

        I = sum_i remaining_i dt_i^2 exp(-lambda dt_i) / p_i.

    Parameters
    ----------
    n : int
        Number of systems.
    times : numpy.ndarray, shape (m,)
        Strictly increasing sample times, measured from t_ind.
    K : numpy.ndarray, shape (m,)
        Cumulative number nucleated at each time.

    Returns
    -------
    lam, se : float
    converged : bool
    """
    t = np.asarray(times, dtype=float)
    K = np.asarray(K, dtype=float)
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")
    if np.any(np.diff(K) < 0) or K[0] < 0 or K[-1] > n:
        raise ValueError("K must be nondecreasing in [0, n]")
    if K[-1] == 0:
        raise ValueError("no system nucleated, so lambda has no finite estimate above zero")

    dt = np.diff(t, prepend=0.0)                  # length of each interval
    dK = np.diff(K, prepend=0.0)                  # new nucleations in each interval
    remaining = n - (K - dK)                      # survivors at the start of each interval

    def neg_log_likelihood(log_lam):
        lam = np.exp(log_lam)
        log_p = np.log(-np.expm1(-lam * dt))     # log(1 - exp(-lam dt)), accurate for small lam dt
        return -np.sum(dK * log_p - (remaining - dK) * lam * dt)

    # Search log(lambda) between rates far below and far above any observed one.
    guess = np.log(max(K[-1], 1.0) / (n * t[-1]))
    result = minimize_scalar(neg_log_likelihood, bracket=(guess - 5, guess + 5))
    lam = float(np.exp(result.x))

    p = -np.expm1(-lam * dt)
    info = np.sum(remaining * dt**2 * np.exp(-lam * dt) / p)
    se = float(1.0 / np.sqrt(info))
    return lam, se, bool(result.success)


def rate_from_fraction(frac, n, L, sample_interval):
    """Rate per site from a nucleated-fraction time series.

    Parameters
    ----------
    frac : numpy.ndarray, shape (m,)
        Fraction nucleated, sampled every `sample_interval` sweeps from t = 0.
    n : int
    L : int
    sample_interval : int

    Returns
    -------
    dict with rate, rate_se, rate_low, rate_high (per site per sweep),
    lambda, lambda_se, t_ind, converged.
    """
    frac = np.asarray(frac, dtype=float)
    times = np.arange(frac.size, dtype=float) * sample_interval
    nucleated = np.flatnonzero(frac > 0)
    if nucleated.size == 0:
        return dict(rate=0.0, rate_se=np.nan, rate_low=np.nan, rate_high=np.nan,
                    **{"lambda": 0.0}, lambda_se=np.nan, t_ind=float(times[-1]), converged=False)
    start = max(0, int(nucleated[0]) - 1)
    t_ind = float(times[start])
    lam, se, converged = fit_lambda(n, times[start:] - t_ind, frac[start:] * n)
    area = float(L * L)
    return {
        "rate": lam / area,
        "rate_se": se / area,
        "rate_low": (lam - 1.96 * se) / area,
        "rate_high": (lam + 1.96 * se) / area,
        "lambda": lam,
        "lambda_se": se,
        "t_ind": t_ind,
        "converged": converged,
    }


def fit(path):
    """Fit the nucleation file at `path`: rate_from_fraction of its swarm, plus L."""
    d = read(path)
    return {**rate_from_fraction(d["frac"], d["n"], d["L"], d["sample_interval"]), "L": d["L"]}


def read(path):
    """Return the swarm settings and nucleated fraction of a GASP nucleation file.

    Returns
    -------
    dict with frac, n, L, sample_interval, beta, h, and the stored rate
    (rate_per_site) as written by the original fit.
    """
    with np.load(path, allow_pickle=True) as d:
        return {
            "frac": d["frac"],
            "n": int(d["ngrids"][0]),
            "L": int(d["L"][0]),
            "sample_interval": int(d["mag_output_int"][0]),
            "beta": float(d["beta"][0]),
            "h": float(d["h"][0]),
            "rate_per_site": float(d["rate_per_site"][0]),
        }
