"""Brute-force nucleation rates from the nucleated fraction of a GASP swarm.

Model
-----
After an induction time t_ind, every unnucleated system nucleates at rate
lambda, so the cumulative count is K(t) = n (1 - exp(-lambda (t - t_ind))).
The increment between samples is Binomial(R_{i-1}, 1 - exp(-lambda dt_i)),
with R_{i-1} systems still unnucleated, and lambda is its maximum-likelihood
estimate (Newton-Raphson). The standard error comes from the observed
information and the interval is the normal 95% one. t_ind is the last sample
before the first nucleation. Rates per site are lambda / L^2.

Input files (nucleation_{tag}.npz) are written by GASP; this module only fits.
"""

import numpy as np


def fit_lambda(n, times, K, max_iter=1000, tol=1e-10):
    """Maximum-likelihood lambda from cumulative event counts.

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

    dt = np.diff(np.concatenate(([0.0], t)))
    dK = np.diff(np.concatenate(([0.0], K)))
    remaining = n - np.concatenate(([0.0], K[:-1]))

    p_end = K[-1] / n
    lam = 0.0 if p_end <= 0 else (np.inf if p_end >= 1 else -np.log(1.0 - p_end) / t[-1])
    if not np.isfinite(lam) or lam <= 0:
        lam = (K[-1] + 1e-6) / (n * t[-1] + 1e-6)

    converged = False
    for _ in range(max_iter):
        survive = np.exp(-lam * dt)
        p = 1.0 - survive
        dp = dt * survive
        var = p * (1.0 - p)
        ok = var > 0
        score = np.sum(dp[ok] * (dK[ok] - remaining[ok] * p[ok]) / var[ok])
        info = np.sum(remaining[ok] * dp[ok] ** 2 / var[ok])
        new = lam + (score / info if info > 0 else 0.0)
        if new <= 0:
            new = lam / 2.0
        if abs(new - lam) < tol * lam:
            lam, converged = new, True
            break
        lam = new
    se = 1.0 / np.sqrt(info) if info > 0 else np.nan
    return float(lam), float(se), converged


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
