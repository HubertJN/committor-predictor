"""Coordinates computed from grids: the candidates for the reaction coordinate.

Every function takes grids of shape (n, L, L) with spins +-1 and returns one
value per grid.

    cnn                 committor predicted by the CNN of the condition
    size_perimeter      a n + b P + c, with n the size and P the perimeter of the
                        largest geometric cluster, (a, b, c) fitted to p_B per condition
    size_perimeter_its  n + lambda P, with lambda chosen per condition without p_B:
                        the value that maximises the MSM's slowest implied
                        timescale (committor.analysis.scan_size_perimeter)
    lgcs                largest geometric cluster of up spins
    fk                  mean largest Fortuin-Kasteleyn cluster of up spins
    magnetisation       mean spin

NAMES is the ladder. COMPUTED is what evaluate computes from grids: the ladder
less size_perimeter_its, which is built from the lgcs and perimeter columns
after the scan, plus the perimeter P itself, stored as an input to that scan.

Conventions
-----------
- Clusters are of up (+1) spins joined by nearest-neighbour bonds, with
  periodic boundaries, as GASP does for the LGCS column of the training attrs.
- The perimeter of a cluster is the number of nearest-neighbour bonds between
  it and a down spin (holes included), so a lone up spin has P = 4. A cluster
  of n spins and perimeter P costs 2 P - 2 h n in energy over the all-down grid.
- size_perimeter is the linear predictor of the logistic model
  p_B = 1 / (1 + exp(-(a n + b P + c))), fitted by maximising the binomial
  likelihood of the labelled p_B on the CNN's training rows
  (fit_size_perimeter). It is stored as the linear combination, not the
  probability, so it does not saturate and is binned like the cluster sizes.
- An FK cluster keeps each up-up bond with probability 1 - exp(-2 beta). The
  value of a grid is the mean largest cluster over FK_DRAWS bond draws. The
  draws of a grid are seeded by (seed, index), with index the global index of
  the grid, so a value does not depend on which batch or process computed it.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit
from scipy.optimize import minimize

from committor import model as modellib

NAMES = ("cnn", "size_perimeter", "size_perimeter_its", "lgcs", "fk", "magnetisation")
COMPUTED = ("cnn", "size_perimeter", "lgcs", "fk", "magnetisation", "perimeter")
FK_SEED = 12345
FK_DRAWS = 8


@njit(cache=True)
def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != x:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def _largest_cluster(grid, u, p):
    """Largest cluster of up spins on a periodic L x L grid.

    The bond from site (x, y) to (x + 1, y) is kept if u[0, x, y] < p and the
    bond to (x, y + 1) if u[1, x, y] < p (union-find over the kept up-up bonds).
    """
    L = grid.shape[0]
    parent = np.arange(L * L)
    size = np.ones(L * L, dtype=np.int64)
    largest = 0
    for x in range(L):
        for y in range(L):
            if grid[x, y] <= 0:
                continue
            if largest == 0:
                largest = 1
            i = x * L + y
            for d in range(2):
                if u[d, x, y] >= p:
                    continue
                xn = (x + 1) % L if d == 0 else x
                yn = y if d == 0 else (y + 1) % L
                if grid[xn, yn] <= 0:
                    continue
                ri = _find(parent, i)
                rj = _find(parent, xn * L + yn)
                if ri != rj:
                    if size[ri] < size[rj]:
                        ri, rj = rj, ri
                    parent[rj] = ri
                    size[ri] += size[rj]
                    largest = max(largest, size[ri])
    return largest


@njit(cache=True)
def _lgcs(grids):
    out = np.empty(grids.shape[0])
    u = np.zeros((2, grids.shape[1], grids.shape[2]), dtype=np.float32)
    for i in range(grids.shape[0]):
        out[i] = _largest_cluster(grids[i], u, 1.0)
    return out


@njit(cache=True)
def _mean_largest_cluster(grid, u, p):
    total = 0
    for d in range(u.shape[0]):
        total += _largest_cluster(grid, u[d], p)
    return total / u.shape[0]


def lgcs(grids):
    """Largest geometric cluster of up spins for each grid.

    Parameters
    ----------
    grids : numpy.ndarray, shape (n, L, L)

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    return _lgcs(np.ascontiguousarray(grids))


def _fk_serial(grids, beta, indices, seed, n_draws):
    p = np.float32(1.0 - np.exp(-2.0 * float(beta)))
    L = grids.shape[-1]
    grids = np.ascontiguousarray(grids)
    out = np.empty(grids.shape[0])
    for i in range(grids.shape[0]):
        rng = np.random.default_rng([int(seed), int(indices[i])])
        u = rng.random((n_draws, 2, L, L), dtype=np.float32)
        out[i] = _mean_largest_cluster(grids[i], u, p)
    return out


def _fk_chunk(args):
    return _fk_serial(*args)


def fk(grids, beta, indices=None, seed=FK_SEED, n_draws=FK_DRAWS, workers=1):
    """Mean largest FK cluster of up spins for each grid.

    Parameters
    ----------
    grids : numpy.ndarray, shape (n, L, L)
    beta : float
    indices : array of int, optional
        Global index of each grid, used for seeding. Default 0..n-1.
    seed : int
    n_draws : int
    workers : int
        Processes. The values do not depend on it.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    n = grids.shape[0]
    indices = np.arange(n) if indices is None else np.asarray(indices)
    if workers <= 1 or n < 256:
        return _fk_serial(grids, beta, indices, seed, n_draws)
    parts = [part for part in np.array_split(np.arange(n), workers) if part.size]
    jobs = [(grids[part], beta, indices[part], seed, n_draws) for part in parts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(_fk_chunk, jobs)))


def magnetisation(grids):
    """Mean spin of each grid.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    return grids.mean(axis=(1, 2), dtype=np.float64)


@njit(cache=True)
def _size_perimeter(grids):
    """Size and perimeter of the largest geometric cluster of up spins of each grid.

    Union-find over every up-up bond, then the down neighbours of the largest
    cluster's sites are counted. Of clusters tied for largest, the one whose root
    comes first in row-major order is taken.
    """
    n_grids, L = grids.shape[0], grids.shape[1]
    out = np.zeros((n_grids, 2))
    parent = np.empty(L * L, dtype=np.int64)
    size = np.empty(L * L, dtype=np.int64)
    for g in range(n_grids):
        grid = grids[g]
        for i in range(L * L):
            parent[i] = i
            size[i] = 1
        for x in range(L):
            for y in range(L):
                if grid[x, y] <= 0:
                    continue
                for d in range(2):
                    xn = (x + 1) % L if d == 0 else x
                    yn = y if d == 0 else (y + 1) % L
                    if grid[xn, yn] <= 0:
                        continue
                    ri = _find(parent, x * L + y)
                    rj = _find(parent, xn * L + yn)
                    if ri != rj:
                        if size[ri] < size[rj]:
                            ri, rj = rj, ri
                        parent[rj] = ri
                        size[ri] += size[rj]
        best, largest = -1, 0
        for i in range(L * L):
            if grid[i // L, i % L] > 0 and _find(parent, i) == i and size[i] > largest:
                best, largest = i, size[i]
        if best < 0:
            continue
        perimeter = 0
        for x in range(L):
            for y in range(L):
                if grid[x, y] <= 0 or _find(parent, x * L + y) != best:
                    continue
                perimeter += ((grid[(x + 1) % L, y] <= 0) + (grid[(x - 1) % L, y] <= 0)
                              + (grid[x, (y + 1) % L] <= 0) + (grid[x, (y - 1) % L] <= 0))
        out[g, 0] = largest
        out[g, 1] = perimeter
    return out


def size_and_perimeter(grids):
    """Size n and perimeter P of the largest geometric cluster of up spins of each grid.

    Parameters
    ----------
    grids : numpy.ndarray, shape (m, L, L)

    Returns
    -------
    numpy.ndarray of float64, shape (m, 2): columns n and P.
    """
    return _size_perimeter(np.ascontiguousarray(grids))


def fit_size_perimeter(features, pb):
    """(a, b, c) of the logistic model p_B = sigma(a n + b P + c), by maximum likelihood.

    The labels are fractions, so the likelihood is the binomial one,
    sum of pb log sigma(z) + (1 - pb) log(1 - sigma(z)). The features are
    standardised for the fit and the coefficients mapped back.

    Parameters
    ----------
    features : numpy.ndarray, shape (m, 2)
        n and P (size_and_perimeter).
    pb : numpy.ndarray, shape (m,)

    Returns
    -------
    dict with a, b, c and the mean negative log-likelihood per configuration, nll.
    """
    mean, std = features.mean(axis=0), features.std(axis=0)
    X = np.column_stack(((features - mean) / std, np.ones(len(features))))
    pb = np.asarray(pb, dtype=float)

    def nll(w):
        z = X @ w
        return np.mean(np.logaddexp(0.0, z) - pb * z), X.T @ (1.0 / (1.0 + np.exp(-z)) - pb) / len(z)

    result = minimize(nll, np.zeros(3), jac=True, method="BFGS")
    if not result.success:
        raise RuntimeError(f"size_perimeter fit did not converge: {result.message}")
    a, b = result.x[:2] / std
    c = result.x[2] - a * mean[0] - b * mean[1]
    return {"a": float(a), "b": float(b), "c": float(c), "nll": float(result.fun)}


def size_perimeter(grids, coefficients):
    """a n + b P + c of each grid, with the coefficients of fit_size_perimeter.

    Returns
    -------
    numpy.ndarray of float64, shape (m,)
    """
    n, P = size_and_perimeter(grids).T
    return coefficients["a"] * n + coefficients["b"] * P + coefficients["c"]


def evaluate(name, grids, beta=None, indices=None, net=None, coefficients=None, workers=1):
    """One coordinate on a batch of grids.

    Parameters
    ----------
    name : str
        One of COMPUTED.
    grids : numpy.ndarray, shape (n, L, L)
    beta : float
        Needed for fk.
    indices : array of int, optional
        Global index of each grid, for the fk seeds.
    net : committor.model.CNN
        Needed for cnn.
    coefficients : dict
        Needed for size_perimeter (fit_size_perimeter).
    workers : int
        Processes used for fk.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    if name == "cnn":
        return modellib.predict(net, grids)
    if name == "size_perimeter":
        return size_perimeter(grids, coefficients)
    if name == "lgcs":
        return lgcs(grids)
    if name == "fk":
        return fk(grids, beta, indices=indices, workers=workers)
    if name == "magnetisation":
        return magnetisation(grids)
    if name == "perimeter":
        return size_and_perimeter(grids)[:, 1]
    raise ValueError(f"unknown coordinate {name!r}; expected one of {COMPUTED}")
