"""Coordinates computed from grids: the candidates for the reaction coordinate.

Every function takes grids of shape (n, L, L) with spins +-1 and returns one
value per grid.

    cnn            committor predicted by the CNN of the condition
    lgcs           largest geometric cluster of up spins
    fk             mean largest Fortuin-Kasteleyn cluster of up spins
    magnetisation  mean spin
    neg_energy     minus the energy per site

Conventions
-----------
- Clusters are of up (+1) spins joined by nearest-neighbour bonds, with
  periodic boundaries, as GASP does for the LGCS column of the training attrs.
- An FK cluster keeps each up-up bond with probability 1 - exp(-2 beta). The
  value of a grid is the mean largest cluster over FK_DRAWS bond draws. The
  draws of a grid are seeded by (seed, index), with index the global index of
  the grid, so a value does not depend on which batch or process computed it.
- The energy is GASP's Hamiltonian, H = -sum_<ij> s_i s_j - h sum_i s_i, per
  site. Its sign is flipped so that, like every other coordinate, it is larger
  in the stable (up) phase than in the parent (down) phase.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from committor import model as modellib

NAMES = ("cnn", "lgcs", "fk", "magnetisation", "neg_energy")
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


def neg_energy(grids, h):
    """Minus the energy per site of each grid, -(H / L^2), periodic boundaries.

    Parameters
    ----------
    grids : numpy.ndarray, shape (n, L, L)
    h : float
        External field.

    Returns
    -------
    numpy.ndarray of float64, shape (n,): (sum of s_i s_j over bonds) / L^2 + h * mean spin.
    """
    bonds = grids * np.roll(grids, -1, axis=1) + grids * np.roll(grids, -1, axis=2)
    return bonds.mean(axis=(1, 2), dtype=np.float64) + h * magnetisation(grids)


def evaluate(name, grids, beta=None, h=None, indices=None, net=None, workers=1):
    """One coordinate on a batch of grids.

    Parameters
    ----------
    name : str
        One of NAMES.
    grids : numpy.ndarray, shape (n, L, L)
    beta : float
        Needed for fk.
    h : float
        Needed for neg_energy.
    indices : array of int, optional
        Global index of each grid, for the fk seeds.
    net : committor.model.CNN
        Needed for cnn.
    workers : int
        Processes used for fk.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    if name == "cnn":
        return modellib.predict(net, grids)
    if name == "lgcs":
        return lgcs(grids)
    if name == "fk":
        return fk(grids, beta, indices=indices, workers=workers)
    if name == "magnetisation":
        return magnetisation(grids)
    if name == "neg_energy":
        return neg_energy(grids, h)
    raise ValueError(f"unknown coordinate {name!r}; expected one of {NAMES}")
