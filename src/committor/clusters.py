"""Cluster-size collective variables: largest geometric and largest FK cluster of up spins.

Conventions
-----------
- Clusters are of up (+1) spins with nearest-neighbour bonds. lgcs() can use
  periodic boundaries, which is what GASP used for the LGCS column of the
  training attrs, or open boundaries (scipy.ndimage.label's default), which is
  what the original MSM scripts used for trajectory end frames. The two differ
  whenever a cluster crosses the edge of the grid. FK clusters use open
  boundaries, as in the original scripts.
- FK clusters keep each up-up bond with probability 1 - exp(-2 beta). The value
  of a frame is the mean largest cluster over n_draws bond draws. Each draw is
  seeded from (seed, beta, h, frame index, draw index), so a frame's value does
  not depend on which batch or process it was computed in.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit
from scipy.ndimage import label

FK_SEED = 12345
FK_DRAWS = 32


def lgcs(grids, periodic=True):
    """Largest geometric cluster of up spins for each grid.

    Parameters
    ----------
    grids : numpy.ndarray, shape (n, L, L)
    periodic : bool
        Periodic boundaries (as GASP) if True, open boundaries if False.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    out = np.empty(grids.shape[0])
    for i in range(grids.shape[0]):
        if periodic:
            out[i] = _largest_cluster_periodic(np.ascontiguousarray(grids[i]))
        else:
            labelled, n_clusters = label(grids[i] > 0)
            out[i] = np.bincount(labelled.ravel())[1:].max() if n_clusters else 0
    return out


@njit(cache=True)
def _largest_cluster_periodic(grid):
    """Largest cluster of up spins on a periodic L x L grid (union-find over +x, +y bonds)."""
    L = grid.shape[0]
    parent = np.arange(L * L)
    for x in range(L):
        for y in range(L):
            if grid[x, y] > 0:
                i = x * L + y
                for j in ((x + 1) % L * L + y, x * L + (y + 1) % L):
                    if grid[j // L, j % L] > 0:
                        ri = _find(parent, i)
                        rj = _find(parent, j)
                        if ri != rj:
                            parent[ri] = rj
    counts = np.zeros(L * L, dtype=np.int64)
    largest = 0
    for x in range(L):
        for y in range(L):
            if grid[x, y] > 0:
                r = _find(parent, x * L + y)
                counts[r] += 1
                if counts[r] > largest:
                    largest = counts[r]
    return largest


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
def _largest_component(n_up, edge_u, edge_v, keep):
    """Largest connected component of n_up nodes joined by the kept edges."""
    parent = np.arange(n_up)
    size = np.ones(n_up, dtype=np.int64)
    for i in range(edge_u.shape[0]):
        if keep[i]:
            ra = _find(parent, edge_u[i])
            rb = _find(parent, edge_v[i])
            if ra != rb:
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                size[ra] += size[rb]
    counts = np.zeros(n_up, dtype=np.int64)
    largest = 1
    for i in range(n_up):
        r = _find(parent, i)
        counts[r] += 1
        if counts[r] > largest:
            largest = counts[r]
    return largest


def _draw_seed(seed, beta, h, index, draw):
    """Seed of one FK draw for one frame."""
    h_part = 0 if h is None else int(round(float(h) * 1_000_000))
    seq = np.random.SeedSequence(
        [int(seed), int(round(float(beta) * 1_000_000)), h_part, int(index), int(draw)]
    )
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def fk_single_draw(grid, beta, seed):
    """Largest FK cluster of up spins in one grid for one bond draw.

    Vertical bonds are drawn before horizontal ones, each in row-major order;
    the order fixes which random number goes to which bond.
    """
    up = grid > 0
    n_up = int(np.count_nonzero(up))
    if n_up <= 1:
        return n_up
    p_bond = 1.0 - np.exp(-2.0 * float(beta))
    rng = np.random.default_rng(int(seed))

    node = -np.ones(up.shape, dtype=np.int64)
    node[up] = np.arange(n_up)

    rows, cols = np.nonzero(up[:-1, :] & up[1:, :])
    keep_v = rng.random(rows.size) < p_bond
    v_u, v_v = node[rows, cols], node[rows + 1, cols]

    rows, cols = np.nonzero(up[:, :-1] & up[:, 1:])
    keep_h = rng.random(rows.size) < p_bond
    h_u, h_v = node[rows, cols], node[rows, cols + 1]

    return int(_largest_component(
        n_up, np.concatenate((v_u, h_u)), np.concatenate((v_v, h_v)),
        np.concatenate((keep_v, keep_h)),
    ))


def fk(grids, beta, h, indices=None, seed=FK_SEED, n_draws=FK_DRAWS):
    """Mean largest FK cluster of up spins for each grid.

    Parameters
    ----------
    grids : numpy.ndarray, shape (n, L, L)
    beta, h : float
        h only enters the per-draw seeds.
    indices : array of int, optional
        Global frame index of each grid, used for seeding. Default 0..n-1.
    seed : int
    n_draws : int

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
    """
    if indices is None:
        indices = np.arange(grids.shape[0])
    out = np.empty(grids.shape[0])
    for i in range(grids.shape[0]):
        out[i] = np.mean([
            fk_single_draw(grids[i], beta, _draw_seed(seed, beta, h, indices[i], d))
            for d in range(n_draws)
        ])
    return out


def _fk_chunk(args):
    return fk(*args)


def fk_parallel(grids, beta, h, indices=None, seed=FK_SEED, n_draws=FK_DRAWS, workers=10):
    """fk() split across processes; gives exactly the same values as fk()."""
    if indices is None:
        indices = np.arange(grids.shape[0])
    if grids.shape[0] < 256 or workers <= 1:
        return fk(grids, beta, h, indices, seed, n_draws)
    parts = [p for p in np.array_split(np.arange(grids.shape[0]), workers) if p.size]
    jobs = [(grids[p], beta, h, indices[p], seed, n_draws) for p in parts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(_fk_chunk, jobs)))
