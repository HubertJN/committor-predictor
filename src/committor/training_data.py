"""Read the labelled training configurations written by GASP.

File layout (gridstates_training_{tag}.hdf5)
--------------------------------------------
L, beta, h, ngrids, tot_nsweeps, total_saved_grids   scalars
grids    (n, L*L/8) uint8, packed bits (see committor.grids)
attrs    (n, 4) float64, columns ATTR_COLUMNS
"""

import math

import h5py
import numpy as np

from committor import grids as gridlib

ATTR_COLUMNS = ("magnetisation", "lgcs", "pb", "pb_err")


def read_header(path):
    """Return the scalar header entries (L, beta, h, ...) as a dict."""
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in f if k not in ("grids", "attrs")}


def read_attrs(path, indices=None):
    """Return the attrs table as a dict of 1D arrays keyed by ATTR_COLUMNS.

    Parameters
    ----------
    path : str or Path
    indices : array of int, optional
        Rows to read, in the order given. Default all rows.

    Returns
    -------
    dict of str -> numpy.ndarray, shape (n,)
    """
    with h5py.File(path, "r") as f:
        attrs = f["attrs"][()]
    if indices is not None:
        attrs = attrs[np.asarray(indices)]
    return {name: attrs[:, i] for i, name in enumerate(ATTR_COLUMNS)}


def read_grids(path, indices=None):
    """Return training grids as int8 +-1.

    Parameters
    ----------
    path : str or Path
    indices : array of int, optional
        Rows to read, in the order given. Default all rows.

    Returns
    -------
    numpy.ndarray of int8, shape (n, L, L)
    """
    with h5py.File(path, "r") as f:
        L = int(f["L"][()])
        packed = f["grids"][()]
    if indices is not None:
        packed = packed[np.asarray(indices)]
    return gridlib.unpack(packed, L)


# ------------------------------------------- the CNN train/validation/test split

SPLIT_BINS = 10
SPLIT_MAX = 10000
VALID_FRACTION = 0.2
TEST_FRACTION = 0.2
SPLIT_SEED = 42


def uniform_subset(pb, n_bins=SPLIT_BINS, max_total=SPLIT_MAX, seed=SPLIT_SEED):
    """Rows of a training file in the subset, uniform in p_B, that the CNN was trained on.

    Every bin of p_B in [0, 1] gives the same number of rows, the size of the
    smallest interior bin (capped at max_total / n_bins), drawn without
    replacement with the legacy numpy RandomState; bins smaller than that give
    all their rows.

    Returns
    -------
    numpy.ndarray of int, sorted
    """
    rng = np.random.RandomState(seed)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        upper = pb <= edges[i + 1] if i == n_bins - 1 else pb < edges[i + 1]
        rows.append(np.flatnonzero((pb >= edges[i]) & upper))
    k = min(min(len(r) for r in rows[1:-1]), max_total // n_bins)
    picked = [rng.choice(r, size=min(k, len(r)), replace=False) for r in rows if min(k, len(r))]
    return np.sort(np.concatenate(picked))


def split(n, valid_fraction=VALID_FRACTION, test_fraction=TEST_FRACTION, seed=SPLIT_SEED):
    """Train, validation and test positions within a subset of size n.

    The same positions as two calls of sklearn's train_test_split with
    random_state=seed: test first, then validation out of the rest.

    Returns
    -------
    train, valid, test : numpy.ndarray of int
    """
    perm = np.random.RandomState(seed).permutation(n)
    n_test = math.ceil(test_fraction * n)
    test, rest = perm[:n_test], perm[n_test:]
    perm = np.random.RandomState(seed).permutation(rest.size)
    n_valid = math.ceil(valid_fraction / (1 - test_fraction) * rest.size)
    return rest[perm[n_valid:]], rest[perm[:n_valid]], test


def load_test_set(path):
    """Test grids and labels of a training file.

    Returns
    -------
    dict with grids (n, L, L), pb (labels rounded to float32, as the models
    were scored), pb_exact, pb_err, lgcs (from the GASP attrs) and pos (the
    position of each grid in the uniform subset, which seeds its FK draws).
    """
    attrs = read_attrs(path)
    subset = uniform_subset(attrs["pb"])
    pos = split(subset.size)[2]
    rows = subset[pos]
    return {
        "grids": read_grids(path, rows),
        "pb": attrs["pb"][rows].astype(np.float32).astype(float),
        "pb_exact": attrs["pb"][rows],
        "pb_err": attrs["pb_err"][rows],
        "lgcs": attrs["lgcs"][rows],
        "pos": pos,
    }
