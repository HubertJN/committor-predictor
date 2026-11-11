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
import pandas as pd

from committor import grids as gridlib

ATTR_COLUMNS = ("magnetisation", "lgcs", "pb", "pb_err")


def read_header(path):
    """Return the scalar header entries (L, beta, h, ...) as a dict."""
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in f if k not in ("grids", "attrs")}


def read_attrs(path, indices=None):
    """Return the attrs table.

    Parameters
    ----------
    path : str or Path
    indices : array of int, optional
        Rows to read, in the order given. Default all rows.

    Returns
    -------
    pandas.DataFrame with columns ATTR_COLUMNS, indexed by the row in the file.
    """
    with h5py.File(path, "r") as f:
        attrs = f["attrs"][()]
    table = pd.DataFrame(attrs, columns=list(ATTR_COLUMNS))
    return table if indices is None else table.iloc[np.asarray(indices)]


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


def split_labels(pb):
    """Which part of the CNN's data each row of a training file belongs to.

    Parameters
    ----------
    pb : array-like, shape (n,)
        p_B of every row of the training file, in file order.

    Returns
    -------
    pandas.Series of str, shape (n,): "train", "valid" or "test" for the rows of
    the uniform subset, "" for the rows outside it.
    """
    index = getattr(pb, "index", None)
    pb = np.asarray(pb)
    subset = uniform_subset(pb)
    labels = np.full(pb.size, "", dtype=object)
    for name, pos in zip(("train", "valid", "test"), split(subset.size)):
        labels[subset[pos]] = name
    return pd.Series(labels, index=index, name="split")


def load_test_set(path):
    """Test grids and labels of a training file.

    Returns
    -------
    grids : numpy.ndarray of int8, shape (n, L, L)
    table : pandas.DataFrame, one row per grid in the same order, indexed by the
        row in the training file, with columns pb (labels rounded to float32, as
        the models were scored), pb_exact, pb_err, lgcs (from the GASP attrs) and
        pos (the position of the grid in the uniform subset).
    """
    attrs = read_attrs(path)
    subset = uniform_subset(attrs["pb"].to_numpy())
    pos = split(subset.size)[2]
    rows = subset[pos]
    table = pd.DataFrame(
        {
            "pb": attrs["pb"].to_numpy()[rows].astype(np.float32).astype(float),
            "pb_exact": attrs["pb"].to_numpy()[rows],
            "pb_err": attrs["pb_err"].to_numpy()[rows],
            "lgcs": attrs["lgcs"].to_numpy()[rows],
            "pos": pos,
        },
        index=pd.Index(rows, name="row"),
    )
    return read_grids(path, rows), table
