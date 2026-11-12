"""Read the labelled training configurations written by GASP, and choose the CNN's data.

Only committor.database reads the GASP file, to build the labelled set; the
rest of the package reads that.

File layout (gridstates_training_{tag}.hdf5)
--------------------------------------------
L, beta, h, ngrids, tot_nsweeps, total_saved_grids   scalars
grids    (n, L*L/8) uint8, packed bits (see committor.grids)
attrs    (n, 4) float64, columns ATTR_COLUMNS
"""

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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
VALID_FRACTION = 0.2
TEST_FRACTION = 0.2
SPLIT_SEED = 42


def pb_bins(pb, n_bins=SPLIT_BINS):
    """Index of the equal p_B bin of [0, 1] each label falls in (p_B = 1 in the last)."""
    return np.minimum((np.asarray(pb, dtype=float) * n_bins).astype(int), n_bins - 1)


def split_labels(pb, per_bin=None, n_bins=SPLIT_BINS, seed=SPLIT_SEED):
    """Which part of the CNN's data, train, validation or test, each labelled row belongs to.

    1. p_B is cut into n_bins equal bins of [0, 1].
    2. per_bin rows are drawn at random from every bin. The default is the size of
       the smallest bin, the most that keeps the subset uniform in p_B. A smaller
       value uses fewer rows; a larger one takes every row of the bins smaller
       than it, so the subset is then no longer uniform.
    3. The subset is split 60/20/20 by sklearn's train_test_split stratified on
       the bin: test first, then validation out of the rest.

    Parameters
    ----------
    pb : array-like, shape (n,)
        p_B of every labelled row, in row order.
    per_bin : int, optional
    n_bins : int
    seed : int

    Returns
    -------
    pandas.Series of str, shape (n,): "train", "valid" or "test" for the rows of
    the subset, "" for the rows outside it.
    """
    index = getattr(pb, "index", None)
    pb = np.asarray(pb, dtype=float)
    bins = pb_bins(pb, n_bins)
    counts = np.bincount(bins, minlength=n_bins)
    k = counts.min() if per_bin is None else per_bin
    if k < 1:
        raise ValueError(f"empty p_B bin or per_bin < 1 (bin counts {counts.tolist()})")

    rng = np.random.default_rng(seed)
    rows = np.concatenate([
        rng.choice(np.flatnonzero(bins == b), size=min(k, counts[b]), replace=False)
        for b in range(n_bins)
    ])
    rest, test = train_test_split(rows, test_size=TEST_FRACTION, stratify=bins[rows],
                                  random_state=seed)
    train, valid = train_test_split(rest, test_size=VALID_FRACTION / (1 - TEST_FRACTION),
                                    stratify=bins[rest], random_state=seed)

    labels = np.full(pb.size, "", dtype=object)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        labels[part] = name
    return pd.Series(labels, index=index, name="split")
