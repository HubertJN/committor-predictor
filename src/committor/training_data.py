"""Read the labelled training configurations written by GASP.

File layout (gridstates_training_{tag}.hdf5)
--------------------------------------------
L, beta, h, ngrids, tot_nsweeps, total_saved_grids   scalars
grids    (n, L*L/8) uint8, packed bits (see committor.grids)
attrs    (n, 4) float64, columns ATTR_COLUMNS
"""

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
