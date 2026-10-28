"""Packing and unpacking of Ising grids stored as bits.

Every GASP output file stores a grid as L*L/8 bytes: spin +1 -> bit 1,
flattened row-major, packed with bitorder="little". Grids in memory are int8
arrays of +1 and -1.
"""

import numpy as np


def unpack(packed, L):
    """Unpack bit-packed grids.

    Parameters
    ----------
    packed : numpy.ndarray of uint8, shape (..., L*L/8)
    L : int

    Returns
    -------
    numpy.ndarray of int8, shape (..., L, L)
    """
    bits = np.unpackbits(packed, axis=-1, bitorder="little")[..., : L * L]
    return (bits.astype(np.int8) * 2 - 1).reshape(*packed.shape[:-1], L, L)


def pack(grids):
    """Pack +-1 grids into bits; the inverse of unpack.

    Parameters
    ----------
    grids : numpy.ndarray, shape (..., L, L)

    Returns
    -------
    numpy.ndarray of uint8, shape (..., L*L/8)
    """
    L = grids.shape[-1]
    flat = (grids > 0).reshape(*grids.shape[:-2], L * L)
    return np.packbits(flat, axis=-1, bitorder="little")
