"""Unpacking of Ising grids stored as bits.

Every GASP output file stores a grid as L*L/8 bytes: spin +1 -> bit 1,
flattened row-major, packed with bitorder="little". Grids in memory are int8
arrays of +1 and -1.
"""

import numpy as np


def unpack(packed, L):
    """Unpack bit-packed grids.

    Parameters
    ----------
    packed : numpy.ndarray of uint8, shape (..., ceil(L*L/8))
    L : int

    Returns
    -------
    numpy.ndarray of int8, shape (..., L, L)

    Raises
    ------
    ValueError
        If the last axis of `packed` is not ceil(L*L/8) bytes.
    """
    n_bytes = -(-L * L // 8)
    if packed.shape[-1] != n_bytes:
        raise ValueError(
            f"packed grids have {packed.shape[-1]} bytes each; L = {L} needs {n_bytes}"
        )
    grids = np.unpackbits(packed, axis=-1, count=L * L, bitorder="little").view(np.int8)
    grids *= 2
    grids -= 1
    return grids.reshape(*packed.shape[:-1], L, L)
