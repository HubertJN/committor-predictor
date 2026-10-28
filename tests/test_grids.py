"""Tests for committor.grids."""

import numpy as np

from committor import grids


def test_pack_unpack_round_trip():
    """unpack(pack(g)) returns g for random +-1 grids."""
    rng = np.random.default_rng(0)
    g = rng.choice(np.array([-1, 1], dtype=np.int8), size=(5, 16, 16))
    assert np.array_equal(grids.unpack(grids.pack(g), 16), g)


def test_bit_order_is_little():
    """Spin (0, 0) is the lowest bit of the first byte, as GASP writes it."""
    g = -np.ones((1, 8, 8), dtype=np.int8)
    g[0, 0, 0] = 1
    packed = grids.pack(g)
    assert packed.shape == (1, 8)
    assert packed[0, 0] == 1 and packed[0, 1:].sum() == 0
