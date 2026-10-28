"""Tests for committor.sigmoid."""

import numpy as np
import pytest

from committor import sigmoid


def test_sigmoid_is_anchored_at_zero():
    assert sigmoid.sigmoid(np.array([0.0]), 0.05, 300.0)[0] == pytest.approx(0.0, abs=1e-12)
    assert sigmoid.sigmoid(np.array([1e5]), 0.05, 300.0)[0] == pytest.approx(1.0, abs=1e-9)


def test_fit_recovers_parameters():
    x = np.linspace(0, 1000, 200)
    k, x0 = sigmoid.fit_sigmoid(x, sigmoid.sigmoid(x, 0.02, 400.0))
    assert k == pytest.approx(0.02, rel=1e-6)
    assert x0 == pytest.approx(400.0, rel=1e-6)
