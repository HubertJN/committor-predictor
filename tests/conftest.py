"""Shared fixtures: locations of the stored data used by regression tests."""

from pathlib import Path

import pytest

from committor import paths

OLD_DATA = paths.REPO.parent / "GPU_2DIsing" / "committor-predictor" / "data"


def require(path):
    """Skip the test when stored data at `path` is not available."""
    path = Path(path)
    if not path.exists():
        pytest.skip(f"needs {path}")
    return path
