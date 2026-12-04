"""`reacher/deepc_setup.py`'s anchor grid — now public package API.

`anchor_grid` moved out of `scripts/run_reacher_deepc.py` into the package so
`reacher/clone_data.py` can use it without a package module importing from
`scripts/`. That promotion is what earns it a test: seven scripts and one package
module now depend on it, and it had none.
"""
from __future__ import annotations

import numpy as np

from reacher.deepc_setup import anchor_grid
from reacher.model import load_model


def test_joint0_excludes_the_duplicate_endpoint():
    """joint0 is periodic: -pi and +pi are the SAME configuration. Including both
    would silently duplicate a whole column of the grid, so every anchor budget
    would buy one column less coverage than it appears to."""
    model, _ = load_model()
    q0 = np.unique(anchor_grid(model, 6, 5)[:, 0])
    assert len(q0) == 6
    assert np.isclose(q0.min(), -np.pi)
    assert q0.max() < np.pi - 1e-9
    # Evenly spaced with no wrap-around collision.
    assert np.allclose(np.diff(q0), 2 * np.pi / 6)


