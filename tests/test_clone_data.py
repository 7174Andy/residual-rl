# tests/test_clone_data.py
"""Hybrid clone-dataset generation: shapes, both regimes present, determinism."""
from __future__ import annotations

import numpy as np
import pytest

from two_wheel_robot.rl.deepc_setup import build_canonical_deepc
from two_wheel_robot.rl import clone_data


@pytest.fixture(scope="module")
def setup():
    try:
        return build_canonical_deepc()
    except FileNotFoundError:
        pytest.skip("data/libraries_v0.npz not present")


def test_degenerate_config_is_constant(setup):
    deepc, info = setup
    rng = np.random.default_rng(0)
    u_ini, y_ini, y_current, goal = clone_data.make_synthetic_config(
        rng, info["action_bounds"], dt=0.025, T_ini=info["T_ini"], degenerate=True
    )
    # A degenerate past holds still: all buffered y rows are identical.
    assert np.allclose(y_ini - y_ini[0], 0.0)


