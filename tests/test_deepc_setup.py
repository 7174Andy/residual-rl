# tests/test_deepc_setup.py
"""Canonical deep-lcc builder + bearing reference."""
from __future__ import annotations

import numpy as np

from two_wheel_robot.rl.deepc_setup import bearing_y_ref


def test_bearing_y_ref_points_at_goal():
    state = np.array([0.0, 0.0, 0.0])
    goal = np.array([0.0, 5.0])  # straight "north" -> bearing +pi/2
    yref = bearing_y_ref(state, goal)
    assert yref.shape == (3,)
    assert np.allclose(yref[:2], goal)
    assert np.isclose(yref[2], np.pi / 2)

    # A non-degenerate case pins the atan2 argument order (catches an axis swap):
    # from (1, 1) to (2, 0) the bearing is atan2(0 - 1, 2 - 1) = -pi/4.
    yref2 = bearing_y_ref(np.array([1.0, 1.0, 0.0]), np.array([2.0, 0.0]))
    assert np.isclose(yref2[2], -np.pi / 4)


