"""Unit tests for two_wheel_robot.env.dynamics."""

from __future__ import annotations

import numpy as np
import pytest

from two_wheel_robot.env.dynamics import step_unicycle, wrap_to_pi


def _state(x: float, y: float, delta: float) -> np.ndarray:
    return np.array([x, y, delta], dtype=np.float64)


def _action(v: float, w: float) -> np.ndarray:
    return np.array([v, w], dtype=np.float64)


class TestStepUnicycle:

    def test_forward_at_zero_heading_increases_x(self):
        s = _state(0.0, 0.0, 0.0)
        s_next = step_unicycle(s, _action(1.0, 0.0), dt=0.025)
        np.testing.assert_allclose(s_next, [0.025, 0.0, 0.0], atol=1e-12)

    def test_forward_at_pi_over_two_increases_y(self):
        s = _state(0.0, 0.0, np.pi / 2)
        s_next = step_unicycle(s, _action(1.0, 0.0), dt=0.025)
        np.testing.assert_allclose(s_next, [0.0, 0.025, np.pi / 2], atol=1e-12)


    def test_pure_rotation_only_changes_heading(self):
        s = _state(1.5, -2.5, 0.0)
        s_next = step_unicycle(s, _action(0.0, 1.0), dt=0.1)
        np.testing.assert_allclose(s_next[:2], s[:2])
        assert s_next[2] == pytest.approx(0.1)


class TestWrapToPi:


    def test_multiple_revolutions(self):
        result = float(wrap_to_pi(4 * np.pi + 0.2))
        assert result == pytest.approx(0.2, abs=1e-10)

    def test_array_input(self):
        angles = np.array([0.0, np.pi + 0.1, -np.pi - 0.2, 4 * np.pi])
        result = wrap_to_pi(angles)
        assert result.shape == angles.shape
        for r in result:
            assert -np.pi - 1e-9 <= r <= np.pi + 1e-9
