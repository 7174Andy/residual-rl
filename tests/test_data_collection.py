"""Tests for two_wheel_robot.controllers.data_collection."""

from __future__ import annotations

from typing import cast

import gymnasium as gym
import numpy as np

import two_wheel_robot.env  # noqa: F401  registers Gym ID
from two_wheel_robot.controllers.data_collection import (
    collect_trajectory,
)
from two_wheel_robot.env.dynamics import step_unicycle, wrap_to_pi
from two_wheel_robot.env.env import UnicycleGoalEnv


def _env() -> gym.Env:
    return gym.make("TwoWheelGoal-v0")


def _base(env: gym.Env) -> UnicycleGoalEnv:
    return cast(UnicycleGoalEnv, env.unwrapped)


# ---- collect_trajectory ------------------------------------------------------


def test_y_follows_dynamics_with_wall_clip_and_wrap():
    """y[t+1] == wrap_heading(wall_clip(step_unicycle(y[t], u[t], dt)))."""
    env = _env()
    base = _base(env)
    dt = base.dt
    bounds = base.workspace_bounds
    u, y = collect_trajectory(
        env,
        T=40,
        rng=np.random.default_rng(123),
        init_state=np.array([0.0, 0.0, 0.0]),
    )
    for t in range(len(u) - 1):
        expected = step_unicycle(y[t], u[t], dt)
        expected[0] = np.clip(expected[0], bounds[0, 0], bounds[0, 1])
        expected[1] = np.clip(expected[1], bounds[1, 0], bounds[1, 1])
        expected[2] = float(wrap_to_pi(expected[2]))
        np.testing.assert_allclose(y[t + 1], expected, atol=1e-9)


def test_seed_reproducibility():
    u1, y1 = collect_trajectory(
        _env(),
        T=20,
        rng=np.random.default_rng(42),
        init_state=np.array([0.0, 0.0, 0.0]),
    )
    u2, y2 = collect_trajectory(
        _env(),
        T=20,
        rng=np.random.default_rng(42),
        init_state=np.array([0.0, 0.0, 0.0]),
    )
    np.testing.assert_array_equal(u1, u2)
    np.testing.assert_array_equal(y1, y2)


# ---- collect_libraries -------------------------------------------------------


# ---- paper_init_states -------------------------------------------------------


