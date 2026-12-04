"""Tests for two_wheel_robot.rl.wrappers."""

from __future__ import annotations

import warnings
from typing import cast

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import two_wheel_robot.env  # noqa: F401  registers Gym ID
from two_wheel_robot.env.env import UnicycleGoalEnv
from two_wheel_robot.rl.wrappers import rescale_action_symmetric, vanilla_rl_env


def _make_wrapped() -> gym.Env:
    return rescale_action_symmetric(gym.make("TwoWheelGoal-v0"))


def _base(env: gym.Env) -> UnicycleGoalEnv:
    return cast(UnicycleGoalEnv, env.unwrapped)


def test_action_plus_one_maps_to_native_high():
    env = _make_wrapped()
    env.reset(seed=0, options={"state": [0.0, 0.0, 0.0], "goal": [9.0, 9.0]})
    env.step(np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_allclose(_base(env).last_action, [20.0, np.pi / 2], atol=1e-6)


def test_vanilla_env_observation_matches_the_residual_policy_view():
    """Obs is the residual actor's normalized body obs, minus its u_base block."""
    from two_wheel_robot.rl.residual_env import ResidualDeePCEnv

    res = ResidualDeePCEnv(include_base_in_obs=False)
    try:
        env = vanilla_rl_env(res.action_bounds)
        try:
            obs, _ = env.reset(seed=0)
            assert env.observation_space == res.observation_space
            assert res.observation_space.contains(obs)
        finally:
            env.close()
    finally:
        res.close()


def test_wrapped_env_checker_emits_no_symmetric_warning():
    env = _make_wrapped()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
    flagged = [
        w
        for w in caught
        if "symmetric" in str(w.message).lower()
        or "normalized" in str(w.message).lower()
    ]
    assert not flagged, [str(w.message) for w in flagged]
