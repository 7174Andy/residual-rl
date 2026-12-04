import mujoco
import numpy as np
import pytest
from quadruped.env import QuadrupedGoalEnv


def test_seed_determinism():
    def roll():
        env = QuadrupedGoalEnv()
        obs, _ = env.reset(seed=3)
        rng = np.random.default_rng(0)
        out = [obs]
        for _ in range(30):
            out.append(
                env.step(rng.uniform(env.action_space.low, env.action_space.high))[0]
            )
        return np.array(out)

    np.testing.assert_array_equal(roll(), roll())


def test_min_start_goal_dist():
    env = QuadrupedGoalEnv()
    for s in range(20):
        env.reset(seed=s)
        assert np.all(np.abs(env.goal) <= 1.5)
        # checked against the requested start; settle drift is ~5 cm
        assert np.linalg.norm(env.goal - env.y[:2]) >= 0.5 - 0.1


def test_reach_terminates_with_bonus():
    env = QuadrupedGoalEnv()
    env.reset(seed=0, options={"state": (0.0, 0.0, 0.0), "goal": (0.0, 0.0)})
    _, r, term, trunc, info = env.step(np.zeros(3))
    assert info["reached"] and term and not trunc
    err = env.y - env.y_ref
    assert r == pytest.approx(-(err @ env.Q @ err) + 100.0, rel=1e-9)


def test_truncation_at_max_steps():
    env = QuadrupedGoalEnv(max_steps=5)
    env.reset(seed=0, options={"state": (-1.4, 0.0, 0.0), "goal": (1.4, 0.0)})
    for k in range(5):
        _, _, term, trunc, _ = env.step(np.zeros(3))
    assert trunc and not term


def test_linear_reward_and_bad_mode():
    env = QuadrupedGoalEnv(reward="linear")
    env.reset(seed=0, options={"state": (-1.0, 0.0, 0.0), "goal": (1.0, 0.0)})
    u = np.array([0.3, 0.0, 0.0])
    _, r, _, _, info = env.step(u)
    assert r == pytest.approx(-info["distance"] - u @ env.R @ u, rel=1e-9)
    with pytest.raises(ValueError):
        QuadrupedGoalEnv(reward="nope")


def test_obs_in_space_outside_box():
    env = QuadrupedGoalEnv()
    env.reset(seed=0, options={"state": (1.4, 1.4, np.pi / 4), "goal": (-1.4, -1.4)})
    for _ in range(300):
        obs, *_ = env.step(np.array([0.6, 0.0, 0.0]))
        assert env.observation_space.contains(obs)
    assert np.abs(env.y[:2]).max() > 1.5  # it actually left the box


def test_reset_clears_state():
    env = QuadrupedGoalEnv()
    env.reset(seed=0)
    for _ in range(25):
        env.step(np.array([0.5, 0.1, 0.4]))
    obs, info = env.reset(seed=0)
    obs2, info2 = QuadrupedGoalEnv().reset(seed=0)
    np.testing.assert_array_equal(obs, obs2)
    assert info["step_idx"] == 0 and np.all(info["action"] == 0)


def _tip_over(env, roll=1.2):
    q = env.sim.data.qpos
    q[3:7] = [np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0]
    mujoco.mj_forward(env.sim.model, env.sim.data)


def test_fall_terminates():
    env = QuadrupedGoalEnv()
    env.reset(seed=0, options={"state": (0.0, 0.0, 0.0), "goal": (1.0, 1.0)})
    _tip_over(env)
    _, _, term, trunc, info = env.step(np.zeros(3))
    assert info["fell"] and term and not trunc and not info["reached"]


def test_fall_reward_scaled():
    env = QuadrupedGoalEnv(max_steps=400)
    env.reset(seed=0, options={"state": (0.0, 0.0, 0.0), "goal": (1.0, 1.0)})
    for _ in range(9):
        env.step(np.zeros(3))
    _tip_over(env)
    _, r, _, _, info = env.step(np.zeros(3))  # step_idx == 10
    err = env.y - env.y_ref
    stage = -(err @ env.Q @ err)  # u = 0
    assert r == pytest.approx(stage * (400 - 10 + 1), rel=1e-9)


def test_reached_wins_over_fall():
    env = QuadrupedGoalEnv()
    env.reset(seed=0, options={"state": (0.0, 0.0, 0.0)})
    env.goal = env.y[:2].copy()
    _tip_over(env)
    _, r, term, _, info = env.step(np.zeros(3))
    err = env.y - env.y_ref
    assert info["reached"] and info["fell"] and term
    assert r == pytest.approx(-(err @ env.Q @ err) + env.reach_bonus, rel=1e-9)


def test_obstacles_are_seeded_block_the_line_and_end_the_episode_on_collision():
    env = QuadrupedGoalEnv(
        n_obstacles=3,
        workspace_bounds=((-2, 2), (-2, 2)),
        min_start_goal_dist=2.0,
        max_steps=1000,
    )
    obs, _ = env.reset(seed=3)
    o = env.obstacles.copy()
    assert 1 <= len(o) <= 3 and obs.shape == (6 + 3 * 3,)
    env.reset(seed=3)
    np.testing.assert_array_equal(env.obstacles, o)  # seeded
    s, g = env.start_request[:2], env.goal
    u = (g - s) / np.linalg.norm(g - s)
    off = abs(np.cross(u, o[0, :2] - s))  # first pillar sits on the start-goal line
    assert off <= 0.1 + 1e-9
    # A pillar placed right on the robot collides on the first step.
    env.reset(
        options={
            "state": (0.0, 0.0, 0.0),
            "goal": (1.5, 0.0),
            "obstacles": [[0.05, 0.0, 0.2]],
        }
    )
    *_, term, _, info = env.step(np.zeros(3))
    assert term and info["collided"] and not info["reached"]
    # Footprint, not a circle: a pillar edge 0.35 m behind clears the old 0.25 m circle but
    # hits the hind legs (0.42); 0.27 m to the side clears the flank (0.22).
    for pillar, hit in (([-0.55, 0.0, 0.2], True), ([0.0, 0.47, 0.2], False)):
        env.reset(
            options={
                "state": (0.0, 0.0, 0.0),
                "goal": (-1.5, 0.0),
                "obstacles": [pillar],
            }
        )
        assert (env.clearance()[0] < 0) == hit
    # No obstacles: same obs size as before, no draws.
    assert QuadrupedGoalEnv().reset(seed=0)[0].shape == (6,)
