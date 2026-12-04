import numpy as np

from quadruped.clone_data import featurize, rollout, select_library
from quadruped.deepc_setup import _ACTION_BOUNDS
from quadruped.env import QuadrupedGoalEnv

ANCHORS = np.array([np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4, -np.pi / 4])


def _window(rng, T=20):
    return (
        rng.normal(size=(T, 3)),
        rng.normal(size=(T, 3)),
        rng.normal(size=3),
        rng.normal(size=2),
    )


def test_featurize_layout_and_batch_matches_single():
    rng = np.random.default_rng(0)
    u, y, cur, g = _window(rng)
    x = featurize(u, y, cur, g, ANCHORS)
    assert x.shape == (7 * 20 + 6 + 4,)
    assert np.allclose(
        x[:7], [y[0, 0], y[0, 1], np.sin(y[0, 2]), np.cos(y[0, 2]), *u[0]]
    )
    assert np.allclose(
        x[140:146], [cur[0], cur[1], np.sin(cur[2]), np.cos(cur[2]), g[0], g[1]]
    )
    assert x[146 + select_library(cur[2], ANCHORS)] == 1 and x[146:].sum() == 1
    for ego in (False, True):
        batch = featurize(u[None], y[None], cur[None], g[None], ANCHORS, ego=ego)
        assert np.allclose(batch[0], featurize(u, y, cur, g, ANCHORS, ego=ego))


def test_ego_ignores_pose_except_library():
    rng = np.random.default_rng(1)
    u, y, cur, g = _window(rng)
    th = 0.3  # small enough that this pose keeps its library
    cur[2] = 0.5
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = np.array([2.0, -1.0])
    y2 = np.column_stack([y[:, :2] @ R.T + t, y[:, 2] + th])
    cur2 = np.array([*(R @ cur[:2] + t), cur[2] + th])
    a = featurize(u, y, cur, g, ANCHORS, ego=True)
    b = featurize(u, y2, cur2, R @ g + t, ANCHORS, ego=True)
    assert np.allclose(a, b)
    assert np.allclose(a[140:144], [0, 0, 0, 1])


class _Stub:
    """DeePC's buffer contract, with a constant label."""

    last_library_idx = 2

    def reset(self, y, u):
        self._u_buf, self._y_buf = np.tile(u, (20, 1)), np.tile(y, (20, 1))

    @property
    def past_buffer(self):
        return self._u_buf.copy(), self._y_buf.copy()

    def act(self, y, ref):
        self._u_buf = np.roll(self._u_buf, -1, axis=0)
        self._u_buf[-1] = 0.1
        self._y_buf = np.roll(self._y_buf, -1, axis=0)
        self._y_buf[-1] = y
        return np.full(3, 0.1)


def test_rollout_records_label_but_slides_applied_action():
    env = QuadrupedGoalEnv(max_steps=4)
    info = {"T_ini": 20, "u_init": np.zeros(3), "action_bounds": _ACTION_BOUNDS}
    r = rollout(
        _Stub(), info, env, 800_000, policy=lambda u, y, c, g: np.array([9.0, 0.0, 0.0])
    )
    assert r["target"].shape == (4, 3) and np.allclose(r["target"], 0.1)
    # the driver's action, clipped to the bounds, is what the next past window holds
    assert np.allclose(r["u_ini"][1, -1], [0.6, 0.0, 0.0])
    assert np.allclose(r["y_ini"][1, -1], r["y_cur"][0])
    assert r["u_ini"].shape == (4, 20, 3) and r["library_idx"].tolist() == [2] * 4


def test_obstacle_features_match_the_env_observation():
    from quadruped.env import QuadrupedGoalEnv
    from quadruped.clone_data import obstacle_features

    env = QuadrupedGoalEnv(
        n_obstacles=3,
        workspace_bounds=((-2, 2), (-2, 2)),
        min_start_goal_dist=2.0,
        max_steps=1000,
    )
    obs, _ = env.reset(seed=5)
    o = np.full((3, 3), np.nan)
    o[: len(env.obstacles)] = env.obstacles
    np.testing.assert_allclose(obstacle_features(env.y, o)[0], obs[6:15], atol=1e-5)
