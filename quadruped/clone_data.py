"""Clone training data for QuadrupedGoal-v0: drive, record the window, label with DeePC.

Rows store the RAW window `(u_ini, y_ini, y_cur, goal)`, not features, because each
label costs a QP solve and the feature convention is still a training-time decision
(the unicycle's warm arm needed the robot-centred window; `featurize(ego=True)`).

`policy is None`: round 0, DeePC drives and labels its own closed loop.
`policy` callable: a DAgger round, the clone drives and DeePC labels every state it
visits. `DeePC.act` slides its buffer with the action it computed, so the applied
action is written back after each step; otherwise DeePC would label a past that never
happened (`panda/clone_data.py::rollout` has the same trap).
"""
from __future__ import annotations

import numpy as np

from quadruped.deepc_setup import bearing_y_ref
from quadruped.model import footprint_clearance


def select_library(yaw: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Index of the circularly nearest anchor, as `DeePC._select_index`."""
    diffs = (np.asarray(yaw)[..., None] - anchors + np.pi) % (2 * np.pi) - np.pi
    return np.argmin(np.abs(diffs), axis=-1)


def obstacle_features(y_cur, obstacles) -> np.ndarray:
    """(n, 3K): per obstacle slot, nearest first, (clearance, sin, cos of its body-frame
    bearing) -- the env observation's convention; NaN rows (absent) read (10, 0, 1)."""
    y_cur, o = np.atleast_2d(np.asarray(y_cur, float)), np.asarray(obstacles, float)
    o = o.reshape(len(y_cur), -1, 3)
    d = o[..., :2] - y_cur[:, None, :2]
    c = footprint_clearance(y_cur, o)
    b = np.arctan2(d[..., 1], d[..., 0]) - y_cur[:, None, 2]
    f = np.stack([c, np.sin(b), np.cos(b)], -1)
    absent = np.isnan(c)
    f[absent] = (10.0, 0.0, 1.0)
    order = np.argsort(np.where(absent, np.inf, c), axis=1)
    return np.take_along_axis(f, order[..., None], axis=1).reshape(len(y_cur), -1)


def featurize(u_ini, y_ini, y_cur, goal, anchors, ego: bool = False, obstacles=None) -> np.ndarray:
    """`(7*T_ini + 6 + n_lib)` features; a batch `(n, T_ini, 3)` or one window `(T_ini, 3)`.

    Layout: T_ini rows of `(x, y, sin yaw, cos yaw, vx, vy, yaw_rate)`, current
    `(x, y, sin yaw, cos yaw)`, goal `(g_x, g_y)`, library one-hot. `ego=True` expresses
    positions and yaws in the current body frame (cf. `two_wheel_robot.rl.features.egocentric`),
    so the current-pose columns become the constant `(0, 0, 0, 1)`.
    """
    u_ini, y_ini = np.asarray(u_ini, float), np.asarray(y_ini, float)
    y_cur, goal = np.asarray(y_cur, float), np.asarray(goal, float)
    one = u_ini.ndim == 2
    if one:
        u_ini, y_ini, y_cur, goal = u_ini[None], y_ini[None], y_cur[None], goal[None]
    n = len(u_ini)
    p, yaw, cur_p, cur_yaw, g = y_ini[..., :2], y_ini[..., 2], y_cur[:, :2], y_cur[:, 2], goal
    onehot = np.eye(len(anchors))[select_library(cur_yaw, anchors)]  # before any re-framing
    if ego:
        c, s = np.cos(cur_yaw), np.sin(cur_yaw)
        p, g = p - cur_p[:, None], g - cur_p
        p = np.stack([c[:, None] * p[..., 0] + s[:, None] * p[..., 1],
                      -s[:, None] * p[..., 0] + c[:, None] * p[..., 1]], -1)
        g = np.stack([c * g[:, 0] + s * g[:, 1], -s * g[:, 0] + c * g[:, 1]], -1)
        yaw = yaw - cur_yaw[:, None]
        cur_p, cur_yaw = np.zeros_like(cur_p), np.zeros_like(cur_yaw)
    obst = [] if obstacles is None else [obstacle_features(y_cur, obstacles)]
    x = np.concatenate([
        np.concatenate([p, np.sin(yaw)[..., None], np.cos(yaw)[..., None], u_ini], -1).reshape(n, -1),
        cur_p, np.sin(cur_yaw)[:, None], np.cos(cur_yaw)[:, None], g, onehot, *obst,
    ], axis=1)
    return x[0] if one else x


def rollout(ctrl, info, env, seed: int, policy=None) -> dict:
    """One episode from `reset(seed=seed)`. A QP failure ends it with `qp_fail=True`."""
    from quadruped.deepc_setup import set_obstacles
    env.reset(seed=seed)
    ctrl.reset(env.y, info["u_init"])
    K = env.n_obstacles
    obst = np.full((K, 3), np.nan)
    obst[:len(env.obstacles)] = env.obstacles
    extra = (obst,) if K else ()  # a DAgger policy sees the obstacles only on the obstacle task
    lo, hi = info["action_bounds"][:, 0], info["action_bounds"][:, 1]
    rows = {k: [] for k in ("u_ini", "y_ini", "y_cur", "target", "library_idx")}
    goal = env.goal.copy()
    reached = fell = qp_fail = collided = False
    while True:
        y = env.y
        u_ini, y_ini = ctrl.past_buffer  # read BEFORE act slides it
        set_obstacles(ctrl, env)
        try:
            label = ctrl.act(y, bearing_y_ref(y, goal))
        except RuntimeError:
            qp_fail = True
            break
        applied = label if policy is None else np.clip(policy(u_ini, y_ini, y, goal, *extra), lo, hi)
        ctrl._u_buf[-1] = applied
        for k, v in zip(rows, (u_ini, y_ini, y, label, ctrl.last_library_idx)):
            rows[k].append(v)
        _, _, term, trunc, inf = env.step(applied)
        reached, fell = bool(inf["reached"]), bool(inf["fell"])
        collided = bool(inf.get("collided", False))
        if term or trunc:
            break
    T, n = info["T_ini"], len(rows["target"])
    out = {k: np.asarray(rows[k], dtype=np.float64).reshape(n, *sh) for k, sh in
           (("u_ini", (T, 3)), ("y_ini", (T, 3)), ("y_cur", (3,)), ("target", (3,)))}
    out["library_idx"] = np.asarray(rows["library_idx"], dtype=np.int64)
    out.update(goal=np.tile(goal, (n, 1)), reached=reached, fell=fell,
               qp_fail=qp_fail, collided=collided)
    if K:
        out["obstacles"] = np.tile(obst, (n, 1, 1))
    return out
