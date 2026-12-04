"""Shared Go1 check helpers: settle time, the command grid, tracking rule, and the
simple reference controllers (`pcontrol`, `avoid`) used by the env checks.

Held-command runs on the force walker are `quadruped.force_walker.run_held`.
"""
from __future__ import annotations

import numpy as np

SETTLE_S = 0.5
TRACK_MIN = np.array([0.15, 0.15, 0.3])  # |cmd| below this on an axis -> axis not checked
TRACK_TOL = 0.5                          # |v - c| <= TRACK_TOL * |c|
GRID = (
    [(vx, 0.0, 0.0) for vx in (-0.5, -0.25, 0.0, 0.25, 0.5, 0.6, 0.75, 1.0)]
    + [(0.0, vy, 0.0) for vy in (0.2, -0.2, 0.4, -0.4)]
    + [(0.0, 0.0, wz) for wz in (0.4, -0.4, 0.8, -0.8, 1.5, -1.5)]
    + [(0.5, 0.2, 0.0), (0.5, 0.0, 0.8), (0.3, -0.2, -0.5)]
)


def tracking_ok(cmd, v_mean) -> bool:
    cmd, v = np.asarray(cmd, dtype=float), np.asarray(v_mean, dtype=float)
    chk = np.abs(cmd) >= TRACK_MIN
    c, v = cmd[chk], v[chk]
    return bool(np.all((np.sign(v) == np.sign(c)) & (np.abs(v - c) <= TRACK_TOL * np.abs(c))))


def pcontrol(obs, lo, hi):
    """Holonomic P-control on the env observation (distance, sin b, cos b, ...)."""
    d, sb, cb = obs[:3]
    b = np.arctan2(sb, cb)
    return np.clip([d * cb, d * sb, 2.0 * b], lo, hi).astype(np.float32)


def avoid(env, lo, hi, d0=0.6, k_rep=0.3, k_tan=0.5):
    """P-control on a potential field: goal attraction + repulsion from each obstacle's
    safety circle within clearance d0, plus a tangential push toward the goal side so a
    pillar dead ahead is skirted instead of stalling at the force balance. Same body-frame
    holonomic form as `pcontrol`, with the field vector in place of the goal vector.
    """
    x, y, yaw = env.y
    p, g = np.array([x, y]), env.goal
    v = g - p
    for (ox, oy, _), c in zip(env.obstacles, env.clearance()):
        if c < d0:
            n = (p - [ox, oy]) / np.linalg.norm(p - [ox, oy])
            t = np.array([-n[1], n[0]])
            t = t if t @ (g - p) >= 0 else -t
            v = v + k_rep * (1.0 / max(c, 0.02) - 1.0 / d0) * n + k_tan * (1.0 - c / d0) * t
    d, b = np.hypot(*v), np.arctan2(v[1], v[0]) - yaw
    b = (b + np.pi) % (2 * np.pi) - np.pi
    return np.clip([d * np.cos(b), d * np.sin(b), 2.0 * b], lo, hi).astype(np.float32)
