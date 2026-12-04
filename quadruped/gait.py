"""Unitree Go1 leg geometry: hip positions, trot phase offsets, IK and FK.

Frame
-----
Every foot position here is expressed in the trunk frame (x forward, y left,
z up), *relative to that leg's hip-abduction joint*. The target is the foot
**site** (sphere centre, radius 0.023 m), so ground contact is 0.023 m lower.

Conventions (checked against the MuJoCo model by
`tests/test_quadruped_model.py::test_ik_matches_mujoco_fk`): the abduction joint
rotates about +x by q_ab; thigh and knee (calf) rotate about +y; a foot hanging
straight below the hip has negative z.

Imports `numpy` only -- no `mujoco`, no `gymnasium` -- so the kinematics are
usable and testable without the simulator.

The open-loop `TrotGait` that used to live here (joint-angle targets to the stock
position servos) was removed on 2026-11-19; the force walker
(`quadruped/force_walker.py`) is the only low level. Its measurements and journey 21's
DeePC results on it are in git history before that date.
"""
from __future__ import annotations

import numpy as np

# Menagerie actuator order; every (4, ...) array below uses it.
LEGS = ("FR", "FL", "RR", "RL")

# Hip-abduction joint position in the trunk frame, per leg.
HIP_XY = np.array([[0.1881, -0.04675], [0.1881, 0.04675],
                   [-0.1881, -0.04675], [-0.1881, 0.04675]])
SIDE = np.array([-1, 1, -1, 1])  # +1 = left
# Trot: pair A (FL+RR) at phase 0, pair B (FR+RL) half a cycle later.
PHASE_OFFSET = np.array([0.5, 0.0, 0.0, 0.5])

ABD, THIGH, CALF = 0.08, 0.213, 0.213  # abduction offset, thigh and calf lengths


def leg_ik(p: np.ndarray, side: int) -> np.ndarray:
    """Foot site `p` (3,) relative to the hip -> (q_ab, q_thigh, q_knee), unclipped.

    Unreachable targets are projected onto the workspace boundary, so the
    result is always finite.
    """
    x, y, z = p
    a, b, l1 = THIGH, CALF, side * ABD
    Lp = np.sqrt(max(y * y + z * z - l1 * l1, 1e-12))
    q_ab = np.arctan2(z, y) - np.arctan2(-Lp, l1)
    r = min(np.hypot(x, Lp), a + b - 1e-6)
    q_knee = -(np.pi - np.arccos(np.clip((a * a + b * b - r * r) / (2 * a * b), -1, 1)))
    q_thigh = np.arctan2(-x, Lp) - np.arctan2(b * np.sin(q_knee), a + b * np.cos(q_knee))
    return np.array([q_ab, q_thigh, q_knee])


def leg_fk(q: np.ndarray, side: int) -> np.ndarray:
    """Inverse of `leg_ik`: joint angles (q_ab, q_thigh, q_knee) -> foot site."""
    q_ab, q_t, q_k = q
    xp = -THIGH * np.sin(q_t) - CALF * np.sin(q_t + q_k)
    zp = -THIGH * np.cos(q_t) - CALF * np.cos(q_t + q_k)
    l1 = side * ABD
    c, s = np.cos(q_ab), np.sin(q_ab)
    return np.array([xp, l1 * c - zp * s, l1 * s + zp * c])

