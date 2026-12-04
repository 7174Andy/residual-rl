"""Force walker: the Go1's only low level. Velocity command in, joint torques out.

Stands in for the whole-body QP (eq. 17) of Fawcett et al., "Toward a Data-Driven
Template Model for Quadrupedal Locomotion" (RA-L 2022): same force-then-torque idea,
but a least-squares force split with clipping instead of a QP, at 500 Hz instead of
1 kHz. Constructing a `ForceWalker` turns the model's position servos into plain torque
motors (`ctrl` = joint torque, still clipped by forcerange 23.7 / 35.55 N m); the model
is modified in place.

The loop (`torques`, called every physics step, 2 ms; `step` runs 10 of them per 50 Hz
command):

1. clock   -- a fixed trot schedule: diagonal pairs (FL+RR, FR+RL), period 0.4 s, half
              stance, half swing (`PHASE_OFFSET` in `quadruped/gait.py`).
2. trunk PD -- the net force F and moment M the trunk should feel (world frame, Rz = yaw):
              F_xy = m * kv * (Rz @ (vx, vy) - v_xy)                       kv = 16
              F_z  = m * g + kz * (z_des - z) - dz * v_z      kz = 2000, dz = 150, z_des = 0.28 m
              M    = Rz @ (-k_rp*roll - d_rp*w_x, -k_rp*pitch - d_rp*w_y, d_yaw*(yaw_rate - w_z))
                                                            k_rp = 150, d_rp = 12, d_yaw = 20
3. force split -- stance feet only: f = argmin ||A f - (F, M)||^2_S + 1e-3 ||f||^2, with A
              stacking I and skew(r_foot) per foot and S = diag(1, 1, 1, 20, 20, 5);
              then clipped: 5 <= f_z <= 200 N, |f_x|, |f_y| <= mu/sqrt(2) * f_z (mu = 0.6).
              The clip is active on 6% (0.5 s command holds) to 38% (per-step changes)
              of steps. ponytail: per-axis box, not a cone projection.
4. stance legs -- tau = -J^T f + damping * qdot. The second term cancels the model's joint
              damping (2; abduction 1); without it the commanded force never reached the
              ground (0.5 m/s commanded gave 0.125 m/s in the first version).
5. swing legs -- an arc (lift 6 cm) to a Raibert landing point,
              hip_nominal + v_cmd * period/4 + k_raibert * (v - v_cmd),  k_raibert = 0.25,
              tracked by joint PD (kp 60, kd 1) on `leg_ik` targets plus `qfrc_bias`
              (gravity + Coriolis).

Measured tracking (2026-11-19, `.venv/bin/python -m quadruped.force_walker`: each command
held 10 s from the home pose, mean body velocity over the last 5 s; 21 commands, 0 falls):

    command            measured (vx, vy, yaw_rate)
    vx -0.5 / -0.25    -0.387 / -0.170
    vx 0 (drift)        0.036 forward
    vx 0.25 / 0.5       0.245 / 0.460
    vx 0.6 / 1.0        0.546 / 0.889
    vy 0.2 / 0.4        0.140 / 0.283     (negative side -0.131 / -0.273)
    yaw 0.4 / 0.8 / 1.5 0.295 / 0.656 / 1.321
    (0.5, 0.2, 0)       (0.459, 0.141, 0.002)
    (0.5, 0, 0.8)       (0.457, -0.032, 0.666)

So it under-tracks slightly (vx ~0.9x, vy ~0.7x, yaw ~0.75-0.88x) with a small forward drift,
but no constant offset (the removed trot had -0.09 m/s on every command). Random commands
inside the env's action bounds fall 0/10 at 0.5, 0.1 and 0.02 s holds (`run_random`).
Gains were tuned by hand on the command grid, not on any task.

`self.f` (4, 3), world frame, zero on swing legs, is the commanded ground reaction force.

Imports `mujoco` and `numpy` only.
"""
from __future__ import annotations

import mujoco
import numpy as np

from quadruped.gait import ABD, HIP_XY, PHASE_OFFSET, SIDE, leg_ik
from quadruped.model import Go1Sim

FOOT_R = 0.023  # foot sphere radius (m)


def _skew(r: np.ndarray) -> np.ndarray:
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


class ForceWalker:
    def __init__(self, sim: Go1Sim, period=0.4, lift=0.06, z_des=0.28, mu=0.6,
                 kv=16.0, kz=2000.0, dz=150.0, k_rp=150.0, d_rp=12.0, d_yaw=20.0,
                 kp_swing=60.0, kd_swing=1.0, k_raibert=0.25, fz_max=200.0,
                 w_m=(20.0, 20.0, 5.0)):
        self.sim, self.period, self.lift, self.z_des, self.mu = sim, period, lift, z_des, mu
        self.kv, self.kz, self.dz = kv, kz, dz
        self.k_rp, self.d_rp, self.d_yaw = k_rp, d_rp, d_yaw
        self.kp_swing, self.kd_swing, self.k_raibert, self.fz_max = kp_swing, kd_swing, k_raibert, fz_max
        self.S = np.diag([1.0, 1.0, 1.0, *w_m])
        m = sim.model
        ids = sim.act_idx.ravel()
        # position servo -> torque motor: force = ctrl, still clipped by forcerange
        m.actuator_gainprm[ids, 0], m.actuator_biasprm[ids, 1], m.actuator_ctrllimited[ids] = 1.0, 0.0, 0
        jnt = m.actuator_trnid[sim.act_idx, 0]
        self.dof, self.qadr = m.jnt_dofadr[jnt], m.jnt_qposadr[jnt]  # (4, 3) each
        self.damping = m.dof_damping[self.dof]  # cancelled in stance, else it eats the commanded force
        self.mass = float(m.body_subtreemass[sim.trunk_id])
        self.g = -float(m.opt.gravity[2])
        self.nominal = np.column_stack([np.zeros(4), SIDE * ABD, np.full(4, -(z_des - FOOT_R))])
        self.r = HIP_XY + np.column_stack([np.zeros(4), SIDE * ABD])  # nominal foot, trunk frame
        self.reset()

    def reset(self) -> None:
        self.phase = 0.0
        self.stance = np.ones(4, dtype=bool)
        self.liftoff = self.nominal[:, :2].copy()
        self.f = np.zeros((4, 3))

    def torques(self, cmd) -> np.ndarray:
        """One control tick: advance the clock, return (4, 3) joint torques."""
        sim, m, d = self.sim, self.sim.model, self.sim.data
        cmd = np.asarray(cmd, dtype=float)
        dt = m.opt.timestep
        self.phase = (self.phase + dt / self.period) % 1
        s = np.round((self.phase + PHASE_OFFSET) % 1, 9) % 1
        was, self.stance = self.stance, s < 0.5
        lift_now = was & ~self.stance
        self.liftoff[lift_now] = sim.foot_rel_hip()[lift_now, :2]

        R = sim._R()
        roll, pitch, yaw = sim.rpy()
        c, sn = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        v, w = d.qvel[:3], R @ d.qvel[3:6]  # world frame
        v_yaw, w_yaw = Rz.T @ v, Rz.T @ w   # yaw-aligned frame

        # 2. wrench the trunk should feel (world frame)
        F = self.mass * self.kv * (Rz @ np.array([cmd[0], cmd[1], 0.0]) - v)
        F[2] = self.mass * self.g + self.kz * (self.z_des - d.qpos[2]) - self.dz * v[2]
        M = Rz @ np.array([-self.k_rp * roll - self.d_rp * w_yaw[0],
                           -self.k_rp * pitch - self.d_rp * w_yaw[1],
                           self.d_yaw * (cmd[2] - w_yaw[2])])

        # 3. split it over the stance feet
        st = np.flatnonzero(self.stance)
        r = d.site_xpos[np.array(sim.foot_site_ids)[st]] - d.subtree_com[sim.trunk_id]
        A = np.vstack([np.tile(np.eye(3), len(st)), np.hstack([_skew(ri) for ri in r])])
        S = self.S
        H, g = A.T @ S @ A + 1e-3 * np.eye(A.shape[1]), A.T @ S @ np.concatenate([F, M])
        f = np.linalg.solve(H, g).reshape(-1, 3)
        f[:, 2] = np.clip(f[:, 2], 5.0, self.fz_max)
        lim = (self.mu / np.sqrt(2)) * f[:, 2:3]
        f[:, :2] = np.clip(f[:, :2], -lim, lim)
        self.f = np.zeros((4, 3))
        self.f[st] = f

        # 4 + 5. joint torques
        tau = np.zeros((4, 3))
        jac = np.zeros((3, m.nv))
        q, qd = d.qpos[self.qadr], d.qvel[self.dof]
        p = (s - 0.5) / 0.5  # swing progress in [0, 1)
        ease = (1 - np.cos(np.pi * p)) / 2
        u_cmd = np.column_stack([cmd[0] - cmd[2] * self.r[:, 1], cmd[1] + cmd[2] * self.r[:, 0]])
        land = self.nominal[:, :2] + u_cmd * self.period / 4 + self.k_raibert * (v_yaw[:2] - cmd[:2])
        for i in range(4):
            if self.stance[i]:
                mujoco.mj_jacSite(m, d, jac, None, sim.foot_site_ids[i])
                tau[i] = -jac[:, self.dof[i]].T @ self.f[i] + self.damping[i] * qd[i]
            else:
                xy = self.liftoff[i] + (land[i] - self.liftoff[i]) * ease[i]
                z = self.nominal[i, 2] + self.lift * np.sin(np.pi * p[i])
                q_des = leg_ik(np.array([xy[0], xy[1], z]), SIDE[i])
                tau[i] = (self.kp_swing * (q_des - q[i]) - self.kd_swing * qd[i]
                          + d.qfrc_bias[self.dof[i]])
        return tau

    def step(self, cmd) -> None:
        """One 50 Hz control step: `frame_skip` physics steps, torques recomputed each."""
        for _ in range(self.sim.frame_skip):
            self.sim.data.ctrl[self.sim.act_idx] = self.torques(cmd)
            mujoco.mj_step(self.sim.model, self.sim.data)


def run_held(cmd, seconds=10.0, **kw) -> dict:
    """Hold `cmd` from the home pose; mean body velocity over the last half."""
    sim = Go1Sim()
    sim.reset()
    walker = ForceWalker(sim, **kw)
    n, vs = round(seconds * 50), []
    for k in range(n):
        walker.step(cmd)
        if sim.fell():
            return {"fell": True, "t_fall": (k + 1) / 50, "v_mean": np.full(3, np.nan)}
        if k >= n // 2:
            vs.append(sim.body_vel())
    return {"fell": False, "t_fall": None, "v_mean": np.mean(vs, axis=0)}


def run_random(rng: np.random.Generator, seconds=20.0, ranges=((-0.25, 0.6), (-0.2, 0.2), (-0.8, 0.8)),
               hold_s=0.5, noise=(0.05, 0.05, 0.1), **kw) -> dict:
    """Random commands from the home pose: a uniform draw held `hold_s`, plus per-step
    Gaussian noise, clipped to `ranges` (default: the env's action bounds)."""
    sim = Go1Sim()
    sim.reset()
    walker = ForceWalker(sim, **kw)
    lo, hi = np.array(ranges, dtype=float).T
    n_hold = max(1, round(hold_s * 50))
    for k in range(round(seconds * 50)):
        if k % n_hold == 0:
            base = rng.uniform(lo, hi)
        walker.step(np.clip(base + rng.normal(0.0, noise), lo, hi))
        if sim.fell():
            return {"fell": True, "t_fall": (k + 1) / 50}
    return {"fell": False, "t_fall": None}


if __name__ == "__main__":
    from quadruped.checks import GRID

    for cmd in GRID:
        out = run_held(cmd)
        print(cmd, "FELL at %.2f s" % out["t_fall"] if out["fell"] else np.round(out["v_mean"], 3))
