"""Gymnasium env: Unitree Go1 (MuJoCo) walking to a goal point in a 2D workspace.

Mirrors `TwoWheelGoal-v0`. The plant is the Go1 with the force walker
(`quadruped/force_walker.py`) inside it: the agent commands a body-frame velocity
u = (vx, vy, yaw_rate) at 50 Hz (dt=0.02) and the walker turns it into joint torques
every 2 ms (see that module for how, its gains and its tracking).

Action bounds vx [-0.25, 0.6], vy [-0.2, 0.2], yaw_rate [-0.8, 0.8]. They date from the
removed open-loop trot; on the force walker random commands inside them fall 0/10
whether a new command comes every 0.5 s, 0.1 s or 0.02 s
(`force_walker.run_random(np.random.default_rng(s), hold_s=...)`, s = 0..9, 20 s).
Wider bounds are usable (RL in `scripts/train/train_quadruped_rl.py` runs at
+-1.5 m/s), but wide commands changing every step trip it (19/20 falls unsmoothed).

Scale: workspace [-1.5, 1.5]^2 (position is NOT wall-clipped; the robot may
leave the box), goal_tolerance 0.15 m, max_steps 400.

Falls: if the trunk tips over (`Go1Sim.fell()`) and the goal was not reached
this step, the episode terminates with `info["fell"]=True` and reward
= stage_reward * (max_steps - step_idx + 1), i.e. charged as if the robot stood
still until timeout (stage_reward excludes the reach bonus). Reached wins.
In deepc mode a fall step can reach about -7000 (~70x the reach bonus), and the
"same as standing still" equivalence is undiscounted (under gamma<1 a fall is
over-charged), so RL reward scaling/normalisation is a deliberate decision for
the next spec.

info["ctrl"] has shape (4, 3): LEGS order (FR, FL, RR, RL) x (hip, thigh, calf);
the joint torques the walker applied on the last physics step (N m). `.ravel()`
gives menagerie actuator order.

`reset(options={"state": ...})` is the PRE-settle pose: the robot is placed
there, then settles for SETTLE_S at zero command. Measured drift: 1.4 cm and +0.003 rad
yaw, deterministic (reset with options["state"], compare env.y to the state; 3 poses).

Solvability (2026-11-19, menagerie feadf76), `scripts/check_quadruped_env.py --seeds 20`:
    random: reached 1/20, falls 0, truncations 19
    pcontrol: reached 20/20, mean steps-to-reach 225.3 (min 93, max 345), falls 0, truncations 0

Import rule: this is the only file in `quadruped/` that imports gymnasium.
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from quadruped.checks import SETTLE_S
from quadruped.force_walker import ForceWalker
from quadruped.model import FOOTPRINT, Go1Sim, footprint_clearance


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class QuadrupedGoalEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        workspace_bounds=((-1.5, 1.5), (-1.5, 1.5)),
        goal_tolerance: float = 0.15,
        min_start_goal_dist: float = 0.5,
        max_steps: int = 400,
        action_bounds=((-0.25, 0.6), (-0.2, 0.2), (-0.8, 0.8)),
        Q: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
        reach_bonus: float = 100.0,
        render_mode: Optional[str] = None,
        reward: str = "deepc",
        rich_obs: bool = False,
        n_obstacles: int = 0,
        obstacle_radius=(0.15, 0.25),
        robot_radius: float = 0.25,
    ):
        super().__init__()
        self.workspace_bounds = np.asarray(workspace_bounds, dtype=np.float64)
        self.goal_tolerance = float(goal_tolerance)
        self.min_start_goal_dist = float(min_start_goal_dist)
        self.max_steps = int(max_steps)
        self.dt = 0.02
        self.action_bounds = np.asarray(action_bounds, dtype=np.float64)
        self.Q = np.diag([1.0, 1.0, 2.0]) if Q is None else np.asarray(Q, dtype=np.float64)
        self.R = (
            np.diag([3.3e-2, 3.3e-2, 1.1e-4]) if R is None else np.asarray(R, dtype=np.float64)
        )
        self.reach_bonus = float(reach_bonus)
        # rich_obs appends body (vx, vy, yaw_rate) and (roll, pitch).
        self.rich_obs = bool(rich_obs)
        # Obstacles (off by default): up to `n_obstacles` virtual round pillars (x, y, r),
        # 1..n per episode, the first near the middle of the start-goal line so walking
        # straight collides. Collision = a pillar overlapping FOOTPRINT (an oriented
        # rectangle): the episode ends like a fall (info["collided"]). `robot_radius` is not
        # used by the env; it's recorded for planners' safety circles. No physics; on hardware
        # the same check runs on mocap positions. reset(options={"obstacles": (k, 3)}) sets
        # them (NaN rows = absent). The obs gains (clearance, sin, cos of bearing) per slot,
        # nearest first, before the rich_obs columns; empty slots read (10, 0, 1).
        self.n_obstacles, self.robot_radius = int(n_obstacles), float(robot_radius)
        self.obstacle_radius = tuple(float(r) for r in obstacle_radius)
        self.obstacles = np.zeros((0, 3))
        if reward not in ("deepc", "linear"):
            raise ValueError(f"reward must be 'deepc' or 'linear', got {reward!r}")
        self.reward_mode = reward
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode must be None or 'rgb_array', got {render_mode!r}")
        self.render_mode = render_mode
        self._renderer = None
        self._cam = None

        a_low = self.action_bounds[:, 0].astype(np.float32)
        a_high = self.action_bounds[:, 1].astype(np.float32)
        self.action_space = spaces.Box(low=a_low, high=a_high, dtype=np.float32)

        # Obs distance bound is a margin, not a clip: workspace diagonal + max|vx|*max_steps*dt.
        # Covers start/goal inside the box for at most max_steps (measured worst case 8.46
        # vs bound 9.04); void if options place start/goal outside the box or the caller
        # keeps stepping past truncation.
        diag = float(np.hypot(*(self.workspace_bounds[:, 1] - self.workspace_bounds[:, 0])))
        travel = max(abs(self.action_bounds[0, 0]), self.action_bounds[0, 1]) * self.max_steps * self.dt
        extra = [10.0, 10.0, 10.0, np.pi, np.pi] if rich_obs else []
        ob_lo, ob_hi = [-1.0, -1.0, -1.0] * self.n_obstacles, [diag + travel, 1.0, 1.0] * self.n_obstacles
        obs_low = np.concatenate([[0.0, -1.0, -1.0], np.minimum(0.0, a_low), ob_lo,
                                  np.negative(extra)]).astype(np.float32)
        obs_high = np.concatenate(
            [[diag + travel, 1.0, 1.0], np.maximum(0.0, a_high), ob_hi, extra]
        ).astype(np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        self.sim = Go1Sim()
        # The force walker (quadruped/force_walker.py) turns the velocity command into
        # joint torques; info["ctrl"] is those torques.
        self.walker = ForceWalker(self.sim)
        self.goal = np.zeros(2, dtype=np.float64)
        self.start_request = np.zeros(3, dtype=np.float64)  # pre-settle (x, y, delta) of the last reset
        self.last_action = np.zeros(3, dtype=np.float64)
        self.step_idx = 0
        self._ctrl = np.zeros((4, 3))

    @property
    def y(self) -> np.ndarray:
        """Output (x, y, yaw) of the trunk, world frame. Returns a copy."""
        return np.array([*self.sim.data.qpos[0:2], _wrap(self.sim.rpy()[2])], dtype=np.float64)

    @property
    def state(self) -> np.ndarray:
        return self.y

    @property
    def y_ref(self) -> np.ndarray:
        return np.array([self.goal[0], self.goal[1], 0.0], dtype=np.float64)

    def _sample_position(self, rng: np.random.Generator) -> np.ndarray:
        return np.array(
            [rng.uniform(*self.workspace_bounds[0]), rng.uniform(*self.workspace_bounds[1])]
        )

    def _build_obs(self) -> np.ndarray:
        x, y, yaw = self.y
        dx, dy = self.goal[0] - x, self.goal[1] - y
        b = _wrap(np.arctan2(dy, dx) - yaw)
        extra = [*self.sim.body_vel(), *self.sim.rpy()[:2]] if self.rich_obs else []
        return np.array(
            [np.hypot(dx, dy), np.sin(b), np.cos(b), *self.last_action, *self._obstacle_obs(),
             *extra], dtype=np.float32
        )

    def clearance(self) -> np.ndarray:
        """Per obstacle: distance from FOOTPRINT to the pillar's edge (< 0 = collided)."""
        return footprint_clearance(self.y, self.obstacles)

    def _obstacle_obs(self) -> list:
        x, y, yaw = self.y
        c = self.clearance()
        out = []
        for i in np.argsort(c):
            b = _wrap(np.arctan2(self.obstacles[i, 1] - y, self.obstacles[i, 0] - x) - yaw)
            out += [c[i], np.sin(b), np.cos(b)]
        return out + [10.0, 0.0, 1.0] * (self.n_obstacles - len(c))

    def _sample_obstacles(self, rng, start, goal) -> np.ndarray:
        """1..n_obstacles pillars: the first on the start-goal line (lateral offset
        <= 0.1 m), the rest within 0.8 m of it; none over the start or goal, no overlaps."""
        d = goal - start
        u = d / np.linalg.norm(d)
        nrm = np.array([-u[1], u[0]])
        out = []
        for j in range(int(rng.integers(1, self.n_obstacles + 1))):
            for _ in range(100):
                t = rng.uniform(0.35, 0.65) if j == 0 else rng.uniform(0.15, 0.85)
                c = start + t * d + nrm * (rng.uniform(-0.1, 0.1) if j == 0 else rng.uniform(-0.8, 0.8))
                r = rng.uniform(*self.obstacle_radius)
                keep = r + np.hypot(FOOTPRINT[0], FOOTPRINT[2]) + 0.15  # any start yaw; settle drift ~6 cm
                if (np.linalg.norm(c - start) > keep and np.linalg.norm(c - goal) > keep
                        and all(np.linalg.norm(c - o[:2]) > r + o[2] for o in out)):
                    out.append([*c, r])
                    break
        return np.array(out).reshape(-1, 3)

    def _build_info(self, reached: bool, fell: bool = False, collided: bool = False) -> dict[str, Any]:
        pos_err = self.y[:2] - self.goal
        return {
            "state": self.y,
            "goal": self.goal.copy(),
            "y": self.y,
            "y_ref": self.y_ref,
            "pos_error": pos_err.copy(),
            "distance": float(np.linalg.norm(pos_err)),
            "action": self.last_action.copy(),
            "step_idx": self.step_idx,
            "reached": bool(reached),
            "fell": bool(fell),
            "collided": bool(collided),
            "ctrl": self._ctrl.copy(),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}

        if "state" in options:
            x, y, delta = np.asarray(options["state"], dtype=np.float64).reshape(3)
        else:
            x, y = self._sample_position(rng)
            delta = rng.uniform(-np.pi, np.pi)
        start = np.array([x, y])
        self.start_request = np.array([x, y, delta], dtype=np.float64)

        if "goal" in options:
            self.goal = np.asarray(options["goal"], dtype=np.float64).reshape(2).copy()
        else:
            for _ in range(100):
                candidate = self._sample_position(rng)
                if np.linalg.norm(start - candidate) >= self.min_start_goal_dist:
                    break
            self.goal = candidate

        if "obstacles" in options:
            o = np.asarray(options["obstacles"], dtype=np.float64).reshape(-1, 3)
            self.obstacles = o[~np.isnan(o).any(axis=1)]
        elif self.n_obstacles:  # draws only when enabled, so obstacle-free seeds are unchanged
            self.obstacles = self._sample_obstacles(rng, start, self.goal)
        else:
            self.obstacles = np.zeros((0, 3))
        if len(self.obstacles) > self.n_obstacles:
            raise ValueError(f"{len(self.obstacles)} obstacles > n_obstacles={self.n_obstacles}")

        sim = self.sim
        sim.reset()
        sim.data.qpos[0:2] = start
        sim.data.qpos[3:7] = [np.cos(delta / 2), 0.0, 0.0, np.sin(delta / 2)]
        mujoco.mj_forward(sim.model, sim.data)
        self.walker.reset()
        for _ in range(round(SETTLE_S / self.dt)):
            self.walker.step(np.zeros(3))

        self.step_idx = 0
        self.last_action = np.zeros(3)
        self._ctrl = sim.data.ctrl[sim.act_idx].copy()  # joint torques applied at the end of settling
        return self._build_obs(), self._build_info(reached=False)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(3)
        u = np.clip(action, self.action_bounds[:, 0], self.action_bounds[:, 1])

        self.walker.step(u)
        self._ctrl = self.sim.data.ctrl[self.sim.act_idx].copy()
        self.last_action = u
        self.step_idx += 1

        distance = float(np.linalg.norm(self.y[:2] - self.goal))
        reached = distance < self.goal_tolerance
        if self.reward_mode == "linear":
            cost = distance + float(u @ self.R @ u)
        else:
            err = self.y - self.y_ref
            cost = float(err @ self.Q @ err + u @ self.R @ u)
        stage_reward = -cost
        fell = bool(self.sim.fell())
        collided = bool(len(self.obstacles) and self.clearance().min() < 0.0)
        if reached:
            reward = stage_reward + self.reach_bonus
        elif fell or collided:
            reward = stage_reward * (self.max_steps - self.step_idx + 1)
        else:
            reward = stage_reward

        terminated = bool(reached or fell or collided)
        truncated = (not terminated) and (self.step_idx >= self.max_steps)
        return (self._build_obs(), reward, terminated, truncated,
                self._build_info(reached, fell, collided and not reached))

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.sim.model, height=480, width=640)
            self._cam = mujoco.MjvCamera()
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 2.0, 135.0, -20.0
        data = self.sim.data
        self._cam.lookat[:] = data.xpos[self.sim.trunk_id]
        self._renderer.update_scene(data, camera=self._cam)
        scn = self._renderer.scene
        if scn.ngeom < scn.maxgeom:  # visual-only goal marker, no physics effect
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[self.goal_tolerance, 0, 0],
                pos=[self.goal[0], self.goal[1], 0.01],
                mat=np.eye(3).flatten(),
                rgba=[1.0, 0.1, 0.1, 0.5],
            )
            scn.ngeom += 1
        for ox, oy, r in self.obstacles:  # visual-only pillars, 0.3 m tall
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    np.array([r, 0.15, 0.0]), np.array([ox, oy, 0.15]),
                                    np.eye(3).flatten(), np.array([0.55, 0.45, 0.35, 1.0]))
                scn.ngeom += 1
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
