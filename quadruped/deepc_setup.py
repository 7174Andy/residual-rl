"""Canonical DeePC / Select-DPC builder for `QuadrupedGoal-v0`, plus `run_episode`.

Mirrors `two_wheel_robot/rl/deepc_setup.py` (copied, not imported): heading-keyed
libraries, bearing reference, Q = diag(1, 1, 2), lambda_g=2, lambda_y=3e6, SCS.
Defaults T_ini=20, N=25 (the unicycle's 5/12 is the "straight port"; see below).

Yaw branch: yaw is wrapped to [-pi, pi], so a trace crossing +-pi jumps by 2pi
and would corrupt the Hankel past window. `_YawBranch` unwraps yaw (current, past
buffer, and bearing reference) onto the branch nearest the selected library's
anchor (or, for Select-DPC, the previous yaw wrapped to [-pi, pi], so the
window stays contiguous but cannot drift 2*pi off the bank after a crossing). The libraries in
`data/quadruped_libraries_force_v0.npz` measured n_wraps = 0,0,0,0 (re-measure:
`.venv/bin/python scripts/collect_quadruped_data.py`), but closed-loop runs can
still cross +-pi, so the branch path is always taken.

Three controllers live here, all on the force walker and its libraries:
- `kind="deepc"` (`QuadDeePC`): plain DeePC on absolute (world-frame) outputs.
- `kind="deepc", frame="relative"` (`QuadRelDeePC`): outputs in the frame of the last
  past sample. Absolute positions let g stitch recordings from different places on the
  floor: the 0.5 s-ahead position error drops from 2.64 m to 0.07 m (scenario 0, 80 steps).
- `kind="paper"` (`PaperDPC`): Fawcett et al.'s eq. 8, g eliminated by a pseudo-inverse,
  relative frame. With obstacle half-planes, DeePC's free g pairs full-speed inputs with
  outputs that stop on the half-plane and walks through it; the fixed predictor cannot.

Results, tune split /40, `--scs-eps 1e-3` for DeePC (2026-11-16..18):

    controller               scenarios                       reached  notes
    deepc (world)            v1, no push                     36       4 timeouts
    deepc (world)            v1, 150 N push every 50 steps   22       14 falls
    deepc (world / relative) far, no obstacles               40 / 40
    deepc (world)            obstacles                       13       26 collided
    paper, margin 0.05       far, no obstacles               40       ~5 ms/solve
    paper, margin 0.05       obstacles                       30       0 collided, 10 stuck, ~64 ms/solve
    paper, margin 0.15       obstacles                       28

Re-measure: `.venv/bin/python scripts/run_quadruped_deepc.py --scenarios <npz> --kind paper
--out <csv>` (resumable; an eval run counts as an evaluation look in
data/quadruped_deepc/eval_looks.csv). The open-loop-trot results of journey 21 (60/78)
were measured on the removed trot and are reproducible only from git history.
"""
from __future__ import annotations

import time

import numpy as np

from core.deepc import DeePC
from core.hankel import build_hankel
from core.selectdpc import SelectDPC, trajectory_bank

DEFAULT_LIBRARIES = "data/quadruped_libraries_force_v0.npz"

# Copied from QuadrupedGoalEnv defaults (quadruped/env.py); equality is asserted in tests.
_R = np.diag([3.3e-2, 3.3e-2, 1.1e-4])
_ACTION_BOUNDS = np.array([[-0.25, 0.6], [-0.2, 0.2], [-0.8, 0.8]])
_Q = np.diag([1.0, 1.0, 2.0])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def bearing_y_ref(y, goal) -> np.ndarray:
    """`(g_x, g_y, atan2(g_y - y, g_x - x))`, as in the unicycle's."""
    y = np.asarray(y, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    return np.array([goal[0], goal[1], np.arctan2(goal[1] - y[1], goal[0] - y[0])])


class _YawBranch:
    """Mixin: unwrap yaw onto one branch before the QP sees it (see module docstring)."""

    def act(self, y_current, y_ref):
        y, ref = np.array(y_current, float), np.array(y_ref, float)
        c = (self.anchor_headings[self._select_index_for(y)] if self._n_lib > 1
             else _wrap(self._y_buf[-1, 2]))             # select: past window, re-centred on principal branch
        y[2] = c + _wrap(y[2] - c)
        self._y_buf[:, 2] = c + _wrap(self._y_buf[:, 2] - c)
        ref[2] = y[2] + _wrap(ref[2] - y[2])             # nearest-branch bearing
        return super().act(y, ref)


class QuadDeePC(_YawBranch, DeePC):
    pass


def relative_hankel(u, y, T_ini: int, N: int):
    """`build_hankel` with every column's outputs in its own frame: positions and yaw
    relative to the column's last PAST sample (rotated into its heading). The walker is
    translation/rotation invariant and the commands are body-frame, so each column is
    still a valid trajectory; absolute-position Hankels let g stitch columns recorded at
    different places into a plan that moves metres in half a second.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    L = T_ini + N
    Up, Uf, _, _ = build_hankel(u, y, T_ini=T_ini, N=N)
    W = sliding_window_view(np.asarray(y, float), L, axis=0).transpose(0, 2, 1).copy()  # (cols, L, 3)
    ref = W[:, T_ini - 1]
    c, s = np.cos(ref[:, 2]), np.sin(ref[:, 2])
    d = W[..., :2] - ref[:, None, :2]
    W[..., 0] = c[:, None] * d[..., 0] + s[:, None] * d[..., 1]
    W[..., 1] = -s[:, None] * d[..., 0] + c[:, None] * d[..., 1]
    W[..., 2] -= ref[:, None, 2]  # library yaw is unwrapped
    H = W.reshape(len(W), -1).T
    return Up, Uf, H[: T_ini * 3], H[T_ini * 3:]


class QuadRelDeePC(DeePC):
    """DeePC on `relative_hankel` libraries. Each solve moves the past window, the
    reference and the obstacle half-planes into the frame of the last past sample, and
    `last_pred_y` back to the world. The buffer itself stays in world coordinates, so
    `past_buffer` / `reset` / clone-data callers see the same convention as `QuadDeePC`.
    """

    _world_hp = (np.zeros((0, 2)), np.zeros(0))

    def set_halfplanes(self, A, b):
        self._world_hp = (np.asarray(A, float).reshape(-1, 2), np.asarray(b, float).reshape(-1))

    def act(self, y_current, y_ref):
        world = self._y_buf.copy()
        p0, yaw0 = world[-1, :2], world[-1, 2]
        Rm = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]])

        def rel(y):
            y = np.array(y, float).reshape(-1, 3)
            return np.column_stack([(y[:, :2] - p0) @ Rm, _wrap(y[:, 2] - yaw0)])

        if self.n_halfplanes:  # world a.p >= b, p = p0 + Rm p'  ->  (Rm^T a).p' >= b - a.p0
            A, b = self._world_hp
            DeePC.set_halfplanes(self, A @ Rm, b - A @ p0)
        self._y_buf = rel(world)
        try:
            u = super().act(rel(y_current)[0], rel(y_ref)[0])
        finally:
            self._y_buf = np.vstack([world[1:], np.asarray(y_current, float).reshape(1, 3)])
        if u is not None and self.last_pred_y is not None:
            P = self.last_pred_y
            self.last_pred_y = np.column_stack([P[:, :2] @ Rm.T + p0, _wrap(P[:, 2] + yaw0)])
        return u


class QuadSelectDPC(_YawBranch, SelectDPC):
    pass


class PaperDPC:
    """Fawcett et al. (RA-L 2022) form: g eliminated by a pseudo-inverse (their eq. 8), so the
    predictor is FIXED, y_f = G [u_ini; y_ini; u_f; 1], and the QP chooses only u_f.

    DeePC's free g let the optimizer pair full-speed inputs (Uf g) with outputs (Yf g) that
    stop on an obstacle half-plane; here the outputs follow from the inputs, so a satisfied
    constraint means a predicted stop. Outputs are in the frame of the last past sample
    (`relative_hankel`); the buffer stays in world coordinates, as in `QuadRelDeePC`.
    Same cost (Q, R), input bounds, rate limit and obstacle half-planes (soft, linear
    penalty) as DeePC. Held-out position error, 3 libraries -> the 4th, rcond 1e-4:
    median 3 mm / 6 mm / 14 mm at 5 / 10 / 25 steps (p95 40 mm at 25).
    """

    def __init__(self, uy, Q, R, T_ini, N, u_bounds, du_max, rcond=1e-4,
                 n_halfplanes=0, lambda_obs=1e5, solver="CLARABEL", solver_opts=None):
        import cvxpy as cp
        parts = [relative_hankel(u, y, T_ini, N) for u, y in uy]
        Up, Uf, Yp, Yf = (np.hstack([q[k] for q in parts]) for k in range(4))
        H = np.vstack([Up, Yp, Uf, np.ones((1, Up.shape[1]))])
        G = Yf @ np.linalg.pinv(H, rcond=rcond)
        ni = T_ini * 6
        self.G_ini, self.G_u, self.c = G[:, :ni], G[:, ni:-1], G[:, -1]
        self.T_ini, self.N, self.m_u, self.p_y = T_ini, N, 3, 3
        self.n_halfplanes, self.solver = int(n_halfplanes), solver
        # Clarabel by default: OSQP stopped at its iteration limit on the first obstacle solve.
        self.solver_opts = dict(solver_opts or {})
        self._world_hp = (np.zeros((0, 2)), np.zeros(0))

        u = cp.Variable(N * 3)
        self._ini = cp.Parameter(ni)          # [u_ini; y_ini] (relative frame), flattened row-major
        self._ref = cp.Parameter(N * 3)
        y = self.G_ini @ self._ini + self.G_u @ u + self.c
        Qs = np.kron(np.eye(N), np.linalg.cholesky(Q).T)
        Rs = np.kron(np.eye(N), np.linalg.cholesky(R).T)
        cost = cp.sum_squares(Qs @ (y - self._ref)) + cp.sum_squares(Rs @ u)
        lo, hi = u_bounds
        cons = [u >= np.tile(lo, N), u <= np.tile(hi, N)]
        self._u_prev = cp.Parameter(3)
        if du_max is not None:
            shift = cp.hstack([self._u_prev, u[:-3]])
            cons += [u - shift <= np.tile(du_max, N), u - shift >= -np.tile(du_max, N)]
        if self.n_halfplanes:
            sel_x = np.kron(np.eye(N), [1.0, 0.0, 0.0])
            sel_y = np.kron(np.eye(N), [0.0, 1.0, 0.0])
            # Unused slots are a tiny dense row with b far below it, never zeros: OSQP's warm
            # start can only update matrix VALUES, so the sparsity pattern must not change.
            self._hp_A = cp.Parameter((2, self.n_halfplanes), value=np.full((2, self.n_halfplanes), 1e-6))
            self._hp_b = cp.Parameter(self.n_halfplanes, value=np.full(self.n_halfplanes, -1e6))
            self._hp_slack = cp.Variable((N, self.n_halfplanes), nonneg=True)
            pos = cp.hstack([cp.reshape(sel_x @ y, (N, 1), order="F"), cp.reshape(sel_y @ y, (N, 1), order="F")])
            cons.append(pos @ self._hp_A >= np.ones((N, 1)) @ cp.reshape(self._hp_b, (1, self.n_halfplanes), order="F")
                        - self._hp_slack)
            cost = cost + lambda_obs * cp.sum(self._hp_slack)
        self._u = u
        self._problem = cp.Problem(cp.Minimize(cost), cons)
        self._u_buf = self._y_buf = None
        self.last_pred_y, self.last_library_idx = None, 0

    def reset(self, y_initial, u_initial=None):
        u0 = np.zeros(3) if u_initial is None else np.asarray(u_initial, float)
        self._u_buf = np.tile(u0, (self.T_ini, 1))
        self._y_buf = np.tile(np.asarray(y_initial, float), (self.T_ini, 1))

    @property
    def past_buffer(self):
        return self._u_buf.copy(), self._y_buf.copy()

    def set_halfplanes(self, A, b):
        self._world_hp = (np.asarray(A, float).reshape(-1, 2), np.asarray(b, float).reshape(-1))

    def act(self, y_current, y_ref):
        world = self._y_buf
        p0, yaw0 = world[-1, :2], world[-1, 2]
        Rm = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]])

        def rel(y):
            y = np.array(y, float).reshape(-1, 3)
            return np.column_stack([(y[:, :2] - p0) @ Rm, _wrap(y[:, 2] - yaw0)])

        y_rel = rel(world)
        y_rel[:, 2] = np.unwrap(y_rel[:, 2])
        self._ini.value = np.concatenate([self._u_buf.ravel(), y_rel.ravel()])
        ref = rel(y_ref)[0]
        self._ref.value = np.tile(ref, self.N)
        self._u_prev.value = self._u_buf[-1]
        if self.n_halfplanes:
            A, b = self._world_hp
            At, bb = np.full((2, self.n_halfplanes), 1e-6), np.full(self.n_halfplanes, -1e6)
            At[:, :len(A)], bb[:len(b)] = (A @ Rm).T + 1e-12, b - A @ p0
            self._hp_A.value, self._hp_b.value = At, bb
        self._problem.solve(solver=self.solver, warm_start=True, **self.solver_opts)
        if self._problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"PaperDPC QP failed: status={self._problem.status}")
        uf = self._u.value
        u_t = uf[:3].copy()
        P = (self.G_ini @ self._ini.value + self.G_u @ uf + self.c).reshape(self.N, 3)
        self.last_pred_y = np.column_stack([P[:, :2] @ Rm.T + p0, _wrap(P[:, 2] + yaw0)])
        self._u_buf = np.vstack([self._u_buf[1:], u_t])
        self._y_buf = np.vstack([world[1:], np.asarray(y_current, float).reshape(1, 3)])
        return u_t


def build_canonical_quadruped_deepc(
    libraries_path: str = DEFAULT_LIBRARIES,
    T_ini: int = 20,
    N: int = 25,
    lambda_g: float = 2.0,
    lambda_y: float = 3e6,
    affine: bool = False,
    du_scale: float | None = 25.0,
    kind: str = "deepc",
    n_cols: int = 300,
    scs_eps: float | None = None,
    n_obstacles: int = 0,
    lambda_obs: float = 1e5,
    frame: str = "world",
    obs_margin: float = 0.05,
):
    """Return `(controller, info)`. `du_scale=None` disables the rate limit.

    `scs_eps` sets SCS's eps_abs and eps_rel; None keeps the solver defaults.
    """
    if kind not in ("deepc", "select", "paper"):
        raise ValueError(f"kind must be 'deepc', 'select' or 'paper', got {kind!r}")
    with np.load(libraries_path) as data:
        anchors = np.asarray(data["anchors"], dtype=np.float64)
        uy = [(data[f"u_{i}"], data[f"y_{i}"]) for i in range(len(anchors))]
    ab = _ACTION_BOUNDS.copy()
    du_max = None if du_scale is None else (ab[:, 1] - ab[:, 0]) / du_scale
    common = dict(Q=_Q.copy(), R=_R.copy(), T_ini=T_ini, N=N, lambda_g=lambda_g,
                  lambda_y=lambda_y, u_bounds=(ab[:, 0], ab[:, 1]),
                  du_max=du_max, affine=affine, n_halfplanes=n_obstacles, lambda_obs=lambda_obs)
    if scs_eps is not None:
        common["solver_opts"] = {"eps_abs": scs_eps, "eps_rel": scs_eps}
    if frame not in ("world", "relative"):
        raise ValueError(f"frame must be 'world' or 'relative', got {frame!r}")
    if kind == "paper":  # always relative-frame, one merged library
        ctrl = PaperDPC(uy, _Q.copy(), _R.copy(), T_ini, N, (ab[:, 0], ab[:, 1]), du_max,
                        n_halfplanes=n_obstacles, lambda_obs=lambda_obs)
    elif kind == "deepc" and frame == "relative":
        # Heading is rotated out, so the 4 heading libraries become one; every 4th column
        # keeps the QP the size of one library (adjacent windows are near-duplicates).
        parts = [relative_hankel(u, y, T_ini, N) for u, y in uy]
        lib = tuple(np.hstack([q[i] for q in parts])[:, ::len(parts)] for i in range(4))
        ctrl = QuadRelDeePC([lib], anchor_headings=np.zeros(1), **common)
    elif kind == "deepc":
        libs = [build_hankel(u, y, T_ini=T_ini, N=N) for u, y in uy]
        ctrl = QuadDeePC(libs, anchor_headings=anchors, **common)
    else:
        bank = trajectory_bank([u for u, _ in uy], [y for _, y in uy], T_ini, N)
        ctrl = QuadSelectDPC(bank, anchor_headings=np.zeros(1), n_cols=n_cols,
                             n_max=1, carry_prediction=False, **common)
    # obs_margin: clearance (m) the half-planes keep beyond the safety circle. It must cover
    # the prediction error while circling a pillar: at 0.05 the relative-frame plan rides the
    # boundary and a 1-4 cm/step error while turning and sidestepping drifts the trunk in.
    ctrl.obs_margin = obs_margin
    info = {
        "kind": kind, "anchors": anchors, "u_init": np.zeros(3),
        "action_bounds": ab, "Q": _Q.copy(), "R": _R.copy(), "T_ini": T_ini, "N": N,
        "lambda_g": lambda_g, "lambda_y": lambda_y, "affine": affine,
        "du_max": du_max, "n_cols": n_cols, "libraries_path": libraries_path,
        "n_obstacles": n_obstacles, "lambda_obs": lambda_obs, "frame": frame, "obs_margin": obs_margin,
    }
    return ctrl, info


def obstacle_halfplanes(y, obstacles, robot_radius, margin=0.05):
    """One half-plane per obstacle, tangent to its safety circle (+ margin) and facing the
    robot: a = unit vector obstacle -> robot, b = a . centre + r + robot_radius + margin.
    Rebuilt every step around the current position, so the QP stays convex.
    """
    o = np.asarray(obstacles, float).reshape(-1, 3)
    d = np.asarray(y, float)[:2] - o[:, :2]
    a = d / np.linalg.norm(d, axis=1, keepdims=True)
    return a, np.sum(a * o[:, :2], axis=1) + o[:, 2] + robot_radius + margin


def set_obstacles(ctrl, env) -> None:
    """Hand the env's obstacles to a DeePC built with n_obstacles > 0 (no-op otherwise)."""
    if getattr(ctrl, "n_halfplanes", 0) and len(env.obstacles):
        ctrl.set_halfplanes(*obstacle_halfplanes(env.y, env.obstacles, env.robot_radius,
                                                 getattr(ctrl, "obs_margin", 0.05)))


def run_episode(ctrl, info, env, scenarios, i) -> dict:
    """Run scenario `i` to termination. A QP `RuntimeError` ends it with `qp_fail=True`."""
    from quadruped.scenarios import reset_to

    reset_to(env, scenarios, i)
    ctrl.reset(env.y, info["u_init"])
    reached = fell = truncated = qp_fail = collided = False
    steps, times = 0, []
    while True:
        t0 = time.perf_counter()
        set_obstacles(ctrl, env)
        try:
            u = ctrl.act(env.y, bearing_y_ref(env.y, env.goal))
        except RuntimeError:
            qp_fail = True
            break
        times.append(time.perf_counter() - t0)
        _, _, term, trunc, inf = env.step(u)
        steps += 1
        reached, fell, truncated = bool(inf.get("reached", False)), bool(inf.get("fell", False)), bool(trunc)
        collided = bool(inf.get("collided", False))
        if term or trunc:
            break
    return {
        "id": int(i), "reached": reached, "fell": fell, "truncated": truncated,
        "qp_fail": qp_fail, "collided": collided, "steps": steps,
        "final_dist": float(np.linalg.norm(env.y[:2] - env.goal)),
        "mean_solve_s": float(np.mean(times)) if times else 0.0,
    }
