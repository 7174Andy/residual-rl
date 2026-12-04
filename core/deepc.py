"""DeePC: data-EnablEd predictive control (Coulson, Lygeros, Dörfler 2019).

The behavioral-systems-theory-based data-driven predictive controller. Given a
length-T offline trajectory `(u_t, y_t)`, the controller predicts future
outputs as linear combinations of columns of the data Hankel matrices and
solves a regularized QP each step to track a reference.

This controller follows the reference paper's (arXiv:2603.07395, Appendix D)
**orientation-keyed library switching** strategy. The unicycle is not globally
Koopman-linearizable, so a single Hankel spanning all headings would mix
incompatible local linearizations; instead we keep one data library per
heading region and, each step, route prediction to the library whose anchor
heading is closest to the robot's current heading.

Crucially this is **one** controller with **one** cached QP. The Hankel
matrices `(Up, Uf, Yp, Yf)` of the *active* library are held in `cp.Parameter`s
and their values are swapped per step — rather than compiling a separate
problem per library. CVXPY's DPP rules permit `sum_squares(F @ g)` with `F` a
parameter, so the compiled problem is reused across solves and library swaps.

QP (per step) — hybrid regularization following arXiv:2603.07395 (Reg-DDPC):

    min       ‖Yf·g − y_ref_flat‖²_{Q̄}  +  ‖Uf·g‖²_{R̄}
    g, σ_y   + λ_g · ‖g‖_1                  ← L1, induces sparsity in g
             + λ_y · ‖σ_y‖_2²               ← L2 on explicit past-output slack

    s.t. Up · g       = u_ini               (hard past-input constraint)
         Yp · g + σ_y = y_ini               (past-output constraint with slack)
         u_min ≤ Uf·g ≤ u_max               (control bounds, optional)
         |u_j − u_{j−1}| ≤ du_max           (input RATE bound, optional)
         1ᵀg = 1                            (optional, affine=True)

`du_max` defaults to `None`, which adds no constraint and leaves every existing
result bit-identical. It exists because `u_bounds` limits *where* the input may
sit but not how far it may move in one step — harmless when `u` is a velocity
(the unicycle), and not harmless when `u` is an absolute position target (the
Panda's `q_des`), where an unbounded jump walks straight out of the neighbourhood
the active library was collected in. See `_build_problem` for the measurements.

with `Q̄ = I_N ⊗ Q`, `R̄ = I_N ⊗ R`. `Up/Uf/Yp/Yf` are `cp.Parameter`s set to
the selected library each step; `u_ini`, `y_ini`, `y_ref_flat` are also
parameters, so the compiled problem (DPP-compliant) is reused.

The L1 on `g` is from the original DeePC paper (Coulson et al. 2019, Eq. 8);
the L2 on the slack matches 2603.07395, which states `λ_g = 2` and
`λ_y = 3·10⁶` as default values, also used here.

A single past-trajectory buffer `(u_ini, y_ini)` of length `T_ini` is shared
across libraries — the robot's actual history is independent of which library
predicts the future.
"""

from __future__ import annotations

from typing import Callable, Optional

import cvxpy as cp
import numpy as np

# A library is a tuple of block-Hankel matrices (Up, Uf, Yp, Yf), e.g. as
# produced by `core.hankel.build_hankel`.
Library = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class DeePC:
    """Single parametric DeePC with orientation-keyed swappable libraries.

    See the module docstring. Holds `N_libraries >= 1` data libraries; selects
    one per `act()` by heading (closest anchor) and feeds its Hankels into one
    cached QP. With a single library, selection is trivial (always index 0) and
    `anchor_headings` / `heading_index` are not consulted — this is the
    plain single-library DeePC case.
    """

    def __init__(
        self,
        libraries: list[Library],
        anchor_headings,
        Q: np.ndarray,
        R: np.ndarray,
        T_ini: int = 5,
        N: int = 12,
        lambda_g: float = 2.0,
        lambda_y: float = 3e6,
        u_bounds: Optional[tuple[np.ndarray, np.ndarray]] = None,
        du_max: Optional[np.ndarray] = None,
        affine: bool = False,
        heading_index: int = 2,
        key_fn: Optional[Callable[[np.ndarray], float]] = None,
        solver: Optional[str] = "SCS",
        solver_opts: Optional[dict] = None,
        n_halfplanes: int = 0,
        lambda_obs: float = 1e5,
        pos_index: tuple[int, int] = (0, 1),
    ):
        if T_ini < 1 or N < 1:
            raise ValueError(f"T_ini, N must be >= 1; got {T_ini}, {N}")
        if not libraries:
            raise ValueError("need at least one library")

        # Derive (m_u, p_y, n_cols) from the first library, then require every
        # library to agree — they share one set of Hankel parameters.
        Up0 = np.asarray(libraries[0][0])
        if Up0.shape[0] % T_ini:
            raise ValueError(
                f"Up rows ({Up0.shape[0]}) must be divisible by T_ini ({T_ini})"
            )
        Yp0 = np.asarray(libraries[0][2])
        if Yp0.shape[0] % T_ini:
            raise ValueError(
                f"Yp rows ({Yp0.shape[0]}) must be divisible by T_ini ({T_ini})"
            )
        m_u = Up0.shape[0] // T_ini
        p_y = Yp0.shape[0] // T_ini
        n_cols = Up0.shape[1]

        if Q.shape != (p_y, p_y):
            raise ValueError(f"Q shape {Q.shape}; expected ({p_y}, {p_y})")
        if R.shape != (m_u, m_u):
            raise ValueError(f"R shape {R.shape}; expected ({m_u}, {m_u})")

        stored: list[Library] = []
        for i, lib in enumerate(libraries):
            Up, Uf, Yp, Yf = (np.asarray(a, dtype=np.float64) for a in lib)
            if Up.shape != (T_ini * m_u, n_cols):
                raise ValueError(
                    f"library {i}: Up shape {Up.shape}; "
                    f"expected ({T_ini * m_u}, {n_cols})"
                )
            if Uf.shape != (N * m_u, n_cols):
                raise ValueError(
                    f"library {i}: Uf shape {Uf.shape}; expected ({N * m_u}, {n_cols})"
                )
            if Yp.shape != (T_ini * p_y, n_cols):
                raise ValueError(
                    f"library {i}: Yp shape {Yp.shape}; "
                    f"expected ({T_ini * p_y}, {n_cols})"
                )
            if Yf.shape != (N * p_y, n_cols):
                raise ValueError(
                    f"library {i}: Yf shape {Yf.shape}; expected ({N * p_y}, {n_cols})"
                )
            stored.append((Up, Uf, Yp, Yf))

        anchor_headings = np.asarray(anchor_headings, dtype=np.float64)
        if anchor_headings.shape != (len(stored),):
            raise ValueError(
                f"anchor_headings shape {anchor_headings.shape}; "
                f"expected ({len(stored)},)"
            )
        # heading_index is only consulted when switching between libraries AND no
        # key_fn was supplied -- under key_fn the keying quantity need not be a
        # component of y at all (the Panda keys on tip azimuth, atan2(y[1], y[0])).
        if key_fn is None and len(stored) > 1 and not 0 <= heading_index < p_y:
            raise ValueError(
                f"heading_index {heading_index} out of range for p_y={p_y}"
            )

        self._libraries = stored
        self._n_lib = len(stored)
        self.anchor_headings = anchor_headings
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.T_ini = int(T_ini)
        self.N = int(N)
        self.m_u = int(m_u)
        self.p_y = int(p_y)
        self.n_cols = int(n_cols)
        self.lambda_g = float(lambda_g)
        self.lambda_y = float(lambda_y)
        self.u_bounds = u_bounds
        # None keeps the original behaviour exactly -- no rate constraint is added,
        # so every existing unicycle result is bit-identical.
        self.du_max = (None if du_max is None
                       else np.broadcast_to(np.asarray(du_max, dtype=np.float64),
                                            (m_u,)).copy())
        self.affine = bool(affine)
        # Obstacle half-planes (off by default): every predicted position y_k[pos_index]
        # must satisfy a_j . p_k >= b_j - s_kj, s >= 0 penalised by lambda_obs * sum(s).
        # Set them per step with `set_halfplanes`; unused slots are a = 0, b = 0.
        self.n_halfplanes, self.lambda_obs = int(n_halfplanes), float(lambda_obs)
        self.pos_index = tuple(pos_index)
        self.heading_index = int(heading_index)
        self.key_fn = key_fn
        self.solver = solver
        # The Reg-DDPC QP is ill-conditioned at the paper's lambda_y (~3e6) over
        # a large Hankel. cvxpy's incidental QP default (OSQP) hits its iteration
        # cap, and CLARABEL's interior-point factorization can break down
        # numerically (SolverError) on some states. SCS (first-order, with
        # equilibration) is robust across operating points at its own defaults;
        # pass solver/solver_opts to override (e.g. CLARABEL + {"max_iter": ...}).
        self.solver_opts = dict(solver_opts) if solver_opts is not None else {}

        # Single shared past trajectory buffer — primed by reset().
        self._u_buf: Optional[np.ndarray] = None  # shape (T_ini, m_u)
        self._y_buf: Optional[np.ndarray] = None  # shape (T_ini, p_y)

        # While True, act() keeps the library of the previous solve instead of
        # re-keying on y — set by a caller (e.g. on goal reach), cleared by
        # reset(). Subclasses with their own selection honor the same flag.
        self.frozen: bool = False

        # Diagnostics.
        self.last_library_idx: int = -1
        self.last_warm_started: bool = False
        self._prev_idx: int = -1
        # Per-step trace diagnostics, refreshed each act().
        self.last_sigma_y_norm: float = float("nan")  # ‖σ_y‖, past-output slack
        self.last_pred_y: Optional[np.ndarray] = None  # (N, p_y) predicted future
        self.last_objective: float = float("nan")  # QP optimal value

        self._build_problem()

    # ----- QP construction ----------------------------------------------------

    @staticmethod
    def _psd_sqrt(M: np.ndarray) -> np.ndarray:
        """Symmetric matrix square root of a PSD matrix `M`."""
        M = 0.5 * (M + M.T)
        w, V = np.linalg.eigh(M)
        w = np.clip(w, 0.0, None)
        return V @ np.diag(np.sqrt(w)) @ V.T

    def _build_problem(self) -> None:
        g = cp.Variable(self.n_cols)
        sigma_y = cp.Variable(self.T_ini * self.p_y)

        # Active-library Hankels live in parameters, swapped per step.
        Up = cp.Parameter((self.T_ini * self.m_u, self.n_cols))
        Uf = cp.Parameter((self.N * self.m_u, self.n_cols))
        Yp = cp.Parameter((self.T_ini * self.p_y, self.n_cols))
        Yf = cp.Parameter((self.N * self.p_y, self.n_cols))

        u_ini_param = cp.Parameter(self.T_ini * self.m_u)
        y_ini_param = cp.Parameter(self.T_ini * self.p_y)
        y_ref_param = cp.Parameter(self.N * self.p_y)

        # ‖x‖²_Q as ‖Q^{1/2} x‖² keeps the cost DPP-compliant.
        Q_sqrt_bar = np.kron(np.eye(self.N), self._psd_sqrt(self.Q))
        R_sqrt_bar = np.kron(np.eye(self.N), self._psd_sqrt(self.R))

        u_future = Uf @ g
        y_future = Yf @ g
        y_err = y_future - y_ref_param

        cost = (
            cp.sum_squares(Q_sqrt_bar @ y_err)
            + cp.sum_squares(R_sqrt_bar @ u_future)
            + self.lambda_g * cp.norm(g, 1)
            + self.lambda_y * cp.sum_squares(sigma_y)
        )
        constraints: list[cp.Constraint] = [
            Up @ g == u_ini_param,
            Yp @ g + sigma_y == y_ini_param,
        ]
        if self.n_halfplanes:
            # An auxiliary position variable keeps it DPP: A_param @ (Yf_param @ g) is not.
            sel = np.zeros((self.N * 2, self.N * self.p_y))
            for k in range(self.N):
                for c, i in enumerate(self.pos_index):
                    sel[2 * k + c, k * self.p_y + i] = 1.0
            pos = cp.Variable((self.N, 2))
            slack = cp.Variable((self.N, self.n_halfplanes), nonneg=True)
            self._hp_A = cp.Parameter((2, self.n_halfplanes), value=np.zeros((2, self.n_halfplanes)))
            self._hp_b = cp.Parameter(self.n_halfplanes, value=np.zeros(self.n_halfplanes))
            constraints += [cp.vec(pos.T, order="F") == sel @ y_future,  # row-major (x0, y0, x1, ...)
                            pos @ self._hp_A >= np.ones((self.N, 1)) @ cp.reshape(self._hp_b, (1, self.n_halfplanes), order="F") - slack]
            cost = cost + self.lambda_obs * cp.sum(slack)
            self._hp_slack = slack
        objective = cp.Minimize(cost)
        if self.u_bounds is not None:
            u_min, u_max = self.u_bounds
            u_min = np.asarray(u_min, dtype=np.float64).reshape(self.m_u)
            u_max = np.asarray(u_max, dtype=np.float64).reshape(self.m_u)
            constraints.append(u_future >= np.tile(u_min, self.N))
            constraints.append(u_future <= np.tile(u_max, self.N))

        # Rate limit |u_j - u_{j-1}| <= du_max, with u_{-1} the last applied input.
        #
        # `u_bounds` limits WHERE the input may sit, not how far it may move in one
        # step. For the unicycle that gap is harmless -- u is a velocity, so a jump
        # is physically fine. For an ABSOLUTE joint-position target it is not:
        # measured on PandaReach, the QP asked for median 1.9-3.1 rad of movement
        # per 20 ms step, far outside the neighbourhood its library was collected
        # in, making every command an extrapolation of a locally-valid model.
        #
        # A hard constraint rather than the `S||du||^2` cost DeePC-GS uses
        # (arXiv:2509.26334): a cost trades rate against tracking and cannot
        # guarantee the plan stays inside the region where the local model is
        # valid, and `scripts/test_cluster_lti.py` measures that envelope as a
        # threshold (superposition holds to ~14-34% at amplitude 0.05, degrading
        # to ~52-61% at 0.25), not a penalty. Add the soft version too only if the
        # hard bound proves too rigid.
        if self.du_max is not None:
            du_max = np.tile(self.du_max, self.N)
            u_prev = u_ini_param[-self.m_u:]
            u_shift = cp.hstack([u_prev, u_future[: -self.m_u]])
            constraints.append(u_future - u_shift <= du_max)
            constraints.append(u_future - u_shift >= -du_max)

        # Without 1'g = 1 a constant offset in the plant (the quadruped gait's
        # -0.09 m/s vx) scales with sum(g) instead of staying fixed.
        if self.affine:
            constraints.append(cp.sum(g) == 1)

        self._g = g
        self._sigma_y = sigma_y
        self._Up_param = Up
        self._Uf_param = Uf
        self._Yp_param = Yp
        self._Yf_param = Yf
        self._u_ini_param = u_ini_param
        self._y_ini_param = y_ini_param
        self._y_ref_param = y_ref_param
        self._problem = cp.Problem(objective, constraints)

    # ----- API ----------------------------------------------------------------

    def set_halfplanes(self, A: np.ndarray, b: np.ndarray) -> None:
        """Rows a_j (shape (k, 2)) and b_j (k,), k <= n_halfplanes; held until the next call."""
        A, b = np.asarray(A, float).reshape(-1, 2), np.asarray(b, float).reshape(-1)
        if len(A) > self.n_halfplanes:
            raise ValueError(f"{len(A)} half-planes > n_halfplanes={self.n_halfplanes}")
        At, bb = np.zeros((2, self.n_halfplanes)), np.zeros(self.n_halfplanes)
        At[:, :len(A)], bb[:len(b)] = A.T, b
        self._hp_A.value, self._hp_b.value = At, bb

    def reset(
        self,
        y_initial: np.ndarray,
        u_initial: Optional[np.ndarray] = None,
    ) -> None:
        """Prime the shared past buffer with `T_ini` copies of `(u_initial, y_initial)`.

        A "synthetic past": a constant trajectory where the robot held
        `y_initial` while applying `u_initial` (zeros by default). The QP's soft
        past-output constraint absorbs the resulting inconsistency.
        """
        y_initial = np.asarray(y_initial, dtype=np.float64).reshape(self.p_y)
        if u_initial is None:
            u_initial = np.zeros(self.m_u, dtype=np.float64)
        else:
            u_initial = np.asarray(u_initial, dtype=np.float64).reshape(self.m_u)
        self._u_buf = np.tile(u_initial, (self.T_ini, 1))
        self._y_buf = np.tile(y_initial, (self.T_ini, 1))
        # A fresh episode invalidates any prior warm-start, and unfreezes.
        self._prev_idx = -1
        self.frozen = False
        self._g.value = None
        # Clearing the VARIABLE's value is not enough, and that gap was a real bug.
        # `solve(warm_start=True)` restarts the solver from cached state held on the
        # Problem object, which survives `_g.value = None`. SCS is first-order with
        # a finite tolerance, so without this every episode began from wherever the
        # PREVIOUS episode's last solve landed: measured at ~1-5 mm on ~1000 mm
        # Panda reaches, enough that reversing evaluation order changed the answers
        # and a parallel sweep could not reproduce a serial one. Any sweep that
        # loops episodes over one controller was affected.
        #
        # Asserted rather than getattr-guarded on purpose: if a cvxpy upgrade
        # renames this, the right outcome is a loud failure, not silently
        # reintroducing an order dependence that took a parallel/serial mismatch to
        # notice in the first place.
        assert hasattr(self._problem, "_solver_cache"), (
            f"cvxpy {cp.__version__} exposes no Problem._solver_cache, so "
            "warm-start state cannot be cleared between episodes; find its "
            "replacement before deleting this check"
        )
        self._problem._solver_cache = {}

    def prime_buffer(self, u_buf: np.ndarray, y_buf: np.ndarray) -> None:
        """Seed the past buffer with an explicit `(u_buf, y_buf)` of length T_ini.

        Unlike `reset()` (which tiles a single constant past), this accepts an
        arbitrary `T_ini`-step history — used by offline clone-data generation to
        prime realistic, non-degenerate pasts. Behavior-preserving: an equivalent
        buffer yields the same `act()` output as `reset()`. Clears any warm-start.
        """
        u_buf = np.asarray(u_buf, dtype=np.float64)
        y_buf = np.asarray(y_buf, dtype=np.float64)
        if u_buf.shape != (self.T_ini, self.m_u):
            raise ValueError(
                f"u_buf shape {u_buf.shape}; expected ({self.T_ini}, {self.m_u})"
            )
        if y_buf.shape != (self.T_ini, self.p_y):
            raise ValueError(
                f"y_buf shape {y_buf.shape}; expected ({self.T_ini}, {self.p_y})"
            )
        self._u_buf = u_buf.copy()
        self._y_buf = y_buf.copy()
        self._prev_idx = -1
        self._g.value = None

    @property
    def past_buffer(self) -> tuple[np.ndarray, np.ndarray]:
        """Current past buffer as `(u_buf.copy(), y_buf.copy())`, each `(T_ini, ·)`.

        Read this *before* calling `act()` (which slides the buffer)."""
        if self._u_buf is None or self._y_buf is None:
            raise RuntimeError("Call reset() or prime_buffer() first.")
        return self._u_buf.copy(), self._y_buf.copy()

    def _select_index(self, key: float) -> int:
        """Index of the library whose anchor is closest to `key` on the circle."""
        # Wrap-aware shortest signed angular difference; pick smallest |diff|.
        diffs = (key - self.anchor_headings + np.pi) % (2 * np.pi) - np.pi
        return int(np.argmin(np.abs(diffs)))

    def _select_index_for(self, y_current: np.ndarray) -> int:
        """Library index for a measurement. Trivially 0 with one library.

        With `key_fn` unset the key is `y_current[heading_index]`, which is the
        original heading-keyed rule. With `key_fn` set the key is `key_fn(y)`,
        which lets a system key on a quantity that is a *function* of `y` rather
        than a component of it.
        """
        if self._n_lib == 1:
            return 0
        key = (
            float(y_current[self.heading_index])
            if self.key_fn is None
            else float(self.key_fn(y_current))
        )
        return self._select_index(key)

    def act(self, y_current: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
        """Solve the QP for the current step and return `u_t` (shape `(m_u,)`).

        Args:
            y_current: current observation, shape `(p_y,)`. Used to select the
                library (by heading) and to update the past-output buffer after
                the solve.
            y_ref: reference output. Either shape `(p_y,)` (broadcast across the
                `N`-step horizon) or shape `(N, p_y)` (per-step reference).

        Returns:
            `u_t`: applied control input, shape `(m_u,)`.

        Raises:
            RuntimeError: if `reset()` hasn't been called, or the QP fails.
        """
        if self._u_buf is None or self._y_buf is None:
            raise RuntimeError("Call reset() before act().")

        y_current = np.asarray(y_current, dtype=np.float64).reshape(self.p_y)
        y_ref = np.asarray(y_ref, dtype=np.float64)
        if y_ref.ndim == 1:
            if y_ref.shape[0] != self.p_y:
                raise ValueError(
                    f"y_ref shape {y_ref.shape}; expected ({self.p_y},) or ({self.N}, {self.p_y})"
                )
            y_ref_flat = np.tile(y_ref, self.N)
        elif y_ref.ndim == 2:
            if y_ref.shape != (self.N, self.p_y):
                raise ValueError(
                    f"y_ref shape {y_ref.shape}; expected ({self.N}, {self.p_y})"
                )
            y_ref_flat = y_ref.flatten()
        else:
            raise ValueError(f"y_ref must be 1-D or 2-D; got ndim={y_ref.ndim}")

        # Select the active library by heading (trivially 0 for a single
        # library) — unless frozen, which pins the previous solve's library.
        if self.frozen and self._prev_idx >= 0:
            idx = self._prev_idx
        else:
            idx = self._select_index_for(y_current)

        # A warm-start `g` indexes the *previous* library's columns; clear it on
        # a switch so the solve doesn't start from a meaningless point.
        warm = idx == self._prev_idx
        self.last_warm_started = warm
        if not warm:
            self._g.value = None

        Up, Uf, Yp, Yf = self._libraries[idx]
        self._Up_param.value = Up
        self._Uf_param.value = Uf
        self._Yp_param.value = Yp
        self._Yf_param.value = Yf
        self._u_ini_param.value = self._u_buf.flatten()
        self._y_ini_param.value = self._y_buf.flatten()
        self._y_ref_param.value = y_ref_flat

        try:
            self._problem.solve(solver=self.solver, warm_start=True, **self.solver_opts)
        except cp.error.SolverError as exc:
            # A hard solver breakdown (e.g. interior-point numerical failure) is
            # reported as a controller failure, not propagated as a raw cvxpy
            # exception, so callers handle it like any other QP failure.
            raise RuntimeError(f"DeePC QP failed: solver error ({exc})") from exc
        status = self._problem.status
        if status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"DeePC QP failed: status={status}")

        g_val = self._g.value
        assert g_val is not None
        u_future = Uf @ g_val
        u_t = u_future[: self.m_u].copy()
        # Solver tolerance can produce sub-microscopic bound violations; clip to
        # guarantee the returned action lies inside u_bounds.
        if self.u_bounds is not None:
            u_t = np.clip(u_t, self.u_bounds[0], self.u_bounds[1])

        # Trace diagnostics: what the QP *believes* will happen under its own plan.
        self.last_sigma_y_norm = (
            float(np.linalg.norm(self._sigma_y.value))
            if self._sigma_y.value is not None
            else float("nan")
        )
        self.last_pred_y = (Yf @ g_val).reshape(self.N, self.p_y)
        self.last_objective = float(self._problem.value)

        # Slide the shared buffer: drop oldest, append (u_t, y_current).
        self._u_buf = np.roll(self._u_buf, -1, axis=0)
        self._u_buf[-1] = u_t
        self._y_buf = np.roll(self._y_buf, -1, axis=0)
        self._y_buf[-1] = y_current

        self._prev_idx = idx
        self.last_library_idx = idx
        return u_t

    def diagnose_forward(
        self,
        y_current: np.ndarray,
        y_ref: np.ndarray,
        v_floor: float,
        v_component: int = 0,
    ) -> dict:
        """Counterfactual probe: can the selected library represent driving in?

        Re-solves the QP at the *current* past buffer (does NOT mutate it) with the
        first future step's `v` constrained `>= v_floor`. Returns the resulting
        predicted future and slack. Interpretation when `act()` is collapsing
        (`v ≈ 0`):

        - forced solve still predicts **no approach** to the goal, or its past-slack
          `σ_y` blows up / it goes infeasible → the library's column span cannot
          represent forward progress from this heading/geometry → **data coverage**.
        - forced solve predicts real approach at a modestly higher objective → the
          data *can* drive in and the unconstrained QP simply declined →
          **cost-shaping / cold-start**.

        This builds a fresh (non-parametric) problem each call — diagnostic only,
        not on the control hot path.
        """
        if self._u_buf is None or self._y_buf is None:
            raise RuntimeError("Call reset() before diagnose_forward().")

        y_current = np.asarray(y_current, dtype=np.float64).reshape(self.p_y)
        idx = self._select_index_for(y_current)
        Up, Uf, Yp, Yf = self._libraries[idx]

        y_ref = np.asarray(y_ref, dtype=np.float64)
        y_ref_flat = (
            np.tile(y_ref, self.N) if y_ref.ndim == 1 else y_ref.flatten()
        )

        g = cp.Variable(self.n_cols)
        sigma_y = cp.Variable(self.T_ini * self.p_y)
        Q_sqrt_bar = np.kron(np.eye(self.N), self._psd_sqrt(self.Q))
        R_sqrt_bar = np.kron(np.eye(self.N), self._psd_sqrt(self.R))
        u_future = Uf @ g
        y_future = Yf @ g

        objective = cp.Minimize(
            cp.sum_squares(Q_sqrt_bar @ (y_future - y_ref_flat))
            + cp.sum_squares(R_sqrt_bar @ u_future)
            + self.lambda_g * cp.norm(g, 1)
            + self.lambda_y * cp.sum_squares(sigma_y)
        )
        constraints = [
            Up @ g == self._u_buf.flatten(),
            Yp @ g + sigma_y == self._y_buf.flatten(),
            u_future[v_component] >= v_floor,  # force forward motion this step
        ]
        if self.u_bounds is not None:
            u_min = np.asarray(self.u_bounds[0], dtype=np.float64).reshape(self.m_u)
            u_max = np.asarray(self.u_bounds[1], dtype=np.float64).reshape(self.m_u)
            constraints.append(u_future >= np.tile(u_min, self.N))
            constraints.append(u_future <= np.tile(u_max, self.N))

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=self.solver, **self.solver_opts)
        except cp.error.SolverError as exc:
            return {"idx": idx, "status": f"solver_error: {exc}"}
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return {"idx": idx, "status": prob.status}

        g_val = g.value
        sigma_val = sigma_y.value
        assert g_val is not None and sigma_val is not None
        return {
            "idx": idx,
            "status": prob.status,
            "pred_y": (Yf @ g_val).reshape(self.N, self.p_y),
            "u_first": (Uf @ g_val)[: self.m_u].copy(),
            "sigma_y_norm": float(np.linalg.norm(sigma_val)),
            "objective": float(prob.value),
        }
