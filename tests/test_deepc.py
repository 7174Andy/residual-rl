"""Tests for the single parametric DeePC controller.

The controller holds all orientation-keyed libraries, builds one cached QP with
the Hankel matrices as `cp.Parameter`s, and swaps which library feeds the
predictor each step based on heading. These tests pin:

- equivalence with the legacy two-class implementation (golden fixtures in
  `fixtures/deepc_golden.npz`, generated from the old `DeePC` /
  `LibrarySwitchingDeePC`),
- constructor validation,
- the public API (reset/act, shapes, buffer sliding, bounds),
- orientation routing and warm-start-reset-on-switch behavior.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import deepc_scenarios as S  # noqa: E402

from core.deepc import DeePC  # noqa: E402
from core.hankel import build_hankel  # noqa: E402
from core.selectdpc import SelectDPC, trajectory_bank  # noqa: E402

_FIXTURE = np.load(
    pathlib.Path(__file__).resolve().parent / "fixtures" / "deepc_golden.npz"
)


# ---- Builders from shared scenarios -----------------------------------------


def _defaults(**override) -> dict:
    params = dict(
        Q=S.Q,
        R=S.R,
        T_ini=S.T_INI,
        N=S.N,
        lambda_g=S.LAMBDA_G,
        lambda_y=S.LAMBDA_Y,
        solver=S.SOLVER,
    )
    params.update(override)
    return params


def _build_single(**kw) -> DeePC:
    u, y = S.single_library()
    lib = build_hankel(u, y, T_ini=S.T_INI, N=S.N)
    return DeePC([lib], anchor_headings=[0.0], **_defaults(**kw))


def _build_multi(n: int = 4, **kw) -> DeePC:
    libs = [build_hankel(u, y, T_ini=S.T_INI, N=S.N) for (u, y) in S.multi_libraries(n)]
    return DeePC(libs, anchor_headings=S.ANCHORS[:n], **_defaults(**kw))


def _scalar_lti(T: int, a: float, y0: float, seed: int):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((T, 1))
    y = np.zeros((T, 1))
    y[0] = y0
    for t in range(T - 1):
        y[t + 1] = a * y[t] + u[t]
    return u, y


# ---- Equivalence with legacy implementation ---------------------------------


def test_single_library_matches_legacy_golden():
    c = _build_single()
    seq = S.single_input_sequence()
    c.reset(seq[0][0])
    got = np.array([c.act(yc, yr) for yc, yr in seq])
    np.testing.assert_allclose(got, _FIXTURE["single_u"], atol=1e-5, rtol=1e-4)


def test_multi_library_matches_legacy_golden_outputs_and_routing():
    c = _build_multi()
    seq = S.multi_input_sequence()
    c.reset(seq[0][0])
    got, idx = [], []
    for yc, yr in seq:
        got.append(c.act(yc, yr))
        idx.append(c.last_library_idx)
    np.testing.assert_allclose(np.array(got), _FIXTURE["multi_u"], atol=1e-5, rtol=1e-4)
    assert idx == _FIXTURE["multi_idx"].tolist()


# ---- Constructor validation -------------------------------------------------


# ---- API surface ------------------------------------------------------------


def test_buffer_slides_after_act():
    c = _build_single()
    c.reset(np.array([0.0, 0.0, 0.1]))
    assert c._y_buf is not None
    np.testing.assert_array_equal(c._y_buf[-1], [0.0, 0.0, 0.1])
    c.act(np.array([1.0, 2.0, 0.2]), np.array([1.0, 1.0, 0.0]))
    np.testing.assert_array_equal(c._y_buf[-1], [1.0, 2.0, 0.2])
    c.act(np.array([3.0, 4.0, 0.3]), np.array([1.0, 1.0, 0.0]))
    np.testing.assert_array_equal(c._y_buf[-1], [3.0, 4.0, 0.3])
    np.testing.assert_array_equal(c._y_buf[-2], [1.0, 2.0, 0.2])


# ---- Orientation routing ----------------------------------------------------


def test_select_index_routes_by_quadrant():
    c = _build_multi()
    assert c._select_index(0.1) == 0
    assert c._select_index(2.0) == 1
    assert c._select_index(-2.0) == 2
    assert c._select_index(-0.3) == 3


def test_select_index_wraps_around_pi():
    c = _build_multi()
    assert c._select_index(np.pi - 0.1) == 1
    assert c._select_index(-np.pi + 0.1) == 2


# ---- Warm-start reset on library switch -------------------------------------


def test_warm_start_retained_within_library_and_cleared_on_switch():
    c = _build_multi()
    seq = S.multi_input_sequence()  # routing: 0,0,1,2,3,0,1,2
    c.reset(seq[0][0])
    flags = []
    for yc, yr in seq:
        c.act(yc, yr)
        flags.append(c.last_warm_started)
    assert flags[0] is False  # first solve: nothing to warm-start from
    assert flags[1] is True  # stayed in library 0
    assert flags[2] is False  # switched 0 -> 1, warm-start cleared
    assert flags[3] is False  # switched 1 -> 2
    assert flags[5] is False  # switched 3 -> 0


# ---- Freezing the selection (e.g. at goal reach) -----------------------------


def test_frozen_pins_previous_library_until_reset():
    c = _build_multi()
    y0 = np.array([0.0, 0.0, S.ANCHORS[0]])
    y1 = np.array([0.0, 0.0, S.ANCHORS[1]])
    c.reset(y0)
    c.act(y0, y0)
    assert c.last_library_idx == 0
    c.frozen = True
    c.act(y1, y1)  # heading would route to library 1
    assert c.last_library_idx == 0  # pinned
    c.reset(y1)  # a new episode unfreezes
    assert c.frozen is False
    c.act(y1, y1)
    assert c.last_library_idx == 1


def test_selectdpc_frozen_keeps_last_column_selection():
    pairs = S.multi_libraries(2)
    bank = trajectory_bank([u for u, _ in pairs], [y for _, y in pairs], S.T_INI, S.N)
    c = SelectDPC(bank, anchor_headings=[0.0], n_cols=20, n_max=2, **_defaults())
    y0 = np.array([0.0, 0.0, 0.5])
    c.reset(y0)
    c.act(y0, y0)
    sel = c.last_sel.copy()
    c.frozen = True
    u = c.act(np.array([1.0, -1.0, -2.0]), y0)  # far away: would re-select
    assert np.array_equal(c.last_sel, sel)  # selection untouched
    assert c.last_iters == 0  # marker: no selection pass ran
    assert u.shape == (2,)


# ---- Closed-loop behavior on a simple LTI system ----------------------------


def test_single_library_closed_loop_drives_scalar_lti_to_reference():
    u, y = _scalar_lti(T=400, a=0.9, y0=5.0, seed=0)
    lib = build_hankel(u, y, T_ini=4, N=8)
    c = DeePC(
        [lib],
        anchor_headings=[0.0],
        Q=np.array([[1.0]]),
        R=np.array([[0.01]]),
        T_ini=4,
        N=8,
        lambda_g=1.0,
        lambda_y=1e4,
        solver=S.SOLVER,
    )
    y_cur = np.array([5.0])
    y_ref = np.array([0.0])
    c.reset(y_cur)
    for _ in range(50):
        u_t = c.act(y_cur, y_ref)
        y_cur = 0.9 * y_cur + u_t
    assert abs(y_cur[0]) < 0.5, f"final y={y_cur[0]:.3f} should be near 0"


def test_u_bounds_respected():
    u, y = _scalar_lti(T=200, a=0.9, y0=10.0, seed=1)
    lib = build_hankel(u, y, T_ini=3, N=5)
    u_min, u_max = np.array([-0.5]), np.array([0.5])
    c = DeePC(
        [lib],
        anchor_headings=[0.0],
        Q=np.eye(1),
        R=0.01 * np.eye(1),
        T_ini=3,
        N=5,
        lambda_g=1.0,
        lambda_y=1e4,
        u_bounds=(u_min, u_max),
        solver=S.SOLVER,
    )
    y_cur = np.array([10.0])
    c.reset(y_cur)
    for _ in range(20):
        u_t = c.act(y_cur, np.array([0.0]))
        assert u_t[0] >= u_min[0] - 1e-6
        assert u_t[0] <= u_max[0] + 1e-6
        y_cur = 0.9 * y_cur + u_t


# ---- Solver configuration ---------------------------------------------------


def test_solver_error_is_reported_as_runtime_error():
    # A hard cvxpy SolverError (e.g. interior-point numerical breakdown) must
    # surface as the controller's RuntimeError, not crash the caller.
    import cvxpy as cp

    c = _build_single()
    c.reset(np.array([0.0, 0.0, 0.1]))

    def boom(*a, **k):
        raise cp.error.SolverError("simulated numerical breakdown")

    c._problem.solve = boom
    with pytest.raises(RuntimeError):
        c.act(np.array([0.0, 0.0, 0.1]), np.array([1.0, 1.0, 0.0]))


# ---- Episode independence (warm-start leakage) -------------------------------


def _run_episode(ctrl, u_seq, y0):
    """Drive `ctrl` for a few steps from a fresh reset; return the actions."""
    ctrl.reset(y0, u_initial=np.zeros(2))
    out, y = [], np.asarray(y0, dtype=np.float64)
    for _ in range(4):
        u = ctrl.act(y, np.zeros(3))
        out.append(np.asarray(u).copy())
        y = y + 0.05 * np.concatenate([u, [0.0]])
    return np.array(out)


def test_reset_makes_episodes_independent_of_evaluation_order():
    """`reset()` must clear the SOLVER's warm start, not just the variable value.

    `solve(warm_start=True)` restarts from cached state on the cvxpy Problem, which
    survives `_g.value = None`. Leaving it made every episode begin from wherever
    the previous one's last solve landed, so results depended on evaluation order
    and a parallel sweep could not reproduce a serial one. Regression test: the
    same episode must give the same actions whether it runs first, after another
    episode, or on a controller that has never solved before.
    """
    starts = [
        np.array([0.4, -0.2, 0.1]),
        np.array([-0.9, 0.7, -0.3]),
        np.array([0.2, 0.5, 0.8]),
    ]
    # SCS, not the scenarios' CLARABEL. This must exercise the solver the bug
    # lives in: cvxpy's warm start is a no-op for interior-point CLARABEL, so
    # under it this test passes with the fix REMOVED and proves nothing. SCS is
    # also `core/deepc.py`'s default, i.e. what every Panda/Reacher run uses.
    build = lambda: _build_single(solver="SCS")

    virgin = [_run_episode(build(), np.nan, y0) for y0 in starts]

    shared = build()
    in_order = [_run_episode(shared, np.nan, y0) for y0 in starts]

    shared_rev = build()
    rev = {
        i: _run_episode(shared_rev, np.nan, starts[i])
        for i in reversed(range(len(starts)))
    }

    for i in range(len(starts)):
        np.testing.assert_allclose(
            in_order[i],
            virgin[i],
            atol=1e-7,
            err_msg=f"episode {i} on a reused controller differs from a fresh one",
        )
        np.testing.assert_allclose(
            rev[i],
            virgin[i],
            atol=1e-7,
            err_msg=f"episode {i} depends on the order episodes were run in",
        )


def test_halfplane_keeps_the_plan_behind_the_line():
    from core.hankel import build_hankel

    rng = np.random.default_rng(0)
    u = rng.normal(0, 1, (300, 2))
    lib = build_hankel(u, np.cumsum(u, 0) * 0.1, T_ini=3, N=8)
    c = DeePC(
        [lib],
        anchor_headings=[0.0],
        Q=np.eye(2),
        R=1e-3 * np.eye(2),
        T_ini=3,
        N=8,
        lambda_y=1e3,
        n_halfplanes=2,
        heading_index=0,
    )
    c.reset(np.zeros(2))
    c.act(np.zeros(2), np.array([1.0, 0.0]))
    assert c.last_pred_y[:, 0].max() > 0.5  # unconstrained plan heads to x = 1
    c.reset(np.zeros(2))
    c.set_halfplanes([[-1.0, 0.0]], [-0.3])  # -x >= -0.3, i.e. x <= 0.3
    c.act(np.zeros(2), np.array([1.0, 0.0]))
    assert c.last_pred_y[:, 0].max() <= 0.3 + 1e-2
