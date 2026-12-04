import numpy as np
import pytest

from core.deepc import DeePC
from quadruped import deepc_setup as ds
from quadruped.data_collection import collect_libraries
from quadruped.env import QuadrupedGoalEnv
from quadruped.scenarios import generate

EP_KEYS = {
    "id",
    "reached",
    "fell",
    "truncated",
    "qp_fail",
    "collided",
    "steps",
    "final_dist",
    "mean_solve_s",
}


@pytest.fixture(scope="module")
def libs(tmp_path_factory):
    p = tmp_path_factory.mktemp("lib") / "libs.npz"
    np.savez(p, **collect_libraries(T=200, seed=0))
    return str(p)


@pytest.fixture(scope="module")
def scen():
    return generate(n=2)


Y0 = np.array([0.1, -0.2, 0.7])
REF = np.array([1.0, 0.5, 0.3])


def test_pure_function(libs):
    outs = []
    for _ in range(2):
        c, info = ds.build_canonical_quadruped_deepc(libs)
        c.reset(Y0, info["u_init"])
        outs.append([c.act(Y0 + 0.01 * k, REF) for k in range(3)])
    np.testing.assert_array_equal(outs[0], outs[1])


def test_branch_invariance(libs):
    c, info = ds.build_canonical_quadruped_deepc(libs)
    c.reset(Y0, info["u_init"])
    a = c.act(Y0, REF)
    shift = np.array([0, 0, 2 * np.pi])
    c2, _ = ds.build_canonical_quadruped_deepc(libs)
    c2.reset(Y0 + shift, info["u_init"])
    np.testing.assert_allclose(c2.act(Y0 + shift, REF), a, atol=1e-6)


def test_ref_near_pi(libs, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        DeePC, "act", lambda self, y, r: seen.update(y=y, r=r) or np.zeros(3)
    )
    c, info = ds.build_canonical_quadruped_deepc(libs)
    y = np.array([0.0, 0.0, 3.1])
    c.reset(y, info["u_init"])
    c.act(y, np.array([1.0, 1.0, -3.1]))
    assert abs(seen["r"][2] - 3.1) <= np.pi


class _Stub:
    def __init__(self, fail_at=None):
        self.n, self.fail_at = 0, fail_at

    def reset(self, *a):
        pass

    def act(self, y, r):
        self.n += 1
        if self.n == self.fail_at:
            raise RuntimeError("qp")
        return np.zeros(3)


def test_run_episode_stub(scen):
    env = QuadrupedGoalEnv(max_steps=10)
    r = ds.run_episode(_Stub(), {"u_init": np.zeros(3)}, env, scen, 0)
    assert set(r) == EP_KEYS and not r["qp_fail"]
    assert r["steps"] == 10 or r["reached"] or r["fell"]


def test_run_episode_qp_fail(scen):
    env = QuadrupedGoalEnv(max_steps=10)
    r = ds.run_episode(_Stub(fail_at=3), {"u_init": np.zeros(3)}, env, scen, 0)
    assert r["qp_fail"] and r["steps"] == 2 and not r["reached"]


def test_select_crossing_stays_principal(libs):
    c, info = ds.build_canonical_quadruped_deepc(
        libs, kind="select", n_cols=50, T_ini=5, N=12
    )  # 50 cols < 3*T_ini at 20
    c.reset(np.array([0.0, 0.0, 3.0]), info["u_init"])
    for yaw in (3.1, -3.1, -2.9, -2.0, -1.0):
        c.act(np.array([0.0, 0.0, yaw]), REF)
        # stored yaw must not drift 2*pi off the bank's branch after a +-pi crossing
        assert abs(c._y_buf[-1, 2]) <= np.pi + 0.5


def test_deepc_crossing_keeps_buffer_contiguous(libs, monkeypatch):
    c, info = ds.build_canonical_quadruped_deepc(libs, T_ini=5, N=12)
    seen = []

    def fake_act(
        self, y, ref
    ):  # record, then shift the past window like DeePC.act does
        seen.append((self._select_index_for(y), self._y_buf[:, 2].copy()))
        self._y_buf = np.roll(self._y_buf, -1, axis=0)
        self._y_buf[-1] = y
        return np.zeros(3)

    monkeypatch.setattr(DeePC, "act", fake_act)
    c.reset(np.array([0.0, 0.0, 2.9]), info["u_init"])
    for yaw in (3.0, 3.1, -3.1, -3.0, -2.9):
        c.act(np.array([0.0, 0.0, yaw]), REF)
    used = [k for k, _ in seen]
    assert (
        used[0] != used[-1]
    )  # +-pi is the boundary between the 3pi/4 and -3pi/4 libraries
    for _, buf in seen:
        assert np.max(np.abs(np.diff(buf))) < 0.5  # no 2*pi jump in the past window


def test_relative_hankel_puts_each_column_in_its_own_frame():
    from quadruped.deepc_setup import relative_hankel

    t = np.arange(60) * 0.02
    yaw = 0.3 * t + 1.0
    y = np.column_stack(
        [2.0 + np.cos(yaw), -1.0 + np.sin(yaw), yaw]
    )  # arc far from the origin
    u = np.column_stack([np.ones(60), np.zeros(60), 0.3 * np.ones(60)])
    _, _, Yp, Yf = relative_hankel(u, y, T_ini=5, N=4)
    assert np.abs(Yp[-3:]).max() < 1e-12  # reference sample = origin
    np.testing.assert_allclose(
        Yf[:, 0], Yf[:, 30], atol=1e-12
    )  # same motion, same columns


def test_paper_dpc_plan_stops_at_a_halfplane_ahead():
    """The fixed-predictor form: a satisfied half-plane means the PREDICTED path stops,
    because outputs follow from the inputs (the DeePC failure was a plan on the line while
    commanding full speed)."""
    import os

    path = "data/quadruped_libraries_force_v0.npz"
    if not os.path.exists(path):
        pytest.skip("force-walker libraries not collected")
    ctrl, _ = ds.build_canonical_quadruped_deepc(path, kind="paper", n_obstacles=1)
    y = np.array([0.0, 0.0, 0.0])
    ctrl.reset(y)
    ctrl.act(y, np.array([3.0, 0.0, 0.0]))
    assert ctrl.last_pred_y[-1, 0] > 0.1  # free: walks toward x = 3
    ctrl.reset(y)
    ctrl.set_halfplanes([[-1.0, 0.0]], [-0.05])  # -x >= -0.05: stay behind x = 0.05
    u = ctrl.act(y, np.array([3.0, 0.0, 0.0]))
    assert ctrl.last_pred_y[:, 0].max() <= 0.05 + 5e-3
    assert u[0] < 0.2  # and the command agrees: no sprint
