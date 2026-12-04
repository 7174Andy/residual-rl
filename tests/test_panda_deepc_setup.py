"""The canonical Panda DeePC configuration.

The key is tip azimuth, atan2(y[1], y[0]) -- the structural analog of the
unicycle's heading key. Note it is a *function* of y, not a component, which is
why DeePC needed a key_fn hook.
"""
from __future__ import annotations

import numpy as np
import pytest

from panda import data_collection as dc
from panda import deepc_setup as ds
from panda.env import PandaReachEnv

LIB_V1 = "data/panda_libraries_v1.npz"


@pytest.mark.integration
def test_each_anchor_configuration_selects_its_own_library():
    """The whole point of azimuth keying: an arm parked at anchor i must route to
    library i."""
    d, info = ds.build_canonical_panda_deepc()
    env = PandaReachEnv(max_steps=10**9)
    try:
        for i, q1 in enumerate(dc.PANDA_ANCHOR_Q1):
            dc._reset_to_anchor(env, dc.anchor_qpos(env.model, q1))
            assert d._select_index_for(env.y) == i
    finally:
        env.close()


@pytest.mark.integration
def test_one_closed_loop_step_returns_a_bounded_action():
    d, info = ds.build_canonical_panda_deepc()
    env = PandaReachEnv()
    try:
        env.reset(seed=0)
        d.reset(env.y, u_initial=info["u_init"])
        u = d.act(env.y, env.y_ref)
        assert u.shape == (7,)
        assert np.all(np.abs(u) <= 0.2 + 1e-9)
        assert np.all(np.isfinite(u))
    finally:
        env.close()


@pytest.mark.integration
def test_ext_output_widens_p_y_but_keeps_the_cost_identical():
    """Q must be diag(I_3, 0_7): the extra outputs inform prediction, not the cost.

    If the q block ever picked up weight, DeePC would start trading tip error for
    joint-space error against a y_ref whose q block is arbitrary zeros -- it would
    drive the arm toward the middle of its safe box and the reach rate would drop
    for a reason no reach-rate number could explain.
    """
    tip, i_tip = ds.build_canonical_panda_deepc(libraries_path=LIB_V1, output="tip")
    ext, i_ext = ds.build_canonical_panda_deepc(libraries_path=LIB_V1, output="ext")

    assert (tip.p_y, ext.p_y) == (3, 10)
    assert np.array_equal(i_ext["Q"][:3, :3], i_tip["Q"])
    assert np.array_equal(i_ext["Q"][3:, :], np.zeros((7, 10)))
    assert np.array_equal(i_ext["Q"][:, 3:], np.zeros((10, 7)))
    assert np.array_equal(i_ext["R"], i_tip["R"])
    assert (i_tip["y_attr"], i_ext["y_attr"]) == ("y", "y_ext")
    assert (i_tip["y_ref_attr"], i_ext["y_ref_attr"]) == ("y_ref", "y_ref_ext")


def test_policy_reads_the_output_its_info_names():
    """Teeth for the routing: a policy built 'ext' must not read env.y.

    Recorded via a stand-in env, because pairing an ext-mode controller with the
    3-D `env.y` raises a shape error only sometimes -- and a controller reading the
    wrong-but-conformable output would just steer badly and look like bad tuning.
    """
    class SpyEnv:
        step_idx = 0
        y = np.array([0.5, 0.1, 0.6])
        y_ref = np.array([0.4, 0.0, 0.5])
        y_ext = np.concatenate([y, np.zeros(7)])
        y_ref_ext = np.concatenate([y_ref, np.zeros(7)])

        def __init__(self):
            self.read = []

        def __getattribute__(self, name):
            if name in ("y", "y_ref", "y_ext", "y_ref_ext"):
                object.__getattribute__(self, "read").append(name)
            return object.__getattribute__(self, name)

    class FakeDeePC:
        last_library_idx = 0

        def reset(self, *a, **kw):
            pass

        def act(self, y, y_ref):
            return np.zeros(7)

    for out, expect in (("tip", {"y", "y_ref"}), ("ext", {"y_ext", "y_ref_ext"})):
        env = SpyEnv()
        info = {"u_init": np.zeros(7),
                "y_attr": "y" if out == "tip" else "y_ext",
                "y_ref_attr": "y_ref" if out == "tip" else "y_ref_ext"}
        ds.DeePCPolicy(FakeDeePC(), info)(env)
        assert set(env.read) == expect, f"output={out} read {set(env.read)}"


