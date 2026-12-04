"""PandaReachEnv: Gym contract, reward, termination, determinism, DeePC accessors."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import panda  # noqa: F401  registers the Gym ID
from panda import model as pm
from panda.env import PandaReachEnv


@pytest.fixture
def env():
    e = PandaReachEnv()
    yield e
    e.close()


def test_env_checker_passes():
    e = PandaReachEnv()
    check_env(e, skip_render_check=True)
    e.close()


def test_dt_ctrl_frame_skip_and_render_fps_stay_in_sync(env):
    """A non-default dt_ctrl must not desync self.dt_ctrl from what
    frame_skip actually rounds to, or from the render_fps derived from it --
    see panda/env.py's dt_ctrl comment for why these three have to agree.
    """
    e = PandaReachEnv(dt_ctrl=0.025)
    try:
        assert e.frame_skip == pm.frame_skip(e.model, 0.025)
        assert e.dt_ctrl == pytest.approx(e.frame_skip * e.model.opt.timestep)
        # render_fps is an int (Gym's metadata convention), so it's the
        # rounded rate, not an exact match to the (generally non-integer)
        # true rate -- what must hold is that it's derived from this
        # instance's own dt_ctrl, not the class-level default of 50.
        assert e.metadata["render_fps"] == round(1.0 / e.dt_ctrl)
        assert e.metadata["render_fps"] != 50
    finally:
        e.close()
    # The default env from the fixture must be untouched (metadata is an
    # instance copy, not a shared mutated class dict).
    assert env.metadata["render_fps"] == 50


def test_reset_is_deterministic_under_seed(env):
    o1, i1 = env.reset(seed=42)
    s1, g1 = env.state.copy(), env.goal.copy()
    o2, i2 = env.reset(seed=42)
    assert np.allclose(o1, o2)
    assert np.allclose(s1, env.state)
    assert np.allclose(g1, env.goal)


def test_min_start_goal_dist_relaxed_uses_a_tested_candidate(env, monkeypatch):
    """The rejection loop must sample, then check -- not check, then sample --
    or an exhausted loop can silently keep an untested final draw as q0 while
    still reporting `min_dist_relaxed`. Force every draw to fail the distance
    check and confirm: exactly 100 calls to sample_config (not 101), and the
    q0/tip actually used are the last call's return value, i.e. a candidate
    that was itself checked and rejected.
    """
    import panda.env as penv

    calls = []
    real_sample_config = penv.sample_config

    def spy(model, data, rng, lo, hi, tip_site_id):
        result = real_sample_config(model, data, rng, lo, hi, tip_site_id)
        calls.append(result)
        return result

    monkeypatch.setattr(penv, "sample_config", spy)
    env.min_start_goal_dist = 1e6  # impossible to satisfy -> exhausts all 100 attempts
    _, info = env.reset(seed=0, options={"goal": np.array([0.4, 0.0, 0.5])})

    assert len(calls) == 100
    assert info["min_dist_relaxed"] is True
    expected_q0, expected_tip = calls[-1]
    assert np.allclose(env.data.qpos, expected_q0)
    assert np.allclose(env.y, expected_tip)


def test_goals_lie_in_reachable_shell(env):
    lo_r, hi_r = pm.TIP_RADIUS_RANGE
    for seed in range(50):
        env.reset(seed=seed)
        assert lo_r <= float(np.linalg.norm(env.goal)) <= hi_r
        assert env.goal[2] >= pm.MIN_TIP_Z


def test_options_qpos_is_clipped_not_rejected(env):
    lo, hi = pm.safe_box(env.model)
    env.reset(seed=0, options={"qpos": hi + 10.0, "goal": np.array([0.4, 0.0, 0.5])})
    assert np.allclose(env.data.qpos, hi)


def test_info_ctrl_matches_clip_of_qpos_before_plus_action(env):
    """info["ctrl"] is what the plant actually received: clip(qpos_before + u,
    safe_box). It must not be confused with info["action"], which is u itself
    (see panda/env.py's module docstring).
    """
    env.reset(seed=0)
    qpos_before = env.data.qpos.copy()
    u = np.full(7, 0.1)  # within delta_max, so last_action == u exactly
    _, _, _, _, info = env.step(u)
    lo, hi = env.safe_box
    expected = np.clip(qpos_before + u, lo, hi)
    assert np.allclose(info["action"], u)
    assert np.allclose(info["ctrl"], expected)


def test_info_ctrl_reflects_box_clip_when_it_fires(env):
    """Pins the trap Important #2 exists to document: when the box clip
    fires, info["ctrl"] - qpos_before diverges from info["action"] (the raw
    u). A data-collection script that records `action` as `u` on a step like
    this would pair it with a `y` the recorded `u` never produced.
    """
    lo, hi = env.safe_box
    env.reset(seed=0, options={"qpos": hi, "goal": np.array([0.4, 0.0, 0.5])})
    qpos_before = env.data.qpos.copy()
    assert np.allclose(qpos_before, hi)
    u = np.full(7, env.delta_max)  # pushes further past the upper bound
    _, _, _, _, info = env.step(u)
    assert np.allclose(info["ctrl"], hi, atol=1e-9)
    assert not np.allclose(info["ctrl"] - qpos_before, info["action"])


def test_reward_matches_formula(env):
    env.reset(seed=0)
    u = np.full(7, 0.05)
    _, reward, term, _, info = env.step(u)
    err = info["y"] - info["y_ref"]
    expected = -(err @ env.Q @ err + u @ env.R @ u)
    if info["reached"]:
        expected += env.reach_bonus
    assert reward == pytest.approx(expected, abs=1e-9)
    assert term == info["reached"]


def test_tip_is_fresh_after_step(env):
    """mj_step leaves site_xpos pre-integration; env.step must refresh it."""
    env.reset(seed=0)
    before = env.y.copy()
    env.step(np.full(7, 0.2))
    after = env.y.copy()
    assert not np.allclose(before, after)
    # y must equal FK of the *post-step* qpos, computed independently.
    fresh = mujoco.MjData(env.model)
    fresh.qpos[:] = env.data.qpos
    fresh.qvel[:] = env.data.qvel
    mujoco.mj_forward(env.model, fresh)
    assert np.allclose(after, fresh.site_xpos[env.tip_site_id], atol=1e-9)


def test_terminates_exactly_on_reach(env):
    env.reset(seed=0)
    # Place the goal on the current tip: the next step must terminate.
    env.goal = env.y.copy()
    _, reward, term, trunc, info = env.step(np.zeros(7))
    assert info["distance"] < env.goal_tolerance
    assert term is True and trunc is False
    assert reward > 0  # the reach bonus dominates a near-zero stage cost


def test_truncates_at_max_steps_and_never_both(env):
    e = PandaReachEnv(max_steps=5, goal_tolerance=1e-9)
    e.reset(seed=0)
    for k in range(5):
        _, _, term, trunc, info = e.step(np.zeros(7))
        assert not (term and trunc)
    assert trunc is True and term is False
    assert info["step_idx"] == 5
    e.close()


def test_render_draws_the_goal_marker():
    e = PandaReachEnv(render_mode="rgb_array")
    e.reset(seed=0)
    frame = e.render().astype(int)
    green = (frame[:, :, 1] - frame[:, :, 0] > 25) & (frame[:, :, 1] - frame[:, :, 2] > 25)
    assert green.sum() > 50, "goal marker sphere not visible in the frame"
    e.close()


def test_q_normalized_maps_the_safe_box_to_pm_one(env):
    """The normalization must be exactly the safe box, not the hardware range.

    Excitation lives inside the safe box, so normalizing by the hardware range
    would leave the q block permanently short of +-1 and quietly reweight it
    against the metre-scale tip block in `lambda_y * ||sigma_y||^2`.
    """
    lo, hi = env.safe_box
    env.reset(seed=0)
    for q, expect in ((lo, -1.0), (hi, 1.0), (0.5 * (lo + hi), 0.0)):
        env.data.qpos[:] = q
        assert env.q_normalized == pytest.approx(np.full(env.nq, expect))
    # And a real configuration lands strictly inside.
    env.reset(seed=3)
    assert np.all(np.abs(env.q_normalized) <= 1.0 + 1e-9)


def test_extended_output_does_not_change_the_reward(env):
    """`y_ext` is additive: the task, the reward and `y` are untouched.

    This is the guard against the change that was deliberately NOT made -- had `y`
    itself been widened to 10-D, `env.Q` would have had to become diag(I_3, 0_7) in
    the same commit to keep the reward identical, and any slip there would silently
    redefine the task while every reach-rate number kept looking plausible.
    """
    env.reset(seed=5)
    assert env.y.shape == (3,)
    assert env.y_ref.shape == (3,)
    assert env.Q.shape == (3, 3)
    rng = np.random.default_rng(0)
    for _ in range(5):
        u = rng.uniform(-env.delta_max, env.delta_max, env.nq)
        _, reward, _, _, info = env.step(u)
        err = env.y - env.y_ref
        expect = -(err @ env.Q @ err + u @ env.R @ u)
        expect += env.reach_bonus if info["distance"] < env.goal_tolerance else 0.0
        assert reward == pytest.approx(expect)


def test_goal_box_confines_goals_and_rejects_unreachable_box():
    box = np.array([[0.3, 0.6], [-0.25, 0.25], [0.2, 0.5]])
    e = PandaReachEnv(goal_box=box)
    for seed in range(20):
        e.reset(seed=seed)
        assert np.all((e.goal >= box[:, 0]) & (e.goal <= box[:, 1]))
    e.close()
    far = PandaReachEnv(goal_box=((5.0, 6.0), (5.0, 6.0), (5.0, 6.0)))
    with pytest.raises(RuntimeError, match="goal_box"):
        far.reset(seed=0)
    far.close()
