"""panda/validity.py: frame production and the numeric validity report.

The encoder is monkeypatched where it appears, so these tests need no ffmpeg and
write no MP4 -- `encode_video` itself is already covered by
tests/test_video_encoding.py.
"""
from __future__ import annotations


from panda import model as pm
from panda import validity
from panda.env import PandaReachEnv


def test_report_measures_how_often_the_box_clip_fires():
    """ctrl_violations (above) is tautological -- apply_delta produces ctrl by
    clipping to (lo, hi), so comparing it against (lo, hi) again cannot fail.
    box_clip_fired_steps is the informative sibling: how often that clip
    actually changed the requested delta before the plant saw it. Under
    random excitation this should fire on a sizeable fraction of steps
    (measured 24-48% across excitation conditions during design), not be
    near-zero.
    """
    env = PandaReachEnv(render_mode="rgb_array", max_steps=30)
    _, report = validity.record(env, episodes=3, seed=0)
    env.close()
    assert "box_clip_fired_steps" in report
    assert 0 <= report["box_clip_fired_steps"] <= report["steps"]
    assert report["box_clip_fired_steps"] > 0
    text = validity.format_report(report)
    assert "ctrl vs requested target" in text


def test_report_tip_stays_in_measured_workspace_shell():
    env = PandaReachEnv(render_mode="rgb_array", max_steps=25)
    _, report = validity.record(env, episodes=2, seed=2)
    env.close()
    lo_r, hi_r = pm.TIP_RADIUS_RANGE
    assert report["tip_radius_min"] >= lo_r - 1e-6
    assert report["tip_radius_max"] <= hi_r + 1e-6


def test_random_policy_does_not_solve_the_task():
    """The load-bearing assertion.

    If random flailing reaches a 0.05 m ball, the task is trivial and no later
    controller number means anything. Measured: 0/20 seeds reach.
    """
    env = PandaReachEnv(render_mode="rgb_array")
    _, report = validity.record(env, episodes=3, seed=0)
    env.close()
    assert report["reached"] == 0


def test_random_policy_is_reproducible_given_a_seed():
    """The video and its report ARE the environment's evidence -- "run this and
    see what I saw" has to actually hold. env.reset(seed=...) seeds env.np_random
    (goal/start sampling) but Gymnasium leaves action_space's own RNG untouched,
    so record() must seed the action space itself for the random policy's
    actions to replay identically.
    """
    env = PandaReachEnv(render_mode="rgb_array", max_steps=20)
    _, report1 = validity.record(env, episodes=2, seed=0)
    _, report2 = validity.record(env, episodes=2, seed=0)
    env.close()
    assert report1 == report2


