import numpy as np

from quadruped.force_walker import run_held


def test_walks_forward_without_falling():
    out = run_held((0.5, 0.0, 0.0), seconds=4.0)
    assert not out["fell"]
    assert 0.35 < out["v_mean"][0] < 0.6
    assert np.all(np.abs(out["v_mean"][1:]) < 0.05)


def test_sideways_and_turning_go_the_commanded_way():
    assert run_held((0.0, 0.2, 0.0), seconds=4.0)["v_mean"][1] > 0.08
    assert run_held((0.0, 0.0, -0.8), seconds=4.0)["v_mean"][2] < -0.5
