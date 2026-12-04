import numpy as np
from quadruped.gait import leg_ik, leg_fk, ABD


def test_ik_fk_round_trip():
    rng = np.random.default_rng(0)
    for side in (1, -1):
        for _ in range(200):
            p = np.array(
                [
                    rng.uniform(-0.15, 0.15),
                    side * ABD + rng.uniform(-0.05, 0.05),
                    rng.uniform(-0.35, -0.18),
                ]
            )
            np.testing.assert_allclose(leg_fk(leg_ik(p, side), side), p, atol=1e-9)
