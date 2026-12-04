# tests/test_deepc_accessors.py
"""prime_buffer / past_buffer: arbitrary-past priming, behavior-preserving."""
from __future__ import annotations

import numpy as np

from core.deepc import DeePC
from tests.deepc_scenarios import ANCHORS, N, Q, R, T_INI, multi_libraries
from core.hankel import build_hankel


def _controller() -> DeePC:
    libs = [build_hankel(u, y, T_ini=T_INI, N=N) for u, y in multi_libraries(4)]
    return DeePC(libs, anchor_headings=ANCHORS, Q=Q, R=R, T_ini=T_INI, N=N,
                 lambda_g=1.0, lambda_y=1e3, solver="CLARABEL")


def test_prime_buffer_matches_reset_constant_past():
    # reset() builds a *constant* past; prime_buffer with the same tiled values
    # must yield an identical act() output (proves it's behavior-preserving).
    c1 = _controller()
    c2 = _controller()
    y0 = np.array([0.3, -0.2, 0.1])
    u0 = np.array([0.5, 0.0])
    y_ref = np.array([1.0, 1.0, 0.0])

    c1.reset(y0, u_initial=u0)
    c2.prime_buffer(np.tile(u0, (T_INI, 1)), np.tile(y0, (T_INI, 1)))

    u1 = c1.act(y0, y_ref)
    u2 = c2.act(y0, y_ref)
    assert np.allclose(u1, u2, atol=1e-6)


