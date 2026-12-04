"""Tests for core.hankel."""

from __future__ import annotations

import numpy as np

from core.hankel import build_hankel


# ---- Shapes ------------------------------------------------------------------


# ---- Block content -----------------------------------------------------------


def test_block_content_indices():
    """Up[k*m:(k+1)*m, j] must equal u[j+k]; Uf the analogous suffix."""
    T, m_u = 12, 2
    u = np.arange(T * m_u).reshape(T, m_u).astype(np.float64)
    y = np.arange(T * 3).reshape(T, 3).astype(np.float64)
    T_ini, N = 2, 3
    n_cols = T - (T_ini + N) + 1  # = 8

    Up, Uf, Yp, Yf = build_hankel(u, y, T_ini=T_ini, N=N)
    for j in range(n_cols):
        for k in range(T_ini):
            np.testing.assert_array_equal(Up[k * m_u : (k + 1) * m_u, j], u[j + k])
            np.testing.assert_array_equal(Yp[k * 3 : (k + 1) * 3, j], y[j + k])
        for k in range(N):
            np.testing.assert_array_equal(
                Uf[k * m_u : (k + 1) * m_u, j], u[j + T_ini + k]
            )
            np.testing.assert_array_equal(
                Yf[k * 3 : (k + 1) * 3, j], y[j + T_ini + k]
            )


def test_concat_past_future_is_full_block_hankel():
    """vstack(Up, Uf) reconstructs the full L-block Hankel of u."""
    T, m_u = 30, 2
    u = np.arange(T * m_u).reshape(T, m_u).astype(np.float64)
    y = np.zeros((T, 3))
    T_ini, N = 4, 8
    Up, Uf, _, _ = build_hankel(u, y, T_ini=T_ini, N=N)
    full = np.vstack([Up, Uf])
    L = T_ini + N
    n_cols = T - L + 1
    assert full.shape == (L * m_u, n_cols)
    # Spot-check: column j, block k → u[j+k]
    for j in range(n_cols):
        for k in range(L):
            np.testing.assert_array_equal(full[k * m_u : (k + 1) * m_u, j], u[j + k])


# ---- Validation --------------------------------------------------------------


# ---- End-to-end with real data ----------------------------------------------


