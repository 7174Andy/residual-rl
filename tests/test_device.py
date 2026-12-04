# tests/test_device.py
"""Device selection: CUDA -> MPS -> CPU, with safe fallback."""
from __future__ import annotations

import pytest
import torch

from rl.device import select_device


def test_unavailable_override_falls_back_with_warning(recwarn):
    # CUDA is not present on this box; asking for it must warn and fall back,
    # never raise.
    if torch.cuda.is_available():
        pytest.skip("CUDA available; fallback path cannot be exercised")
    dev = select_device("cuda")
    assert dev.type in ("mps", "cpu")
    assert any("cuda" in str(w.message).lower() for w in recwarn.list)


