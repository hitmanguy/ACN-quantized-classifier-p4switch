# AI-assisted: written with Claude (Anthropic); reviewed, run and validated by the Task 1 author.

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantizer import clip_scale, truncate  # noqa: E402


@pytest.mark.parametrize("w,b", [(16, 16), (16, 8), (16, 6), (16, 4), (8, 4)])
def test_truncate_matches_shift_and_bounds(w, b):
    x = np.arange(0, 1 << w)
    q = truncate(x, w, b)
    assert np.array_equal(q, x >> (w - b))
    assert q.min() == 0 and q.max() == (1 << b) - 1


def test_truncate_full_width_is_identity():
    x = np.array([0, 1, 255, 65535])
    assert np.array_equal(truncate(x, 16, 16), x)


@pytest.mark.parametrize("b", [4, 6, 8, 16])
def test_clip_scale_bounds_and_endpoints(b):
    lo, hi = 0, 1500
    x = np.array([-50, 0, 1, 750, 1500, 1501, 65535])
    q = clip_scale(x, lo, hi, b)
    assert q.min() >= 0 and q.max() <= (1 << b) - 1
    assert q[1] == 0                      # lo maps to 0
    assert q[4] == (1 << b) - 1           # hi maps to top code
    assert q[0] == 0                      # below lo clips to 0
    assert q[5] == q[6] == (1 << b) - 1   # above hi clips to top code


@pytest.mark.parametrize("b", [4, 6, 8])
def test_clip_scale_is_monotonic(b):
    x = np.arange(0, 65536)
    q = clip_scale(x, 0, 1500, b)
    assert np.all(np.diff(q) >= 0)        # order preserved, so tree thresholds make sense


def test_returns_integers_for_arrays():
    q = clip_scale(np.array([10, 20, 30]), 0, 100, 8)
    assert np.issubdtype(q.dtype, np.integer)
    t = truncate(np.array([1000, 2000]), 16, 8)
    assert np.issubdtype(t.dtype, np.integer)