# filepath: /tests/_core/test_defaults.py
#
# Copyright (c) 2026 Nikhil Sunder and John Bernardin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Tests for numerical defaults whose values carry a guarantee."""

from __future__ import annotations

import numpy as np

from cultivars_engine._core._defaults import _STUDENT_DF_GRID


def test_student_df_grid_has_a_finite_variance_at_every_point() -> None:
    """Every candidate exceeds two, so ``df / (df - 2)`` is finite for any draw."""
    assert float(_STUDENT_DF_GRID.min()) == 3.0
    assert bool(np.all(np.isfinite(_STUDENT_DF_GRID / (_STUDENT_DF_GRID - 2.0))))
    assert bool(np.all(np.diff(_STUDENT_DF_GRID) > 0.0))
