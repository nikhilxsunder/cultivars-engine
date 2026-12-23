# filepath: /tests/_core/test_named_floors.py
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
"""Tests that the floors and starting values the models use are named constants."""

from __future__ import annotations

import numpy as np
import pytest

from cultivars_engine._core._defaults import (
    _ADAPTIVE_PILOT_RIDGE,
    _ADAPTIVE_WEIGHT_FLOOR,
    _FACTOR_SV_MIN_OBS,
    _NS_MIN_DATES,
    _NS_MIN_MATURITIES,
    _STUDENT_DF_GRID,
    _STUDENT_DF_START,
)


def test_values_are_the_ones_the_models_used_inline() -> None:
    """Naming the literals changes no behaviour."""
    assert _STUDENT_DF_START == 10.0
    assert _ADAPTIVE_PILOT_RIDGE == 0.01
    assert _ADAPTIVE_WEIGHT_FLOOR == 1e-3
    assert _FACTOR_SV_MIN_OBS == 50
    assert _NS_MIN_MATURITIES == 4
    assert _NS_MIN_DATES == 30


def test_student_start_is_a_point_of_the_grid() -> None:
    """The estimated chain starts where the grid prior puts mass."""
    assert _STUDENT_DF_START in _STUDENT_DF_GRID
    assert float(np.min(_STUDENT_DF_GRID)) < _STUDENT_DF_START < float(np.max(_STUDENT_DF_GRID))


def test_adaptive_floor_caps_the_weight() -> None:
    """A pilot estimate of zero gives a finite weight."""
    assert pytest.approx(1000.0) == 1.0 / _ADAPTIVE_WEIGHT_FLOOR
