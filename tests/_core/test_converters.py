# filepath: /tests/_core/test_converters.py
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
"""Tests for the dataframe column-length check.

A ragged column set is a shape error at the boundary, so it reports the
package :class:`DimensionError` rather than a bare ``ValueError``.
"""

from __future__ import annotations

import numpy as np
import pytest

from cultivars_engine._core._converters import _check_equal_length
from cultivars_engine.exceptions import DimensionError


def test_ragged_columns_raise_dimension_error() -> None:
    """Unequal column lengths are a geometry error, not a bare ``ValueError``."""
    with pytest.raises(
        DimensionError, match=r"columns must share a length; got \{'a': 2, 'b': 3\}"
    ):
        _check_equal_length({"a": np.zeros(2), "b": np.zeros(3)})
    assert issubclass(DimensionError, ValueError)


def test_equal_length_columns_pass_the_check() -> None:
    """Columns that share a length are accepted without raising."""
    _check_equal_length({"a": np.zeros(2), "b": np.ones(2)})
