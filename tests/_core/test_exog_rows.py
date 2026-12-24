# filepath: /tests/_core/test_exog_rows.py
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
"""Tests for what the exogenous-block validator calls the count it checks against."""

from __future__ import annotations

import re

import numpy as np
import pytest

from cultivars_engine._core._validators import _validate_exog_matrix
from cultivars_engine.exceptions import DimensionError


def test_default_message_names_the_endogenous_panel() -> None:
    """Without a label for the count, the message is the one about the panel."""
    with pytest.raises(DimensionError, match="but the endogenous panel has 3"):
        _validate_exog_matrix(np.zeros((2, 1)), nobs=3)


def test_rows_label_replaces_the_panel_in_the_message() -> None:
    """A future path read against a horizon reports steps, not a panel."""
    message = "exog_future has 2 rows but steps is 3; exog_future needs one row for each."
    with pytest.raises(DimensionError, match=re.escape(message)):
        _validate_exog_matrix(np.zeros((2, 1)), nobs=3, label="exog_future", rows_label="steps")


def test_rows_label_does_not_change_an_aligned_block() -> None:
    """The label only words the refusal."""
    block = np.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(
        _validate_exog_matrix(block, nobs=3, rows_label="steps"),
        _validate_exog_matrix(block, nobs=3),
    )
