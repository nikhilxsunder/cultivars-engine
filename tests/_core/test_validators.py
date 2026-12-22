# filepath: /tests/_core/test_validators.py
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
"""Tests for the sampler draw-schedule validator.

A sampler runs ``n_draws`` sweeps, discards ``n_burn`` and keeps every
``thin``-th of the rest. The validator refuses the schedules that would run
to completion and return something other than what was asked for.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cultivars_engine._core._validators import _validate_draw_schedule
from cultivars_engine.exceptions import SpecificationError


@given(
    n_burn=st.integers(min_value=0, max_value=200),
    post=st.integers(min_value=1, max_value=400),
    data=st.data(),
)
def test_draw_schedule_returns_the_number_of_kept_draws(
    n_burn: int, post: int, data: st.DataObject
) -> None:
    """The count equals the post-burn sweeps a sampler's ``it % thin == 0`` rule keeps."""
    thin = data.draw(st.integers(min_value=1, max_value=post))
    keep = _validate_draw_schedule(n_burn + post, n_burn, thin)
    assert keep == len(range(0, post, thin))
    assert keep >= 1


def test_draw_schedule_refuses_thinning_past_the_post_burn_run() -> None:
    """``thin`` beyond the post-burn run would keep one draw with zero-width bands."""
    with pytest.raises(SpecificationError, match=r"thin \(200\) must not exceed the post-burn"):
        _validate_draw_schedule(30, 10, 200)
    assert _validate_draw_schedule(30, 10, 20) == 1


def test_draw_schedule_refuses_a_negative_burn() -> None:
    """A negative burn-in would start keeping draws before the first sweep."""
    with pytest.raises(SpecificationError, match="n_burn must be non-negative; got -5"):
        _validate_draw_schedule(100, -5, 1)


@pytest.mark.parametrize(
    ("n_draws", "n_burn", "thin", "message"),
    [
        (50, 50, 1, r"n_draws \(50\) must exceed n_burn \(50\)\."),
        (50, 10, 0, r"thin must be at least 1; got 0\."),
    ],
)
def test_draw_schedule_keeps_the_existing_refusals(
    n_draws: int, n_burn: int, thin: int, message: str
) -> None:
    """The two checks every sampler already made keep their messages."""
    with pytest.raises(SpecificationError, match=message):
        _validate_draw_schedule(n_draws, n_burn, thin)
