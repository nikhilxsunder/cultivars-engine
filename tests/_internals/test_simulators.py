# filepath: /tests/_internals/test_simulators.py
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
"""Tests for argument validation shared by the path simulators.

Every simulator takes a path length ``n`` and a burn-in ``burn``. A value that
is not an integer is refused by name with the package's own error, before it
reaches an array allocation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from cultivars_engine._internals._simulators import (
    _simulate_arma,
    _simulate_conditional_variance,
    _simulate_markov_switching,
    _simulate_two_regime,
)
from cultivars_engine.exceptions import SpecificationError

_EMPTY: npt.NDArray[np.float64] = np.array([])


def _arma(n: int, burn: int) -> object:
    """Run the ARMA simulator at the given lengths."""
    return _simulate_arma(
        n,
        ar=np.array([0.5]),
        ma=_EMPTY,
        sigma=1.0,
        rng=np.random.default_rng(0),
        burn=burn,
    )


def _variance(n: int, burn: int) -> object:
    """Run the conditional-variance simulator at the given lengths."""
    return _simulate_conditional_variance(
        n,
        vol="GARCH",
        omega=0.05,
        alpha=np.array([0.08]),
        gamma=_EMPTY,
        beta=np.array([0.88]),
        const=0.0,
        ar=_EMPTY,
        ma=_EMPTY,
        rng=np.random.default_rng(0),
        burn=burn,
    )


def _switching(n: int, burn: int) -> object:
    """Run the Markov-switching simulator at the given lengths."""
    return _simulate_markov_switching(
        n,
        transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        intercepts=np.array([-1.0, 1.0]),
        ar_params=np.array([[0.3], [0.3]]),
        variances=np.array([1.0, 1.0]),
        rng=np.random.default_rng(0),
        burn=burn,
    )


def _two_regime(n: int, burn: int) -> object:
    """Run the two-regime simulator at the given lengths."""
    return _simulate_two_regime(
        n,
        lower=np.array([0.0, 0.5]),
        upper=np.array([0.0, -0.3]),
        order=1,
        delay=1,
        sigma=1.0,
        weight=lambda z: float(z > 0.0),
        rng=np.random.default_rng(0),
        burn=burn,
    )


_SIMULATORS: tuple[Callable[[int, int], object], ...] = (
    _arma,
    _variance,
    _switching,
    _two_regime,
)


@pytest.mark.parametrize("simulate", _SIMULATORS)
@pytest.mark.parametrize(
    ("n", "burn", "message"),
    [
        (2.5, 0, r"n must be an integer; got 2\.5\."),
        (True, 0, r"n must be an integer; got True\."),
        (0, 0, r"n must be >= 1; got 0\."),
        (10, 1.5, r"burn must be an integer; got 1\.5\."),
        (10, -1, r"burn must be >= 0; got -1\."),
    ],
)
def test_simulators_refuse_malformed_lengths_by_name(
    simulate: Callable[[int, int], object], n: int, burn: int, message: str
) -> None:
    """A fractional, boolean or out-of-range length raises ``SpecificationError``."""
    with pytest.raises(SpecificationError, match=message):
        simulate(n, burn)


@pytest.mark.parametrize("simulate", _SIMULATORS)
def test_simulators_accept_numpy_integers(simulate: Callable[[int, int], object]) -> None:
    """A NumPy integer length is an integer and runs as before."""
    out = simulate(cast("int", np.int64(20)), cast("int", np.int64(5)))
    path = out[0] if isinstance(out, tuple) else out
    assert np.asarray(path).shape[0] == 20
