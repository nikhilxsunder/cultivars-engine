# filepath: /tests/_internals/test_regime_models.py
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
"""Tests for the regime models: public switching flags and constant threshold variables."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cultivars_engine._internals._fits import (
    _MarkovSwitchingFit,
    _SmoothTransitionFit,
    _ThresholdFit,
)
from cultivars_engine._internals._models import (
    _MarkovSwitchingModel,
    _SmoothTransitionModel,
    _ThresholdModel,
)
from cultivars_engine.exceptions import SpecificationError


class _MSAR(_MarkovSwitchingModel[_MarkovSwitchingFit]):
    """Concrete Markov-switching autoregression that returns the engine fit record."""

    def fit(self) -> _MarkovSwitchingFit:
        """Return the family fit.

        Returns:
            The EM fit record.
        """
        return self._fit_family(seed=0)


class _SETAR(_ThresholdModel[_ThresholdFit]):
    """Concrete threshold autoregression that returns the engine fit record."""

    def fit(self) -> _ThresholdFit:
        """Return the family fit.

        Returns:
            The grid-search fit record.
        """
        return self._fit_family()


class _STAR(_SmoothTransitionModel[_SmoothTransitionFit]):
    """Concrete smooth-transition autoregression that returns the engine fit record."""

    def fit(self) -> _SmoothTransitionFit:
        """Return the family fit.

        Returns:
            The concentrated least-squares fit record.
        """
        return self._fit_family()


def _noise(nobs: int = 200, seed: int = 0) -> npt.NDArray[np.float64]:
    """White noise."""
    return np.asarray(np.random.default_rng(seed).standard_normal(nobs), dtype=np.float64)


@pytest.mark.parametrize(
    "flags",
    [
        {"switching_mean": True, "switching_ar": False, "switching_variance": False},
        {"switching_mean": False, "switching_ar": True, "switching_variance": False},
        {"switching_mean": True, "switching_ar": True, "switching_variance": True},
    ],
)
def test_markov_switching_model_reports_what_switches(flags: dict[str, bool]) -> None:
    """The three flags are readable without reaching into private slots."""
    model = _MSAR(_noise(), order=1, n_regimes=2, **flags)
    assert model.switching_mean is flags["switching_mean"]
    assert model.switching_ar is flags["switching_ar"]
    assert model.switching_variance is flags["switching_variance"]


def test_threshold_model_refuses_a_constant_external_variable() -> None:
    """A threshold variable with one value cannot split the sample."""
    with pytest.raises(SpecificationError, match="threshold_variable is constant"):
        _SETAR(_noise(), order=1, threshold_variable=np.ones(200))


def test_threshold_model_refuses_a_constant_series() -> None:
    """A self-exciting model on a constant series has a constant threshold variable."""
    with pytest.raises(SpecificationError, match="the series is constant"):
        _SETAR(np.full(200, 3.0), order=1)


def test_smooth_transition_model_refuses_a_constant_series() -> None:
    """The refusal arrives at construction, as a specification error."""
    with pytest.raises(SpecificationError, match="the series is constant"):
        _STAR(np.full(200, 3.0), order=1, delay=1, transition="logistic")


def test_a_variable_with_two_values_is_accepted() -> None:
    """Two distinct values are enough to be a threshold variable."""
    indicator = (np.arange(200) >= 100).astype(np.float64)
    model = _SETAR(_noise(), order=1, threshold_variable=indicator)
    assert model.order == 1
