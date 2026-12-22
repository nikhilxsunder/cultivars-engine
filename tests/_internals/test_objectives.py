# filepath: /tests/_internals/test_objectives.py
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
"""Tests for the admissible regions of the variance and smooth-transition objectives.

A GJR variance loads on a squared negative shock with ``alpha_i + gamma_i``.
``alpha`` is positive by construction and ``gamma`` is searched unconstrained,
so the sum is the quantity that has to be kept non-negative.

A smooth-transition threshold is identified only where the transition
variable has observations on both sides of it. Past the sample range one
regime is fitted to a handful of tail points and its coefficients are
unbounded, so the search is kept inside the range and away from draws that
leave a regime without enough effective observations to fit it.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cultivars_engine._core._defaults import _PENALTY
from cultivars_engine._internals._fits import _ShortMemoryVarianceFit, _SmoothTransitionFit
from cultivars_engine._internals._models import _ShortMemoryVarianceModel, _SmoothTransitionModel
from cultivars_engine._internals._objectives import _ConditionalVarianceObjective
from cultivars_engine._internals._parameters import _ConditionalVarianceParameters


class _GJR(_ShortMemoryVarianceModel[_ShortMemoryVarianceFit]):
    """Concrete GJR model, used here only to build its objective."""

    def fit(self) -> _ShortMemoryVarianceFit:
        """Return the family fit.

        Returns:
            The maximum-likelihood fit record.
        """
        return self._fit_family()


def _objective(p: int, o: int, q: int) -> _ConditionalVarianceObjective:
    """A zero-mean GJR objective of the given orders.

    Args:
        p: ARCH lags.
        o: Asymmetry lags.
        q: GARCH lags.

    Returns:
        The objective.
    """
    endog = np.random.default_rng(0).standard_normal(200)
    return _GJR(endog, vol="GJR", p=p, o=o, q=q, mean="zero")._build_objective()


def _draw(
    alpha: list[float], gamma: list[float], beta: list[float]
) -> _ConditionalVarianceParameters:
    """A GJR draw with an empty mean block."""
    return _ConditionalVarianceParameters(
        mean=np.zeros(0),
        omega=0.05,
        alpha=np.array(alpha),
        gamma=np.array(gamma),
        beta=np.array(beta),
    )


def test_gjr_refuses_a_negative_loading_on_negative_shocks() -> None:
    """``alpha + gamma < 0`` is inadmissible although the persistence sum is small."""
    objective = _objective(1, 1, 1)
    draw = _draw([0.02], [-0.30], [0.50])
    assert float(draw.alpha.sum() + 0.5 * draw.gamma.sum() + draw.beta.sum()) < 0.999
    assert not objective.is_admissible(draw)


def test_gjr_negative_loading_is_the_draw_that_drives_the_variance_negative() -> None:
    """On a run of negative shocks the refused draw's variance path goes below zero."""
    objective = _objective(1, 1, 1)
    path = objective.variance_path(-np.ones(40), _draw([0.02], [-0.30], [0.50]))
    assert float(path.min()) < 0.0


@pytest.mark.parametrize(
    ("alpha", "gamma"),
    [
        ([0.05], [0.10]),
        ([0.05], [-0.05]),
        ([0.05], [-0.02]),
        ([0.05, 0.03], [-0.04]),
    ],
)
def test_gjr_admits_a_non_negative_loading(alpha: list[float], gamma: list[float]) -> None:
    """A negative ``gamma`` is admissible as long as ``alpha`` covers it lag by lag."""
    objective = _objective(len(alpha), len(gamma), 1)
    assert objective.is_admissible(_draw(alpha, gamma, [0.80]))


def test_gjr_checks_the_loading_lag_by_lag() -> None:
    """A second asymmetry lag with no ``alpha`` beside it must itself be non-negative."""
    objective = _objective(1, 2, 1)
    assert not objective.is_admissible(_draw([0.05], [0.02, -0.01], [0.80]))
    assert objective.is_admissible(_draw([0.05], [0.02, 0.01], [0.80]))


# -- smooth transition: the threshold stays on the data ----------------------


class _STAR(_SmoothTransitionModel[_SmoothTransitionFit]):
    """Concrete smooth-transition autoregression that returns the engine fit record."""

    def fit(self) -> _SmoothTransitionFit:
        """Return the family fit.

        Returns:
            The concentrated least-squares fit record.
        """
        return self._fit_family()


def _logistic_switch(nobs: int, seed: int) -> npt.NDArray[np.float64]:
    """Simulate a logistic smooth-transition AR(1) with unit innovations.

    Args:
        nobs: Observations.
        seed: Generator seed.

    Returns:
        A ``(nobs,)`` series.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(nobs)
    for t in range(1, nobs):
        g = 1.0 / (1.0 + np.exp(-3.0 * y[t - 1]))
        y[t] = (1.0 - g) * (-0.5 + 0.6 * y[t - 1]) + g * (0.5 - 0.4 * y[t - 1])
        y[t] += rng.standard_normal()
    return y


@pytest.mark.parametrize(
    ("transition", "seed"),
    [
        ("logistic", 25),
        ("logistic", 36),
        ("exponential", 10),
        ("exponential", 32),
        ("exponential", 36),
    ],
)
def test_star_threshold_stays_inside_the_sample_range(transition: str, seed: int) -> None:
    """On these samples the search used to leave the data and the coefficients blew up.

    The fitted thresholds were between 9 and 68 in absolute value against a
    transition variable inside ``[-6, 3]``, with regime coefficients of order
    ``1e3`` to ``1e12``.
    """
    y = _logistic_switch(300, seed)
    fit = _STAR(y, order=1, transition=transition).fit()
    z = y[:-1]
    assert float(z.min()) <= fit.threshold <= float(z.max())
    assert float(max(np.abs(fit.lower_params).max(), np.abs(fit.upper_params).max())) < 1e3


@pytest.mark.parametrize("transition", ["logistic", "exponential"])
def test_star_fit_inside_the_range_is_unchanged_by_the_guard(transition: str) -> None:
    """A search that stays on the data never meets the penalty: the optimum is interior."""
    y = _logistic_switch(300, 1)
    model = _STAR(y, order=1, transition=transition)
    fit = model.fit()
    objective = model._build_objective()
    theta = np.array([np.log(fit.gamma), fit.threshold])
    assert objective(theta) == pytest.approx(fit.ssr)
    assert objective(theta) < _PENALTY


def test_star_objective_penalizes_a_threshold_off_the_data() -> None:
    """A threshold beyond either end of the transition variable scores the penalty."""
    objective = _STAR(_logistic_switch(300, 1), order=1, transition="logistic")._build_objective()
    low, high = float(objective.z.min()), float(objective.z.max())
    assert objective(np.array([0.0, low - 1.0])) == _PENALTY
    assert objective(np.array([0.0, high + 1.0])) == _PENALTY
    assert objective(np.array([0.0, 0.5 * (low + high)])) < _PENALTY


def test_star_objective_penalizes_a_regime_with_no_effective_observations() -> None:
    """An exponential transition with a vanishing speed leaves the outer regime empty."""
    objective = _STAR(
        _logistic_switch(300, 1), order=1, transition="exponential"
    )._build_objective()
    assert objective(np.array([np.log(1e-12), 0.0])) == _PENALTY
