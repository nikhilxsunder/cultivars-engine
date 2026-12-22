# filepath: /tests/_internals/test_models.py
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
r"""Tests for Box-Jenkins, error-correction, observed-regime and volatility models.

A VECM of rank :math:`r` restricts the :math:`k \times K_c` long-run matrix of
the levels VAR to rank :math:`r`, which removes :math:`(k - r)(K_c - r)` free
parameters. :math:`K_c` counts the rows of ``beta``: the variables plus any
restricted deterministic term. The identity is checked against an
independently fitted VAR rather than against the formula in the estimator.

The observed-regime families report the same accounting as the linear ones:
``n_params`` counts every estimated quantity, the innovation variance and the
transition parameters included, and a delay only when it is searched rather
than stated. Those counts are checked against the linear autoregression that
each regime block is, not against the formula in the estimator.

A stochastic-volatility specification is honoured by every route that accepts
it or refused by name: the particle estimator carries the degrees of freedom
and the leverage correlation, the quasi-likelihood carries the degrees of
freedom only and refuses leverage, and the samplers refuse leverage.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cultivars_engine._core._types import CointegrationTrend, Trend
from cultivars_engine._internals._fits import (
    _AutoRegressionFit,
    _BoxJenkinsFit,
    _SmoothTransitionFit,
    _StochasticVolatilityFit,
    _ThresholdFit,
    _VectorAutoRegressionFit,
    _VectorErrorCorrectionFit,
    _VectorSmoothTransitionFit,
    _VectorThresholdFit,
)
from cultivars_engine._internals._models import (
    _AutoRegressionModel,
    _BoxJenkinsModel,
    _SmoothTransitionModel,
    _SmoothTransitionVectorAutoRegressionModel,
    _StochasticVolatilityModel,
    _ThresholdModel,
    _ThresholdVectorAutoRegressionModel,
    _VectorAutoRegressionModel,
    _VectorErrorCorrectionModel,
)
from cultivars_engine._internals._priors import _VolatilityPrior
from cultivars_engine._internals._simulators import _simulate_stochastic_volatility
from cultivars_engine.exceptions import SpecificationError

_CASES: tuple[CointegrationTrend, ...] = (
    "none",
    "restricted_constant",
    "constant",
    "restricted_trend",
    "trend",
)

# The levels-VAR trend that leaves each case's restricted term unrestricted.
_LEVELS_TREND: dict[CointegrationTrend, Trend] = {
    "none": "n",
    "restricted_constant": "c",
    "constant": "c",
    "restricted_trend": "ct",
    "trend": "ct",
}


class _SARIMAX(_BoxJenkinsModel[_BoxJenkinsFit]):
    """Concrete SARIMAX that returns the engine fit record."""

    def fit(self) -> _BoxJenkinsFit:
        """Return the family fit.

        Returns:
            The maximum-likelihood fit record.
        """
        return self._fit_family()


class _VAR(_VectorAutoRegressionModel[_VectorAutoRegressionFit]):
    """Concrete VAR that returns the engine fit record."""

    def fit(self) -> _VectorAutoRegressionFit:
        """Return the family fit.

        Returns:
            The least-squares fit record.
        """
        return self._fit_family()


class _VECM(_VectorErrorCorrectionModel[_VectorErrorCorrectionFit]):
    """Concrete VECM that returns the engine fit record."""

    def fit(self) -> _VectorErrorCorrectionFit:
        """Return the family fit.

        Returns:
            The Johansen fit record.
        """
        return self._fit_family()


def _random_walks(nobs: int, k: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Simulate independent Gaussian random walks.

    Args:
        nobs: Rows.
        k: Columns.
        seed: Generator seed.

    Returns:
        A ``(nobs, k)`` panel of levels.
    """
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((nobs, k)), axis=0)


def test_box_jenkins_names_malformed_seasonal_order() -> None:
    """Report the seasonal argument when its tuple has the wrong length."""
    with pytest.raises(SpecificationError, match=r"^seasonal_order must have 4 elements"):
        _SARIMAX(
            np.arange(12.0),
            order=(0, 0, 0),
            seasonal_order=(0, 0, 0),
        )


@settings(max_examples=60, deadline=None)
@given(
    k=st.integers(min_value=2, max_value=4),
    order=st.integers(min_value=1, max_value=3),
    case=st.sampled_from(_CASES),
    data=st.data(),
)
def test_vecm_n_params_equals_var_less_rank_restrictions(
    k: int, order: int, case: CointegrationTrend, data: st.DataObject
) -> None:
    """Match the levels VAR less the ``(k - r)(K_c - r)`` rank restrictions."""
    rank = data.draw(st.integers(min_value=0, max_value=k - 1), label="rank")
    y = _random_walks(200, k)
    vecm = _VECM(y, order=order, rank=rank, cointegration_trend=case)
    var = _VAR(y, order=order, trend=_LEVELS_TREND[case])
    k_coint = vecm.k_cointegrating
    expected = var.fit().n_params - (k - rank) * (k_coint - rank)
    assert vecm.fit().n_params == expected


def test_vecm_n_params_counts_beta_in_the_issue_example() -> None:
    """Count 12 for VECM(2, r=1) on two variables, the VAR(2)'s 13 less one."""
    y = _random_walks(200, 2)
    vecm = _VECM(y, order=2, rank=1, cointegration_trend="constant")
    var = _VAR(y, order=2, trend="c")
    assert var.fit().n_params == 13
    assert vecm.fit().n_params == 12


def test_vecmx_n_params_counts_the_exogenous_rows_of_beta() -> None:
    """Count ``r (k_y + k_x - r)`` free entries of beta in the conditional model.

    With ``k_y = 2``, ``k_x = 1``, two levels lags, rank one, a constant and the
    contemporaneous difference, each equation carries a constant, three lagged
    differences, one impact and one loading (12 in all); the normalized beta
    ``(1, b2, b3)`` adds 2 and the covariance 3, for 17.
    """
    y = _random_walks(200, 3)
    vecmx = _VECM(y[:, :2], order=2, rank=1, cointegration_trend="constant", exog=y[:, 2:])
    assert vecmx.fit().n_params == 17


def test_vecmx_n_params_adds_a_restricted_row() -> None:
    """Add ``r`` for a restricted constant on top of the exogenous rows.

    Same system as above with the constant restricted: the short-run constant
    leaves each equation (10 in all), beta gains a fourth row so its free
    entries rise to ``1 * (4 - 1) = 3``, and the covariance adds 3, for 16.
    """
    y = _random_walks(200, 3)
    vecmx = _VECM(
        y[:, :2], order=2, rank=1, cointegration_trend="restricted_constant", exog=y[:, 2:]
    )
    assert vecmx.fit().n_params == 16


# -- observed-regime parameter counts ----------------------------------------


class _AR(_AutoRegressionModel[_AutoRegressionFit]):
    """Concrete AR that returns the engine fit record."""

    def fit(self) -> _AutoRegressionFit:
        """Return the conditional least-squares fit.

        Returns:
            The fit record.
        """
        return self._fit_css()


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


class _TVAR(_ThresholdVectorAutoRegressionModel[_VectorThresholdFit]):
    """Concrete threshold VAR that returns the engine fit record."""

    def fit(self) -> _VectorThresholdFit:
        """Return the regime fit.

        Returns:
            The grid-search fit record.
        """
        return self._fit_regimes()


class _STVAR(_SmoothTransitionVectorAutoRegressionModel[_VectorSmoothTransitionFit]):
    """Concrete smooth-transition VAR that returns the engine fit record."""

    def fit(self) -> _VectorSmoothTransitionFit:
        """Return the regime fit.

        Returns:
            The concentrated maximum-likelihood fit record.
        """
        return self._fit_regimes()


def _two_regime_series(nobs: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Simulate a self-exciting two-regime autoregression split at zero.

    Args:
        nobs: Observations.
        seed: Generator seed.

    Returns:
        A ``(nobs,)`` series whose slope and intercept change with the sign of
        its own first lag.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(nobs)
    for t in range(1, nobs):
        slope, level = (0.6, -0.5) if y[t - 1] <= 0.0 else (-0.4, 0.8)
        y[t] = level + slope * y[t - 1] + 0.5 * rng.standard_normal()
    return y


def _two_regime_panel(nobs: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Simulate a bivariate VAR(1) whose dynamics change with the sign of the first variable.

    Args:
        nobs: Observations.
        seed: Generator seed.

    Returns:
        A ``(nobs, 2)`` panel.
    """
    rng = np.random.default_rng(seed)
    lower = np.array([[0.5, 0.1], [0.0, 0.4]])
    upper = np.array([[-0.3, 0.2], [0.1, 0.6]])
    y = np.zeros((nobs, 2))
    for t in range(1, nobs):
        a = lower if y[t - 1, 0] <= 0.0 else upper
        y[t] = a @ y[t - 1] + 0.5 * rng.standard_normal(2)
    return y


@pytest.mark.parametrize("order", [1, 2, 3])
def test_setar_n_params_is_two_ar_blocks_one_variance_and_the_threshold(order: int) -> None:
    """A stated-delay SETAR spends two AR mean blocks, one variance and the threshold."""
    y = _two_regime_series(400)
    ar = _AR(y, order=order, trend="c").fit()
    mean_block = ar.n_params - 1  # the linear count less its innovation variance
    fit = _SETAR(y, order=order, delay=1).fit()
    assert fit.n_params == 2 * mean_block + 1 + 1


@pytest.mark.parametrize("order", [2, 3])
def test_setar_n_params_counts_a_searched_delay(order: int) -> None:
    """Leaving the delay to the grid search costs one more parameter than stating it."""
    y = _two_regime_series(400)
    stated = _SETAR(y, order=order, delay=1).fit()
    searched = _SETAR(y, order=order).fit()
    assert searched.n_params == stated.n_params + 1


def test_setar_n_params_does_not_count_a_delay_with_one_candidate() -> None:
    """At ``order=1`` the search has a single candidate delay, so nothing is estimated."""
    y = _two_regime_series(400)
    assert _SETAR(y, order=1).fit().n_params == _SETAR(y, order=1, delay=1).fit().n_params


@pytest.mark.parametrize("transition", ["logistic", "exponential"])
@pytest.mark.parametrize("order", [1, 2])
def test_star_n_params_is_two_ar_blocks_one_variance_speed_and_location(
    order: int, transition: str
) -> None:
    """A STAR spends two AR mean blocks, one variance, and the transition pair."""
    y = _two_regime_series(400)
    ar = _AR(y, order=order, trend="c").fit()
    mean_block = ar.n_params - 1
    fit = _STAR(y, order=order, transition=transition).fit()
    assert fit.n_params == 2 * mean_block + 1 + 2


def test_observed_regime_criteria_are_not_biased_against_the_linear_model() -> None:
    """On the same effective sample, SETAR pays for exactly its extra parameters.

    With ``order=1`` and ``delay=1`` both fits condition on one observation,
    so the AIC gap is twice the likelihood gain less two per extra parameter:
    the second mean block (two) and the threshold (one). The innovation
    variance is in both counts and cancels.
    """
    y = _two_regime_series(400)
    ar = _AR(y, order=1, trend="c").fit()
    setar = _SETAR(y, order=1, delay=1).fit()
    assert setar.nobs == ar.nobs
    assert setar.n_params - ar.n_params == 3


def test_tvar_n_params_counts_a_searched_delay() -> None:
    """A TVAR with the delay left to the search spends one parameter more."""
    y = _two_regime_panel(500)
    stated = _TVAR(y, order=2, transition_variable="y1", delay=1, names=["y1", "y2"]).fit()
    searched = _TVAR(y, order=2, transition_variable="y1", names=["y1", "y2"]).fit()
    assert searched.n_params == stated.n_params + 1.0


def test_tvar_n_params_is_two_vars_and_the_threshold() -> None:
    """A stated-delay TVAR is two full VARs, covariances included, plus the threshold."""
    y = _two_regime_panel(500)
    var = _VAR(y, order=2, trend="c").fit()
    fit = _TVAR(y, order=2, transition_variable="y1", delay=1, names=["y1", "y2"]).fit()
    assert fit.n_params == 2.0 * var.n_params + 1.0


def test_stvar_n_params_is_two_mean_blocks_one_covariance_speed_and_location() -> None:
    """An STVAR shares one covariance across regimes and adds the transition pair."""
    y = _two_regime_panel(500)
    k = y.shape[1]
    var = _VAR(y, order=1, trend="c").fit()
    covariance = k * (k + 1) / 2.0
    fit = _STVAR(y, order=1, transition_variable="y1", names=["y1", "y2"]).fit()
    assert fit.n_params == 2.0 * (var.n_params - covariance) + covariance + 2.0


# -- stochastic volatility: tails and leverage -------------------------------


class _SV(_StochasticVolatilityModel[_StochasticVolatilityFit]):
    """Concrete stochastic-volatility model that returns the engine fit record."""

    def fit(self) -> _StochasticVolatilityFit:
        """Return the quasi-likelihood fit.

        Returns:
            The fit record.
        """
        return self._fit_quasi()


def _volatility_series(
    nobs: int, *, rho: float = 0.0, nu: float | None = None, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Simulate a zero-mean log-AR(1) stochastic-volatility series.

    Args:
        nobs: Observations.
        rho: Leverage correlation.
        nu: Degrees of freedom of the observation noise, or ``None`` for Gaussian.
        seed: Generator seed.

    Returns:
        A ``(nobs,)`` series.
    """
    rng = np.random.default_rng(seed)
    y, _ = _simulate_stochastic_volatility(
        nobs, mu=-1.0, phi=0.95, sigma2=0.0625, mean=0.0, rng=rng, nu=nu, rho=rho
    )
    return y


def test_sv_quasi_fit_counts_the_degrees_of_freedom() -> None:
    """A heavy-tailed quasi-likelihood fit estimates ``nu`` and counts it."""
    y = _volatility_series(250, nu=6.0)
    gaussian = _SV(y, mean="zero").fit()
    heavy = _SV(y, mean="zero", dist="t").fit()
    assert gaussian.params.nu is None
    assert heavy.params.nu is not None
    assert heavy.n_params == gaussian.n_params + 1


def test_sv_quasi_fit_refuses_leverage() -> None:
    """The linearization discards the sign of the return, so QML cannot honour leverage."""
    y = _volatility_series(400, rho=-0.7)
    with pytest.raises(SpecificationError, match="cannot estimate leverage"):
        _SV(y, mean="zero", leverage=True).fit()


def test_sv_particle_fit_estimates_and_counts_the_leverage_correlation() -> None:
    """On leveraged data the particle fit finds a negative correlation and pays for it."""
    y = _volatility_series(600, rho=-0.7)
    plain = _SV(y, mean="zero")._fit_particle(n_particles=100, seed=1, filter_method="bootstrap")
    leveraged = _SV(y, mean="zero", leverage=True)._fit_particle(
        n_particles=100, seed=1, filter_method="bootstrap"
    )
    assert plain.params.rho == 0.0
    assert plain.n_params == 3
    assert leveraged.params.rho < -0.3
    assert leveraged.n_params == plain.n_params + 1
    # Common random numbers: the leveraged model nests the plain one at rho = 0,
    # and here the correlation is worth far more than simulation noise.
    assert leveraged.llf > plain.llf + 5.0


def test_sv_particle_fit_estimates_and_counts_the_degrees_of_freedom() -> None:
    """A heavy-tailed particle fit carries ``nu`` rather than fitting the Gaussian model."""
    y = _volatility_series(250, nu=5.0)
    plain = _SV(y, mean="zero")._fit_particle(n_particles=60, seed=1, filter_method="bootstrap")
    heavy = _SV(y, mean="zero", dist="t")._fit_particle(
        n_particles=60, seed=1, filter_method="bootstrap"
    )
    assert heavy.params.nu is not None
    assert 2.0 < heavy.params.nu < 60.0
    assert heavy.n_params == plain.n_params + 1


def test_sv_estimated_mean_is_counted() -> None:
    """An estimated observation mean adds one parameter to the three of the log variance."""
    y = _volatility_series(250)
    assert _SV(y, mean="zero").fit().n_params == 3
    assert _SV(y).fit().n_params == 4


def test_sv_samplers_refuse_leverage() -> None:
    """Neither sampler carries the correlation, so both decline a leveraged model."""
    model = _SV(_volatility_series(400, rho=-0.7), mean="zero", leverage=True)
    with pytest.raises(SpecificationError, match="samplers are not offered with leverage"):
        model._sample_gibbs(n_draws=20, n_burn=10, thin=1, prior=_VolatilityPrior(), seed=0)
    with pytest.raises(SpecificationError, match="samplers are not offered with leverage"):
        model._sample_chain(
            n_particles=50,
            n_draws=20,
            n_burn=10,
            thin=1,
            prior=_VolatilityPrior(),
            filter_method="bootstrap",
            seed=0,
        )
