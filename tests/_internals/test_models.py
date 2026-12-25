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
r"""Tests for the model engines: counts, admissible starts and argument checks.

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

A conditional-variance model starts its search inside the admissible region
for every lag order, so a fit with more than one lag is a fit and not the
starting values returned at the penalty. Controls that would silently change
what a fit means -- a regime share outside its range, an EM stage of zero
iterations, a thinning interval longer than the run -- are refused by name.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cultivars_engine._core._defaults import _D_MAX
from cultivars_engine._core._types import CointegrationTrend, Trend
from cultivars_engine._internals._fits import (
    _AutoRegressionFit,
    _BoxJenkinsFit,
    _FractionalIntegrationFit,
    _MarkovSwitchingFit,
    _NeuralThresholdFit,
    _ShortMemoryVarianceFit,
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
    _FractionalIntegrationModel,
    _MarkovSwitchingModel,
    _NeuralThresholdModel,
    _ShortMemoryVarianceModel,
    _SmoothTransitionModel,
    _SmoothTransitionVectorAutoRegressionModel,
    _StochasticVolatilityModel,
    _ThresholdModel,
    _ThresholdVectorAutoRegressionModel,
    _VectorAutoRegressionModel,
    _VectorErrorCorrectionModel,
)
from cultivars_engine._internals._parameters import (
    _ConditionalVarianceParameters,
    _FractionalIntegrationParameters,
)
from cultivars_engine._internals._priors import _VolatilityPrior
from cultivars_engine._internals._simulators import (
    _simulate_conditional_variance,
    _simulate_stochastic_volatility,
)
from cultivars_engine.exceptions import SpecificationError
from cultivars_engine.warnings import StabilityWarning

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


class _ARFIMA(_FractionalIntegrationModel[_FractionalIntegrationFit]):
    """Concrete ARFIMA that returns the engine fit record."""

    def fit(self) -> _FractionalIntegrationFit:
        """Return the family fit.

        Returns:
            The maximum-likelihood fit record.
        """
        return self._fit_family()


def _persistent_ar_series(
    nobs: int = 500, phi: float = 0.999, seed: int = 1
) -> npt.NDArray[np.float64]:
    """Simulate an AR(1) series with a root near the unit circle.

    Args:
        nobs: Observations.
        phi: Autoregressive coefficient.
        seed: Generator seed.

    Returns:
        A ``(nobs,)`` series.
    """
    eps = np.random.default_rng(seed).standard_normal(nobs)
    y = np.zeros(nobs)
    for t in range(1, nobs):
        y[t] = phi * y[t - 1] + 0.02 * eps[t]
    return y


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


def test_box_jenkins_warns_when_an_ar_root_exceeds_the_boundary() -> None:
    """An AR(1) fit with a companion root above 0.99 emits ``StabilityWarning``."""
    y = _persistent_ar_series()
    with pytest.warns(StabilityWarning, match=r"root modulus .* exceeds 0\.99"):
        fit = _SARIMAX(y, order=(1, 0, 0), trend="c").fit()
    assert fit.ar_params[0] > 0.99


def test_autoregression_warns_when_an_ar_root_exceeds_the_boundary() -> None:
    """The plain AR family emits the same ``StabilityWarning`` as the ARMA fit."""
    y = _persistent_ar_series()
    with pytest.warns(StabilityWarning, match=r"root modulus .* exceeds 0\.99"):
        fit = _AR(y, order=1, trend="c").fit()
    assert fit.ar_params[0] > 0.99


def test_arfima_warns_when_the_fractional_order_is_at_the_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fitted ``|d|`` at the 0.499 cap emits ``StabilityWarning``."""
    parameters = _FractionalIntegrationParameters(
        mean=0.0,
        d=_D_MAX,
        ar_params=np.zeros(0),
        ma_params=np.zeros(0),
        sigma2=1.0,
    )
    monkeypatch.setattr(
        "cultivars_engine._internals._models._maximize_likelihood",
        lambda _objective: (parameters, -1.0),
    )
    y = np.random.default_rng(0).standard_normal(200)
    with pytest.warns(StabilityWarning, match=r"\|d\|=0\.4990 is within"):
        fit = _ARFIMA(y, order=(0, 0), trend="n").fit()
    assert fit.d == _D_MAX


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
        """Return the family fit.

        Returns:
            The fit record.
        """
        return self._fit_family()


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


# -- conditional variance: admissible starts at every lag order --------------


class _Variance(_ShortMemoryVarianceModel[_ShortMemoryVarianceFit]):
    """Concrete GARCH-family model that returns the engine fit record."""

    def fit(self) -> _ShortMemoryVarianceFit:
        """Return the family fit.

        Returns:
            The maximum-likelihood fit record.
        """
        return self._fit_family()


def _garch_series(nobs: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Simulate a zero-mean GARCH(1, 1) series.

    Args:
        nobs: Observations.
        seed: Generator seed.

    Returns:
        A ``(nobs,)`` series.
    """
    empty = np.array([])
    y, _ = _simulate_conditional_variance(
        nobs,
        vol="GARCH",
        omega=0.05,
        alpha=np.array([0.08]),
        gamma=empty,
        beta=np.array([0.88]),
        const=0.0,
        ar=empty,
        ma=empty,
        rng=np.random.default_rng(seed),
        burn=200,
    )
    return y


@pytest.mark.parametrize(
    ("vol", "p", "o", "q"),
    [
        ("GARCH", 1, 0, 2),
        ("GARCH", 2, 0, 1),
        ("GARCH", 2, 0, 2),
        ("GJR", 1, 1, 2),
        ("GJR", 1, 2, 1),
        ("GJR", 2, 1, 1),
        ("EGARCH", 1, 1, 2),
        ("EGARCH", 1, 1, 3),
    ],
)
def test_variance_model_with_several_lags_fits_at_least_as_well_as_one_lag(
    vol: str, p: int, o: int, q: int
) -> None:
    """A model with extra lags nests the one-lag model, so it cannot fit much worse.

    Before the starting persistence was split across the lags, each of these
    orders started on or beyond a unit persistence and returned the penalty
    value of ``-1e10`` as its log-likelihood.
    """
    y = _garch_series(1500)
    base = _Variance(y, vol=vol, p=1, o=min(o, 1), q=1, mean="zero").fit()
    fit = _Variance(y, vol=vol, p=p, o=o, q=q, mean="zero").fit()
    assert fit.llf > base.llf - 1.0


@pytest.mark.parametrize("vol", ["GARCH", "GJR", "EGARCH"])
def test_variance_model_start_is_admissible_for_every_order(vol: str) -> None:
    """The first criterion value is a likelihood, not the penalty, at every lag order."""
    y = _garch_series(500)
    for p, q in ((1, 1), (1, 2), (2, 1), (3, 3)):
        for o in (1, 2) if vol != "GARCH" else (0,):
            objective = _Variance(y, vol=vol, p=p, o=o, q=q, mean="zero")._build_objective()
            assert objective(objective.starts()[0]) < 1e9, (vol, p, o, q)


def test_garch_warns_when_persistence_is_at_the_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fitted variance persistence at the 0.999 cap emits ``StabilityWarning``."""
    parameters = _ConditionalVarianceParameters(
        mean=np.zeros(0),
        omega=0.05,
        alpha=np.array([0.05]),
        gamma=np.zeros(0),
        beta=np.array([0.949]),
    )
    monkeypatch.setattr(
        "cultivars_engine._internals._models._maximize_likelihood",
        lambda _objective: (parameters, -1.0),
    )
    y = np.random.default_rng(0).standard_normal(200)
    with pytest.warns(StabilityWarning, match=r"GARCH variance persistence 0\.9990 is within"):
        fit = _Variance(y, vol="GARCH", p=1, o=0, q=1, mean="zero").fit()
    assert float(fit.alpha.sum() + fit.beta.sum()) == pytest.approx(0.999)


# -- threshold network: regime share -----------------------------------------


class _TARNN(_NeuralThresholdModel[_NeuralThresholdFit]):
    """Concrete threshold network that returns the engine fit record."""

    def fit(self) -> _NeuralThresholdFit:
        """Return the family fit.

        Returns:
            The fit record.
        """
        return self._fit_family()


@pytest.mark.parametrize("trim", [-0.1, 0.5, 0.6, float("nan")])
def test_tarnn_refuses_a_regime_share_outside_its_range(trim: float) -> None:
    """A share below zero admits every split and one of a half or more admits none."""
    with pytest.raises(SpecificationError, match=r"trim must lie in \[0, 0\.5\)"):
        _TARNN(_two_regime_series(200), order=1, trim=trim)


@pytest.mark.parametrize("trim", [0.0, 0.15, 0.49])
def test_tarnn_accepts_a_regime_share_in_range(trim: float) -> None:
    """The closed lower end is allowed: zero asks only for two observations a side."""
    assert _TARNN(_two_regime_series(200), order=1, trim=trim)._trim == trim


# -- Markov switching: EM controls -------------------------------------------


class _MSAR(_MarkovSwitchingModel[_MarkovSwitchingFit]):
    """Concrete Markov-switching autoregression that returns the engine fit record."""

    def fit(self) -> _MarkovSwitchingFit:
        """Return the family fit.

        Returns:
            The EM fit record.
        """
        return self._fit_family(seed=0)


@pytest.mark.parametrize(
    ("controls", "message"),
    [
        ({"n_init": 0}, r"n_init must be >= 1; got 0\."),
        ({"screen_iter": 0}, r"screen_iter must be >= 1; got 0\."),
        ({"max_iter": 0}, r"max_iter must be >= 1; got 0\."),
        ({"max_iter": 2.5}, r"max_iter must be an integer; got 2\.5\."),
        ({"tol": -1.0}, r"tol must be a positive finite number; got -1\.0\."),
        ({"tol": 0.0}, r"tol must be a positive finite number; got 0\.0\."),
        ({"tol": float("inf")}, r"tol must be a positive finite number; got inf\."),
    ],
)
def test_msar_refuses_em_controls_that_skip_or_never_end_a_stage(
    controls: dict[str, Any], message: str
) -> None:
    """Each control that used to be absorbed silently is refused by name."""
    model = _MSAR(_two_regime_series(200), order=1)
    with pytest.raises(SpecificationError, match=message):
        model._fit_family(seed=0, **controls)


def test_msar_default_controls_still_fit() -> None:
    """The defaults pass the check and the fit converges as before."""
    fit = _MSAR(_two_regime_series(300), order=1).fit()
    assert np.isfinite(fit.llf)


# -- samplers: draw schedule -------------------------------------------------


def test_sv_samplers_refuse_thinning_past_the_post_burn_run() -> None:
    """Both stochastic-volatility samplers route through the shared schedule check."""
    model = _SV(_volatility_series(200), mean="zero")
    with pytest.raises(SpecificationError, match="must not exceed the post-burn run of 20"):
        model._sample_gibbs(n_draws=30, n_burn=10, thin=200, prior=_VolatilityPrior(), seed=0)
    with pytest.raises(SpecificationError, match="must not exceed the post-burn run of 20"):
        model._sample_chain(
            n_particles=50,
            n_draws=30,
            n_burn=10,
            thin=200,
            prior=_VolatilityPrior(),
            filter_method="bootstrap",
            seed=0,
        )


def test_sv_sampler_refuses_a_negative_burn() -> None:
    """A negative burn-in is refused before the sampler allocates its kept arrays."""
    model = _SV(_volatility_series(200), mean="zero")
    with pytest.raises(SpecificationError, match="n_burn must be non-negative; got -5"):
        model._sample_gibbs(n_draws=30, n_burn=-5, thin=1, prior=_VolatilityPrior(), seed=0)
