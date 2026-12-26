# filepath: /src/cultivars_engine/_internals/_models.py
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
r"""Model specifications: validated declarations that own their estimation.

A model here is a declaration -- data, orders, options -- that has
been checked and can be estimated. For a specification :math:`s` with
parameter space :math:`\Psi(s)` and a sample :math:`y`, a likelihood
family computes

.. math::

   \hat\psi = \arg\max_{\psi \in \Psi(s)} \ell(\psi; y),

and returns :math:`\hat\psi` with what was computed on the way: fitted
values, residuals, the likelihood, a parameter count. The families that
are not likelihood fits put a least-squares criterion, a penalized one
or a sampler in the place of :math:`\ell`.

Two commitments shape the module. First, validation happens at
construction. ``__init__`` coerces the data, checks every option
against the vocabulary of :mod:`cultivars_engine._core._types`, and
refuses a sample too short for the declaration, so a model that exists
is one whose declaration is coherent, and a malformed series produces
the same error whichever model was asked for. Second, a family base
owns its estimation and returns a raw record. ``_build_objective``
assembles the optimizer surface from the validated declaration and
``_fit_family`` runs it and packs the output into a record of
:mod:`cultivars_engine._internals._fits`; the public subclass in
``cultivars`` supplies ``fit``, which turns the record into a result.
The numerics are therefore written once, here, and the specification
is never destructured into a foreign call signature.

Layout. The bases, by what they model:

* Roots: :class:`_BaseModel` validates a series and declares the
  abstract ``fit``; :class:`_UnivariateModel` and
  :class:`_MultivariateModel` differ in the shape of the data.
* Univariate mean models: :class:`_AutoRegressionModel`,
  :class:`_BoxJenkinsModel`, :class:`_FractionalIntegrationModel`;
  the learned means under :class:`_MeanFunctionModel`; the regime
  models :class:`_MarkovSwitchingModel`, :class:`_ThresholdModel` and
  :class:`_SmoothTransitionModel`.
* Univariate variance models under
  :class:`_ConditionalVarianceModel`, and the latent-state models
  :class:`_UnobservedComponentsModel`,
  :class:`_StochasticVolatilityModel`, :class:`_TrendVolatilityModel`
  and :class:`_LongMemoryVolatilityModel`.
* Vector models under :class:`_VectorAutoRegressionModel`: the panel,
  exogenous and error-correction forms; the observed-regime forms
  under :class:`_ObservedRegimeVectorModel`; the quantile, sparse,
  Markov-switching and time-varying forms; and the Bayesian forms.
* Models that take something other than one series or one matrix and
  stand outside the root: :class:`_IdentificationModel`, which takes a
  fitted result, and :class:`_DecayNelsonSiegelModel`,
  :class:`_PerturbationModel` and :class:`_FactorVolatilityModel`.

Note:
    Fitted results are not defined here: their bases are in
    :mod:`~cultivars_engine._internals._results` and the behavior they
    share is in :mod:`~cultivars_engine._internals._mixins`. Because
    ``fit`` is abstract on every base, an example that needs an engine
    model subclasses it with a ``fit`` that returns the raw record.

Example:
    An autoregression declared, checked and fitted. The declaration is
    refused before any estimation when it is not coherent:

    >>> import numpy as np
    >>> from cultivars_engine._internals._models import _AutoRegressionModel
    >>> class Model(_AutoRegressionModel[object]):
    ...     def fit(self):
    ...         return self._fit_family()
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     y[t] = 1.0 + 0.6 * y[t - 1] + rng.standard_normal()
    >>> model = Model(y, order=1)
    >>> model.order, model.trend, model.method
    (1, 'c', 'css')
    >>> fit = model.fit()
    >>> type(fit).__name__, fit.nobs, fit.n_params
    ('_AutoRegressionFit', 399, 3)
    >>> bool(abs(fit.ar_params[0] - 0.6) < 0.1), bool(abs(fit.const - 1.0) < 0.3)
    (True, True)
    >>> Model(y, order=1, trend="quadratic")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    cultivars_engine.exceptions.SpecificationError: trend must be one of ...
    >>> Model(y[:2], order=1)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    cultivars_engine.exceptions.DimensionError: series of length 2 is too short ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import ClassVar, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sps
import scipy.stats as sst
from scipy.optimize import linear_sum_assignment, linprog, minimize
from scipy.special import gammaln

from .._core._defaults import (
    _ADAPTIVE_PILOT_RIDGE,
    _ADAPTIVE_WEIGHT_FLOOR,
    _D_MAX,
    _DEFAULT_GRID,
    _DEFAULT_MAX_ITER,
    _DEFAULT_STARTS,
    _DEFAULT_TOL,
    _DEFAULT_TRIM,
    _DEFAULT_TRUNCATION,
    _FACTOR_SV_MIN_OBS,
    _LEVERAGE_START_GRID,
    _LOG_2PI,
    _LOG_CHI2_VAR,
    _NS_MIN_DATES,
    _NS_MIN_MATURITIES,
    _NU_PRIOR_RATE,
    _STUDENT_DF_GRID,
    _STUDENT_DF_START,
    _TINY,
)
from .._core._estimators import (
    _chib_independent_normal_wishart,
    _concentrated_gaussian,
    _deterministic_columns,
    _ergodic_distribution,
    _ewma_mean_square,
    _lag_matrix,
    _local_whittle_d,
    _minnesota_scales,
    _ols,
    _simulate_cointegration_null,
)
from .._core._mappings import (
    _UNRESTRICTED_TREND,
)
from .._core._matrices import (
    _conditional_design,
    _n_deterministic,
)
from .._core._protocols import (
    ClosedSystemResult,
)
from .._core._reparams import (
    _inv_softplus,
    _pack_stationary,
    _sigmoid,
)
from .._core._samplers import (
    _draw_degrees_of_freedom,
    _draw_factors,
    _draw_inverse_gamma,
    _draw_inverse_wishart,
    _draw_loading_rows,
    _draw_scale_mixture,
    _draw_stationary_volatility_path,
    _draw_structural_rows,
    _draw_triangular_volatility_block,
    _draw_volatility_parameters,
    _draw_volatility_path,
    _interweave_volatility_parameters,
    _scalar_ffbs,
)
from .._core._spectra import (
    _fractional_spectrum,
)
from .._core._transforms import (
    _combined_difference,
    _fractional_difference,
)
from .._core._types import (
    CointegrationTrend,
    Mean,
    Method,
    PanelEffects,
    Penalty,
    Transition,
    Trend,
    Vol,
)
from .._core._validators import (
    _validate_aligned,
    _validate_choice,
    _validate_draw_schedule,
    _validate_endog,
    _validate_endog_matrix,
    _validate_exog,
    _validate_exog_matrix,
    _validate_named_order_tuple,
    _validate_open_interval,
    _validate_order,
    _validate_order_tuple,
    _validate_panel,
    _validate_wide_panel,
)
from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._assessments import _StabilityAssessment
from ._chains import _ParticleMarginalChain
from ._emitters import (
    _decay_nelson_siegel_state_space,
    _linear_state_space,
    _pruned_state_space,
    _quasi_volatility_state_space,
    _volatility_state_space,
)
from ._engines import MeanFunctionEngine, NumpyMLPEngine
from ._filters import _hamilton_filter
from ._fits import (
    _AutoRegressionFit,
    _BoxJenkinsFit,
    _DecayNelsonSiegelFit,
    _ExogenousVectorAutoRegressionFit,
    _FactorVolatilityFit,
    _FractionalIntegrationFit,
    _FractionalVarianceFit,
    _LongMemoryVolatilityFit,
    _MarkovSwitchingFit,
    _NeuralAutoRegressionFit,
    _NeuralThresholdFit,
    _ParticleChainFit,
    _PerturbationFit,
    _ShortMemoryVarianceFit,
    _SmoothTransitionFit,
    _StochasticVolatilityFit,
    _StructuralFit,
    _ThresholdFit,
    _TimeVaryingFit,
    _TrendVolatilityFit,
    _VectorAutoRegressionFit,
    _VectorConjugateFit,
    _VectorErrorCorrectionFit,
    _VectorFunctionalFit,
    _VectorGibbsFit,
    _VectorGraphicalFit,
    _VectorHierarchicalFit,
    _VectorMarkovSwitchingFit,
    _VectorQuantileFit,
    _VectorSmoothTransitionFit,
    _VectorSparseFit,
    _VectorStudentFit,
    _VectorThresholdFit,
    _VectorVolatilityFit,
    _VolatilityDrawsFit,
    _VolatilityStructuralFit,
)
from ._inferences import _CoefficientInference
from ._layouts import _ParameterLayout
from ._means import _ARMAMean, _LinearMean, _MeanLayer
from ._moments import _CointegrationMoments, _VectorMoments
from ._objectives import (
    _AutoRegressionObjective,
    _BoxJenkinsObjective,
    _ConditionalVarianceObjective,
    _DecayNelsonSiegelObjective,
    _FractionalIntegrationObjective,
    _FractionalVarianceObjective,
    _NelsonSiegelObjective,
    _Objective,
    _ParticleLikelihoodObjective,
    _PerturbationObjective,
    _QuasiVolatilityObjective,
    _SmoothTransitionObjective,
    _StructuralObjective,
    _VectorSmoothTransitionObjective,
    _WhittleVolatilityObjective,
)
from ._parameters import _StochasticVolatilityParameters
from ._posteriors import (
    _ConjugatePosterior,
)
from ._priors import (
    _AdaptivePrior,
    _NoPrior,
    _Prior,
    _PriorContext,
    _RandomWalkVolatilityPrior,
    _VolatilityPrior,
)
from ._selections import _LagOrderSelection, _MarginalLikelihoodSelection
from ._simulators import _simulate_stochastic_volatility, _simulate_vector_autoregression
from ._smoothers import _kim_smoother
from ._solutions import _PerturbationSolution
from ._solvers import (
    _conjugate_posterior,
    _fista_penalized,
    _maximize_likelihood,
    _posterior_coefficients,
    _solve,
    _solve_perturbation,
)
from ._specifications import _PerturbationModelSpecification
from ._states import _ExpectationMaximizationState, _VectorExpectationMaximizationState
from ._substrates import (
    _LinearGaussianStateSpace,
    _MarkovSwitchingStateSpace,
    _NonlinearStateSpace,
)
from ._tests import _JohansenRankTest

__all__ = [
    "_AutoRegressionModel",
    "_BaseModel",
    "_BayesianVectorAutoRegressionModel",
    "_BoxJenkinsModel",
    "_ConditionalVarianceModel",
    "_DecayNelsonSiegelModel",
    "_ExogenousVectorAutoRegressionModel",
    "_ExogenousVectorErrorCorrectionModel",
    "_FactorVolatilityModel",
    "_FractionalIntegrationModel",
    "_FractionalVarianceModel",
    "_FunctionalCoefficientVectorAutoRegressionModel",
    "_GibbsBayesianVectorAutoRegressionModel",
    "_IdentificationModel",
    "_LongMemoryVolatilityModel",
    "_MarkovSwitchingModel",
    "_MarkovSwitchingVectorAutoRegressionModel",
    "_MeanFunctionModel",
    "_MultivariateModel",
    "_NeuralAutoRegressionModel",
    "_NeuralThresholdModel",
    "_ObservedRegimeVectorModel",
    "_PanelVectorAutoRegressionModel",
    "_PerturbationModel",
    "_QuantileVectorAutoRegressionModel",
    "_ShortMemoryVarianceModel",
    "_SmoothTransitionModel",
    "_SmoothTransitionVectorAutoRegressionModel",
    "_SparseVectorAutoRegressionModel",
    "_StochasticVolatilityModel",
    "_StudentBayesianVectorAutoRegressionModel",
    "_ThresholdModel",
    "_ThresholdVectorAutoRegressionModel",
    "_TimeVaryingVectorAutoRegressionModel",
    "_TrendVolatilityModel",
    "_UnivariateModel",
    "_UnobservedComponentsModel",
    "_VectorAutoRegressionModel",
    "_VectorErrorCorrectionModel",
    "_VolatilityBayesianVectorAutoRegressionModel",
    "_VolatilityIdentificationModel",
]


class _BaseModel[R](ABC):
    """Root of every model specification, fitting to a result of type :math:`R`.

    Owns ``endog`` coercion and validation so that a malformed series produces
    an identical error regardless of which model was constructed.

    Args:
        endog: The observed univariate series (1-D array-like).

    Raises:
        DimensionError: If ``endog`` is not one-dimensional.
        NumericalError: If ``endog`` contains non-finite values.

    See Also:
        * :class:`~cultivars_engine._internals._models._UnivariateModel` -- the
          root of the single-series families.
        * :class:`~cultivars_engine._internals._models._MultivariateModel` --
          the root of the vector families.
        * :func:`~cultivars_engine._core._validators._validate_endog` -- the
          coercion and the two checks.

    Example:
        The series is validated once, by the root, and stored as a float
        array:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _BaseModel
        >>> class Model(_BaseModel[float]):
        ...     def fit(self):
        ...         return float(self.endog.mean())
        >>> Model([1, 2, 3, 6]).fit()
        3.0
        >>> Model([1.0, np.nan])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: endog contains non-finite values.
        >>> Model([1.0, 2.0])._ensure_length(5, "an example")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: series of length 2 is too short for ...
    """

    __slots__ = ("_endog",)

    def __init__(self, endog: npt.ArrayLike) -> None:
        """Validate and store the endogenous series."""
        self._endog = _validate_endog(endog)

    @property
    def endog(self) -> npt.NDArray[np.float64]:
        """The validated endogenous series."""
        return self._endog

    def _ensure_length(self, min_len: int, label: str) -> None:
        """Reject a series too short to identify the specification.

        Args:
            min_len: Minimum admissible number of observations.
            label: Human-readable specification name for the error message.

        Raises:
            DimensionError: If the series is shorter than ``min_len``.
        """
        if self._endog.shape[0] < min_len:
            raise DimensionError(
                f"series of length {self._endog.shape[0]} is too short for {label} "
                f"(need at least {min_len})."
            )

    @abstractmethod
    def fit(self) -> R:
        """Estimate the model and return its result object.

        Returns:
            The result, of the type the subclass is parameterized by.
        """
        ...


class _UnivariateModel[R](_BaseModel[R]):
    """Base for single-series models.

    Adds nothing to :class:`_BaseModel` today; it exists so that
    univariate-only behavior has one place to go, and so that a family
    says by its base which shape of data it takes.

    See Also:
        * :class:`~cultivars_engine._internals._models._MultivariateModel` --
          the counterpart for a matrix of series.

    Example:
        A series passes and a matrix is refused, by the check of the root:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _UnivariateModel
        >>> class Model(_UnivariateModel[int]):
        ...     def fit(self):
        ...         return int(self.endog.shape[0])
        >>> Model(np.zeros(12)).fit()
        12
        >>> Model(np.zeros((12, 2)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: endog must be one-dimensional; ...
    """

    __slots__ = ()


class _AutoRegressionModel[R](_UnivariateModel[R]):
    r"""Specification surface for the autoregressive family.

    The model is

    .. math::

       y_t = c + \delta t + \sum_{i=1}^{p} \phi_i y_{t-i} + \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),

    with the deterministic terms the trend selects. Conditional least
    squares regresses :math:`y_t` on the terms above over the last
    :math:`n - p` observations and divides the residual sum of squares by
    that count. Exact maximum likelihood runs the Kalman filter on the
    companion form from the stationary law, over all :math:`n`
    observations, with the autoregressive block searched inside the
    stationary region.

    Args:
        endog: The endogenous series.
        order: Autoregressive order ``p``.
        trend: Deterministic specification (``"n"``, ``"c"``, ``"ct"``).
        method: ``"css"`` for conditional least squares, ``"exact"`` for exact
            maximum likelihood through the companion state-space form.

    Raises:
        SpecificationError: If the order is negative, the trend or method is
            unrecognized, or exact ML is requested with a linear trend.
        DimensionError: If the series is too short for the specification.

    Note:
        The two estimators report likelihoods of different samples, ``n - p``
        observations against ``n``, so their information criteria are not
        comparable. Exact maximum likelihood with ``order=0`` raises a raw
        :class:`IndexError`; conditional least squares accepts it.

    See Also:
        * :class:`~cultivars.univariate.autoregression.AR` -- the public model.
        * :class:`~cultivars_engine._internals._fits._AutoRegressionFit` -- what
          ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._objectives._AutoRegressionObjective`
          -- the exact-likelihood surface.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The two
        estimators agree closely on a stationary sample and differ in the
        observations they count:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _AutoRegressionModel
        >>> class Model(_AutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(300)
        >>> for t in range(2, 300):
        ...     y[t] = 0.3 + 0.5 * y[t - 1] - 0.2 * y[t - 2] + rng.standard_normal()
        >>> css = Model(y, order=2).fit()
        >>> exact = Model(y, order=2, method="exact").fit()
        >>> css.nobs, exact.nobs, css.n_params
        (298, 300, 4)
        >>> bool(np.abs(css.ar_params - exact.ar_params).max() < 0.02)
        True
        >>> bool(np.allclose(exact.fittedvalues + exact.resid, y))
        True
        >>> Model(y, order=1, trend="ct", method="exact")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: exact ML with trend='ct' is not ...
    """

    __slots__ = ("_method", "_order", "_trend")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        trend: str = "c",
        method: str = "css",
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        self._order = _validate_order(order, "order")
        self._trend = _validate_choice(trend, Trend, "trend")
        self._method = _validate_choice(method, Method, "method")
        if self._method == "exact" and self._trend == "ct":
            raise SpecificationError(
                "exact ML with trend='ct' is not supported in this release; "
                "use method='css' for a linear trend."
            )
        self._ensure_length(self._order + 2, f"AR({self._order})")

    @property
    def order(self) -> int:
        """The autoregressive order."""
        return self._order

    @property
    def trend(self) -> str:
        """The deterministic specification."""
        return self._trend

    @property
    def method(self) -> str:
        """The estimator."""
        return self._method

    def _fit_css(self) -> _AutoRegressionFit:
        """Fit an AR(p) mean model by conditional least squares.

        Conditions on the first ``p`` observations, so the effective sample is
        ``n - p`` and the reported likelihood is the conditional one.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._AutoRegressionFit`.
        """
        y, order, trend = self.endog, self._order, self._trend
        target, regressors, eff = _conditional_design(y, order, trend)
        beta = np.linalg.lstsq(regressors, target, rcond=None)[0]
        fitted = regressors @ beta
        resid = target - fitted
        sigma2 = float(resid @ resid) / eff
        n_det = _n_deterministic(trend)
        const = float(beta[0]) if trend in ("c", "ct") else None
        trend_coeff = float(beta[1]) if trend == "ct" else None
        ar_params = np.asarray(beta[n_det:], dtype=np.float64)
        llf = -0.5 * eff * (_LOG_2PI + np.log(sigma2) + 1.0)
        return _AutoRegressionFit(
            fittedvalues=fitted,
            resid=resid,
            llf=float(llf),
            nobs=eff,
            n_params=order + n_det + 1,
            const=const,
            trend_coeff=trend_coeff,
            ar_params=ar_params,
            sigma2=sigma2,
        )

    def _build_objective(self) -> _AutoRegressionObjective:
        """Assemble the exact-ML surface for an AR(p).

        Warm-starts from the CSS fit. An explosive CSS estimate is discarded in
        favour of a zero start, since it would put the optimizer outside the
        stationary region the reparameterization assumes.

        Returns:
            The configured objective.
        """
        y, order, trend = self.endog, self._order, self._trend
        has_const = trend == "c"
        state_unit = np.zeros(order, dtype=np.float64)
        state_unit[0] = 1.0

        warm = self._fit_css()
        phi0 = warm.ar_params
        if not _StabilityAssessment.assess_stability(phi0).is_stable:
            phi0 = np.zeros(order, dtype=np.float64)
        psi0 = _pack_stationary(phi0)
        log_sigma0 = np.log(warm.sigma2)
        theta0 = (
            np.concatenate([[warm.const or 0.0], psi0, [log_sigma0]])
            if has_const
            else np.concatenate([psi0, [log_sigma0]])
        )
        return _AutoRegressionObjective(
            y=y,
            order=order,
            has_const=has_const,
            state_unit=state_unit,
            identity=np.eye(order, dtype=np.float64),
            theta0=theta0,
        )

    def _fit_exact(self) -> _AutoRegressionFit:
        """Fit an AR(p) mean model by exact maximum likelihood.

        Returns:
            The packed fit, using the full sample.
        """
        y, order, trend = self.endog, self._order, self._trend
        objective = self._build_objective()
        parameters, llf = _maximize_likelihood(objective)
        fitted = objective.state_space(parameters).filter(y).predicted_state[:, 0].copy()
        return _AutoRegressionFit(
            fittedvalues=fitted,
            resid=y - fitted,
            llf=llf,
            nobs=y.shape[0],
            n_params=order + _n_deterministic(trend) + 1,
            const=parameters.const if objective.has_const else None,
            trend_coeff=None,
            ar_params=parameters.ar_params,
            sigma2=parameters.sigma2,
        )

    def _fit_family(self) -> _AutoRegressionFit:
        """Dispatch to the estimator this specification selected.

        Returns:
            The :class:`~cultivars_engine._internals._fits._AutoRegressionFit`
            of ``_fit_css`` or of ``_fit_exact``.

        Raises:
            NumericalError: If the exact search fails at every start.
        """
        return self._fit_css() if self._method == "css" else self._fit_exact()


class _FractionalIntegrationModel[R](_UnivariateModel[R]):
    r"""Specification surface for the fractionally integrated ARMA family.

    The model is

    .. math::

       \phi(L)\, (1 - L)^d\, (y_t - \mu) = \theta(L)\, \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),
       \qquad |d| < 0.499 .

    All parameters are estimated jointly: at each draw the demeaned series
    is fractionally differenced with the truncated filter and the exact
    ARMA likelihood of the result is evaluated. The search starts from the
    local Whittle estimate of :math:`d`, or from zero where that estimate
    cannot be computed.

    Args:
        endog: The series.
        order: Short-memory ``(p, q)``.
        trend: ``"c"`` to estimate a mean, ``"n"`` to omit it.
        truncation: Fractional-filter length; defaults to the sample size.

    Raises:
        SpecificationError: If an order is negative, the trend is unrecognized,
            or ``truncation`` is not positive.
        DimensionError: If the series is too short for the specification.

    Warning:
        ``trend="ct"`` passes validation and is then read as ``"n"``: no trend
        is fitted and the mean is dropped as well, with no message. On a
        series with a non-zero mean the memory parameter absorbs the level.

    See Also:
        * :class:`~cultivars.univariate.fractional_integration.ARFIMA` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._FractionalIntegrationFit`
          -- what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._objectives._FractionalIntegrationObjective`
          -- the surface, and how exact it is.
        * :func:`~cultivars_engine._core._estimators._local_whittle_d` -- the
          starting value.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The memory
        parameter of fractionally integrated noise is recovered, and a declared
        linear trend is silently read as no deterministic term:

        >>> import numpy as np
        >>> from cultivars_engine._core._transforms import _fractional_difference
        >>> from cultivars_engine._internals._models import _FractionalIntegrationModel
        >>> class Model(_FractionalIntegrationModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> noise = np.random.default_rng(0).standard_normal(400)
        >>> y = 2.0 + _fractional_difference(noise, -0.3, truncation=400)
        >>> fit = Model(y, order=(0, 0)).fit()
        >>> bool(abs(fit.d - 0.3) < 0.15), fit.n_params
        (True, 3)
        >>> trends = ("c", "n", "ct")
        >>> surfaces = [Model(y, order=(0, 0), trend=t)._build_objective() for t in trends]
        >>> [surface.estimate_mean for surface in surfaces]
        [True, False, False]
    """

    __slots__ = ("_const", "_p", "_q", "_truncation")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: tuple[int, int],
        trend: str = "c",
        truncation: int | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        self._p, self._q = _validate_order_tuple(order, ("p", "q"))
        self._const = _validate_choice(trend, Trend, "trend") == "c"
        self._truncation = (
            self.endog.shape[0]
            if truncation is None
            else _validate_order(truncation, "truncation", minimum=1)
        )
        self._ensure_length(2 * (self._p + self._q) + 8, f"ARFIMA({self._p}, d, {self._q})")

    @property
    def order(self) -> tuple[int, int]:
        """The short-memory orders ``(p, q)``."""
        return (self._p, self._q)

    @property
    def truncation(self) -> int:
        """The fractional-filter length."""
        return self._truncation

    def _build_objective(self) -> _FractionalIntegrationObjective:
        """Assemble the joint-ML surface for an ARFIMA(p, d, q).

        Warm-starts ``d`` from a local Whittle estimate, falling back to zero if
        that estimator fails; the ARMA block starts at zero, since a
        short-memory warm start fitted before ``d`` is known tends to absorb the
        long memory.

        Returns:
            The configured objective.
        """
        y, p, q = self.endog, self._p, self._q
        estimate_mean, truncation = self._const, self._truncation
        try:
            d0 = float(np.clip(_local_whittle_d(y)[0], -_D_MAX + 1e-3, _D_MAX - 1e-3))
        except (NumericalError, SpecificationError):
            d0 = 0.0
        mu0 = float(y.mean()) if estimate_mean else 0.0
        w0 = _fractional_difference(y - mu0, d0, truncation=truncation)
        log_sigma0 = float(np.log(max(float(np.var(w0)), 1e-8)))

        parts: list[npt.NDArray[np.float64]] = []
        if estimate_mean:
            parts.append(np.array([mu0]))
        parts.extend(
            [
                np.array([float(np.arctanh(d0 / _D_MAX))]),
                np.zeros(p),
                np.zeros(q),
                np.array([log_sigma0]),
            ]
        )
        return _FractionalIntegrationObjective(
            y=y,
            p=p,
            q=q,
            estimate_mean=estimate_mean,
            truncation=truncation,
            theta0=np.concatenate(parts),
        )

    def _fit_family(self) -> _FractionalIntegrationFit:
        """Fit an ARFIMA(p, d, q) by joint maximum likelihood.

        Returns:
            The packed fit, on the fractionally differenced series.
        """
        y, p, q, estimate_mean = self.endog, self._p, self._q, self._const
        objective = self._build_objective()
        parameters, llf = _maximize_likelihood(objective)
        w = objective.differenced(parameters)
        fitted = objective.state_space(parameters).filter(w).predicted_state[:, 0]
        return _FractionalIntegrationFit(
            d=parameters.d,
            mean=parameters.mean if estimate_mean else None,
            ar_params=parameters.ar_params,
            ma_params=parameters.ma_params,
            sigma2=parameters.sigma2,
            resid=w - fitted,
            fittedvalues=fitted,
            llf=llf,
            nobs=y.shape[0],
            n_params=objective.offset + 1 + p + q + 1,
        )


class _BoxJenkinsModel[R](_UnivariateModel[R]):
    r"""Shared specification surface for the ARMA/ARIMA/SARIMA family.

    With :math:`w_t = (1 - L)^d (1 - L^s)^D y_t` the differenced series and
    :math:`x_t` the deterministic and exogenous columns, differenced
    alongside it, the model is a regression with seasonal ARMA errors,

    .. math::

       \phi(L)\, \Phi(L^s)\, (w_t - x_t^\top \beta)
       = \theta(L)\, \Theta(L^s)\, \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),

    estimated by exact maximum likelihood on Harvey's state-space form.

    Args:
        endog: The endogenous series.
        order: Non-seasonal ``(p, d, q)``.
        seasonal_order: Seasonal ``(P, D, Q, s)``; defaults to no seasonal block.
        trend: Deterministic specification.
        exog: Optional exogenous regressors.

    Raises:
        SpecificationError: If an order tuple has the wrong length, any order
            term is invalid, or seasonal terms are requested with a period below 2.
        DimensionError: If the series is too short, or ``exog`` is misshapen.

    Note:
        The fitted values, the residuals and ``nobs`` are those of the
        differenced series, so with ``d = 1`` the record is one observation
        shorter than the data and a constant is a drift. The non-seasonal
        autoregressive block is searched inside the stationary region; the
        moving-average and the seasonal blocks are unconstrained.

    See Also:
        * :class:`~cultivars.univariate.box_jenkins.SARIMAX` -- the public
          model.
        * :class:`~cultivars_engine._internals._fits._BoxJenkinsFit` -- what
          ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._objectives._BoxJenkinsObjective`
          -- the exact-likelihood surface.
        * :func:`~cultivars_engine._core._transforms._combined_difference` --
          the differencing.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. A random walk
        with drift, declared as ARIMA(0, 1, 0) with a constant. The record is on
        the differenced scale, and the constant is the mean step:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _BoxJenkinsModel
        >>> class Model(_BoxJenkinsModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> steps = 0.5 + np.random.default_rng(0).standard_normal(200)
        >>> levels = np.cumsum(steps)
        >>> fit = Model(levels, order=(0, 1, 0)).fit()
        >>> fit.nobs, fit.n_params
        (199, 2)
        >>> bool(np.isclose(fit.beta[0], np.diff(levels).mean(), atol=1e-4))
        True
        >>> bool(np.allclose(fit.fittedvalues + fit.resid, np.diff(levels)))
        True
        >>> Model(levels, order=(0, 0, 0), seasonal_order=(1, 0, 0, 1))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: seasonal period s must be >= 2 when ...
    """

    __slots__ = (
        "_exog",
        "_order",
        "_seasonal",
        "_trend",
    )

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: tuple[int, int, int],
        seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
        trend: str = "c",
        exog: npt.ArrayLike | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        p, d, q = _validate_order_tuple(order, ("p", "d", "q"))
        cap_p, cap_d, cap_q, s = _validate_named_order_tuple(
            seasonal_order, ("P", "D", "Q", "s"), name="seasonal_order"
        )
        if (cap_p or cap_d or cap_q) and s < 2:
            raise SpecificationError(
                f"seasonal period s must be >= 2 when seasonal terms are present; got s={s}."
            )
        self._order = (p, d, q)
        self._seasonal = (cap_p, cap_d, cap_q, s)
        self._trend = _validate_choice(trend, Trend, "trend")
        self._exog = _validate_exog(exog, self.endog.shape[0])
        self._ensure_length(
            p + d + q + s * (cap_p + cap_d + cap_q) + 2,
            f"SARIMA{self._order}{self._seasonal}",
        )

    @property
    def order(self) -> tuple[int, int, int]:
        """The non-seasonal order ``(p, d, q)``."""
        return self._order

    @property
    def seasonal_order(self) -> tuple[int, int, int, int]:
        """The seasonal order ``(P, D, Q, s)``."""
        return self._seasonal

    @property
    def trend(self) -> str:
        """The deterministic specification."""
        return self._trend

    @property
    def exog(self) -> npt.NDArray[np.float64] | None:
        """The validated exogenous regressors, or ``None``."""
        return self._exog

    def _build_objective(self) -> _BoxJenkinsObjective:
        """Assemble the exact-ML surface for a seasonal ARIMA with regressors.

        Starting values come from a regression of the differenced series on the
        deterministic and exogenous block, then a short AR fit to those
        residuals; an explosive AR start is replaced by zeros.

        Returns:
            The configured objective, defined on the differenced series.
        """
        endog, exog = self.endog, self._exog
        order, seasonal_order, trend = self._order, self._seasonal, self._trend
        p, d, q = order
        cap_p, cap_d, cap_q, s = seasonal_order
        w = _combined_difference(endog, d, cap_d, s)
        n_eff = w.shape[0]
        det = _deterministic_columns(trend, n_eff)
        if exog is not None:
            exog_w = _combined_difference(exog, d, cap_d, s) if (d or cap_d) else exog
            design_x = np.column_stack([det, exog_w]) if det.shape[1] else exog_w
        else:
            design_x = det
        k_beta = design_x.shape[1]

        if k_beta:
            beta0 = np.linalg.lstsq(design_x, w, rcond=None)[0]
            resid0 = w - design_x @ beta0
        else:
            beta0 = np.zeros(0)
            resid0 = w - w.mean()
        sigma2_0 = max(float(resid0 @ resid0) / n_eff, 1e-8)

        ar0 = np.zeros(p)
        if p:
            lag_mat = np.column_stack([resid0[p - i - 1 : n_eff - i - 1] for i in range(p)])
            try:
                ar0 = np.asarray(
                    np.linalg.lstsq(lag_mat, resid0[p:], rcond=None)[0], dtype=np.float64
                )
                if not _StabilityAssessment.assess_stability(ar0).is_stable:
                    ar0 = np.zeros(p)
            except np.linalg.LinAlgError:
                ar0 = np.zeros(p)

        theta0 = np.concatenate(
            [
                beta0,
                _pack_stationary(ar0),
                np.zeros(cap_p),
                np.zeros(q),
                np.zeros(cap_q),
                [np.log(sigma2_0)],
            ]
        )
        return _BoxJenkinsObjective(
            w=w,
            design_x=design_x,
            order=order,
            seasonal_order=seasonal_order,
            theta0=theta0,
        )

    def _fit_family(self) -> _BoxJenkinsFit:
        """Fit a seasonal ARIMA with optional regressors by exact ML.

        Returns:
            The packed fit, on the differenced modeling series.
        """
        order, seasonal_order = self._order, self._seasonal
        objective = self._build_objective()
        parameters, llf = _maximize_likelihood(objective)
        intercept = objective.obs_intercept(parameters)
        state_space = objective.state_space(parameters)
        fitted = state_space.filter(objective.w).predicted_state[:, 0] + intercept
        p, _d, q = order
        cap_p, _cap_d, cap_q, _s = seasonal_order
        return _BoxJenkinsFit(
            ar_params=parameters.ar_params,
            ma_params=parameters.ma_params,
            seasonal_ar_params=parameters.seasonal_ar_params,
            seasonal_ma_params=parameters.seasonal_ma_params,
            beta=parameters.beta,
            sigma2=parameters.sigma2,
            resid=objective.w - fitted,
            fittedvalues=fitted,
            llf=llf,
            nobs=objective.w.shape[0],
            n_params=objective.k_beta + p + cap_p + q + cap_q + 1,
        )


class _ConditionalVarianceModel[R](_UnivariateModel[R]):
    r"""Specification surface shared by the conditional-variance group.

    Abstract in intent: it owns only the conditional-mean specification, which
    is the one choice every family in the group makes the same way. Variance
    orders, the family key, and the truncation lag belong to the subclasses
    that actually honour them.

    The mean every family shares is

    .. math::

       y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \sum_{j=1}^{q} \theta_j
       \varepsilon_{t-j} + \varepsilon_t,
       \qquad \varepsilon_t = \sqrt{h_t}\, z_t,

    with the variance :math:`h_t` left to the subclass. Without a
    moving-average part the mean is a regression on lags and its residuals
    are linear in the coefficients; with one, the residuals come from a
    recursion.

    Args:
        endog: The series, typically returns or residuals.
        mean: ``"constant"`` or ``"zero"``.
        ar_lags: Conditional-mean autoregressive order.
        ma_lags: Conditional-mean moving-average order.

    Raises:
        SpecificationError: If ``mean`` is not a recognized choice or an order
            is negative.

    See Also:
        * :class:`~cultivars_engine._internals._models._ShortMemoryVarianceModel`
          -- GARCH, GJR and EGARCH.
        * :class:`~cultivars_engine._internals._models._FractionalVarianceModel`
          -- FIGARCH.
        * :class:`~cultivars_engine._internals._means._LinearMean` -- the layer
          without a moving-average part.
        * :class:`~cultivars_engine._internals._means._ARMAMean` -- the layer
          with one.

    Example:
        The moving-average order decides which layer computes the residuals:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _ConditionalVarianceModel
        >>> class Model(_ConditionalVarianceModel[object]):
        ...     def fit(self): ...
        >>> y = np.random.default_rng(0).standard_normal(50)
        >>> type(Model(y, ar_lags=1)._mean_layer()).__name__
        '_LinearMean'
        >>> model = Model(y, ar_lags=1, ma_lags=1)
        >>> type(model._mean_layer()).__name__, model.mean_order, model.has_constant_mean
        ('_ARMAMean', (1, 1), True)
    """

    __slots__ = ("_ar_lags", "_const", "_ma_lags")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        mean: str = "constant",
        ar_lags: int = 0,
        ma_lags: int = 0,
    ) -> None:
        """Validate the conditional-mean specification and the data."""
        super().__init__(endog)
        self._const = _validate_choice(mean, Mean, "mean") == "constant"
        self._ar_lags = _validate_order(ar_lags, "ar_lags")
        self._ma_lags = _validate_order(ma_lags, "ma_lags")

    @property
    def has_constant_mean(self) -> bool:
        """Whether a mean intercept is estimated."""
        return self._const

    @property
    def ar_lags(self) -> int:
        """The conditional-mean autoregressive order."""
        return self._ar_lags

    @property
    def ma_lags(self) -> int:
        """The conditional-mean moving-average order."""
        return self._ma_lags

    @property
    def mean_order(self) -> tuple[int, int]:
        """The conditional-mean order ``(ar_lags, ma_lags)``."""
        return (self._ar_lags, self._ma_lags)

    def _mean_layer(self) -> _MeanLayer:
        """Build the layer that turns a mean draw into residuals.

        A pure autoregressive mean stays on the regression layer rather than
        being routed through the ARMA recursion with a zero moving-average
        block. The two describe the same model, but the regression estimates
        the lag weights unconstrained while the recursion confines them to the
        stationary region, and switching an existing specification onto a
        constrained parameterization would change its answers for no gain --
        the recursion needs that constraint only because it feeds on its own
        output, which a matrix product does not.

        The layer also fixes the presample, and so ``nobs``: the regression
        layer conditions on the first ``ar_lags`` observations, and the ARMA
        recursion on the first ``max(ar_lags, ma_lags)``. An ``(ar=2, ma=1)``
        mean on 500 observations leaves 498, a ``(0, 2)`` mean 498 as well,
        and a ``(1, 3)`` mean 497. Every front inherits this rule; none
        restates it.

        Returns:
            A :class:`~cultivars_engine._internals._means._LinearMean` when
            ``ma_lags == 0``, else an
            :class:`~cultivars_engine._internals._means._ARMAMean`.
        """
        endog, ar_lags = self.endog, self._ar_lags
        if self._ma_lags:
            return _ARMAMean(endog=endog, p=ar_lags, q=self._ma_lags, include_const=self._const)
        n_full = endog.shape[0]
        target = endog[ar_lags:]
        columns: list[npt.NDArray[np.float64]] = []
        if self._const:
            columns.append(np.ones(target.shape[0]))
        columns.extend(endog[ar_lags - i : n_full - i] for i in range(1, ar_lags + 1))
        design = (
            np.column_stack(columns)
            if columns
            else np.zeros((target.shape[0], 0), dtype=np.float64)
        )
        return _LinearMean(endog_target=target, design=design, include_const=self._const)


class _ShortMemoryVarianceModel[R](_ConditionalVarianceModel[R]):
    r"""Specification surface for the finite-order variance families.

    The three variance recursions, with :math:`I_t = 1` when
    :math:`\varepsilon_t < 0`, are

    .. math::

       \text{GARCH:} \quad h_t &= \omega + \sum_{i=1}^{p} \alpha_i
       \varepsilon_{t-i}^2 + \sum_{j=1}^{q} \beta_j h_{t-j},

       \text{GJR:} \quad h_t &= \omega + \sum_{i=1}^{p} \alpha_i
       \varepsilon_{t-i}^2 + \sum_{k=1}^{o} \gamma_k I_{t-k}
       \varepsilon_{t-k}^2 + \sum_{j=1}^{q} \beta_j h_{t-j},

       \text{EGARCH:} \quad \log h_t &= \omega + \sum_{i=1}^{p} \alpha_i
       \bigl( |z_{t-i}| - \sqrt{2 / \pi} \bigr) + \sum_{k=1}^{o} \gamma_k
       z_{t-k} + \sum_{j=1}^{q} \beta_j \log h_{t-j},

    estimated jointly with the mean by Gaussian maximum likelihood. The
    recursion is started from an exponentially weighted mean of the
    squared residuals at the starting mean.

    Args:
        endog: The series, typically returns or residuals.
        vol: Volatility family: ``"GARCH"``, ``"GJR"``, or ``"EGARCH"``.
        p: Order of the shock-magnitude block.
        o: Order of the asymmetry block.
        q: Order of the persistence block.
        ar_lags: Conditional-mean autoregressive order.
        ma_lags: Conditional-mean moving-average order. A non-zero value routes
            the mean through the ARMA recursion rather than the lag regression.
        mean: ``"constant"`` or ``"zero"``.

    Raises:
        SpecificationError: If an order is negative,
            :class:`~cultivars.univariate.conditional_variance.GARCH` is given
            a non-zero asymmetry order, or
            :class:`~cultivars.univariate.conditional_variance.GJR`/:class:
            `~cultivars.univariate.conditional_variance.EGARCH` is given
            ``o < 1``.
        DimensionError: If the series is too short for the specification.

    See Also:
        * :class:`~cultivars.univariate.conditional_variance.GARCH` -- one of
          the public models; the others differ in ``vol`` and the mean.
        * :class:`~cultivars_engine._internals._fits._ShortMemoryVarianceFit` --
          what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._objectives._ConditionalVarianceObjective`
          -- the surface and its admissible region.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. A GARCH(1, 1) is
        recovered from data it generated:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _ShortMemoryVarianceModel
        >>> class Model(_ShortMemoryVarianceModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> h, r = np.ones(2000), np.zeros(2000)
        >>> for t in range(1, 2000):
        ...     h[t] = 0.1 + 0.1 * r[t - 1] ** 2 + 0.8 * h[t - 1]
        ...     r[t] = np.sqrt(h[t]) * rng.standard_normal()
        >>> model = Model(r, vol="GARCH", p=1, o=0, q=1, mean="zero")
        >>> model.vol, model.order
        ('GARCH', (1, 0, 1))
        >>> fit = model.fit()
        >>> fit.const is None, fit.n_params
        (True, 3)
        >>> bool(abs(fit.alpha[0] - 0.1) < 0.05), bool(abs(fit.beta[0] - 0.8) < 0.1)
        (True, True)
        >>> Model(r, vol="GJR", p=1, o=0, q=1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: GJR requires an asymmetry order o >= 1.
    """

    __slots__ = ("_o", "_p", "_q", "_vol")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        vol: str,
        p: int,
        o: int,
        q: int,
        ar_lags: int = 0,
        ma_lags: int = 0,
        mean: str = "constant",
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog, mean=mean, ar_lags=ar_lags, ma_lags=ma_lags)
        self._vol = _validate_choice(vol, Vol, "vol")
        self._p = _validate_order(p, "p")
        self._o = _validate_order(o, "o")
        self._q = _validate_order(q, "q")
        if self._vol == "GARCH" and self._o != 0:
            raise SpecificationError("GARCH has no asymmetry term; set the asymmetry order o = 0.")
        if self._vol in ("GJR", "EGARCH") and self._o < 1:
            raise SpecificationError(f"{self._vol} requires an asymmetry order o >= 1.")
        self._ensure_length(
            max(self._p, self._o, self._q) + max(self._ar_lags, self._ma_lags) + 2,
            f"{self._vol}({self._p}, {self._o}, {self._q})",
        )

    @property
    def vol(self) -> str:
        """The volatility family."""
        return self._vol

    @property
    def order(self) -> tuple[int, int, int]:
        """The variance order ``(p, o, q)``."""
        return (self._p, self._o, self._q)

    def _build_objective(self) -> _ConditionalVarianceObjective:
        """Assemble the joint mean-and-variance surface.

        Returns:
            The configured objective.
        """
        p, o, q, vol = self._p, self._o, self._q, self._vol
        mean = self._mean_layer()
        mean0 = mean.start()
        resid0 = mean.residuals(mean0)
        var0 = max(float(np.var(resid0)), 1e-8)

        # The starting persistence is a total, split evenly across the lags of
        # each block, so the start is admissible whatever the orders are. Giving
        # every lag the full one-lag value starts any model with more than one
        # lag at or beyond a unit persistence, where the criterion is the
        # penalty and the optimizer never leaves.
        a_init, b_init, g_init = 0.05, 0.90, 0.05
        if vol == "GARCH":
            var_raw0 = np.concatenate(
                [
                    [np.log(var0 * (1 - a_init - b_init))],
                    [_inv_softplus(a_init / max(p, 1))] * p,
                    [_inv_softplus(b_init / max(q, 1))] * q,
                ]
            )
        elif vol == "GJR":
            var_raw0 = np.concatenate(
                [
                    [np.log(var0 * (1 - a_init - b_init - 0.5 * g_init))],
                    [_inv_softplus(a_init / max(p, 1))] * p,
                    [g_init / max(o, 1)] * o,
                    [_inv_softplus(b_init / max(q, 1))] * q,
                ]
            )
        else:
            var_raw0 = np.concatenate(
                [
                    [np.log(var0) * (1 - 0.95)],
                    [0.1] * p,
                    [-0.05] * o,
                    [0.95 / max(q, 1)] * q,
                ]
            )

        return _ConditionalVarianceObjective(
            mean=mean,
            backcast=_ewma_mean_square(resid0),
            vol=vol,
            p=p,
            o=o,
            q=q,
            theta0=np.concatenate([mean0, var_raw0]),
        )

    def _fit_family(self) -> _ShortMemoryVarianceFit:
        """Fit a GARCH, GJR, or EGARCH model by Gaussian maximum likelihood.

        Mean and variance parameters are estimated jointly rather than in two
        steps, so the reported likelihood is the true joint one.

        Returns:
            The packed fit.
        """
        vol = self._vol
        p, o, q = self._p, self._o, self._q
        objective = self._build_objective()
        parameters, llf = _maximize_likelihood(objective)
        fitted = objective.fitted(parameters)
        resid = objective.residuals(parameters)
        coefficients = objective.mean.unpack(parameters.mean)
        return _ShortMemoryVarianceFit(
            const=coefficients.const,
            omega=parameters.omega,
            vol=vol,
            ar_params=coefficients.ar,
            ma_params=coefficients.ma,
            alpha=parameters.alpha,
            gamma=parameters.gamma,
            beta=parameters.beta,
            conditional_variance=objective.variance_path(resid, parameters),
            resid=resid,
            fittedvalues=fitted,
            llf=llf,
            nobs=objective.target.shape[0],
            n_params=objective.k_mean + 1 + p + o + q,
        )


class _FractionalVarianceModel[R](_ConditionalVarianceModel[R]):
    r"""Specification surface for the fractionally integrated variance family.

    The variance order is fixed at ``(1, d, 1)``, so the only structural choice
    beyond the mean is how far the infinite-order representation is truncated.

    The variance is

    .. math::

       h_t = \omega + \Bigl[ 1 - \beta L - (1 - \phi L)(1 - L)^d \Bigr]
       \varepsilon_t^2 + \beta h_{t-1},

    evaluated in its ARCH(:math:`\infty`) form with the weights cut at
    ``truncation`` lags.

    Args:
        endog: The series, typically returns or residuals.
        mean: ``"constant"`` or ``"zero"``.
        ar_lags: Conditional-mean autoregressive order.
        ma_lags: Conditional-mean moving-average order. A non-zero value routes
            the mean through the ARMA recursion rather than the lag regression.
        truncation: Infinite-order truncation lag.

    Raises:
        SpecificationError: If ``truncation`` is not positive.
        DimensionError: If the series is too short for the specification.

    Warning:
        The record's ``n_params`` is the width of the mean block plus three,
        and the variance block has four parameters (:math:`\omega`,
        :math:`\phi`, :math:`d`, :math:`\beta`). Every information criterion
        of a FIGARCH fit is therefore that of a model with one parameter
        fewer.

    See Also:
        * :class:`~cultivars.univariate.conditional_variance.FIGARCH` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._FractionalVarianceFit` --
          what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._objectives._FractionalVarianceObjective`
          -- the surface.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The surface has
        five coordinates under a constant mean, and the record counts four:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _FractionalVarianceModel
        >>> class Model(_FractionalVarianceModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> returns = np.random.default_rng(0).standard_normal(300)
        >>> model = Model(returns, truncation=50)
        >>> model._build_objective().theta0.shape
        (5,)
        >>> fit = model.fit()
        >>> fit.n_params, bool(0.0 < fit.d < 1.0)
        (4, True)
    """

    __slots__ = ("_truncation",)

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        mean: str = "constant",
        ar_lags: int = 0,
        ma_lags: int = 0,
        truncation: int = _DEFAULT_TRUNCATION,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog, mean=mean, ar_lags=ar_lags, ma_lags=ma_lags)
        self._truncation = _validate_order(truncation, "truncation", minimum=1)
        self._ensure_length(
            int(self._const) + max(self._ar_lags, self._ma_lags) + 4, "FIGARCH(1, d, 1)"
        )

    @property
    def truncation(self) -> int:
        """The infinite-order truncation lag."""
        return self._truncation

    def _build_objective(self) -> _FractionalVarianceObjective:
        """Assemble the surface for a fractionally integrated variance.

        Returns:
            The configured objective.
        """
        truncation = self._truncation
        mean = self._mean_layer()
        mean0 = mean.start()
        resid0 = mean.residuals(mean0)
        var0 = max(float(np.var(resid0)), 1e-8)
        return _FractionalVarianceObjective(
            mean=mean,
            backcast=_ewma_mean_square(resid0),
            truncation=truncation,
            theta0=np.concatenate([mean0, [np.log(var0 * 0.4), -1.0, -0.2, 0.4]]),
        )

    def _fit_family(self) -> _FractionalVarianceFit:
        """Fit a FIGARCH(1, d, 1) model by Gaussian maximum likelihood.

        Returns:
            The packed fit.
        """
        objective = self._build_objective()
        parameters, llf = _maximize_likelihood(objective)
        fitted = objective.fitted(parameters)
        resid = objective.residuals(parameters)
        coefficients = objective.mean.unpack(parameters.mean)
        return _FractionalVarianceFit(
            const=coefficients.const,
            ar_params=coefficients.ar,
            ma_params=coefficients.ma,
            omega=parameters.omega,
            phi=parameters.phi,
            d=parameters.d,
            beta=parameters.beta,
            conditional_variance=objective.variance_path(resid, parameters),
            resid=resid,
            fittedvalues=fitted,
            llf=llf,
            nobs=objective.target.shape[0],
            n_params=objective.k_mean + 3,
        )


class _MeanFunctionModel[R](_UnivariateModel[R]):
    r"""Specification surface for neural mean-function models.

    The model is :math:`y_t = m(y_{t-1}, \ldots, y_{t-p}) + \varepsilon_t`
    with :math:`m` whatever the engine fits. The engine is checked against
    its protocol at construction, so an object without a ``fit`` method is
    refused before any training.

    Args:
        endog: The series.
        order: Autoregressive order.
        engine: Training backend; defaults to
            :class:`~cultivars_engine._internals._engines.NumpyMLPEngine`.

    Raises:
        SpecificationError: If ``engine`` does not satisfy
            :class:`~cultivars_engine._internals._engines.MeanFunctionEngine`,
            or the order is invalid.

    See Also:
        * :class:`~cultivars_engine._internals._models._NeuralAutoRegressionModel`
          -- one learner for the whole sample.
        * :class:`~cultivars_engine._internals._models._NeuralThresholdModel` --
          one learner per regime.
        * :class:`~cultivars_engine._internals._engines.NumpyMLPEngine` -- the
          default engine.

    Example:
        The base stores the order and the engine and checks both; the default
        engine is the package's own:

        >>> import numpy as np
        >>> from cultivars_engine._internals._engines import NumpyMLPEngine
        >>> from cultivars_engine._internals._models import _MeanFunctionModel
        >>> class Model(_MeanFunctionModel[object]):
        ...     def fit(self): ...
        >>> y = np.random.default_rng(0).standard_normal(60)
        >>> model = Model(y, order=2)
        >>> model.order, isinstance(model.engine, NumpyMLPEngine)
        (2, True)
        >>> Model(y, order=2, engine=object())  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: engine must implement fit(features, ...
    """

    __slots__ = (
        "_engine",
        "_order",
    )

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        engine: MeanFunctionEngine | None = None,
    ) -> None:
        """Validate the specification, the engine, and the data."""
        super().__init__(endog)
        self._order = _validate_order(order, "order", minimum=1)
        self._engine: MeanFunctionEngine = engine if engine is not None else NumpyMLPEngine()
        if not isinstance(self._engine, MeanFunctionEngine):
            raise SpecificationError(
                "engine must implement fit(features, target) -> MeanPredictor."
            )
        self._ensure_length(self._order + 3, f"AR-NN({self._order})")

    @property
    def order(self) -> int:
        """The autoregressive order."""
        return self._order

    @property
    def engine(self) -> MeanFunctionEngine:
        """The training backend."""
        return self._engine


class _NeuralAutoRegressionModel[R](_MeanFunctionModel[R]):
    """Estimation engine of the neural autoregression.

    Regresses the series on its own ``order`` lags through a plug-in
    learner: the engine fits a conditional-mean map on the lag matrix, and
    the innovation variance is concentrated out of the Gaussian likelihood.
    The specification and its validation live on
    :class:`_MeanFunctionModel`; this class adds the fit.

    Note:
        What the engine returns is not checked against the predictor
        protocol. ``n_params`` is the predictor's own count plus one for the
        variance, whatever the predictor reports.

    See Also:
        * :class:`~cultivars.univariate.mean_function.ARNN` -- the public model.
        * :class:`~cultivars_engine._internals._fits._NeuralAutoRegressionFit`
          -- what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._predictors.MeanPredictor` --
          what the engine must return.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Any object with
        the engine's one method can be plugged in. With a least-squares line as
        the learner, the fit is a first-order autoregression:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> @dataclass(frozen=True)
        ... class Line:
        ...     coefficients: np.ndarray
        ...     n_parameters: int
        ...
        ...     def predict(self, features):
        ...         return self.coefficients[0] + features @ self.coefficients[1:]
        >>> class LeastSquares:
        ...     def fit(self, features, target):
        ...         design = np.column_stack([np.ones(len(target)), features])
        ...         solution = np.linalg.lstsq(design, target, rcond=None)[0]
        ...         return Line(solution, design.shape[1])
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(200)
        >>> for t in range(1, 200):
        ...     y[t] = 0.5 * y[t - 1] + rng.standard_normal()

        >>> from cultivars_engine._internals._models import _NeuralAutoRegressionModel
        >>> class Model(_NeuralAutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> fit = Model(y, order=1, engine=LeastSquares()).fit()
        >>> fit.nobs, fit.n_params
        (199, 3)
        >>> bool(abs(fit.predictor.coefficients[1] - 0.5) < 0.15)
        True
        >>> bool(np.isclose(fit.sigma2, fit.resid @ fit.resid / 199))
        True
        >>> Model(y, order=1, engine=object())  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: engine must implement fit(features, ...
    """

    __slots__ = ()

    def _fit_family(self) -> _NeuralAutoRegressionFit:
        """Fit a neural autoregression of the given order.

        The likelihood is Gaussian with the variance concentrated out, so
        ``n_params`` counts the learner's parameters plus that variance.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._NeuralAutoRegressionFit`.
        """
        y, order, engine = self.endog, self._order, self._engine
        target = y[order:]
        features = _lag_matrix(y, order)
        predictor = engine.fit(features, target)
        fitted = predictor.predict(features)
        resid = target - fitted
        sigma2, llf = _concentrated_gaussian(float(resid @ resid), target.shape[0])
        return _NeuralAutoRegressionFit(
            predictor=predictor,
            sigma2=sigma2,
            resid=resid,
            fittedvalues=fitted,
            llf=float(llf),
            nobs=target.shape[0],
            n_params=predictor.n_parameters + 1,
        )


class _NeuralThresholdModel[R](_MeanFunctionModel[R]):
    r"""Specification surface for two-regime neural threshold autoregressions.

    The model is

    .. math::

       y_t = \begin{cases}
       m_L(y_{t-1}, \ldots, y_{t-p}) + \varepsilon_t, & z_{t-d} \le r, \\
       m_U(y_{t-1}, \ldots, y_{t-p}) + \varepsilon_t, & z_{t-d} > r,
       \end{cases}

    with one learner per regime and a common innovation variance.

    Args:
        endog: The series.
        order: Autoregressive order per regime.
        engine: Training backend, used once per regime.
        threshold_variable: External threshold variable, or ``None``.
        delay: Threshold delay.
        threshold: Fixed threshold, or ``None`` for the median.
        trim: Minimum regime share of the effective sample, in ``[0, 0.5)``.

    Raises:
        SpecificationError: If ``delay`` is not a positive integer or ``trim``
            is outside ``[0, 0.5)``.

    Note:
        The threshold is not searched. It is the stated value, or the median
        of the delayed threshold variable, and the fit is refused when it
        leaves either regime fewer than ``max(2, trim * nobs)`` observations.
        ``n_params`` counts the threshold in both cases.

    See Also:
        * :class:`~cultivars.univariate.mean_function.TARNN` -- the public
          model.
        * :class:`~cultivars_engine._internals._fits._NeuralThresholdFit` --
          what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._models._ThresholdModel` -- the
          linear counterpart, which does search.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. With a least-
        squares line per regime and the default threshold:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> @dataclass(frozen=True)
        ... class Line:
        ...     coefficients: np.ndarray
        ...     n_parameters: int
        ...
        ...     def predict(self, features):
        ...         return self.coefficients[0] + features @ self.coefficients[1:]
        >>> class LeastSquares:
        ...     def fit(self, features, target):
        ...         design = np.column_stack([np.ones(len(target)), features])
        ...         solution = np.linalg.lstsq(design, target, rcond=None)[0]
        ...         return Line(solution, design.shape[1])
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(200)
        >>> for t in range(1, 200):
        ...     y[t] = 0.5 * y[t - 1] + rng.standard_normal()

        >>> from cultivars_engine._internals._models import _NeuralThresholdModel
        >>> class Model(_NeuralThresholdModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> model = Model(y, order=1, engine=LeastSquares())
        >>> model.delay, model.self_exciting
        (1, True)
        >>> fit = model.fit()
        >>> bool(np.isclose(fit.threshold, np.median(y[:-1]))), fit.n_params
        (True, 6)
        >>> Model(y, order=1, engine=LeastSquares(), threshold=99.0).fit()  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: threshold 99.0 leaves a regime with too few ...
    """

    __slots__ = (
        "_delay",
        "_threshold",
        "_threshold_variable",
        "_trim",
    )

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        engine: MeanFunctionEngine | None = None,
        threshold_variable: npt.ArrayLike | None = None,
        delay: int = 1,
        threshold: float | None = None,
        trim: float = 0.15,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog, order=order, engine=engine)
        self._delay = _validate_order(delay, "delay", minimum=1)
        self._threshold = None if threshold is None else float(threshold)
        self._trim = float(trim)
        if not 0.0 <= self._trim < 0.5:
            raise SpecificationError(
                f"trim must lie in [0, 0.5): it is the smallest share of the effective "
                f"sample either regime may hold; got {trim!r}."
            )
        self._threshold_variable = (
            None
            if threshold_variable is None
            else _validate_aligned(threshold_variable, self.endog.shape[0], "threshold_variable")
        )
        self._ensure_length(2 * (self._order + 3) + self._delay, f"TAR-NN({self._order})")

    @property
    def delay(self) -> int:
        """The threshold delay."""
        return self._delay

    @property
    def self_exciting(self) -> bool:
        """Whether the threshold variable is a lag of the series itself."""
        return self._threshold_variable is None

    def _fit_family(self) -> _NeuralThresholdFit:
        """Fit a two-regime neural threshold autoregression.

        The threshold defaults to the median of the transition variable rather
        than being searched: with a nonlinear learner per regime, a grid search
        would retrain the network at every candidate split.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._NeuralThresholdFit`.

        Raises:
            NumericalError: If the split leaves a regime with too few observations.
        """
        y, order, engine = self.endog, self._order, self._engine
        threshold_variable, delay = self._threshold_variable, self._delay
        threshold, trim = self._threshold, self._trim
        n = y.shape[0]
        start = max(order, delay)
        target = y[start:]
        n_eff = target.shape[0]
        features = _lag_matrix(y, order, start=start)
        base = threshold_variable if threshold_variable is not None else y
        z = base[start - delay : n - delay]
        r = float(np.median(z)) if threshold is None else float(threshold)
        lower = z <= r
        n_lo = int(lower.sum())
        n_hi = n_eff - n_lo
        if min(n_lo, n_hi) < max(2, int(trim * n_eff)):
            raise NumericalError(
                f"threshold {r} leaves a regime with too few observations "
                f"({n_lo} lower, {n_hi} upper)."
            )
        lower_predictor = engine.fit(features[lower], target[lower])
        upper_predictor = engine.fit(features[~lower], target[~lower])
        fitted = np.empty(n_eff, dtype=np.float64)
        fitted[lower] = lower_predictor.predict(features[lower])
        fitted[~lower] = upper_predictor.predict(features[~lower])
        resid = target - fitted
        ssr = float(resid @ resid)
        sigma2, llf = _concentrated_gaussian(ssr, n_eff)
        return _NeuralThresholdFit(
            delay=delay,
            threshold=r,
            lower_predictor=lower_predictor,
            upper_predictor=upper_predictor,
            threshold_variable=threshold_variable,
            self_exciting=threshold_variable is None,
            sigma2=sigma2,
            ssr=ssr,
            n_lower=n_lo,
            n_upper=n_hi,
            resid=resid,
            fittedvalues=fitted,
            llf=float(llf),
            nobs=n_eff,
            n_params=lower_predictor.n_parameters + upper_predictor.n_parameters + 2,
        )


class _MarkovSwitchingModel[R](_UnivariateModel[R]):
    """Specification surface for Markov-switching autoregressions.

    Args:
        endog: The series.
        order: Autoregressive order ``p``.
        n_regimes: Number of regimes :math:`K`.
        switching_mean: Whether the intercept switches.
        switching_variance: Whether the innovation variance switches.
        switching_ar: Whether the AR coefficients switch.

    Raises:
        SpecificationError: If no component switches, so no regime is
            identified, or an order is invalid.
        DimensionError: If the series is too short for :math:`K` regimes.

    Note:
        Estimation is by expectation-maximization from several starts. Each of
        ``n_init`` starts is run for ``screen_iter`` iterations, the best is
        run on to convergence, and the regimes are then ordered by their
        intercepts. Fitted values weight the regime means by the smoothed
        probabilities. Variances are floored at a small multiple of the
        sample variance, so a constant series is fitted without complaint.

    See Also:
        * :class:`~cultivars.univariate.regime_switching.MarkovSwitchingAR` --
          the public model.
        * :class:`~cultivars_engine._internals._fits._MarkovSwitchingFit` --
          what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._substrates._MarkovSwitchingStateSpace`
          -- the filter and smoother of each E-step.
        * :class:`~cultivars_engine._internals._states._ExpectationMaximizationState`
          -- the state one run ends in.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. A mean that
        switches between 0 and 3:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _MarkovSwitchingModel
        >>> class Model(_MarkovSwitchingModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_family(**controls)
        >>> rng = np.random.default_rng(0)
        >>> regime = np.zeros(300, dtype=int)
        >>> for t in range(1, 300):
        ...     stay = 0.95 if regime[t - 1] == 0 else 0.9
        ...     regime[t] = regime[t - 1] if rng.uniform() < stay else 1 - regime[t - 1]
        >>> y = 3.0 * regime + 0.5 * rng.standard_normal(300)
        >>> fit = Model(y, order=0, switching_variance=False).fit(seed=0, n_init=2)
        >>> bool(np.abs(fit.intercepts - [0.0, 3.0]).max() < 0.2)
        True
        >>> fit.transition.sum(axis=1).round(12).tolist(), fit.n_params
        ([1.0, 1.0], 5)
        >>> bool((fit.smoothed_prob.argmax(axis=1) == regime).mean() > 0.97)
        True
        >>> Model(y, order=0, switching_mean=False, switching_variance=False)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: at least one of switching_mean, ...
    """

    __slots__ = (
        "_k",
        "_order",
        "_sw_ar",
        "_sw_mean",
        "_sw_var",
    )

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        n_regimes: int = 2,
        switching_mean: bool = True,
        switching_variance: bool = True,
        switching_ar: bool = False,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        self._order = _validate_order(order, "order")
        self._k = _validate_order(n_regimes, "n_regimes", minimum=2)
        self._sw_mean = bool(switching_mean)
        self._sw_var = bool(switching_variance)
        self._sw_ar = bool(switching_ar)
        if not (self._sw_mean or self._sw_var or self._sw_ar):
            raise SpecificationError(
                "at least one of switching_mean, switching_variance, switching_ar "
                "must be True; otherwise no regime is identified."
            )
        self._ensure_length(self._k * (self._order + 2), f"MSAR({self._order}, K={self._k})")

    @property
    def order(self) -> int:
        """The autoregressive order."""
        return self._order

    @property
    def n_regimes(self) -> int:
        """The number of regimes."""
        return self._k

    @property
    def switching_mean(self) -> bool:
        """Whether the intercept switches with the regime."""
        return self._sw_mean

    @property
    def switching_ar(self) -> bool:
        """Whether the autoregressive coefficients switch with the regime."""
        return self._sw_ar

    @property
    def switching_variance(self) -> bool:
        """Whether the innovation variance switches with the regime."""
        return self._sw_var

    @staticmethod
    def update_transition(
        smoothed: npt.NDArray[np.float64],
        joint: npt.NDArray[np.float64],
        floor: float,
    ) -> npt.NDArray[np.float64]:
        r"""M-step transition update from expected transition counts.

        Probabilities are floored before renormalizing, so a regime that becomes
        momentarily unvisited can still be re-entered instead of being absorbed.

        Args:
            smoothed: Smoothed regime probabilities.
            joint: Smoothed joint probabilities :math:`\Pr(S_t = i, S_{t+1} = j \mid y)`.
            floor: Minimum admissible probability.

        Returns:
            The updated row-stochastic transition matrix.
        """
        k = smoothed.shape[1]
        if joint.shape[0] == 0:
            return np.full((k, k), 1.0 / k)
        numer = joint.sum(axis=0)
        denom = smoothed[:-1].sum(axis=0)
        p = numer / np.clip(denom[:, None], floor, None)
        p = np.clip(p, floor, None)
        return p / p.sum(axis=1, keepdims=True)

    @staticmethod
    def update_coefficients(
        target: npt.NDArray[np.float64],
        lags: npt.NDArray[np.float64],
        smoothed: npt.NDArray[np.float64],
        sigma2: npt.NDArray[np.float64],
        layout: _ParameterLayout,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """M-step coefficient update by responsibility-weighted GLS.

        All regimes are solved in one stacked system so that non-switching blocks
        are estimated jointly across regimes rather than per regime.

        Args:
            target: The effective sample.
            lags: Lagged levels.
            smoothed: Smoothed regime probabilities.
            sigma2: Current per-regime variances.
            layout: Column bookkeeping.

        Returns:
            A tuple ``(intercepts, ar_params)`` of shapes ``(K,)`` and ``(K, p)``.
        """
        n_eff = target.shape[0]
        k, p = layout.n_regimes, layout.order
        d = layout.width
        a = np.zeros((d, d), dtype=np.float64)
        b = np.zeros(d, dtype=np.float64)
        for j in range(k):
            design = np.zeros((n_eff, d), dtype=np.float64)
            design[:, layout.intercept_col(j)] = 1.0
            if p:
                design[:, layout.ar_slice(j)] = lags
            weight = smoothed[:, j] / sigma2[j]
            a += design.T @ (design * weight[:, None])
            b += design.T @ (weight * target)
        beta, *_ = np.linalg.lstsq(a, b, rcond=None)

        intercepts = np.empty(k, dtype=np.float64)
        ar_params = np.zeros((k, p), dtype=np.float64)
        for j in range(k):
            intercepts[j] = beta[layout.intercept_col(j)]
            if p:
                ar_params[j] = beta[layout.ar_slice(j)]
        return intercepts, ar_params

    @staticmethod
    def update_variance(
        target: npt.NDArray[np.float64],
        means: npt.NDArray[np.float64],
        smoothed: npt.NDArray[np.float64],
        switching_variance: bool,
        floor: float,
    ) -> npt.NDArray[np.float64]:
        """M-step variance update, per regime or pooled.

        Args:
            target: The effective sample.
            means: Per-regime conditional means.
            smoothed: Smoothed regime probabilities.
            switching_variance: Whether the variance switches across regimes.
            floor: Minimum admissible variance.

        Returns:
            Per-regime variances of shape ``(K,)``.
        """
        k = smoothed.shape[1]
        sq = (target[:, None] - means) ** 2
        if switching_variance:
            sigma2 = (smoothed * sq).sum(axis=0) / np.clip(smoothed.sum(axis=0), 1e-12, None)
        else:
            sigma2 = np.full(k, float((smoothed * sq).sum() / target.shape[0]))
        return np.clip(sigma2, floor, None)

    @staticmethod
    def _validate_em_controls(max_iter: int, tol: float, n_init: int, screen_iter: int) -> None:
        """Check the controls of the multi-start EM protocol.

        Args:
            max_iter: Maximum EM iterations for the refined winning start.
            tol: Convergence tolerance on the log-likelihood increment.
            n_init: Number of starts to screen.
            screen_iter: Iterations used to score each screening start.

        Raises:
            SpecificationError: If an iteration count or the number of starts
                is not an integer of at least one, or the tolerance is not a
                positive finite number. A zero count does not skip its stage:
                it scores every start at its initialization, or returns the
                screening pass labelled as the refined fit.
        """
        _validate_order(max_iter, "max_iter", minimum=1)
        _validate_order(n_init, "n_init", minimum=1)
        _validate_order(screen_iter, "screen_iter", minimum=1)
        if isinstance(tol, bool) or not isinstance(tol, (int, float, np.integer, np.floating)):
            raise SpecificationError(f"tol must be a positive finite number; got {tol!r}.")
        if not (np.isfinite(tol) and tol > 0.0):
            raise SpecificationError(f"tol must be a positive finite number; got {tol!r}.")

    @staticmethod
    def initial_transition(
        k: int, rng: np.random.Generator, diagonal: float
    ) -> npt.NDArray[np.float64]:
        """Randomized persistent transition matrix for a restart.

        Args:
            k: Number of regimes.
            rng: Random generator.
            diagonal: Target self-transition probability.

        Returns:
            A row-stochastic ``(K, K)`` matrix.
        """
        off = (1.0 - diagonal) / (k - 1)
        p = np.full((k, k), off) + (diagonal - off) * np.eye(k)
        p = p * rng.uniform(0.9, 1.1, size=(k, k))
        return p / p.sum(axis=1, keepdims=True)

    def _effective_sample(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The target and lag block the EM recursions run on.

        Returns:
            A tuple ``(target, lags)``, where ``target`` drops the first
            ``order`` observations and ``lags`` is the aligned lag matrix.
        """
        return self.endog[self._order :], _lag_matrix(self.endog, self._order)

    def _parameter_layout(self) -> _ParameterLayout:
        """Column bookkeeping for the stacked coefficient system."""
        return _ParameterLayout(self._k, self._order, self._sw_mean, self._sw_ar)

    def _numerical_floors(self) -> tuple[float, float]:
        """Lower bounds on the variance and on any transition probability.

        The variance floor is scaled by the sample variance so that it means the
        same thing regardless of the units the series is measured in; the
        probability floor keeps a momentarily unvisited regime re-enterable
        instead of absorbing.

        Returns:
            A tuple ``(var_floor, prob_floor)``.
        """
        return 1e-8 * float(np.var(self.endog)) + 1e-12, 1e-8

    def _run_em(
        self,
        transition0: npt.NDArray[np.float64],
        intercepts0: npt.NDArray[np.float64],
        ar0: npt.NDArray[np.float64],
        sigma20: npt.NDArray[np.float64],
        *,
        max_iter: int,
        tol: float,
    ) -> _ExpectationMaximizationState:
        """Run EM to convergence or ``max_iter`` from one set of starting values.

        The E-step assembles the current draw into a
        :class:`~cultivars_engine._internals._substrates._MarkovSwitchingStateSpace`
        and asks it to filter and smooth; the M-step updates the transition
        matrix, the coefficients, and the variances in that order, and the
        conditional means are recomputed between the coefficient and variance
        updates so the variance sees the new means.

        The state space is rebuilt each iteration rather than mutated, because
        it is frozen and validating -- so the E-step can only ever run on a
        system whose transition matrix is row-stochastic and whose variances
        are positive, which is exactly the invariant an EM loop can lose. It is
        handed the precomputed target and lag block through
        :meth:`._MarkovSwitchingStateSpace.density_matrix` rather than the raw
        series, so the trim is paid once for the whole run.

        Args:
            transition0: Starting transition matrix.
            intercepts0: Starting per-regime intercepts.
            ar0: Starting per-regime AR coefficients.
            sigma20: Starting per-regime variances.
            max_iter: Iteration cap.
            tol: Convergence tolerance on the log-likelihood increment.

        Returns:
            The :class:`~cultivars_engine._internals._states._ExpectationMaximizationState` reached.

        Raises:
            NumericalError: If the log-likelihood becomes non-finite.
        """
        target, lags = self._effective_sample()
        layout = self._parameter_layout()
        var_floor, prob_floor = self._numerical_floors()

        transition = transition0.copy()
        intercepts = intercepts0.copy()
        ar_params = ar0.copy()
        sigma2 = sigma20.copy()
        prev_llf = -np.inf
        filtered = predicted = smoothed = np.empty((0, layout.n_regimes))
        n_iter = 0
        converged = False

        for n_iter in range(1, max_iter + 1):
            space = _MarkovSwitchingStateSpace(transition, intercepts, ar_params, sigma2)
            filt = space.filter_densities(space.density_matrix(target, lags))
            smooth = space.smooth_densities(filt)
            filtered = filt.filtered_prob
            predicted = filt.predicted_prob
            smoothed = smooth.smoothed_prob
            llf = filt.loglikelihood
            if not np.isfinite(llf):
                raise NumericalError("MS-AR log-likelihood became non-finite during EM.")
            if llf - prev_llf < tol and n_iter > 1:
                converged = True
                prev_llf = llf
                break
            prev_llf = llf
            transition = self.update_transition(smoothed, smooth.smoothed_joint_prob, prob_floor)
            intercepts, ar_params = self.update_coefficients(target, lags, smoothed, sigma2, layout)
            means = _MarkovSwitchingStateSpace(
                transition, intercepts, ar_params, sigma2
            ).conditional_means(lags)
            sigma2 = self.update_variance(target, means, smoothed, self._sw_var, var_floor)

        return _ExpectationMaximizationState(
            transition=transition,
            intercepts=intercepts,
            ar_params=ar_params,
            sigma2=sigma2,
            filtered_prob=filtered,
            predicted_prob=predicted,
            smoothed_prob=smoothed,
            llf=float(prev_llf),
            n_iter=n_iter,
            converged=converged,
        )

    def _fit_family(
        self,
        *,
        max_iter: int = _DEFAULT_MAX_ITER,
        tol: float = _DEFAULT_TOL,
        n_init: int = _DEFAULT_STARTS,
        screen_iter: int = 15,
        seed: int | np.random.Generator | None = None,
    ) -> _MarkovSwitchingFit:
        """Estimate by EM with multi-start screening.

        Args:
            max_iter: Maximum EM iterations for the refined winning start.
            tol: Convergence tolerance on the log-likelihood increment.
            n_init: Number of random starts to screen.
            screen_iter: Iterations used to score each screening start.
            seed: Seed or generator for the random starts.

        Returns:
            The packed
            :class:`~cultivars_engine._internals._fits._MarkovSwitchingFit`,
            regimes ordered by intercept.

        Raises:
            SpecificationError: If ``max_iter``, ``n_init`` or ``screen_iter``
                is not an integer of at least one, or ``tol`` is not a
                positive finite number.
            NumericalError: If every start fails to produce a finite likelihood.
        """
        self._validate_em_controls(max_iter, tol, n_init, screen_iter)
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        y = self.endog
        order, k = self._order, self._k
        layout = self._parameter_layout()
        target, lags = self._effective_sample()
        var_floor, _prob_floor = self._numerical_floors()
        total_var = float(np.var(y))

        def cluster_sigma2(
            intercepts: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """Regime variances from assigning each observation to its nearest intercept.

            A regime with fewer than two observations takes the overall
            variance, and the variances are pooled when they do not switch.
            """
            assign = np.argmin(np.abs(target[:, None] - intercepts[None, :]), axis=1)
            sig = np.empty(k, dtype=np.float64)
            for j in range(k):
                group = target[assign == j]
                sig[j] = float(np.var(group)) if group.size > 1 else total_var
            if not self._sw_var:
                sig[:] = sig.mean()
            return np.clip(sig, var_floor, None)

        def make_start(
            index: int,
        ) -> tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]:
            """Starting values for EM start ``index``: fixed for the first, random after it.

            Start zero places the intercepts at evenly spaced quantiles with a
            ``0.9`` diagonal in the transition matrix. Later starts draw the
            intercepts from the sample and the diagonal from ``U(0.8, 0.95)``.
            """
            if index == 0:
                intercepts = np.quantile(y, np.linspace(0.5 / k, 1.0 - 0.5 / k, k))
                diagonal = 0.9
            else:
                intercepts = np.sort(rng.choice(target, size=k, replace=False))
                diagonal = float(rng.uniform(0.8, 0.95))
            return (
                self.initial_transition(k, rng, diagonal),
                intercepts,
                np.zeros((k, order), dtype=np.float64),
                cluster_sigma2(intercepts),
            )

        best: _ExpectationMaximizationState | None = None
        for index in range(n_init):
            transition0, intercepts0, ar_start, sigma20 = make_start(index)
            try:
                fit = self._run_em(
                    transition0,
                    intercepts0,
                    ar_start,
                    sigma20,
                    max_iter=screen_iter,
                    tol=tol,
                )
            except NumericalError:
                continue
            if best is None or fit.llf > best.llf:
                best = fit
        if best is None:
            raise NumericalError("MS-AR estimation failed for every start.")

        refined = self._run_em(
            best.transition,
            best.intercepts,
            best.ar_params,
            best.sigma2,
            max_iter=max_iter,
            tol=tol,
        )
        fit = refined if refined.llf >= best.llf else best

        perm = np.argsort(fit.intercepts)
        transition = fit.transition[np.ix_(perm, perm)]
        intercepts = fit.intercepts[perm]
        ar_params = fit.ar_params[perm]
        variances = fit.sigma2[perm]
        smoothed = fit.smoothed_prob[:, perm]
        space = _MarkovSwitchingStateSpace(transition, intercepts, ar_params, variances)
        fitted = (smoothed * space.conditional_means(lags)).sum(axis=1)
        return _MarkovSwitchingFit(
            transition=transition,
            intercepts=intercepts,
            ar_params=ar_params,
            variances=variances,
            filtered_prob=fit.filtered_prob[:, perm],
            predicted_prob=fit.predicted_prob[:, perm],
            smoothed_prob=smoothed,
            ergodic_prob=_ergodic_distribution(transition),
            expected_durations=1.0 / np.clip(1.0 - np.diag(transition), 1e-12, None),
            resid=target - fitted,
            fittedvalues=fitted,
            llf=fit.llf,
            nobs=target.shape[0],
            n_params=k * (k - 1) + layout.n_intercept + layout.n_ar + (k if self._sw_var else 1),
            n_iter=fit.n_iter,
            converged=fit.converged,
        )


class _ThresholdModel[R](_UnivariateModel[R]):
    r"""Shared specification surface for SETAR/TAR grid-search models.

    The model is

    .. math::

       y_t = \begin{cases}
       c_L + \sum_{i=1}^{p} \phi_{L,i}\, y_{t-i} + \varepsilon_t,
       & z_{t-d} \le r, \\
       c_U + \sum_{i=1}^{p} \phi_{U,i}\, y_{t-i} + \varepsilon_t,
       & z_{t-d} > r,
       \end{cases}

    with a common innovation variance. The threshold :math:`r` and, when it
    is not stated, the delay :math:`d` are chosen by grid search: for each
    delay the candidates are ``n_grid`` quantiles of the threshold variable
    between ``trim`` and ``1 - trim``, each regime is fitted by least
    squares, and the split with the smallest total sum of squares is kept.

    Args:
        endog: The series.
        order: AR order per regime.
        delay: Threshold delay; ``None`` searches ``1..order``.
        trim: Fraction trimmed from each tail of the grid.
        n_grid: Number of candidate thresholds per delay.
        threshold_variable: External threshold variable; ``None`` is self-exciting.

    Raises:
        SpecificationError: If an order, ``trim`` or ``n_grid`` is invalid, or
            the threshold variable is constant.
        DimensionError: If the series is too short, or ``threshold_variable``
            is not aligned with it.

    Note:
        A split is admissible when each regime has at least ``order + 2``
        observations. ``n_params`` counts both coefficient blocks, the
        variance and the threshold, and the delay when it was searched.

    See Also:
        * :class:`~cultivars.univariate.threshold.SETAR` -- the self-exciting
          public model.
        * :class:`~cultivars.univariate.threshold.TAR` -- the public model with
          an external threshold variable.
        * :class:`~cultivars_engine._internals._fits._ThresholdFit` -- what
          ``_fit_family`` returns.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Two regimes split
        at 0.3:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _ThresholdModel
        >>> class Model(_ThresholdModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(600)
        >>> for t in range(1, 600):
        ...     low = y[t - 1] <= 0.3
        ...     y[t] = (0.5 + 0.6 * y[t - 1] if low else -0.5 + 0.2 * y[t - 1])
        ...     y[t] += 0.5 * rng.standard_normal()
        >>> model = Model(y, order=1)
        >>> model.delay, model.self_exciting
        (1, True)
        >>> fit = model.fit()
        >>> bool(abs(fit.threshold - 0.3) < 0.15), fit.n_lower + fit.n_upper == fit.nobs
        (True, True)
        >>> fit.n_params, Model(y, order=2).fit().n_params
        (6, 9)
        >>> Model(np.ones(50), order=1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the series is constant, so it cannot ...
    """

    __slots__ = ("_delays", "_n_grid", "_order", "_threshold_variable", "_trim")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        delay: int | None = None,
        trim: float = _DEFAULT_TRIM,
        n_grid: int = _DEFAULT_GRID,
        threshold_variable: npt.ArrayLike | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        self._order = _validate_order(order, "order", minimum=1)
        self._trim = _validate_open_interval(trim, "trim", low=0.0, high=0.5)
        self._n_grid = _validate_order(n_grid, "n_grid", minimum=1)
        self._delays = (
            [_validate_order(delay, "delay", minimum=1)]
            if delay is not None
            else list(range(1, self._order + 1))
        )
        self._threshold_variable = (
            None
            if threshold_variable is None
            else _validate_aligned(threshold_variable, self.endog.shape[0], "threshold_variable")
        )
        self._refuse_constant(
            self.endog if self._threshold_variable is None else self._threshold_variable,
            "the series" if self._threshold_variable is None else "threshold_variable",
        )
        self._ensure_length(
            2 * (self._order + 2) + max(self._delays), f"threshold AR({self._order})"
        )

    @staticmethod
    def _refuse_constant(values: npt.NDArray[np.float64], label: str) -> None:
        """Refuse a threshold variable that never moves.

        A constant has one quantile, so the threshold grid collapses to a
        point with every observation on one side of it, and no split of the
        sample exists to estimate.

        Args:
            values: The threshold variable, or the series whose lag is one.
            label: How the variable is named in the message.

        Raises:
            SpecificationError: If the values are all equal.
        """
        if float(np.ptp(values)) == 0.0:
            raise SpecificationError(
                f"{label} is constant, so it cannot split the sample into regimes; "
                "a threshold variable must take at least two distinct values."
            )

    @property
    def order(self) -> int:
        """AR order per regime."""
        return self._order

    @property
    def delay(self) -> int | None:
        """The fixed delay, or ``None`` when the delay is searched."""
        return self._delays[0] if len(self._delays) == 1 else None

    @property
    def self_exciting(self) -> bool:
        """Whether the threshold variable is a lag of the series itself."""
        return self._threshold_variable is None

    def _fit_family(self) -> _ThresholdFit:
        """Fit a two-regime threshold autoregression by grid search.

        Searches every ``(delay, threshold)`` pair on a trimmed quantile grid and
        keeps the pair minimizing total SSR. Splits that leave either regime with
        fewer than ``order + 2`` observations are skipped, since those coefficients
        would not be identified.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._ThresholdFit`.

        Raises:
            NumericalError: If no admissible split exists.
        """
        y, order, delays = self.endog, self._order, self._delays
        trim, n_grid = self._trim, self._n_grid
        threshold_var = self._threshold_variable
        n = y.shape[0]
        start = max(order, max(delays))
        target = y[start:]
        n_eff = target.shape[0]
        design = np.column_stack(
            [_deterministic_columns("c", y.shape[0] - start), _lag_matrix(y, order, start=start)]
        )
        base = threshold_var if threshold_var is not None else y
        min_regime = order + 2

        best_ssr = np.inf
        best: (
            tuple[int, float, npt.NDArray[np.float64], npt.NDArray[np.float64], int, int] | None
        ) = None
        for d in delays:
            z = base[start - d : n - d]
            grid = np.quantile(z, np.linspace(trim, 1.0 - trim, n_grid))
            for r in np.unique(grid):
                lower = z <= r
                n_lo = int(lower.sum())
                n_hi = n_eff - n_lo
                if n_lo < min_regime or n_hi < min_regime:
                    continue
                b_lo, ssr_lo = _ols(design[lower], target[lower])
                b_hi, ssr_hi = _ols(design[~lower], target[~lower])
                ssr = ssr_lo + ssr_hi
                if ssr < best_ssr:
                    best_ssr = ssr
                    best = (d, float(r), b_lo, b_hi, n_lo, n_hi)

        if best is None:
            raise NumericalError(
                "threshold grid search found no admissible split; relax trim or shorten order."
            )
        d_star, r_star, b_lo, b_hi, n_lo, n_hi = best
        z = base[start - d_star : n - d_star]
        lower = z <= r_star
        fitted = np.where(lower, design @ b_lo, design @ b_hi)
        resid = target - fitted
        sigma2 = best_ssr / n_eff
        llf = -0.5 * n_eff * (_LOG_2PI + np.log(sigma2) + 1.0)
        return _ThresholdFit(
            delay=d_star,
            threshold=r_star,
            lower_params=b_lo,
            upper_params=b_hi,
            sigma2=sigma2,
            ssr=float(best_ssr),
            n_lower=n_lo,
            n_upper=n_hi,
            resid=resid,
            fittedvalues=fitted,
            llf=float(llf),
            nobs=n_eff,
            # Both regime blocks, the threshold, the innovation variance, and
            # the delay when it is searched rather than stated.
            n_params=2 * (order + 1) + 2 + int(len(delays) > 1),
        )


class _SmoothTransitionModel[R](_UnivariateModel[R]):
    r"""Shared specification surface for LSTAR/ESTAR smooth-transition models.

    The model replaces the indicator of the threshold autoregression by a
    weight :math:`G_t \in [0, 1]` of the delayed series,

    .. math::

       y_t = (1 - G_t)\, x_t^\top \beta_L + G_t\, x_t^\top \beta_U
       + \varepsilon_t,
       \qquad x_t = (1, y_{t-1}, \ldots, y_{t-p})^\top,

    with :math:`G_t` logistic or exponential in :math:`(y_{t-d} - c) / s`
    and :math:`s` the standard deviation of the transition variable. The
    speed and the location are searched and the coefficients concentrated
    out by least squares.

    Args:
        endog: The series.
        order: AR order per regime.
        transition: ``"logistic"`` or ``"exponential"``.
        delay: Transition-variable delay.

    Raises:
        SpecificationError: If an order is invalid, ``transition`` is not a
            recognized choice, or the series is constant.
        DimensionError: If the series is too short for the specification.

    Note:
        The search starts from eight points: four speeds at the best abrupt
        split of a 50-point grid and at the median. On data with no second
        regime the speed typically runs to a very large value, which is an
        abrupt split and not evidence of one.

    See Also:
        * :class:`~cultivars.univariate.smooth_transition.LSTAR` -- the logistic
          public model.
        * :class:`~cultivars.univariate.smooth_transition.ESTAR` -- the
          exponential one.
        * :class:`~cultivars_engine._internals._fits._SmoothTransitionFit` --
          what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._objectives._SmoothTransitionObjective`
          -- the surface and its two refusals.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. On data with an
        abrupt split the location is recovered and the speed is large:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _SmoothTransitionModel
        >>> class Model(_SmoothTransitionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(400)
        >>> for t in range(1, 400):
        ...     low = y[t - 1] <= 0.3
        ...     y[t] = (0.5 + 0.6 * y[t - 1] if low else -0.5 + 0.2 * y[t - 1])
        ...     y[t] += 0.5 * rng.standard_normal()
        >>> model = Model(y, order=1, transition="logistic")
        >>> len(model._build_objective().seeds), model.transition, model.delay
        (8, 'logistic', 1)
        >>> fit = model.fit()
        >>> bool(abs(fit.threshold - 0.3) < 0.2), fit.n_params
        (True, 7)
        >>> bool(np.isclose(fit.sigma2, fit.resid @ fit.resid / fit.nobs))
        True
    """

    __slots__ = ("_delay", "_order", "_transition")

    def __init__(
        self, endog: npt.ArrayLike, *, order: int, transition: str, delay: int = 1
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        self._order = _validate_order(order, "order", minimum=1)
        self._delay = _validate_order(delay, "delay", minimum=1)
        self._transition = _validate_choice(transition, Transition, "transition")
        if float(np.ptp(self.endog)) == 0.0:
            raise SpecificationError(
                "the series is constant, so its lag cannot serve as a transition variable; "
                "the transition weight is undefined at zero spread."
            )
        self._ensure_length(2 * (self._order + 2) + self._delay, f"STAR({self._order})")

    @property
    def order(self) -> int:
        """AR order per regime."""
        return self._order

    @property
    def delay(self) -> int:
        """The transition-variable delay."""
        return self._delay

    @property
    def transition(self) -> str:
        """The transition function family."""
        return self._transition

    def _build_objective(self) -> _SmoothTransitionObjective:
        """Assemble the concentrated least-squares surface.

        The threshold seed comes from the best hard split over a grid of
        interior quantiles, which is a cheap approximation to the smooth
        problem and lands the multi-start near the right basin.

        Returns:
            The configured objective.

        Raises:
            NumericalError: If the transition variable has zero variance.
        """
        y, order = self.endog, self._order
        delay, transition = self._delay, self._transition
        n = y.shape[0]
        start = max(order, delay)
        target = y[start:]
        n_eff = target.shape[0]
        design = np.column_stack(
            [_deterministic_columns("c", n_eff), _lag_matrix(y, order, start=start)]
        )
        z = y[start - delay : n - delay]
        scale = float(np.std(z))
        if scale == 0.0:
            raise NumericalError("transition variable has zero variance.")

        c_seed = float(np.median(z))
        best_hard = np.inf
        for candidate in np.quantile(z, np.linspace(0.15, 0.85, 50)):
            lower = z <= candidate
            n_lo = int(lower.sum())
            if n_lo < order + 2 or n_eff - n_lo < order + 2:
                continue
            ssr_hard = (
                _ols(design[lower], target[lower])[1] + _ols(design[~lower], target[~lower])[1]
            )
            if ssr_hard < best_hard:
                best_hard, c_seed = ssr_hard, float(candidate)

        seeds = tuple(
            np.array([np.log(gamma0), c0])
            for c0 in (c_seed, float(np.median(z)))
            for gamma0 in (2.0, 5.0, 10.0, 25.0)
        )
        return _SmoothTransitionObjective(
            target=target,
            design=design,
            z=z,
            scale=scale,
            transition=transition,
            seeds=seeds,
        )

    def _fit_family(self) -> _SmoothTransitionFit:
        """Fit a smooth-transition autoregression by concentrated least squares.

        Returns:
            The packed fit.

        Raises:
            NumericalError: If the transition variable has zero variance.
        """
        order, delay = self._order, self._delay
        objective = self._build_objective()
        parameters, ssr = _solve(objective)
        _ssr, beta, resid = objective.least_squares(parameters)
        n_eff = objective.target.shape[0]
        sigma2 = ssr / n_eff
        return _SmoothTransitionFit(
            delay=delay,
            threshold=parameters.threshold,
            gamma=parameters.gamma,
            lower_params=beta[: order + 1],
            upper_params=beta[order + 1 :],
            sigma2=sigma2,
            ssr=ssr,
            resid=resid,
            fittedvalues=objective.target - resid,
            llf=float(-0.5 * n_eff * (_LOG_2PI + np.log(sigma2) + 1.0)),
            nobs=n_eff,
            # Both regime blocks, the speed, the location, and the innovation
            # variance. The delay is always stated for this family.
            n_params=2 * (order + 1) + 3,
        )


class _MultivariateModel[R](_BaseModel[R]):
    """Base for models over a panel of series observed on a common index.

    Differs from :class:`_UnivariateModel` only in what ``endog`` is allowed
    to be, which is enough to need its own root: the constructor of
    :class:`_BaseModel` validates a one-dimensional series, and every vector
    model needs a ``(nobs, k)`` matrix instead. Everything else the base
    offers -- the stored series, the length guard, the abstract ``fit`` --
    carries over untouched, because the time axis is axis zero in both
    cases.

    Args:
        endog: The observed panel, shape ``(nobs, k)``. A 1-D input is promoted
            to a single column, so a one-variable VAR is reachable without a
            reshape.

    Raises:
        DimensionError: If ``endog`` is not two-dimensional after promotion, or
            has no more observations than variables.
        NumericalError: If ``endog`` contains non-finite values.

    See Also:
        * :class:`~cultivars_engine._internals._models._VectorAutoRegressionModel`
          -- the family every vector model here descends from.
        * :func:`~cultivars_engine._core._validators._validate_endog_matrix` --
          the coercion and the checks.

    Example:
        A single series is promoted to one column, and a panel wider than it
        is long is refused:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _MultivariateModel
        >>> class Model(_MultivariateModel[int]):
        ...     def fit(self):
        ...         return self.k_endog
        >>> Model(np.zeros((10, 3))).fit(), Model(np.zeros(10)).fit()
        (3, 1)
        >>> Model(np.zeros((3, 3)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: ...
    """

    __slots__ = ()

    def __init__(self, endog: npt.ArrayLike) -> None:
        """Validate and store the endogenous panel."""
        self._endog = _validate_endog_matrix(endog)

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables."""
        return int(self._endog.shape[1])


class _VectorAutoRegressionModel[R](_MultivariateModel[R]):
    r"""The specification space of a reduced-form vector autoregression.

    The model is

    .. math::

       y_t = D_t\, \delta + \sum_{i=1}^{p} A_i\, y_{t-i} + u_t,
       \qquad u_t \sim \mathcal{N}(0, \Sigma_u),

    with :math:`D_t` the deterministic terms the trend selects. Every
    equation has the same regressors, so multivariate least squares is the
    Gaussian maximum-likelihood estimator, and the likelihood concentrates
    to

    .. math::

       \ell = -\tfrac{T k}{2} (\log 2\pi + 1)
       - \tfrac{T}{2} \log \bigl| \hat\Sigma_{\mathrm{ML}} \bigr|,
       \qquad \hat\Sigma_{\mathrm{ML}} = \hat U^\top \hat U / T .

    Under a prior the coefficients are the posterior mean instead and the
    parameter count is the posterior's effective count, which is no longer
    an integer.

    The class is also the base of every other vector family. A subclass
    changes the design through four hooks -- ``_design``, ``_burn_for``,
    ``_rows_lost`` and ``_n_deterministic_columns`` -- and inherits the
    moments, the slicing of the lag blocks and the order selection.

    Note:
        The record's ``n_params`` counts the mean coefficients and the
        :math:`k (k + 1) / 2` free elements of the covariance. ``sigma_u``
        divides by the residual degrees of freedom, ``sigma_ml`` by the
        sample size. A sample that cannot identify the mean coefficients
        is refused at construction unless a prior is stated.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.VAR`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._VectorAutoRegressionFit` --
          what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._moments._VectorMoments` -- the
          least-squares quantities both estimators share.
        * :func:`~cultivars_engine._internals._solvers._posterior_coefficients`
          -- the estimator under a prior.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Least squares
        recovers the lag matrix; a prior shrinks it and spends fewer parameters:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((300, 2))
        >>> for t in range(1, 300):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)
        >>> from cultivars_engine._internals._models import _VectorAutoRegressionModel
        >>> class Model(_VectorAutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> model = Model(y, order=1)
        >>> model.names, model.n_regressors, model.is_shrunk
        (('y1', 'y2'), 3, False)
        >>> fit = model.fit()
        >>> bool(np.abs(fit.coefficients[0] - lag).max() < 0.15), fit.nobs, fit.n_params
        (True, 299, 9.0)
        >>> int(np.argmin(model.lag_order_selection(4).bic))
        1
        >>> from cultivars_engine._internals._priors import _Prior
        >>> class Ridge(_Prior):
        ...     def coefficient_mean(self, context):
        ...         return np.zeros((context.width, context.k_endog))
        ...
        ...     def coefficient_variance(self, context):
        ...         return np.full((context.width, context.k_endog), 0.25)
        ...
        ...     def _label(self):
        ...         return "ridge"
        >>> shrunk = Model(y, order=1, prior=Ridge()).fit()
        >>> shrunk.prior_label, bool(shrunk.n_params < 9.0)
        ('ridge', True)
        >>> Model(y[:5], order=2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: a sample of 5 rows is too short for ...
    """

    __slots__ = ("_endog", "_names", "_order", "_prior", "_trend")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
        prior: _Prior | None = None,
    ) -> None:
        """Validate the sample and the specification.

        Args:
            endog: The ``(nobs, k)`` panel, time down the rows.
            order: Autoregressive order.
            trend: Deterministic terms: none, constant, or constant and trend.
            names: One label per variable. Defaults to ``y1 ... yk``.
            prior: Shrinkage toward a stated belief about the coefficients.
                ``None`` is unrestricted least squares. A prior belongs here
                rather than on ``fit`` because it changes which specifications
                are *admissible*: a proper prior makes a system estimable that
                has more regressors than observations, so the length guard
                below has to know about it.

        Raises:
            SpecificationError: If the order, trend, or names are malformed.
            DimensionError: If the sample cannot support the specification.
        """
        self._endog = _validate_endog_matrix(endog)
        k = self._endog.shape[1]
        if int(order) != order or order < 0:
            raise SpecificationError(f"order must be an integer >= 0; got {order!r}.")
        self._order = int(order)
        self._trend: str = _validate_choice(trend, Trend, "trend")
        self._names = self._resolve_names(names, k, "names", "y")
        self._prior: _Prior = _NoPrior() if prior is None else prior
        need = (
            self._rows_lost(self._order) + 1
            if self.is_shrunk
            else self._rows_lost(self._order) + self.n_regressors + 1
        )
        if self._endog.shape[0] < need:
            raise DimensionError(
                f"a sample of {self._endog.shape[0]} rows is too short for "
                f"{type(self).__name__}({self._order}); it needs at least {need}."
                + (
                    ""
                    if self.is_shrunk
                    else " A proper prior would make this specification estimable."
                )
            )

    @staticmethod
    def _resolve_names(
        names: Sequence[str] | None, count: int, label: str, prefix: str
    ) -> tuple[str, ...]:
        """Default or validate a label tuple.

        Three call sites want the same three rules -- right count, no
        duplicates, generated stems when omitted -- for variables, exogenous
        regressors, and units. Static rather than bound because it reads nothing
        from the instance, which is what lets a subclass call it before
        ``super().__init__`` has populated any state.

        Args:
            names: Caller-supplied labels, or ``None``.
            count: How many labels the specification requires.
            label: Argument name, for error messages.
            prefix: Stem for generated labels.

        Returns:
            One label per item.

        Raises:
            SpecificationError: If the count is wrong or the labels repeat.
        """
        if names is None:
            return tuple(f"{prefix}{i + 1}" for i in range(count))
        resolved = tuple(str(name) for name in names)
        if len(resolved) != count:
            raise SpecificationError(
                f"{label} must have one entry per item ({count}); got {len(resolved)}."
            )
        if len(set(resolved)) != count:
            raise SpecificationError(f"{label} must be unique; got {resolved}.")
        return resolved

    @property
    def prior(self) -> _Prior:
        """The prior on the coefficients.

        An instance of :class:`~cultivars_engine._internals._priors._NoPrior`
        when the model is unrestricted.
        """
        return self._prior

    @property
    def is_shrunk(self) -> bool:
        """Whether a prior contributes anything to this estimate."""
        return bool(self._prior._components())

    def _prior_context(self) -> _PriorContext:
        """Everything the prior needs to know about this sample.

        Built by the model rather than by the prior, so that the design's
        column order is stated once by whoever owns the design.
        """
        return _PriorContext(
            k_endog=self.k_endog,
            order=self._order,
            scales=_minnesota_scales(self._endog, self._order),
            presample_mean=self._endog[: self._order].mean(axis=0),
            k_exog=self.n_regressors - self._n_deterministic_columns - self.k_endog * self._order,
            n_deterministic=self._n_deterministic_columns,
            include_constant=self._n_deterministic_columns > 0,
        )

    @property
    def endog(self) -> npt.NDArray[np.float64]:
        """The validated sample."""
        return self._endog

    @property
    def order(self) -> int:
        """Autoregressive order."""
        return self._order

    @property
    def trend(self) -> str:
        """Deterministic specification."""
        return self._trend

    @property
    def names(self) -> tuple[str, ...]:
        """Variable labels."""
        return self._names

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables."""
        return int(self._endog.shape[1])

    @property
    def _n_deterministic_columns(self) -> int:
        """Width of the leading deterministic block.

        Split out from
        :func:`~cultivars_engine._core._matrices._n_deterministic` because a
        fixed-effects panel replaces the trend specification with one indicator
        per unit, and every offset downstream is expressed against this number
        rather than against the trend string.
        """
        return _n_deterministic(self._trend)

    @property
    def n_regressors(self) -> int:
        """Regressors per equation."""
        return self._n_deterministic_columns + self.k_endog * self._order

    def _burn_for(self, order: int) -> int:
        """Leading observations each series loses at a candidate order.

        Args:
            order: Autoregressive order under consideration.

        Returns:
            The number of leading observations no equation can be written for.
        """
        return order

    def _rows_lost(self, order: int) -> int:
        """Design rows the whole sample loses at a candidate order.

        Distinct from :meth:`_burn_for` only when there is more than one series:
        a panel of :math:`N` units loses ``order`` observations from each of them.

        Args:
            order: Autoregressive order under consideration.

        Returns:
            Total rows dropped from the stacked sample.
        """
        return self._burn_for(order)

    def _max_supported_lags(self) -> int:
        """Largest order this sample can identify on a common effective sample."""
        free = int(self._endog.shape[0]) - self._n_deterministic_columns - 1
        return max(free // (self.k_endog + 1), 0)

    def _design(
        self, order: int | None = None, *, trim: int = 0
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
        """Build the target and regressor matrix.

        Args:
            order: Autoregressive order; defaults to the fitted order.
            trim: Leading observations to discard from each series before the
                lags are formed. Lag-order selection uses this to hold the
                effective sample fixed while the order varies, so that the
                criteria are comparable rather than merely computed.

        Returns:
            The target block, the design, and the row count of both.

        Raises:
            DimensionError: If the trimmed sample is shorter than the order.
        """
        lags = self._order if order is None else order
        panel = self._endog[trim:]
        nobs = panel.shape[0]
        if nobs <= lags:
            raise DimensionError(f"{nobs} observations is too few for a design of order {lags}.")
        effective = nobs - lags
        det = _deterministic_columns(self._trend, effective, start=trim + lags + 1)
        return panel[lags:], np.column_stack([det, _lag_matrix(panel, lags)]), effective

    @staticmethod
    def _least_squares(
        target: npt.NDArray[np.float64], design: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Solve the multivariate regression and return coefficients and residuals.

        Args:
            target: The stacked left-hand side, ``(n, k)``.
            design: The regressor matrix, ``(n, width)``.

        Returns:
            The ``(width, k)`` least-squares coefficients and the ``(n, k)``
            residuals. A rank-deficient design gives the minimum-norm solution.
        """
        coef: npt.NDArray[np.float64] = np.linalg.lstsq(design, target, rcond=None)[0]
        return coef, target - design @ coef

    def _gaussian_moments(
        self, target: npt.NDArray[np.float64], design: npt.NDArray[np.float64]
    ) -> _VectorMoments:
        """Least squares plus the concentrated Gaussian likelihood.

        Args:
            target: The ``(nobs, k)`` block being explained.
            design: The ``(nobs, width)`` regressor matrix.

        Returns:
            A :class:`~cultivars_engine._internals._moments._VectorMoments` record.

        Raises:
            DimensionError: If the design is not overidentified.
            NumericalError: If the residual covariance is singular, which means
                one equation is an exact linear combination of the others.
        """
        nobs, width = design.shape
        k = target.shape[1]
        if nobs <= width:
            raise DimensionError(
                f"{nobs} observations cannot identify {width} coefficients per equation."
            )
        coef, resid = self._least_squares(target, design)
        cross = resid.T @ resid
        sigma_ml = cross / nobs
        sign, logdet = np.linalg.slogdet(sigma_ml)
        if sign <= 0:
            raise NumericalError("the residual covariance is singular.")
        llf = -0.5 * nobs * k * _LOG_2PI - 0.5 * nobs * float(logdet) - 0.5 * nobs * k
        return _VectorMoments(
            coef=coef,
            resid=resid,
            fittedvalues=design @ coef,
            sigma_u=cross / (nobs - width),
            sigma_ml=sigma_ml,
            llf=float(llf),
            nobs=int(nobs),
            width=int(width),
        )

    def _shrunk_moments(
        self, target: npt.NDArray[np.float64], design: npt.NDArray[np.float64]
    ) -> tuple[_VectorMoments, _CoefficientInference]:
        """Posterior mean and the Gaussian quantities that follow from it.

        The residual covariance and the likelihood are computed at the
        posterior mean rather than at the least-squares one, and the
        degrees-of-freedom correction charges the *effective* parameter count.
        Charging the nominal width would penalize a shrunk model for freedom it
        never used, which is the whole point of shrinking.

        Args:
            target: The ``(nobs, k)`` block being explained.
            design: The ``(nobs, width)`` regressor matrix.

        Returns:
            The moments record and the posterior covariance behind it.

        Raises:
            NumericalError: If the residual covariance is singular.
        """
        posterior = _posterior_coefficients(target, design, self._prior, self._prior_context())
        coef = posterior.coefficients
        fitted = design @ coef
        resid = target - fitted
        nobs, k = target.shape
        cross = resid.T @ resid
        sigma_ml = cross / nobs
        sign, logdet = np.linalg.slogdet(sigma_ml)
        if sign <= 0:
            raise NumericalError("the residual covariance is singular.")
        llf = -0.5 * nobs * k * _LOG_2PI - 0.5 * nobs * float(logdet) - 0.5 * nobs * k
        spent = posterior.effective_parameters / k
        moments = _VectorMoments(
            coef=coef,
            resid=resid,
            fittedvalues=fitted,
            sigma_u=cross / max(nobs - spent, 1.0),
            sigma_ml=sigma_ml,
            llf=float(llf),
            nobs=int(nobs),
            width=int(design.shape[1]),
        )
        return moments, posterior

    def _lag_blocks(self, coef: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Slice the endogenous lag coefficients out as ``A_1, ..., A_p``.

        Args:
            coef: The full ``(width, k)`` coefficient matrix.

        Returns:
            A ``(p, k, k)`` stack, empty when the order is zero.
        """
        offset, k, p = self._n_deterministic_columns, self.k_endog, self._order
        if not p:
            return np.zeros((0, k, k), dtype=np.float64)
        return np.stack([coef[offset + i * k : offset + (i + 1) * k, :].T for i in range(p)])

    def _fit_family(self) -> _VectorAutoRegressionFit:
        """Estimate the system, by least squares or under the prior.

        Returns:
            The :class:`~cultivars_engine._internals._fits._VectorAutoRegressionFit`.
            Under a prior it carries the posterior and the prior's label, and
            its ``n_params`` is the effective count plus the covariance terms.

        Raises:
            DimensionError: If the design has no more rows than columns and no
                prior is stated.
            NumericalError: If the residual covariance is singular.
        """
        k = self.k_endog
        target, design, _ = self._design()
        posterior: _CoefficientInference | None = None
        if self.is_shrunk:
            moments, posterior = self._shrunk_moments(target, design)
            spent = posterior.effective_parameters
        else:
            moments = self._gaussian_moments(target, design)
            spent = float(k * moments.width)
        return _VectorAutoRegressionFit(
            coefficients=self._lag_blocks(moments.coef),
            deterministic=moments.coef[: self._n_deterministic_columns],
            sigma_u=moments.sigma_u,
            sigma_ml=moments.sigma_ml,
            design=design,
            resid=moments.resid,
            fittedvalues=moments.fittedvalues,
            llf=moments.llf,
            nobs=moments.nobs,
            n_params=spent + k * (k + 1) / 2,
            posterior=posterior,
            prior_label=self._prior._label(),
        )

    def lag_order_selection(self, max_lags: int | None = None) -> _LagOrderSelection:
        """Score every order from zero to ``max_lags`` on one common sample.

        Args:
            max_lags: Highest order to score. Defaults to the largest the
                sample supports.

        Returns:
            A
            :class:`~cultivars_engine._internals._selections._LagOrderSelection`
            holding all four criteria.

        Raises:
            SpecificationError: If ``max_lags`` exceeds what the sample supports.
            NumericalError: If the candidates do not share one effective sample,
                which would make the criteria incomparable.

        See Also:
            * :class:`~cultivars_engine._internals._selections._LagOrderSelection`
              -- the record, and how it reads the curves.

        Example:
            Every order is scored on the rows the largest one leaves:

            >>> import numpy as np
            >>> rng = np.random.default_rng(0)
            >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
            >>> y = np.zeros((300, 2))
            >>> for t in range(1, 300):
            ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)

            >>> from cultivars_engine._internals._models import _VectorAutoRegressionModel
            >>> class Model(_VectorAutoRegressionModel[object]):
            ...     def fit(self): ...
            >>> selection = Model(y, order=1).lag_order_selection(4)
            >>> selection.nobs, selection.bic.shape, int(np.argmin(selection.bic))
            (296, (5,), 1)
            >>> Model(y, order=1).lag_order_selection(500)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            cultivars_engine.exceptions.SpecificationError: max_lags 500 exceeds what this ...
        """
        supported = self._max_supported_lags()
        top = supported if max_lags is None else int(max_lags)
        if top < 0 or top > supported:
            raise SpecificationError(
                f"max_lags {top} exceeds what this sample supports (maximum {supported})."
            )
        k = self.k_endog
        top_burn = self._burn_for(top)
        curves: dict[str, list[float]] = {name: [] for name in ("aic", "bic", "hqic", "fpe")}
        effective = -1
        for candidate in range(top + 1):
            target, design, nobs = self._design(
                candidate, trim=top_burn - self._burn_for(candidate)
            )
            if effective < 0:
                effective = nobs
            elif nobs != effective:
                raise NumericalError(
                    f"order {candidate} produced {nobs} rows against {effective} for the "
                    "shorter orders; the common-sample construction failed."
                )
            width = design.shape[1]
            _, resid = self._least_squares(target, design)
            sigma = resid.T @ resid / effective
            logdet = float(np.linalg.slogdet(sigma)[1])
            free = k * width
            curves["aic"].append(logdet + 2.0 * free / effective)
            curves["bic"].append(logdet + np.log(effective) * free / effective)
            curves["hqic"].append(logdet + 2.0 * np.log(np.log(effective)) * free / effective)
            curves["fpe"].append(
                float(np.linalg.det(sigma) * ((effective + width) / (effective - width)) ** k)
            )
        return _LagOrderSelection(
            max_lags=top,
            nobs=effective,
            **{name: np.asarray(values, dtype=np.float64) for name, values in curves.items()},
        )


class _PanelVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""A vector autoregression estimated across units with pooled slopes.

    Every unit shares the autoregressive matrices and the innovation
    covariance; only the intercept is allowed to differ. That is the whole
    content of the specification, and it is a strong assumption rather than a
    technicality -- heterogeneous dynamics estimated as if pooled do not average
    to the mean dynamics.

    The one mechanical rule that matters is that lags are built inside each unit
    and never across a boundary. Stacking first and lagging afterwards would
    quietly regress each unit's first observation on the previous unit's last,
    which produces a number rather than an error.

    With unit effects the estimator is least-squares dummy variables, so the lag
    coefficients carry the Nickell bias: of order :math:`1/T`, downward for a
    positive own-lag, and unaffected by the number of units. The result says so
    on its summary rather than reporting a clean-looking coefficient.

    For unit :math:`g` the model is

    .. math::

       y_{g,t} = \mu_g + \sum_{i=1}^{p} A_i\, y_{g,t-i} + u_{g,t},
       \qquad u_{g,t} \sim \mathcal{N}(0, \Sigma_u),

    with :math:`\mu_g` one intercept per unit under ``effects="unit"`` and
    replaced by the pooled deterministic terms under ``effects="none"``.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.panel.PanelVAR` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._VectorAutoRegressionFit`
          -- what ``_fit_family`` returns.
        * :func:`~cultivars_engine._core._validators._validate_panel` -- the
          shapes a panel may be given in.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Three units with
        different intercepts and common dynamics:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _PanelVectorAutoRegressionModel
        >>> class Model(_PanelVectorAutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> units = []
        >>> for index, level in enumerate((0.0, 1.0, 2.0)):
        ...     rng = np.random.default_rng(index)
        ...     unit = np.zeros((120, 2))
        ...     for t in range(1, 120):
        ...         unit[t] = [level, -level] + lag @ unit[t - 1] + rng.standard_normal(2)
        ...     units.append(unit)
        >>> model = Model(units, order=1)
        >>> model.n_units, model.unit_lengths, model.effects
        (3, (120, 120, 120), 'unit')
        >>> fit = model.fit()
        >>> fit.nobs, fit.deterministic.shape
        (357, (3, 2))
        >>> bool(np.abs(fit.coefficients[0] - lag).max() < 0.2)
        True
        >>> Model(units, order=1, trend="c")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: unit effects already span the intercept, ...
    """

    __slots__ = ("_effects", "_lengths", "_unit_names", "_units")

    def __init__(
        self,
        panel: npt.ArrayLike | Sequence[npt.ArrayLike],
        *,
        order: int,
        effects: PanelEffects = "unit",
        trend: Trend = "n",
        names: Sequence[str] | None = None,
        unit_names: Sequence[str] | None = None,
    ) -> None:
        """Validate the panel and the specification.

        Args:
            panel: A ``(n_units, nobs, k)`` array, or a sequence of ``(nobs_i, k)``
                arrays for an unbalanced panel.
            order: Autoregressive order, common to all units.
            effects: ``"unit"`` for one intercept per unit, ``"none"`` for a
                single deterministic block shared by the pool.
            trend: Deterministic terms, used only when ``effects="none"``.
            names: Variable labels.
            unit_names: Unit labels. Defaults to ``unit1 ... unitN``.

        Raises:
            SpecificationError: If ``effects`` is unrecognized, unit effects are
                combined with a pooled constant, or the labels are malformed.
            DimensionError: If the panel is malformed or a unit is too short to
                supply the lags.
        """
        self._units = _validate_panel(panel)
        self._lengths = tuple(int(unit.shape[0]) for unit in self._units)
        if effects not in ("none", "unit"):
            raise SpecificationError(f"effects must be one of ('none', 'unit'); got {effects!r}.")
        self._effects: PanelEffects = effects
        if effects == "unit" and trend in ("c", "ct"):
            raise SpecificationError(
                "unit effects already span the intercept, so trend must be 'n' when "
                f"effects='unit'; got trend={trend!r}. A pooled constant alongside unit "
                "dummies is exactly collinear and the two are not separately identified."
            )
        self._unit_names = self._resolve_names(unit_names, len(self._units), "unit_names", "unit")
        super().__init__(np.vstack(self._units), order=order, trend=trend, names=names)
        shortest = min(self._lengths)
        if shortest <= self._order:
            raise DimensionError(
                f"unit {self._unit_names[self._lengths.index(shortest)]!r} has {shortest} "
                f"observations, which cannot supply {self._order} lags; lags are never "
                "taken across a unit boundary, so the shortest unit binds."
            )

    @property
    def units(self) -> tuple[npt.NDArray[np.float64], ...]:
        """The per-unit series, in the order given."""
        return self._units

    @property
    def unit_names(self) -> tuple[str, ...]:
        """Unit labels."""
        return self._unit_names

    @property
    def unit_lengths(self) -> tuple[int, ...]:
        """Observations per unit, before lags are taken."""
        return self._lengths

    @property
    def effects(self) -> PanelEffects:
        """Which intercepts the specification allows to vary.

        Either ``"unit"`` or ``"none"``.
        """
        return self._effects

    @property
    def n_units(self) -> int:
        """Number of units."""
        return len(self._units)

    @property
    def _n_deterministic_columns(self) -> int:
        """Unit indicators under fixed effects, otherwise the trend block."""
        return self.n_units if self._effects == "unit" else _n_deterministic(self._trend)

    def _rows_lost(self, order: int) -> int:
        """Rows lost across the stack: ``order`` from each unit.

        Args:
            order: Autoregressive order.

        Returns:
            The number of rows lost to lags over the whole stacked panel.
        """
        return self.n_units * order

    def _max_supported_lags(self) -> int:
        """Largest order the pool supports, bounded by the shortest unit."""
        total = sum(self._lengths)
        free = total - self._n_deterministic_columns - 1
        cap = free // (self.n_units + self.k_endog)
        return max(min(cap, min(self._lengths) - 1), 0)

    def _unit_deterministic(self, index: int, rows: int, *, start: int) -> npt.NDArray[np.float64]:
        """The deterministic block one unit contributes.

        Args:
            index: Position of the unit.
            rows: Rows this unit contributes to the design.
            start: Time index of the unit's first modelled row.

        Returns:
            A ``(rows, _n_deterministic_columns)`` block.
        """
        if self._effects != "unit":
            return _deterministic_columns(self._trend, rows, start=start)
        block = np.zeros((rows, self.n_units), dtype=np.float64)
        block[:, index] = 1.0
        return block

    def _design(
        self, order: int | None = None, *, trim: int = 0
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
        """Build each unit's design separately and stack them.

        Args:
            order: Autoregressive order; defaults to the fitted order.
            trim: Leading observations to discard from *each* unit first.

        Returns:
            The stacked target, the stacked design, and their row count.

        Raises:
            DimensionError: If any unit is too short after the trim.
        """
        lags = self._order if order is None else order
        targets: list[npt.NDArray[np.float64]] = []
        designs: list[npt.NDArray[np.float64]] = []
        for index, unit in enumerate(self._units):
            trimmed = unit[trim:]
            nobs = trimmed.shape[0]
            if nobs <= lags:
                raise DimensionError(
                    f"unit {self._unit_names[index]!r} has {nobs} usable observations, too "
                    f"few for a design of order {lags}."
                )
            det = self._unit_deterministic(index, nobs - lags, start=trim + lags + 1)
            targets.append(trimmed[lags:])
            designs.append(np.column_stack([det, _lag_matrix(trimmed, lags)]))
        target = np.vstack(targets)
        return target, np.vstack(designs), int(target.shape[0])


class _ExogenousVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""A vector autoregression with a distributed lag of weakly exogenous regressors.

    The design gains one block of ``k_exog`` columns per exogenous lag, placed
    *after* the endogenous lags rather than beside the deterministic terms. That
    ordering is load-bearing: every offset the base computes -- the
    deterministic slice, the lag slice, the Wald index -- is written against a
    lag block that starts immediately after the deterministic block, and
    appending keeps all of them correct without a single override.

    Two things the exogenous block does not do. It does not enter the
    moving-average representation, because :math:`x` is conditioned on rather than
    shocked, so impulse responses and the variance decomposition are exactly the
    endogenous ones. And it does not extend a forecast, because there is no
    model of :math:`x` here to extend it with.

    The model is

    .. math::

       y_t = D_t\, \delta + \sum_{i=1}^{p} A_i\, y_{t-i}
       + \sum_{j=0}^{s} B_j\, x_{t-j} + u_t,

    estimated by multivariate least squares on the rows the longer of the
    two orders leaves.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.VARX`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._ExogenousVectorAutoRegressionFit`
          -- what ``_fit_family`` returns.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The exogenous
        impact is recovered alongside the lag matrix:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _ExogenousVectorAutoRegressionModel
        >>> class Model(_ExogenousVectorAutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> x = rng.standard_normal((300, 1))
        >>> y = np.zeros((300, 2))
        >>> for t in range(1, 300):
        ...     y[t] = lag @ y[t - 1] + [2.0, -1.0] * x[t] + rng.standard_normal(2)
        >>> model = Model(y, x, order=1)
        >>> model.exog_names, model.n_regressors
        (('x1',), 4)
        >>> fit = model.fit()
        >>> fit.exog_coefficients.shape, fit.n_params
        ((1, 2, 1), 11)
        >>> bool(np.abs(fit.exog_coefficients[0, :, 0] - [2.0, -1.0]).max() < 0.2)
        True
        >>> Model(y, x, order=1, exog_order=3).fit().nobs
        297
    """

    __slots__ = ("_exog", "_exog_names", "_exog_order")

    def __init__(
        self,
        endog: npt.ArrayLike,
        exog: npt.ArrayLike,
        *,
        order: int,
        exog_order: int = 0,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
        exog_names: Sequence[str] | None = None,
    ) -> None:
        """Validate both samples and the specification.

        Args:
            endog: The ``(nobs, k)`` endogenous panel.
            exog: The ``(nobs, m)`` exogenous block, aligned on the same index.
            order: Endogenous autoregressive order.
            exog_order: Exogenous lags beyond the contemporaneous term.
            trend: Deterministic terms.
            names: Endogenous labels.
            exog_names: Exogenous labels. Defaults to ``x1 ... xm``.

        Raises:
            SpecificationError: If ``exog_order`` is malformed, the labels are
                malformed, or an endogenous and an exogenous label collide.
            DimensionError: If the two samples are not aligned or the sample is
                too short for the specification.
        """
        rows = _validate_endog_matrix(endog).shape[0]
        self._exog = _validate_exog(exog, nobs=rows)
        if int(exog_order) != exog_order or exog_order < 0:
            raise SpecificationError(f"exog_order must be an integer >= 0; got {exog_order!r}.")
        self._exog_order = int(exog_order)
        self._exog_names = self._resolve_names(exog_names, self._exog.shape[1], "exog_names", "x")
        super().__init__(endog, order=order, trend=trend, names=names)
        overlap = set(self._names) & set(self._exog_names)
        if overlap:
            raise SpecificationError(
                "names and exog_names must not overlap, or a coefficient table cannot say "
                f"which block a row came from; both contain {tuple(sorted(overlap))}."
            )

    @property
    def exog(self) -> npt.NDArray[np.float64]:
        """The validated exogenous block."""
        return self._exog

    @property
    def exog_order(self) -> int:
        """Exogenous lags beyond the contemporaneous term."""
        return self._exog_order

    @property
    def exog_names(self) -> tuple[str, ...]:
        """Exogenous labels."""
        return self._exog_names

    @property
    def k_exog(self) -> int:
        """Number of exogenous variables."""
        return int(self._exog.shape[1])

    @property
    def n_regressors(self) -> int:
        """Regressors per equation, including the distributed lag."""
        return super().n_regressors + self.k_exog * (self._exog_order + 1)

    def _burn_for(self, order: int) -> int:
        """Leading observations lost, which the longer of the two orders sets.

        Args:
            order: Autoregressive order of the endogenous block.

        Returns:
            ``max(order, exog_order)``.
        """
        return max(order, self._exog_order)

    def _max_supported_lags(self) -> int:
        """Largest endogenous order the sample can identify."""
        free = (
            int(self._endog.shape[0])
            - self._n_deterministic_columns
            - self.k_exog * (self._exog_order + 1)
            - 1
        )
        return max(free // (self.k_endog + 1), 0)

    def _exog_block(self, exog: npt.NDArray[np.float64], burn: int) -> npt.NDArray[np.float64]:
        r"""Stack :math:`x_t, x_{t-1}, \ldots, x_{t-s}` for rows ``burn`` onward.

        Args:
            exog: The exogenous series, ``(T, m)``.
            burn: Leading observations dropped.

        Returns:
            The contemporaneous and lagged exogenous regressors side by side,
            ``(T - burn, m * (exog_order + 1))``.
        """
        nobs = exog.shape[0]
        return np.column_stack([exog[burn - j : nobs - j] for j in range(self._exog_order + 1)])

    def _design(
        self, order: int | None = None, *, trim: int = 0
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
        """Build the target and the three-block regressor matrix.

        Args:
            order: Endogenous order; defaults to the fitted order.
            trim: Leading observations to discard from both samples first.

        Returns:
            The target block, the design, and the row count of both.

        Raises:
            DimensionError: If the trimmed sample cannot supply both sets of lags.
        """
        lags = self._order if order is None else order
        burn = max(lags, self._exog_order)
        panel = self._endog[trim:]
        exog = self._exog[trim:]
        nobs = panel.shape[0]
        if nobs <= burn:
            raise DimensionError(
                f"{nobs} observations is too few for a design of order {lags} with "
                f"{self._exog_order} exogenous lags."
            )
        effective = nobs - burn
        det = _deterministic_columns(self._trend, effective, start=trim + burn + 1)
        design = np.column_stack(
            [det, _lag_matrix(panel, lags, start=burn), self._exog_block(exog, burn)]
        )
        return panel[burn:], design, effective

    def _fit_family(self) -> _ExogenousVectorAutoRegressionFit:
        """Estimate the system by multivariate least squares."""
        k, m = self.k_endog, self.k_exog
        target, design, _ = self._design()
        moments = self._gaussian_moments(target, design)
        start = self._n_deterministic_columns + k * self._order
        exog_blocks = np.stack(
            [
                moments.coef[start + j * m : start + (j + 1) * m, :].T
                for j in range(self._exog_order + 1)
            ]
        )
        return _ExogenousVectorAutoRegressionFit(
            coefficients=self._lag_blocks(moments.coef),
            exog_coefficients=exog_blocks,
            deterministic=moments.coef[: self._n_deterministic_columns],
            sigma_u=moments.sigma_u,
            sigma_ml=moments.sigma_ml,
            design=design,
            resid=moments.resid,
            fittedvalues=moments.fittedvalues,
            llf=moments.llf,
            nobs=moments.nobs,
            n_params=k * moments.width + k * (k + 1) // 2,
        )


class _VectorErrorCorrectionModel[R](_VectorAutoRegressionModel[R]):
    r"""A vector autoregression in levels, reparameterized around its unit roots.

    ``order`` counts lags of the *levels* system, matching the VAR it is a
    reparameterization of, so a VECM of order ``p`` carries ``p - 1`` lagged
    differences. Holding the levels convention is what lets the inherited
    ``lag_order_selection`` mean what it says: the standard way to choose
    ``p`` for a VECM is to choose it for the unrestricted levels VAR, and that
    is exactly the method this class inherits without touching.

    ``cointegration_trend`` is Johansen's five-case classification rather than
    the three-value trend the levels VAR takes, because a constant or trend can
    sit either inside the cointegrating space or outside it and the two have
    different implications for the long run. The unrestricted remainder maps
    onto the base class's ``trend``, which is what the short-run regression and
    the lag-order criteria see.

    An optional ``exog`` block makes this the conditional specification of
    Pesaran, Shin and Smith: weakly exogenous integrated regressors that share
    the cointegrating space and enter the lagged differences, but carry no
    equations of their own. It lives on this class rather than a subclass
    because a closed system is the case where the block happens to be empty,
    and duplicating the eigenvalue problem to say so would be the wrong kind of
    honesty.

    Estimation is Johansen's reduced-rank maximum likelihood: concentrate out
    the short-run terms, solve the eigenvalue problem for the cointegrating
    space, then -- and this is the part that keeps the class small -- take the
    remaining parameters from an ordinary multivariate regression on
    ``[deterministic | lagged differences | error-correction terms]``. That last
    step is not an approximation. By the Frisch-Waugh-Lovell theorem it
    reproduces Johansen's ``alpha`` exactly, which means the entire inference
    layer built for the least-squares families applies here, conditional on a
    ``beta`` that converges fast enough for the conditioning to be free.

    In error-correction form the model is

    .. math::

       \Delta y_t = \alpha \beta^\top y^{*}_{t-1}
       + \sum_{i=1}^{p-1} \Gamma_i\, \Delta y_{t-i} + D_t\, \delta + u_t,

    with :math:`y^{*}_{t-1}` the lagged levels, extended by a constant or
    a trend in the two restricted cases, and :math:`\beta` the first
    ``rank`` eigenvectors of Johansen's problem, normalized so that
    :math:`\beta^\top S_{11} \beta = I`.

    Warning:
        Under ``cointegration_trend="restricted_trend"`` the levels constant
        the record reports omits the term the restricted trend contributes.
        The trend enters the cointegrating relation at the date of the lagged
        levels, so the levels intercept is the short-run constant less
        :math:`\alpha \beta_\tau`, and the record stores the short-run
        constant. Everything computed from the levels form, forecasts
        included, is off by that vector each period. The other four cases are
        exact.

    Note:
        The p-values of ``rank_test`` are simulated, so they depend on
        ``simulations``, ``steps`` and ``seed``.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.error_correction.VECM` --
          the public model.
        * :class:`~cultivars_engine._internals._fits._VectorErrorCorrectionFit`
          -- what ``_fit_family`` returns.
        * :class:`~cultivars_engine._internals._moments._CointegrationMoments`
          -- the concentrated moments.
        * :class:`~cultivars_engine._internals._tests._JohansenRankTest` -- the
          rank test's record.

    References:
        Johansen, S. (1995). *Likelihood-Based Inference in Cointegrated
        Vector Autoregressive Models*. Oxford University Press.

        Pesaran, M. H., Shin, Y. and Smith, R. J. (2000). Structural analysis
        of vector error correction models with exogenous I(1) variables.
        *Journal of Econometrics*, 97(2), 293-343.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Two series that
        share one stochastic trend. The levels form reproduces the residuals of
        the error-correction form under an unrestricted constant and not under a
        restricted trend:

        >>> import numpy as np
        >>> from cultivars_engine._core._matrices import _deterministic_columns
        >>> from cultivars_engine._internals._models import _VectorErrorCorrectionModel
        >>> class Model(_VectorErrorCorrectionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> walk = np.cumsum(rng.standard_normal(500))
        >>> gap = np.zeros(500)
        >>> for t in range(1, 500):
        ...     gap[t] = 0.5 * gap[t - 1] + rng.standard_normal()
        >>> y = np.column_stack([walk, 2.0 * walk + gap])
        >>> model = Model(y, order=2, rank=1)
        >>> model.trend, model.k_cointegrating, model.n_regressors
        ('c', 2, 4)
        >>> fit = model.fit()
        >>> bool(abs(fit.beta[1, 0] / fit.beta[0, 0] + 0.5) < 0.05), fit.nobs
        (True, 498)
        >>> def levels_gap(model, fit):
        ...     data, blocks = model.endog, fit.coefficients
        ...     rows = fit.deterministic.shape[0]
        ...     columns = _deterministic_columns("ct", 498, start=3)[:, :rows]
        ...     implied = columns @ fit.deterministic
        ...     implied = implied + data[1:-1] @ blocks[0].T + data[:-2] @ blocks[1].T
        ...     return float(np.abs(data[2:] - implied - fit.resid).max())
        >>> levels_gap(model, fit) < 1e-8
        True
        >>> tilted = y + np.outer(np.arange(500), [0.0, 0.05])
        >>> restricted = Model(tilted, order=2, rank=1, cointegration_trend="restricted_trend")
        >>> shift = restricted.fit().alpha @ restricted.fit().beta[2]
        >>> bool(np.isclose(levels_gap(restricted, restricted.fit()), np.abs(shift).max()))
        True
        >>> Model(y, order=2, rank=2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: rank must be an integer in 0..1; got 2. ...
    """

    __slots__ = ("_contemporaneous", "_exog", "_exog_names", "_rank", "_trend_case")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        rank: int,
        cointegration_trend: CointegrationTrend = "constant",
        exog: npt.ArrayLike | None = None,
        contemporaneous: bool = True,
        names: Sequence[str] | None = None,
        exog_names: Sequence[str] | None = None,
    ) -> None:
        """Validate the sample, the lag length, and the rank.

        Args:
            endog: The ``(nobs, k)`` panel of levels, time down the rows.
            order: Lags of the levels system; the VECM carries ``order - 1``
                lagged differences.
            rank: Cointegrating rank. Up to ``k - 1`` for a closed system, since
                rank :math:`k` is stationarity in levels; up to :math:`k` when an
                exogenous block is present, where it means every modelled
                variable cointegrates with that block.
            cointegration_trend: One of Johansen's five cases.
            exog: An optional ``(nobs, k_x)`` block of weakly exogenous
                integrated regressors, carried in the cointegrating space and
                the lagged differences but given no equations of their own.
                ``None`` is the closed system.
            contemporaneous: Whether the current exogenous difference enters the
                short-run equation. Ignored without an exogenous block.
            names: Endogenous variable labels.
            exog_names: Exogenous labels. Defaults to ``x1 ... xkx``.

        Raises:
            SpecificationError: If the order is below one, the case is
                unrecognized, the labels collide, or the rank is outside its
                admissible range.
            DimensionError: If the sample cannot support the specification.
        """
        self._trend_case: str = _validate_choice(
            cointegration_trend, CointegrationTrend, "cointegration_trend"
        )
        if int(order) != order or order < 1:
            raise SpecificationError(
                f"order counts lags of the levels system and must be at least 1; got {order!r}."
            )
        self._rank = -1
        self._contemporaneous = bool(contemporaneous)
        rows = int(_validate_endog_matrix(endog).shape[0])
        self._exog = (
            np.zeros((rows, 0), dtype=np.float64)
            if exog is None
            else _validate_exog_matrix(exog, nobs=rows)
        )
        self._exog_names = self._resolve_names(exog_names, self._exog.shape[1], "exog_names", "x")
        super().__init__(
            endog,
            order=int(order),
            trend=_UNRESTRICTED_TREND[self._trend_case],
            names=names,
        )
        k = self.k_endog
        overlap = set(self._names) & set(self._exog_names)
        if overlap:
            raise SpecificationError(
                "names and exog_names must not overlap, or a coefficient table cannot say "
                f"which block a row came from; both contain {tuple(sorted(overlap))}."
            )
        upper = k if self._exog.shape[1] else k - 1
        if int(rank) != rank or not 0 <= rank <= upper:
            raise SpecificationError(
                f"rank must be an integer in 0..{upper}; got {rank!r}."
                + (
                    ""
                    if self._exog.shape[1]
                    else f" A rank of {k} is an unrestricted stationary system, which is a "
                    "VAR in levels rather than an error-correction model."
                )
            )
        self._rank = int(rank)

    @property
    def cointegration_trend(self) -> str:
        """The Johansen case."""
        return self._trend_case

    @property
    def rank(self) -> int:
        """Cointegrating rank."""
        return self._rank

    @property
    def exog(self) -> npt.NDArray[np.float64]:
        """The weakly exogenous block, zero-width for a closed system."""
        return self._exog

    @property
    def exog_names(self) -> tuple[str, ...]:
        """Exogenous labels."""
        return self._exog_names

    @property
    def k_exog(self) -> int:
        """Weakly exogenous integrated regressors."""
        return int(self._exog.shape[1])

    @property
    def contemporaneous(self) -> bool:
        """Whether the current exogenous difference enters the short-run equation."""
        return self._contemporaneous and bool(self.k_exog)

    @property
    def k_cointegrating(self) -> int:
        """Rows of ``beta``.

        One per integrated variable, plus one for a restricted term.
        """
        return (
            self.k_endog
            + self.k_exog
            + int(self._trend_case in ("restricted_constant", "restricted_trend"))
        )

    @property
    def _n_short_run_lags(self) -> int:
        """Lagged differences in the short-run equation."""
        return self._order - 1

    @property
    def n_regressors(self) -> int:
        """Short-run regressors per equation."""
        return (
            _n_deterministic(self._trend)
            + (self.k_endog + self.k_exog) * self._n_short_run_lags
            + self.k_exog * int(self.contemporaneous)
            + max(self._rank, 0)
        )

    def _cointegration_moments(self) -> _CointegrationMoments:
        """Concentrate out the short-run terms and solve the eigenvalue problem.

        Returns:
            A
            :class:`~cultivars_engine._internals._moments._CointegrationMoments`
            record, independent of the rank.

        Raises:
            DimensionError: If the sample is too short for the lag length.
            NumericalError: If the lagged-levels second moment is singular,
                which means a variable is redundant.
        """
        k = self.k_endog
        joint = np.column_stack([self._endog, self._exog]) if self.k_exog else self._endog
        nobs_total = joint.shape[0]
        order = self._order
        effective = nobs_total - order
        if effective <= 0:
            raise DimensionError(
                f"a sample of {nobs_total} rows cannot support {order} levels lags."
            )
        diffs = np.diff(joint, axis=0)
        differences = diffs[order - 1 :, :k]
        levels = joint[order - 1 : nobs_total - 1]
        blocks = [
            diffs[order - i - 1 : nobs_total - i - 1] for i in range(1, self._n_short_run_lags + 1)
        ]
        if self.contemporaneous:
            blocks.append(diffs[order - 1 :, k:])
        index = np.arange(order, nobs_total, dtype=np.float64)[:, None]
        if self._trend_case == "restricted_constant":
            levels = np.column_stack([levels, np.ones(effective)])
        elif self._trend_case == "restricted_trend":
            levels = np.column_stack([levels, index])
        det = _deterministic_columns(self._trend, effective, start=order + 1)
        short_run = (
            np.column_stack([det, *blocks]) if blocks or det.shape[1] else np.zeros((effective, 0))
        )
        if short_run.shape[1]:
            r0 = differences - short_run @ np.linalg.lstsq(short_run, differences, rcond=None)[0]
            r1 = levels - short_run @ np.linalg.lstsq(short_run, levels, rcond=None)[0]
        else:
            r0, r1 = differences, levels
        s00 = r0.T @ r0 / effective
        s01 = r0.T @ r1 / effective
        s11 = r1.T @ r1 / effective
        try:
            factor = np.linalg.cholesky(s11)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "the lagged-levels second moment is singular; one variable is a linear "
                "combination of the others."
            ) from error
        inverse = np.linalg.inv(factor)
        quad = inverse @ s01.T @ np.linalg.solve(s00, s01) @ inverse.T
        eigenvalues, vectors = np.linalg.eigh((quad + quad.T) / 2.0)
        order_desc = np.argsort(eigenvalues)[::-1]
        return _CointegrationMoments(
            eigenvalues=np.clip(eigenvalues[order_desc][:k], 0.0, 1.0 - 1e-15),
            eigenvectors=inverse.T @ vectors[:, order_desc],
            levels=levels,
            differences=differences,
            short_run=short_run,
            s00=s00,
            nobs=effective,
        )

    def rank_test(
        self,
        *,
        small_sample: bool = False,
        simulations: int = 25_000,
        steps: int = 500,
        seed: int = 20260819,
    ) -> _JohansenRankTest:
        r"""Trace and maximum-eigenvalue tests for every candidate rank.

        Independent of the ``rank`` this model was constructed with: the
        eigenvalue problem does not know about it, so the test is a property of
        the data and the lag length alone and can be read before committing to
        a specification.

        With an exogenous block the null distribution is the conditional one of
        Pesaran, Shin and Smith, which the simulator is told about through
        ``n_exog``. Its critical values are materially larger, so a conditional
        statistic read against the unconditional table would over-reject.

        Args:
            small_sample: Apply the Reinsel-Ahn scaling :math:`(T - (k_y + k_x)\, p) / T`.
                The asymptotic test over-rejects in short samples -- around
                seven percent at a nominal five in a three-variable system with
                four hundred observations -- and this pulls it back.
            simulations: Replications behind each p-value.
            steps: Discretization of the simulated Brownian path.
            seed: Fixed so a p-value is reproducible.

        Returns:
            A :class:`~cultivars_engine._internals._tests._JohansenRankTest`.

        See Also:
            * :func:`~cultivars_engine._core._estimators._simulate_cointegration_null`
              -- the null distributions, and the cases they do not cover.

        Example:
            One common trend in two series: rank zero is rejected and rank one is
            not.

            >>> import numpy as np
            >>> from cultivars_engine._internals._models import _VectorErrorCorrectionModel
            >>> class Model(_VectorErrorCorrectionModel[object]):
            ...     def fit(self): ...
            >>> rng = np.random.default_rng(0)
            >>> walk = np.cumsum(rng.standard_normal(500))
            >>> y = np.column_stack([walk, 2.0 * walk + rng.standard_normal(500)])
            >>> test = Model(y, order=2, rank=1).rank_test(simulations=2000, steps=200)
            >>> bool(test.trace_pvalue[0] < 0.01), bool(test.trace_pvalue[1] > 0.05)
            (True, True)
            >>> bool(np.all(test.trace_statistic >= test.max_eigenvalue_statistic))
            True
        """
        moments = self._cointegration_moments()
        k, effective = self.k_endog, moments.nobs
        span = k + self.k_exog
        scale = (effective - span * self._order) / effective if small_sample else 1.0
        logs = np.log1p(-moments.eigenvalues[:k])
        trace = np.array(
            [-effective * scale * logs[rank:].sum() for rank in range(k)], dtype=np.float64
        )
        maximum = np.array([-effective * scale * logs[rank] for rank in range(k)], dtype=np.float64)
        trace_p = np.empty(k, dtype=np.float64)
        maximum_p = np.empty(k, dtype=np.float64)
        for rank in range(k):
            trace_null, maximum_null = _simulate_cointegration_null(
                k - rank,
                self._trend_case,
                n_exog=self.k_exog,
                simulations=simulations,
                steps=steps,
                seed=seed,
            )
            trace_p[rank] = float((trace_null >= trace[rank]).mean())
            maximum_p[rank] = float((maximum_null >= maximum[rank]).mean())
        return _JohansenRankTest(
            eigenvalues=moments.eigenvalues[:k],
            trace_statistic=trace,
            max_eigenvalue_statistic=maximum,
            trace_pvalue=trace_p,
            max_eigenvalue_pvalue=maximum_p,
            nobs=effective,
            deterministic=self._trend_case,
            k_exog=self.k_exog,
            simulations=simulations,
            small_sample=small_sample,
        )

    def _fit_family(self) -> _VectorErrorCorrectionFit:
        """Estimate the system at the specified rank.

        Returns:
            A :class:`~cultivars_engine._internals._fits._VectorErrorCorrectionFit`.

        Raises:
            DimensionError: If the short-run design is not overidentified.
            NumericalError: If the residual covariance is singular.
        """
        moments = self._cointegration_moments()
        k, rank, m = self.k_endog, self._rank, self.k_exog
        span = k + m
        beta = moments.eigenvectors[:, :rank]
        correction = moments.levels @ beta
        design = np.column_stack([moments.short_run, correction])
        least_squares: _VectorMoments = self._gaussian_moments(moments.differences, design)
        width_det = _n_deterministic(self._trend)
        lags = self._n_short_run_lags
        gamma = (
            np.stack(
                [
                    least_squares.coef[width_det + i * span : width_det + (i + 1) * span, :].T
                    for i in range(lags)
                ]
            )
            if lags
            else np.zeros((0, k, span), dtype=np.float64)
        )
        cursor = width_det + span * lags
        impact = (
            least_squares.coef[cursor : cursor + m, :].T
            if self.contemporaneous
            else np.zeros((k, 0), dtype=np.float64)
        )
        cursor += m * int(self.contemporaneous)
        alpha = least_squares.coef[cursor:, :].T
        short_run_det = least_squares.coef[:width_det]
        return _VectorErrorCorrectionFit(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            short_run_deterministic=short_run_det,
            impact=impact,
            eigenvalues=moments.eigenvalues,
            coefficients=self._levels_blocks(alpha, beta, gamma),
            deterministic=self._levels_deterministic(alpha, beta, short_run_det),
            sigma_u=least_squares.sigma_u,
            sigma_ml=least_squares.sigma_ml,
            design=design,
            resid=least_squares.resid,
            fittedvalues=least_squares.fittedvalues,
            llf=least_squares.llf,
            nobs=least_squares.nobs,
            # The regression spends ``k * width`` (alpha included); beta adds the
            # ``rank * (k_cointegrating - rank)`` entries its normalization leaves free.
            n_params=(
                k * least_squares.width + rank * (self.k_cointegrating - rank) + k * (k + 1) // 2
            ),
        )

    def _levels_blocks(
        self,
        alpha: npt.NDArray[np.float64],
        beta: npt.NDArray[np.float64],
        gamma: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        r"""The levels autoregressive matrices this parameterization implies.

        From :math:`A_1 = I + \Pi + \Gamma_1`,
        :math:`A_i = \Gamma_i - \Gamma_{i-1}`, and :math:`A_p = -\Gamma_{p-1}`.
        Recovering them here rather than in the result is what lets every
        dynamic method downstream -- impulse responses, the variance
        decomposition, forecasts -- be inherited from the reduced-form surface
        instead of reimplemented in error-correction coordinates.

        A conditional specification has no such representation and gets a
        zero-length stack, which is the statement that there are no :math:`A_i` --
        not a default, and not something a caller should propagate. Closing the
        system requires a model for the exogenous block, which is what a global
        vector autoregression supplies by stacking units.

        Args:
            alpha: Adjustment loadings.
            beta: Cointegrating vectors.
            gamma: Short-run coefficient matrices on the lagged differences.

        Returns:
            The autoregressive matrices of the levels representation.
        """
        k, p = self.k_endog, self._order
        if self.k_exog:
            return np.zeros((0, k, k), dtype=np.float64)
        blocks = np.zeros((p, k, k), dtype=np.float64)
        blocks[0] = np.eye(k) + alpha @ beta[:k].T
        if p > 1:
            blocks[0] = blocks[0] + gamma[0]
            for i in range(1, p - 1):
                blocks[i] = gamma[i] - gamma[i - 1]
            blocks[p - 1] = -gamma[p - 2]
        return blocks

    def _levels_deterministic(
        self,
        alpha: npt.NDArray[np.float64],
        beta: npt.NDArray[np.float64],
        short_run: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Deterministic coefficients expressed in levels coordinates.

        A restricted constant enters the data as ``alpha`` times the extra row
        of ``beta``; in the levels representation it is an ordinary intercept.
        Folding it out here means a forecast does not have to know which
        Johansen case produced the model. A conditional specification has no
        levels representation to fold into, and says so with a zero-length
        block.

        Args:
            alpha: Adjustment loadings.
            beta: Cointegrating vectors, with any restricted deterministic row.
            short_run: Coefficients of the short-run regression.

        Returns:
            The deterministic coefficients of the levels representation.
        """
        k = self.k_endog
        case = self._trend_case
        if self.k_exog:
            return np.zeros((0, k), dtype=np.float64)
        if case == "none":
            return np.zeros((0, k), dtype=np.float64)
        if case in ("constant", "trend"):
            return short_run
        restricted = np.asarray(alpha @ beta[k], dtype=np.float64).reshape(1, k)
        if case == "restricted_constant":
            return restricted
        return np.vstack([short_run, restricted])


class _ExogenousVectorErrorCorrectionModel[R](_VectorErrorCorrectionModel[R]):
    """The conditional case, with the exogenous block required rather than optional.

    Adds nothing to the estimator. The base already carries an exogenous block
    through the cointegrating space, the lagged differences, the contemporaneous
    term, and the conditional null distribution, because a closed system is the
    special case where that block is empty rather than a different model. This
    subclass exists to make the requirement visible in the signature: a
    conditional specification without exogenous variables is a VECM, and
    silently accepting ``None`` here would let a caller believe they had asked
    for something they had not.

    Note:
        With an exogenous block the record carries no levels representation:
        its ``coefficients`` and ``deterministic`` are empty, because the
        levels of the endogenous variables are not a closed system.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.error_correction.VECMX`
          -- the public model.
        * :class:`~cultivars_engine._internals._models._VectorErrorCorrectionModel`
          -- the estimator, the rank test and the levels form.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Two series driven
        by one exogenous random walk. The rank may reach the number of
        endogenous variables, which a closed system does not allow:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _ExogenousVectorErrorCorrectionModel
        >>> class Model(_ExogenousVectorErrorCorrectionModel[object]):
        ...     def fit(self):
        ...         return self._fit_family()
        >>> rng = np.random.default_rng(0)
        >>> x = np.cumsum(rng.standard_normal((400, 1)), axis=0)
        >>> y = np.column_stack([x[:, 0], -x[:, 0]]) + rng.standard_normal((400, 2))
        >>> model = Model(y, x, order=2, rank=2)
        >>> model.k_cointegrating, model.contemporaneous
        (3, True)
        >>> fit = model.fit()
        >>> fit.beta.shape, fit.impact.shape, fit.coefficients.shape
        ((3, 2), (2, 1), (0, 2, 2))
    """

    __slots__ = ()

    def __init__(
        self,
        endog: npt.ArrayLike,
        exog: npt.ArrayLike,
        *,
        order: int,
        rank: int,
        cointegration_trend: CointegrationTrend = "constant",
        contemporaneous: bool = True,
        names: Sequence[str] | None = None,
        exog_names: Sequence[str] | None = None,
    ) -> None:
        """Validate both samples and the specification.

        Args:
            endog: The ``(nobs, k_y)`` modelled variables.
            exog: The ``(nobs, k_x)`` weakly exogenous integrated regressors.
            order: Lags of the levels system.
            rank: Cointegrating rank, from ``0`` to ``k_y``.
            cointegration_trend: One of Johansen's five cases.
            contemporaneous: Whether the current exogenous difference enters.
            names: Modelled variable labels.
            exog_names: Exogenous labels.

        Raises:
            SpecificationError: If the specification is malformed.
            DimensionError: If the samples are misaligned or too short.
        """
        super().__init__(
            endog,
            order=order,
            rank=rank,
            cointegration_trend=cointegration_trend,
            exog=exog,
            contemporaneous=contemporaneous,
            names=names,
            exog_names=exog_names,
        )


class _ObservedRegimeVectorModel[R](_VectorAutoRegressionModel[R]):
    """Shared specification surface for observed-regime vector models.

    Adds one thing to the linear specification: the transition variable and
    its delay. The variable is named rather than defaulted -- a univariate
    threshold model can plausibly self-excite on its own past, but a system
    has :math:`k` candidate drivers and choosing one is economics, not a default
    the estimator should quietly make.

    Args:
        endog: The observed panel.
        order: Autoregressive order within each regime, at least one.
        transition_variable: A variable name from ``names`` (the regime is
            driven by that variable's own lag -- self-exciting) or an aligned
            external series.
        delay: Delay of the transition variable.
        trend: Deterministic terms per regime.
        names: One label per variable.

    Raises:
        SpecificationError: If the specification is malformed or the named
            transition variable is unknown.
        DimensionError: If the sample cannot support two regimes.

    See Also:
        * :class:`~cultivars_engine._internals._models._ThresholdVectorAutoRegressionModel`
          -- two systems and an abrupt split.
        * :class:`~cultivars_engine._internals._models._SmoothTransitionVectorAutoRegressionModel`
          -- two systems and a smooth weight.
        * :class:`._FunctionalCoefficientVectorAutoRegressionModel` -- one
          system per state value.

    Example:
        A named variable drives the regime through its own lag; an external
        series must state its delay:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> low = np.array([[0.6, 0.0], [0.2, 0.3]])
        >>> high = np.array([[-0.3, 0.0], [0.0, 0.5]])
        >>> y = np.zeros((400, 2))
        >>> for t in range(1, 400):
        ...     below = y[t - 1, 0] <= 0.0
        ...     mean = [0.5, 0.0] + low @ y[t - 1] if below else [-0.5, 0.0] + high @ y[t - 1]
        ...     y[t] = mean + 0.5 * rng.standard_normal(2)

        >>> from cultivars_engine._internals._models import _ObservedRegimeVectorModel
        >>> class Model(_ObservedRegimeVectorModel[object]):
        ...     def fit(self): ...
        >>> model = Model(y, order=2, transition_variable="y1", delay=None)
        >>> model.self_exciting, model.transition_name, model.delay
        (True, 'y1', None)
        >>> target, design, state, start = model._regime_design(1)
        >>> target.shape, design.shape, start, bool(np.array_equal(state, y[1:-1, 0]))
        ((398, 2), (398, 5), 2, True)
        >>> Model(y, order=1, transition_variable=y[:, 0], delay=None)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the delay is searched only for a ...
    """

    __slots__ = ("_delays", "_threshold_name", "_transition_series")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        transition_variable: str | npt.ArrayLike,
        delay: int | None,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the linear specification, then the transition driver."""
        super().__init__(endog, order=order, trend=trend, names=names)
        if self._order < 1:
            raise SpecificationError(
                f"an observed-regime model needs order >= 1; got {self._order}."
            )
        if isinstance(transition_variable, str):
            if transition_variable not in self._names:
                raise SpecificationError(
                    f"unknown transition variable {transition_variable!r}; "
                    f"expected one of {self._names} or an aligned external series."
                )
            self._threshold_name = transition_variable
            self._transition_series = self._endog[:, self._names.index(transition_variable)]
        else:
            self._threshold_name = "external"
            self._transition_series = _validate_aligned(
                transition_variable, self._endog.shape[0], "transition_variable"
            )
        if delay is None:
            if not self.self_exciting:
                raise SpecificationError(
                    "the delay is searched only for a self-exciting model; with an "
                    "external transition variable the lag is a modelling choice "
                    "with economic content, so state it: pass delay explicitly."
                )
            self._delays = list(range(1, self._order + 1))
        else:
            self._delays = [_validate_order(delay, "delay", minimum=1)]
        burn = self._rows_lost(self._order) + max(self._delays) - self._order
        need = 2 * (self.n_regressors + 1) + burn
        if self._endog.shape[0] < need:
            raise DimensionError(
                f"a sample of {self._endog.shape[0]} rows is too short for two "
                f"{type(self).__name__} regimes of order {self._order}; it needs "
                f"at least {need}."
            )

    @property
    def self_exciting(self) -> bool:
        """Whether the transition variable is a column of the system itself."""
        return self._threshold_name != "external"

    @property
    def transition_name(self) -> str:
        """The transition variable's label."""
        return self._threshold_name

    @property
    def transition_series(self) -> npt.NDArray[np.float64]:
        """The raw transition series, aligned with ``endog``."""
        return self._transition_series

    @property
    def delay(self) -> int | None:
        """The fixed delay, or ``None`` when the delay is searched."""
        return self._delays[0] if len(self._delays) == 1 else None

    def _regime_design(
        self, delay: int
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        int,
    ]:
        """Target, design, and aligned transition values at one delay.

        Args:
            delay: Candidate delay.

        Returns:
            The ``(n_eff, k)`` target, the ``(n_eff, width)`` design, the
            aligned delayed transition values, and the start row.
        """
        y, order = self._endog, self._order
        n = y.shape[0]
        start = max(order, delay)
        n_eff = n - start
        det = _deterministic_columns(self._trend, n_eff, start=start + 1)
        design = np.column_stack([det, _lag_matrix(y, order, start=start)])
        z = self._transition_series[start - delay : n - delay]
        return y[start:], design, z, start

    def _split_moments(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
    ) -> (
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], float]
        | None
    ):
        """One regime's least squares and its Gaussian log-likelihood.

        Args:
            target: The regime's rows of the target block.
            design: The regime's rows of the design.

        Returns:
            ``(coef, resid, sigma_ml, llf)``, or ``None`` when the residual
            covariance is singular and the split must be skipped.
        """
        nobs, k = target.shape
        coef, resid = self._least_squares(target, design)
        sigma_ml = resid.T @ resid / nobs
        sign, logdet = np.linalg.slogdet(sigma_ml)
        if sign <= 0:
            return None
        llf = -0.5 * nobs * k * _LOG_2PI - 0.5 * nobs * float(logdet) - 0.5 * nobs * k
        return coef, resid, sigma_ml, float(llf)


class _ThresholdVectorAutoRegressionModel[R](_ObservedRegimeVectorModel[R]):
    r"""Specification and grid-search engine of a two-regime threshold VAR.

    The sum-of-squares surface is a step function of the threshold --
    piecewise constant, nowhere differentiable in it -- so the estimator is
    an exhaustive grid over trimmed quantiles of the transition variable,
    with regime-wise multivariate least squares at each candidate. The
    criterion is the total Gaussian log-likelihood with a separate innovation
    covariance per regime, which is the multivariate replacement for total
    SSR: it weights the equations by their own noise rather than letting the
    noisiest series choose the split, and it lets the covariance itself
    switch, which for financial-conditions regimes is half the point.

    The model is

    .. math::

       y_t = \begin{cases}
       c_L + \sum_{i=1}^{p} A_{L,i}\, y_{t-i} + u_t,
       \quad u_t \sim \mathcal{N}(0, \Sigma_L), & z_{t-d} \le r, \\
       c_U + \sum_{i=1}^{p} A_{U,i}\, y_{t-i} + u_t,
       \quad u_t \sim \mathcal{N}(0, \Sigma_U), & z_{t-d} > r .
       \end{cases}

    Args:
        endog: The observed panel.
        order: Autoregressive order within each regime.
        transition_variable: A variable name (self-exciting) or an aligned
            external series.
        delay: Threshold delay; ``None`` searches ``1..order`` jointly with
            the threshold, and is allowed only when self-exciting.
        trim: Fraction trimmed from each tail of the quantile grid, so that
            neither regime is estimated from a handful of extreme points.
        n_grid: Candidate thresholds per delay.
        trend: Deterministic terms per regime.
        names: One label per variable.

    Raises:
        SpecificationError: If the specification, ``trim`` or ``n_grid`` is
            invalid.
        DimensionError: If the sample cannot support two regimes.

    Note:
        A split is admissible when each regime has more observations than
        regressors. ``n_params`` counts both coefficient blocks, both
        covariances and the threshold, and the delay when it was searched.

    See Also:
        * :class:`~cultivars.multivariate.nonlinear.threshold.TVAR` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._VectorThresholdFit` --
          what ``_fit_regimes`` returns.
        * :class:`~cultivars_engine._internals._models._ThresholdModel` -- the
          univariate counterpart.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Two systems split
        at zero on the first variable's lag:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> low = np.array([[0.6, 0.0], [0.2, 0.3]])
        >>> high = np.array([[-0.3, 0.0], [0.0, 0.5]])
        >>> y = np.zeros((400, 2))
        >>> for t in range(1, 400):
        ...     below = y[t - 1, 0] <= 0.0
        ...     mean = [0.5, 0.0] + low @ y[t - 1] if below else [-0.5, 0.0] + high @ y[t - 1]
        ...     y[t] = mean + 0.5 * rng.standard_normal(2)

        >>> from cultivars_engine._internals._models import _ThresholdVectorAutoRegressionModel
        >>> class Model(_ThresholdVectorAutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_regimes()
        >>> fit = Model(y, order=1, transition_variable="y1").fit()
        >>> fit.delay, bool(abs(fit.threshold) < 0.1), fit.n_lower + fit.n_upper == fit.nobs
        (1, True, True)
        >>> bool(np.abs(fit.lower_coefficients[0] - low).max() < 0.2)
        True
        >>> fit.n_params, Model(y, order=2, transition_variable="y1").fit().n_params
        (19.0, 28.0)
    """

    __slots__ = ("_n_grid", "_trim")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        transition_variable: str | npt.ArrayLike,
        delay: int | None = None,
        trim: float = _DEFAULT_TRIM,
        n_grid: int = _DEFAULT_GRID,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(
            endog,
            order=order,
            transition_variable=transition_variable,
            delay=delay,
            trend=trend,
            names=names,
        )
        self._trim = _validate_open_interval(trim, "trim", low=0.0, high=0.5)
        self._n_grid = _validate_order(n_grid, "n_grid", minimum=1)

    def _fit_regimes(self) -> _VectorThresholdFit:
        """Fit both regimes and the split by exhaustive grid search.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorThresholdFit`.

        Raises:
            NumericalError: If no admissible split exists.
        """
        k = self.k_endog
        width = self.n_regressors
        min_regime = width + 1
        best_llf = -np.inf
        best: tuple[int, float] | None = None
        for d in self._delays:
            target, design, z, _ = self._regime_design(d)
            n_eff = target.shape[0]
            grid = np.quantile(z, np.linspace(self._trim, 1.0 - self._trim, self._n_grid))
            for r in np.unique(grid):
                lower = z <= r
                n_lo = int(lower.sum())
                if n_lo < min_regime or n_eff - n_lo < min_regime:
                    continue
                lo = self._split_moments(target[lower], design[lower])
                hi = self._split_moments(target[~lower], design[~lower])
                if lo is None or hi is None:
                    continue
                llf = lo[3] + hi[3]
                if llf > best_llf:
                    best_llf = llf
                    best = (d, float(r))
        if best is None:
            raise NumericalError(
                "threshold grid search found no admissible split; relax trim, "
                "shorten the order, or supply a longer sample."
            )
        d_star, r_star = best
        target, design, z, _ = self._regime_design(d_star)
        lower = z <= r_star
        lo = self._split_moments(target[lower], design[lower])
        hi = self._split_moments(target[~lower], design[~lower])
        assert lo is not None and hi is not None
        n_lo, n_hi = int(lower.sum()), int((~lower).sum())
        fitted = np.empty_like(target)
        fitted[lower] = design[lower] @ lo[0]
        fitted[~lower] = design[~lower] @ hi[0]
        offset = self._n_deterministic_columns
        return _VectorThresholdFit(
            delay=d_star,
            threshold=r_star,
            threshold_values=z,
            lower_coefficients=self._lag_blocks(lo[0]),
            upper_coefficients=self._lag_blocks(hi[0]),
            lower_deterministic=lo[0][:offset],
            upper_deterministic=hi[0][:offset],
            lower_sigma_u=lo[1].T @ lo[1] / max(n_lo - width, 1),
            upper_sigma_u=hi[1].T @ hi[1] / max(n_hi - width, 1),
            n_lower=n_lo,
            n_upper=n_hi,
            resid=target - fitted,
            fittedvalues=fitted,
            llf=lo[3] + hi[3],
            nobs=target.shape[0],
            # Two coefficient blocks, two covariances, the threshold, and the
            # delay when it is searched rather than stated.
            n_params=(2.0 * k * width + float(k * (k + 1)) + 1.0 + float(len(self._delays) > 1)),
        )


class _SmoothTransitionVectorAutoRegressionModel[R](_ObservedRegimeVectorModel[R]):
    r"""Specification and estimation engine of a smooth-transition VAR.

    Conditional on the transition speed and location the model is linear, so
    the regime coefficients are concentrated out by one multivariate solve
    and only ``(gamma, c)`` is searched, on the log-determinant criterion of
    :class:`~cultivars_engine._internals._objectives._VectorSmoothTransitionObjective`.

    The model is

    .. math::

       y_t = (1 - G_t)\, B_L^\top x_t + G_t\, B_U^\top x_t + u_t,
       \qquad u_t \sim \mathcal{N}(0, \Sigma_u),

    with :math:`x_t` the deterministic terms and the lags, and
    :math:`G_t \in [0, 1]` logistic or exponential in
    :math:`(z_{t-d} - c) / s`, where :math:`s` is the standard deviation of
    the transition variable. One covariance serves both regimes.

    Args:
        endog: The observed panel.
        order: Autoregressive order within each regime.
        transition_variable: A variable name (self-exciting) or an aligned
            external series.
        transition: ``"logistic"`` or ``"exponential"``.
        delay: Delay of the transition variable.
        trend: Deterministic terms per regime.
        names: One label per variable.

    Raises:
        SpecificationError: If the specification is malformed or ``transition``
            is not a recognized choice.
        DimensionError: If the sample cannot support two regimes.

    Warning:
        The search has no admissible region. On data with one regime it can
        end at a location that leaves a handful of observations on one side,
        with coefficients of no meaning for that side.

    See Also:
        * :class:`~cultivars.multivariate.nonlinear.smooth_transition.STVAR` --
          the public model.
        * :class:`~cultivars_engine._internals._fits._VectorSmoothTransitionFit`
          -- what ``_fit_regimes`` returns.
        * :class:`~cultivars_engine._internals._objectives._VectorSmoothTransitionObjective`
          -- the surface.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. On data with an
        abrupt split the location is recovered and the speed is large:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> low = np.array([[0.6, 0.0], [0.2, 0.3]])
        >>> high = np.array([[-0.3, 0.0], [0.0, 0.5]])
        >>> y = np.zeros((400, 2))
        >>> for t in range(1, 400):
        ...     below = y[t - 1, 0] <= 0.0
        ...     mean = [0.5, 0.0] + low @ y[t - 1] if below else [-0.5, 0.0] + high @ y[t - 1]
        ...     y[t] = mean + 0.5 * rng.standard_normal(2)

        >>> from cultivars_engine._internals._models import (
        ...     _SmoothTransitionVectorAutoRegressionModel,
        ... )
        >>> class Model(_SmoothTransitionVectorAutoRegressionModel[object]):
        ...     def fit(self):
        ...         return self._fit_regimes()
        >>> model = Model(y, order=1, transition_variable="y1")
        >>> model.transition, len(model._build_objective().seeds)
        ('logistic', 8)
        >>> fit = model.fit()
        >>> bool(abs(fit.threshold) < 0.1), bool(fit.gamma > 100.0), fit.n_params
        (True, True, 17.0)
    """

    __slots__ = ("_transition",)

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        transition_variable: str | npt.ArrayLike,
        transition: Transition = "logistic",
        delay: int = 1,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(
            endog,
            order=order,
            transition_variable=transition_variable,
            delay=delay,
            trend=trend,
            names=names,
        )
        self._transition: str = _validate_choice(transition, Transition, "transition")

    @property
    def transition(self) -> str:
        """The transition function family."""
        return self._transition

    def _build_objective(self) -> _VectorSmoothTransitionObjective:
        """Assemble the concentrated surface, seeded near the best hard split.

        Returns:
            The configured objective.

        Raises:
            NumericalError: If the transition variable has zero variance.
        """
        delay = self._delays[0]
        target, design, z, _ = self._regime_design(delay)
        scale = float(np.std(z))
        if scale == 0.0:
            raise NumericalError("the transition variable has zero variance.")
        width = design.shape[1]
        min_regime = width + 1
        n_eff = target.shape[0]
        c_seed = float(np.median(z))
        best_hard = -np.inf
        for candidate in np.quantile(z, np.linspace(0.15, 0.85, 50)):
            lower = z <= candidate
            n_lo = int(lower.sum())
            if n_lo < min_regime or n_eff - n_lo < min_regime:
                continue
            lo = self._split_moments(target[lower], design[lower])
            hi = self._split_moments(target[~lower], design[~lower])
            if lo is None or hi is None:
                continue
            if lo[3] + hi[3] > best_hard:
                best_hard, c_seed = lo[3] + hi[3], float(candidate)
        seeds = tuple(
            np.array([np.log(gamma0), c0])
            for c0 in (c_seed, float(np.median(z)))
            for gamma0 in (2.0, 5.0, 10.0, 25.0)
        )
        return _VectorSmoothTransitionObjective(
            target=target,
            design=design,
            z=z,
            scale=scale,
            transition=self._transition,
            seeds=seeds,
        )

    def _fit_regimes(self) -> _VectorSmoothTransitionFit:
        """Fit the transition by concentrated maximum likelihood.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorSmoothTransitionFit`.

        Raises:
            NumericalError: If the transition variable has zero variance or
                every start lands on a singular covariance.
        """
        k = self.k_endog
        delay = self._delays[0]
        objective = self._build_objective()
        parameters, logdet = _solve(objective)
        if not np.isfinite(logdet):
            raise NumericalError(
                "every start of the smooth-transition search produced a singular "
                "residual covariance; the regimes are not separable on this sample."
            )
        _, coef, resid = objective.concentrated(parameters)
        n_eff = objective.target.shape[0]
        width = objective.design.shape[1]
        offset = self._n_deterministic_columns
        llf = -0.5 * n_eff * k * _LOG_2PI - 0.5 * n_eff * logdet - 0.5 * n_eff * k
        return _VectorSmoothTransitionFit(
            delay=delay,
            threshold=parameters.threshold,
            threshold_values=objective.z,
            gamma=parameters.gamma,
            transition_scale=objective.scale,
            lower_coefficients=self._lag_blocks(coef[:width]),
            upper_coefficients=self._lag_blocks(coef[width:]),
            lower_deterministic=coef[:width][:offset],
            upper_deterministic=coef[width:][:offset],
            sigma_u=resid.T @ resid / max(n_eff - 2 * width, 1),
            resid=resid,
            fittedvalues=objective.target - resid,
            llf=float(llf),
            nobs=n_eff,
            n_params=2.0 * k * width + k * (k + 1) / 2.0 + 2.0,
        )


class _FunctionalCoefficientVectorAutoRegressionModel[R](_ObservedRegimeVectorModel[R]):
    r"""Specification and local-linear engine of a functional-coefficient VAR.

    Subclassing :class:`_ObservedRegimeVectorModel` is deliberate: what that
    base actually contributes is the observed-transition-driver surface --
    the named-or-external state variable, its delay, and the aligned design
    construction -- and this model is the nonparametric limit of the family
    built on it. A threshold VAR gives every state value one of two systems
    and a smooth-transition VAR a blend of two anchors; here every state
    value gets its own system, with smoothness in the state the only
    restriction. Nothing regime-shaped is inherited beyond the driver.

    Estimation is local-linear kernel regression (Cai, Fan & Yao 2000): at
    each evaluation point the coefficients and their state-derivatives are
    solved from one Epanechnikov-weighted least squares on the augmented
    design :math:`[x_t,\; x_t (z_t - u)]`, all equations sharing the weights. The
    bandwidth -- the model's one tuning constant -- is chosen by exact
    leave-one-out cross-validation unless the caller states it.

    The model is

    .. math::

       y_t = B(z_{t-d})^\top x_t + u_t,

    with :math:`x_t` the deterministic terms and the lags and
    :math:`B(\cdot)` a smooth matrix-valued function of the state.

    Args:
        endog: The observed panel.
        order: Autoregressive order, at least one.
        transition_variable: A variable name from ``names`` (the state is
            that variable's own lag) or an aligned external series.
        delay: Delay of the state variable. Defaults to one; there is no
            delay search here, because the bandwidth is this model's tuning
            axis and searching both would let the smoother trade one against
            the other invisibly.
        trend: Deterministic terms.
        names: One label per variable.

    Raises:
        SpecificationError: If the specification is malformed.
        DimensionError: If the sample cannot support local-linear fits.

    Warning:
        When the state is itself a regressor -- a self-exciting model with a
        constant and a delay no longer than the order -- the intercept curve
        and the curve of the state's own coefficient are not separately
        identified: only :math:`c(u) + a(u)\, u` is. The two reported curves
        follow from fitting the intercept locally constant, and the
        own-coefficient curve then equals the true one plus the derivative of
        the true intercept. The reported standard errors do not reflect this.
        The other curves are unaffected.

    See Also:
        * :class:`~cultivars.multivariate.nonlinear.functional_coefficient.FunctionalCoefficientVAR`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._VectorFunctionalFit` --
          what ``_fit_functional`` returns.

    References:
        Cai, Z., Fan, J. and Yao, Q. (2000). Functional-coefficient regression
        models for nonlinear time series. *Journal of the American Statistical
        Association*, 95(451), 941-956.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. With an external
        state and constant true coefficients, the curves are flat within their
        standard errors:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import (
        ...     _FunctionalCoefficientVectorAutoRegressionModel,
        ... )
        >>> class Model(_FunctionalCoefficientVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_functional(**controls)
        >>> rng = np.random.default_rng(1)
        >>> state = rng.standard_normal(400)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((400, 2))
        >>> for t in range(1, 400):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)
        >>> model = Model(y, order=1, transition_variable=state, delay=1)
        >>> model._state_in_design
        False
        >>> fit = model.fit(bandwidth=None, n_grid=7, trim=0.05)
        >>> fit.curves.shape, fit.bandwidth_searched
        ((7, 3, 2), True)
        >>> own = fit.curves[:, 1, 0]
        >>> bool(np.all(np.abs(own - 0.5) < 3.0 * fit.curve_se[:, 1, 0]))
        True
        >>> Model(y, order=1, transition_variable="y1")._state_in_design
        True
    """

    __slots__ = ()

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        transition_variable: str | npt.ArrayLike,
        delay: int = 1,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the linear and driver specification, then the sample length."""
        super().__init__(
            endog,
            order=order,
            transition_variable=transition_variable,
            delay=delay,
            trend=trend,
            names=names,
        )
        n_eff = self._endog.shape[0] - max(self._order, delay)
        need = 3 * 2 * self.n_regressors
        if n_eff < need:
            raise DimensionError(
                f"an effective sample of {n_eff} rows is too short for "
                f"local-linear estimation with {2 * self.n_regressors} "
                f"coefficients per window; it needs at least {need}."
            )

    @staticmethod
    def _epanechnikov(scaled: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""The Epanechnikov kernel on already-bandwidth-scaled distances.

        Args:
            scaled: Distances divided by the bandwidth.

        Returns:
            :math:`0.75\, (1 - u^2)` where :math:`|u| < 1` and zero elsewhere.
        """
        return np.where(np.abs(scaled) < 1.0, 0.75 * (1.0 - scaled**2), 0.0)

    @property
    def _state_in_design(self) -> bool:
        """Whether the state variable is exactly a column of the design.

        True for a self-exciting model whose delay does not exceed the
        order: the state :math:`z_t` is then the design's own lag column
        ``name.L{delay}``, and the intercept's local-linear interaction
        ``1 * (z - u) = name.L{delay} - u`` is *exactly* collinear with the
        design. This is a structural fact about the model, not a numerical
        accident -- with the state among the regressors, the intercept
        function and the state's own coefficient function are only jointly
        identified at first order -- so the redundant regressor is dropped
        by construction rather than left to a pseudoinverse to resolve
        silently.
        """
        return (
            self._n_deterministic_columns > 0
            and self.self_exciting
            and self._delays[0] <= self._order
        )

    def _interaction_columns(self, design: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The design columns whose state-derivatives are identified.

        The intercept column is excluded when the state is a design column
        (see :attr:`_state_in_design`); its coefficient is then fitted
        local-constant while every other coefficient stays local-linear.

        Args:
            design: The regressor matrix.

        Returns:
            The design without its first column when the state variable is
            itself a design column, otherwise the design unchanged.
        """
        return design[:, 1:] if self._state_in_design else design

    def _local_fit(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        interactions: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
        u: float,
        bandwidth: float,
    ) -> (
        tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
        | None
    ):
        """One local-linear weighted least squares, at one evaluation point.

        Args:
            target: The ``(n, k)`` target block.
            design: The ``(n, w)`` linear design.
            interactions: The design columns given state-derivatives, from
                :meth:`_interaction_columns`.
            z: The aligned state values.
            u: Evaluation point.
            bandwidth: Kernel bandwidth.

        Returns:
            ``(coef, gram, weights, augmented)`` -- the coefficients with
            the ``w`` levels leading, the weighted Gram matrix, the kernel
            weights, and the augmented design -- or ``None`` when the window
            holds too few points to identify the local system, or holds them
            in a numerically degenerate arrangement.
        """
        weights = self._epanechnikov((z - u) / bandwidth)
        width = design.shape[1] + interactions.shape[1]
        if int(np.count_nonzero(weights)) <= width:
            return None
        augmented = np.column_stack([design, interactions * (z - u)[:, None]])
        weighted = augmented * weights[:, None]
        gram = weighted.T @ augmented
        eigenvalues = np.linalg.eigvalsh(gram)
        if eigenvalues[0] <= 1e-9 * max(float(eigenvalues[-1]), _TINY):
            return None
        coef = np.linalg.solve(gram, weighted.T @ target)
        return coef, gram, weights, augmented

    def _cross_validation_score(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        interactions: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
        scored: npt.NDArray[np.bool_],
        bandwidth: float,
    ) -> float:
        r"""Exact leave-one-out squared error of one candidate bandwidth.

        The deletion residual is computed from the full-sample local fit via
        the smoother diagonal, :math:`(y_t - \hat{y}_t) / (1 - H_{tt})` -- exact for a
        linear smoother, so no refit per left-out point is needed. Only the
        ``scored`` points -- those inside the trimmed state range, where the
        curves will actually be read -- enter the criterion, so an isolated
        extreme state neither vetoes every candidate nor drags the selection
        toward the oversmoothing that lone point would demand.

        Args:
            target: The ``(n, k)`` target block.
            design: The ``(n, w)`` linear design.
            interactions: The design columns given state-derivatives.
            z: The aligned state values.
            scored: Which observations enter the criterion.
            bandwidth: Candidate bandwidth.

        Returns:
            The summed squared deletion residuals over the scored points, or
            ``inf`` when any scored local system is unidentified or
            interpolates its own point.
        """
        total = 0.0
        for t in range(target.shape[0]):
            if not scored[t]:
                continue
            out = self._local_fit(target, design, interactions, z, float(z[t]), bandwidth)
            if out is None:
                return float("inf")
            coef, gram, weights, augmented = out
            row = augmented[t]
            try:
                leverage = float(weights[t] * (row @ np.linalg.solve(gram, row)))
            except np.linalg.LinAlgError:
                return float("inf")
            if leverage >= 1.0 - 1e-8:
                return float("inf")
            deletion = (target[t] - row @ coef) / (1.0 - leverage)
            total += float(deletion @ deletion)
        return total

    def _fit_functional(
        self,
        *,
        bandwidth: float | None,
        n_grid: int,
        trim: float,
    ) -> _VectorFunctionalFit:
        """Estimate the coefficient curves, selecting the bandwidth if unstated.

        Args:
            bandwidth: Kernel bandwidth in the state variable's units, or
                ``None`` to select by leave-one-out cross-validation on a
                grid around the Silverman-scaled rule of thumb.
            n_grid: Evaluation points for the reported curves.
            trim: Quantile trimmed from each end of the state range before
                the curve grid is laid down, so the curves are not read into
                regions the kernel cannot populate.

        Everything local is anchored to the trimmed state range: the
        curves are evaluated on it, the cross-validation criterion is scored
        on it, and observations whose state falls outside it -- or whose
        window is degenerate -- take the nearest estimated system for their
        fitted value rather than vetoing the whole fit, which is what one
        isolated state excursion would otherwise do at any honest bandwidth.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorFunctionalFit`.

        Raises:
            SpecificationError: If the grid or trim is malformed, or a
                stated bandwidth is not positive.
            NumericalError: If no candidate bandwidth identifies every local
                system on the trimmed range, or the stated one does not.
        """
        if n_grid < 2:
            raise SpecificationError(f"n_grid must be at least 2; got {n_grid}.")
        if not 0.0 <= trim < 0.5:
            raise SpecificationError(f"trim must lie in [0, 0.5); got {trim}.")
        delay = self._delays[0]
        target, design, z, _ = self._regime_design(delay)
        interactions = self._interaction_columns(design)
        n_eff, k = target.shape
        width = design.shape[1]
        low, high = (float(q) for q in np.quantile(z, (trim, 1.0 - trim)))
        scored = (z >= low) & (z <= high)
        searched = bandwidth is None
        if bandwidth is None:
            rule = 2.34 * float(np.std(z)) * n_eff ** (-0.2)
            candidates = rule * np.geomspace(0.3, 3.0, 13)
            scores = [
                self._cross_validation_score(target, design, interactions, z, scored, float(h))
                for h in candidates
            ]
            best = int(np.argmin(scores))
            if not np.isfinite(scores[best]):
                raise NumericalError(
                    "no candidate bandwidth identified every local system on "
                    "the trimmed state range; the state variable is too "
                    "sparse for local-linear estimation at this order. State "
                    "a larger bandwidth."
                )
            bandwidth = float(candidates[best])
        elif bandwidth <= 0.0:
            raise SpecificationError(f"bandwidth must be positive; got {bandwidth}.")
        grid = np.linspace(low, high, n_grid)
        curves = np.empty((n_grid, width, k))
        curve_se = np.empty((n_grid, width, k))
        for g, u in enumerate(grid):
            out = self._local_fit(target, design, interactions, z, float(u), bandwidth)
            if out is None:
                raise NumericalError(
                    f"the local system at state value {u:.6g} is unidentified "
                    f"at bandwidth {bandwidth:.6g}; widen the bandwidth or "
                    "raise trim."
                )  # inside the trimmed range, so this is a genuine gap
            coef, gram, weights, augmented = out
            curves[g] = coef[:width]
            inverse = np.linalg.inv(gram)
            core = inverse @ (augmented.T @ (augmented * (weights**2)[:, None])) @ inverse
            local_resid = target - augmented @ coef
            variance = (weights[:, None] * local_resid**2).sum(axis=0) / weights.sum()
            curve_se[g] = np.sqrt(np.outer(np.maximum(np.diag(core)[:width], 0.0), variance))
        fitted = np.empty_like(target)
        effective = 0.0
        for t in range(n_eff):
            out = (
                self._local_fit(target, design, interactions, z, float(z[t]), bandwidth)
                if scored[t]
                else None
            )
            if out is None:
                position = int(np.clip(np.searchsorted(grid, z[t]), 1, n_grid - 1))
                left, right = grid[position - 1], grid[position]
                share = float(np.clip((z[t] - left) / (right - left), 0.0, 1.0))
                blended = (1.0 - share) * curves[position - 1] + share * curves[position]
                fitted[t] = design[t] @ blended
                continue
            coef, gram, weights, augmented = out
            row = augmented[t]
            fitted[t] = row @ coef
            effective += float(weights[t] * (row @ np.linalg.solve(gram, row)))
        resid = target - fitted
        dof = max(n_eff - effective, 1.0)
        return _VectorFunctionalFit(
            delay=delay,
            state_values=z,
            grid=grid,
            curves=curves,
            curve_se=curve_se,
            bandwidth=float(bandwidth),
            bandwidth_searched=searched,
            effective_params=effective,
            sigma_u=resid.T @ resid / dof,
            resid=resid,
            fittedvalues=fitted,
            nobs=n_eff,
        )


class _QuantileVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Specification and estimation engine of a quantile VAR.

    Each equation's coefficient vector minimizes the check loss at each
    requested quantile level -- an exact linear program (Koenker & Bassett
    1978), solved by HiGHS in its standard primal form: split the residual
    into its positive and negative parts, price them at :math:`\tau` and
    :math:`1 - \tau`, and constrain :math:`X \beta + u - v = y`. Equations
    share one design and separate at estimation because the check loss is
    additive across them; quantile levels separate for the same reason, so
    the fit is ``k * Q`` independent programs over one design.

    For equation :math:`i` and level :math:`\tau` the estimate is

    .. math::

       \hat\beta_i(\tau) = \arg\min_{\beta} \sum_t \rho_\tau
       \bigl( y_{i,t} - x_t^\top \beta \bigr),
       \qquad \rho_\tau(u) = u\, \bigl( \tau - \mathbf{1}\{u < 0\} \bigr).

    Args:
        endog: The observed panel.
        order: Autoregressive order.
        trend: Deterministic terms.
        names: One label per variable.

    Raises:
        SpecificationError: If the specification is malformed.
        DimensionError: If the sample cannot support the specification.

    Note:
        The levels are estimated independently, so nothing stops two fitted
        quantiles of one equation from crossing. The record's
        ``loss_location`` is the check loss of the unconditional sample
        quantile, the benchmark a pseudo-:math:`R^1` is taken against.

    See Also:
        * :class:`~cultivars.multivariate.nonlinear.quantile.QVAR` -- the public
          model.
        * :class:`~cultivars_engine._internals._fits._VectorQuantileFit` -- what
          ``_fit_quantile`` returns.

    References:
        Koenker, R. and Bassett, G. (1978). Regression quantiles.
        *Econometrica*, 46(1), 33-50.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The levels are
        sorted, about a tenth of the residuals fall below the first, and the
        regression beats the unconditional quantile:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((300, 2))
        >>> for t in range(1, 300):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)

        >>> from cultivars_engine._internals._models import _QuantileVectorAutoRegressionModel
        >>> class Model(_QuantileVectorAutoRegressionModel[object]):
        ...     def fit(self, quantiles):
        ...         return self._fit_quantile(quantiles)
        >>> fit = Model(y, order=1).fit((0.9, 0.1, 0.5))
        >>> fit.quantiles, fit.coefficient_stacks.shape
        ((0.1, 0.5, 0.9), (3, 1, 2, 2))
        >>> below = (fit.resid[0] < 0).mean(axis=0)
        >>> bool(np.all(np.abs(below - 0.1) < 0.02)), bool(np.all(fit.loss < fit.loss_location))
        (True, True)
        >>> Model(y, order=1).fit((0.5, 0.5))
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: quantiles must be distinct; got (0.5, 0.5).
    """

    __slots__ = ()

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the linear specification, without the prior surface.

        A quantile VAR is re-specified here rather than inherited verbatim
        because the base's shrinkage prior is a Gaussian belief about
        conditional-mean coefficients; it has no meaning for a check-loss
        program, so the surface refuses it by not offering it.
        """
        super().__init__(endog, order=order, trend=trend, names=names)

    @staticmethod
    def _check_loss(resid: npt.NDArray[np.float64], quantile: float) -> npt.NDArray[np.float64]:
        """Total check loss per column of a residual block.

        Args:
            resid: Residuals, one column per equation.
            quantile: The quantile level, in ``(0, 1)``.

        Returns:
            The summed check loss of each column.
        """
        return np.where(resid >= 0.0, quantile * resid, (quantile - 1.0) * resid).sum(axis=0)

    @staticmethod
    def _quantile_regression(
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        quantile: float,
    ) -> npt.NDArray[np.float64]:
        """One equation's exact quantile regression, as a linear program.

        Args:
            target: The ``(n,)`` regressand.
            design: The ``(n, w)`` regressor matrix.
            quantile: The quantile level, strictly inside ``(0, 1)``.

        Returns:
            The ``(w,)`` coefficient vector.

        Raises:
            NumericalError: If the program does not solve to optimality.
        """
        n, width = design.shape
        cost = np.concatenate([np.zeros(width), np.full(n, quantile), np.full(n, 1.0 - quantile)])
        identity = sps.eye_array(n, format="csc")
        equality = sps.hstack([sps.csc_array(design), identity, -identity], format="csc")
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * width + [(0.0, None)] * (
            2 * n
        )
        # HiGHS accepts a sparse A_eq at runtime (scipy documents this); the
        # published stubs admit only dense inputs, so the cast records a stub
        # gap, not a type weakening -- densifying here would cost O(n^2)
        # memory for a constraint matrix that is (w + 2) / (w + 2n) dense.
        solution = linprog(
            cost,
            A_eq=cast("npt.NDArray[np.float64]", equality),
            b_eq=target,
            bounds=bounds,
            method="highs",
        )
        if not solution.success or solution.x is None:
            raise NumericalError(
                f"the quantile regression program at tau={quantile} did not "
                f"solve to optimality: {solution.message}"
            )
        return np.asarray(solution.x[:width], dtype=np.float64)

    def _fit_quantile(self, quantiles: Sequence[float]) -> _VectorQuantileFit:
        """Estimate every equation at every requested quantile level.

        Args:
            quantiles: Distinct quantile levels, each strictly inside
                ``(0, 1)``.

        Returns:
            The packed
            :class:`~cultivars_engine._internals._fits._VectorQuantileFit`,
            quantiles ascending.

        Raises:
            SpecificationError: If the levels are empty, repeated, or
                outside the open unit interval.
            NumericalError: If any program does not solve.
        """
        raw = tuple(
            _validate_open_interval(float(q), "quantiles", low=0.0, high=1.0) for q in quantiles
        )
        if not raw:
            raise SpecificationError("quantiles must name at least one level.")
        if len(set(raw)) != len(raw):
            raise SpecificationError(f"quantiles must be distinct; got {raw}.")
        taus = tuple(sorted(raw))
        target, design, n_eff = self._design()
        k, width, offset = self.k_endog, self.n_regressors, self._n_deterministic_columns
        n_taus = len(taus)
        stacks = np.empty((n_taus, self._order, k, k))
        deterministics = np.empty((n_taus, offset, k))
        fitted = np.empty((n_taus, n_eff, k))
        loss = np.empty((n_taus, k))
        loss_location = np.empty((n_taus, k))
        for qi, tau in enumerate(taus):
            coef = np.empty((width, k))
            for i in range(k):
                coef[:, i] = self._quantile_regression(target[:, i], design, tau)
            fitted[qi] = design @ coef
            stacks[qi] = self._lag_blocks(coef)
            deterministics[qi] = coef[:offset]
            loss[qi] = self._check_loss(target - fitted[qi], tau)
            location = np.quantile(target, tau, axis=0)
            loss_location[qi] = self._check_loss(target - location, tau)
        return _VectorQuantileFit(
            quantiles=taus,
            coefficient_stacks=stacks,
            deterministics=deterministics,
            fittedvalues=fitted,
            resid=target[None] - fitted,
            loss=loss,
            loss_location=loss_location,
            nobs=n_eff,
        )


class _GibbsBayesianVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Estimation engine of the non-conjugate Gibbs-sampled BVAR.

    The coefficient prior here is stated *independently* of the innovation
    covariance -- the independent Normal-Wishart pairing -- which is what
    admits every prior the conjugate model must refuse: Litterman's
    cross-equation weight, and the adaptive shrinkage hierarchies whose
    variances are latent states rather than constants. The price is paid
    honestly. The posterior is reached by Gibbs sampling instead of exactly
    -- coefficients given covariance by one *joint* generalized-least-squares
    draw across all equations (exact, ordering-free), covariance given
    coefficients by inverse-Wishart, and, for an adaptive prior, its scale
    hierarchy by its own exact conditionals. The evidence has no closed
    form under this prior; ``_marginal_likelihood`` estimates it by Chib's
    identity for a static prior without dummy observations, and refuses
    otherwise.

    The joint coefficient draw factorizes nothing, so each sweep costs a
    Cholesky of the ``(k * w, k * w)`` conditional precision. That is the
    known cost of exactness at this generality (the corrigendum literature
    is the cautionary tale for shortcuts), and it bounds the comfortable
    system size well below the conjugate model's.

    Dummy-observation rows from a static prior are stacked under the sample
    and weighted by :math:`\Sigma` like any other row, which is exactly the
    conjugate model's treatment; adaptive priors state no dummies by
    construction.

    With :math:`b = \operatorname{vec}(B)` and prior
    :math:`b \sim \mathcal{N}(\underline b, \underline V)`,
    :math:`\Sigma \sim \mathcal{IW}(\underline S, k + 2)`, the two
    conditionals are

    .. math::

       b \mid \Sigma, y &\sim \mathcal{N} \bigl( \bar V\, [(\Sigma^{-1}
       \otimes X^\top) \operatorname{vec}(Y) + \underline V^{-1}
       \underline b],\; \bar V \bigr),
       \qquad \bar V = \bigl( \Sigma^{-1} \otimes X^\top X
       + \underline V^{-1} \bigr)^{-1},

       \Sigma \mid b, y &\sim \mathcal{IW} \bigl( \underline S
       + U^\top U,\; k + 2 + T \bigr),

    with :math:`\underline S` the diagonal matrix of squared residual
    scales of univariate autoregressions.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.gibbs.GibbsBVAR` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._VectorGibbsFit` -- what
          ``_fit_gibbs`` returns.
        * :class:`~cultivars_engine._internals._priors._AdaptivePrior` -- the
          hierarchies with a scale layer.
        * :func:`~cultivars_engine._core._estimators._chib_independent_normal_wishart`
          -- the evidence estimator.

    References:
        Chib, S. (1995). Marginal likelihood from the Gibbs output. *Journal
        of the American Statistical Association*, 90(432), 1313-1321.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Any prior stated
        as a mean and a finite variance can be sampled under:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((300, 2))
        >>> for t in range(1, 300):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)

        >>> from cultivars_engine._internals._priors import _Prior
        >>> class Ridge(_Prior):
        ...     def coefficient_mean(self, context):
        ...         return np.zeros((context.width, context.k_endog))
        ...
        ...     def coefficient_variance(self, context):
        ...         return np.full((context.width, context.k_endog), 0.25)
        ...
        ...     def _label(self):
        ...         return "ridge"

        >>> from cultivars_engine._internals._models import (
        ...     _GibbsBayesianVectorAutoRegressionModel,
        ... )
        >>> class Model(_GibbsBayesianVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_gibbs(**controls)
        >>> model = Model(y, order=1, prior=Ridge())
        >>> fit = model.fit(n_draws=600, n_burn=100, thin=1, seed=0)
        >>> fit.beta_draws.shape, fit.sigma_draws.shape, fit.n_dummy
        ((500, 3, 2), (500, 2, 2), 0)
        >>> bool(np.abs(fit.coefficient_stack[0] - lag).max() < 0.2)
        True
        >>> evidence = model._marginal_likelihood(fit.beta_draws, fit.sigma_draws, source="doc")
        >>> evidence.method, bool(evidence.mcse < 0.05)
        ('chib', True)
        >>> model.prior_replications(5, seed=0).shape == (5, *model.observed.shape)
        True
        >>> Model(y, order=1).fit(n_draws=10, n_burn=2, thin=1, seed=0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a Bayesian VAR needs a proper prior; ...
    """

    __slots__ = ()

    def _gibbs_static_inputs(
        self, context: _PriorContext
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Validate a static prior and return its moments and dummy rows.

        Args:
            context: The sample facts the prior is evaluated at.

        Returns:
            ``(mean, variance, dummy_target, dummy_design)``.

        Raises:
            SpecificationError: If the prior is improper or mixes an
                adaptive component into a composition.
        """
        prior = self._prior
        if any(isinstance(part, _AdaptivePrior) for part in prior._components()):
            raise SpecificationError(
                "adaptive shrinkage priors do not compose: a composition has "
                "no scale conditionals to sample. Pass the adaptive prior "
                "alone, or compose only moment-and-dummy priors."
            )
        variance = prior.coefficient_variance(context)
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
            raise SpecificationError(
                "the prior leaves some coefficient variances infinite or "
                "non-positive, so it is improper and has no posterior to "
                "sample from; give every coefficient a finite prior variance."
            )
        dummy_target, dummy_design = prior.dummy_observations(context)
        return prior.coefficient_mean(context), variance, dummy_target, dummy_design

    @property
    def observed(self) -> npt.NDArray[np.float64]:
        """The effective sample a replication is shaped like, ``(nobs, k)``."""
        return np.asarray(self._endog[self._order :], dtype=np.float64)

    def prior_replications(
        self,
        n_replications: int = 200,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        r"""Data sets the independent Normal-Wishart prior generates.

        Each replication draws :math:`\Sigma` from its inverse-Wishart prior and
        every coefficient from its own Gaussian, independently of
        :math:`\Sigma`, then simulates the sample from the observed presample.

        Args:
            n_replications: Replicated data sets.
            seed: Seed or generator.

        Returns:
            An array of shape ``(n_replications, nobs, k)`` aligned with
            ``observed``.

        Raises:
            SpecificationError: If the count is not positive, or the prior
                is adaptive or states dummy observations. An adaptive
                prior's coefficient variances are latent states with no
                marginal prior to draw from in closed form; dummy rows
                under an independent prior couple the coefficients to the
                covariance through pseudo-data, so the effective prior has
                no direct sampler. The conjugate BVAR folds dummy rows into
                its prior exactly and replicates them.
        """
        if n_replications < 1:
            raise SpecificationError(f"n_replications must be positive; got {n_replications}.")
        prior = self._prior
        if not prior._components():
            raise SpecificationError(
                "a Bayesian VAR needs a proper prior; construct with "
                "prior=IndependentNormalWishartPrior(...) or a composition."
            )
        if isinstance(prior, _AdaptivePrior):
            raise SpecificationError(
                "prior replications are not offered under an adaptive shrinkage prior: its "
                "coefficient variances are latent states whose marginal prior has no closed "
                "form to draw from. State the prior as IndependentNormalWishartPrior to check it."
            )
        context = self._prior_context()
        mean, variance, dummy_target, _ = self._gibbs_static_inputs(context)
        if dummy_target.shape[0]:
            raise SpecificationError(
                "prior replications are not offered when an independent prior states dummy "
                "observations: the pseudo-data couple the coefficients to the covariance and "
                "the effective prior has no direct sampler. Use the conjugate BVAR, which "
                "folds the dummy rows into its prior exactly."
            )
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        k, p = self.k_endog, self._order
        scale0 = np.diag(context.scales**2)
        n_eff = self._endog.shape[0] - p
        out = np.empty((n_replications, n_eff, k))
        sd = np.sqrt(variance)
        for r in range(n_replications):
            sigma = _draw_inverse_wishart(scale0, float(k + 2), rng)
            beta = mean + sd * rng.standard_normal(mean.shape)
            chol = np.linalg.cholesky(sigma)
            noise = np.asarray(rng.standard_normal((n_eff, k)) @ chol.T, dtype=np.float64)
            out[r] = _simulate_vector_autoregression(
                beta, noise, order=p, trend=self._trend, presample=self._endog[:p], start=p + 1
            )
        return out

    def _fit_gibbs(
        self,
        *,
        n_draws: int,
        n_burn: int,
        thin: int,
        seed: int | np.random.Generator | None,
    ) -> _VectorGibbsFit:
        """Gibbs over coefficients, covariance, and any adaptive scale layer.

        Args:
            n_draws: Total sampler iterations.
            n_burn: Burn-in iterations discarded.
            thin: Keep every ``thin``-th post-burn draw.
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorGibbsFit`.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent or
                the prior is unusable.
            NumericalError: If a conditional draw collapses.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        prior = self._prior
        if not prior._components():
            raise SpecificationError(
                "a Bayesian VAR needs a proper prior; construct with "
                "prior=IndependentNormalWishartPrior(...), an adaptive "
                "shrinkage prior, or a composition -- an improper prior has "
                "no posterior to sample from."
            )
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        target, design, n_eff = self._design()
        context = self._prior_context()
        k, width = self.k_endog, self.n_regressors
        adaptive = prior if isinstance(prior, _AdaptivePrior) else None
        if adaptive is not None:
            gram_raw = design.T @ design
            ridge = 1e-8 * float(np.trace(gram_raw)) / width
            inverse = np.linalg.inv(gram_raw + ridge * np.eye(width))
            reference = (
                np.sqrt(np.maximum(np.diag(inverse), 0.0))[:, None] * context.scales[None, :]
            )
            ratio = adaptive._unit_ratio(context)
            state = adaptive._initial_scales(context, reference)
            mean = adaptive.coefficient_mean(context)
            variance = adaptive._scale_variance(state, context)
            dummy_target = np.zeros((0, k), dtype=np.float64)
            dummy_design = np.zeros((0, width), dtype=np.float64)
        else:
            mean, variance, dummy_target, dummy_design = self._gibbs_static_inputs(context)
            ratio = np.ones((width, k), dtype=np.float64)
            state = {}
        n_dummy = int(dummy_target.shape[0])
        if n_dummy:
            full_target = np.vstack([target, dummy_target])
            full_design = np.vstack([design, dummy_design])
        else:
            full_target, full_design = target, design
        n_samp = n_eff + n_dummy
        gram = full_design.T @ full_design
        moment = full_design.T @ full_target
        scale0 = np.diag(context.scales**2)
        df0 = float(k + 2)
        sigma = scale0.copy()
        mean_vector = mean.T.ravel()
        keep = (n_draws - n_burn + thin - 1) // thin
        beta_kept = np.empty((keep, width, k))
        sigma_kept = np.empty((keep, k, k))
        tracked_sum = np.zeros((width, k))
        kept = 0
        for iteration in range(n_draws):
            precision_vector = (1.0 / variance).T.ravel()
            sigma_inv = np.linalg.inv(sigma)
            big = np.kron(sigma_inv, gram)
            big[np.diag_indices_from(big)] += precision_vector
            rhs = (sigma_inv @ moment.T).ravel() + precision_vector * mean_vector
            try:
                chol = np.linalg.cholesky(big)
            except np.linalg.LinAlgError as error:
                raise NumericalError(
                    "the joint coefficient conditional lost positive "
                    "definiteness; the sampler has collapsed."
                ) from error
            solution = np.linalg.solve(big, rhs)
            shock = np.asarray(rng.standard_normal(k * width), dtype=np.float64)
            beta = (solution + np.linalg.solve(chol.T, shock)).reshape(k, width).T
            resid_all = full_target - full_design @ beta
            sigma = _draw_inverse_wishart(scale0 + resid_all.T @ resid_all, df0 + n_samp, rng)
            if adaptive is not None:
                state = adaptive._draw_scales(beta / ratio, context, rng, state)
                variance = adaptive._scale_variance(state, context)
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                beta_kept[kept] = beta
                sigma_kept[kept] = sigma
                if adaptive is not None:
                    tracked_sum += adaptive._tracked(state, context)
                kept += 1
        beta_mean = beta_kept.mean(axis=0)
        fitted = design @ beta_mean
        if adaptive is not None:
            shrinkage = tracked_sum / keep
            shrinkage_label = adaptive._tracked_label()
        else:
            shrinkage = np.zeros((0, 0), dtype=np.float64)
            shrinkage_label = ""
        return _VectorGibbsFit(
            coefficient_stack=self._lag_blocks(beta_mean),
            deterministic=beta_mean[: self._n_deterministic_columns],
            beta_mean=beta_mean,
            sigma_u=sigma_kept.mean(axis=0),
            beta_draws=beta_kept,
            sigma_draws=sigma_kept,
            shrinkage=shrinkage,
            shrinkage_label=shrinkage_label,
            resid=target - fitted,
            fittedvalues=fitted,
            nobs=n_eff,
            n_dummy=n_dummy,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )

    def _marginal_likelihood(
        self,
        beta_draws: npt.NDArray[np.float64],
        sigma_draws: npt.NDArray[np.float64],
        *,
        source: str,
    ) -> _MarginalLikelihoodSelection:
        """Chib's (1995) log marginal likelihood from the two-block Gibbs output.

        Args:
            beta_draws: ``(S, w, k)`` kept coefficient draws.
            sigma_draws: ``(S, k, k)`` kept covariance draws.
            source: Label for the record.

        Returns:
            The record, with the Monte Carlo error of the one simulated
            ordinate.

        Raises:
            SpecificationError: If the prior is adaptive (a third Gibbs block
                whose ordinate needs reduced runs) or contributes dummy
                observations (which enter the sampler as data, so the
                sample's own evidence is not what the two-block identity
                yields).
        """
        prior = self._prior
        if any(isinstance(part, _AdaptivePrior) for part in prior._components()):
            raise SpecificationError(
                "Chib's estimator here covers the two-block sampler over coefficients and "
                "covariance; an adaptive shrinkage prior adds a scale block whose posterior "
                "ordinate needs reduced Gibbs runs, which are not implemented. Compare "
                "adaptive priors by out-of-sample predictive score instead."
            )
        context = self._prior_context()
        mean, variance, dummy_target, _ = self._gibbs_static_inputs(context)
        if dummy_target.shape[0]:
            raise SpecificationError(
                "the prior contributes dummy observations, which the sampler treats as data; "
                "the two-block identity then yields the evidence of the augmented sample, not "
                "of the actual one. Use the conjugate BVAR, whose closed form handles dummy "
                "observations, or a moment-only prior here."
            )
        target, design, n_eff = self._design()
        log_ml, mcse = _chib_independent_normal_wishart(
            target,
            design,
            beta_draws,
            sigma_draws,
            prior_mean=mean,
            prior_variance=variance,
            prior_scale=np.diag(context.scales**2),
            prior_df=float(self.k_endog + 2),
        )
        return _MarginalLikelihoodSelection(
            log_value=log_ml,
            mcse=mcse,
            method="chib",
            n_draws=int(beta_draws.shape[0]),
            source=source,
            nobs=int(n_eff),
            notes=(
                "Chib (1995) at the posterior mean: the covariance ordinate is averaged over "
                "the coefficient draws, the coefficient ordinate is exact. Trustworthy only "
                "if the chain has converged; check convergence() first.",
            ),
        )


class _SparseVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Estimation engine of the penalized (sparse) VAR family.

    One solver serves five penalties. The lasso and the lag-group penalty
    are solved directly by accelerated proximal gradient on the whole
    coefficient matrix at once; the adaptive lasso reweights from a ridge
    pilot; SCAD and MCP are solved by local linear approximation (Zou & Li
    2008) -- a short sequence of weighted lasso solves whose weights are the
    nonconvex penalty's derivative at the current solution, which is the
    standard route to their oracle behavior without nonconvex optimization
    folklore. Deterministic terms are never penalized, and both the design
    and the targets are standardized internally so one penalty level means
    the same thing in every equation.

    The penalty level, when unstated, is chosen by rolling-origin one-step
    forecast cross-validation with refitting at every origin (the
    Nicholson-Matteson-Bien scheme): genuine out-of-sample errors, warm
    starts along the path keeping the cost civil.

    On the standardized design and targets the estimate solves

    .. math::

       \min_{B}\; \frac{1}{2T} \lVert Y - X B \rVert_F^2
       + \lambda \sum_{j,i} w_{ji}\, \lvert B_{ji} \rvert ,

    with the weights :math:`w_{ji}` zero on the deterministic rows, one
    for the lasso, the inverse of a ridge pilot for the adaptive lasso and
    the derivative of the penalty at the current solution for SCAD and
    MCP. The lag-group penalty replaces the absolute values by the
    Frobenius norm of each lag matrix.

    Note:
        SCAD and MCP take two reweighting steps from the lasso solution, with
        shape constants 3.7 and 3. The graphical fit symmetrizes the nodewise
        precision by averaging it with its transpose, which does not guarantee
        a positive definite matrix.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.sparse.SparseVAR` -- the
          public model.
        * :class:`~cultivars.multivariate.large_dim.graphical.GraphicalVAR` --
          the public model with a sparse residual precision.
        * :class:`~cultivars_engine._internals._fits._VectorSparseFit` -- what
          ``_fit_sparse`` returns.
        * :class:`~cultivars_engine._internals._fits._VectorGraphicalFit` --
          what ``_fit_graphical`` returns.
        * :func:`~cultivars_engine._internals._solvers._fista_penalized` -- the
          solver.

    References:
        Zou, H. and Li, R. (2008). One-step sparse estimates in nonconcave
        penalized likelihood models. *The Annals of Statistics*, 36(4),
        1509-1533.

        Nicholson, W. B., Matteson, D. S. and Bien, J. (2017). VARX-L:
        Structured regularization for large vector autoregressions with
        exogenous variables. *International Journal of Forecasting*, 33(3),
        627-651.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Three of thirty-
        six lag coefficients are non-zero. At a stated level the lasso keeps
        exactly those; the level its cross-validation selects is smaller and
        keeps more:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _SparseVectorAutoRegressionModel
        >>> class Model(_SparseVectorAutoRegressionModel[object]):
        ...     def fit(self, lam=None, penalty="lasso"):
        ...         return self._fit_sparse(
        ...             penalty=penalty, lam=lam, n_lambdas=20, lambda_min_ratio=0.01
        ...         )
        >>> rng = np.random.default_rng(1)
        >>> lag = np.zeros((6, 6))
        >>> lag[0, 0], lag[1, 0], lag[2, 2] = 0.6, 0.4, -0.5
        >>> y = np.zeros((300, 6))
        >>> for t in range(1, 300):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(6)
        >>> model = Model(y, order=1)
        >>> stated = model.fit(lam=0.2)
        >>> np.argwhere(stated.coefficient_stack[0] != 0.0).tolist(), stated.lambda_path.shape
        ([[0, 0], [1, 0], [2, 2]], (0,))
        >>> selected = model.fit()
        >>> selected.lambda_path.shape, bool(selected.lam < 0.2), bool(selected.n_nonzero > 3)
        ((20,), True, True)
        >>> graph = model._fit_graphical(
        ...     lam=None, n_lambdas=20, lambda_min_ratio=0.01, n_folds=5, seed=0
        ... )
        >>> graph.precision.shape, bool(np.allclose(graph.precision, graph.precision.T))
        ((6, 6), True)
    """

    __slots__ = ()

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the linear specification, without the prior surface.

        A penalized VAR is re-specified here rather than inherited verbatim
        because shrinkage arrives through the penalty, not through a
        Gaussian prior; offering both would make one silently modify the
        other.

        Args:
            endog: The observed sample, ``(T, k)``.
            order: Autoregressive order.
            trend: Deterministic specification.
            names: Variable labels, or ``None`` for the defaults.
        """
        super().__init__(endog, order=order, trend=trend, names=names)

    def _lag_groups(self) -> tuple[npt.NDArray[np.intp], ...]:
        """Row blocks of the lag-group penalty: one block per lag matrix."""
        offset, k = self._n_deterministic_columns, self.k_endog
        return tuple(
            np.arange(offset + lag * k, offset + (lag + 1) * k, dtype=np.intp)
            for lag in range(self._order)
        )

    @staticmethod
    def _nonconvex_weights(
        beta: npt.NDArray[np.float64],
        lam: float,
        penalty: str,
        mask: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        r"""Local-linear-approximation weights at the current solution.

        The derivative of the SCAD (:math:`a = 3.7`) or MCP (:math:`\gamma = 3`)
        penalty at each coefficient's magnitude, scaled to the unit-weight
        convention of the solver, and masked so free rows stay free.

        Args:
            beta: The current coefficient matrix.
            lam: Penalty level.
            penalty: ``"scad"`` or the minimax concave penalty.
            mask: Ones on penalized coefficients and zeros on free ones.

        Returns:
            Per-coefficient weights for the next weighted-lasso solve, shaped
            like ``beta``.
        """
        magnitude = np.abs(beta)
        if penalty == "scad":
            a = 3.7
            slope = np.where(
                magnitude <= lam,
                1.0,
                np.maximum(a * lam - magnitude, 0.0) / ((a - 1.0) * lam),
            )
        else:
            gamma = 3.0
            slope = np.maximum(1.0 - magnitude / (gamma * lam), 0.0)
        return slope * mask[:, None]

    def _solve_penalized(
        self,
        gram: npt.NDArray[np.float64],
        moment: npt.NDArray[np.float64],
        *,
        penalty: str,
        lam: float,
        mask: npt.NDArray[np.float64],
        groups: tuple[npt.NDArray[np.intp], ...] | None,
        start: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64]:
        """One penalized solve at one penalty level, penalty family dispatched.

        Args:
            gram: ``(w, w)`` standardized Gram matrix.
            moment: ``(w, k)`` standardized cross-moment.
            penalty: The penalty family.
            lam: Penalty level.
            mask: ``(w,)`` ones on penalized rows, zeros on free rows.
            groups: Lag-group blocks, for the group penalty only.
            start: Warm start.

        Returns:
            The ``(w, k)`` standardized solution.
        """
        if penalty in ("lasso", "group"):
            return _fista_penalized(
                gram,
                moment,
                lam=lam,
                weights=mask,
                groups=groups if penalty == "group" else None,
                start=start,
            )
        if penalty == "adaptive":
            ridge = np.linalg.solve(gram + _ADAPTIVE_PILOT_RIDGE * np.eye(gram.shape[0]), moment)
            weights = mask[:, None] / np.maximum(np.abs(ridge), _ADAPTIVE_WEIGHT_FLOOR)
            return _fista_penalized(gram, moment, lam=lam, weights=weights, start=start)
        beta = _fista_penalized(gram, moment, lam=lam, weights=mask, start=start)
        for _ in range(2):
            weights = self._nonconvex_weights(beta, lam, penalty, mask)
            beta = _fista_penalized(gram, moment, lam=lam, weights=weights, start=beta)
        return beta

    def _fit_sparse(
        self,
        *,
        penalty: str,
        lam: float | None,
        n_lambdas: int,
        lambda_min_ratio: float,
    ) -> _VectorSparseFit:
        """Estimate the penalized system, selecting the level if unstated.

        The residual covariance is divided by the effective sample less the
        coefficients spent per equation -- the deterministic terms plus the
        surviving penalized coefficients averaged over equations -- and not
        by the sample size. The rule is the least-squares one carried over
        to the selected model, chosen so that a fit which selects everything
        reproduces the unpenalized covariance. After selection it is a
        heuristic: the support was chosen on the same data and the kept
        coefficients are shrunken, so the estimator is not unbiased under
        either divisor. Every consumer of the closed system reads this
        covariance.

        Args:
            penalty: One of ``lasso``, ``adaptive``, ``scad``, ``mcp``,
                ``group``.
            lam: Penalty level, or ``None`` for rolling-origin selection.
            n_lambdas: Candidate levels on the geometric path.
            lambda_min_ratio: Smallest candidate as a fraction of the level
                that zeroes everything.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorSparseFit`.

        Raises:
            SpecificationError: If the penalty name, level, or path
                specification is malformed, or the sample cannot support
                the rolling validation.
        """
        choice = _validate_choice(penalty, Penalty, "penalty")
        if lam is not None and lam <= 0.0:
            raise SpecificationError(f"lam must be positive when given; got {lam}.")
        if n_lambdas < 2 or not 0.0 < lambda_min_ratio < 1.0:
            raise SpecificationError(
                f"the path needs n_lambdas >= 2 and lambda_min_ratio in "
                f"(0, 1); got {n_lambdas}, {lambda_min_ratio}."
            )
        if choice == "group" and self._order == 0:
            raise SpecificationError("the lag-group penalty needs order >= 1.")
        target, design, n_eff = self._design()
        offset, k, width = self._n_deterministic_columns, self.k_endog, self.n_regressors
        x_scale = design.std(axis=0, ddof=0)
        x_scale[:offset] = 1.0
        x_scale = np.where(x_scale > 0.0, x_scale, 1.0)
        y_scale = target.std(axis=0, ddof=0)
        y_scale = np.where(y_scale > 0.0, y_scale, 1.0)
        xs = design / x_scale
        ys = target / y_scale
        mask = np.ones(width)
        mask[:offset] = 0.0
        groups = self._lag_groups() if choice == "group" else None
        if lam is None:
            held_out = min(40, max(20, n_eff // 5))
            if n_eff - held_out < width // 2 + 5:
                held_out = n_eff - (width // 2 + 5)
            if held_out < 5:
                raise SpecificationError(
                    "the sample is too short for rolling-origin penalty "
                    "selection; state lam explicitly."
                )
            origin = n_eff - held_out
            gram_sum = xs[:origin].T @ xs[:origin]
            moment_sum = xs[:origin].T @ ys[:origin]
            reference = np.abs(moment_sum / origin)[mask > 0.0]
            lam_max = float(reference.max()) * 1.05
            path = np.geomspace(lam_max, lam_max * lambda_min_ratio, n_lambdas)
            errors = np.zeros(n_lambdas)
            warm: list[npt.NDArray[np.float64] | None] = [None] * n_lambdas
            for t in range(origin, n_eff):
                gram = gram_sum / t
                moment = moment_sum / t
                for position, level in enumerate(path):
                    warm[position] = self._solve_penalized(
                        gram,
                        moment,
                        penalty=choice,
                        lam=float(level),
                        mask=mask,
                        groups=groups,
                        start=warm[position],
                    )
                    forecast_error = ys[t] - xs[t] @ warm[position]
                    errors[position] += float(forecast_error @ forecast_error)
                gram_sum += np.outer(xs[t], xs[t])
                moment_sum += np.outer(xs[t], ys[t])
            best = int(np.argmin(errors))
            lam = float(path[best])
        else:
            path = np.zeros(0)
            errors = np.zeros(0)
        gram = xs.T @ xs / n_eff
        moment = xs.T @ ys / n_eff
        solution = self._solve_penalized(
            gram, moment, penalty=choice, lam=lam, mask=mask, groups=groups, start=None
        )
        coef = solution * y_scale[None, :] / x_scale[:, None]
        fitted = design @ coef
        resid = target - fitted
        nonzero = int(np.count_nonzero(solution[offset:]))
        spent = offset * k + nonzero
        return _VectorSparseFit(
            coefficient_stack=self._lag_blocks(coef),
            deterministic=coef[:offset],
            sigma_u=resid.T @ resid / max(n_eff - spent / k, 1.0),
            resid=resid,
            fittedvalues=fitted,
            penalty=choice,
            lam=float(lam),
            lambda_path=path,
            cv_errors=errors,
            n_nonzero=nonzero,
            nobs=n_eff,
        )

    def _fit_graphical(
        self,
        *,
        lam: float | None,
        n_lambdas: int,
        lambda_min_ratio: float,
        n_folds: int,
        seed: int | np.random.Generator | None,
    ) -> _VectorGraphicalFit:
        """Sparse dynamics, then a sparse residual precision by nodewise lasso.

        Stage one is the lasso VAR of :meth:`_fit_sparse`; stage two runs
        Meinshausen-Buhlmann nodewise regressions on its residuals -- each
        residual on all the others, lasso-penalized, penalty chosen by plain
        K-fold cross-validation, which is legitimate here precisely because
        residual rows carry no serial ordering worth respecting once the
        dynamics are removed. The precision follows from the nodewise slopes
        and is symmetrized by averaging.

        Args:
            lam: Stage-one penalty level, or ``None`` for rolling selection.
            n_lambdas: Candidate levels for both stages' paths.
            lambda_min_ratio: Path floor as a fraction of the zeroing level.
            n_folds: Cross-validation folds for the nodewise stage.
            seed: Seed or generator for the fold shuffle.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorGraphicalFit`.

        Raises:
            SpecificationError: If a stage's specification is malformed.
        """
        if n_folds < 2:
            raise SpecificationError(f"n_folds must be at least 2; got {n_folds}.")
        stage_one = self._fit_sparse(
            penalty="lasso",
            lam=lam,
            n_lambdas=n_lambdas,
            lambda_min_ratio=lambda_min_ratio,
        )
        resid = stage_one.resid
        n, k = resid.shape
        rng = np.random.default_rng(seed)
        assignment = rng.permutation(n) % n_folds
        slopes = np.zeros((k, k))
        node_variance = np.empty(k)
        lam_nodes = np.empty(k)
        ones = np.ones(1)
        for i in range(k):
            others = np.delete(np.arange(k), i)
            x_node = resid[:, others]
            scale = x_node.std(axis=0, ddof=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            x_node = x_node / scale
            y_node = resid[:, i][:, None]
            lam_max = float(np.abs(x_node.T @ y_node / n).max()) * 1.05
            path = np.geomspace(lam_max, lam_max * lambda_min_ratio, n_lambdas)
            errors = np.zeros(n_lambdas)
            for fold in range(n_folds):
                train = assignment != fold
                rows = int(train.sum())
                gram = x_node[train].T @ x_node[train] / rows
                moment = x_node[train].T @ y_node[train] / rows
                start = None
                for position, level in enumerate(path):
                    start = _fista_penalized(
                        gram,
                        moment,
                        lam=float(level),
                        weights=ones.repeat(k - 1),
                        start=start,
                    )
                    held = y_node[~train] - x_node[~train] @ start
                    errors[position] += float((held**2).sum())
            best = int(np.argmin(errors))
            lam_nodes[i] = float(path[best])
            gram = x_node.T @ x_node / n
            moment = x_node.T @ y_node / n
            gamma = _fista_penalized(gram, moment, lam=lam_nodes[i], weights=ones.repeat(k - 1))[
                :, 0
            ]
            node_resid = resid[:, i] - (x_node * gamma[None, :]).sum(axis=1)
            node_variance[i] = float(np.mean(node_resid**2))
            slopes[i, others] = gamma / scale
        precision = np.diag(1.0 / np.maximum(node_variance, 1e-12))
        for i in range(k):
            precision[i, :] -= slopes[i, :] / max(node_variance[i], 1e-12)
            precision[i, i] = 1.0 / max(node_variance[i], 1e-12)
        precision = 0.5 * (precision + precision.T)
        diagonal = np.sqrt(np.diag(precision))
        partial = -precision / np.outer(diagonal, diagonal)
        np.fill_diagonal(partial, 1.0)
        return _VectorGraphicalFit(
            coefficient_stack=stage_one.coefficient_stack,
            deterministic=stage_one.deterministic,
            sigma_u=stage_one.sigma_u,
            resid=stage_one.resid,
            fittedvalues=stage_one.fittedvalues,
            penalty=stage_one.penalty,
            lam=stage_one.lam,
            lambda_path=stage_one.lambda_path,
            cv_errors=stage_one.cv_errors,
            n_nonzero=stage_one.n_nonzero,
            nobs=stage_one.nobs,
            precision=precision,
            partial_correlations=partial,
            lam_nodes=lam_nodes,
        )


class _IdentificationModel[R](ABC):
    """Base for identification models over a fitted closed reduced-form system.

    The structural counterpart of :class:`_BaseModel`: where an estimation
    model constructs with a sample and exposes ``fit``, an identification
    model constructs with a *fitted result* and exposes ``identify``. The
    constructor checks the one contract every scheme shares -- that the source
    is a closed system, exposing the propagation surface an identification
    reads -- so a conditional family fails here with an explanation rather
    than deep inside a scheme with an attribute error.

    Args:
        result: The fitted reduced-form result to identify.

    Raises:
        SpecificationError: If the result lacks an attribute a closed system
            exposes.

    Note:
        The check is by attribute name. ``k_endog`` is read by the property of
        that name and is not among the names checked, so a result without it
        passes construction and fails at the property.

    See Also:
        * :class:`~cultivars.multivariate.structural.external_instruments.ProxySVAR`
          -- one of the public models built on it.
        * :class:`~cultivars_engine._internals._models._VolatilityIdentificationModel`
          -- the one scheme with an engine of its own here.
        * :class:`~cultivars_engine._core._protocols.ClosedSystemResult` -- the
          contract of the source.

    Example:
        A scheme subclasses the base and reads the source. Any object with the
        required attributes is a source; one without them is refused with the
        list of what is missing:

        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from cultivars_engine._internals._models import _IdentificationModel
        >>> class Recursive(_IdentificationModel[np.ndarray]):
        ...     def identify(self):
        ...         return np.linalg.cholesky(self.source.sigma_u)
        >>> source = SimpleNamespace(
        ...     names=("a", "b"),
        ...     nobs=100,
        ...     sigma_u=np.array([[1.0, 0.5], [0.5, 2.0]]),
        ...     resid=np.zeros((100, 2)),
        ...     coefficients=np.zeros((1, 2, 2)),
        ...     ma_representation=None,
        ... )
        >>> scheme = Recursive(source)
        >>> scheme.names, scheme.identify().round(3).tolist()
        (('a', 'b'), [[1.0, 0.0], [0.5, 1.323]])
        >>> Recursive(SimpleNamespace(names=("a",)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: identification needs a closed ...
    """

    __slots__ = ("_source",)

    _REQUIRED: ClassVar[tuple[str, ...]] = (
        "names",
        "nobs",
        "sigma_u",
        "resid",
        "coefficients",
        "ma_representation",
    )
    """Attributes a reduced-form result must expose to be identified.

    A result lacking any of them is refused.
    """

    def __init__(self, result: ClosedSystemResult) -> None:
        """Validate that the source result is a closed system and store it.

        Args:
            result: The fitted reduced-form result to identify.

        Raises:
            SpecificationError: If the result lacks part of the closed-system
                surface, which is what a conditional family -- a VARX viewed
                through its conditional mixin, a lone global unit -- looks
                like from here.
        """
        missing = [name for name in self._REQUIRED if not hasattr(result, name)]
        if missing:
            raise SpecificationError(
                f"identification needs a closed reduced-form result exposing "
                f"{self._REQUIRED}; this one lacks {missing}. A conditional "
                "family has no closed system to identify -- close it first, "
                "the way a global model closes its units."
            )
        self._source = result

    @property
    def source(self) -> ClosedSystemResult:
        """The fitted reduced-form result being identified."""
        return self._source

    @property
    def names(self) -> tuple[str, ...]:
        """Variable labels of the source system."""
        return self._source.names

    @property
    def k_endog(self) -> int:
        """Number of variables in the source system."""
        return self._source.k_endog

    @abstractmethod
    def identify(self) -> R:
        """Apply the scheme and return the structural view."""


class _MarkovSwitchingVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Specification and EM engine of a Markov-switching vector autoregression.

    Rides on the same Hamilton filter and Kim smoother as the univariate
    family -- both consume a log-density matrix and a transition matrix and
    never see the data, so the only genuinely new machinery here is the
    density (multivariate Gaussian per regime) and the M-step. The M-step is
    exact under partial switching: all regimes' coefficient slabs are solved
    in one generalized-Sylvester system, weighted by the smoothed
    probabilities and each regime's inverse covariance, so a non-switching
    block is estimated jointly across regimes rather than per regime and then
    averaged.

    The model is

    .. math::

       y_t = c_{s_t} + \sum_{i=1}^{p} A_{i, s_t}\, y_{t-i} + u_t,
       \qquad u_t \sim \mathcal{N}(0, \Sigma_{s_t}),
       \qquad \Pr(s_t = j \mid s_{t-1} = i) = p_{ij},

    with each of the three blocks either switching or shared.

    Args:
        endog: The observed panel.
        order: Autoregressive order within each regime.
        n_regimes: Number of latent regimes :math:`M`, at least two.
        switching_mean: Whether the deterministic block switches.
        switching_variance: Whether the innovation covariance switches.
        switching_ar: Whether the lag coefficients switch.
        trend: Deterministic terms per regime.
        names: One label per variable.

    Raises:
        SpecificationError: If no component switches, so no regime is
            identified, or the specification is malformed.
        DimensionError: If the sample cannot support :math:`M` regimes.

    Warning:
        The start that is refined is the one with the highest likelihood after
        ``screen_iter`` iterations, and that is not always the one that ends
        highest. On 300 observations of two series whose mean switches between
        two well-separated levels, fitted at order one with a common
        covariance, ``n_init=10`` and ``screen_iter=15``, 8 of 12 seeds ended
        at a likelihood about 180 log units below the best, with one regime
        that is left after a single period. With ``screen_iter=100`` the same
        seeds reach the best. Compare several seeds before reading a fit.

    See Also:
        * :class:`~cultivars.multivariate.regime_switching.markov_switching.MarkovSwitchingVAR`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._VectorMarkovSwitchingFit`
          -- what ``_fit_markov`` returns.
        * :class:`~cultivars_engine._internals._models._MarkovSwitchingModel` --
          the univariate counterpart.
        * :class:`~cultivars_engine._internals._substrates._MarkovSwitchingStateSpace`
          -- the filter and smoother of each E-step.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. A mean that
        switches between two levels, fitted without lags:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import (
        ...     _MarkovSwitchingVectorAutoRegressionModel,
        ... )
        >>> class Model(_MarkovSwitchingVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_markov(**controls)
        >>> rng = np.random.default_rng(0)
        >>> regime = np.zeros(300, dtype=int)
        >>> for t in range(1, 300):
        ...     stay = 0.95 if regime[t - 1] == 0 else 0.9
        ...     regime[t] = regime[t - 1] if rng.uniform() < stay else 1 - regime[t - 1]
        >>> y = np.outer(regime, [3.0, -2.0]) + 0.5 * rng.standard_normal((300, 2))
        >>> model = Model(y, order=0, switching_variance=False)
        >>> model.n_regimes, model.label_ordering
        (2, 'first-variable intercept')
        >>> fit = model.fit(max_iter=200, tol=1e-6, n_init=2, screen_iter=10, seed=0)
        >>> bool((fit.smoothed_prob.argmax(axis=1) == regime).mean() > 0.98)
        True
        >>> bool(np.abs(fit.deterministics[1, 0] - [3.0, -2.0]).max() < 0.2), fit.converged
        (True, True)
        >>> Model(y, order=1, switching_mean=False, switching_variance=False)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: at least one of switching_mean, ...
    """

    __slots__ = ("_m", "_sw_ar", "_sw_mean", "_sw_var")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        n_regimes: int = 2,
        switching_mean: bool = True,
        switching_variance: bool = True,
        switching_ar: bool = False,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog, order=order, trend=trend, names=names)
        self._m = _validate_order(n_regimes, "n_regimes", minimum=2)
        self._sw_mean = bool(switching_mean)
        self._sw_var = bool(switching_variance)
        self._sw_ar = bool(switching_ar)
        if not (self._sw_mean or self._sw_var or self._sw_ar):
            raise SpecificationError(
                "at least one of switching_mean, switching_variance, "
                "switching_ar must be True; otherwise no regime is identified."
            )
        if self._sw_mean and self._n_deterministic_columns == 0:
            raise SpecificationError(
                "switching_mean is meaningless with trend='n': there is no "
                "deterministic block to switch. Set switching_mean=False or "
                "choose a trend."
            )
        need = self._m * (self.n_regressors + self.k_endog + 1) + self._order
        if self._endog.shape[0] < need:
            raise DimensionError(
                f"a sample of {self._endog.shape[0]} rows is too short for "
                f"{self._m} regimes of a {type(self).__name__}({self._order}); "
                f"it needs at least {need}."
            )

    @property
    def n_regimes(self) -> int:
        """Number of latent regimes."""
        return self._m

    @property
    def switching_mean(self) -> bool:
        """Whether the deterministic block switches."""
        return self._sw_mean

    @property
    def switching_variance(self) -> bool:
        """Whether the innovation covariance switches."""
        return self._sw_var

    @property
    def switching_ar(self) -> bool:
        """Whether the lag coefficients switch."""
        return self._sw_ar

    @property
    def label_ordering(self) -> str:
        """Which quantity regimes are sorted by, ascending.

        A mixture likelihood is invariant to relabelling regimes, so the fit
        imposes an ordering to make two runs comparable: the first variable's
        intercept when the mean switches, the log-determinant of the
        innovation covariance when only scale does (regime 0 is then the
        quiet regime), and the first variable's own first-lag coefficient
        otherwise.
        """
        if self._sw_mean:
            return "first-variable intercept"
        if self._sw_var:
            return "covariance log-determinant"
        return "first own-lag coefficient"

    def _selection_matrices(self) -> tuple[npt.NDArray[np.float64], ...]:
        r"""Per-regime maps from the stacked slab matrix to full coefficients.

        The free parameters are slabs: one deterministic block per regime or
        one shared, one lag block per regime or one shared. :math:`S_m` maps the
        ``(q, k)`` stacked slab matrix to regime :math:`m`'s full ``(w, k)``
        coefficient matrix as :math:`B_m = S_m \theta`.

        Returns:
            One ``(w, q)`` selection matrix per regime.
        """
        d = self._n_deterministic_columns
        lagw = self.k_endog * self._order
        n_det_slabs = self._m if (self._sw_mean and d) else (1 if d else 0)
        n_ar_slabs = self._m if (self._sw_ar and lagw) else (1 if lagw else 0)
        q = d * n_det_slabs + lagw * n_ar_slabs
        out: list[npt.NDArray[np.float64]] = []
        for m in range(self._m):
            s = np.zeros((d + lagw, q), dtype=np.float64)
            if d:
                i = m if self._sw_mean else 0
                s[:d, i * d : (i + 1) * d] = np.eye(d)
            if lagw:
                j = m if self._sw_ar else 0
                offset = d * n_det_slabs
                s[d:, offset + j * lagw : offset + (j + 1) * lagw] = np.eye(lagw)
            out.append(s)
        return tuple(out)

    @staticmethod
    def _log_densities(
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        coefficients: npt.NDArray[np.float64],
        sigmas: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Per-regime multivariate Gaussian log-densities, shape ``(T, M)``.

        Args:
            target: The ``(T, k)`` target block.
            design: The ``(T, w)`` regressor matrix.
            coefficients: Regime coefficient matrices, ``(M, w, k)``.
            sigmas: Regime innovation covariances, ``(M, k, k)``.

        Raises:
            NumericalError: If a regime covariance is not positive definite.
        """
        n_eff, k = target.shape
        m = coefficients.shape[0]
        out = np.empty((n_eff, m), dtype=np.float64)
        for j in range(m):
            resid = target - design @ coefficients[j]
            try:
                factor = np.linalg.cholesky(sigmas[j])
            except np.linalg.LinAlgError as error:
                raise NumericalError(
                    f"regime {j}'s innovation covariance lost positive definiteness during EM."
                ) from error
            logdet = 2.0 * float(np.sum(np.log(np.diagonal(factor))))
            quad = np.sum(np.linalg.solve(factor, resid.T) ** 2, axis=0)
            out[:, j] = -0.5 * (k * _LOG_2PI + logdet + quad)
        return out

    def _update_coefficients(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        smoothed: npt.NDArray[np.float64],
        sigmas: npt.NDArray[np.float64],
        selections: tuple[npt.NDArray[np.float64], ...],
    ) -> npt.NDArray[np.float64]:
        r"""M-step coefficient update by probability-weighted GLS.

        Minimizes ``sum_m tr[Sigma_m^{-1} (Y - X S_m theta)' W_m
        (Y - X S_m theta)]`` over the stacked slab matrix ``theta``, which is
        the generalized Sylvester system :math:`\sum_m G_m \theta\, \Sigma_m^{-1} = C`
        with ``G_m = S_m' X' W_m X S_m``, solved through its Kronecker form.
        With every block switching the system is block-diagonal and collapses
        to per-regime weighted least squares; with shared blocks the coupling
        through :math:`\Sigma_m^{-1}` is exactly what per-regime-then-average
        would get wrong.

        Args:
            target: The ``(T, k)`` target block.
            design: The ``(T, w)`` regressor matrix.
            smoothed: Smoothed regime probabilities, ``(T, M)``.
            sigmas: Regime innovation covariances, ``(M, k, k)``.
            selections: One ``(w, q)`` selection matrix per regime.

        Returns:
            The updated ``(M, w, k)`` stack of full coefficient matrices.
        """
        k = self.k_endog
        q = selections[0].shape[1]
        a = np.zeros((q * k, q * k), dtype=np.float64)
        b = np.zeros((q, k), dtype=np.float64)
        for m in range(self._m):
            weighted = design * smoothed[:, m][:, None]
            gram = selections[m].T @ (design.T @ weighted) @ selections[m]
            inverse = np.linalg.inv(sigmas[m])
            a += np.kron(inverse, gram)
            b += selections[m].T @ (weighted.T @ target) @ inverse
        theta = np.linalg.solve(a, b.T.ravel()).reshape((k, q)).T
        return np.stack([s @ theta for s in selections])

    def _update_sigmas(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        coefficients: npt.NDArray[np.float64],
        smoothed: npt.NDArray[np.float64],
        floor: float,
    ) -> npt.NDArray[np.float64]:
        """M-step covariance update, per regime or pooled.

        Args:
            target: The ``(T, k)`` target block.
            design: The ``(T, w)`` regressor matrix.
            coefficients: Regime coefficient matrices, ``(M, w, k)``.
            smoothed: Smoothed regime probabilities, ``(T, M)``.
            floor: Ridge added to the diagonal of every covariance.

        Returns:
            The updated ``(M, k, k)`` covariance stack, ridged by ``floor``
            so a momentarily starved regime stays positive definite.
        """
        k = self.k_endog
        n_eff = target.shape[0]
        out = np.empty((self._m, k, k), dtype=np.float64)
        pooled = np.zeros((k, k), dtype=np.float64)
        for m in range(self._m):
            resid = target - design @ coefficients[m]
            weighted = resid * smoothed[:, m][:, None]
            cross = weighted.T @ resid
            if self._sw_var:
                out[m] = cross / max(float(smoothed[:, m].sum()), 1e-12)
            else:
                pooled += cross
        if not self._sw_var:
            out[:] = pooled / n_eff
        return out + floor * np.eye(k)

    def _run_em(
        self,
        transition0: npt.NDArray[np.float64],
        coefficients0: npt.NDArray[np.float64],
        sigmas0: npt.NDArray[np.float64],
        *,
        max_iter: int,
        tol: float,
    ) -> _VectorExpectationMaximizationState:
        """Run EM to convergence or ``max_iter`` from one set of starts.

        Args:
            transition0: Starting transition matrix, ``(M, M)``, rows summing to
                one.
            coefficients0: Starting coefficient matrices, ``(M, w, k)``.
            sigmas0: Starting covariances, ``(M, k, k)``.
            max_iter: Iteration cap.
            tol: Convergence tolerance on the change in the log-likelihood.

        Returns:
            The state the run ended in.

        Raises:
            NumericalError: If the log-likelihood becomes non-finite or a
                covariance loses positive definiteness.
        """
        target, design, _ = self._design()
        selections = self._selection_matrices()
        floor = 1e-8 * float(np.mean(np.var(self._endog, axis=0))) + 1e-12
        prob_floor = 1e-8
        transition = transition0.copy()
        coefficients = coefficients0.copy()
        sigmas = sigmas0.copy()
        prev_llf = -np.inf
        filtered = predicted = smoothed = np.empty((0, self._m))
        n_iter = 0
        converged = False
        for n_iter in range(1, max_iter + 1):
            density = self._log_densities(target, design, coefficients, sigmas)
            filt = _hamilton_filter(density, transition)
            smooth = _kim_smoother(filt, transition)
            filtered = filt.filtered_prob
            predicted = filt.predicted_prob
            smoothed = smooth.smoothed_prob
            llf = filt.loglikelihood
            if not np.isfinite(llf):
                raise NumericalError("MS-VAR log-likelihood became non-finite during EM.")
            if llf - prev_llf < tol and n_iter > 1:
                converged = True
                prev_llf = llf
                break
            prev_llf = llf
            transition = _MarkovSwitchingModel.update_transition(
                smoothed, smooth.smoothed_joint_prob, prob_floor
            )
            coefficients = self._update_coefficients(target, design, smoothed, sigmas, selections)
            sigmas = self._update_sigmas(target, design, coefficients, smoothed, floor)
        return _VectorExpectationMaximizationState(
            transition=transition,
            coefficients=coefficients,
            sigmas=sigmas,
            filtered_prob=filtered,
            predicted_prob=predicted,
            smoothed_prob=smoothed,
            llf=float(prev_llf),
            n_iter=n_iter,
            converged=converged,
        )

    def _label_permutation(
        self,
        coefficients: npt.NDArray[np.float64],
        sigmas: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.intp]:
        """The regime ordering ``label_ordering`` names, as a permutation.

        Args:
            coefficients: Regime coefficient matrices, regimes on the leading
                axis.
            sigmas: Regime innovation covariances, regimes on the leading axis.

        Returns:
            The indices that put the regimes in the reported order.
        """
        if self._sw_mean:
            keys = coefficients[:, 0, 0]
        elif self._sw_var:
            keys = np.array([np.linalg.slogdet(sigma)[1] for sigma in sigmas])
        else:
            d = self._n_deterministic_columns
            keys = coefficients[:, d, 0]
        return np.argsort(keys)

    def _fit_markov(
        self,
        *,
        max_iter: int,
        tol: float,
        n_init: int,
        screen_iter: int,
        seed: int | np.random.Generator | None,
    ) -> _VectorMarkovSwitchingFit:
        """Estimate by EM with multi-start screening.

        Start zero is the linear fit with regimes separated along whichever
        block switches -- intercepts spread by the residual scale, covariances
        scaled geometrically, lag blocks damped and amplified -- and further
        starts perturb it randomly. Each start is screened briefly and only
        the best is refined, exactly the univariate protocol.

        Args:
            max_iter: Iteration cap of the refinement.
            tol: Convergence tolerance on the change in the log-likelihood.
            n_init: Number of starts.
            screen_iter: Iterations each start is run for before the best is
                chosen.
            seed: Seed or generator of the perturbed starts.

        Returns:
            The packed fit, regimes in the order ``label_ordering`` names.

        Raises:
            SpecificationError: If ``max_iter``, ``n_init`` or ``screen_iter``
                is not an integer of at least one, or ``tol`` is not a
                positive finite number.
            NumericalError: If every start fails to produce a finite
                likelihood.
        """
        _MarkovSwitchingModel._validate_em_controls(max_iter, tol, n_init, screen_iter)
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        target, design, n_eff = self._design()
        k, m = self.k_endog, self._m
        d = self._n_deterministic_columns
        moments = self._gaussian_moments(target, design)
        base_coef = np.stack([moments.coef.copy() for _ in range(m)])
        base_sigma = np.stack([moments.sigma_ml.copy() for _ in range(m)])
        scale = np.std(moments.resid, axis=0)
        if self._sw_mean and d:
            spread = np.linspace(-1.0, 1.0, m)
            for j in range(m):
                base_coef[j, 0] += spread[j] * scale
        if self._sw_var:
            factors = np.geomspace(0.5, 2.0, m)
            for j in range(m):
                base_sigma[j] *= factors[j]
        if self._sw_ar and self._order and not self._sw_mean:
            damp = np.linspace(0.8, 1.2, m)
            for j in range(m):
                base_coef[j, d:] *= damp[j]

        def start(
            index: int,
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            """Starting values for one EM start.

            Args:
                index: The start; zero is the base fit and the others perturb it.

            Returns:
                The transition matrix, the coefficient stack and the covariances.
            """
            if index == 0:
                return (
                    _MarkovSwitchingModel.initial_transition(m, rng, 0.9),
                    base_coef,
                    base_sigma,
                )
            noise = rng.standard_normal(base_coef.shape) * 0.3
            coef = base_coef + noise * np.std(base_coef, axis=(0, 1), keepdims=True)
            sigma = base_sigma * rng.uniform(0.5, 2.0, size=(m, 1, 1))
            return (
                _MarkovSwitchingModel.initial_transition(m, rng, float(rng.uniform(0.8, 0.95))),
                coef,
                sigma,
            )

        best: _VectorExpectationMaximizationState | None = None
        for index in range(n_init):
            transition0, coef0, sigma0 = start(index)
            try:
                state = self._run_em(transition0, coef0, sigma0, max_iter=screen_iter, tol=tol)
            except NumericalError:
                continue
            if best is None or state.llf > best.llf:
                best = state
        if best is None:
            raise NumericalError("MS-VAR estimation failed for every start.")
        refined = self._run_em(
            best.transition, best.coefficients, best.sigmas, max_iter=max_iter, tol=tol
        )
        state = refined if refined.llf >= best.llf else best

        perm = self._label_permutation(state.coefficients, state.sigmas)
        transition = state.transition[np.ix_(perm, perm)]
        coefficients = state.coefficients[perm]
        sigmas = state.sigmas[perm]
        smoothed = state.smoothed_prob[:, perm]
        fitted = np.einsum("tm,mtk->tk", smoothed, design @ coefficients)
        n_det_slabs = m if (self._sw_mean and d) else (1 if d else 0)
        n_ar_slabs = m if (self._sw_ar and self._order) else (1 if self._order else 0)
        q = d * n_det_slabs + k * self._order * n_ar_slabs
        return _VectorMarkovSwitchingFit(
            transition=transition,
            coefficients=np.stack([self._lag_blocks(coefficients[j]) for j in range(m)]),
            deterministics=coefficients[:, :d, :].copy(),
            sigmas=sigmas,
            filtered_prob=state.filtered_prob[:, perm],
            predicted_prob=state.predicted_prob[:, perm],
            smoothed_prob=smoothed,
            ergodic_prob=_ergodic_distribution(transition),
            expected_durations=1.0 / np.clip(1.0 - np.diag(transition), 1e-12, None),
            resid=target - fitted,
            fittedvalues=fitted,
            llf=state.llf,
            nobs=n_eff,
            n_params=float(m * (m - 1))
            + float(k * q)
            + (m if self._sw_var else 1) * k * (k + 1) / 2.0,
            n_iter=state.n_iter,
            converged=state.converged,
        )


class _TimeVaryingVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Specification and Gibbs engine of a time-varying-parameter VAR.

    The coefficient vector follows a random walk, which puts the model one
    representation away from the linear-Gaussian substrate: the state is the
    stacked coefficient vector, the observation matrix is the lagged design,
    and every coefficient-path draw is one call to the Durbin-Koopman
    simulation smoother. The homoskedastic sampler is two conjugate blocks on
    top of that (drift covariance and innovation covariance, both
    inverse-Wishart); the stochastic-volatility sampler replaces the constant
    covariance with Primiceri's triangular factorization ``Sigma_t = A^{-1}
    H_t A^{-T}`` and adds the KSC volatility block from :mod:`._samplers`.

    Priors follow Primiceri: a training sample is split off the front, its
    OLS estimates calibrate the coefficient prior and the drift-covariance
    scale, and it is then *discarded* from the estimation sample rather than
    used twice.

    With :math:`X_t = I_k \otimes x_t^\top` the model is

    .. math::

       y_t = X_t \beta_t + u_t, \qquad u_t \sim \mathcal{N}(0, \Sigma_t),
       \qquad \beta_t = \beta_{t-1} + \nu_t,
       \qquad \nu_t \sim \mathcal{N}(0, Q),

    with :math:`\Sigma_t` constant in the homoskedastic sampler.

    Args:
        endog: The observed panel.
        order: Autoregressive order.
        training: Rows consumed by the training prior. ``None`` uses
            ``max(width + k + 2, min(40, a third of the effective sample))``.
        trend: Deterministic terms.
        names: One label per variable.

    Raises:
        SpecificationError: If the specification or training split is
            malformed.
        DimensionError: If the sample cannot support the split.

    Note:
        Every sweep runs a simulation smoother over the whole coefficient
        path, so the cost is linear in the number of draws and in the sample:
        150 draws on 160 rows of a two-variable system of order one took
        about six seconds.

    See Also:
        * :class:`~cultivars.multivariate.nonlinear.time_varying.TVPVAR` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._TimeVaryingFit` -- what
          ``_fit_tvp`` returns.
        * :class:`~cultivars_engine._internals._models._VolatilityBayesianVectorAutoRegressionModel`
          -- constant coefficients with the same volatility block.

    References:
        Primiceri, G. E. (2005). Time varying structural vector
        autoregressions and monetary policy. *The Review of Economic Studies*,
        72(3), 821-852.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The training rows
        are split off the front and the paths cover the rest:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _TimeVaryingVectorAutoRegressionModel
        >>> class Model(_TimeVaryingVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_tvp(**controls)
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((100, 2))
        >>> for t in range(1, 100):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)
        >>> model = Model(y, order=1)
        >>> model.training
        33
        >>> fit = model.fit(
        ...     sv=False, n_draws=30, n_burn=10, thin=1, k_drift=0.01, k_vol=0.1, seed=0
        ... )
        >>> fit.nobs, fit.beta_draws.shape, fit.beta_mean.shape
        (66, (20, 66, 6), (66, 6))
        >>> Model(y, order=1, training=3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a training sample of 3 rows cannot ...
    """

    __slots__ = ("_training",)

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        order: int,
        training: int | None = None,
        trend: Trend = "c",
        names: Sequence[str] | None = None,
    ) -> None:
        """Validate the specification and the training split."""
        super().__init__(endog, order=order, trend=trend, names=names)
        n_eff = self._endog.shape[0] - self._order
        floor = self.n_regressors + self.k_endog + 2
        if training is None:
            resolved = max(floor, min(40, n_eff // 3))
        else:
            resolved = _validate_order(training, "training", minimum=1)
        if resolved < floor:
            raise SpecificationError(
                f"a training sample of {resolved} rows cannot identify the "
                f"prior; it needs at least {floor}."
            )
        if n_eff - resolved < 2 * self.n_regressors:
            raise DimensionError(
                f"after a training split of {resolved} rows, {n_eff - resolved} "
                "estimation rows remain; the time-varying model needs at least "
                f"{2 * self.n_regressors}."
            )
        self._training = resolved

    @property
    def training(self) -> int:
        """Rows consumed by the training prior."""
        return self._training

    def _stacked_design(self, design: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The ``(n, k, D)`` observation matrices ``I_k (x) x_t'``.

        Args:
            design: The regressor matrix, ``(n, w)``.

        Returns:
            One ``(k, D)`` observation matrix per period, stacked on the
            leading axis.
        """
        n, w = design.shape
        k = self.k_endog
        z = np.zeros((n, k, k * w), dtype=np.float64)
        for i in range(k):
            z[:, i, i * w : (i + 1) * w] = design
        return z

    def _training_prior(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        r"""OLS on the training rows: prior mean, prior covariance, and Sigma.

        Args:
            target: The training rows of the target block, ``(n0, k)``.
            design: The training rows of the regressor matrix, ``(n0, w)``.

        Returns:
            ``(b0, v0, sigma0)``: the stacked coefficient prior mean ``(D,)``,
            its covariance ``(D, D)`` as :math:`\Sigma \otimes (X^\top X)^{-1}`, and the
            training innovation covariance.
        """
        moments = self._gaussian_moments(target, design)
        b0 = moments.coef.T.ravel()
        xtx_inv = np.linalg.inv(design.T @ design)
        v0 = np.kron(moments.sigma_u, xtx_inv)
        v0 = 0.5 * (v0 + v0.T)
        return b0, v0, np.asarray(moments.sigma_u, dtype=np.float64)

    @staticmethod
    def _triangularize(
        sigma: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        r"""Split a covariance as :math:`A^{-1} D A^{-\top}`, with :math:`A` unit lower.

        Args:
            sigma: A positive definite covariance, ``(k, k)``.

        Returns:
            ``(a, log_diag)``: the unit-lower-triangular :math:`A` whose rows
            orthogonalize the residuals, and the log of the diagonal
            variances.
        """
        chol = np.linalg.cholesky(sigma)
        scale = np.diagonal(chol)
        lower = chol / scale[None, :]
        a = np.linalg.inv(lower)
        return a, np.log(scale**2)

    def _fit_tvp(
        self,
        *,
        sv: bool,
        n_draws: int,
        n_burn: int,
        thin: int,
        k_drift: float,
        k_vol: float,
        seed: int | np.random.Generator | None,
    ) -> _TimeVaryingFit:
        """Run the Gibbs sampler and summarize the posterior.

        Args:
            sv: Whether the innovation covariance carries stochastic
                volatility through the triangular factorization.
            n_draws: Total sampler iterations.
            n_burn: Burn-in iterations discarded.
            thin: Keep every ``thin``-th post-burn draw.
            k_drift: Primiceri's ``k_Q``: the prior scale of coefficient
                drift, as a fraction of the training coefficient uncertainty.
            k_vol: Primiceri's ``k_W``: the prior scale of the log-volatility
                random walk.
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._TimeVaryingFit`.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent.
            NumericalError: If a conditional draw collapses.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        full_target, full_design, _ = self._design()
        tau = self._training
        b0, v0, sigma0 = self._training_prior(full_target[:tau], full_design[:tau])
        target = full_target[tau:]
        design = full_design[tau:]
        n, k = target.shape
        d_state = b0.shape[0]
        z = self._stacked_design(design)

        df_q = float(max(tau, d_state + 2))
        q_scale0 = k_drift**2 * df_q * v0
        df_h = float(k + 2)
        h_scale0 = sigma0 * df_h

        q = 25.0 * q_scale0 / df_q
        sigma = sigma0.copy()
        a_mat, log_diag0 = self._triangularize(sigma0)
        h_path = np.tile(log_diag0, (n, 1))
        vol_of_vol = np.full(k, 2.0 * k_vol**2)
        a_prior_prec = 0.1

        keep = (n_draws - n_burn + thin - 1) // thin
        beta_kept = np.zeros((keep, n, d_state))
        impact_kept = np.zeros((keep, k, k)) if sv else None
        h_kept = np.zeros((keep, n, k)) if sv else None
        q_sum = np.zeros_like(q)
        sigma_sum = np.zeros((k, k))
        w_sum = np.zeros(k)
        kept = 0

        identity = np.eye(d_state)
        for it in range(n_draws):
            if sv:
                a_inv = np.linalg.inv(a_mat)
                obs_cov = np.einsum("ij,tj,kj->tik", a_inv, np.exp(h_path), a_inv)
            else:
                obs_cov = sigma
            space = _LinearGaussianStateSpace(
                z,
                obs_cov,
                identity,
                identity,
                q,
                initial_state=b0,
                initial_state_cov=4.0 * v0,
            )
            beta = space.simulation_smoother(target, n_sims=1, seed=rng)[0]

            drift = np.diff(beta, axis=0)
            q = _draw_inverse_wishart(q_scale0 + drift.T @ drift, df_q + n - 1.0, rng)

            resid = target - np.einsum("tkd,td->tk", z, beta)
            if sv:
                _draw_triangular_volatility_block(
                    resid,
                    a_mat,
                    h_path,
                    vol_of_vol,
                    log_diag0=log_diag0,
                    k_vol=k_vol,
                    a_prior_prec=a_prior_prec,
                    rng=rng,
                )
            else:
                sigma = _draw_inverse_wishart(h_scale0 + resid.T @ resid, df_h + n, rng)

            if it >= n_burn and (it - n_burn) % thin == 0:
                beta_kept[kept] = beta
                q_sum += q
                if sv:
                    a_inv = np.linalg.inv(a_mat)
                    assert impact_kept is not None and h_kept is not None
                    impact_kept[kept] = a_inv
                    h_kept[kept] = h_path
                    average = np.einsum("ij,j,kj->ik", a_inv, np.exp(h_path).mean(axis=0), a_inv)
                    sigma_sum += average
                    w_sum += vol_of_vol
                else:
                    sigma_sum += sigma
                kept += 1

        beta_kept = beta_kept[:kept]
        beta_mean = beta_kept.mean(axis=0)
        beta_low = np.quantile(beta_kept, 0.16, axis=0)
        beta_high = np.quantile(beta_kept, 0.84, axis=0)
        fitted = np.einsum("tkd,td->tk", z, beta_mean)
        return _TimeVaryingFit(
            beta_mean=beta_mean,
            beta_low=beta_low,
            beta_high=beta_high,
            beta_draws=beta_kept,
            state_cov=q_sum / max(kept, 1),
            sigma_u=sigma_sum / max(kept, 1),
            impact_draws=None if impact_kept is None else impact_kept[:kept],
            h_draws=None if h_kept is None else h_kept[:kept],
            vol_of_vol=(w_sum / max(kept, 1)) if sv else None,
            resid=target - fitted,
            fittedvalues=fitted,
            nobs=n,
            training=tau,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )


class _BayesianVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Estimation engine of the conjugate Normal-inverse-Wishart VAR.

    The same specification surface as the linear base -- including the prior
    argument, which here is load-bearing rather than optional -- with a
    posterior instead of a point estimate. Conjugacy is a property of the
    prior, not of this class, and it is *verified* rather than assumed: the
    prior's stated variances must factor as ``sigma_i^2 * omega_col``, which
    is exactly Litterman's structure with the cross-equation weight at one.
    A prior that breaks the factorization (a Minnesota prior with
    ``cross_equation != 1``) is refused with directions to the per-equation
    point path, because approximating it here would silently change what the
    hyperparameter means.

    The marginal likelihood is the sample's, not the stacked pseudo-sample's:
    dummy observations are part of the *prior*, so their contribution is
    divided out (Giannone, Lenza & Primiceri 2015), and the number reported
    is comparable across priors with different dummy rows.

    The prior and the posterior are both Normal-inverse-Wishart,

    .. math::

       \operatorname{vec}(B) \mid \Sigma \sim \mathcal{N} \bigl(
       \operatorname{vec}(\underline B),\; \Sigma \otimes \underline\Omega
       \bigr), \qquad \Sigma \sim \mathcal{IW}(\underline S, \underline\nu),

    so the posterior moments and the marginal likelihood are closed forms
    and the draws are independent.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.bayesian.BVAR` -- the public
          model.
        * :class:`~cultivars.multivariate.large_dim.hierarchical.HierarchicalBVAR`
          -- the public model with the tightnesses estimated.
        * :class:`~cultivars_engine._internals._fits._VectorConjugateFit` --
          what ``_fit_conjugate`` returns.
        * :func:`~cultivars_engine._internals._solvers._conjugate_posterior` --
          the update.
        * :class:`~cultivars_engine._internals._models._GibbsBayesianVectorAutoRegressionModel`
          -- the sampler for a prior that is not conjugate.

    References:
        Giannone, D., Lenza, M. and Primiceri, G. E. (2015). Prior selection
        for vector autoregressions. *The Review of Economics and Statistics*,
        97(2), 436-451.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. A prior whose
        variance is a column scale times a row weight is conjugate; one with a
        common variance for series on different scales is refused:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((200, 2))
        >>> for t in range(1, 200):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)

        >>> from cultivars_engine._internals._priors import _Prior
        >>> class Conjugate(_Prior):
        ...     def coefficient_mean(self, context):
        ...         return np.zeros((context.width, context.k_endog))
        ...
        ...     def coefficient_variance(self, context):
        ...         return np.outer(np.full(context.width, 0.25), context.scales**2)
        ...
        ...     def _label(self):
        ...         return "conjugate ridge"

        >>> from cultivars_engine._internals._models import _BayesianVectorAutoRegressionModel
        >>> class Model(_BayesianVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_conjugate(**controls)
        >>> model = Model(y, order=1, prior=Conjugate())
        >>> fit = model.fit(n_draws=200, seed=0)
        >>> fit.beta_draws.shape, fit.sigma_draws.shape, fit.n_dummy
        ((200, 3, 2), (200, 2, 2), 0)
        >>> bool(np.abs(fit.coefficient_stack[0] - lag).max() < 0.2)
        True
        >>> bool(np.isfinite(fit.log_marginal_likelihood))
        True
        >>> model.prior_replications(3, seed=0).shape == (3, *model.observed.shape)
        True
        >>> class Flat(Conjugate):
        ...     def coefficient_variance(self, context):
        ...         return np.full((context.width, context.k_endog), 0.25)
        >>> rescaled = Model(y * [1.0, 5.0], order=1, prior=Flat())
        >>> rescaled.fit(n_draws=10, seed=0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the prior variance does not factor as ...
    """

    __slots__ = ()

    def _conjugate_inputs(
        self,
        prior: _Prior | None = None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Validate a prior's conjugacy and extract its Kronecker pieces.

        Args:
            prior: The prior to decompose; the model's own when omitted.
                The hierarchical sampler passes a fresh prior per
                hyperparameter value through this hook.

        Returns:
            ``(omega, mean, scale0, dummy_target, dummy_design)`` -- the
            shared row-variance profile, the prior mean, the inverse-Wishart
            prior scale, and the prior's artificial rows.

        Raises:
            SpecificationError: If the prior is absent, improper, or not
                Kronecker-factorable.
        """
        context = self._prior_context()
        prior = self._prior if prior is None else prior
        if not prior._components():
            raise SpecificationError(
                "a Bayesian VAR needs a proper prior; construct with "
                "prior=NormalInverseWishartPrior(...) or a composition, not "
                "with no prior at all -- an improper prior has no marginal "
                "likelihood and no posterior to draw from."
            )
        variance = prior.coefficient_variance(context)
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
            raise SpecificationError(
                "the prior leaves some coefficient variances infinite or "
                "non-positive, so it is improper and has no marginal "
                "likelihood. Give every coefficient a finite prior variance "
                "-- NormalInverseWishartPrior does."
            )
        scales = context.scales
        ratio = variance / scales[None, :] ** 2
        omega = np.asarray(ratio.mean(axis=1), dtype=np.float64)
        spread = float(np.max(np.abs(ratio - omega[:, None]) / omega[:, None]))
        if spread > 1e-8:
            raise SpecificationError(
                "the prior variance does not factor as sigma_i^2 * omega_col, "
                "so Normal-inverse-Wishart conjugacy does not hold -- a "
                "Minnesota prior with cross_equation != 1 does this by "
                "design. Either pin cross_equation to one (that is "
                "NormalInverseWishartPrior), or keep the weight and use the "
                "per-equation point path VAR(..., prior=...) instead."
            )
        mean = prior.coefficient_mean(context)
        scale0 = np.diag(scales**2)
        dummy_target, dummy_design = prior.dummy_observations(context)
        return omega, mean, scale0, dummy_target, dummy_design

    def _conjugate_pieces(
        self,
        target: npt.NDArray[np.float64],
        design: npt.NDArray[np.float64],
        prior: _Prior | None = None,
    ) -> tuple[_ConjugatePosterior, float, int]:
        """Posterior, dummy-corrected log marginal likelihood, and dummy count.

        Args:
            target: The effective-sample target block.
            design: The effective-sample design.
            prior: The prior to update under; the model's own when omitted.

        Returns:
            ``(posterior, log_ml, n_dummy)``.

        Raises:
            SpecificationError: If the prior is unusable.
            NumericalError: If a posterior scale degenerates.
        """
        omega, mean, scale0, dummy_target, dummy_design = self._conjugate_inputs(prior)
        df0 = float(self.k_endog + 2)
        n_dummy = int(dummy_target.shape[0])
        if n_dummy:
            full_target = np.vstack([target, dummy_target])
            full_design = np.vstack([design, dummy_design])
        else:
            full_target, full_design = target, design
        posterior = _conjugate_posterior(
            full_target, full_design, omega=omega, mean=mean, scale0=scale0, df0=df0
        )
        log_ml = posterior.log_ml
        if n_dummy:
            log_ml -= _conjugate_posterior(
                dummy_target, dummy_design, omega=omega, mean=mean, scale0=scale0, df0=df0
            ).log_ml
        return posterior, float(log_ml), n_dummy

    @staticmethod
    def _draw_conjugate(
        posterior: _ConjugatePosterior,
        n_draws: int,
        rng: np.random.Generator,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Independent draws of ``(B, Sigma)`` from one exact posterior.

        Args:
            posterior: The Normal-inverse-Wishart posterior to draw from.
            n_draws: Draws to produce.
            rng: Random generator.

        Returns:
            ``(beta_draws, sigma_draws)`` of shapes ``(S, w, k)`` and
            ``(S, k, k)``.
        """
        width = int(posterior.row_precision.shape[0])
        k = int(posterior.scale.shape[0])
        key_chol = np.linalg.cholesky(posterior.row_precision)
        row_factor = np.linalg.solve(key_chol, np.eye(width)).T
        beta_draws = np.empty((n_draws, width, k))
        sigma_draws = np.empty((n_draws, k, k))
        for s in range(n_draws):
            sigma = _draw_inverse_wishart(posterior.scale, posterior.df, rng)
            sigma_draws[s] = sigma
            shock = np.asarray(rng.standard_normal((width, k)), dtype=np.float64)
            beta_draws[s] = (
                posterior.coefficients + row_factor @ shock @ np.linalg.cholesky(sigma).T
            )
        return beta_draws, sigma_draws

    @property
    def observed(self) -> npt.NDArray[np.float64]:
        """The effective sample a replication is shaped like, ``(nobs, k)``."""
        return np.asarray(self._endog[self._order :], dtype=np.float64)

    def _prior_draws(
        self, n_draws: int, rng: np.random.Generator
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Independent draws of ``(B, Sigma)`` from the prior, dummy rows folded in.

        Dummy observations are part of the prior, so the prior drawn from
        is the Normal-inverse-Wishart updated on the dummy rows alone --
        the same object the marginal likelihood divides out.

        Args:
            n_draws: Draws to produce.
            rng: Random generator.

        Returns:
            ``(beta_draws, sigma_draws)`` of shapes ``(S, w, k)`` and
            ``(S, k, k)``.

        Raises:
            SpecificationError: If the prior is unusable.
        """
        omega, mean, scale0, dummy_target, dummy_design = self._conjugate_inputs()
        prior = _conjugate_posterior(
            dummy_target,
            dummy_design,
            omega=omega,
            mean=mean,
            scale0=scale0,
            df0=float(self.k_endog + 2),
        )
        return self._draw_conjugate(prior, n_draws, rng)

    def _replicate_prior(
        self,
        n_replications: int,
        rng: np.random.Generator,
        noise: Callable[[int, npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """Simulate the effective sample from each prior draw.

        The innovation law is the caller's, through ``noise``.

        Args:
            n_replications: Replicated data sets.
            rng: Random generator.
            noise: ``(nobs, sigma) -> (nobs, k)`` innovations for one draw.

        Returns:
            An ``(n_replications, nobs, k)`` array aligned with ``observed``.

        Raises:
            SpecificationError: If the count is not positive.
        """
        if n_replications < 1:
            raise SpecificationError(f"n_replications must be positive; got {n_replications}.")
        beta_draws, sigma_draws = self._prior_draws(n_replications, rng)
        p = self._order
        n_eff = self._endog.shape[0] - p
        out = np.empty((n_replications, n_eff, self.k_endog))
        for r in range(n_replications):
            out[r] = _simulate_vector_autoregression(
                beta_draws[r],
                noise(n_eff, sigma_draws[r]),
                order=p,
                trend=self._trend,
                presample=self._endog[:p],
                start=p + 1,
            )
        return out

    def prior_replications(
        self,
        n_replications: int = 200,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """Data sets the prior generates, shaped like the effective sample.

        Each replication draws ``(B, Sigma)`` from the prior -- dummy
        observations folded in, as they are part of it -- and simulates
        the sample from the observed presample with Gaussian innovations.
        Read the replicated statistics for what the prior deems plausible
        on the scale of the data: a Minnesota prior loose enough to admit
        explosive systems shows it here, before any sample is fitted.

        Args:
            n_replications: Replicated data sets.
            seed: Seed or generator.

        Returns:
            An array of shape ``(n_replications, nobs, k)`` aligned with
            ``observed``.

        Raises:
            SpecificationError: If the count is not positive or the prior
                is unusable.
        """
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

        def gaussian(n: int, sigma: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """Draw ``n`` Gaussian innovation vectors with covariance ``sigma``."""
            chol = np.linalg.cholesky(sigma)
            return np.asarray(rng.standard_normal((n, sigma.shape[0])) @ chol.T, dtype=np.float64)

        return self._replicate_prior(n_replications, rng, gaussian)

    def _fit_conjugate(
        self,
        *,
        n_draws: int,
        seed: int | np.random.Generator | None,
    ) -> _VectorConjugateFit:
        """Update the Normal-inverse-Wishart posterior exactly, then draw.

        Args:
            n_draws: Posterior draws of ``(B, Sigma)`` to retain.
            seed: Seed or generator, for reproducibility.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorConjugateFit`.

        Raises:
            SpecificationError: If the prior is unusable or the draw count
                is not positive.
            NumericalError: If a posterior scale degenerates.
        """
        if n_draws < 1:
            raise SpecificationError(f"n_draws must be positive; got {n_draws}.")
        target, design, n_eff = self._design()
        posterior, log_ml, n_dummy = self._conjugate_pieces(target, design)
        rng = np.random.default_rng(seed)
        beta_draws, sigma_draws = self._draw_conjugate(posterior, n_draws, rng)
        coef = posterior.coefficients
        fitted = design @ coef
        return _VectorConjugateFit(
            coefficient_stack=self._lag_blocks(coef),
            deterministic=coef[: self._n_deterministic_columns],
            beta_mean=coef,
            sigma_u=posterior.sigma_mean,
            beta_draws=beta_draws,
            sigma_draws=sigma_draws,
            log_marginal_likelihood=log_ml,
            posterior_df=posterior.df,
            resid=target - fitted,
            fittedvalues=fitted,
            nobs=n_eff,
            n_dummy=n_dummy,
        )

    def _fit_hierarchical(
        self,
        *,
        factory: Callable[[npt.NDArray[np.float64]], _Prior],
        hyper_names: tuple[str, ...],
        hyper_shapes: npt.NDArray[np.float64],
        hyper_scales: npt.NDArray[np.float64],
        start: npt.NDArray[np.float64],
        method: str,
        n_draws: int,
        n_burn: int,
        seed: int | np.random.Generator | None,
    ) -> _VectorHierarchicalFit:
        r"""Giannone-Lenza-Primiceri: treat the tightnesses as unknowns too.

        The hyperparameter posterior is ``p(theta | Y) proportional to
        p(Y | theta) p(theta)``, with ``p(Y | theta)`` the closed-form
        marginal likelihood and independent Gamma hyperpriors on the
        positive hyperparameters. Both treatments start from the posterior
        mode, found by direct optimization in log space. Empirical Bayes
        stops there and draws ``(B, Sigma)`` conditional on the mode; the
        full treatment runs an adaptive random-walk Metropolis chain over
        :math:`\log \theta` and draws one ``(B, Sigma)`` from the exact
        conditional posterior at every kept state, so the retained draws
        marginalize over the hyperparameters and the bands stop pretending
        the tightness was known.

        Args:
            factory: Maps a hyperparameter vector to the prior it names.
            hyper_names: One label per hyperparameter.
            hyper_shapes: Gamma hyperprior shape per hyperparameter.
            hyper_scales: Gamma hyperprior scale per hyperparameter.
            start: Initial hyperparameter vector, positive.
            method: ``"full"`` or ``"empirical"``.
            n_draws: Kept ``(B, Sigma)`` draws.
            n_burn: Burn-in Metropolis iterations (full method only).
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorHierarchicalFit`.

        Raises:
            SpecificationError: If the method is unknown or the counts are
                not positive.
            NumericalError: If the mode search fails outright.
        """
        if method not in ("full", "empirical"):
            raise SpecificationError(f"method must be 'full' or 'empirical'; got {method!r}.")
        if n_draws < 1 or n_burn < 0:
            raise SpecificationError(
                f"n_draws must be positive and n_burn non-negative; got {n_draws}, {n_burn}."
            )
        target, design, n_eff = self._design()
        d = len(hyper_names)

        def pieces(theta: npt.NDArray[np.float64]) -> tuple[_ConjugatePosterior, float, int]:
            """Conjugate posterior, log marginal likelihood, and dummy-row count at ``theta``."""
            return self._conjugate_pieces(target, design, factory(theta))

        def log_posterior(
            theta: npt.NDArray[np.float64],
        ) -> tuple[float, _ConjugatePosterior | None, int]:
            """Log marginal likelihood plus the log gamma hyperprior at ``theta``.

            ``-inf`` where the conjugate update fails.
            """
            try:
                posterior, log_ml, n_dummy = pieces(theta)
            except NumericalError:
                return -np.inf, None, 0
            log_hyper = float(np.sum(sst.gamma.logpdf(theta, hyper_shapes, scale=hyper_scales)))
            return log_ml + log_hyper, posterior, n_dummy

        def negative(log_theta: npt.NDArray[np.float64]) -> float:
            """Negative log posterior in log hyperparameters, for the optimizer.

            A point where it is undefined scores ``1e12``.
            """
            value, _, _ = log_posterior(np.exp(log_theta))
            return -value if np.isfinite(value) else 1e12

        search = minimize(negative, np.log(start), method="Nelder-Mead")
        mode = np.asarray(np.exp(search.x), dtype=np.float64)
        mode_value, mode_posterior, mode_dummy = log_posterior(mode)
        if mode_posterior is None:
            raise NumericalError(
                "the hyperparameter mode search ended at a degenerate point; "
                "the sample cannot support this hierarchy."
            )
        _, mode_lml, _ = pieces(mode)
        rng = np.random.default_rng(seed)
        if method == "empirical":
            beta_draws, sigma_draws = self._draw_conjugate(mode_posterior, n_draws, rng)
            hyper_draws = np.zeros((0, d))
            acceptance = float("nan")
        else:
            current = np.log(mode)
            current_value = mode_value
            current_posterior = mode_posterior
            step = 0.2
            accepted = 0
            proposed = 0
            beta_draws = np.empty((n_draws, self.n_regressors, self.k_endog))
            sigma_draws = np.empty((n_draws, self.k_endog, self.k_endog))
            hyper_draws = np.empty((n_draws, d))
            kept = 0
            for iteration in range(n_burn + n_draws):
                candidate = current + step * np.asarray(rng.standard_normal(d), dtype=np.float64)
                value, posterior, _ = log_posterior(np.exp(candidate))
                proposed += 1
                if np.log(rng.random()) < value - current_value:
                    current, current_value = candidate, value
                    assert posterior is not None
                    current_posterior = posterior
                    accepted += 1
                if iteration < n_burn:
                    if (iteration + 1) % 50 == 0:
                        rate = accepted / proposed
                        step *= 1.1 if rate > 0.3 else 0.9
                        accepted = proposed = 0
                    continue
                block, cov = self._draw_conjugate(current_posterior, 1, rng)
                beta_draws[kept] = block[0]
                sigma_draws[kept] = cov[0]
                hyper_draws[kept] = np.exp(current)
                kept += 1
            acceptance = accepted / proposed if proposed else float("nan")
        beta_mean = beta_draws.mean(axis=0)
        fitted = design @ beta_mean
        return _VectorHierarchicalFit(
            coefficient_stack=self._lag_blocks(beta_mean),
            deterministic=beta_mean[: self._n_deterministic_columns],
            beta_mean=beta_mean,
            sigma_u=sigma_draws.mean(axis=0),
            beta_draws=beta_draws,
            sigma_draws=sigma_draws,
            log_marginal_likelihood=mode_lml,
            posterior_df=mode_posterior.df,
            resid=target - fitted,
            fittedvalues=fitted,
            nobs=n_eff,
            n_dummy=mode_dummy,
            hyper_names=hyper_names,
            hyper_mode=mode,
            hyper_draws=hyper_draws,
            acceptance=float(acceptance),
            method=method,
        )


class _StudentBayesianVectorAutoRegressionModel[R](_BayesianVectorAutoRegressionModel[R]):
    r"""Estimation engine of the Bayesian VAR with Student-t innovations.

    The t distribution enters as its scale mixture of normals: each
    observation carries a latent precision weight ``w_t ~ Gamma(nu/2,
    nu/2)``, and conditional on the weights the model is exactly the
    conjugate Normal-inverse-Wishart VAR on rescaled rows. The Gibbs sampler
    therefore alternates three exact conditionals: ``(B, Sigma)`` from the
    weighted conjugate update, the weights from their Gamma conditionals,
    and -- when the degrees of freedom are not stated -- ``nu`` from its
    conditional on a fixed grid, which is exact and immune to tuning.

    Conjugacy of the prior is required and verified exactly as in the
    Gaussian model: the weighted update is still a Normal-inverse-Wishart
    update. Dummy observations ride along unweighted -- they are prior
    content, and the tails belong to the data.

    The likelihood is

    .. math::

       u_t \mid w_t \sim \mathcal{N}(0, \Sigma / w_t),
       \qquad w_t \sim \mathrm{Gamma}(\nu / 2,\; \nu / 2),

    which integrates to a multivariate Student-t with :math:`\nu` degrees
    of freedom.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.student.StudentBVAR` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._VectorStudentFit` -- what
          ``_fit_student`` returns.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. With the degrees
        of freedom unstated they are sampled, and each observation carries a
        posterior mean weight:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((200, 2))
        >>> for t in range(1, 200):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)

        >>> from cultivars_engine._internals._priors import _Prior
        >>> class Conjugate(_Prior):
        ...     def coefficient_mean(self, context):
        ...         return np.zeros((context.width, context.k_endog))
        ...
        ...     def coefficient_variance(self, context):
        ...         return np.outer(np.full(context.width, 0.25), context.scales**2)
        ...
        ...     def _label(self):
        ...         return "conjugate ridge"

        >>> from cultivars_engine._internals._models import (
        ...     _StudentBayesianVectorAutoRegressionModel,
        ... )
        >>> class Model(_StudentBayesianVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_student(**controls)
        >>> model = Model(y, order=1, prior=Conjugate())
        >>> fit = model.fit(df=None, n_draws=120, n_burn=20, thin=1, seed=0)
        >>> fit.df_draws.shape, fit.weight_mean.shape, fit.beta_draws.shape
        ((100,), (199,), (100, 3, 2))
        >>> model.fit(df=5.0, n_draws=120, n_burn=20, thin=1, seed=0).df_draws.shape
        (0,)
    """

    __slots__ = ()

    def _draw_degrees(
        self,
        weights: npt.NDArray[np.float64],
        rng: np.random.Generator,
    ) -> float:
        r"""Draw the degrees of freedom from their exact grid conditional.

        :math:`p(\nu \mid w)` is a product of Gamma densities in the weights with a
        flat prior on the grid; evaluating it on a fixed grid and sampling
        the normalized probabilities is an exact Gibbs step, trades no
        correctness for tuning, and caps the tail index at the grid's top --
        beyond which the t and the Gaussian are indistinguishable anyway.

        Args:
            weights: The current latent precision weights.
            rng: Random generator.

        Returns:
            The drawn degrees of freedom.
        """
        n = weights.shape[0]
        log_sum = float(np.log(weights).sum())
        total = float(weights.sum())
        half = 0.5 * _STUDENT_DF_GRID
        log_kernel = (
            n * (half * np.log(half) - gammaln(half)) + (half - 1.0) * log_sum - half * total
        )
        log_kernel -= log_kernel.max()
        probability = np.exp(log_kernel)
        probability /= probability.sum()
        return float(rng.choice(_STUDENT_DF_GRID, p=probability))

    def prior_replications(
        self,
        n_replications: int = 200,
        *,
        df: float | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """Data sets the prior generates, with Student-t innovations.

        ``(B, Sigma)`` come from the Normal-inverse-Wishart prior as in the
        conjugate model; the degrees of freedom are the stated value, or
        -- when ``None``, as at fit -- one draw per replication from the
        flat prior on the estimation grid.

        Args:
            n_replications: Replicated data sets.
            df: Degrees of freedom, above two, or ``None`` for the grid prior.
            seed: Seed or generator.

        Returns:
            An array of shape ``(n_replications, nobs, k)`` aligned with
            ``observed``.

        Raises:
            SpecificationError: If the count is not positive, the stated
                degrees of freedom do not admit a covariance, or the prior
                is unusable.
        """
        if df is not None and df <= 2.0:
            raise SpecificationError(
                f"df must exceed 2 for the innovations to have a covariance; got {df}."
            )
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

        def student(n: int, sigma: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            """Draw ``n`` Student-t innovation vectors with scale matrix ``sigma``.

            A Gaussian scale mixture. The degrees of freedom are the stated
            ``df``, or one draw from the prior grid when none is stated.
            """
            nu = float(df) if df is not None else float(rng.choice(_STUDENT_DF_GRID))
            chol = np.linalg.cholesky(sigma)
            mixing = rng.gamma(0.5 * nu, 2.0 / nu, size=n)
            shocks = rng.standard_normal((n, sigma.shape[0])) / np.sqrt(mixing)[:, None]
            return np.asarray(shocks @ chol.T, dtype=np.float64)

        return self._replicate_prior(n_replications, rng, student)

    def _fit_student(
        self,
        *,
        df: float | None,
        n_draws: int,
        n_burn: int,
        thin: int,
        seed: int | np.random.Generator | None,
    ) -> _VectorStudentFit:
        """Gibbs on the scale-mixture representation of the t likelihood.

        Each sweep draws the coefficients and covariance given the weights,
        then the weights given the tail index, then -- when it is estimated --
        the tail index given the new weights. That is a valid ordering, but
        it means the tail index stored at a kept sweep and the weights
        accumulated at the same sweep are not one joint draw: the weights
        were drawn under the previous sweep's tail index. The posterior mean
        of the weights is unaffected. Pairing a kept ``df`` with that sweep's
        weights, as a joint sample, is not supported by what is stored.

        Args:
            df: Degrees of freedom, above two -- or ``None`` to give the
                tail index a posterior of its own on a fixed grid.
            n_draws: Total sampler iterations.
            n_burn: Burn-in iterations discarded.
            thin: Keep every ``thin``-th post-burn draw.
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorStudentFit`.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent, the
                stated degrees of freedom do not admit a covariance, or the
                prior is unusable.
            NumericalError: If a conditional draw collapses.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        if df is not None and df <= 2.0:
            raise SpecificationError(
                f"df must exceed 2 for the innovations to have a covariance; "
                f"got {df}. Pass df=None to give the tail index a posterior."
            )
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        target, design, n_eff = self._design()
        omega, mean, scale0, dummy_target, dummy_design = self._conjugate_inputs()
        k = self.k_endog
        width = self.n_regressors
        df0 = float(k + 2)
        n_dummy = int(dummy_target.shape[0])
        weights = np.ones(n_eff)
        nu = float(df) if df is not None else _STUDENT_DF_START
        keep = (n_draws - n_burn + thin - 1) // thin
        beta_kept = np.empty((keep, width, k))
        sigma_kept = np.empty((keep, k, k))
        df_kept = np.empty(keep)
        weight_sum = np.zeros(n_eff)
        kept = 0
        for iteration in range(n_draws):
            root = np.sqrt(weights)
            rows_target = target * root[:, None]
            rows_design = design * root[:, None]
            if n_dummy:
                rows_target = np.vstack([rows_target, dummy_target])
                rows_design = np.vstack([rows_design, dummy_design])
            posterior = _conjugate_posterior(
                rows_target, rows_design, omega=omega, mean=mean, scale0=scale0, df0=df0
            )
            beta_block, sigma_block = self._draw_conjugate(posterior, 1, rng)
            beta, sigma = beta_block[0], sigma_block[0]
            resid = target - design @ beta
            quadratic = np.einsum("ti,ij,tj->t", resid, np.linalg.inv(sigma), resid)
            weights = np.asarray(
                rng.gamma(0.5 * (nu + k), 2.0 / (nu + quadratic)), dtype=np.float64
            )
            if df is None:
                # ``weights`` above were drawn under the previous ``nu``; the
                # pair stored below is therefore not one joint draw.
                nu = self._draw_degrees(weights, rng)
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                beta_kept[kept] = beta
                sigma_kept[kept] = sigma
                df_kept[kept] = nu
                weight_sum += weights
                kept += 1
        beta_mean = beta_kept.mean(axis=0)
        fitted = design @ beta_mean
        return _VectorStudentFit(
            coefficient_stack=self._lag_blocks(beta_mean),
            deterministic=beta_mean[: self._n_deterministic_columns],
            beta_mean=beta_mean,
            sigma_u=sigma_kept.mean(axis=0),
            beta_draws=beta_kept,
            sigma_draws=sigma_kept,
            df=float(df_kept.mean()),
            df_draws=df_kept if df is None else np.zeros(0),
            weight_mean=weight_sum / max(kept, 1),
            resid=target - fitted,
            fittedvalues=fitted,
            nobs=n_eff,
            n_dummy=n_dummy,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )


class _VolatilityBayesianVectorAutoRegressionModel[R](_VectorAutoRegressionModel[R]):
    r"""Estimation engine of the Bayesian VAR with stochastic volatility.

    Constant coefficients, drifting covariance: ``Sigma_t = A^{-1} H_t
    A^{-T}`` with a constant unit-lower ``A`` and random-walk log variances
    -- the Carriero-Clark-Marcellino object, assembled from the same blocks
    as the Primiceri sampler with the coefficient drift switched off. The
    coefficient draw is the *joint* generalized-least-squares conditional
    over all equations, exact by construction, which sidesteps the
    equation-at-a-time factorization whose original ordering required the
    2022 corrigendum.

    Conjugacy is not needed here and not demanded: the GLS draw handles any
    diagonal prior variance, so Litterman's cross-equation weight is
    admissible again. What is refused is dummy-observation content -- an
    artificial row has no date, so under time-varying volatility it has no
    covariance to be weighted by.

    The model is

    .. math::

       y_t = B^\top x_t + A^{-1} \Lambda_t^{1/2} \varepsilon_t,
       \qquad \Lambda_t = \operatorname{diag}(e^{h_{1t}}, \ldots,
       e^{h_{kt}}), \qquad h_{it} = h_{i,t-1} + \gamma_i \eta_{it}.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.volatility.BVARSV` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._VectorVolatilityFit` --
          what ``_fit_volatility`` returns.
        * :class:`~cultivars_engine._internals._models._TimeVaryingVectorAutoRegressionModel`
          -- the same volatility block with drifting coefficients.

    References:
        Carriero, A., Clark, T. E. and Marcellino, M. (2019). Large Bayesian
        vector autoregressions with stochastic volatility and non-conjugate
        priors. *Journal of Econometrics*, 212(1), 137-154.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. Any prior with
        finite variances and no dummy rows is admissible:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.1], [-0.2, 0.3]])
        >>> y = np.zeros((200, 2))
        >>> for t in range(1, 200):
        ...     y[t] = lag @ y[t - 1] + rng.standard_normal(2)

        >>> from cultivars_engine._internals._priors import _Prior
        >>> class Ridge(_Prior):
        ...     def coefficient_mean(self, context):
        ...         return np.zeros((context.width, context.k_endog))
        ...
        ...     def coefficient_variance(self, context):
        ...         return np.full((context.width, context.k_endog), 0.25)
        ...
        ...     def _label(self):
        ...         return "ridge"
        >>> from cultivars_engine._internals._models import (
        ...     _VolatilityBayesianVectorAutoRegressionModel,
        ... )
        >>> class Model(_VolatilityBayesianVectorAutoRegressionModel[object]):
        ...     def fit(self, **controls):
        ...         return self._fit_volatility(**controls)
        >>> fit = Model(y, order=1, prior=Ridge()).fit(
        ...     n_draws=60, n_burn=20, thin=1, k_vol=0.1, seed=0
        ... )
        >>> fit.h_draws.shape, fit.impact_draws.shape, fit.vol_of_vol.shape
        ((40, 199, 2), (40, 2, 2), (2,))
    """

    __slots__ = ()

    def _volatility_inputs(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Validate the prior and return its moments.

        Returns:
            ``(mean, variance)``, each ``(w, k)``.

        Raises:
            SpecificationError: If the prior is absent, improper, or
                contributes dummy observations.
        """
        context = self._prior_context()
        prior = self._prior
        if not prior._components():
            raise SpecificationError(
                "a stochastic-volatility BVAR needs a proper prior; construct "
                "with prior=MinnesotaPrior(...) or another finite-variance "
                "prior."
            )
        variance = prior.coefficient_variance(context)
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
            raise SpecificationError(
                "the prior leaves some coefficient variances infinite or "
                "non-positive; give every coefficient a finite prior "
                "variance."
            )
        dummy_target, _ = prior.dummy_observations(context)
        if dummy_target.shape[0]:
            raise SpecificationError(
                "dummy observations have no date, so under time-varying "
                "volatility they have no covariance to be weighted by; state "
                "this prior entirely in moments (drop sum-of-coefficients "
                "and dummy-initial-observation components)."
            )
        return prior.coefficient_mean(context), variance

    def _fit_volatility(
        self,
        *,
        n_draws: int,
        n_burn: int,
        thin: int,
        k_vol: float,
        seed: int | np.random.Generator | None,
    ) -> _VectorVolatilityFit:
        """Gibbs over coefficients, orthogonalization, and volatility paths.

        Args:
            n_draws: Total sampler iterations.
            n_burn: Burn-in iterations discarded.
            thin: Keep every ``thin``-th post-burn draw.
            k_vol: Prior scale of the log-volatility random walk.
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VectorVolatilityFit`.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent or
                the prior is unusable.
            NumericalError: If a conditional draw collapses.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        target, design, n_eff = self._design()
        prior_mean, prior_variance = self._volatility_inputs()
        k, width = self.k_endog, self.n_regressors
        context = self._prior_context()
        point = _posterior_coefficients(target, design, self._prior, context).coefficients
        resid0 = target - design @ point
        sigma0 = resid0.T @ resid0 / max(n_eff - width, 1)
        a_mat, log_diag0 = _TimeVaryingVectorAutoRegressionModel._triangularize(sigma0)
        h_path = np.tile(log_diag0, (n_eff, 1))
        vol_of_vol = np.full(k, k_vol**2)
        a_prior_prec = 0.1
        beta = point
        prior_precision_vector = (1.0 / prior_variance).T.ravel()
        prior_mean_vector = prior_mean.T.ravel()
        keep = (n_draws - n_burn + thin - 1) // thin
        beta_kept = np.empty((keep, width, k))
        sigma_kept = np.empty((keep, k, k))
        h_kept = np.empty((keep, n_eff, k))
        impact_kept = np.empty((keep, k, k))
        vol_kept = np.empty((keep, k))
        kept = 0
        for iteration in range(n_draws):
            inverse_sigmas = np.einsum("ji,tj,jl->til", a_mat, np.exp(-h_path), a_mat)
            precision = np.einsum("tij,ta,tb->iajb", inverse_sigmas, design, design).reshape(
                k * width, k * width
            )
            precision[np.diag_indices_from(precision)] += prior_precision_vector
            moment = np.einsum("til,tl,ta->ia", inverse_sigmas, target, design).ravel()
            moment = moment + prior_precision_vector * prior_mean_vector
            solution = np.linalg.solve(precision, moment)
            chol = np.linalg.cholesky(precision)
            shock = np.asarray(rng.standard_normal(k * width), dtype=np.float64)
            draw = solution + np.linalg.solve(chol.T, shock)
            beta = draw.reshape(k, width).T

            resid = target - design @ beta
            _draw_triangular_volatility_block(
                resid,
                a_mat,
                h_path,
                vol_of_vol,
                log_diag0=log_diag0,
                k_vol=k_vol,
                a_prior_prec=a_prior_prec,
                rng=rng,
            )
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                a_inv = np.linalg.inv(a_mat)
                beta_kept[kept] = beta
                impact_kept[kept] = a_inv
                h_kept[kept] = h_path
                vol_kept[kept] = vol_of_vol
                sigma_kept[kept] = (a_inv * np.exp(h_path[-1])[None, :]) @ a_inv.T
                kept += 1
        beta_mean = beta_kept.mean(axis=0)
        fitted = design @ beta_mean
        return _VectorVolatilityFit(
            coefficient_stack=self._lag_blocks(beta_mean),
            deterministic=beta_mean[: self._n_deterministic_columns],
            beta_mean=beta_mean,
            sigma_u=sigma_kept.mean(axis=0),
            beta_draws=beta_kept,
            sigma_draws=sigma_kept,
            h_draws=h_kept,
            impact_draws=impact_kept,
            vol_of_vol=vol_kept.mean(axis=0),
            resid=target - fitted,
            fittedvalues=fitted,
            nobs=n_eff,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )


class _UnobservedComponentsModel[R](_UnivariateModel[R]):
    r"""Estimation engine for structural time-series (unobserved-components) models.

    Owns the specification and the maximum-likelihood machinery: the
    public class validates nothing further and calls
    ``_fit_structural``. The likelihood is exact Gaussian through the
    Kalman filter under the approximate-diffuse initialization the system
    builder documents, so the fit carries a genuine ``llf`` and supports
    information criteria.

    The model is

    .. math::

       y_t = \mu_t + \psi_t + \gamma_t + \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma_\varepsilon^2),

    with :math:`\mu_t` the trend, :math:`\psi_t` the cycle and
    :math:`\gamma_t` the seasonal, the last two present when asked for.

    Args:
        endog: The observed series.
        trend: ``"level"`` (local level), ``"lltrend"`` (local linear
            trend), or ``"smooth"`` (integrated random walk).
        cycle: Whether to include a damped stochastic cycle.
        seasonal: Trigonometric seasonal period, or ``None``.

    Raises:
        SpecificationError: If the trend or seasonal specification is
            unrecognized or degenerate.
        DimensionError: If the series is too short to identify the
            specification.

    Note:
        The sample must hold at least ``3 m + 10`` observations for ``m``
        states. The cost grows quickly with the components: a local level on
        200 observations took 0.2 seconds, and a local linear trend with a
        cycle and a quarterly seasonal took 6.5.

    See Also:
        * :class:`~cultivars.univariate.unobserved_components.UnobservedComponents`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._StructuralFit` -- what
          ``_fit_structural`` returns.
        * :class:`~cultivars_engine._internals._objectives._StructuralObjective`
          -- the likelihood surface.

    References:
        Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and
        the Kalman Filter*. Cambridge University Press.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. A random-walk
        level observed with noise:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _UnobservedComponentsModel
        >>> class Model(_UnobservedComponentsModel[object]):
        ...     def fit(self):
        ...         return self._fit_structural()
        >>> rng = np.random.default_rng(0)
        >>> level = np.cumsum(0.3 * rng.standard_normal(200))
        >>> y = level + rng.standard_normal(200)
        >>> fit = Model(y, trend="level").fit()
        >>> fit.n_params, fit.nobs, fit.smoothed_state.shape, list(fit.slices)
        (2, 200, (200, 1), ['level'])
        >>> bool(0.5 < fit.params.sigma2_irregular < 1.5), fit.params.sigma2_slope is None
        (True, True)
        >>> bool(np.corrcoef(fit.smoothed_state[:, 0], level)[0, 1] > 0.8)
        True
        >>> Model(y[:10], trend="level")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: series of length 10 is too short for ...
    """

    __slots__ = ("_cycle", "_seasonal", "_trend")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        trend: str = "level",
        cycle: bool = False,
        seasonal: int | None = None,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        if trend not in ("level", "lltrend", "smooth"):
            raise SpecificationError(
                f"trend must be 'level', 'lltrend', or 'smooth'; got {trend!r}."
            )
        if seasonal is not None and seasonal < 2:
            raise SpecificationError(f"a seasonal period must be at least 2; got {seasonal}.")
        self._trend = trend
        self._cycle = bool(cycle)
        self._seasonal = None if seasonal is None else int(seasonal)
        m = (
            (1 if trend == "level" else 2)
            + (2 if cycle else 0)
            + (0 if self._seasonal is None else self._seasonal - 1)
        )
        self._ensure_length(3 * m + 10, f"structural model with {m} states")

    @property
    def trend(self) -> str:
        """The trend specification."""
        return self._trend

    @property
    def cycle(self) -> bool:
        """Whether the damped stochastic cycle is present."""
        return self._cycle

    @property
    def seasonal(self) -> int | None:
        """The trigonometric seasonal period, or ``None``."""
        return self._seasonal

    @abstractmethod
    def fit(self) -> R:
        """Estimate the specification and return the public result."""

    def _fit_structural(self) -> _StructuralFit:
        """Maximize the exact likelihood and smooth every component."""
        objective = _StructuralObjective(
            endog=self._endog,
            trend=self._trend,
            cycle=self._cycle,
            seasonal=self._seasonal,
        )
        params, llf = _maximize_likelihood(objective)
        model, slices = _LinearGaussianStateSpace._from_structural_system(
            params, trend=self._trend, cycle=self._cycle, seasonal=self._seasonal
        )
        smoothed = model.smooth(self._endog)
        n_params = objective.starts()[0].shape[0]
        return _StructuralFit(
            params=params,
            llf=llf,
            n_params=n_params,
            nobs=int(self._endog.shape[0]),
            smoothed_state=smoothed.smoothed_state,
            smoothed_state_cov=smoothed.smoothed_state_cov,
            slices=slices,
        )


class _StochasticVolatilityModel[R](_UnivariateModel[R]):
    r"""Estimation engine of the log-AR(1) stochastic-volatility model.

    Owns the specification and four estimators that answer different
    questions about the same model:

    - :meth:`_fit_quasi` -- Harvey-Ruiz-Shephard quasi-maximum likelihood
      on the linearized model: deterministic, fast, consistent, and the
      warm start for everything else.
    - :meth:`_fit_particle` -- simulated maximum likelihood on the
      particle filter's estimate under common random numbers: a point
      estimate on the exact likelihood.
    - :meth:`_sample_gibbs` -- Kim-Shephard-Chib mixture Gibbs sampling:
      the exact posterior up to the seven-component approximation of
      :math:`\log \chi^2_1`.
    - :meth:`_sample_chain` -- particle marginal Metropolis-Hastings: the
      exact posterior with no approximation, at particle-filter cost per
      draw. The two samplers target the same prior, so they should agree,
      and disagreement is the diagnostic that the mixture approximation
      is binding.

    The model is

    .. math::

       y_t = c + e^{h_t / 2}\, \varepsilon_t,
       \qquad h_{t+1} = \mu + \phi\, (h_t - \mu) + \sigma\, \eta_t,

    with :math:`\varepsilon_t` standard normal or Student-t and
    :math:`\operatorname{corr}(\varepsilon_t, \eta_t) = \rho` under
    leverage.

    Args:
        endog: The observed series.
        mean: ``"constant"`` to estimate the observation mean, ``"zero"``
            to fix it.
        dist: ``"normal"`` or ``"t"`` observation noise.
        leverage: Whether the two innovations are correlated.

    Raises:
        SpecificationError: If ``mean`` or ``dist`` is unrecognized.
        DimensionError: If the series is too short.

    Note:
        Leverage is estimated by the particle estimator only: the
        quasi-likelihood discards the sign of the return and the samplers
        carry no coordinate for the correlation, so all three refuse a
        leveraged model.

    See Also:
        * :class:`~cultivars.univariate.stochastic_volatility.SV` -- the public
          model.
        * :class:`~cultivars_engine._internals._fits._StochasticVolatilityFit`
          -- what the two point estimators return.
        * :class:`~cultivars_engine._internals._fits._VolatilityDrawsFit` --
          what the Gibbs sampler returns.
        * :class:`~cultivars_engine._internals._fits._ParticleChainFit` -- what
          the particle chain returns.
        * :class:`~cultivars_engine._internals._priors._VolatilityPrior` -- the
          samplers' prior.

    References:
        Harvey, A. C., Ruiz, E. and Shephard, N. (1994). Multivariate
        stochastic variance models. *The Review of Economic Studies*, 61(2),
        247-264.

        Kim, S., Shephard, N. and Chib, S. (1998). Stochastic volatility:
        likelihood inference and comparison with ARCH models. *The Review of
        Economic Studies*, 65(3), 361-393.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The quasi-
        likelihood fit and a short Gibbs run on one series:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> h = np.zeros(400)
        >>> for t in range(1, 400):
        ...     h[t] = 0.95 * h[t - 1] + 0.25 * rng.standard_normal()
        >>> returns = np.exp(h / 2.0) * rng.standard_normal(400)

        >>> from cultivars_engine._internals._models import _StochasticVolatilityModel
        >>> from cultivars_engine._internals._priors import _VolatilityPrior
        >>> class Model(_StochasticVolatilityModel[object]):
        ...     def fit(self):
        ...         return self._fit_quasi()
        >>> model = Model(returns)
        >>> model.mean_spec, model.heavy_tailed, model.leveraged
        ('constant', False, False)
        >>> fit = model.fit()
        >>> fit.n_params, fit.nobs, bool(0.5 < fit.params.phi < 1.0)
        (4, 400, True)
        >>> draws = model._sample_gibbs(
        ...     n_draws=60, n_burn=20, thin=1, prior=_VolatilityPrior(), seed=0
        ... )
        >>> draws.phi_draws.shape, draws.h_draws.shape
        ((40,), (40, 400))
        >>> model.prior_replications(4, seed=0).shape
        (4, 400)
        >>> Model(returns, leverage=True).fit()  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: quasi-maximum likelihood cannot ...
    """

    __slots__ = ("_leverage", "_mean_spec", "_tails")

    def __init__(
        self,
        endog: npt.ArrayLike,
        *,
        mean: str = "constant",
        dist: str = "normal",
        leverage: bool = False,
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        if mean not in ("constant", "zero"):
            raise SpecificationError(f"mean must be 'constant' or 'zero'; got {mean!r}.")
        if dist not in ("normal", "t"):
            raise SpecificationError(f"dist must be 'normal' or 't'; got {dist!r}.")
        if dist == "t" and leverage:
            raise SpecificationError(
                "heavy tails and leverage are not offered together: the leverage "
                "correlation attaches to the Gaussian kernel of the t innovation, "
                "which the return alone does not reveal. Fit one departure at a time."
            )
        self._mean_spec = mean
        self._tails = dist == "t"
        self._leverage = bool(leverage)
        self._ensure_length(50, "a stochastic-volatility model")

    @property
    def mean_spec(self) -> str:
        """Whether the observation mean is estimated or fixed at zero."""
        return self._mean_spec

    @property
    def heavy_tailed(self) -> bool:
        """Whether the observation noise is Student-t."""
        return self._tails

    @property
    def leveraged(self) -> bool:
        """Whether the innovations are correlated."""
        return self._leverage

    @property
    def _n_mean(self) -> int:
        """Free parameters spent on the observation mean."""
        return 1 if self._mean_spec == "constant" else 0

    def _resolved_mean(self) -> float:
        """The sample mean, or zero."""
        return float(np.mean(self._endog)) if self._mean_spec == "constant" else 0.0

    @property
    def observed(self) -> npt.NDArray[np.float64]:
        """The series a replication is shaped like, ``(n,)``."""
        return np.asarray(self._endog, dtype=np.float64)

    def prior_replications(
        self,
        n_replications: int = 200,
        *,
        prior: _VolatilityPrior | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        r"""Series the prior generates, one per prior draw of ``(mu, phi, sigma2)``.

        The prior is the samplers' prior, stated through the same record:
        Gaussian ``mu``, Beta on :math:`(\phi + 1) / 2`, inverse-gamma
        ``sigma2``; under heavy tails :math:`\nu - 2` is exponential with the
        Gibbs sampler's rate. The observation mean, on which the samplers
        put no informative prior, is held at the sample mean (or zero), as
        the particle chain holds it. Each replication starts its log
        variance from the stationary distribution the draw implies.

        Args:
            n_replications: Replicated series.
            prior: The volatility prior; the Kim-Shephard-Chib default
                when omitted.
            seed: Seed or generator.

        Returns:
            An array of shape ``(n_replications, n)`` aligned with
            ``observed``.

        Raises:
            SpecificationError: If the count is not positive or the model
                carries leverage, on which the samplers state no prior.
        """
        if n_replications < 1:
            raise SpecificationError(f"n_replications must be positive; got {n_replications}.")
        if self._leverage:
            raise SpecificationError(
                "prior replications are not offered with leverage: the samplers do not carry "
                "the leverage correlation and state no prior on it."
            )
        prior = _VolatilityPrior() if prior is None else prior
        m0, v0 = prior.mu
        a, b = prior.phi
        shape0, rate0 = prior.sigma2
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        n = int(self._endog.shape[0])
        mean = self._resolved_mean()
        out = np.empty((n_replications, n))
        for r in range(n_replications):
            mu = m0 + float(np.sqrt(v0)) * rng.standard_normal()
            phi = float(np.clip(2.0 * rng.beta(a, b) - 1.0, -0.9999, 0.9999))
            sigma2 = _draw_inverse_gamma(shape0, rate0, rng)
            nu = 2.0 + rng.exponential(1.0 / _NU_PRIOR_RATE) if self._tails else None
            out[r], _ = _simulate_stochastic_volatility(
                n, mu=mu, phi=phi, sigma2=sigma2, mean=mean, rng=rng, nu=nu
            )
        return out

    @abstractmethod
    def fit(self) -> R:
        """Estimate the specification and return the public result."""

    # -- reparameterization shared by the particle fit and the chain -------

    @staticmethod
    def _unpack(theta: npt.NDArray[np.float64], mean: float) -> _StochasticVolatilityParameters:
        """``(mu, arctanh phi, log sigma2)`` to the parameter record.

        Args:
            theta: The unconstrained vector.
            mean: The observation mean, which is not part of the vector.

        Returns:
            The parameter record on its natural scale.
        """
        return _StochasticVolatilityParameters(
            mu=float(theta[0]),
            phi=float(np.tanh(theta[1])),
            sigma2=float(np.exp(theta[2])),
            mean=mean,
        )

    @staticmethod
    def _pack(params: _StochasticVolatilityParameters) -> npt.NDArray[np.float64]:
        """The parameter record to ``(mu, arctanh phi, log sigma2)``.

        Args:
            params: The parameter record.

        Returns:
            The unconstrained vector. The persistence is clipped to ``0.999``
            in absolute value before the inverse transform.
        """
        return np.array(
            [params.mu, np.arctanh(np.clip(params.phi, -0.999, 0.999)), np.log(params.sigma2)]
        )

    # -- reparameterization of the particle fit, which carries the departures --

    @property
    def _n_departure(self) -> int:
        """Free parameters spent on heavy tails or leverage.

        One for ``nu`` and one for ``rho``.
        """
        return int(self._tails) + int(self._leverage)

    def _unpack_fit(
        self, theta: npt.NDArray[np.float64], mean: float
    ) -> _StochasticVolatilityParameters:
        r"""The particle fit's vector to the parameter record.

        The first three entries are those of :meth:`_unpack`. A heavy-tailed
        model appends :math:`\log(\nu - 2)` and a leveraged one
        :math:`\operatorname{arctanh} \rho`; the constructor refuses both at
        once, so the vector has three or four entries.

        Args:
            theta: The unconstrained vector.
            mean: The observation mean, which is not part of the vector.

        Returns:
            The parameter record on its natural scale. The correlation is
            clipped to ``0.995`` in absolute value so the residual transition
            variance stays positive.
        """
        base = self._unpack(theta, mean)
        nu = 2.0 + float(np.exp(theta[3])) if self._tails else None
        rho = float(np.clip(np.tanh(theta[3]), -0.995, 0.995)) if self._leverage else 0.0
        return _StochasticVolatilityParameters(
            mu=base.mu, phi=base.phi, sigma2=base.sigma2, mean=mean, nu=nu, rho=rho
        )

    def _pack_fit(self, params: _StochasticVolatilityParameters) -> npt.NDArray[np.float64]:
        r"""The parameter record to the particle fit's vector.

        Args:
            params: The parameter record, typically the quasi-likelihood warm
                start, which carries ``nu`` under heavy tails and no
                correlation.

        Returns:
            The unconstrained vector of :meth:`_unpack_fit`. A heavy-tailed
            start with no ``nu``, or one the quasi-likelihood ran to its upper
            bound, enters at a moderate value so the search starts where the
            likelihood still responds to the tails.
        """
        base = self._pack(params)
        if self._tails:
            excess = 6.0 if params.nu is None else float(np.clip(params.nu - 2.0, 0.5, 28.0))
            return np.append(base, np.log(excess))
        if self._leverage:
            return np.append(base, np.arctanh(np.clip(params.rho, -0.995, 0.995)))
        return base

    @staticmethod
    def _log_prior(theta: npt.NDArray[np.float64], *, prior: _VolatilityPrior) -> float:
        r"""The Gibbs sampler's prior, in the chain's unconstrained space.

        Gaussian on ``mu``, Beta on :math:`(\phi + 1) / 2`, inverse-gamma on
        ``sigma2``, with the Jacobians of ``tanh`` and ``exp`` so that the
        chain and the Gibbs sampler target the same posterior.

        Args:
            theta: ``(mu, arctanh phi, log sigma2)``.
            prior: The hyperparameters.

        Returns:
            The log prior density at ``theta``, up to an additive constant.
        """
        mu, z_phi, z_sig = float(theta[0]), float(theta[1]), float(theta[2])
        phi = np.tanh(z_phi)
        sigma2 = np.exp(z_sig)
        m0, v0 = prior.mu
        a, b = prior.phi
        shape0, rate0 = prior.sigma2
        value = -0.5 * (mu - m0) ** 2 / v0
        value += (a - 1.0) * np.log(0.5 * (1.0 + phi)) + (b - 1.0) * np.log(0.5 * (1.0 - phi))
        value += np.log(1.0 - phi**2)  # d phi / d z
        value += -(shape0 + 1.0) * np.log(sigma2) - rate0 / sigma2
        value += z_sig  # d sigma2 / d z
        return float(value)

    # -- estimators ---------------------------------------------------------

    def _refuse_leverage_in_samplers(self) -> None:
        """Refuse to sample a leveraged model.

        Raises:
            SpecificationError: If the model carries leverage. Neither sampler
                has a coordinate or a prior for the correlation, so a run
                would return the posterior of the model without it.
        """
        if self._leverage:
            raise SpecificationError(
                "the samplers are not offered with leverage: they do not carry the "
                "leverage correlation and state no prior on it. Use the particle estimator."
            )

    def _fit_quasi(self) -> _StochasticVolatilityFit:
        """Quasi-maximum likelihood on the linearized model.

        Returns:
            The packed fit. ``n_params`` counts ``nu`` under heavy tails.

        Raises:
            SpecificationError: If the model carries leverage, which the
                linearization cannot estimate.
        """
        if self._leverage:
            raise SpecificationError(
                "quasi-maximum likelihood cannot estimate leverage: it linearizes "
                "log (y - c)**2, which discards the sign of the return that the "
                "correlation is read from. Use the particle estimator."
            )
        return self._quasi_start()

    def _quasi_start(self) -> _StochasticVolatilityFit:
        """The quasi-likelihood fit, with no leverage check.

        The warm start of the particle estimator and of both samplers. Under
        leverage it is the fit of the model without the correlation, which is
        a start and not an estimate; :meth:`_fit_quasi` is the route that
        answers for the specification.

        Returns:
            The packed fit.
        """
        mean = self._resolved_mean()
        objective = _QuasiVolatilityObjective(
            endog=self._endog, mean=mean, heavy_tailed=self._tails
        )
        params, llf = _maximize_likelihood(objective)
        smoothed = _quasi_volatility_state_space(params).smooth(objective._log_squared())
        return _StochasticVolatilityFit(
            params=params,
            llf=llf,
            method="qml",
            n_params=3 + self._n_mean + int(self._tails),
            nobs=int(self._endog.shape[0]),
            log_variance=np.asarray(smoothed.smoothed_state[:, 0], dtype=np.float64),
            log_variance_std=np.sqrt(np.maximum(smoothed.smoothed_state_cov[:, 0, 0], 0.0)),
        )

    def _fit_particle(
        self, *, n_particles: int, seed: int | None, filter_method: str
    ) -> _StochasticVolatilityFit:
        """Simulated maximum likelihood under common random numbers.

        The search vector is that of :meth:`_unpack_fit`: the three
        log-variance parameters, then the degrees of freedom under heavy
        tails or the leverage correlation under leverage. Under leverage the
        start is the best of a coarse grid of correlations at the
        quasi-likelihood estimates, which carry no information on it.

        Args:
            n_particles: Particles per likelihood evaluation, at least 50.
            seed: The common seed that fixes the random numbers across
                evaluations.
            filter_method: Particle filter flavor.

        Returns:
            The packed fit.

        Raises:
            SpecificationError: If ``n_particles`` is below 50.
        """
        if n_particles < 50:
            raise SpecificationError(f"n_particles must be at least 50; got {n_particles}.")
        mean = self._resolved_mean()
        warm = self._quasi_start().params
        objective = _ParticleLikelihoodObjective(
            data=self._endog,
            build=lambda theta: _volatility_state_space(self._unpack_fit(theta, mean)),
            theta0=self._pack_fit(warm),
            n_particles=n_particles,
            filter_method=filter_method,
            seed=0 if seed is None else int(seed),
        )
        if self._leverage:
            # The warm start says nothing about the correlation, so profile it
            # on a coarse grid at the warm start and search from the best point.
            candidates = [
                np.append(objective.theta0[:3], np.arctanh(rho)) for rho in _LEVERAGE_START_GRID
            ]
            objective = replace(objective, theta0=min(candidates, key=objective))
        theta, llf = _maximize_likelihood(objective)
        params = self._unpack_fit(theta, mean)
        smoothed = _volatility_state_space(params).particle_smoother(
            self._endog, n_particles=min(n_particles, 500), seed=seed
        )
        return _StochasticVolatilityFit(
            params=params,
            llf=llf,
            method="particle",
            n_params=3 + self._n_mean + self._n_departure,
            nobs=int(self._endog.shape[0]),
            log_variance=np.asarray(smoothed.smoothed_state[:, 0], dtype=np.float64),
            log_variance_std=np.asarray(smoothed.smoothed_state_std[:, 0], dtype=np.float64),
        )

    def _sample_gibbs(
        self,
        *,
        n_draws: int,
        n_burn: int,
        thin: int,
        prior: _VolatilityPrior,
        seed: int | np.random.Generator | None,
    ) -> _VolatilityDrawsFit:
        """Kim-Shephard-Chib Gibbs sampling.

        Args:
            n_draws: Sweeps, burn-in included.
            n_burn: Sweeps discarded from the front.
            thin: Every ``thin``-th sweep after the burn-in is kept.
            prior: The prior on the log-variance parameters.
            seed: Seed or generator.

        Returns:
            The kept draws of the parameters and of the log-variance path.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent.
                Also if the model carries leverage.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        self._refuse_leverage_in_samplers()
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        y = self._endog
        n = y.shape[0]
        start = self._quasi_start()
        mu, phi, sigma2 = start.params.mu, start.params.phi, start.params.sigma2
        mean = start.params.mean
        nu = start.params.nu if start.params.nu is not None else 0.0
        mixture = np.ones(n)
        h = start.log_variance.copy()
        keep = (n_draws - n_burn + thin - 1) // thin
        mu_kept = np.empty(keep)
        phi_kept = np.empty(keep)
        sigma2_kept = np.empty(keep)
        mean_kept = np.empty(keep)
        nu_kept = np.empty(keep) if self._tails else None
        h_kept = np.empty((keep, n))
        kept = 0
        accepted = 0
        for iteration in range(n_draws):
            residual = y - mean
            if self._tails:
                mixture = _draw_scale_mixture(residual, h, nu=nu, rng=rng)
                nu, moved = _draw_degrees_of_freedom(
                    mixture, nu, prior_rate=_NU_PRIOR_RATE, step=0.25, rng=rng
                )
                accepted += int(moved)
            h = _draw_stationary_volatility_path(
                residual / np.sqrt(mixture), h, mu=mu, phi=phi, sigma2=sigma2, rng=rng
            )
            mu, phi, sigma2 = _draw_volatility_parameters(
                h,
                mu=mu,
                phi=phi,
                sigma2=sigma2,
                prior_mu=prior.mu,
                prior_phi=prior.phi,
                prior_sigma2=prior.sigma2,
                rng=rng,
            )
            h, mu, phi, sigma2 = _interweave_volatility_parameters(
                residual / np.sqrt(mixture),
                h,
                mu=mu,
                phi=phi,
                sigma2=sigma2,
                prior_mu=prior.mu,
                prior_phi=prior.phi,
                prior_sigma2=prior.sigma2,
                rng=rng,
            )
            if self._mean_spec == "constant":
                weights = np.exp(-h) / mixture
                precision = float(weights.sum()) + 1e-6
                mean = float((weights @ y) / precision + rng.standard_normal() / np.sqrt(precision))
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                mu_kept[kept] = mu
                phi_kept[kept] = phi
                sigma2_kept[kept] = sigma2
                mean_kept[kept] = mean
                if nu_kept is not None:
                    nu_kept[kept] = nu
                h_kept[kept] = h
                kept += 1
        return _VolatilityDrawsFit(
            mu_draws=mu_kept,
            phi_draws=phi_kept,
            sigma2_draws=sigma2_kept,
            mean_draws=mean_kept,
            h_draws=h_kept,
            nu_draws=nu_kept,
            nu_acceptance=accepted / n_draws if self._tails else None,
            nobs=n,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )

    def _sample_chain(
        self,
        *,
        n_particles: int,
        n_draws: int,
        n_burn: int,
        thin: int,
        prior: _VolatilityPrior,
        filter_method: str,
        seed: int | np.random.Generator | None,
    ) -> tuple[_ParticleChainFit, float]:
        """Particle marginal Metropolis-Hastings.

        The observation mean is concentrated at the sample mean rather than
        sampled: it is a nuisance to the volatility posterior and its
        conditional is tight, and folding it into the chain would spend a
        particle filter per draw on a coordinate the Gibbs sampler handles
        in closed form.

        Args:
            n_particles: Particles per likelihood evaluation.
            n_draws: Sweeps, burn-in included.
            n_burn: Sweeps discarded from the front.
            thin: Every ``thin``-th sweep after the burn-in is kept.
            prior: The prior on the log-variance parameters.
            filter_method: The particle filter, as the substrate names it.
            seed: Seed or generator.

        Returns:
            The chain fit and the resolved observation mean.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent or the
                model carries leverage.
        """
        self._refuse_leverage_in_samplers()
        mean = self._resolved_mean()
        warm = self._quasi_start()
        chain = _ParticleMarginalChain(
            data=self._endog,
            build=lambda theta: _volatility_state_space(self._unpack(theta, mean)),
            log_prior=lambda theta: self._log_prior(theta, prior=prior),
            n_particles=n_particles,
            method=filter_method,
        )
        fit = chain.run(
            self._pack(warm.params),
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
            proposal_scale=np.array([0.2, 0.3, 0.3]),
            adapt=True,
            seed=seed,
        )
        return fit, mean


class _TrendVolatilityModel[R](_UnivariateModel[R]):
    r"""Estimation engine of the unobserved-components stochastic-volatility model.

    Stock and Watson's (2007) trend-inflation model: a random-walk trend
    observed through an irregular, both innovations with random-walk log
    variances. The Gibbs sampler alternates an exact trend draw (the
    simulation smoother with time-varying variances) with two
    Kim-Shephard-Chib volatility draws, and optionally the two vol-of-vol
    variances from their inverse-gamma conditionals. Stock and Watson fix
    the vol-of-vol at a standard deviation of ``0.2``; that is the default
    and ``gamma=None`` estimates it instead.

    The model is

    .. math::

       y_t = \tau_t + e^{h_t / 2}\, \varepsilon_t,
       \qquad \tau_t = \tau_{t-1} + e^{q_t / 2}\, \eta_t,

    with :math:`h_t` and :math:`q_t` random walks whose innovations have
    standard deviation :math:`\gamma`.

    Args:
        endog: The observed series.
        gamma: The vol-of-vol standard deviation held fixed for both log
            variances, or ``None`` to estimate both.

    Raises:
        SpecificationError: If a fixed ``gamma`` is not strictly positive.
        DimensionError: If the series is too short.

    See Also:
        * :class:`~cultivars.univariate.stochastic_volatility.UCSV` -- the
          public model.
        * :class:`~cultivars_engine._internals._fits._TrendVolatilityFit` --
          what ``_sample_gibbs`` returns.
        * :class:`~cultivars_engine._internals._priors._RandomWalkVolatilityPrior`
          -- the prior on the vol-of-vol when it is estimated.

    References:
        Stock, J. H. and Watson, M. W. (2007). Why has U.S. inflation become
        harder to forecast? *Journal of Money, Credit and Banking*, 39(s1),
        3-33.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The posterior
        mean trend tracks the level the series was built on:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _TrendVolatilityModel
        >>> from cultivars_engine._internals._priors import _RandomWalkVolatilityPrior
        >>> class Model(_TrendVolatilityModel[object]):
        ...     def fit(self, **controls):
        ...         return self._sample_gibbs(**controls)
        >>> rng = np.random.default_rng(0)
        >>> level = np.cumsum(0.2 * rng.standard_normal(200))
        >>> y = level + 0.5 * rng.standard_normal(200)
        >>> model = Model(y)
        >>> model.gamma
        0.2
        >>> fit = model.fit(
        ...     n_draws=200, n_burn=50, thin=1, prior=_RandomWalkVolatilityPrior(), seed=0
        ... )
        >>> fit.trend_draws.shape, fit.h_draws.shape, fit.q_draws.shape, fit.gamma_fixed
        ((150, 200), (150, 200), (150, 200), True)
        >>> bool(np.corrcoef(fit.trend_draws.mean(axis=0), level)[0, 1] > 0.9)
        True
        >>> Model(y, gamma=0.0)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: gamma must be strictly positive; got 0.0.
    """

    __slots__ = ("_gamma",)

    def __init__(self, endog: npt.ArrayLike, *, gamma: float | None = 0.2) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        if gamma is not None and not gamma > 0.0:
            raise SpecificationError(f"gamma must be strictly positive; got {gamma}.")
        self._gamma = None if gamma is None else float(gamma)
        self._ensure_length(40, "an unobserved-components stochastic-volatility model")

    @property
    def gamma(self) -> float | None:
        """The fixed vol-of-vol standard deviation, or ``None``."""
        return self._gamma

    @abstractmethod
    def fit(self) -> R:
        """Estimate the specification and return the public result."""

    @staticmethod
    def _draw_trend(
        y: npt.NDArray[np.float64],
        h: npt.NDArray[np.float64],
        q: npt.NDArray[np.float64],
        rng: np.random.Generator,
    ) -> npt.NDArray[np.float64]:
        """The trend path given both variance paths: an exact linear draw.

        A random-walk state observed through time-varying noise, drawn by
        the scalar forward-filter backward-sampler the volatility draws
        share; the substrate's simulation smoother gives the same law at
        two orders of magnitude the cost.

        Args:
            y: The observed series.
            h: Log variance path of the irregular.
            q: Log variance path of the trend innovation.
            rng: Random generator.

        Returns:
            One draw of the trend path, the same length as ``y``.
        """
        return _scalar_ffbs(
            y,
            np.exp(h),
            phi=1.0,
            drift=0.0,
            sigma2=np.exp(q),
            init_mean=float(y[0]),
            init_var=max(float(np.var(y)), 1e-6) * 10.0,
            rng=rng,
        )

    def _sample_gibbs(
        self,
        *,
        n_draws: int,
        n_burn: int,
        thin: int,
        prior: _RandomWalkVolatilityPrior,
        seed: int | np.random.Generator | None,
    ) -> _TrendVolatilityFit:
        """Gibbs over the trend, the two volatility paths, and the vol-of-vol.

        Args:
            n_draws: Sweeps, burn-in included.
            n_burn: Sweeps discarded from the front.
            thin: Every ``thin``-th sweep after the burn-in is kept.
            prior: The prior on the vol-of-vol, read only when it is estimated.
            seed: Seed or generator.

        Returns:
            The kept draws of the trend, both log-variance paths and both
            vol-of-vol variances.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        y = self._endog
        n = y.shape[0]
        fixed = self._gamma is not None
        gamma2_h = gamma2_q = self._gamma**2 if self._gamma is not None else 0.04
        window = max(int(np.sqrt(n)), 5)
        kernel = np.ones(window) / window
        tau = np.convolve(y, kernel, mode="same")
        irregular = y - tau
        h = np.full(n, np.log(max(float(np.var(irregular)), 1e-6)))
        q = np.full(n, np.log(max(float(np.var(np.diff(tau))), 1e-6)))
        keep = (n_draws - n_burn + thin - 1) // thin
        tau_kept = np.empty((keep, n))
        h_kept = np.empty((keep, n))
        q_kept = np.empty((keep, n))
        gh_kept = np.empty(keep)
        gq_kept = np.empty(keep)
        kept = 0
        shape0, rate0 = prior.vol_of_vol
        for iteration in range(n_draws):
            tau = self._draw_trend(y, h, q, rng)
            irregular = y - tau
            h = _draw_volatility_path(
                irregular, h, gamma2_h, prior_mean=float(h[0]), prior_var=10.0, rng=rng
            )
            steps = np.diff(tau)
            q_body = _draw_volatility_path(
                steps, q[:-1], gamma2_q, prior_mean=float(q[0]), prior_var=10.0, rng=rng
            )
            q = np.concatenate([q_body, [q_body[-1] + np.sqrt(gamma2_q) * rng.standard_normal()]])
            if not fixed:
                dh = np.diff(h)
                dq = np.diff(q)
                gamma2_h = _draw_inverse_gamma(
                    shape0 + 0.5 * dh.shape[0], rate0 + 0.5 * float(dh @ dh), rng
                )
                gamma2_q = _draw_inverse_gamma(
                    shape0 + 0.5 * dq.shape[0], rate0 + 0.5 * float(dq @ dq), rng
                )
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                tau_kept[kept] = tau
                h_kept[kept] = h
                q_kept[kept] = q
                gh_kept[kept] = gamma2_h
                gq_kept[kept] = gamma2_q
                kept += 1
        return _TrendVolatilityFit(
            trend_draws=tau_kept,
            h_draws=h_kept,
            q_draws=q_kept,
            gamma2_irregular_draws=gh_kept,
            gamma2_trend_draws=gq_kept,
            gamma_fixed=fixed,
            nobs=n,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )


class _DecayNelsonSiegelModel[R](ABC):
    r"""Estimation engine of the Nelson-Siegel model with a time-varying decay.

    The loading decay :math:`\lambda_t` becomes a fourth latent factor with
    AR(1) dynamics in its log (Koopman, Mallee, and van der Wel, 2010),
    which makes the measurement equation nonlinear in the state. The
    likelihood is the extended or unscented filter's Gaussian
    approximation, maximized from the constant-decay exact-likelihood
    fit; the public result labels it as an approximation and never as
    the exact likelihood.

    The measurement is

    .. math::

       y_t(\tau) = L_t + S_t\, \frac{1 - e^{-\lambda_t \tau}}{\lambda_t
       \tau} + C_t \Bigl( \frac{1 - e^{-\lambda_t \tau}}{\lambda_t \tau}
       - e^{-\lambda_t \tau} \Bigr) + \varepsilon_t(\tau),

    with the level, slope and curvature factors a first-order vector
    autoregression and :math:`\log \lambda_t` a first-order autoregression.

    Args:
        panel: The ``(nobs, p)`` yield panel. Rows must be wholly observed
            or wholly missing: the nonlinear substrate does not collapse a
            partially observed row.
        maturities: Strictly positive maturities, ``(p,)``.

    Raises:
        DimensionError: If the panel and maturities disagree or the panel
            is too short.
        SpecificationError: If a maturity is not strictly positive or a
            row is partially observed.
        NumericalError: If the panel has infinite entries.

    Note:
        The fit is two maximizations, the constant-decay model and then this
        one from its optimum, and the second filters a nonlinear system at
        every evaluation: 120 dates of eight maturities took about fifteen
        seconds with the extended filter.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.term_structure.TimeVaryingNelsonSiegel`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._DecayNelsonSiegelFit` --
          what ``_fit_decay`` returns.
        * :class:`~cultivars_engine._internals._objectives._DecayNelsonSiegelObjective`
          -- the approximate likelihood surface.
        * :class:`~cultivars_engine._internals._objectives._NelsonSiegelObjective`
          -- the constant-decay surface the search starts from.

    References:
        Koopman, S. J., Mallee, M. I. P. and Van der Wel, M. (2010). Analyzing
        the term structure of interest rates using the dynamic Nelson-Siegel
        model with time-varying parameters. *Journal of Business & Economic
        Statistics*, 28(3), 329-343.

    Example:
        The panel is checked against the maturity grid at construction, and a
        date that observes part of the curve is refused:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _DecayNelsonSiegelModel
        >>> class Model(_DecayNelsonSiegelModel[object]):
        ...     def fit(self): ...
        >>> maturities = np.array([3.0, 12.0, 36.0, 60.0, 120.0])
        >>> panel = 5.0 + np.random.default_rng(0).standard_normal((40, 5))
        >>> model = Model(panel, maturities)
        >>> model.panel.shape, model.maturities.tolist()
        ((40, 5), [3.0, 12.0, 36.0, 60.0, 120.0])
        >>> gappy = panel.copy()
        >>> gappy[3, 0] = np.nan
        >>> Model(gappy, maturities)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: 1 rows are partially observed; ...
        >>> model._fit_decay(filter_name="kalman")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: filter must be 'extended' or ...
    """

    __slots__ = ("_maturities", "_panel")

    def __init__(self, panel: npt.ArrayLike, maturities: npt.ArrayLike) -> None:
        """Validate the panel and the maturity grid."""
        block = np.asarray(panel, dtype=np.float64)
        if block.ndim != 2:
            raise DimensionError(f"panel must be (nobs, p); got shape {block.shape}.")
        grid = np.asarray(maturities, dtype=np.float64).ravel()
        if grid.shape[0] != block.shape[1]:
            raise DimensionError(
                f"maturities must have one entry per panel column "
                f"({block.shape[1]}); got {grid.shape[0]}."
            )
        if grid.shape[0] < _NS_MIN_MATURITIES:
            raise DimensionError(
                f"the three factors need at least {_NS_MIN_MATURITIES} maturities to be "
                f"identified with measurement noise; got {grid.shape[0]}."
            )
        if not np.all(np.isfinite(grid)) or np.any(grid <= 0.0):
            raise SpecificationError("maturities must be finite and strictly positive.")
        if block.shape[0] < _NS_MIN_DATES:
            raise DimensionError(
                f"the factor dynamics need at least {_NS_MIN_DATES} dates; got {block.shape[0]}."
            )
        if np.any(np.isinf(block)):
            raise NumericalError("panel entries must be finite or NaN.")
        finite = np.isfinite(block)
        partial = finite.any(axis=1) & ~finite.all(axis=1)
        if np.any(partial):
            raise SpecificationError(
                f"{int(partial.sum())} rows are partially observed; the nonlinear "
                "substrate treats missingness whole-row. Drop those maturities or "
                "use the constant-decay model, whose linear substrate handles "
                "element-wise missingness."
            )
        if not np.any(finite.all(axis=1)):
            raise NumericalError("no date observes the full curve.")
        self._panel = block
        self._maturities = grid

    @property
    def panel(self) -> npt.NDArray[np.float64]:
        """The yield panel."""
        return self._panel

    @property
    def maturities(self) -> npt.NDArray[np.float64]:
        """The maturity grid."""
        return self._maturities

    @abstractmethod
    def fit(self) -> R:
        """Estimate the specification and return the public result."""

    def _fit_decay(self, *, filter_name: str) -> _DecayNelsonSiegelFit:
        """Maximize the approximate likelihood from the constant-decay fit.

        Args:
            filter_name: ``"extended"`` or ``"unscented"``.

        Returns:
            The packed fit.

        Raises:
            SpecificationError: If the filter name is not one of the two.
        """
        if filter_name not in ("extended", "unscented"):
            raise SpecificationError(
                f"filter must be 'extended' or 'unscented'; got {filter_name!r}."
            )
        warm_objective = _NelsonSiegelObjective(
            panel=self._panel, maturities=self._maturities, fixed_decay=None
        )
        warm, _ = _maximize_likelihood(warm_objective)
        objective = _DecayNelsonSiegelObjective(
            panel=self._panel,
            maturities=self._maturities,
            warm=warm,
            filter_name=filter_name,
        )
        params, llf = _maximize_likelihood(objective)
        model = _decay_nelson_siegel_state_space(params, self._maturities)
        smoothed = (
            model.extended_smoother(self._panel)
            if filter_name == "extended"
            else model.unscented_smoother(self._panel)
        )
        return _DecayNelsonSiegelFit(
            params=params,
            llf=llf,
            filter=filter_name,
            n_params=objective.starts()[0].shape[0],
            nobs=int(self._panel.shape[0]),
            factors=np.asarray(smoothed.smoothed_state[:, :3], dtype=np.float64),
            factor_cov=np.asarray(smoothed.smoothed_state_cov[:, :3, :3], dtype=np.float64),
            log_decay=np.asarray(smoothed.smoothed_state[:, 3], dtype=np.float64),
            log_decay_std=np.sqrt(np.maximum(smoothed.smoothed_state_cov[:, 3, 3], 0.0)),
        )


class _PerturbationModel[R](ABC):
    """Estimation engine of a perturbation-solved rational-expectations model.

    The specification supplies the equilibrium conditions, the steady
    state, the shock loading, and the measurement equation as functions
    of a structural parameter vector; the engine solves the model to the
    requested order at any parameter point, emits the solution as a
    state space on the matching substrate -- exact linear-Gaussian at
    first order, pruned additive-Gaussian nonlinear at second -- and
    evaluates whichever likelihood that substrate offers. Point
    estimation runs a deterministic filter (Kalman at first order;
    extended or unscented at second) or the common-random-numbers
    particle surface; posterior sampling is particle marginal
    Metropolis-Hastings under the specification's prior.

    Parameters move in an unconstrained space built from the
    specification's bounds: a two-sided bound becomes a logit, a one-sided
    bound a shifted log, an unbounded coordinate the identity. The prior's
    Jacobian is added automatically, so the specification states its
    prior in the constrained space it thinks in.

    Args:
        specification: The model, see
            :class:`~cultivars_engine._internals._specifications._PerturbationModelSpecification`.
        data: The ``(nobs, p)`` observables, ``numpy.nan`` rows missing.
        order: Perturbation order, ``1`` or ``2``.

    Raises:
        SpecificationError: If the order or the bounds are malformed.
        DimensionError: If the data have more than two dimensions; a single
            series is promoted to one column.
        NumericalError: If the data contain an infinite entry.

    See Also:
        * :class:`~cultivars.multivariate.structural.perturbation.PerturbationDSGE`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._PerturbationFit` -- what
          ``_fit_point`` returns.
        * :class:`~cultivars_engine._internals._objectives._PerturbationObjective`
          -- the likelihood surface.
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- what ``solve`` returns.

    References:
        Schmitt-Grohe, S. and Uribe, M. (2004). Solving dynamic general
        equilibrium models using a second-order approximation to the policy
        function. *Journal of Economic Dynamics and Control*, 28(4), 755-775.

    Example:
        A latent first-order autoregression observed almost without noise,
        stated as a specification. The engine solves it, maps the parameters
        to the optimizer's space and back, and recovers them from the data:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _PerturbationModel
        >>> class Latent:
        ...     parameter_names = ("rho", "sigma")
        ...     bounds = ((0.0, 0.99), (0.01, 1.0))
        ...     n_states, n_controls = 1, 1
        ...
        ...     def equations(self, theta, y_next, y, x_next, x):
        ...         return np.array([y[0] - x[0], x_next[0] - theta[0] * x[0]])
        ...
        ...     def steady_state(self, theta):
        ...         return np.zeros(1), np.zeros(1)
        ...
        ...     def shock_loading(self, theta):
        ...         return np.array([[theta[1]]])
        ...
        ...     def observation(self, theta):
        ...         return np.array([[0.0, 1.0]]), np.zeros(1), np.array([[1e-4]])
        ...
        ...     def log_prior(self, theta):
        ...         return 0.0
        >>> class Model(_PerturbationModel[object]):
        ...     def fit(self): ...
        >>> rng = np.random.default_rng(0)
        >>> x = np.zeros(200)
        >>> for t in range(1, 200):
        ...     x[t] = 0.8 * x[t - 1] + 0.5 * rng.standard_normal()
        >>> model = Model(Latent(), x, order=1)
        >>> model.data.shape, model.n_params, model.parameter_names
        ((200, 1), 2, ('rho', 'sigma'))
        >>> theta = np.array([0.8, 0.5])
        >>> float(model.solve(theta).h_x[0, 0]), type(model.state_space(theta)).__name__
        (0.8, '_LinearGaussianStateSpace')
        >>> z = model._to_unconstrained(theta)
        >>> bool(np.allclose(model._to_constrained(z), theta))
        True
        >>> fit = model._fit_point(
        ...     np.array([0.5, 0.3]), filter_name="kalman", n_particles=0, seed=None
        ... )
        >>> bool(np.abs(fit.theta - theta).max() < 0.1), fit.nobs
        (True, 200)
        >>> second = Model(Latent(), x, order=2)
        >>> type(second.state_space(theta)).__name__
        '_NonlinearStateSpace'
        >>> second._loglikelihood(
        ...     theta, filter_name="kalman", n_particles=0, seed=None
        ... )  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the Kalman filter is exact only for ...
    """

    __slots__ = ("_bounds", "_data", "_order", "_spec")

    def __init__(
        self,
        specification: _PerturbationModelSpecification,
        data: npt.ArrayLike,
        *,
        order: int = 2,
    ) -> None:
        """Validate the order, the data, and the bounds."""
        if order not in (1, 2):
            raise SpecificationError(f"order must be 1 or 2; got {order}.")
        block = np.asarray(data, dtype=np.float64)
        if block.ndim == 1:
            block = block.reshape(-1, 1)
        if block.ndim != 2:
            raise DimensionError(f"data must be (nobs, p); got shape {block.shape}.")
        if np.any(np.isinf(block)):
            raise NumericalError("data entries must be finite or NaN.")
        bounds = np.asarray(specification.bounds, dtype=np.float64)
        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise SpecificationError(f"bounds must be (d, 2); got shape {bounds.shape}.")
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise SpecificationError("every lower bound must be below its upper bound.")
        if len(specification.parameter_names) != bounds.shape[0]:
            raise SpecificationError(
                f"{len(specification.parameter_names)} parameter names for "
                f"{bounds.shape[0]} bounds."
            )
        self._spec = specification
        self._data = block
        self._order = int(order)
        self._bounds = bounds

    @property
    def data(self) -> npt.NDArray[np.float64]:
        """The observables."""
        return self._data

    @property
    def order(self) -> int:
        """The perturbation order."""
        return self._order

    @property
    def n_params(self) -> int:
        """Structural parameters."""
        return int(self._bounds.shape[0])

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Structural parameter labels, in the specification's order."""
        return tuple(self._spec.parameter_names)

    def solve(self, theta: npt.ArrayLike) -> _PerturbationSolution:
        """The perturbation solution at a structural parameter point.

        The public face of the solver the estimators drive: results and
        posteriors re-solve at an estimate or a draw through this, so the
        solution they report is the same object the likelihood saw.

        Args:
            theta: Structural parameters in the model's own (constrained)
                space, ``(n_params,)``.

        Returns:
            The :class:`~cultivars_engine._internals._solutions._PerturbationSolution`.
        """
        return self._solve(np.asarray(theta, dtype=np.float64))

    def state_space(self, theta: npt.ArrayLike) -> _LinearGaussianStateSpace | _NonlinearStateSpace:
        """The solved model on its substrate at a structural parameter point.

        First order lands on the linear-Gaussian substrate; second order
        on the nonlinear one in pruned form.

        Args:
            theta: Structural parameters in the model's own (constrained)
                space, ``(n_params,)``.
        """
        return self._state_space(np.asarray(theta, dtype=np.float64))

    @abstractmethod
    def fit(self) -> R:
        """Estimate the specification and return the public result."""

    # -- reparameterization -------------------------------------------------

    def _to_unconstrained(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Constrained structural parameters to the optimizer's space.

        Args:
            theta: Structural parameters, each inside its bounds.

        Returns:
            The same point in the unconstrained space the optimizer and the
            chain move in.

        Raises:
            DimensionError: If ``theta`` has the wrong number of entries.
            SpecificationError: If a parameter is not strictly inside its
                bounds.
        """
        theta = np.asarray(theta, dtype=np.float64).ravel()
        if theta.shape[0] != self.n_params:
            raise DimensionError(f"theta must have {self.n_params} entries; got {theta.shape[0]}.")
        lo, hi = self._bounds[:, 0], self._bounds[:, 1]
        out = np.empty_like(theta)
        for j in range(theta.shape[0]):
            value = float(theta[j])
            if np.isfinite(lo[j]) and np.isfinite(hi[j]):
                if not lo[j] < value < hi[j]:
                    raise SpecificationError(
                        f"{self._spec.parameter_names[j]}={value} is outside ({lo[j]}, {hi[j]})."
                    )
                unit = (value - lo[j]) / (hi[j] - lo[j])
                out[j] = np.log(unit) - np.log1p(-unit)
            elif np.isfinite(lo[j]):
                if not value > lo[j]:
                    raise SpecificationError(
                        f"{self._spec.parameter_names[j]}={value} must exceed {lo[j]}."
                    )
                out[j] = np.log(value - lo[j])
            elif np.isfinite(hi[j]):
                if not value < hi[j]:
                    raise SpecificationError(
                        f"{self._spec.parameter_names[j]}={value} must be below {hi[j]}."
                    )
                out[j] = np.log(hi[j] - value)
            else:
                out[j] = value
        return out

    def _to_constrained(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The optimizer's space back to structural parameters.

        Args:
            z: A point in the unconstrained space.

        Returns:
            The structural parameters, each inside its bounds.
        """
        lo, hi = self._bounds[:, 0], self._bounds[:, 1]
        out = np.empty_like(z)
        for j in range(z.shape[0]):
            if np.isfinite(lo[j]) and np.isfinite(hi[j]):
                out[j] = lo[j] + (hi[j] - lo[j]) * _sigmoid(float(z[j]))
            elif np.isfinite(lo[j]):
                out[j] = lo[j] + np.exp(z[j])
            elif np.isfinite(hi[j]):
                out[j] = hi[j] - np.exp(z[j])
            else:
                out[j] = z[j]
        return out

    def _log_jacobian(self, z: npt.NDArray[np.float64]) -> float:
        r"""The log Jacobian determinant of the reparameterization.

        That is :math:`\log \lvert \mathrm{d}\theta / \mathrm{d}z \rvert`, summed over
        the coordinates.

        Args:
            z: A point in the unconstrained space.

        Returns:
            The log absolute determinant of the map from ``z`` to the
            structural parameters, which is diagonal.
        """
        lo, hi = self._bounds[:, 0], self._bounds[:, 1]
        total = 0.0
        for j in range(z.shape[0]):
            if np.isfinite(lo[j]) and np.isfinite(hi[j]):
                s = _sigmoid(float(z[j]))
                total += np.log(hi[j] - lo[j]) + np.log(s) + np.log1p(-s)
            elif np.isfinite(lo[j]) or np.isfinite(hi[j]):
                total += float(z[j])
        return float(total)

    # -- solution and likelihood ---------------------------------------------

    def _solve(self, theta: npt.NDArray[np.float64]) -> _PerturbationSolution:
        """Solve the model at a structural parameter point.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            The perturbation solution at the order the model was built with.
        """
        theta = np.asarray(theta, dtype=np.float64).ravel()
        x_ss, y_ss = self._spec.steady_state(theta)
        eta = np.asarray(self._spec.shock_loading(theta), dtype=np.float64)

        def equations(
            y_next: npt.NDArray[np.float64],
            y: npt.NDArray[np.float64],
            x_next: npt.NDArray[np.float64],
            x: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
            """The specification's residuals at the fixed ``theta``, as the solver's callable."""
            return np.asarray(self._spec.equations(theta, y_next, y, x_next, x), dtype=np.float64)

        return _solve_perturbation(
            equations,
            np.asarray(x_ss, dtype=np.float64),
            np.asarray(y_ss, dtype=np.float64),
            eta,
            order=self._order,
        )

    def _measurement(
        self, theta: npt.NDArray[np.float64], solution: _PerturbationSolution
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The measurement equation, validated against the solution and data.

        Args:
            theta: Structural parameters in the constrained space.
            solution: The solution at ``theta``.

        Returns:
            The measurement design, intercept, and error covariance as float
            arrays.

        Raises:
            DimensionError: If the specification's measurement blocks do not
                match the solution or the data.
        """
        design, intercept, obs_cov = self._spec.observation(theta)
        design = np.asarray(design, dtype=np.float64)
        intercept = np.asarray(intercept, dtype=np.float64).ravel()
        obs_cov = np.asarray(obs_cov, dtype=np.float64)
        width = solution.n_states + solution.n_controls
        p = self._data.shape[1]
        if design.shape != (p, width):
            raise DimensionError(
                f"observation design must be ({p}, {width}) over [states; controls]; "
                f"got {design.shape}."
            )
        if intercept.shape != (p,) or obs_cov.shape != (p, p):
            raise DimensionError(
                f"observation intercept must be ({p},) and covariance ({p}, {p}); "
                f"got {intercept.shape} and {obs_cov.shape}."
            )
        return design, intercept, obs_cov

    def _state_space(
        self, theta: npt.NDArray[np.float64]
    ) -> _LinearGaussianStateSpace | _NonlinearStateSpace:
        """The solution at ``theta`` on the substrate its order calls for.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            A linear-Gaussian state space at first order and the pruned
            nonlinear one at second order.
        """
        solution = self._solve(theta)
        design, intercept, obs_cov = self._measurement(theta, solution)
        if self._order == 1:
            return _linear_state_space(solution, design, intercept, obs_cov)
        return _pruned_state_space(solution, design, intercept, obs_cov)

    def _nonlinear_state_space(self, theta: npt.NDArray[np.float64]) -> _NonlinearStateSpace:
        """The pruned system, regardless of order.

        A first-order pruned system is exact.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            The pruned nonlinear state space.
        """
        solution = self._solve(theta)
        design, intercept, obs_cov = self._measurement(theta, solution)
        return _pruned_state_space(solution, design, intercept, obs_cov)

    def _linear_state_space(self, theta: npt.NDArray[np.float64]) -> _LinearGaussianStateSpace:
        """The first-order system on the linear substrate, whatever the order.

        Args:
            theta: Structural parameters, in the specification's order.

        Returns:
            The linear-Gaussian state space of the first-order solution.

        Raises:
            SpecificationError: If the engine was built at second order.
        """
        if self._order != 1:
            raise SpecificationError(
                "the Kalman filter is exact only for the first-order solution; "
                "use 'extended', 'unscented', or 'particle' at second order."
            )
        solution = self._solve(theta)
        design, intercept, obs_cov = self._measurement(theta, solution)
        return _linear_state_space(solution, design, intercept, obs_cov)

    def _loglikelihood(
        self,
        theta: npt.NDArray[np.float64],
        *,
        filter_name: str,
        n_particles: int,
        seed: int | np.random.Generator | None,
    ) -> float:
        """The log-likelihood (or its estimate) under one filter at one point.

        Args:
            theta: Structural parameters, in the specification's order.
            filter_name: ``"kalman"``, ``"extended"``, ``"unscented"`` or
                ``"particle"``.
            n_particles: Particles, read by the particle filter only.
            seed: Seed of the particle filter.

        Returns:
            The log-likelihood, exact under the Kalman filter, a Gaussian
            approximation under the extended and unscented filters, and a
            simulation estimate under the particle filter.

        Raises:
            SpecificationError: If the filter is unknown or is the Kalman
                filter at second order.
        """
        if filter_name == "kalman":
            return float(self._linear_state_space(theta).loglikelihood(self._data))
        model = self._nonlinear_state_space(theta)
        if filter_name == "extended":
            return float(model.extended_filter(self._data).loglikelihood)
        if filter_name == "unscented":
            return float(model.unscented_filter(self._data).loglikelihood)
        if filter_name == "particle":
            return float(
                model.particle_filter(self._data, n_particles=n_particles, seed=seed).loglikelihood
            )
        raise SpecificationError(
            f"filter must be 'kalman', 'extended', 'unscented', or 'particle'; got {filter_name!r}."
        )

    def _fit_point(
        self,
        theta0: npt.NDArray[np.float64],
        *,
        filter_name: str,
        n_particles: int,
        seed: int | None,
    ) -> _PerturbationFit:
        """Maximize one filter's likelihood from a starting point.

        Args:
            theta0: Starting structural parameters.
            filter_name: The filter whose likelihood is maximized.
            n_particles: Particles per evaluation, read by the particle filter
                only.
            seed: Seed of the particle filter's common random numbers.

        Returns:
            The packed point fit.
        """
        z0 = self._to_unconstrained(theta0)
        if filter_name == "particle":
            objective: _Objective[npt.NDArray[np.float64]] = _ParticleLikelihoodObjective(
                data=self._data,
                build=lambda z: self._nonlinear_state_space(self._to_constrained(z)),
                theta0=z0,
                n_particles=n_particles,
                filter_method="bootstrap",
                seed=0 if seed is None else int(seed),
            )
        else:
            objective = _PerturbationObjective(engine=self, theta0=z0, filter_name=filter_name)
        z, llf = _maximize_likelihood(objective)
        theta = self._to_constrained(z)
        solution = self._solve(theta)
        if filter_name == "kalman":
            filtered = self._linear_state_space(theta).filter(self._data).filtered_state
        else:
            model = self._nonlinear_state_space(theta)
            if filter_name == "extended":
                filtered = model.extended_filter(self._data).filtered_state
            elif filter_name == "unscented":
                filtered = model.unscented_filter(self._data).filtered_state
            else:
                filtered = model.particle_filter(
                    self._data, n_particles=n_particles, seed=seed
                ).filtered_state
        return _PerturbationFit(
            theta=theta,
            solution=solution,
            llf=llf,
            filter=filter_name,
            n_params=self.n_params,
            nobs=int(self._data.shape[0]),
            filtered_state=np.asarray(filtered, dtype=np.float64),
        )

    def _sample_chain(
        self,
        theta0: npt.NDArray[np.float64],
        *,
        n_particles: int,
        n_draws: int,
        n_burn: int,
        thin: int,
        proposal_scale: npt.ArrayLike | None,
        seed: int | np.random.Generator | None,
    ) -> _ParticleChainFit:
        """Particle marginal Metropolis-Hastings under the specification's prior.

        Args:
            theta0: Starting structural parameters.
            n_particles: Particles per likelihood estimate.
            n_draws: Total iterations.
            n_burn: Burn-in discarded.
            thin: Keep every ``thin``-th post-burn draw.
            proposal_scale: Initial proposal scale in the unconstrained space,
                or ``None`` for the chain's default.
            seed: Seed or generator.

        Returns:
            The chain's packed output, draws in the unconstrained space.
        """
        z0 = self._to_unconstrained(theta0)

        def log_prior(z: npt.NDArray[np.float64]) -> float:
            """Log prior in the chain's unconstrained space, log-Jacobian included."""
            theta = self._to_constrained(z)
            value = float(self._spec.log_prior(theta))
            return value + self._log_jacobian(z) if np.isfinite(value) else -np.inf

        chain = _ParticleMarginalChain(
            data=self._data,
            build=lambda z: self._nonlinear_state_space(self._to_constrained(z)),
            log_prior=log_prior,
            n_particles=n_particles,
        )
        return chain.run(
            z0,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
            proposal_scale=proposal_scale,
            adapt=True,
            seed=seed,
        )


class _VolatilityIdentificationModel[R](_IdentificationModel[R]):
    r"""Engine of identification through stochastic volatility.

    The reduced-form innovations are :math:`u_t = B \varepsilon_t` with each
    structural shock carrying its own log-AR(1) variance :math:`h_{it}`; if
    those variance paths are not proportional the impact matrix is
    identified up to column order and sign from the second moments alone
    (Lewis 2021; Bertsche and Braun 2022). The sampler alternates three
    exact blocks: the rows of :math:`A = B^{-1}` by Waggoner-Zha given the
    paths; each path by the Kim-Shephard-Chib mixture step given :math:`A`;
    and each path's persistence and innovation variance from their
    conditionals. The log-variance means are pinned at zero in the
    transition, since :math:`B` carries the scale; because a persistent
    path's sample mean can sit far from that zero and the likelihood cannot
    tell level from scale, every kept draw is re-expressed with zero
    *sample* mean per path and the level folded into the matching column of
    :math:`B`. The impact matrix is therefore the response to a shock at its
    in-sample average variance, which is the finite-sample statement the
    data can actually support.

    Order and sign are conventions imposed after the fact: every kept draw
    is matched to a reference impact matrix by assignment on column
    similarity, and the reference itself is ordered so that shock :math:`j`
    is the one loading most on variable :math:`j`, with a positive diagonal.
    How often the assignment has to permute columns is reported as the
    relabelling rate.

    Identification is *not* read off the posterior. When the true variance
    paths are proportional the likelihood is flat over rotations, yet the
    sampler still returns a sharp posterior: the smooth-AR(1) volatility
    prior prefers whichever rotation makes the shocks look most like
    clustered volatility, and in a few hundred observations that
    preference is worth tens of log points, chain after chain. The honest
    check is a test of the identifying condition on the data -- whether
    the shocks' variance *ratios* move over time -- which the public
    result carries and its summary reports.

    See Also:
        * :class:`~cultivars.multivariate.structural.stochastic_volatility.StochasticVolatilitySVAR`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._VolatilityStructuralFit`
          -- what ``_sample`` returns.
        * :class:`~cultivars_engine._internals._priors._VolatilityPrior` -- the
          prior on each path's persistence and variance.

    References:
        Lewis, D. J. (2021). Identifying shocks via time-varying volatility.
        *The Review of Economic Studies*, 88(6), 3086-3124.

        Bertsche, D. and Braun, R. (2022). Identification of structural vector
        autoregressions by stochastic volatility. *Journal of Business &
        Economic Statistics*, 40(1), 328-341.

    Example:
        Two shocks whose variances move differently, mixed by a known matrix.
        The posterior median of the impact matrix has the pattern of the
        mixing matrix, each column scaled to its shock's average variance:

        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from cultivars_engine._internals._models import _VolatilityIdentificationModel
        >>> from cultivars_engine._internals._priors import _VolatilityPrior
        >>> class Model(_VolatilityIdentificationModel[object]):
        ...     def identify(self, **controls):
        ...         return self._sample(**controls)
        >>> rng = np.random.default_rng(0)
        >>> h = np.zeros((400, 2))
        >>> for t in range(1, 400):
        ...     h[t] = 0.95 * h[t - 1] + [0.4, 0.15] * rng.standard_normal(2)
        >>> shocks = np.exp(h / 2.0) * rng.standard_normal((400, 2))
        >>> mixing = np.array([[1.0, 0.5], [-0.4, 1.0]])
        >>> resid = shocks @ mixing.T
        >>> source = SimpleNamespace(
        ...     names=("a", "b"),
        ...     nobs=400,
        ...     sigma_u=np.cov(resid.T),
        ...     resid=resid,
        ...     coefficients=np.zeros((0, 2, 2)),
        ...     ma_representation=None,
        ... )
        >>> fit = Model(source).identify(
        ...     n_draws=300, n_burn=100, thin=1, prior=_VolatilityPrior(), seed=0
        ... )
        >>> fit.impact_draws.shape, fit.h_draws.shape
        ((200, 2, 2), (200, 400, 2))
        >>> impact = np.median(fit.impact_draws, axis=0)
        >>> np.sign(impact).tolist(), bool(abs(impact[0, 0]) > abs(impact[0, 1]))
        ([[1.0, 1.0], [-1.0, 1.0]], True)
        >>> swapped = np.array([[0.1, -2.0], [3.0, 0.2]])
        >>> order, signs = Model._match_columns(swapped, np.diag([2.0, 3.0]))
        >>> order.tolist(), signs.tolist()
        ([1, 0], [-1.0, 1.0])
    """

    __slots__ = ()

    def _sample(
        self,
        *,
        n_draws: int,
        n_burn: int,
        thin: int,
        prior: _VolatilityPrior,
        seed: int | np.random.Generator | None,
    ) -> _VolatilityStructuralFit:
        """Run the Gibbs sampler on the source residuals.

        Args:
            n_draws: Total sampler iterations.
            n_burn: Burn-in discarded.
            thin: Keep every ``thin``-th post-burn draw.
            prior: The volatility prior.
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._VolatilityStructuralFit`.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent.
            NumericalError: If the structural matrix degenerates.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        resid = np.asarray(self.source.resid, dtype=np.float64)
        nobs, k = resid.shape
        sigma_u = np.asarray(self.source.sigma_u, dtype=np.float64)
        a_mat = np.linalg.inv(np.linalg.cholesky(sigma_u))
        prior_precision = 1e-4 * float(np.trace(np.linalg.inv(sigma_u))) / k
        h_path = np.zeros((nobs, k))
        phi = np.full(k, 0.9)
        sigma2 = np.full(k, 0.1)
        keep = (n_draws - n_burn + thin - 1) // thin
        impact_kept = np.empty((keep, k, k))
        h_kept = np.empty((keep, nobs, k))
        phi_kept = np.empty((keep, k))
        sigma2_kept = np.empty((keep, k))
        kept = 0
        for iteration in range(n_draws):
            _draw_structural_rows(resid, a_mat, h_path, prior_precision=prior_precision, rng=rng)
            shocks = resid @ a_mat.T
            for i in range(k):
                h_path[:, i] = _draw_stationary_volatility_path(
                    shocks[:, i],
                    h_path[:, i],
                    mu=0.0,
                    phi=float(phi[i]),
                    sigma2=float(sigma2[i]),
                    rng=rng,
                )
                _, phi[i], sigma2[i] = _draw_volatility_parameters(
                    h_path[:, i],
                    mu=0.0,
                    phi=float(phi[i]),
                    sigma2=float(sigma2[i]),
                    prior_mu=(0.0, 1.0),
                    prior_phi=prior.phi,
                    prior_sigma2=prior.sigma2,
                    rng=rng,
                    draw_mean=False,
                )
                h_path[:, i], _, phi[i], sigma2[i] = _interweave_volatility_parameters(
                    shocks[:, i],
                    h_path[:, i],
                    mu=0.0,
                    phi=float(phi[i]),
                    sigma2=float(sigma2[i]),
                    prior_mu=(0.0, 1.0),
                    prior_phi=prior.phi,
                    prior_sigma2=prior.sigma2,
                    rng=rng,
                    draw_mean=False,
                )
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                impact_kept[kept] = np.linalg.inv(a_mat)
                h_kept[kept] = h_path
                phi_kept[kept] = phi
                sigma2_kept[kept] = sigma2
                kept += 1
        # -- labelling: match every draw to a reference, then fix the reference's order
        reference = impact_kept[0].copy()
        for _ in range(2):
            aligned = np.empty_like(impact_kept)
            for index in range(keep):
                order, signs = self._match_columns(impact_kept[index], reference)
                aligned[index] = impact_kept[index][:, order] * signs[None, :]
            reference = np.median(aligned, axis=0)
        rows, cols = linear_sum_assignment(-np.abs(reference))
        diagonal_order = np.empty(k, dtype=np.int64)
        diagonal_order[rows] = cols
        reference = reference[:, diagonal_order]
        reference = reference * np.sign(np.diag(reference))[None, :]
        identity = np.arange(k)
        relabelled = 0
        for index in range(keep):
            order, signs = self._match_columns(impact_kept[index], reference)
            relabelled += int(bool(np.any(order != identity)))
            impact_kept[index] = impact_kept[index][:, order] * signs[None, :]
            h_kept[index] = h_kept[index][:, order]
            phi_kept[index] = phi_kept[index][order]
            sigma2_kept[index] = sigma2_kept[index][order]
        # -- scale: the likelihood cannot separate a path's level from its column's
        # scale, and a persistent path's sample mean sits far from its unconditional
        # zero; express every draw with zero *sample* mean and the level in B.
        level = h_kept.mean(axis=1)
        impact_kept *= np.exp(0.5 * level)[:, None, :]
        h_kept -= level[:, None, :]
        return _VolatilityStructuralFit(
            impact_draws=impact_kept,
            h_draws=h_kept,
            phi_draws=phi_kept,
            sigma2_draws=sigma2_kept,
            relabel_rate=relabelled / keep,
            nobs=nobs,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )

    @staticmethod
    def _match_columns(
        impact: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """The column permutation and signs that align ``impact`` with ``reference``.

        Columns are matched by assignment on absolute cosine similarity and
        signed so that each matched pair has positive inner product. Returns
        ``(order, signs)`` such that ``impact[:, order] * signs`` is the
        relabelled matrix; ``order`` also relabels anything indexed by shock.

        Args:
            impact: The impact matrix to relabel.
            reference: The matrix whose column order and signs are the target.
        """
        unit = impact / np.maximum(np.linalg.norm(impact, axis=0, keepdims=True), 1e-300)
        ref = reference / np.maximum(np.linalg.norm(reference, axis=0, keepdims=True), 1e-300)
        similarity = ref.T @ unit
        rows, cols = linear_sum_assignment(-np.abs(similarity))
        order = np.empty(impact.shape[1], dtype=np.int64)
        order[rows] = cols
        signs = np.sign(similarity[rows, cols])
        signs[signs == 0.0] = 1.0
        return order, np.asarray(signs, dtype=np.float64)


class _LongMemoryVolatilityModel[R](_UnivariateModel[R]):
    r"""Estimation engine of the long-memory stochastic-volatility model.

    Breidt, Crato, and de Lima's (1998) model: the log variance is an
    ARFIMA(1, d, 0), so volatility shocks decay hyperbolically, which is
    the autocorrelation shape squared and absolute returns actually show.
    One estimator is offered, and the reason is stated. The fractional
    operator has no finite state, so the exact likelihood is out of reach
    of the substrates, and the natural home of the model is the frequency
    domain: the Whittle criterion on the periodogram of the log-squared
    returns is the quasi-likelihood of the linearized model, consistent for
    ``(d, sigma2, phi)`` and computed in one FFT. The log-variance path
    comes from the spectral (Wiener-Kolmogorov) smoother, exact for the
    stationary linearized model under a circular approximation, and the
    truncated autoregressive state space is emitted for readers who want a
    Kalman filter on the same law, labelled as the truncation it is.

    The model is

    .. math::

       y_t = c + e^{h_t / 2}\, \varepsilon_t,
       \qquad (1 - \phi L)\, (1 - L)^d\, (h_t - \mu) = \sigma\, \eta_t .

    Args:
        endog: The observed series.
        mean: ``"constant"`` to remove the sample mean, ``"zero"`` to fix
            the observation mean at zero.
        short_memory: Whether the log variance carries an AR(1) factor in
            addition to the fractional one.

    Raises:
        SpecificationError: If ``mean`` is unrecognized.
        DimensionError: If the series is too short.

    Note:
        The memory parameter is searched below one half. A short-memory log
        variance with strong persistence is fitted at that bound: on 600
        observations of a log variance that is a first-order autoregression
        with coefficient 0.95, the estimate was 0.499.

    See Also:
        * :class:`~cultivars.multivariate.structural.stochastic_volatility.LongMemorySV`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._LongMemoryVolatilityFit`
          -- what ``_fit_whittle`` returns.
        * :class:`~cultivars_engine._internals._objectives._WhittleVolatilityObjective`
          -- the criterion.

    References:
        Breidt, F. J., Crato, N. and de Lima, P. (1998). The detection and
        estimation of long memory in stochastic volatility. *Journal of
        Econometrics*, 83(1-2), 325-348.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass that
        returns the raw record stands in for the public model. The fit and its
        smoothed log-variance path:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> h = np.zeros(400)
        >>> for t in range(1, 400):
        ...     h[t] = 0.95 * h[t - 1] + 0.25 * rng.standard_normal()
        >>> returns = np.exp(h / 2.0) * rng.standard_normal(400)

        >>> from cultivars_engine._internals._models import _LongMemoryVolatilityModel
        >>> class Model(_LongMemoryVolatilityModel[object]):
        ...     def fit(self):
        ...         return self._fit_whittle()
        >>> fit = Model(returns).fit()
        >>> fit.n_params, fit.nobs, fit.n_frequencies, fit.log_variance.shape
        (3, 400, 200, (400,))
        >>> bool(0.0 <= fit.params.d < 0.5), fit.params.phi
        (True, 0.0)
        >>> Model(returns, short_memory=True).fit().n_params
        4
        >>> bool(np.corrcoef(fit.log_variance, h)[0, 1] > 0.3)
        True
    """

    __slots__ = ("_mean_spec", "_short_memory")

    def __init__(
        self, endog: npt.ArrayLike, *, mean: str = "constant", short_memory: bool = False
    ) -> None:
        """Validate the specification and the data."""
        super().__init__(endog)
        if mean not in ("constant", "zero"):
            raise SpecificationError(f"mean must be 'constant' or 'zero'; got {mean!r}.")
        self._mean_spec = mean
        self._short_memory = bool(short_memory)
        self._ensure_length(100, "a long-memory stochastic-volatility model")

    @property
    def mean_spec(self) -> str:
        """Whether the observation mean is removed or fixed at zero."""
        return self._mean_spec

    @property
    def short_memory(self) -> bool:
        """Whether the log variance carries an AR(1) factor."""
        return self._short_memory

    def _resolved_mean(self) -> float:
        """The sample mean, or zero."""
        return float(np.mean(self._endog)) if self._mean_spec == "constant" else 0.0

    @abstractmethod
    def fit(self) -> R:
        """Estimate the specification and return the public result."""

    def _fit_whittle(self) -> _LongMemoryVolatilityFit:
        """Whittle estimation and the spectral smoother.

        Returns:
            The packed fit. The smoothed log variance has one standard error
            for every date, the root of the integrated error spectrum.
        """
        mean = self._resolved_mean()
        objective = _WhittleVolatilityObjective(
            endog=self._endog, mean=mean, short_memory=self._short_memory
        )
        params, llf = _maximize_likelihood(objective)
        star = objective._log_squared()
        n = star.shape[0]
        centered = star - float(np.mean(star))
        # Wiener-Kolmogorov smoother on the full (two-sided) FFT grid
        freqs = 2.0 * np.pi * np.fft.rfftfreq(n)
        signal = _fractional_spectrum(freqs[1:], d=params.d, sigma2=params.sigma2, phi=params.phi)
        noise = _LOG_CHI2_VAR / (2.0 * np.pi)
        gain = np.concatenate([[1.0], signal / (signal + noise)])
        smoothed = np.fft.irfft(gain * np.fft.rfft(centered), n=n)
        error_spectrum = signal * noise / (signal + noise)
        mse = float(np.mean(error_spectrum)) * 2.0 * np.pi
        n_mean = 1 if self._mean_spec == "constant" else 0
        return _LongMemoryVolatilityFit(
            params=params,
            llf=llf,
            n_params=2 + int(self._short_memory) + n_mean,
            nobs=n,
            n_frequencies=int(freqs.shape[0] - 1),
            log_variance=np.asarray(params.mu + smoothed, dtype=np.float64),
            log_variance_std=np.full(n, np.sqrt(max(mse, 0.0))),
        )


class _FactorVolatilityModel[R](ABC):
    r"""Estimation engine of the factor stochastic-volatility model.

    :math:`y_t = \Lambda f_t + \varepsilon_t` with every factor and every
    idiosyncratic error carrying its own log-AR(1) variance (Pitt and
    Shephard 1999; Chib, Nardari, and Shephard 2006): the covariance matrix
    of a wide panel moves every period through :math:`r` common volatilities
    and :math:`k` private ones, :math:`\Lambda H_t \Lambda^\top + D_t`,
    which is what makes the model tractable where a multivariate GARCH of
    the same dimension is not. Identification is by the triangular
    convention -- :math:`\Lambda` is lower triangular with a unit diagonal
    in its leading :math:`r` rows, so factor :math:`j` is scaled and signed
    by series :math:`j` -- and the factor log-variance levels are free.

    The Gibbs sampler alternates four exact blocks: the factors, one
    Gaussian per period given everything else; the free loadings, one
    weighted regression per row; the :math:`k` idiosyncratic paths and the
    :math:`r` factor paths by the Kim-Shephard-Chib mixture step; and every
    path's ``(mu, phi, sigma2)`` from their conditionals. Kastner,
    Fruehwirth-Schnatter, and Lopes (2017) show that interweaving the
    loading and factor-scale updates speeds mixing; that is not done here,
    and the draws should be thinned accordingly.

    Args:
        panel: The observed ``(nobs, k)`` panel; wide is welcome.
        n_factors: Factor count, at least one and below :math:`k`.
        series_names: One label per series. Defaults to ``x1 ... xk``.

    Raises:
        SpecificationError: If the factor count or the labels are
            malformed.
        DimensionError: If the panel cannot support the specification.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.factor_volatility.FactorSV`
          -- the public model.
        * :class:`~cultivars_engine._internals._fits._FactorVolatilityFit` --
          what ``_sample`` returns.
        * :class:`~cultivars_engine._internals._priors._VolatilityPrior` -- the
          prior on every path's parameters.

    References:
        Pitt, M. K. and Shephard, N. (1999). Time-varying covariances: a
        factor stochastic volatility approach. In *Bayesian Statistics 6*,
        547-570. Oxford University Press.

        Kastner, G., Fruehwirth-Schnatter, S. and Lopes, H. F. (2017).
        Efficient Bayesian inference for multivariate factor stochastic
        volatility models. *Journal of Computational and Graphical
        Statistics*, 26(4), 905-917.

    Example:
        Five series on one factor. The first loading is fixed at one by the
        triangular convention and the others are recovered in sign:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _FactorVolatilityModel
        >>> from cultivars_engine._internals._priors import _VolatilityPrior
        >>> class Model(_FactorVolatilityModel[object]):
        ...     def fit(self, **controls):
        ...         return self._sample(**controls)
        >>> rng = np.random.default_rng(0)
        >>> h = np.zeros(300)
        >>> for t in range(1, 300):
        ...     h[t] = 0.95 * h[t - 1] + 0.25 * rng.standard_normal()
        >>> factor = np.exp(h / 2.0) * rng.standard_normal(300)
        >>> loadings = np.array([1.0, 0.8, 0.6, -0.5, 0.3])
        >>> panel = np.outer(factor, loadings) + 0.5 * rng.standard_normal((300, 5))
        >>> model = Model(panel, n_factors=1)
        >>> model.series_names
        ('x1', 'x2', 'x3', 'x4', 'x5')
        >>> fit = model.fit(
        ...     n_draws=120,
        ...     n_burn=40,
        ...     thin=1,
        ...     prior=_VolatilityPrior(),
        ...     loading_prior_precision=1.0,
        ...     seed=0,
        ... )
        >>> fit.loading_draws.shape, fit.h_factor_draws.shape, fit.h_idio_draws.shape
        ((80, 5, 1), (80, 300, 1), (80, 300, 5))
        >>> mean = fit.loading_draws.mean(axis=0)[:, 0]
        >>> float(mean[0]), np.sign(mean).tolist()
        (1.0, [1.0, 1.0, 1.0, -1.0, 1.0])
        >>> Model(panel, n_factors=5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: n_factors (5) must be below the number ...
    """

    __slots__ = ("_n_factors", "_panel", "_series_names")

    def __init__(
        self,
        panel: npt.ArrayLike,
        *,
        n_factors: int,
        series_names: Sequence[str] | None = None,
    ) -> None:
        """Validate the panel, the factor count, and the labels."""
        self._panel = _validate_wide_panel(panel)
        nobs, k = self._panel.shape
        if int(n_factors) != n_factors or n_factors < 1:
            raise SpecificationError(f"n_factors must be an integer >= 1; got {n_factors!r}.")
        if n_factors >= k:
            raise DimensionError(
                f"n_factors ({n_factors}) must be below the number of series ({k})."
            )
        if nobs < _FACTOR_SV_MIN_OBS:
            raise DimensionError(
                "a factor stochastic-volatility model needs at least "
                f"{_FACTOR_SV_MIN_OBS} observations; got {nobs}."
            )
        self._n_factors = int(n_factors)
        if series_names is None:
            self._series_names = tuple(f"x{i + 1}" for i in range(k))
        else:
            resolved = tuple(str(name) for name in series_names)
            if len(resolved) != k:
                raise SpecificationError(
                    f"series_names must have one entry per series ({k}); got {len(resolved)}."
                )
            self._series_names = resolved

    @property
    def panel(self) -> npt.NDArray[np.float64]:
        """The observed panel."""
        return self._panel

    @property
    def n_factors(self) -> int:
        """Number of latent factors."""
        return self._n_factors

    @property
    def series_names(self) -> tuple[str, ...]:
        """One label per series."""
        return self._series_names

    @abstractmethod
    def fit(self) -> R:
        """Sample the posterior and return the public result."""

    def _sample(
        self,
        *,
        n_draws: int,
        n_burn: int,
        thin: int,
        prior: _VolatilityPrior,
        loading_prior_precision: float,
        seed: int | np.random.Generator | None,
    ) -> _FactorVolatilityFit:
        """Run the Gibbs sampler.

        Args:
            n_draws: Total sampler iterations.
            n_burn: Burn-in discarded.
            thin: Keep every ``thin``-th post-burn draw.
            prior: The volatility prior.
            loading_prior_precision: Prior precision on each free loading.
            seed: Seed or generator.

        Returns:
            The packed :class:`~cultivars_engine._internals._fits._FactorVolatilityFit`.

        Raises:
            SpecificationError: If the draw bookkeeping is inconsistent.
        """
        _validate_draw_schedule(n_draws, n_burn, thin)
        if loading_prior_precision <= 0.0:
            raise SpecificationError(
                f"loading_prior_precision must be positive; got {loading_prior_precision}."
            )
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        means = self._panel.mean(axis=0)
        y = self._panel - means
        nobs, k = y.shape
        r = self._n_factors
        # -- starts: the leading r series as factor proxies, unit-triangular loadings
        factors = y[:, :r].copy()
        loadings = np.zeros((k, r))
        loadings[np.arange(r), np.arange(r)] = 1.0
        h_idio = np.tile(np.log(np.maximum(y.var(axis=0), 1e-6)), (nobs, 1))
        h_factor = np.tile(np.log(np.maximum(factors.var(axis=0), 1e-6)), (nobs, 1))
        mu_idio = h_idio[0].copy()
        mu_factor = h_factor[0].copy()
        phi_idio = np.full(k, 0.9)
        phi_factor = np.full(r, 0.9)
        sigma2_idio = np.full(k, 0.1)
        sigma2_factor = np.full(r, 0.1)
        keep = (n_draws - n_burn + thin - 1) // thin
        loading_kept = np.empty((keep, k, r))
        factor_kept = np.empty((keep, nobs, r))
        h_factor_kept = np.empty((keep, nobs, r))
        h_idio_kept = np.empty((keep, nobs, k))
        mu_f_kept = np.empty((keep, r))
        phi_f_kept = np.empty((keep, r))
        sigma2_f_kept = np.empty((keep, r))
        mu_e_kept = np.empty((keep, k))
        phi_e_kept = np.empty((keep, k))
        sigma2_e_kept = np.empty((keep, k))
        kept = 0
        for iteration in range(n_draws):
            factors = _draw_factors(y, loadings, h_factor, h_idio, rng=rng)
            _draw_loading_rows(
                y, factors, loadings, h_idio, prior_precision=loading_prior_precision, rng=rng
            )
            resid = y - factors @ loadings.T
            for i in range(k):
                h_idio[:, i] = _draw_stationary_volatility_path(
                    resid[:, i],
                    h_idio[:, i],
                    mu=float(mu_idio[i]),
                    phi=float(phi_idio[i]),
                    sigma2=float(sigma2_idio[i]),
                    rng=rng,
                )
                mu_idio[i], phi_idio[i], sigma2_idio[i] = _draw_volatility_parameters(
                    h_idio[:, i],
                    mu=float(mu_idio[i]),
                    phi=float(phi_idio[i]),
                    sigma2=float(sigma2_idio[i]),
                    prior_mu=prior.mu,
                    prior_phi=prior.phi,
                    prior_sigma2=prior.sigma2,
                    rng=rng,
                )
                h_idio[:, i], mu_idio[i], phi_idio[i], sigma2_idio[i] = (
                    _interweave_volatility_parameters(
                        resid[:, i],
                        h_idio[:, i],
                        mu=float(mu_idio[i]),
                        phi=float(phi_idio[i]),
                        sigma2=float(sigma2_idio[i]),
                        prior_mu=prior.mu,
                        prior_phi=prior.phi,
                        prior_sigma2=prior.sigma2,
                        rng=rng,
                    )
                )
            for j in range(r):
                h_factor[:, j] = _draw_stationary_volatility_path(
                    factors[:, j],
                    h_factor[:, j],
                    mu=float(mu_factor[j]),
                    phi=float(phi_factor[j]),
                    sigma2=float(sigma2_factor[j]),
                    rng=rng,
                )
                mu_factor[j], phi_factor[j], sigma2_factor[j] = _draw_volatility_parameters(
                    h_factor[:, j],
                    mu=float(mu_factor[j]),
                    phi=float(phi_factor[j]),
                    sigma2=float(sigma2_factor[j]),
                    prior_mu=prior.mu,
                    prior_phi=prior.phi,
                    prior_sigma2=prior.sigma2,
                    rng=rng,
                )
                h_factor[:, j], mu_factor[j], phi_factor[j], sigma2_factor[j] = (
                    _interweave_volatility_parameters(
                        factors[:, j],
                        h_factor[:, j],
                        mu=float(mu_factor[j]),
                        phi=float(phi_factor[j]),
                        sigma2=float(sigma2_factor[j]),
                        prior_mu=prior.mu,
                        prior_phi=prior.phi,
                        prior_sigma2=prior.sigma2,
                        rng=rng,
                    )
                )
            if iteration >= n_burn and (iteration - n_burn) % thin == 0:
                loading_kept[kept] = loadings
                factor_kept[kept] = factors
                h_factor_kept[kept] = h_factor
                h_idio_kept[kept] = h_idio
                mu_f_kept[kept] = mu_factor
                phi_f_kept[kept] = phi_factor
                sigma2_f_kept[kept] = sigma2_factor
                mu_e_kept[kept] = mu_idio
                phi_e_kept[kept] = phi_idio
                sigma2_e_kept[kept] = sigma2_idio
                kept += 1
        return _FactorVolatilityFit(
            loading_draws=loading_kept,
            factor_draws=factor_kept,
            h_factor_draws=h_factor_kept,
            h_idio_draws=h_idio_kept,
            mu_factor_draws=mu_f_kept,
            phi_factor_draws=phi_f_kept,
            sigma2_factor_draws=sigma2_f_kept,
            mu_idio_draws=mu_e_kept,
            phi_idio_draws=phi_e_kept,
            sigma2_idio_draws=sigma2_e_kept,
            means=np.asarray(means, dtype=np.float64),
            nobs=nobs,
            n_draws=n_draws,
            n_burn=n_burn,
            thin=thin,
        )
