# filepath: /src/cultivars_engine/_internals/_objectives.py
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
r"""Optimizer surfaces: the estimation context an objective function closes over.

An objective here is a scalar function :math:`Q` of an unconstrained
vector :math:`\theta`, together with the map :math:`u` from that vector to
the parameters of the model. A fit is

.. math::

   \hat\theta = \arg\min_{\theta} Q(\theta), \qquad
   \hat\psi = u(\hat\theta), \qquad
   Q(\theta) =
   \begin{cases}
   -\ell\bigl(u(\theta)\bigr), & \text{where it can be evaluated}, \\
   10^{10}, & \text{otherwise},
   \end{cases}

with :math:`\ell` a log likelihood for most members and a sum of squares,
a restriction violation or a spectral criterion for the rest. The search
is unconstrained because :math:`u` carries the constraints: a variance is
an exponential, a stationary block a map from the reals to the
stationary region, a bounded parameter a scaled ``tanh`` or logistic.

Two commitments shape the module. First, the estimation context is an
object and not a lexical scope. Each concrete objective is a frozen,
slotted dataclass whose fields are what a closure would have captured
-- the data, the design blocks, the pre-sample constants, the orders --
and whose methods are what the closure would have computed, so the
criterion, the parameter map and the intermediate quantities a fit
needs after convergence are reachable by name. ``__call__`` makes the
instance itself the function handed to
:func:`scipy.optimize.minimize`. Second, what an optimizer needs to
know about a surface lives on the surface: the algorithm and its
options are class attributes, the starting points are a method, and a
draw that cannot be evaluated returns the penalty instead of raising,
because an exception inside a line search ends the fit and a large
value only ends the step.

Layout. The surfaces, by criterion:

* :class:`_Objective` is the interface: ``starts``, ``unpack`` and
  ``__call__``, with ``method`` and ``options``.
* Exact Kalman likelihoods of univariate models:
  :class:`_AutoRegressionObjective`, :class:`_BoxJenkinsObjective` and
  :class:`_FractionalIntegrationObjective`.
* Gaussian likelihoods with a variance recursion:
  :class:`_VarianceObjective` with :class:`_ConditionalVarianceObjective`
  and :class:`_FractionalVarianceObjective`.
* Concentrated criteria, searched without derivatives from several
  starts: :class:`_SmoothTransitionObjective`,
  :class:`_VectorSmoothTransitionObjective` and
  :class:`_MidasProfileObjective`.
* Structural identification: :class:`_ShortRunObjective`,
  :class:`_MixedHorizonObjective` and :class:`_CoDiagonalObjective`.
* Likelihoods of latent-state models: :class:`_StructuralObjective`,
  :class:`_NelsonSiegelObjective`, :class:`_QuasiVolatilityObjective`
  and, in the frequency domain, :class:`_WhittleVolatilityObjective`;
  :class:`_NonlinearLikelihoodObjective` with
  :class:`_DecayNelsonSiegelObjective`,
  :class:`_ParticleLikelihoodObjective` and
  :class:`_PerturbationObjective` on the nonlinear substrate.

Note:
    The penalty is :data:`~cultivars_engine._core._defaults._PENALTY`.
    The consumer is
    :func:`~cultivars_engine._internals._solvers._solve`, which runs the
    optimizer from every start and keeps the smallest value; it does not
    read the optimizer's convergence flag, so a surface that returns the
    penalty at every point yields its first start with the penalty as
    the criterion.

Example:
    The exact likelihood of a Gaussian AR(1), against its closed form:
    the stationary density of the first observation and the conditional
    densities of the rest.

    >>> import numpy as np
    >>> from cultivars_engine._internals._objectives import _AutoRegressionObjective
    >>> y = np.array([0.4, 1.1, 0.3, -0.2, 0.6, 1.4, 0.9])
    >>> surface = _AutoRegressionObjective(
    ...     y=y,
    ...     order=1,
    ...     has_const=True,
    ...     state_unit=np.array([1.0]),
    ...     identity=np.eye(1),
    ...     theta0=np.array([0.2, 0.5, 0.0]),
    ... )
    >>> params = surface.unpack(surface.theta0)
    >>> c, phi, s2 = params.const, float(params.ar_params[0]), params.sigma2
    >>> round(phi, 4), s2
    (0.4621, 1.0)
    >>> first = -0.5 * (np.log(2 * np.pi * s2 / (1 - phi**2)))
    >>> first -= 0.5 * (y[0] - c / (1 - phi)) ** 2 * (1 - phi**2) / s2
    >>> rest = -0.5 * np.sum(np.log(2 * np.pi * s2) + (y[1:] - c - phi * y[:-1]) ** 2 / s2)
    >>> bool(np.isclose(-surface(surface.theta0), first + rest))
    True
    >>> surface(np.array([0.2, 40.0, 0.0]))
    10000000000.0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt
from scipy.special import gamma as gamma_fn

from .._core._defaults import (
    _D_MAX,
    _LOG_2PI,
    _LOG_CHI2_MEAN,
    _LOG_CHI2_VAR,
    _PENALTY,
)
from .._core._estimators import (
    _gaussian_negloglik,
    _local_whittle_d,
    _ols,
    _periodogram,
)
from .._core._matrices import (
    _companion_matrix,
    _orthogonal_from_angles,
)
from .._core._polynomials import (
    _expand_ar,
    _expand_ma,
    _midas_weights,
    _nelson_siegel_loadings,
)
from .._core._recursions import (
    _arch_infinity_variance,
    _arch_infinity_weights,
    _linear_variance_recursion,
    _log_variance_recursion,
)
from .._core._reparams import (
    _sigmoid,
    _softplus,
    _unpack_stationary,
)
from .._core._spectra import (
    _fractional_spectrum,
)
from .._core._transforms import (
    _fractional_difference,
)
from .._core._types import (
    OptimizerMethod,
    OptimizerOptions,
)
from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._emitters import (
    _decay_nelson_siegel_state_space,
    _quasi_volatility_state_space,
)
from ._means import _MeanLayer
from ._parameters import (
    _AutoRegressionParameters,
    _BoxJenkinsParameters,
    _ConditionalVarianceParameters,
    _DecayNelsonSiegelParameters,
    _FractionalIntegrationParameters,
    _FractionalVarianceParameters,
    _LongMemoryVolatilityParameters,
    _NelsonSiegelParameters,
    _SmoothTransitionParameters,
    _StochasticVolatilityParameters,
    _StructuralParameters,
    _VarianceParameters,
)
from ._substrates import _LinearGaussianStateSpace, _NonlinearStateSpace

if TYPE_CHECKING:
    from ._models import _PerturbationModel

__all__ = [
    "_AutoRegressionObjective",
    "_BoxJenkinsObjective",
    "_CoDiagonalObjective",
    "_ConditionalVarianceObjective",
    "_DecayNelsonSiegelObjective",
    "_FractionalIntegrationObjective",
    "_FractionalVarianceObjective",
    "_MidasProfileObjective",
    "_MixedHorizonObjective",
    "_NelsonSiegelObjective",
    "_NonlinearLikelihoodObjective",
    "_Objective",
    "_ParticleLikelihoodObjective",
    "_PerturbationObjective",
    "_QuasiVolatilityObjective",
    "_ShortRunObjective",
    "_SmoothTransitionObjective",
    "_StructuralObjective",
    "_VarianceObjective",
    "_VectorSmoothTransitionObjective",
    "_WhittleVolatilityObjective",
]


class _Objective[P](ABC):
    """A scalar surface an optimizer minimizes, plus the map back to parameters.

    Subclasses hold the estimation context as fields and expose the criterion
    through ``__call__``, so an instance is itself the callable handed to
    :func:`scipy.optimize.minimize`.

    The type parameter :math:`P` is the structured parameter record the flat
    optimization vector maps onto, so ``unpack`` is statically typed per family
    rather than returning an anonymous tuple.

    Attributes:
        method: The :func:`scipy.optimize.minimize` algorithm this surface
            wants. Overridden by objectives whose criterion is not smooth.
        options: Algorithm options passed through to the optimizer, or ``None``
            for the scipy defaults.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._solve` -- minimizes a
          surface from every start and unpacks the best point.
        * :func:`~cultivars_engine._internals._solvers._maximize_likelihood` --
          the same, returning a log likelihood.
        * :data:`~cultivars_engine._core._defaults._PENALTY` -- the value a
          surface returns where it cannot be evaluated.

    Example:
        A surface written against the interface and handed to the solver:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._objectives import _Objective
        >>> from cultivars_engine._internals._solvers import _solve
        >>> @dataclass(frozen=True, slots=True)
        ... class Location(_Objective[float]):
        ...     data: np.ndarray
        ...
        ...     def starts(self):
        ...         return (np.zeros(1),)
        ...
        ...     def unpack(self, theta):
        ...         return float(theta[0])
        ...
        ...     def __call__(self, theta):
        ...         return float(np.sum((self.data - theta[0]) ** 2))
        >>> surface = Location(np.array([1.0, 2.0, 6.0]))
        >>> surface.method, surface.options
        ('L-BFGS-B', None)
        >>> estimate, value = _solve(surface)
        >>> round(estimate, 4), round(value, 4)
        (3.0, 14.0)
    """

    method: ClassVar[OptimizerMethod] = "L-BFGS-B"
    """The :func:`scipy.optimize.minimize` algorithm this surface wants.

    Overridden by objectives whose criterion is not smooth.
    """
    options: ClassVar[OptimizerOptions | None] = None
    """Algorithm options passed through to the optimizer.

    ``None`` for the scipy defaults.
    """

    __slots__ = ()

    @abstractmethod
    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the starting points the optimizer should try.

        Returns:
            One or more unconstrained parameter vectors. Most surfaces return a
            single warm start; a multi-modal surface returns a grid, and
            :func:`~cultivars_engine._internals._solvers._solve` keeps the best result.
        """

    @abstractmethod
    def unpack(self, theta: npt.NDArray[np.float64]) -> P:
        """Map an unconstrained vector to the structured parameters.

        Args:
            theta: The flat vector the optimizer searches over.

        Returns:
            The parameter record, with every reparameterization inverted.
        """

    @abstractmethod
    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Evaluate the criterion being minimized.

        Args:
            theta: The flat vector the optimizer searches over.

        Returns:
            The criterion value, or
            :data:`~cultivars_engine._core._defaults._PENALTY` if the draw is
            inadmissible or the evaluation fails numerically.
        """


@dataclass(frozen=True, kw_only=True, slots=True)
class _AutoRegressionObjective(_Objective[_AutoRegressionParameters]):
    """Exact Kalman likelihood of an AR(p) in companion state-space form.

    The observation vector, selection vector, and observation covariance are
    all determined by the first unit vector :math:`e_1`, so only :math:`e_1`
    and the identity are stored; the rest are reshaped views built on
    demand.

    Attributes:
        y: The endogenous series, used at full length.
        order: Autoregressive order ``p``.
        has_const: Whether a mean intercept is estimated.
        state_unit: The first unit vector :math:`e_1` of length ``p``.
        identity: The ``p`` by ``p`` identity, used to solve for the stationary
            mean of the state when a constant is present.
        theta0: The warm start, from the CSS fit.

    Note:
        The flat vector is the intercept when there is one, then the
        autoregressive block in the stationary reparameterization, then the
        log innovation variance. Every draw is therefore stationary, and the
        initial state law is the stationary one, centred at the mean the
        intercept implies.

    See Also:
        * :meth:`._AutoRegressionModel._build_objective` -- returns an instance.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass
        that supplies one stands in for the public model. The surface is the
        negative log-likelihood of the state space its parameters describe:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _AutoRegressionModel
        >>> class Model(_AutoRegressionModel[object]):
        ...     def fit(self): ...
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(120)
        >>> for t in range(2, 120):
        ...     y[t] = 0.3 + 0.5 * y[t - 1] - 0.2 * y[t - 2] + rng.standard_normal()
        >>> surface = Model(y, order=2, method="exact")._build_objective()
        >>> surface.order, surface.has_const, surface.theta0.shape
        (2, True, (4,))
        >>> params = surface.unpack(surface.theta0)
        >>> params.ar_params.shape, bool(params.sigma2 > 0.0)
        ((2,), True)
        >>> model = surface.state_space(params)
        >>> model.k_states, bool(np.isclose(surface(surface.theta0), -model.loglikelihood(y)))
        (2, True)
    """

    y: npt.NDArray[np.float64]
    """The endogenous series, used at full length."""
    order: int
    """Autoregressive order ``p``."""
    has_const: bool
    """Whether a mean intercept is estimated."""
    state_unit: npt.NDArray[np.float64]
    """The first unit vector :math:`e_1` of length ``p``."""
    identity: npt.NDArray[np.float64]
    """The ``p`` by ``p`` identity.

    Used to solve for the stationary mean of the state when a constant is
    present.
    """
    theta0: npt.NDArray[np.float64]
    """The warm start, from the CSS fit."""

    @property
    def design(self) -> npt.NDArray[np.float64]:
        """The observation matrix :math:`Z`, which selects the first state.

        Shape ``(1, p)``, a view of ``state_unit``.
        """
        return self.state_unit.reshape(1, self.order)

    @property
    def selection(self) -> npt.NDArray[np.float64]:
        """The selection matrix :math:`R`, which loads the shock on the first state.

        Shape ``(p, 1)``, a view of ``state_unit``.
        """
        return self.state_unit.reshape(self.order, 1)

    @property
    def obs_cov(self) -> npt.NDArray[np.float64]:
        """The observation covariance :math:`H`, identically zero for an AR.

        Shape ``(1, 1)``.
        """
        return np.zeros((1, 1), dtype=np.float64)

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the single CSS warm start."""
        return (self.theta0,)

    def unpack(self, theta: npt.NDArray[np.float64]) -> _AutoRegressionParameters:
        r"""Split the vector into intercept, AR block, and log variance.

        Args:
            theta: ``[const?, psi_1..psi_p, log sigma2]``.

        Returns:
            The parameter record, with :math:`\psi` mapped back through the
            partial-autocorrelation transform so the AR block is stationary.
        """
        p = self.order
        offset = 1 if self.has_const else 0
        return _AutoRegressionParameters(
            const=float(theta[0]) if self.has_const else 0.0,
            ar_params=_unpack_stationary(theta[offset : offset + p]),
            sigma2=float(np.exp(theta[offset + p])),
        )

    def state_space(self, parameters: _AutoRegressionParameters) -> _LinearGaussianStateSpace:
        """Build the companion state-space form at the given parameters.

        The initial state is the stationary mean implied by the intercept, so
        the likelihood is exact rather than conditional on a diffuse start.

        Args:
            parameters: An unpacked draw.

        Returns:
            The state-space model whose likelihood is the AR(p) likelihood.
        """
        transition = _companion_matrix(parameters.ar_params)
        state_intercept = parameters.const * self.state_unit
        initial_state = (
            np.linalg.solve(self.identity - transition, state_intercept)
            if self.has_const
            else np.zeros(self.order, dtype=np.float64)
        )
        return _LinearGaussianStateSpace(
            self.design,
            self.obs_cov,
            transition,
            self.selection,
            np.array([[parameters.sigma2]], dtype=np.float64),
            state_intercept=state_intercept,
            initial_state=initial_state,
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Return the negative exact log-likelihood.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        try:
            return -self.state_space(self.unpack(theta)).loglikelihood(self.y)
        except (NumericalError, np.linalg.LinAlgError):
            return _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _BoxJenkinsObjective(_Objective[_BoxJenkinsParameters]):
    r"""Exact Kalman likelihood of a multiplicative seasonal ARMA with regressors.

    Differencing is applied once when the objective is built, so the surface is
    defined on the stationary modeling series ``w`` and the optimizer never
    re-differences.

    With :math:`\phi^*(L) = \phi(L)\,\Phi(L^s)` and
    :math:`\theta^*(L) = \theta(L)\,\Theta(L^s)` the expanded polynomials,
    the surface is the exact Gaussian likelihood of

    .. math::

       \phi^*(L)\, (w_t - x_t^\top \beta) = \theta^*(L)\, \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),

    evaluated by the Kalman filter on Harvey's state-space form, with the
    regression entering as a time-varying observation intercept.

    Attributes:
        w: The differenced modeling series.
        design_x: The deterministic and exogenous block, differenced alongside
            ``w``; may have zero columns.
        order: Non-seasonal ``(p, d, q)``.
        seasonal_order: Seasonal ``(P, D, Q, s)``.
        theta0: The warm start.

    See Also:
        * :meth:`._BoxJenkinsModel._build_objective` -- returns an instance.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass
        that supplies one stands in for the public model. The blocks of the
        flat vector end at ``bounds``, and the last entry is the log
        variance:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _BoxJenkinsModel
        >>> class Model(_BoxJenkinsModel[object]):
        ...     def fit(self): ...
        >>> w = np.random.default_rng(0).standard_normal(80)
        >>> surface = Model(w, order=(1, 0, 1))._build_objective()
        >>> surface.k_beta, surface.bounds.tolist(), surface.theta0.shape
        (1, [1, 2, 2, 3, 3], (4,))
        >>> params = surface.unpack(surface.theta0)
        >>> params.ar_params.shape, params.ma_params.shape, params.seasonal_ar_params.shape
        ((1,), (1,), (0,))
        >>> bool(surface(surface.theta0) < 1e10)
        True
    """

    w: npt.NDArray[np.float64]
    """The differenced modeling series."""
    design_x: npt.NDArray[np.float64]
    """The deterministic and exogenous block, differenced alongside ``w``.

    May have zero columns.
    """
    order: tuple[int, int, int]
    """Non-seasonal ``(p, d, q)``."""
    seasonal_order: tuple[int, int, int, int]
    """Seasonal ``(P, D, Q, s)``."""
    theta0: npt.NDArray[np.float64]
    """The warm start."""

    @property
    def k_beta(self) -> int:
        """Width of the regression block.

        The number of columns of ``design_x``; zero when there is no regression.
        """
        return self.design_x.shape[1]

    @property
    def bounds(self) -> npt.NDArray[np.int_]:
        """Cumulative block boundaries within the flat parameter vector.

        The end positions of the regression, autoregressive, seasonal
        autoregressive, moving-average and seasonal moving-average blocks, in
        that order. The log variance sits at the last of them.
        """
        p, _d, q = self.order
        cap_p, _cap_d, cap_q, _s = self.seasonal_order
        return np.cumsum([self.k_beta, p, cap_p, q, cap_q])

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the single warm start."""
        return (self.theta0,)

    def unpack(self, theta: npt.NDArray[np.float64]) -> _BoxJenkinsParameters:
        """Split the vector into regression, AR, seasonal AR, MA, seasonal MA, variance.

        Args:
            theta: The flat vector, blocked in the order given by
                :attr:`bounds`.

        Returns:
            The parameter record. Both MA blocks are negated after the
            stationarity transform, which is what makes them invertible in the
            observation-equation sign convention.
        """
        p = self.order[0]
        q = self.order[2]
        cap_p = self.seasonal_order[0]
        cap_q = self.seasonal_order[2]
        idx = self.bounds
        return _BoxJenkinsParameters(
            beta=theta[: idx[0]],
            ar_params=_unpack_stationary(theta[idx[0] : idx[1]]) if p else np.zeros(0),
            seasonal_ar_params=(
                _unpack_stationary(theta[idx[1] : idx[2]]) if cap_p else np.zeros(0)
            ),
            ma_params=-_unpack_stationary(theta[idx[2] : idx[3]]) if q else np.zeros(0),
            seasonal_ma_params=(
                -_unpack_stationary(theta[idx[3] : idx[4]]) if cap_q else np.zeros(0)
            ),
            sigma2=float(np.exp(theta[idx[4]])),
        )

    def obs_intercept(self, parameters: _BoxJenkinsParameters) -> npt.NDArray[np.float64]:
        """The regression component that enters the observation intercept.

        Args:
            parameters: An unpacked draw.

        Returns:
            ``design_x @ beta``, or zeros when there is no regression block.
        """
        if not self.k_beta:
            return np.zeros(self.w.shape[0], dtype=np.float64)
        return self.design_x @ parameters.beta

    def state_space(self, parameters: _BoxJenkinsParameters) -> _LinearGaussianStateSpace:
        r"""Build the Harvey ARMA state-space form at the given parameters.

        Args:
            parameters: An unpacked draw.

        Returns:
            The state-space model for the multiplied polynomials
            :math:`\phi(L)\, \Phi(L^s)` and :math:`\theta(L)\, \Theta(L^s)`.
        """
        s = self.seasonal_order[3]
        return _LinearGaussianStateSpace._from_arma(
            _expand_ar(parameters.ar_params, parameters.seasonal_ar_params, s),
            _expand_ma(parameters.ma_params, parameters.seasonal_ma_params, s),
            parameters.sigma2,
            self.obs_intercept(parameters),
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Return the negative exact log-likelihood on the differenced series.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        try:
            return -self.state_space(self.unpack(theta)).loglikelihood(self.w)
        except (NumericalError, np.linalg.LinAlgError):
            return _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _FractionalIntegrationObjective(_Objective[_FractionalIntegrationParameters]):
    r"""Likelihood of an ARFIMA(p, d, q) on the fractionally differenced series.

    ``d`` and the short-memory block are estimated jointly: the fractional
    filter is re-applied at every draw, since the differenced series depends on
    ``d``.

    Attributes:
        y: The series, at full length.
        p: Short-memory AR order.
        q: Short-memory MA order.
        estimate_mean: Whether a mean is estimated.
        truncation: Length of the fractional-difference filter.
        theta0: The warm start, with ``d`` seeded from a local Whittle estimate.

    Note:
        The likelihood is exact in the short-memory block and approximate in
        :math:`d`: the filter :math:`(1 - L)^d` is truncated at the start of the
        sample (and at ``truncation`` terms), so the differenced series is
        treated as an ARMA process from its first observation. The memory
        parameter is :math:`d = d_{\max} \tanh(\cdot)` with
        :math:`d_{\max} = 0.499`.

    See Also:
        * :meth:`._FractionalIntegrationModel._build_objective` -- returns an
          instance.

    Example:
        At :math:`d = 0` the filter is the identity, and the surface is the
        ARMA likelihood of the demeaned series:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _FractionalIntegrationModel
        >>> class Model(_FractionalIntegrationModel[object]):
        ...     def fit(self): ...
        >>> y = np.random.default_rng(0).standard_normal(80)
        >>> surface = Model(y, order=(1, 0))._build_objective()
        >>> theta = surface.theta0.copy()
        >>> theta[surface.offset] = 0.0
        >>> params = surface.unpack(theta)
        >>> params.d
        0.0
        >>> bool(np.allclose(surface.differenced(params), y - params.mean))
        True
    """

    y: npt.NDArray[np.float64]
    """The series, at full length."""
    p: int
    """Short-memory AR order."""
    q: int
    """Short-memory MA order."""
    estimate_mean: bool
    """Whether a mean is estimated."""
    truncation: int
    """Length of the fractional-difference filter."""
    theta0: npt.NDArray[np.float64]
    """The warm start, with ``d`` seeded from a local Whittle estimate."""

    @property
    def offset(self) -> int:
        """Index of ``d`` in the flat vector.

        ``1`` with a mean, ``0`` without.
        """
        return 1 if self.estimate_mean else 0

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the single warm start."""
        return (self.theta0,)

    def unpack(self, theta: npt.NDArray[np.float64]) -> _FractionalIntegrationParameters:
        """Split the vector into mean, ``d``, AR, MA, and variance.

        Args:
            theta: ``[mu?, atanh(d / _D_MAX), psi_ar, psi_ma, log sigma2]``.

        Returns:
            The parameter record. ``d`` comes back through ``tanh`` scaled by
            :data:`~cultivars_engine._core._defaults._D_MAX`, which keeps the
            search unconstrained while confining ``d`` to the range where the
            filter converges.
        """
        i_d = self.offset
        i_ar = i_d + 1
        i_ma = i_ar + self.p
        i_sigma = i_ma + self.q
        return _FractionalIntegrationParameters(
            mean=float(theta[0]) if self.estimate_mean else 0.0,
            d=_D_MAX * float(np.tanh(theta[i_d])),
            ar_params=_unpack_stationary(theta[i_ar:i_ma]) if self.p else np.zeros(0),
            ma_params=-_unpack_stationary(theta[i_ma:i_sigma]) if self.q else np.zeros(0),
            sigma2=float(np.exp(theta[i_sigma])),
        )

    def differenced(self, parameters: _FractionalIntegrationParameters) -> npt.NDArray[np.float64]:
        """Apply the fractional filter to the demeaned series.

        Args:
            parameters: An unpacked draw.

        Returns:
            The short-memory series the ARMA block is fitted to.
        """
        return _fractional_difference(
            self.y - parameters.mean, parameters.d, truncation=self.truncation
        )

    def state_space(
        self, parameters: _FractionalIntegrationParameters
    ) -> _LinearGaussianStateSpace:
        """Build the ARMA state-space form for the short-memory block.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The state-space model at those parameters.
        """
        return _LinearGaussianStateSpace._from_arma(
            parameters.ar_params,
            parameters.ma_params,
            parameters.sigma2,
            np.zeros(self.y.shape[0], dtype=np.float64),
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Return the negative log-likelihood of the differenced series.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        parameters = self.unpack(theta)
        try:
            w = self.differenced(parameters)
            return -self.state_space(parameters).loglikelihood(w)
        except (NumericalError, np.linalg.LinAlgError, ValueError):
            return _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _VarianceObjective[P: _VarianceParameters](_Objective[P]):
    r"""Gaussian likelihood of a conditional-mean model with a time-varying variance.

    Holds the estimation context every conditional-variance family shares: the
    series being explained, the conditional-mean design block, and the
    pre-sample variance the recursion is seeded with. The criterion is written
    once here, because it is the same for every family once the variance path
    exists — what differs is how the path is produced and which draws are
    admissible, and those are the two abstract hooks.

    With :math:`\hat\varepsilon_t` the mean residuals and :math:`h_t` the
    variance path at a draw, the criterion is

    .. math::

       Q(\theta) = \frac{1}{2} \sum_{t} \Bigl( \log 2\pi + \log h_t
       + \frac{\hat\varepsilon_t^2}{h_t} \Bigr),

    or the penalty when the draw is not admissible.

    Attributes:
        mean: The conditional-mean layer, which owns its own data and turns a
            parameter block into residuals. Delegating rather than holding a
            design matrix is what lets one criterion serve a regression mean
            and a moving-average recursion alike.
        backcast: Pre-sample variance, an exponentially weighted mean square.
        theta0: The warm start.

    See Also:
        * :class:`~cultivars_engine._internals._objectives._ConditionalVarianceObjective`
          -- the finite-order families.
        * :class:`~cultivars_engine._internals._objectives._FractionalVarianceObjective`
          -- the fractionally integrated family.
        * :class:`~cultivars_engine._internals._means._MeanLayer` -- the
          conditional-mean layer the residuals come from.
        * :func:`~cultivars_engine._core._estimators._gaussian_negloglik` -- the
          criterion.
    """

    mean: _MeanLayer
    """The conditional-mean layer.

    It owns its own data and turns a parameter block into residuals.
    Delegating to it, in place of holding a design matrix, is what lets one
    criterion serve a regression mean and a moving-average recursion alike.
    """
    backcast: float
    """Pre-sample variance, an exponentially weighted mean square."""
    theta0: npt.NDArray[np.float64]
    """The warm start."""

    @property
    def target(self) -> npt.NDArray[np.float64]:
        """The series the mean model explains, as the layer trimmed it.

        Shape ``(nobs,)``.
        """
        return self.mean.target

    @property
    def k_mean(self) -> int:
        """Width of the conditional-mean parameter block.

        The mean block comes first in the flat vector; the variance block
        starts at this position.
        """
        return self.mean.n_parameters

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the single warm start."""
        return (self.theta0,)

    def residuals(self, parameters: P) -> npt.NDArray[np.float64]:
        """Mean residuals the variance recursion is driven by.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The residuals of the mean equation, aligned with the mean layer's
            target.
        """
        return self.mean.residuals(parameters.mean)

    def fitted(self, parameters: P) -> npt.NDArray[np.float64]:
        """Conditional means implied by the mean block.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The conditional means, aligned with the mean layer's target.
        """
        return self.mean.fitted(parameters.mean)

    @abstractmethod
    def variance_path(
        self, resid: npt.NDArray[np.float64], parameters: P
    ) -> npt.NDArray[np.float64]:
        """Run the family's variance recursion.

        Args:
            resid: Mean residuals.
            parameters: An unpacked draw.

        Returns:
            The conditional-variance path, in levels for every family.
        """

    @abstractmethod
    def is_admissible(self, parameters: P) -> bool:
        """Whether the draw implies a usable variance path.

        Args:
            parameters: An unpacked draw.

        Returns:
            ``True`` if the draw should be evaluated rather than penalized.
        """

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Return the joint negative Gaussian log-likelihood.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        parameters = self.unpack(theta)
        if not self.is_admissible(parameters):
            return _PENALTY
        resid = self.residuals(parameters)
        return _gaussian_negloglik(resid, self.variance_path(resid, parameters))


@dataclass(frozen=True, kw_only=True, slots=True)
class _ConditionalVarianceObjective(_VarianceObjective[_ConditionalVarianceParameters]):
    r"""Joint Gaussian likelihood of an AR mean with a finite-order variance.

    The variance block of the flat vector depends on the family. For
    GARCH the intercept is an exponential and the two lag blocks are
    softplus transforms, so every draw has non-negative coefficients. For
    GJR the asymmetry block is free and a draw is admissible when
    :math:`\alpha_i + \gamma_i \ge 0` at every lag. For EGARCH the whole
    block is free, since the recursion is in the log variance. In every
    family a draw is refused when its persistence reaches 0.999:
    :math:`\sum \alpha + \tfrac{1}{2} \sum \gamma + \sum \beta` for the level
    recursions and :math:`|\sum \beta|` for the log recursion.

    Attributes:
        vol: Family key selecting the recursion and the reparameterization.
        p: Order of the shock-magnitude block.
        o: Order of the asymmetry block.
        q: Order of the persistence block.

    See Also:
        * :meth:`._ShortMemoryVarianceModel._build_objective` -- returns an
          instance.
        * :class:`~cultivars_engine._internals._parameters._ConditionalVarianceParameters`
          -- what ``unpack`` returns.
        * :func:`~cultivars_engine._core._recursions._linear_variance_recursion`
          -- the GARCH and GJR path.
        * :func:`~cultivars_engine._core._recursions._log_variance_recursion` --
          the EGARCH path.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass
        that supplies one stands in for the public model. The criterion is
        the Gaussian likelihood of the residuals at the variance path, and a
        draw at the persistence bound is refused:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _ShortMemoryVarianceModel
        >>> class Model(_ShortMemoryVarianceModel[object]):
        ...     def fit(self): ...
        >>> returns = np.random.default_rng(0).standard_normal(300)
        >>> surface = Model(returns, vol="GARCH", p=1, o=0, q=1)._build_objective()
        >>> params = surface.unpack(surface.theta0)
        >>> resid = surface.residuals(params)
        >>> path = surface.variance_path(resid, params)
        >>> by_hand = 0.5 * np.sum(np.log(2 * np.pi) + np.log(path) + resid**2 / path)
        >>> bool(np.isclose(surface(surface.theta0), by_hand))
        True
        >>> explosive = surface.theta0.copy()
        >>> explosive[-1] = 10.0
        >>> surface.is_admissible(surface.unpack(explosive)), surface(explosive)
        (False, 10000000000.0)
    """

    vol: str
    """Family key selecting the recursion and the reparameterization."""
    p: int
    """Order of the shock-magnitude block."""
    o: int
    """Order of the asymmetry block."""
    q: int
    """Order of the persistence block."""

    def unpack(self, theta: npt.NDArray[np.float64]) -> _ConditionalVarianceParameters:
        """Split the vector into the mean block and the variance block.

        Args:
            theta: ``[mean, omega_raw, alpha_raw, gamma_raw?, beta_raw]``.

        Returns:
            The parameter record, with the family's positivity transforms
            already inverted.
        """
        p, o, q = self.p, self.o, self.q
        mean, v = theta[: self.k_mean], theta[self.k_mean :]
        if self.vol == "GARCH":
            return _ConditionalVarianceParameters(
                mean=mean,
                omega=float(np.exp(v[0])),
                alpha=_softplus(v[1 : 1 + p]),
                gamma=np.zeros(0),
                beta=_softplus(v[1 + p : 1 + p + q]),
            )
        if self.vol == "GJR":
            return _ConditionalVarianceParameters(
                mean=mean,
                omega=float(np.exp(v[0])),
                alpha=_softplus(v[1 : 1 + p]),
                gamma=v[1 + p : 1 + p + o],
                beta=_softplus(v[1 + p + o : 1 + p + o + q]),
            )
        return _ConditionalVarianceParameters(
            mean=mean,
            omega=float(v[0]),
            alpha=v[1 : 1 + p],
            gamma=v[1 + p : 1 + p + o],
            beta=v[1 + p + o : 1 + p + o + q],
        )

    def variance_path(
        self,
        resid: npt.NDArray[np.float64],
        parameters: _ConditionalVarianceParameters,
    ) -> npt.NDArray[np.float64]:
        """Run the family's variance recursion.

        Args:
            resid: Mean residuals.
            parameters: An unpacked draw.

        Returns:
            The conditional-variance path, in levels for every family.
        """
        recursion = _log_variance_recursion if self.vol == "EGARCH" else _linear_variance_recursion
        return recursion(
            resid,
            parameters.omega,
            parameters.alpha,
            parameters.gamma,
            parameters.beta,
            self.backcast,
        )

    def is_admissible(self, parameters: _ConditionalVarianceParameters) -> bool:
        """Whether the draw implies a covariance-stationary variance process.

        Args:
            parameters: An unpacked draw.

        Returns:
            ``True`` if the persistence sum is inside the unit circle. For the
            log-variance family only the persistence block matters; for the
            level families the asymmetry block counts at half weight, its
            unconditional frequency. A GJR draw must also keep the loading on
            a negative shock, ``alpha_i + gamma_i``, non-negative at every
            lag: ``gamma`` is searched unconstrained, and a loading below
            zero lets a run of negative shocks carry the variance through
            zero.
        """
        if self.vol == "EGARCH":
            return bool(abs(parameters.beta.sum()) < 0.999)
        weight = parameters.alpha.sum() + 0.5 * parameters.gamma.sum() + parameters.beta.sum()
        if self.vol == "GJR":
            loading = np.zeros(max(parameters.alpha.size, parameters.gamma.size))
            loading[: parameters.alpha.size] += parameters.alpha
            loading[: parameters.gamma.size] += parameters.gamma
            if bool(np.any(loading < 0.0)):
                return False
        return bool(weight < 0.999)


@dataclass(frozen=True, kw_only=True, slots=True)
class _FractionalVarianceObjective(_VarianceObjective[_FractionalVarianceParameters]):
    r"""Gaussian likelihood of a fractionally integrated variance process.

    The variance is the ARCH(:math:`\infty`) form
    :math:`h_t = \omega + \sum_{j \ge 1} \lambda_j \varepsilon_{t-j}^2`
    truncated at ``truncation`` lags, with the weights :math:`\lambda_j`
    implied by :math:`(\phi, d, \beta)`. All three are logistic transforms,
    so each lies in :math:`(0, 1)`.

    Attributes:
        truncation: Number of infinite-order weights retained.

    See Also:
        * :meth:`._FractionalVarianceModel._build_objective` -- returns an
          instance.
        * :class:`~cultivars_engine._internals._parameters._FractionalVarianceParameters`
          -- what ``unpack`` returns.
        * :func:`~cultivars_engine._core._recursions._arch_infinity_weights` --
          the weights and their sign condition.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass
        that supplies one stands in for the public model. The flat vector
        holds the mean and four variance coordinates, and the starting point
        is admissible:

        >>> import numpy as np
        >>> from cultivars_engine._internals._models import _FractionalVarianceModel
        >>> class Model(_FractionalVarianceModel[object]):
        ...     def fit(self): ...
        >>> returns = np.random.default_rng(0).standard_normal(300)
        >>> surface = Model(returns, truncation=50)._build_objective()
        >>> surface.theta0.shape, surface.truncation
        ((5,), 50)
        >>> params = surface.unpack(surface.theta0)
        >>> surface.is_admissible(params), bool(0.0 < params.d < 1.0)
        (True, True)
        >>> path = surface.variance_path(returns - params.mean[0], params)
        >>> path.shape, bool((path > 0.0).all())
        ((300,), True)
    """

    truncation: int
    """Number of infinite-order weights retained."""

    def unpack(self, theta: npt.NDArray[np.float64]) -> _FractionalVarianceParameters:
        """Split the vector into the mean block, intercept, and three weights.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        k = self.k_mean
        return _FractionalVarianceParameters(
            mean=theta[:k],
            omega=float(np.exp(theta[k])),
            phi=_sigmoid(float(theta[k + 1])),
            d=_sigmoid(float(theta[k + 2])),
            beta=_sigmoid(float(theta[k + 3])),
        )

    def variance_path(
        self,
        resid: npt.NDArray[np.float64],
        parameters: _FractionalVarianceParameters,
    ) -> npt.NDArray[np.float64]:
        """Run the truncated infinite-order variance recursion.

        Args:
            resid: Residuals of the mean equation.
            parameters: The parameter record of a draw.

        Returns:
            The conditional variance at each observation.
        """
        return _arch_infinity_variance(
            resid,
            parameters.omega,
            parameters.phi,
            parameters.d,
            parameters.beta,
            self.backcast,
            self.truncation,
        )

    def is_admissible(self, parameters: _FractionalVarianceParameters) -> bool:
        """Whether every retained weight is non-negative.

        A negative weight implies a negative conditional variance somewhere in
        the sample, so the draw is rejected on a short prefix before the full
        recursion runs.

        Args:
            parameters: An unpacked draw.

        Returns:
            ``True`` if no weight in the prefix is materially negative.
        """
        lam = _arch_infinity_weights(
            parameters.phi, parameters.d, parameters.beta, min(self.truncation, 200)
        )
        return not bool(np.any(lam < -1e-6))


@dataclass(frozen=True, kw_only=True, slots=True)
class _SmoothTransitionObjective(_Objective[_SmoothTransitionParameters]):
    r"""Concentrated sum of squares of a smooth-transition autoregression.

    Only the two transition parameters are searched; conditional on them the
    model is linear, so the regime coefficients come from one least-squares
    solve. The surface is flat in ``gamma`` far from the data and has local
    minima in the threshold, which is why the algorithm is derivative-free and
    the search is multi-start.

    The transition variable is standardized by ``scale`` before entering the
    transition function, so ``gamma`` is scale-free and comparable across
    series.

    In symbols, with :math:`u_t = (z_t - c) / s` the standardized transition
    variable,

    .. math::

       Q(\gamma, c) = \min_{\beta_L, \beta_U} \sum_t \Bigl( y_t
       - (1 - G_t)\, x_t^\top \beta_L - G_t\, x_t^\top \beta_U \Bigr)^2,
       \qquad
       G_t = \frac{1}{1 + e^{-\gamma u_t}} \ \text{ or } \ 1 - e^{-\gamma u_t^2},

    for the logistic and the exponential transition. A draw is refused when
    the threshold lies outside the range of the transition variable, or
    when either regime carries fewer effective observations than it has
    coefficients plus one.

    Attributes:
        target: The series the model explains, trimmed by the lag and the delay.
        design: The per-regime regressor block, intercept first.
        z: The transition variable, aligned with ``target``.
        scale: Standard deviation of ``z``.
        transition: ``"logistic"`` or ``"exponential"``.
        seeds: Starting points, crossed over a grid of transition speeds and two
            candidate thresholds.

    See Also:
        * :meth:`._SmoothTransitionModel._build_objective` -- returns an
          instance.
        * :class:`~cultivars_engine._internals._parameters._SmoothTransitionParameters`
          -- what ``unpack`` returns.
        * :class:`~cultivars_engine._internals._objectives._VectorSmoothTransitionObjective`
          -- the multivariate counterpart, without the two refusals.

    Example:
        A noiseless two-regime line. At the true split with a steep
        transition the two regressions fit exactly, and a threshold beyond
        the data is refused:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _SmoothTransitionObjective
        >>> z = np.linspace(-2.0, 2.0, 41)
        >>> design = np.column_stack([np.ones(41), z])
        >>> target = np.where(z <= 0.0, 1.0, -1.0) + 0.5 * z
        >>> surface = _SmoothTransitionObjective(
        ...     target=target,
        ...     design=design,
        ...     z=z,
        ...     scale=1.0,
        ...     transition="logistic",
        ...     seeds=(np.array([3.0, 0.1]),),
        ... )
        >>> params = surface.unpack(np.array([10.0, 0.05]))
        >>> ssr, beta, _ = surface.least_squares(params)
        >>> beta.round(3).tolist(), bool(ssr < 1e-12)
        ([1.0, 0.5, -1.0, 0.5], True)
        >>> surface.weights(surface.unpack(np.zeros(2)))[[0, 20, 40]].round(4).tolist()
        [0.1192, 0.5, 0.8808]
        >>> surface(np.array([0.0, 3.0]))
        10000000000.0
    """

    method: ClassVar[OptimizerMethod] = "Nelder-Mead"
    """Nelder-Mead simplex search.

    The concentrated sum of squares has no reliable gradient in the threshold.
    """
    options: ClassVar[OptimizerOptions | None] = {
        "xatol": 1e-4,
        "fatol": 1e-7,
        "maxiter": 2000,
    }
    """Simplex tolerances and iteration cap for this surface."""

    target: npt.NDArray[np.float64]
    """The series the model explains, trimmed by the lag and the delay."""
    design: npt.NDArray[np.float64]
    """The per-regime regressor block, intercept first."""
    z: npt.NDArray[np.float64]
    """The transition variable, aligned with ``target``."""
    scale: float
    """Standard deviation of ``z``."""
    transition: str
    """``"logistic"`` or ``"exponential"``."""
    seeds: tuple[npt.NDArray[np.float64], ...]
    """Starting points of the search.

    A grid of transition speeds crossed with two candidate thresholds.
    """

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the multi-start grid."""
        return self.seeds

    def unpack(self, theta: npt.NDArray[np.float64]) -> _SmoothTransitionParameters:
        r"""Map :math:`[\log \gamma,\; c]` to the transition parameters.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return _SmoothTransitionParameters(gamma=float(np.exp(theta[0])), threshold=float(theta[1]))

    def weights(self, parameters: _SmoothTransitionParameters) -> npt.NDArray[np.float64]:
        """Evaluate the transition function.

        Args:
            parameters: An unpacked draw.

        Returns:
            Weights in ``[0, 1]``, monotone in the standardized transition
            variable for the logistic form and symmetric about the threshold
            for the exponential form. The exponent is clipped so that an
            extreme ``gamma`` saturates rather than overflowing.
        """
        u = (self.z - parameters.threshold) / self.scale
        if self.transition == "logistic":
            return 1.0 / (1.0 + np.exp(-np.clip(parameters.gamma * u, -50.0, 50.0)))
        return 1.0 - np.exp(-np.clip(parameters.gamma * u**2, 0.0, 50.0))

    def regressors(self, parameters: _SmoothTransitionParameters) -> npt.NDArray[np.float64]:
        """Stack the two weighted regime blocks side by side.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The design repeated twice, columns of the lower regime first, each
            block weighted by its regime's transition weight.
        """
        g = self.weights(parameters)
        return np.column_stack([self.design * (1.0 - g)[:, None], self.design * g[:, None]])

    def least_squares(
        self, parameters: _SmoothTransitionParameters
    ) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Solve for the regime coefficients at fixed transition parameters.

        Args:
            parameters: An unpacked draw.

        Returns:
            A tuple ``(ssr, beta, resid)``; ``beta`` stacks the lower-regime
            coefficients ahead of the upper-regime coefficients.
        """
        regressors = self.regressors(parameters)
        beta, ssr = _ols(regressors, self.target)
        return ssr, beta, self.target - regressors @ beta

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Return the concentrated sum of squared residuals.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw whose threshold lies outside the
            sample range of the transition variable, or that leaves either
            regime fewer than one effective observation per coefficient plus
            one, scores a large finite penalty: there the threshold is no
            longer identified apart from the speed, one regime block is
            fitted to a handful of tail points, and the least-squares
            coefficients are unbounded.
        """
        parameters = self.unpack(theta)
        if not float(self.z.min()) <= parameters.threshold <= float(self.z.max()):
            return _PENALTY
        upper = self.weights(parameters)
        floor = self.design.shape[1] + 1
        if float(upper.sum()) < floor or float((1.0 - upper).sum()) < floor:
            return _PENALTY
        return self.least_squares(parameters)[0]


@dataclass(frozen=True, kw_only=True, slots=True)
class _VectorSmoothTransitionObjective(_Objective[_SmoothTransitionParameters]):
    r"""Concentrated Gaussian likelihood of a smooth-transition VAR.

    The multivariate counterpart of :class:`_SmoothTransitionObjective`, with
    one substantive change: the concentrated criterion is the log-determinant
    of the residual covariance rather than a sum of squares, because with more
    than one equation the sum of squares would weight the equations by their
    innovation variances and let the noisiest series choose the transition.
    Conditional on ``(gamma, c)`` the model is linear, so the regime
    coefficients come from one multivariate least-squares solve and only the
    two transition parameters are searched -- derivative-free and multi-start,
    for the same flat-in-``gamma``, multimodal-in-``c`` reasons as the
    univariate surface.

    The criterion is :math:`\log \det \bigl( \hat U^\top \hat U / n \bigr)`
    with :math:`\hat U` the residuals of the multivariate least-squares fit
    at :math:`(\gamma, c)`, which is the concentrated negative log
    likelihood up to a constant and a factor :math:`n / 2`.

    Attributes:
        target: ``(nobs, k)`` block being explained, trimmed for lags and
            delay.
        design: The per-regime regressor block, deterministic terms first.
        z: The transition variable, aligned with ``target``.
        scale: Standard deviation of ``z``; ``gamma`` is per unit of it.
        transition: ``"logistic"`` or ``"exponential"``.
        seeds: Starting points over :math:`[\log \gamma,\; c]`.

    Warning:
        Unlike the univariate surface, this one has no admissible region. A
        threshold outside the range of the transition variable, or a regime
        left with fewer effective observations than it has coefficients, is
        scored like any other point, and the log determinant rewards a regime
        that a handful of observations fit exactly. On linear data the search
        can therefore end at a split that gives one regime two observations
        and coefficients of arbitrary size.

    See Also:
        * :meth:`._SmoothTransitionVectorAutoRegressionModel._build_objective`
          -- returns an instance.
        * :class:`~cultivars_engine._internals._parameters._SmoothTransitionParameters`
          -- what ``unpack`` returns.
        * :class:`~cultivars_engine._internals._objectives._SmoothTransitionObjective`
          -- the univariate counterpart.

    Example:
        The same two-regime line in two equations. A threshold far beyond
        the data leaves the upper regime empty and is still scored:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _VectorSmoothTransitionObjective
        >>> z = np.linspace(-2.0, 2.0, 41)
        >>> design = np.column_stack([np.ones(41), z])
        >>> line = np.where(z <= 0.0, 1.0, -1.0) + 0.5 * z
        >>> noise = 0.01 * np.random.default_rng(0).standard_normal((41, 2))
        >>> surface = _VectorSmoothTransitionObjective(
        ...     target=np.column_stack([line, -line]) + noise,
        ...     design=design,
        ...     z=z,
        ...     scale=1.0,
        ...     transition="logistic",
        ...     seeds=(np.array([3.0, 0.1]),),
        ... )
        >>> beyond = np.array([3.0, 30.0])
        >>> bool(surface.weights(surface.unpack(beyond)).sum() < 1e-12)
        True
        >>> bool(np.isfinite(surface(beyond))), bool(surface(beyond) < 1e10)
        (True, True)
        >>> bool(surface(np.array([3.0, 0.05])) < surface(beyond))
        True
    """

    method: ClassVar[OptimizerMethod] = "Nelder-Mead"
    """Nelder-Mead simplex search.

    The concentrated criterion has no reliable gradient in the threshold.
    """
    options: ClassVar[OptimizerOptions | None] = {
        "xatol": 1e-4,
        "fatol": 1e-7,
        "maxiter": 2000,
    }
    """Simplex tolerances and iteration cap for this surface."""

    target: npt.NDArray[np.float64]
    """``(nobs, k)`` block being explained, trimmed for lags and delay."""
    design: npt.NDArray[np.float64]
    """The per-regime regressor block, deterministic terms first."""
    z: npt.NDArray[np.float64]
    """The transition variable, aligned with ``target``."""
    scale: float
    """Standard deviation of ``z``; ``gamma`` is per unit of it."""
    transition: str
    """``"logistic"`` or ``"exponential"``."""
    seeds: tuple[npt.NDArray[np.float64], ...]
    r"""Starting points over :math:`[\log \gamma,\; c]`."""

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the multi-start grid."""
        return self.seeds

    def unpack(self, theta: npt.NDArray[np.float64]) -> _SmoothTransitionParameters:
        r"""Map :math:`[\log \gamma,\; c]` to the transition parameters.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return _SmoothTransitionParameters(gamma=float(np.exp(theta[0])), threshold=float(theta[1]))

    def weights(self, parameters: _SmoothTransitionParameters) -> npt.NDArray[np.float64]:
        """Evaluate the transition function, exponent clipped against overflow.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The weight of the upper regime at each observation, in ``[0, 1]``.
        """
        u = (self.z - parameters.threshold) / self.scale
        if self.transition == "logistic":
            return 1.0 / (1.0 + np.exp(-np.clip(parameters.gamma * u, -50.0, 50.0)))
        return 1.0 - np.exp(-np.clip(parameters.gamma * u**2, 0.0, 50.0))

    def regressors(self, parameters: _SmoothTransitionParameters) -> npt.NDArray[np.float64]:
        """Stack the two weighted regime blocks side by side, lower first.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The design repeated twice, columns of the lower regime first, each
            block weighted by its regime's transition weight.
        """
        g = self.weights(parameters)
        return np.column_stack([self.design * (1.0 - g)[:, None], self.design * g[:, None]])

    def concentrated(
        self, parameters: _SmoothTransitionParameters
    ) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Solve for the regime coefficients at fixed transition parameters.

        Args:
            parameters: An unpacked draw.

        Returns:
            A tuple ``(logdet, coef, resid)``: the log-determinant of the
            residual covariance (``inf`` when it is singular), the stacked
            coefficient matrix with the lower-regime rows first, and the
            residuals.
        """
        regressors = self.regressors(parameters)
        coef: npt.NDArray[np.float64] = np.linalg.lstsq(regressors, self.target, rcond=None)[0]
        resid = self.target - regressors @ coef
        sign, logdet = np.linalg.slogdet(resid.T @ resid / self.target.shape[0])
        return (float(logdet) if sign > 0 else np.inf), coef, resid

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Return the concentrated negative log-likelihood, up to constants.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize.

        Note:
            The value is ``inf``, not the penalty, when the residual covariance
            is singular, and no draw is refused for its threshold or its regime
            sizes.
        """
        return self.concentrated(self.unpack(theta))[0]


@dataclass(frozen=True, kw_only=True, slots=True)
class _MidasProfileObjective(_Objective[npt.NDArray[np.float64]]):
    r"""Concentrated Gaussian likelihood of a MIDAS vector autoregression.

    Only the lag-polynomial parameters are searched: conditional on them, each
    high-frequency history collapses to one regressor column per series, the
    model is linear, and every coefficient comes from a single least-squares
    solve with the innovation covariance concentrated out at its maximum. The
    surface is smooth but can be multi-modal in the decay parameter, which is
    why the algorithm is derivative-free and the search is multi-start.

    With :math:`X(\theta)` the design at the polynomial parameters and
    :math:`\hat\Sigma(\theta)` the residual covariance of the least-squares
    fit on it, the criterion is

    .. math::

       Q(\theta) = \frac{n}{2} \Bigl( k \log 2\pi
       + \log \det \hat\Sigma(\theta) + k \Bigr).

    Attributes:
        target: ``(nobs, k)`` low-frequency block being explained.
        base_design: ``(nobs, d + k p)`` deterministic and endogenous-lag
            columns, fixed across the search.
        windows: ``(nobs, lags, m)`` high-frequency history behind each
            low-frequency row, most recent sub-period first.
        seeds: Starting points, two polynomial parameters per series.

    See Also:
        * :meth:`~cultivars.multivariate.reduced_form.mixed_frequency.MIDASVAR.fit`
          -- builds an instance and searches it.
        * :func:`~cultivars_engine._core._polynomials._midas_weights` -- the lag
          polynomial.

    Example:
        At the origin the lag polynomial is flat, so each high-frequency
        history is compressed to its mean:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _MidasProfileObjective
        >>> rng = np.random.default_rng(0)
        >>> windows = rng.standard_normal((50, 3, 1))
        >>> target = 0.5 + windows.mean(axis=1) + 0.1 * rng.standard_normal((50, 1))
        >>> surface = _MidasProfileObjective(
        ...     target=target,
        ...     base_design=np.ones((50, 1)),
        ...     windows=windows,
        ...     seeds=(np.zeros(2),),
        ... )
        >>> surface.unpack(np.zeros(2)).tolist()
        [[0.0, 0.0]]
        >>> bool(np.allclose(surface.compressed(np.zeros(2)), windows.mean(axis=1)))
        True
        >>> surface.design(np.zeros(2)).shape
        (50, 2)
        >>> surface(np.array([np.nan, 0.0]))
        10000000000.0
    """

    method: ClassVar[OptimizerMethod] = "Nelder-Mead"
    """Nelder-Mead, a derivative-free search over the profiled weight parameters."""
    options: ClassVar[OptimizerOptions | None] = {
        "xatol": 1e-6,
        "fatol": 1e-9,
        "maxiter": 5000,
    }
    """Simplex tolerances and iteration cap for this surface."""

    target: npt.NDArray[np.float64]
    """``(nobs, k)`` low-frequency block being explained."""
    base_design: npt.NDArray[np.float64]
    """``(nobs, d + k p)`` deterministic and endogenous-lag columns.

    Fixed across the search.
    """
    windows: npt.NDArray[np.float64]
    """``(nobs, lags, m)`` high-frequency history behind each low-frequency row.

    Most recent sub-period first.
    """
    seeds: tuple[npt.NDArray[np.float64], ...]
    """Starting points, two polynomial parameters per series."""

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the multi-start grid over the polynomial parameters."""
        return self.seeds

    def unpack(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Map the flat vector to one ``(theta_1, theta_2)`` row per series.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return np.asarray(theta, dtype=np.float64).reshape(-1, 2)

    def compressed(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """One regressor column per high-frequency series at these parameters.

        Args:
            theta: The flat vector the optimizer searches over.

        Returns:
            An ``(nobs, m)`` block of weighted sub-period sums.
        """
        lags = int(self.windows.shape[1])
        weights = np.column_stack([_midas_weights(row, lags) for row in self.unpack(theta)])
        return np.einsum("tjm,jm->tm", self.windows, weights)

    def design(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Assemble the full regressor matrix at these parameters.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The base regressors followed by the compressed high-frequency
            columns.
        """
        return np.column_stack([self.base_design, self.compressed(theta)])

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative log-likelihood with coefficients and covariance concentrated out.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)):
            return _PENALTY
        design = self.design(theta)
        nobs, k = self.target.shape
        try:
            coef: npt.NDArray[np.float64] = np.linalg.lstsq(design, self.target, rcond=None)[0]
            resid = self.target - design @ coef
            sign, logdet = np.linalg.slogdet(resid.T @ resid / nobs)
        except np.linalg.LinAlgError:
            return _PENALTY
        if sign <= 0 or not np.isfinite(logdet):
            return _PENALTY
        return 0.5 * nobs * (k * _LOG_2PI + float(logdet) + k)


@dataclass(frozen=True, kw_only=True, slots=True)
class _ShortRunObjective(_Objective[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]):
    r"""Concentrated Gaussian likelihood of an AB-model contemporaneous structure.

    :math:`A u_t = B e_t` with unit-variance shocks implies ``Sigma_u =
    A^{-1} B B' A^{-1}'``, and the reduced-form coefficients concentrate out,
    so the surface depends on the data only through the estimated innovation
    covariance and the sample size. The criterion is the exact negative
    log-likelihood, kept on the likelihood scale rather than divided through
    by the sample, so that twice the gap to the saturated model is directly
    the over-identification statistic.

    With :math:`K = B^{-1} A`, the log likelihood is

    .. math::

       \ell(A, B) = n \Bigl( -\frac{k}{2} \log 2\pi + \log |\det A|
       - \log |\det B| - \frac{1}{2} \operatorname{tr}\bigl( K^\top K\,
       \hat\Sigma_u \bigr) \Bigr),

    and the saturated value, attained by any exactly identified pattern, is
    :math:`n \bigl( -\tfrac{k}{2} \log 2\pi - \tfrac{1}{2} \log \det
    \hat\Sigma_u - \tfrac{k}{2} \bigr)`.

    Attributes:
        sigma: The ``(k, k)`` estimated innovation covariance.
        nobs: Effective sample size behind ``sigma``.
        a_base: Fixed values of :math:`A`, zeros in the free cells.
        a_free: Free cell coordinates of :math:`A`.
        b_base: Fixed values of :math:`B`, zeros in the free cells.
        b_free: Free cell coordinates of :math:`B`.

    Note:
        The likelihood is exact when ``sigma`` is the maximum-likelihood
        covariance. The public caller passes the degrees-of-freedom-adjusted
        one, so its over-identification statistic is the same formula at that
        estimate.

    See Also:
        * :meth:`~cultivars.multivariate.structural.zero_restrictions.ShortRunSVAR.identify`
          -- builds an instance and maximizes it.
        * :func:`~cultivars_engine._internals._solvers._maximize_likelihood` --
          the solver it is handed to.

    Example:
        A lower-triangular :math:`B` is exactly identified and attains the
        saturated likelihood at the Cholesky factor. A diagonal :math:`B`
        is over-identified by one restriction, and twice the gap is the
        likelihood-ratio statistic for a zero covariance:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _ShortRunObjective
        >>> from cultivars_engine._internals._solvers import _solve
        >>> sigma = np.array([[1.0, 0.5], [0.5, 2.0]])
        >>> blank = np.zeros((2, 2))
        >>> common = dict(sigma=sigma, nobs=200, a_base=np.eye(2), a_free=(), b_base=blank)
        >>> recursive = _ShortRunObjective(**common, b_free=((0, 0), (1, 0), (1, 1)))
        >>> saturated = 200 * (-np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(sigma)) - 1.0)
        >>> bool(np.isclose(-recursive(recursive.starts()[0]), saturated))
        True
        >>> diagonal = _ShortRunObjective(**common, b_free=((0, 0), (1, 1)))
        >>> (a, b), value = _solve(diagonal)
        >>> np.diag(b).round(3).tolist()
        [1.0, 1.414]
        >>> closed_form = 200 * (np.log(sigma[0, 0] * sigma[1, 1]) - np.log(np.linalg.det(sigma)))
        >>> bool(np.isclose(2 * (saturated + value), closed_form))
        True
    """

    sigma: npt.NDArray[np.float64]
    """The ``(k, k)`` estimated innovation covariance."""
    nobs: int
    """Effective sample size behind ``sigma``."""
    a_base: npt.NDArray[np.float64]
    """Fixed values of :math:`A`, zeros in the free cells."""
    a_free: tuple[tuple[int, int], ...]
    """Free cell coordinates of :math:`A`."""
    b_base: npt.NDArray[np.float64]
    """Fixed values of :math:`B`, zeros in the free cells."""
    b_free: tuple[tuple[int, int], ...]
    """Free cell coordinates of :math:`B`."""

    def build(
        self, theta: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Fill the free cells of :math:`A` and :math:`B` from the flat vector.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The contemporaneous matrices :math:`A` and :math:`B` with their free cells
            filled.
        """
        values = np.asarray(theta, dtype=np.float64)
        a = self.a_base.copy()
        for position, (i, j) in enumerate(self.a_free):
            a[i, j] = values[position]
        b = self.b_base.copy()
        offset = len(self.a_free)
        for position, (i, j) in enumerate(self.b_free):
            b[i, j] = values[offset + position]
        return a, b

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Warm starts from the Cholesky factor of the covariance.

        Returns:
            Two points. The first sets the free cells of :math:`B` to the
            matching cells of the Cholesky factor and the free cells of
            :math:`A` to zero; the second is half the first plus 0.01.

        Note:
            Raises :class:`numpy.linalg.LinAlgError` if ``sigma`` is not
            positive definite.
        """
        factor = np.linalg.cholesky(self.sigma)
        warm = np.concatenate(
            [
                np.zeros(len(self.a_free), dtype=np.float64),
                np.array([factor[i, j] for i, j in self.b_free], dtype=np.float64),
            ]
        )
        return (warm, 0.5 * warm + 0.01)

    def unpack(
        self, theta: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Map the flat vector back to the ``(A, B)`` pair.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return self.build(theta)

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Exact negative log-likelihood at these contemporaneous matrices.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)):
            return _PENALTY
        a, b = self.build(theta)
        sign_a, logdet_a = np.linalg.slogdet(a)
        sign_b, logdet_b = np.linalg.slogdet(b)
        if sign_a == 0 or sign_b == 0:
            return _PENALTY
        try:
            inner = np.linalg.solve(b, a)
        except np.linalg.LinAlgError:
            return _PENALTY
        trace = float(np.trace(inner.T @ inner @ self.sigma))
        if not np.isfinite(trace):
            return _PENALTY
        k = self.sigma.shape[0]
        llf = self.nobs * (-0.5 * k * _LOG_2PI + float(logdet_a) - float(logdet_b) - 0.5 * trace)
        return -llf


@dataclass(frozen=True, kw_only=True, slots=True)
class _MixedHorizonObjective(_Objective[npt.NDArray[np.float64]]):
    r"""Feasibility surface for zero restrictions split across two horizons.

    The candidate impact matrix is :math:`\operatorname{chol}(\Sigma)\, Q` with
    :math:`Q` a rotation, so the covariance is reproduced identically at every
    point of the search and the criterion measures only how far the declared
    cells of the impact and long-run matrices sit from their fixed values. At
    an exactly identified pattern whose rank condition holds, the minimum is
    zero and the minimizer is the identification; a strictly positive minimum
    is the rank condition failing, and the caller reports it as exactly that.

    With :math:`P` the impact factor, :math:`L` the long-run factor and
    :math:`Q(\theta)` the rotation the angles compose, the criterion is

    .. math::

       \sum_{(i, j, v) \in \text{impact}} \bigl( [P\, Q(\theta)]_{ij} - v \bigr)^2
       + \sum_{(i, j, v) \in \text{long}} \bigl( [L\, Q(\theta)]_{ij} - v \bigr)^2 .

    Attributes:
        impact_factor: ``(k, k)`` Cholesky factor of the innovation
            covariance, possibly sign-flipped in its last column when the
            caller explores the reflection component of the orthogonal group.
        long_factor: ``(k, k)`` long-run matrix times the same factor.
        impact_cells: ``(row, column, value)`` restrictions on the impact
            matrix.
        long_cells: ``(row, column, value)`` restrictions on the long-run
            matrix.

    Note:
        For a system of one variable there is no angle, and the fourth start
        still has one entry; evaluating the surface there raises
        ``DimensionError``.

    See Also:
        * :meth:`~cultivars.multivariate.structural.zero_restrictions.MixedSVAR.identify`
          -- builds an instance and searches it.
        * :func:`~cultivars_engine._core._matrices._orthogonal_from_angles` --
          the rotation.

    Example:
        One long-run zero identifies a bivariate system. The minimum is
        zero, and the rotation found puts the zero where it was declared:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _MixedHorizonObjective
        >>> from cultivars_engine._internals._solvers import _solve
        >>> impact = np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 2.0]]))
        >>> lag = np.array([[0.5, 0.1], [0.2, 0.3]])
        >>> long_run = np.linalg.inv(np.eye(2) - lag) @ impact
        >>> surface = _MixedHorizonObjective(
        ...     impact_factor=impact,
        ...     long_factor=long_run,
        ...     impact_cells=(),
        ...     long_cells=((0, 1, 0.0),),
        ... )
        >>> rotation, violation = _solve(surface)
        >>> bool(violation < 1e-10), bool(abs((long_run @ rotation)[0, 1]) < 1e-5)
        (True, True)
        >>> bool(np.allclose(rotation @ rotation.T, np.eye(2)))
        True
    """

    options: ClassVar[OptimizerOptions | None] = {
        "maxiter": 20000,
        "ftol": 1e-18,
        "gtol": 1e-14,
    }
    """Algorithm options passed through to the optimizer for this surface."""

    impact_factor: npt.NDArray[np.float64]
    """``(k, k)`` Cholesky factor of the innovation covariance.

    Possibly sign-flipped in its last column when the caller explores the
    reflection component of the orthogonal group.
    """
    long_factor: npt.NDArray[np.float64]
    """``(k, k)`` long-run matrix times the same factor."""
    impact_cells: tuple[tuple[int, int, float], ...]
    """``(row, column, value)`` restrictions on the impact matrix."""
    long_cells: tuple[tuple[int, int, float], ...]
    """``(row, column, value)`` restrictions on the long-run matrix."""

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """A small deterministic fan across the rotation group."""
        size = self.impact_factor.shape[0]
        count = size * (size - 1) // 2
        return (
            np.zeros(count, dtype=np.float64),
            np.full(count, 0.7, dtype=np.float64),
            np.full(count, -0.7, dtype=np.float64),
            np.linspace(-1.2, 1.2, count) if count > 1 else np.array([1.2]),
        )

    def unpack(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Map the angles to the rotation they compose.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return _orthogonal_from_angles(theta, self.impact_factor.shape[0])

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Sum of squared restriction violations at this rotation.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)):
            return _PENALTY
        rotation = _orthogonal_from_angles(theta, self.impact_factor.shape[0])
        impact = self.impact_factor @ rotation
        long_run = self.long_factor @ rotation
        violation = 0.0
        for i, j, value in self.impact_cells:
            violation += (impact[i, j] - value) ** 2
        for i, j, value in self.long_cells:
            violation += (long_run[i, j] - value) ** 2
        return violation


@dataclass(frozen=True, kw_only=True, slots=True)
class _CoDiagonalObjective(_Objective[npt.NDArray[np.float64]]):
    r"""Joint approximate diagonalization of regime covariances by one rotation.

    With more than two variance regimes the constant impact matrix is
    over-identified: no single rotation exactly diagonalizes every whitened
    regime covariance in sample, and the minimized off-diagonal energy is the
    data's verdict on the constant-impact assumption. The two-regime problem
    has a closed form and never reaches this surface; the caller warm-starts
    the search there, so the angles parameterize a refinement around the
    exactly-solvable pair.

    With :math:`C_r` the targets and :math:`Q(\theta)` the rotation, the
    criterion is the off-diagonal energy

    .. math::

       \sum_{r} \sum_{i \ne j} \bigl[ Q(\theta)^\top C_r\, Q(\theta) \bigr]_{ij}^2 .

    Attributes:
        targets: The whitened regime covariances to diagonalize jointly, each
            ``(k, k)`` symmetric.

    See Also:
        * :meth:`~cultivars.multivariate.structural.heteroskedasticity.HeteroskedasticSVAR.identify`
          -- builds an instance for three or more variance regimes.
        * :meth:`~cultivars.multivariate.structural.non_gaussian.NonGaussianSVAR.identify`
          -- builds one over cumulant slices.
        * :func:`~cultivars_engine._core._matrices._orthogonal_from_angles` --
          the rotation.

    Example:
        Three symmetric matrices with common eigenvectors. The energy at
        the identity is the sum of their squared off-diagonal cells, and it
        vanishes at the common rotation:

        >>> import numpy as np
        >>> from cultivars_engine._core._matrices import _orthogonal_from_angles
        >>> from cultivars_engine._internals._objectives import _CoDiagonalObjective
        >>> angles = np.array([0.4, -0.2, 0.7])
        >>> common = _orthogonal_from_angles(angles, 3)
        >>> spectra = ([1.0, 2.0, 3.0], [3.0, 1.0, 0.5], [0.2, 5.0, 1.0])
        >>> targets = tuple(common @ np.diag(values) @ common.T for values in spectra)
        >>> surface = _CoDiagonalObjective(targets=targets)
        >>> by_hand = sum((t**2).sum() - (np.diag(t) ** 2).sum() for t in targets)
        >>> bool(np.isclose(surface(np.zeros(3)), by_hand))
        True
        >>> bool(surface(angles) < 1e-20)
        True
    """

    options: ClassVar[OptimizerOptions | None] = {
        "maxiter": 20000,
        "ftol": 1e-18,
        "gtol": 1e-14,
    }
    """Algorithm options passed through to the optimizer for this surface."""

    targets: tuple[npt.NDArray[np.float64], ...]
    """The whitened regime covariances to diagonalize jointly.

    Each ``(k, k)`` and symmetric.
    """

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Start at the warm point the caller built into the targets."""
        size = self.targets[0].shape[0]
        count = size * (size - 1) // 2
        return (
            np.zeros(count, dtype=np.float64),
            np.full(count, 0.3, dtype=np.float64),
            np.full(count, -0.3, dtype=np.float64),
        )

    def unpack(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Map the angles to the rotation they compose.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return _orthogonal_from_angles(theta, self.targets[0].shape[0])

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Total squared off-diagonal energy across regimes at this rotation.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)):
            return _PENALTY
        rotation = _orthogonal_from_angles(theta, self.targets[0].shape[0])
        energy = 0.0
        for target in self.targets:
            transformed = rotation.T @ target @ rotation
            energy += float(np.sum(transformed**2) - np.sum(np.diagonal(transformed) ** 2))
        return energy


@dataclass(frozen=True, kw_only=True, slots=True)
class _StructuralObjective(_Objective[_StructuralParameters]):
    """Exact Gaussian likelihood of a structural time-series model.

    The flat vector holds log variances, a logit-damped cycle amplitude,
    and a bounded cycle frequency; every draw maps to an admissible
    system, so the surface is smooth and unconstrained. The likelihood is
    the Kalman filter's, exact under the approximate-diffuse
    initialization the builder documents.

    Attributes:
        endog: The observed series.
        trend: ``"level"``, ``"lltrend"``, or ``"smooth"``.
        cycle: Whether the damped stochastic cycle is present.
        seasonal: Trigonometric seasonal period, or ``None``.

    Note:
        The start values are scaled to the variance of the first difference
        of the data, but the initial state law is not: the level starts at a
        fixed variance, so the likelihood depends on the units and the level
        of the series.

    See Also:
        * :meth:`._UnobservedComponentsModel._fit_structural` -- builds an
          instance and searches it.
        * :class:`~cultivars_engine._internals._parameters._StructuralParameters`
          -- what ``unpack`` returns.
        * :func:`~cultivars_engine._internals._systems._structural_matrices` --
          the system at a parameter record.

    Example:
        A local-level model has two log variances, started from the variance
        of the first difference:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _StructuralObjective
        >>> y = np.cumsum(np.random.default_rng(0).standard_normal(40))
        >>> surface = _StructuralObjective(endog=y, trend="level", cycle=False, seasonal=None)
        >>> (start,) = surface.starts()
        >>> params = surface.unpack(start)
        >>> scale = float(np.var(np.diff(y)))
        >>> bool(np.isclose(params.sigma2_irregular, 0.5 * scale))
        True
        >>> bool(np.isclose(params.sigma2_level, 0.1 * scale)), params.sigma2_slope
        (True, None)
        >>> bool(surface(start) < 1e10), surface(np.array([61.0, 0.0]))
        (True, 10000000000.0)
        >>> len(_StructuralObjective(endog=y, trend="level", cycle=True, seasonal=None).starts())
        2
    """

    endog: npt.NDArray[np.float64]
    """The observed series."""
    trend: str
    """``"level"``, ``"lltrend"``, or ``"smooth"``."""
    cycle: bool
    """Whether the damped stochastic cycle is present."""
    seasonal: int | None
    """Trigonometric seasonal period, or ``None``."""

    def _scale(self) -> float:
        """A positive variance scale read off the data.

        Returns:
            The variance of the first difference of the series, floored at
            ``1e-8``.
        """
        step = np.diff(self.endog) if self.endog.shape[0] > 1 else self.endog
        return max(float(np.var(step)), 1e-8)

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Data-scaled variance starts; two cycle configurations.

        Returns:
            One point without a cycle, two with one. The irregular, level,
            slope and seasonal variances start at 0.5, 0.1, 0.01 and 0.01 of
            the scale; the two cycle starts differ in damping, frequency and
            variance.
        """
        scale = np.log(self._scale())
        head = [scale + np.log(0.5)]
        if self.trend in ("level", "lltrend"):
            head.append(scale + np.log(0.1))
        if self.trend in ("lltrend", "smooth"):
            head.append(scale + np.log(0.01))
        tail = [scale + np.log(0.01)] if self.seasonal is not None else []
        if not self.cycle:
            return (np.asarray([*head, *tail], dtype=np.float64),)
        first = [*head, 2.2, -1.2, scale + np.log(0.1), *tail]
        second = [*head, 0.85, 0.0, scale + np.log(0.3), *tail]
        return (
            np.asarray(first, dtype=np.float64),
            np.asarray(second, dtype=np.float64),
        )

    def unpack(self, theta: npt.NDArray[np.float64]) -> _StructuralParameters:
        """Map the flat vector to the structural parameter record.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        at = 0
        sigma2_irregular = float(np.exp(theta[at]))
        at += 1
        sigma2_level = None
        if self.trend in ("level", "lltrend"):
            sigma2_level = float(np.exp(theta[at]))
            at += 1
        sigma2_slope = None
        if self.trend in ("lltrend", "smooth"):
            sigma2_slope = float(np.exp(theta[at]))
            at += 1
        cycle_rho = cycle_freq = sigma2_cycle = None
        if self.cycle:
            cycle_rho = float(_sigmoid(theta[at]))
            cycle_freq = float(0.05 + (np.pi - 0.1) * _sigmoid(theta[at + 1]))
            sigma2_cycle = float(np.exp(theta[at + 2]))
            at += 3
        sigma2_seasonal = None
        if self.seasonal is not None:
            sigma2_seasonal = float(np.exp(theta[at]))
        return _StructuralParameters(
            sigma2_irregular=sigma2_irregular,
            sigma2_level=sigma2_level,
            sigma2_slope=sigma2_slope,
            cycle_rho=cycle_rho,
            cycle_freq=cycle_freq,
            sigma2_cycle=sigma2_cycle,
            sigma2_seasonal=sigma2_seasonal,
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative log-likelihood at this draw.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        params = self.unpack(theta)
        try:
            model, _ = _LinearGaussianStateSpace._from_structural_system(
                params, trend=self.trend, cycle=self.cycle, seasonal=self.seasonal
            )
            value = model.loglikelihood(self.endog)
        except NumericalError:
            return _PENALTY
        return -value if np.isfinite(value) else _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _NelsonSiegelObjective(_Objective[_NelsonSiegelParameters]):
    """Exact Gaussian likelihood of the dynamic Nelson-Siegel state space.

    The flat vector holds the log decay (unless fixed), raw factor means,
    tanh-bounded diagonal persistences, a log-diagonal lower Cholesky of
    the factor innovation covariance, and per-maturity log measurement
    variances. The warm start is Diebold-Li's two-step estimator: fix the
    decay where the curvature loading peaks at the median maturity,
    regress each period's curve on the loadings, and read the factor
    dynamics off the fitted factor series.

    Attributes:
        panel: The ``(nobs, p)`` yield panel; ``numpy.nan`` entries are
            missing and skipped element-wise by the filter.
        maturities: Strictly positive maturities, shape ``(p,)``.
        fixed_decay: A decay to hold fixed, or ``None`` to estimate it.

    See Also:
        * :meth:`~cultivars.multivariate.reduced_form.term_structure.DynamicNelsonSiegel.fit`
          -- builds an instance and searches it.
        * :meth:`._DecayNelsonSiegelModel._fit_decay` -- builds one for the warm
          start of the time-varying decay.
        * :class:`~cultivars_engine._internals._parameters._NelsonSiegelParameters`
          -- what ``unpack`` returns.

    Example:
        Six maturities give nineteen coordinates, one fewer when the decay
        is fixed, and the decay starts where the curvature loading peaks at
        the median maturity:

        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _NelsonSiegelObjective
        >>> maturities = np.array([3.0, 6.0, 12.0, 24.0, 60.0, 120.0])
        >>> panel = 5.0 + 0.1 * np.random.default_rng(0).standard_normal((40, 6))
        >>> surface = _NelsonSiegelObjective(panel=panel, maturities=maturities, fixed_decay=None)
        >>> (start,) = surface.starts()
        >>> params = surface.unpack(start)
        >>> start.shape, bool(np.isclose(params.decay, 1.79 / np.median(maturities)))
        ((19,), True)
        >>> fixed = _NelsonSiegelObjective(panel=panel, maturities=maturities, fixed_decay=0.06)
        >>> fixed.starts()[0].shape, fixed.unpack(fixed.starts()[0]).decay
        ((18,), 0.06)
        >>> bool(surface(start) < 1e10)
        True
    """

    panel: npt.NDArray[np.float64]
    """The ``(nobs, p)`` yield panel.

    ``numpy.nan`` entries are missing and skipped element-wise by the filter.
    """
    maturities: npt.NDArray[np.float64]
    """Strictly positive maturities, shape ``(p,)``."""
    fixed_decay: float | None
    """A decay to hold fixed, or ``None`` to estimate it."""

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """The Diebold-Li two-step warm start.

        Returns:
            One point. The factors are the cross-section regressions of each
            curve on the loadings, with missing cells filled by the column
            mean for this step only; their sample means, first-order
            autocorrelations (clipped at 0.97 in absolute value) and
            innovation covariance fill the dynamics, and the residual
            variances the measurement block.
        """
        decay = (
            self.fixed_decay
            if self.fixed_decay is not None
            else 1.79 / float(np.median(self.maturities))
        )
        loadings = _nelson_siegel_loadings(self.maturities, decay)
        filled = np.where(
            np.isfinite(self.panel),
            self.panel,
            np.nanmean(self.panel, axis=0, keepdims=True),
        )
        factors = np.linalg.lstsq(loadings, filled.T, rcond=None)[0].T
        residual = filled - factors @ loadings.T
        obs_var = np.maximum(np.var(residual, axis=0), 1e-8)
        mu = factors.mean(axis=0)
        centered = factors - mu[None, :]
        ar = np.empty(3)
        for j in range(3):
            denominator = float(centered[:-1, j] @ centered[:-1, j])
            ar[j] = (
                float(centered[1:, j] @ centered[:-1, j]) / denominator
                if denominator > 0.0
                else 0.5
            )
        ar = np.clip(ar, -0.97, 0.97)
        innovations = centered[1:] - centered[:-1] * ar[None, :]
        cov = innovations.T @ innovations / max(innovations.shape[0], 1)
        cov += np.eye(3) * max(float(np.trace(cov)) * 1e-4, 1e-10)
        chol = np.linalg.cholesky(cov)
        pieces = [] if self.fixed_decay is not None else [np.log(decay)]
        pieces += list(mu)
        pieces += list(np.arctanh(ar))
        pieces += list(np.log(np.diag(chol)))
        pieces += [chol[1, 0], chol[2, 0], chol[2, 1]]
        pieces += list(np.log(obs_var))
        return (np.asarray(pieces, dtype=np.float64),)

    def unpack(self, theta: npt.NDArray[np.float64]) -> _NelsonSiegelParameters:
        """Map the flat vector to the Nelson-Siegel parameter record.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        at = 0
        if self.fixed_decay is not None:
            decay = float(self.fixed_decay)
        else:
            decay = float(np.exp(theta[at]))
            at += 1
        mu = np.asarray(theta[at : at + 3], dtype=np.float64)
        ar = np.tanh(np.asarray(theta[at + 3 : at + 6], dtype=np.float64))
        at += 6
        chol = np.zeros((3, 3))
        chol[0, 0], chol[1, 1], chol[2, 2] = np.exp(theta[at : at + 3])
        chol[1, 0], chol[2, 0], chol[2, 1] = theta[at + 3 : at + 6]
        at += 6
        obs_var = np.exp(np.asarray(theta[at:], dtype=np.float64))
        return _NelsonSiegelParameters(decay=decay, mu=mu, ar=ar, state_chol=chol, obs_var=obs_var)

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative log-likelihood at this draw.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        params = self.unpack(theta)
        try:
            model = _LinearGaussianStateSpace._from_nelson_siegel_system(params, self.maturities)
            value = model.loglikelihood(self.panel)
        except NumericalError:
            return _PENALTY
        return -value if np.isfinite(value) else _PENALTY


class _NonlinearLikelihoodObjective[P](_Objective[P]):
    """A Gaussian-approximation likelihood surface over the nonlinear substrate.

    Subclasses supply the map from a parameter record to a
    :class:`~cultivars_engine._internals._substrates._NonlinearStateSpace` and
    the criterion runs the named filter -- extended or unscented -- and negates
    its log-likelihood. Both filters produce a *deterministic* surface, so the
    L-BFGS-B default of the base class applies unchanged; what they produce is
    not the exact likelihood, and every result built on this surface says so. A
    system carrying non-Gaussian hooks is refused by both filters, and the
    criterion turns that refusal into the penalty.

    Attributes:
        filter_name: ``"extended"`` or ``"unscented"``.

    Note:
        A ``filter_name`` other than the two also yields the penalty at every
        draw, with no error: the refusal is caught with the numerical failures.
        The model that builds the one concrete surface validates the name
        first.

    See Also:
        * :class:`~cultivars_engine._internals._objectives._DecayNelsonSiegelObjective`
          -- the one concrete member.
        * :meth:`._NonlinearStateSpace.extended_filter` -- the first filter.
        * :meth:`._NonlinearStateSpace.unscented_filter` -- the second.
    """

    __slots__ = ()

    filter_name: str
    """``"extended"`` or ``"unscented"``."""

    @abstractmethod
    def state_space(self, parameters: P) -> _NonlinearStateSpace:
        """The nonlinear system at a parameter record.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The state-space model at those parameters.
        """

    @abstractmethod
    def data(self) -> npt.NDArray[np.float64]:
        """The observations the surface is evaluated on."""

    def _loglikelihood(self, model: _NonlinearStateSpace) -> float:
        """Run the chosen filter and return its log-likelihood.

        Args:
            model: The nonlinear system at one draw.

        Returns:
            The log likelihood reported by the filter this objective was
            configured with.
        """
        if self.filter_name == "extended":
            return float(model.extended_filter(self.data()).loglikelihood)
        if self.filter_name == "unscented":
            return float(model.unscented_filter(self.data()).loglikelihood)
        raise SpecificationError(
            f"filter must be 'extended' or 'unscented'; got {self.filter_name!r}."
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative approximate log-likelihood at this draw.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        try:
            value = self._loglikelihood(self.state_space(self.unpack(theta)))
        except (NumericalError, SpecificationError, np.linalg.LinAlgError, FloatingPointError):
            return _PENALTY
        return -value if np.isfinite(value) else _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _ParticleLikelihoodObjective(_Objective[npt.NDArray[np.float64]]):
    """A particle-likelihood surface under common random numbers.

    The particle filter's likelihood estimate is stochastic; fixing the
    generator seed across evaluations (common random numbers) makes the
    surface a deterministic function of the parameters, but a
    discontinuous one wherever resampling decisions flip, so the
    optimizer is the derivative-free Nelder-Mead simplex rather than a
    quasi-Newton method. The maximizer is a *simulated* maximum-likelihood
    estimator whose error shrinks with the particle count; the
    research-grade alternative on the same likelihood estimate is the
    particle chain in :mod:`cultivars_engine._internals._chains`, and the
    docstrings of every public model that offers this path point there.

    Attributes:
        data: The observations.
        build: Map from the unconstrained vector to the system. May raise
            :class:`~cultivars_engine.exceptions.SpecificationError` or
            :class:`~cultivars_engine.exceptions.NumericalError`, which the criterion
            reports as the penalty.
        theta0: The single warm start, in the unconstrained space.
        n_particles: Particles per evaluation.
        filter_method: Particle filter flavor.
        seed: The common seed.

    See Also:
        * :meth:`._StochasticVolatilityModel._fit_particle` -- builds an
          instance.
        * :meth:`._PerturbationModel._fit_point` -- builds one for a
          perturbation model under the particle filter.
        * :meth:`._NonlinearStateSpace.particle_filter` -- the likelihood
          estimate.
        * :class:`~cultivars_engine._internals._chains._ParticleMarginalChain`
          -- the sampler on the same estimate.

    Example:
        The generator is rebuilt from the seed at every evaluation, so the
        surface is a function: the same point gives the same value, and a
        different seed gives a different surface.

        >>> import dataclasses
        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _ParticleLikelihoodObjective
        >>> from cultivars_engine._internals._substrates import _NonlinearStateSpace
        >>> def build(theta):
        ...     phi = float(np.tanh(theta[0]))
        ...     return _NonlinearStateSpace(
        ...         lambda states: phi * states,
        ...         lambda states: states,
        ...         state_cov=[[1.0]],
        ...         obs_cov=[[0.5]],
        ...         initial_state=[0.0],
        ...         initial_state_cov=[[1.0]],
        ...     )
        >>> data = np.random.default_rng(1).standard_normal(30)
        >>> surface = _ParticleLikelihoodObjective(
        ...     data=data,
        ...     build=build,
        ...     theta0=np.zeros(1),
        ...     n_particles=200,
        ...     filter_method="bootstrap",
        ...     seed=0,
        ... )
        >>> point = np.array([0.3])
        >>> surface(point) == surface(point)
        True
        >>> dataclasses.replace(surface, seed=1)(point) == surface(point)
        False
        >>> surface.method, surface(np.array([70.0]))
        ('Nelder-Mead', 10000000000.0)
    """

    method: ClassVar[OptimizerMethod] = "Nelder-Mead"
    """Nelder-Mead simplex search.

    It needs no derivative of the particle likelihood estimate.
    """
    options: ClassVar[OptimizerOptions | None] = {"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-3}
    """Simplex tolerances and iteration cap for this surface."""

    data: npt.NDArray[np.float64]
    """The observations."""
    build: Callable[[npt.NDArray[np.float64]], _NonlinearStateSpace]
    """Map from the unconstrained vector to the system.

    May raise :class:`~cultivars_engine.exceptions.SpecificationError` or
    :class:`~cultivars_engine.exceptions.NumericalError`, which the criterion reports
    as the penalty.
    """
    theta0: npt.NDArray[np.float64]
    """The single warm start, in the unconstrained space."""
    n_particles: int
    """Particles per evaluation."""
    filter_method: str
    """Particle filter flavor."""
    seed: int
    """The common seed."""

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """The supplied warm start."""
        return (np.asarray(self.theta0, dtype=np.float64),)

    def unpack(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The unconstrained vector itself; the caller owns the mapping.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return np.asarray(theta, dtype=np.float64)

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative particle log-likelihood at this draw, common random numbers.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        try:
            model = self.build(np.asarray(theta, dtype=np.float64))
            value = model.particle_filter(
                self.data,
                n_particles=self.n_particles,
                method=self.filter_method,
                seed=np.random.default_rng(self.seed),
            ).loglikelihood
        except (NumericalError, SpecificationError, np.linalg.LinAlgError, FloatingPointError):
            return _PENALTY
        return -float(value) if np.isfinite(value) else _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _QuasiVolatilityObjective(_Objective[_StochasticVolatilityParameters]):
    r"""Harvey-Ruiz-Shephard quasi-likelihood of the stochastic-volatility model.

    The flat vector holds the log-variance mean, an ``arctanh`` persistence,
    and a log innovation variance; the observation mean, when estimated,
    is concentrated out as the sample mean, which is the QML estimator of
    a constant under the linearization. The criterion is the exact
    Gaussian likelihood of the *linearized* model in :math:`\log (y - c)^2`,
    hence a quasi-likelihood for the true model.

    Attributes:
        endog: The observed series.
        mean: The observation mean ``c`` used to demean, already resolved
            (the sample mean or zero).

    Note:
        Under ``heavy_tailed`` the degrees of freedom are
        ``2 + exp(theta[3])``, admissible between 2.05 and 500. On Gaussian
        data the search runs to the upper bound and reports it as the
        estimate.

    See Also:
        * :meth:`._StochasticVolatilityModel._quasi_start` -- builds an
          instance.
        * :class:`~cultivars_engine._internals._parameters._StochasticVolatilityParameters`
          -- what ``unpack`` returns.
        * :func:`~cultivars_engine._internals._emitters._quasi_volatility_state_space`
          -- the linearized system the likelihood is evaluated on.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._objectives import _QuasiVolatilityObjective
        >>> returns = np.random.default_rng(0).standard_normal(300)
        >>> surface = _QuasiVolatilityObjective(endog=returns, mean=0.0)
        >>> first, second = surface.starts()
        >>> params = surface.unpack(second)
        >>> round(params.phi, 4), params.nu
        (0.9, None)
        >>> bool(surface(first) < 1e10), surface(np.array([0.0, 20.0, 0.0]))
        (True, 10000000000.0)
    """

    endog: npt.NDArray[np.float64]
    """The observed series."""
    mean: float
    """The observation mean ``c`` used to demean.

    Already resolved: the sample mean or zero.
    """
    heavy_tailed: bool = False
    """Whether the observation noise is Student-t.

    If so the degrees of freedom join the parameter vector.
    """

    def _log_squared(self) -> npt.NDArray[np.float64]:
        r"""The linearized observation, the log of the squared demeaned series.

        Returns:
            :math:`\log\bigl((y - c)^2 + 10^{-6}\bigr)`, shape ``(nobs,)``. The
            offset keeps an exact zero finite.
        """
        return np.log((self.endog - self.mean) ** 2 + 1e-6)

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Moment-based warm starts: two persistence configurations."""
        star = self._log_squared()
        level = float(np.mean(star)) - _LOG_CHI2_MEAN
        centered = star - np.mean(star)
        denominator = float(centered[:-1] @ centered[:-1])
        rho1 = float(centered[1:] @ centered[:-1]) / denominator if denominator > 0.0 else 0.5
        # var(star) = sigma2 / (1 - phi**2) + pi**2/2; pin phi from the lag-1 autocorrelation
        excess = max(float(np.var(star)) - _LOG_CHI2_VAR, 0.05)
        phi_a = float(np.clip(rho1 * float(np.var(star)) / excess, 0.5, 0.98))
        phi_b = 0.9
        sigma2_a = max(excess * (1.0 - phi_a**2), 1e-3)
        sigma2_b = max(excess * (1.0 - phi_b**2), 1e-3)
        tail = [np.log(8.0)] if self.heavy_tailed else []
        return (
            np.array([level, np.arctanh(phi_a), np.log(sigma2_a), *tail]),
            np.array([level, np.arctanh(phi_b), np.log(sigma2_b), *tail]),
        )

    def unpack(self, theta: npt.NDArray[np.float64]) -> _StochasticVolatilityParameters:
        """Map the flat vector to the parameter record.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return _StochasticVolatilityParameters(
            mu=float(theta[0]),
            phi=float(np.tanh(theta[1])),
            sigma2=float(np.exp(theta[2])),
            mean=self.mean,
            nu=2.0 + float(np.exp(theta[3])) if self.heavy_tailed else None,
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative quasi-log-likelihood at this draw.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        params = self.unpack(theta)
        if abs(params.phi) > 0.9999:
            return _PENALTY
        if params.nu is not None and not 2.05 < params.nu < 500.0:
            return _PENALTY
        try:
            value = _quasi_volatility_state_space(params).loglikelihood(self._log_squared())
        except NumericalError:
            return _PENALTY
        return -value if np.isfinite(value) else _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _DecayNelsonSiegelObjective(_NonlinearLikelihoodObjective[_DecayNelsonSiegelParameters]):
    """Approximate likelihood of the Nelson-Siegel model with a time-varying decay.

    The flat vector holds the constant-decay model's parameters (raw
    factor means, ``tanh`` persistences, a log-diagonal lower Cholesky,
    per-maturity log measurement variances) plus the log-decay mean, a
    ``tanh`` decay persistence, and a log decay innovation standard
    deviation. The warm start is the constant-decay maximum-likelihood
    fit, handed in by the model, with the decay dynamics started at a
    persistent, quiet AR(1).

    Attributes:
        panel: The ``(nobs, p)`` yield panel; a row with any missing entry
            is treated as wholly missing by the nonlinear substrate.
        maturities: Strictly positive maturities, shape ``(p,)``.
        warm: The constant-decay parameter record used as the warm start.
        filter_name: ``"extended"`` or ``"unscented"``.

    See Also:
        * :meth:`._DecayNelsonSiegelModel._fit_decay` -- builds an instance and
          searches it.
        * :class:`~cultivars_engine._internals._parameters._DecayNelsonSiegelParameters`
          -- what ``unpack`` returns.
        * :func:`~cultivars_engine._internals._emitters._decay_nelson_siegel_state_space`
          -- the nonlinear system at a parameter record.
    """

    panel: npt.NDArray[np.float64]
    """The ``(nobs, p)`` yield panel.

    A row with any missing entry is treated as wholly missing by the
    nonlinear substrate.
    """
    maturities: npt.NDArray[np.float64]
    """Strictly positive maturities, shape ``(p,)``."""
    warm: _NelsonSiegelParameters
    """The constant-decay parameter record used as the warm start."""
    filter_name: str
    """``"extended"`` or ``"unscented"``."""

    def data(self) -> npt.NDArray[np.float64]:
        """The panel."""
        return self.panel

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """The constant-decay fit, with quiet decay dynamics."""
        chol = self.warm.state_chol
        pieces = list(self.warm.mu)
        pieces += list(np.arctanh(np.clip(self.warm.ar, -0.99, 0.99)))
        pieces += list(np.log(np.maximum(np.diag(chol), 1e-8)))
        pieces += [chol[1, 0], chol[2, 0], chol[2, 1]]
        pieces += list(np.log(np.maximum(self.warm.obs_var, 1e-10)))
        pieces += [np.log(self.warm.decay), np.arctanh(0.9), np.log(0.05)]
        return (np.asarray(pieces, dtype=np.float64),)

    def unpack(self, theta: npt.NDArray[np.float64]) -> _DecayNelsonSiegelParameters:
        """Map the flat vector to the parameter record.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        p = self.maturities.shape[0]
        mu = np.asarray(theta[0:3], dtype=np.float64)
        ar = np.tanh(np.asarray(theta[3:6], dtype=np.float64))
        chol = np.zeros((3, 3))
        chol[0, 0], chol[1, 1], chol[2, 2] = np.exp(theta[6:9])
        chol[1, 0], chol[2, 0], chol[2, 1] = theta[9:12]
        obs_var = np.exp(np.asarray(theta[12 : 12 + p], dtype=np.float64))
        at = 12 + p
        return _DecayNelsonSiegelParameters(
            mu=mu,
            ar=ar,
            state_chol=chol,
            obs_var=obs_var,
            log_decay_mean=float(theta[at]),
            decay_ar=float(np.tanh(theta[at + 1])),
            decay_sd=float(np.exp(theta[at + 2])),
        )

    def state_space(self, parameters: _DecayNelsonSiegelParameters) -> _NonlinearStateSpace:
        """The nonlinear system at a parameter record.

        Args:
            parameters: The parameter record of a draw.

        Returns:
            The state-space model at those parameters.
        """
        return _decay_nelson_siegel_state_space(parameters, self.maturities)


@dataclass(frozen=True, kw_only=True, slots=True)
class _PerturbationObjective(_Objective[npt.NDArray[np.float64]]):
    """Deterministic-filter likelihood surface of a perturbation model.

    Differs from the other surfaces in what it closes over: its criterion
    is the perturbation model's own ``_loglikelihood``, so the context is a
    model and its specification, not a parameter record, and ``unpack``
    returns the unconstrained vector unchanged.

    Attributes:
        engine: The perturbation engine.
        theta0: The warm start, unconstrained.
        filter_name: ``"kalman"``, ``"extended"``, or ``"unscented"``.

    See Also:
        * :meth:`._PerturbationModel._fit_point` -- builds an instance for the
          three deterministic filters.
        * :class:`~cultivars_engine._internals._objectives._ParticleLikelihoodObjective`
          -- the surface used under the particle filter.
    """

    engine: _PerturbationModel[object]
    """The perturbation engine."""
    theta0: npt.NDArray[np.float64]
    """The warm start, unconstrained."""
    filter_name: str
    """``"kalman"``, ``"extended"``, or ``"unscented"``."""

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """The supplied warm start."""
        return (np.asarray(self.theta0, dtype=np.float64),)

    def unpack(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The unconstrained vector; the engine owns the mapping.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return np.asarray(theta, dtype=np.float64)

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """Negative log-likelihood at this draw.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        try:
            value = self.engine._loglikelihood(
                self.engine._to_constrained(np.asarray(theta, dtype=np.float64)),
                filter_name=self.filter_name,
                n_particles=0,
                seed=None,
            )
        except (
            NumericalError,
            SpecificationError,
            DimensionError,
            np.linalg.LinAlgError,
            FloatingPointError,
        ):
            return _PENALTY
        return -value if np.isfinite(value) else _PENALTY


@dataclass(frozen=True, kw_only=True, slots=True)
class _WhittleVolatilityObjective(_Objective[_LongMemoryVolatilityParameters]):
    r"""Whittle quasi-likelihood of the long-memory stochastic-volatility model.

    Squaring and taking logs gives ``x_t = log((y_t - c)**2) = mu + E[log
    eps**2] + v_t + xi_t`` with :math:`v_t` ARFIMA(1, d, 0) and
    :math:`\xi_t` white noise of variance :math:`\pi^2 / 2`, so the spectrum
    of :math:`x` is the fractional spectrum plus a flat floor
    :math:`\pi / 4`. The Whittle criterion
    :math:`\sum_j \bigl[ \log f(\lambda_j) + I(\lambda_j) / f(\lambda_j) \bigr]`
    over the positive Fourier frequencies is the frequency-domain
    quasi-likelihood (Breidt, Crato, and de Lima 1998): consistent and
    asymptotically normal for ``(d, sigma2, phi)`` under Gaussian ``eta``,
    and indifferent to the level, which the zero frequency alone carries and
    which is therefore read off the sample mean of :math:`x`.

    The flat vector holds ``arctanh(2d)`` so that ``d`` lives on
    ``(-0.5, 0.5)``, the log innovation variance and, under a short-memory
    factor, :math:`\operatorname{arctanh} \phi`.

    Attributes:
        endog: The observed series.
        mean: The observation mean ``c`` used to demean, already resolved.
        short_memory: Whether the log variance carries the AR(1) factor.

    See Also:
        * :meth:`._LongMemoryVolatilityModel._fit_whittle` -- builds an instance
          and searches it.
        * :class:`~cultivars_engine._internals._parameters._LongMemoryVolatilityParameters`
          -- what ``unpack`` returns.
        * :func:`~cultivars_engine._core._spectra._fractional_spectrum` -- the
          signal part of the spectrum.

    References:
        Breidt, F. J., Crato, N., & de Lima, P. (1998). The detection and
        estimation of long memory in stochastic volatility. *Journal of
        Econometrics*, 83(1-2), 325-348.

    Example:
        The memory parameter is confined to the stationary and invertible
        range, and the level is read off the mean of the linearized series:

        >>> import numpy as np
        >>> from cultivars_engine._core._defaults import _LOG_CHI2_MEAN
        >>> from cultivars_engine._internals._objectives import _WhittleVolatilityObjective
        >>> returns = np.random.default_rng(0).standard_normal(256)
        >>> surface = _WhittleVolatilityObjective(endog=returns, mean=0.0)
        >>> params = surface.unpack(np.array([0.5, 0.0]))
        >>> round(params.d, 4), params.sigma2, params.phi
        (0.2311, 1.0, 0.0)
        >>> linearized = np.log(returns**2 + 1e-6)
        >>> bool(np.isclose(params.mu, linearized.mean() - _LOG_CHI2_MEAN))
        True
        >>> bool(surface(surface.starts()[0]) < 1e10), surface(np.array([10.0, 0.0]))
        (True, 10000000000.0)
    """

    method: ClassVar[OptimizerMethod] = "Nelder-Mead"
    """Nelder-Mead, a derivative-free search over the Whittle criterion."""
    options: ClassVar[OptimizerOptions | None] = {"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8}
    """Simplex tolerances and iteration cap for this surface."""

    endog: npt.NDArray[np.float64]
    """The observed series."""
    mean: float
    """The observation mean ``c`` used to demean, already resolved."""
    short_memory: bool = False
    """Whether the log variance carries the AR(1) factor."""

    def _log_squared(self) -> npt.NDArray[np.float64]:
        r"""The linearized observation, the log of the squared demeaned series.

        Returns:
            :math:`\log\bigl((y - c)^2 + 10^{-6}\bigr)`, shape ``(nobs,)``. The
            offset keeps an exact zero finite.
        """
        return np.log((self.endog - self.mean) ** 2 + 1e-6)

    def _level(self) -> float:
        r"""The log-variance level the zero frequency carries.

        Returns:
            The sample mean of the linearized series less
            :math:`\mathbb{E}[\log \varepsilon^2]` for a standard normal, about -1.27.
        """
        return float(np.mean(self._log_squared())) - _LOG_CHI2_MEAN

    def starts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Local-Whittle ``d``, moment-based innovation variance, zero ``phi``.

        The fractional noise has variance ``sigma2 Gamma(1 - 2d) /
        Gamma(1 - d)**2``, so the excess of ``var(x)`` over the log
        chi-squared floor pins a starting ``sigma2`` once ``d`` is known.
        """
        star = self._log_squared()
        d0, _ = _local_whittle_d(star)
        d0 = float(np.clip(d0, 0.05, 0.45))
        excess = max(float(np.var(star)) - _LOG_CHI2_VAR, 0.05)
        scale = float(gamma_fn(np.float64(1.0 - 2.0 * d0)) / gamma_fn(np.float64(1.0 - d0)) ** 2)
        sigma2_0 = max(excess / scale, 1e-3)
        head = [float(np.arctanh(2.0 * d0)), float(np.log(sigma2_0))]
        tail = [0.0] if self.short_memory else []
        return (np.array([*head, *tail]),)

    def unpack(self, theta: npt.NDArray[np.float64]) -> _LongMemoryVolatilityParameters:
        """Map the flat vector to the parameter record.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The draw on its natural scale, in the form this objective's
            consumers read.
        """
        return _LongMemoryVolatilityParameters(
            mu=self._level(),
            d=0.5 * float(np.tanh(theta[0])),
            sigma2=float(np.exp(theta[1])),
            phi=float(np.tanh(theta[2])) if self.short_memory else 0.0,
            mean=self.mean,
        )

    def __call__(self, theta: npt.NDArray[np.float64]) -> float:
        """The Whittle criterion at this draw.

        Args:
            theta: The flat parameter vector, in search coordinates.

        Returns:
            The value to minimize. A draw that is not admissible, or at which
            the evaluation fails, scores a large finite penalty and does not
            raise.
        """
        if not np.all(np.isfinite(theta)) or float(np.abs(theta).max()) > 60.0:
            return _PENALTY
        params = self.unpack(theta)
        if abs(params.d) >= _D_MAX or abs(params.phi) > 0.9999:
            return _PENALTY
        freqs, ordinates = _periodogram(self._log_squared())
        # the package periodogram is |FFT|**2 / n; the density carries 1 / (2 pi)
        density_ordinates = ordinates / (2.0 * np.pi)
        spectrum = _fractional_spectrum(
            freqs, d=params.d, sigma2=params.sigma2, phi=params.phi
        ) + _LOG_CHI2_VAR / (2.0 * np.pi)
        if not np.all(np.isfinite(spectrum)) or np.any(spectrum <= 0.0):
            return _PENALTY
        value = float(np.sum(np.log(spectrum) + density_ordinates / spectrum))
        return value if np.isfinite(value) else _PENALTY
