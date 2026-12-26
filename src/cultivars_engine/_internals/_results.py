# filepath: /src/cultivars_engine/_internals/_results.py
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
r"""Result records: what filters, smoothers, and estimators hand back.

Two families of record live here. The first is the output of a pass
over a state-space model. Whatever the state is, a forward pass yields
the prediction-error decomposition of the likelihood,

.. math::

   \log L = \sum_{t=1}^{n} \log p(y_t \mid y_{1:t-1}),

and that sum with its terms is all the filters have in common. The
second is the set of bases the public result classes subclass, one per
group of model families.

Two commitments shape the module. First, a record stores what was
computed and derives the rest: information criteria, volatilities,
half-lives, regime shares and stability verdicts are properties read
from the stored fields, so none of them can drift out of step with the
numbers it is a function of. Second, a base holds only the surface its
whole group shares. :class:`_FilterResult` carries the likelihood and
nothing else, because a Gaussian state and a regime distribution are
different objects; :class:`_VectorResult` has no ``coefficients``,
because a conditional model has none; and a member that every family
of a group has but computes differently -- ``persistence``,
``regime_weight``, ``n_learner_parameters`` -- is declared on the base
and raises :class:`NotImplementedError` until a family supplies it.

Layout. The records, by family:

* Filter output under :class:`_FilterResult`:
  :class:`_KalmanFilterResult` from the linear-Gaussian substrate and
  from the two linearizing filters of the nonlinear one,
  :class:`_HamiltonFilterResult` from a discrete regime chain,
  :class:`_KimFilterResult` from the regime-switching linear state
  space, and :class:`_ParticleFilterResult` from sequential Monte
  Carlo.
* Smoother output under :class:`_SmootherResult`:
  :class:`_DurbinKoopmanSmootherResult`, :class:`_KimSmootherResult`,
  :class:`_RtsSmootherResult` and :class:`_ParticleSmootherResult`.
* Univariate result bases: :class:`_ConditionalVarianceResult`,
  :class:`_MeanFunctionResult` and :class:`_ObservedRegimeResult`,
  with :class:`_FittedResult` and :class:`_MeanResult`.
* Multivariate result bases: :class:`_VectorResult` with
  :class:`_ErrorCorrectionResult`,
  :class:`_VectorObservedRegimeResult`,
  :class:`_VectorPosteriorDrawsResult`, and
  :class:`_RegimeSystemResult`, which presents one regime of a regime
  model as a closed linear system so that the propagation tools can
  read it.

The raw output of an estimator, before it becomes a result, is in
:mod:`~cultivars_engine._internals._fits`; the behavior that result
records share across groups (summaries, series, comparison, inference,
convergence) is in :mod:`~cultivars_engine._internals._mixins`; the
posterior records of the samplers are in
:mod:`~cultivars_engine._internals._posteriors`.

Note:
    :class:`_FittedResult` and :class:`_MeanResult` have no subclass in
    the engine or in ``cultivars``. The univariate groups take their
    likelihood summary and criteria from
    :class:`~cultivars_engine._internals._mixins._ComparisonMixin`.

Example:
    A local-level model filtered and smoothed. The likelihood is the
    sum of its terms, and conditioning on the whole sample never raises
    a variance:

    >>> import numpy as np
    >>> from cultivars_engine._internals._substrates import _LinearGaussianStateSpace
    >>> one = np.ones((1, 1))
    >>> model = _LinearGaussianStateSpace(one, one, one, one, 0.5 * one, initial_state_cov=one)
    >>> y = np.array([0.3, 1.2, 0.8, 1.9, 1.4])
    >>> forward = model.filter(y)
    >>> type(forward).__name__, forward.filtered_state.shape
    ('_KalmanFilterResult', (5, 1))
    >>> bool(np.isclose(forward.loglikelihood, forward.loglikelihood_contributions.sum()))
    True
    >>> backward = model.smooth(y)
    >>> bool(np.all(backward.smoothed_state_cov <= forward.filtered_state_cov + 1e-12))
    True
    >>> bool(np.isclose(backward.smoothed_state_cov[-1], forward.filtered_state_cov[-1]))
    True
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields

import numpy as np
import numpy.typing as npt

from .._core._containers import _InformationCriteria
from .._core._defaults import (
    _CAPACITY_WARNING,
    _SCHEMA_VERSION,
    _SIMULATION_BURN,
)
from .._core._matrices import (
    _companion_matrix,
    _companion_spectral_radius,
    _deterministic_columns,
    _moving_average_from_stack,
)
from .._core._types import (
    CointegrationTrend,
    Regime,
)
from .._core._validators import (
    _validate_choice,
    _validate_order,
)
from ..exceptions import SpecificationError
from ._assessments import _StabilityAssessment
from ._inferences import _CoefficientInference
from ._mixins import (
    _ComparisonMixin,
    _ConditionalVarianceMixin,
    _ConvergenceMixin,
    _ReplicationMixin,
    _SeriesMixin,
    _SummaryMixin,
)
from ._simulators import _simulate_two_regime
from ._tests import _LikelihoodRatioTest

__all__ = [
    "_ConditionalVarianceResult",
    "_DurbinKoopmanSmootherResult",
    "_ErrorCorrectionResult",
    "_FilterResult",
    "_FittedResult",
    "_HamiltonFilterResult",
    "_KalmanFilterResult",
    "_KimFilterResult",
    "_KimSmootherResult",
    "_MeanFunctionResult",
    "_MeanResult",
    "_ObservedRegimeResult",
    "_ParticleFilterResult",
    "_ParticleSmootherResult",
    "_RegimeSystemResult",
    "_RtsSmootherResult",
    "_SmootherResult",
    "_VectorObservedRegimeResult",
    "_VectorPosteriorDrawsResult",
    "_VectorResult",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _FittedResult:
    """A likelihood summary with the information criteria derived from it.

    Carries the three numbers every likelihood fit produces and derives the
    criteria from them, so no subclass stores ``aic``/``bic``/``hqic`` as
    fields that could drift out of sync with ``llf``.

    Attributes:
        llf: Maximized log-likelihood.
        nobs: Observations the likelihood was evaluated on.
        n_params: Free parameters, including the innovation variance. Not
            necessarily an integer: a shrunk fit spends effective rather
            than nominal freedom, and the criteria must charge what was
            actually used.
        schema_version: Serialization schema version.

    Note:
        Only :class:`_MeanResult` descends from this class, and no public
        result descends from either. The result bases below take the same
        summary from the comparison mixin.

    See Also:
        * :class:`~cultivars_engine._core._containers._InformationCriteria` --
          the criteria and their formulas.
        * :attr:`._ComparisonMixin.information_criteria` -- the same derivation
          on the result bases.

    Example:
        >>> from cultivars_engine._internals._results import _FittedResult
        >>> fit = _FittedResult(llf=-120.0, nobs=100, n_params=3.0)
        >>> fit.aic, round(fit.bic, 3), round(fit.hqic, 3)
        (246.0, 253.816, 249.163)
        >>> fit.information_criteria.aic == fit.aic, fit.schema_version
        (True, 1)
    """

    llf: float
    """Maximized log-likelihood."""
    nobs: int
    """Observations the likelihood was evaluated on."""
    n_params: float = field(repr=False)
    """Free parameters, including the innovation variance.

    Not necessarily an integer: a shrunk fit spends effective rather than nominal
    freedom, and the criteria must charge what was actually used.
    """
    schema_version: int = field(default=_SCHEMA_VERSION, repr=False)
    """Serialization schema version."""

    @property
    def information_criteria(self) -> _InformationCriteria:
        """All three model-selection criteria for this fit.

        Computed from ``llf``, ``nobs`` and ``n_params`` at each access.
        """
        return _InformationCriteria.from_likelihood(self.llf, self.nobs, self.n_params)

    @property
    def aic(self) -> float:
        """Akaike information criterion.

        ``-2 llf + 2 n_params``.
        """
        return self.information_criteria.aic

    @property
    def bic(self) -> float:
        """Bayesian (Schwarz) information criterion.

        ``-2 llf + n_params log(nobs)``.
        """
        return self.information_criteria.bic

    @property
    def hqic(self) -> float:
        """Hannan-Quinn information criterion.

        ``-2 llf + 2 n_params log(log(nobs))``.
        """
        return self.information_criteria.hqic


@dataclass(frozen=True, kw_only=True)
class _FilterResult:
    """Common ancestor of every forward-filtering output.

    Any filter -- Kalman, Hamilton, extended, particle -- produces a
    likelihood decomposition, and nothing else in common: the Kalman filter
    carries a continuous state and its covariance, the Hamilton filter a
    discrete regime distribution. Those are genuinely different objects, so
    only the likelihood lives here.

    Attributes:
        loglikelihood: Total log-likelihood of the data under the model.
        loglikelihood_contributions: Per-period contributions, shape ``(n,)``.

    See Also:
        * :class:`~cultivars_engine._internals._results._KalmanFilterResult` --
          a Gaussian state: means and covariances.
        * :class:`~cultivars_engine._internals._results._HamiltonFilterResult`
          -- a discrete state: regime probabilities.
        * :class:`~cultivars_engine._internals._results._KimFilterResult` --
          both at once, by collapsing.
        * :class:`~cultivars_engine._internals._results._ParticleFilterResult`
          -- moments of a particle cloud.
        * :class:`~cultivars_engine._internals._substrates._StateSpace` -- the
          contract whose ``filter`` returns one.

    Example:
        Every filter returns a subclass, and the total is the sum of the
        contributions whatever the state is:

        >>> import numpy as np
        >>> from cultivars_engine._internals._filters import _hamilton_filter
        >>> from cultivars_engine._internals._results import _FilterResult
        >>> from cultivars_engine._internals._substrates import _LinearGaussianStateSpace
        >>> model = _LinearGaussianStateSpace([[1.0]], [[0.5]], [[0.8]], [[1.0]], [[0.36]])
        >>> gaussian = model.filter(np.array([0.4, np.nan, -0.3, 0.9]))
        >>> densities = np.log([[0.5, 0.1], [0.2, 0.6], [0.3, 0.3]])
        >>> discrete = _hamilton_filter(densities, [[0.9, 0.1], [0.2, 0.8]])
        >>> for result in (gaussian, discrete):
        ...     total = result.loglikelihood_contributions.sum()
        ...     print(
        ...         type(result).__name__,
        ...         isinstance(result, _FilterResult),
        ...         bool(np.isclose(result.loglikelihood, total)),
        ...     )
        _KalmanFilterResult True True
        _HamiltonFilterResult True True
    """

    loglikelihood: float
    """Total log-likelihood of the data under the model."""
    loglikelihood_contributions: npt.NDArray[np.float64]
    """Per-period contributions, shape ``(n,)``."""


@dataclass(frozen=True, kw_only=True)
class _SmootherResult:
    """Common ancestor of every backward-smoothing output.

    Deliberately empty of fields: smoothed states and smoothed regime
    probabilities share no data, only the fact that both condition on the
    full sample. This exists to bound the :math:`S` parameter of
    :class:`~cultivars_engine._internals._substrates._StateSpace`, not to
    factor out shared state.

    See Also:
        * :class:`~cultivars_engine._internals._results._DurbinKoopmanSmootherResult`
          -- smoothed Gaussian moments.
        * :class:`~cultivars_engine._internals._results._KimSmootherResult` --
          smoothed regime probabilities.
        * :class:`~cultivars_engine._internals._results._RtsSmootherResult` --
          smoothed moments of a nonlinear model.
        * :class:`~cultivars_engine._internals._results._ParticleSmootherResult`
          -- smoothed cloud moments.

    Example:
        The base has no fields; it marks what a smoother returned, and a
        smoother's output is not a filter's:

        >>> import numpy as np
        >>> from cultivars_engine._internals._results import _FilterResult, _SmootherResult
        >>> from cultivars_engine._internals._substrates import _LinearGaussianStateSpace
        >>> model = _LinearGaussianStateSpace([[1.0]], [[0.5]], [[0.8]], [[1.0]], [[0.36]])
        >>> smoothed = model.smooth(np.array([0.4, np.nan, -0.3, 0.9]))
        >>> type(smoothed).__name__, isinstance(smoothed, _SmootherResult)
        ('_DurbinKoopmanSmootherResult', True)
        >>> isinstance(smoothed, _FilterResult)
        False
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class _MeanResult(_FittedResult):
    """Adds the endog/residual/fitted surface shared by conditional-mean results.

    Attributes:
        endog: The observed series, retained so forecasts can be produced from
            the result alone without holding a reference to the model.
        resid: One-step residuals on the estimation sample.
        fittedvalues: One-step fitted values on the estimation sample.

    Note:
        No result in the engine or in ``cultivars`` subclasses this record.

    See Also:
        * :class:`~cultivars_engine._internals._results._FittedResult` -- the
          likelihood summary this extends.
        * :class:`~cultivars_engine._internals._mixins._SeriesMixin` -- the same
          three series on the result bases.
    """

    endog: npt.NDArray[np.float64] = field(repr=False)
    """The observed series.

    Retained so forecasts can be produced from the result alone, without
    holding a reference to the model.
    """
    resid: npt.NDArray[np.float64] = field(repr=False)
    """One-step residuals on the estimation sample."""
    fittedvalues: npt.NDArray[np.float64] = field(repr=False)
    """One-step fitted values on the estimation sample."""


@dataclass(frozen=True, kw_only=True)
class _KalmanFilterResult(_FilterResult):
    r"""Output of a linear-Gaussian forward filtering pass.

    For the model of
    :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
    the pass carries two conditional laws of the state through the sample, each
    Gaussian and so summarized by a mean and a covariance:

    .. math::

       a_{t \mid t-1} = \mathbb{E}[\alpha_t \mid y_{1:t-1}], \quad
       P_{t \mid t-1} = \operatorname{Var}[\alpha_t \mid y_{1:t-1}], \qquad
       a_{t \mid t} = \mathbb{E}[\alpha_t \mid y_{1:t}], \quad
       P_{t \mid t} = \operatorname{Var}[\alpha_t \mid y_{1:t}].

    They are tied together by the update and prediction steps. With the
    innovation :math:`v_t = y_t - d_t - Z_t a_{t \mid t-1}` and its covariance
    :math:`F_t = Z_t P_{t \mid t-1} Z_t^\top + H_t`,

    .. math::

       a_{t \mid t} = a_{t \mid t-1} + P_{t \mid t-1} Z_t^\top F_t^{-1} v_t,
       \qquad
       P_{t \mid t} = P_{t \mid t-1}
       - P_{t \mid t-1} Z_t^\top F_t^{-1} Z_t P_{t \mid t-1},

       a_{t+1 \mid t} = c_t + T_t a_{t \mid t},
       \qquad
       P_{t+1 \mid t} = T_t P_{t \mid t} T_t^\top + R_t Q_t R_t^\top.

    :attr:`predicted_state` and :attr:`predicted_state_cov` hold the first pair,
    :attr:`filtered_state` and :attr:`filtered_state_cov` the second.

    Attributes:
        predicted_state: One-step-ahead predicted states
            :math:`a_{t \mid t-1}`, ``(n, m)``.
        predicted_state_cov: Predicted state covariances
            :math:`P_{t \mid t-1}`, ``(n, m, m)``.
        filtered_state: Contemporaneously filtered states
            :math:`a_{t \mid t}`, ``(n, m)``.
        filtered_state_cov: Filtered state covariances
            :math:`P_{t \mid t}`, ``(n, m, m)``.

    See Also:
        * :class:`~cultivars.state_space.linear_gaussian.KalmanFilterResult` --
          the public name of this class.
        * :meth:`._LinearGaussianStateSpace.filter` -- returns an instance.
        * :meth:`._NonlinearStateSpace.extended_filter` -- returns an instance,
          from a linearization.
        * :meth:`._NonlinearStateSpace.unscented_filter` -- returns an instance,
          from sigma points.
        * :meth:`~cultivars.state_space.linear_gaussian.LinearGaussianSSM.filter`
          -- the first of these under its public name.
        * :meth:`~cultivars.multivariate.reduced_form.mixed_frequency.MFVAR.filter`
          -- returns an instance for a mixed-frequency system.

    Example:
        A local level observed with noise. The first prediction is the
        prior, and the first update weighs the observation by the share of
        the prior variance in the innovation variance:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _LinearGaussianStateSpace
        >>> one = np.ones((1, 1))
        >>> half, prior = 0.5 * one, 4.0 * one
        >>> model = _LinearGaussianStateSpace(one, one, one, one, half, initial_state_cov=prior)
        >>> result = model.filter(np.array([2.0, 1.0, 3.0]))
        >>> result.predicted_state[0].tolist(), result.predicted_state_cov[0].tolist()
        ([0.0], [[4.0]])
        >>> gain = 4.0 / (4.0 + 1.0)
        >>> bool(np.isclose(result.filtered_state[0, 0], gain * 2.0))
        True
        >>> bool(np.isclose(result.filtered_state_cov[0, 0, 0], 4.0 * (1.0 - gain)))
        True
        >>> bool(np.isclose(result.predicted_state_cov[1, 0, 0], 4.0 * (1.0 - gain) + 0.5))
        True
    """

    predicted_state: npt.NDArray[np.float64]
    r"""One-step-ahead predicted states :math:`a_{t \mid t-1}`, ``(n, m)``."""
    predicted_state_cov: npt.NDArray[np.float64]
    r"""Predicted state covariances :math:`P_{t \mid t-1}`, ``(n, m, m)``."""
    filtered_state: npt.NDArray[np.float64]
    r"""Contemporaneously filtered states :math:`a_{t \mid t}`, ``(n, m)``."""
    filtered_state_cov: npt.NDArray[np.float64]
    r"""Filtered state covariances :math:`P_{t \mid t}`, ``(n, m, m)``."""


@dataclass(frozen=True, kw_only=True)
class _DurbinKoopmanSmootherResult(_SmootherResult):
    r"""Output of a linear-Gaussian backward smoothing pass.

    The pass conditions every state on the whole sample,

    .. math::

       a_{t \mid n} = \mathbb{E}[\alpha_t \mid y_{1:n}], \qquad
       V_{t \mid n} = \operatorname{Var}[\alpha_t \mid y_{1:n}],

    held in :attr:`smoothed_state` and :attr:`smoothed_state_cov`. The
    smoothed moments satisfy the backward recursion of Durbin and Koopman
    (2012, section 4.4). With :math:`L_t = T_t - K_t Z_t`,
    :math:`K_t = T_t P_{t \mid t-1} Z_t^\top F_t^{-1}`, and the terminal
    values :math:`r_n = 0`, :math:`N_n = 0`,

    .. math::

       r_{t-1} = Z_t^\top F_t^{-1} v_t + L_t^\top r_t,
       \qquad
       N_{t-1} = Z_t^\top F_t^{-1} Z_t + L_t^\top N_t L_t,

       a_{t \mid n} = a_{t \mid t-1} + P_{t \mid t-1} r_{t-1},
       \qquad
       V_{t \mid n} = P_{t \mid t-1} - P_{t \mid t-1} N_{t-1} P_{t \mid t-1}.

    Smoothing never raises the variance: :math:`V_{t \mid n} \preceq P_{t \mid t}`
    in the positive semi-definite order, with equality at the last date.

    Attributes:
        smoothed_state: Smoothed states :math:`a_{t \mid n}`, shape ``(n, m)``.
        smoothed_state_cov: Smoothed state covariances
            :math:`V_{t \mid n}`, ``(n, m, m)``.

    See Also:
        * :class:`~cultivars.state_space.linear_gaussian.DurbinKoopmanSmootherResult`
          -- the public name of this class.
        * :meth:`._LinearGaussianStateSpace.smooth` -- returns an instance.
        * :meth:`~cultivars.state_space.linear_gaussian.LinearGaussianSSM.smooth`
          -- the same method under its public name.
        * :class:`~cultivars_engine._internals._results._KalmanFilterResult` --
          the forward pass the recursion reads.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _LinearGaussianStateSpace
        >>> one = np.ones((1, 1))
        >>> half, prior = 0.5 * one, 4.0 * one
        >>> model = _LinearGaussianStateSpace(one, one, one, one, half, initial_state_cov=prior)
        >>> y = np.array([2.0, 1.0, 3.0, 2.5])
        >>> smoothed, filtered = model.smooth(y), model.filter(y)
        >>> smoothed.smoothed_state.shape, smoothed.smoothed_state_cov.shape
        ((4, 1), (4, 1, 1))
        >>> bool(np.all(smoothed.smoothed_state_cov[:-1] < filtered.filtered_state_cov[:-1]))
        True
        >>> bool(np.allclose(smoothed.smoothed_state[-1], filtered.filtered_state[-1]))
        True
    """

    smoothed_state: npt.NDArray[np.float64]
    r"""Smoothed states :math:`a_{t \mid n}`, shape ``(n, m)``."""
    smoothed_state_cov: npt.NDArray[np.float64]
    r"""Smoothed state covariances :math:`V_{t \mid n}`, ``(n, m, m)``."""


@dataclass(frozen=True, kw_only=True)
class _HamiltonFilterResult(_FilterResult):
    r"""Output of the Hamilton forward filter.

    For a regime :math:`S_t` on :math:`K` states with transition matrix
    :math:`P_{ij} = \Pr(S_t = j \mid S_{t-1} = i)` and regime-conditional
    densities :math:`f_j(y_t) = p(y_t \mid S_t = j, y_{1:t-1})`, the filter carries
    two probability vectors,

    .. math::

       \xi_{t \mid t-1}(j) = \Pr(S_t = j \mid y_{1:t-1}), \qquad
       \xi_{t \mid t}(j) = \Pr(S_t = j \mid y_{1:t}),

    held in :attr:`predicted_prob` and :attr:`filtered_prob`. Each step is a
    prediction through the chain followed by Bayes' rule,

    .. math::

       \xi_{t \mid t-1} = P^\top \xi_{t-1 \mid t-1}, \qquad
       \xi_{t \mid t}(j) = \frac{\xi_{t \mid t-1}(j)\, f_j(y_t)}
       {\sum_{k=1}^{K} \xi_{t \mid t-1}(k)\, f_k(y_t)},

    and the denominator is the one-step predictive density of :math:`y_t`, so the
    log likelihood is the sum of its logs over the sample.

    Attributes:
        filtered_prob: Contemporaneous regime probabilities
            :math:`\Pr(S_t = j \mid y_{1:t})`, shape ``(T, K)``.
        predicted_prob: One-step-ahead regime probabilities
            :math:`\Pr(S_t = j \mid y_{1:t-1})`, shape ``(T, K)``.
        loglikelihood: Total log-likelihood
            :math:`\sum_t \log \Pr(y_t \mid y_{1:t-1})`.
        loglikelihood_contributions: Per-period contributions, shape ``(T,)``.

    See Also:
        * :class:`~cultivars.state_space.regime_switching.HamiltonFilterResult`
          -- the public name of this class.
        * :func:`~cultivars_engine._internals._filters._hamilton_filter` --
          returns an instance.
        * :meth:`._MarkovSwitchingStateSpace.filter` -- returns an instance,
          from data.
        * :meth:`._MarkovSwitchingStateSpace.filter_densities` -- returns an
          instance, from a density matrix.
        * :meth:`~cultivars.state_space.regime_switching.MarkovSwitchingSSM.filter`
          -- the same method under its public name.

    Example:
        A switching mean with no dynamics. Each row of probabilities is a
        distribution, the first prediction is the ergodic distribution of
        the chain, and each later one is the previous filtered row moved
        through the transition matrix:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _MarkovSwitchingStateSpace
        >>> chain = _MarkovSwitchingStateSpace(
        ...     transition=[[0.9, 0.1], [0.2, 0.8]],
        ...     intercepts=[0.0, 3.0],
        ...     ar_params=np.zeros((2, 0)),
        ...     variances=[1.0, 1.0],
        ... )
        >>> y = np.array([0.1, -0.4, 2.9, 3.3, 0.2])

        >>> result = chain.filter(y)
        >>> result.filtered_prob.sum(axis=1).round(12).tolist()
        [1.0, 1.0, 1.0, 1.0, 1.0]
        >>> result.predicted_prob[0].round(4).tolist()
        [0.6667, 0.3333]
        >>> moved = result.filtered_prob[:-1] @ chain.transition
        >>> bool(np.allclose(result.predicted_prob[1:], moved))
        True
        >>> result.filtered_prob.argmax(axis=1).tolist()
        [0, 0, 1, 1, 0]
    """

    filtered_prob: npt.NDArray[np.float64]
    r"""Contemporaneous regime probabilities, shape ``(T, K)``.

    :math:`\Pr(S_t = j \mid y_{1:t})`.
    """
    predicted_prob: npt.NDArray[np.float64]
    r"""One-step-ahead regime probabilities, shape ``(T, K)``.

    :math:`\Pr(S_t = j \mid y_{1:t-1})`.
    """


@dataclass(frozen=True, kw_only=True)
class _KimSmootherResult(_SmootherResult):
    r"""Output of the Kim backward smoother.

    The backward pass turns the filtered probabilities into probabilities given
    the whole sample. With :math:`\xi_{t \mid T}(j) = \Pr(S_t = j \mid y_{1:T})`,

    .. math::

       \Pr(S_t = i, S_{t+1} = j \mid y_{1:T})
       = \xi_{t \mid t}(i)\, P_{ij}\, \frac{\xi_{t+1 \mid T}(j)}{\xi_{t+1 \mid t}(j)},
       \qquad
       \xi_{t \mid T}(i) = \sum_{j=1}^{K} \Pr(S_t = i, S_{t+1} = j \mid y_{1:T}),

    started from :math:`\xi_{T \mid T}`, the last filtered vector.
    :attr:`smoothed_prob` holds the marginals and :attr:`smoothed_joint_prob` the
    pairwise terms. The joint terms are what an EM step needs: their sum over
    :math:`t` is the expected number of :math:`i \to j` transitions, which is the
    sufficient statistic for the transition matrix.

    Attributes:
        smoothed_prob: Full-sample regime probabilities
            :math:`\Pr(S_t = j \mid y_{1:T})`, shape ``(T, K)``.
        smoothed_joint_prob: Consecutive-pair probabilities
            :math:`\Pr(S_t = i, S_{t+1} = j \mid y_{1:T})`, shape ``(T - 1, K, K)``;
            entry ``[t]`` links period :math:`t` to :math:`t + 1`. Empty when ``T == 1``.
            These are the expected-transition weights of the EM M-step.

    See Also:
        * :class:`~cultivars.state_space.regime_switching.KimSmootherResult` --
          the public name of this class.
        * :func:`~cultivars_engine._internals._smoothers._kim_smoother` --
          returns an instance.
        * :meth:`._MarkovSwitchingStateSpace.smooth` -- returns an instance,
          from data.
        * :meth:`._RegimeSwitchingLinearStateSpace.smooth` -- returns an
          instance over the regimes of a switching system.
        * :meth:`~cultivars.state_space.regime_switching.MarkovSwitchingSSM.smooth`
          -- the first method under its public name.

    Example:
        The last smoothed row is the last filtered row, and the pair
        probabilities have the smoothed rows as their margins:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _MarkovSwitchingStateSpace
        >>> chain = _MarkovSwitchingStateSpace(
        ...     transition=[[0.9, 0.1], [0.2, 0.8]],
        ...     intercepts=[0.0, 3.0],
        ...     ar_params=np.zeros((2, 0)),
        ...     variances=[1.0, 1.0],
        ... )
        >>> y = np.array([0.1, -0.4, 2.9, 3.3, 0.2])

        >>> smoothed, filtered = chain.smooth(y), chain.filter(y)
        >>> bool(np.allclose(smoothed.smoothed_prob[-1], filtered.filtered_prob[-1]))
        True
        >>> pairs = smoothed.smoothed_joint_prob
        >>> pairs.shape
        (4, 2, 2)
        >>> bool(np.allclose(pairs.sum(axis=2), smoothed.smoothed_prob[:-1]))
        True
        >>> bool(np.allclose(pairs.sum(axis=1), smoothed.smoothed_prob[1:]))
        True
    """

    smoothed_prob: npt.NDArray[np.float64]
    r"""Full-sample regime probabilities, shape ``(T, K)``.

    :math:`\Pr(S_t = j \mid y_{1:T})`.
    """
    smoothed_joint_prob: npt.NDArray[np.float64]
    r"""Consecutive-pair probabilities, shape ``(T - 1, K, K)``.

    :math:`\Pr(S_t = i, S_{t+1} = j \mid y_{1:T})`; entry ``[t]`` links period
    :math:`t` to :math:`t + 1`. Empty when ``T == 1``. These are the
    expected-transition weights of the EM M-step.
    """


@dataclass(frozen=True, kw_only=True)
class _ParticleFilterResult(_FilterResult):
    r"""Output of a sequential-Monte-Carlo forward pass.

    The state distribution is carried as moments of the particle cloud
    rather than as the cloud itself, which at ``(T, n_particles, m)`` would
    dwarf everything else a session holds; a caller who needs the full
    cloud runs the filter step by step.

    Attributes:
        filtered_state: Particle-cloud means :math:`\mathbb{E}[\alpha_t \mid y_{1:t}]`,
            shape ``(n, m)``.
        filtered_state_std: Per-component cloud standard deviations,
            shape ``(n, m)``.
        effective_sample_size: The weight-degeneracy diagnostic per period,
            in ``(0, n_particles]``; values collapsing toward one mean the
            likelihood estimate is untrustworthy at that period.
        n_particles: Particles carried.
        method: ``"bootstrap"`` or ``"auxiliary"``.

    See Also:
        * :class:`~cultivars.state_space.nonlinear.ParticleFilterResult` -- the
          public name of this class.
        * :meth:`._NonlinearStateSpace.particle_filter` -- returns an instance.
        * :meth:`~cultivars.state_space.nonlinear.NonlinearSSM.particle_filter`
          -- the same method under its public name.

    Example:
        A linear model, so the Kalman filter gives the exact answer the
        cloud approximates:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _NonlinearStateSpace
        >>> model = _NonlinearStateSpace(
        ...     lambda states: 0.8 * states,
        ...     lambda states: states,
        ...     state_cov=[[0.5]],
        ...     obs_cov=[[1.0]],
        ...     initial_state=[0.0],
        ...     initial_state_cov=[[1.0]],
        ... )
        >>> y = np.array([0.4, 1.1, 0.3, -0.2, 0.6, 1.4])

        >>> result = model.particle_filter(y, n_particles=4000, seed=0)
        >>> result.method, result.n_particles, result.filtered_state.shape
        ('bootstrap', 4000, (6, 1))
        >>> ess = result.effective_sample_size
        >>> bool(np.all((ess > 0) & (ess <= 4000)))
        True
        >>> exact = model.extended_filter(y)
        >>> bool(abs(result.loglikelihood - exact.loglikelihood) < 0.1)
        True
        >>> bool(np.abs(result.filtered_state - exact.filtered_state).max() < 0.1)
        True
    """

    filtered_state: npt.NDArray[np.float64]
    r"""Particle-cloud means, shape ``(n, m)``.

    :math:`\mathbb{E}[\alpha_t \mid y_{1:t}]`, estimated by the weighted cloud.
    """
    filtered_state_std: npt.NDArray[np.float64]
    """Per-component cloud standard deviations, shape ``(n, m)``."""
    effective_sample_size: npt.NDArray[np.float64]
    """The weight-degeneracy diagnostic per period, in ``(0, n_particles]``.

    Values collapsing toward one mean the likelihood estimate is
    untrustworthy at that period.
    """
    n_particles: int
    """Particles carried."""
    method: str
    """``"bootstrap"`` or ``"auxiliary"``."""


@dataclass(frozen=True, kw_only=True)
class _KimFilterResult(_FilterResult):
    r"""Output of the Kim (1994) regime-switching Kalman forward pass.

    In a state-space model whose system matrices depend on a Markov regime, the
    exact filter would have to track one Gaussian per regime history, which is
    :math:`K^t` components after :math:`t` periods. Kim's (1994) filter keeps
    :math:`K` of them. At each date it runs the :math:`K \times K` Kalman updates
    from every regime-:math:`i` posterior into every regime :math:`j`, weights
    them by Hamilton's recursion, and then collapses over the origin regime by
    moment matching,

    .. math::

       a^{j}_{t \mid t} = \frac{\sum_{i=1}^{K}
       \Pr(S_{t-1} = i, S_t = j \mid y_{1:t})\, a^{(i,j)}_{t \mid t}}
       {\Pr(S_t = j \mid y_{1:t})},

    with the matching expression for the covariance, which adds the spread of the
    :math:`a^{(i,j)}_{t \mid t}` around :math:`a^{j}_{t \mid t}`. The collapse is
    the approximation: the result is exact only when the regime does not affect
    the state law.

    :attr:`filtered_prob` and :attr:`predicted_prob` are the regime probabilities,
    :attr:`regime_state` the per-regime collapsed states :math:`a^{j}_{t \mid t}`,
    and :attr:`filtered_state` with :attr:`filtered_state_cov` their mixture over
    regimes, :math:`\sum_j \Pr(S_t = j \mid y_{1:t})\, a^{j}_{t \mid t}`.

    Attributes:
        filtered_prob: Contemporaneous regime probabilities, ``(n, K)``.
        predicted_prob: One-step-ahead regime probabilities, ``(n, K)``.
        filtered_state: Regime-marginal filtered state means, ``(n, m)``.
        filtered_state_cov: Regime-marginal filtered covariances,
            ``(n, m, m)`` -- mixture covariances, including the
            between-regime spread.
        regime_state: Per-regime collapsed state means, ``(n, K, m)``.

    See Also:
        * :class:`~cultivars.state_space.regime_switching.KimFilterResult` --
          the public name of this class.
        * :meth:`._RegimeSwitchingLinearStateSpace.filter` -- returns an
          instance.
        * :meth:`~cultivars.state_space.regime_switching.RegimeSwitchingLinearSSM.filter`
          -- the same method under its public name.
        * :class:`~cultivars_engine._internals._results._KalmanFilterResult` --
          the output when there is one regime.

    Example:
        Two regimes that differ in the measurement intercept:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _RegimeSwitchingLinearStateSpace
        >>> ones = np.ones((2, 1, 1))
        >>> model = _RegimeSwitchingLinearStateSpace(
        ...     design=ones,
        ...     obs_cov=0.5 * ones,
        ...     transition=0.8 * ones,
        ...     state_cov=0.3 * ones,
        ...     regime_transition=[[0.9, 0.1], [0.2, 0.8]],
        ...     obs_intercept=[[0.0], [4.0]],
        ...     initial_state_cov=[[1.0]],
        ... )
        >>> result = model.filter(np.array([0.2, -0.3, 4.1, 3.8, 0.1]))
        >>> result.filtered_prob.shape, result.regime_state.shape, result.filtered_state.shape
        ((5, 2), (5, 2, 1), (5, 1))
        >>> result.filtered_prob.argmax(axis=1).tolist()
        [0, 0, 1, 1, 0]
        >>> mixed = np.einsum("tj,tjm->tm", result.filtered_prob, result.regime_state)
        >>> bool(np.allclose(result.filtered_state, mixed))
        True
    """

    filtered_prob: npt.NDArray[np.float64]
    """Contemporaneous regime probabilities, ``(n, K)``."""
    predicted_prob: npt.NDArray[np.float64]
    """One-step-ahead regime probabilities, ``(n, K)``."""
    filtered_state: npt.NDArray[np.float64]
    """Regime-marginal filtered state means, ``(n, m)``."""
    filtered_state_cov: npt.NDArray[np.float64]
    """Regime-marginal filtered covariances, ``(n, m, m)``.

    Mixture covariances, including the between-regime spread.
    """
    regime_state: npt.NDArray[np.float64]
    """Per-regime collapsed state means, ``(n, K, m)``."""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _ConditionalVarianceResult(
    _SummaryMixin, _SeriesMixin, _ComparisonMixin, _ConditionalVarianceMixin
):
    """What every fitted conditional-variance model reports.

    Abstract in intent: it carries the mean intercept, the variance intercept
    and the fitted variance path, and derives from the path alone everything
    that does not depend on how the path was produced. ``persistence`` is
    declared here and implemented by each subclass, because the two arms of the
    group measure it in incompatible ways.

    Attributes:
        endog: The full observed series.
        fittedvalues: Fitted conditional means over the effective sample.
        resid: Mean residuals over the effective sample.
        llf: Maximized joint Gaussian log-likelihood.
        nobs: Effective observations.
        n_params: Free parameter count.
        mean: ``"constant"`` or ``"zero"``.
        const: Mean intercept, or ``None`` when the mean is zero.
        omega: Variance intercept.
        conditional_variance: The fitted variance path.

    See Also:
        * :class:`~cultivars.univariate.conditional_variance.GARCHResult` -- the
          finite-order family.
        * :class:`~cultivars.univariate.conditional_variance.FIGARCHResult` --
          the fractionally integrated family.
        * :class:`~cultivars_engine._internals._fits._ConditionalVarianceFit` --
          the raw record it is assembled from.
        * :class:`~cultivars_engine._internals._mixins._ConditionalVarianceMixin`
          -- supplies ``conditional_volatility``.

    Example:
        A family supplies its persistence, and the base derives the rest:

        >>> import numpy as np
        >>> from dataclasses import dataclass, replace
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._results import _ConditionalVarianceResult
        >>> @dataclass(frozen=True, kw_only=True, slots=True, repr=False)
        ... class Result(_ConditionalVarianceResult):
        ...     rho: float
        ...
        ...     @property
        ...     def persistence(self):
        ...         return self.rho
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(title="t", metadata=(), columns=("",), rows=())
        >>> result = Result(
        ...     endog=np.array([0.0, 1.0, -2.0, 3.0]),
        ...     fittedvalues=np.zeros(3),
        ...     resid=np.array([1.0, -2.0, 3.0]),
        ...     llf=-5.0,
        ...     nobs=3,
        ...     n_params=4.0,
        ...     mean="zero",
        ...     const=None,
        ...     omega=0.1,
        ...     conditional_variance=np.array([1.0, 4.0, 9.0]),
        ...     rho=0.9,
        ... )
        >>> result.standardized_resid.tolist(), result.is_covariance_stationary
        ([1.0, -1.0, 1.0], True)
        >>> bool(np.isclose(result.half_life, np.log(0.5) / np.log(0.9)))
        True
        >>> replace(result, rho=1.0).half_life
        inf
        >>> list(result.to_dict())[3:]
        ['conditional_variance', 'conditional_volatility', 'standardized_resid']
    """

    endog: npt.NDArray[np.float64]
    """The full observed series."""
    fittedvalues: npt.NDArray[np.float64]
    """Fitted conditional means over the effective sample."""
    resid: npt.NDArray[np.float64]
    """Mean residuals over the effective sample."""
    llf: float
    """Maximized joint Gaussian log-likelihood."""
    nobs: int
    """Effective observations."""
    n_params: float
    """Free parameter count."""
    mean: str
    """``"constant"`` or ``"zero"``."""
    const: float | None
    """Mean intercept, or ``None`` when the mean is zero."""
    omega: float
    """Variance intercept."""
    conditional_variance: npt.NDArray[np.float64]
    """The fitted variance path."""

    def _series(self) -> dict[str, npt.NDArray[np.float64]]:
        """Aligned per-observation output, widened by the variance surface.

        Uses the two-argument ``super`` deliberately. ``@dataclass(slots=True)``
        builds a *new* class object and rebinds the name to it, so the
        ``__class__`` cell that zero-argument ``super()`` closes over still
        points at the original, pre-slots class -- which no subclass inherits
        from. ``super()._series()`` therefore raises ``TypeError`` the moment a
        subclass calls it, and only for subclasses, so it survives any test
        that exercises the base alone.
        """
        base = super(_ConditionalVarianceResult, self)._series()
        base["conditional_variance"] = self.conditional_variance
        base["conditional_volatility"] = self.conditional_volatility
        base["standardized_resid"] = self.standardized_resid
        return base

    @property
    def standardized_resid(self) -> npt.NDArray[np.float64]:
        """Mean residuals scaled by the fitted conditional volatility.

        Shape ``(nobs,)``; unit variance under a correctly specified model.
        """
        return self.resid / self.conditional_volatility

    @property
    def persistence(self) -> float:
        """The decay rate of a shock to the conditional variance.

        Supplied by each family, which measure it differently.

        Note:
            The base raises :class:`NotImplementedError`.
        """
        raise NotImplementedError

    @property
    def is_covariance_stationary(self) -> bool:
        """Whether the variance process has a finite unconditional level.

        ``persistence < 1``.
        """
        return self.persistence < 1.0

    @property
    def half_life(self) -> float:
        r"""Periods for a variance shock to decay by half.

        Returns:
            :math:`\log 0.5 / \log \rho` for a persistence :math:`\rho` in
            :math:`(0, 1)`, and ``inf`` otherwise: a shock to an integrated
            variance never halves, and a non-positive persistence has no
            monotone decay to time.
        """
        p = self.persistence
        if not 0.0 < p < 1.0:
            return float("inf")
        return float(np.log(0.5) / np.log(p))


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _MeanFunctionResult(_SummaryMixin, _SeriesMixin, _ComparisonMixin):
    """What every fitted learned-mean model reports.

    Deliberately declares no ``params`` mapping and no ``predict``. There is no
    parameter vector to report, and the two members route features to learners
    differently enough that a shared ``predict`` signature would have to take
    an argument one of them ignores -- so each concrete result declares the
    signature its own routing requires.

    Attributes:
        endog: The full input series.
        fittedvalues: In-sample conditional means over the effective sample.
        resid: Residuals against those means.
        llf: Concentrated Gaussian log-likelihood at the fitted mean. A
            goodness-of-fit summary, not a maximized likelihood: the learner is
            penalized, so the fit does not maximize this.
        nobs: Effective sample size after trimming for lags and delay.
        n_params: Learner parameters plus the concentrated variance, and the
            threshold where one is estimated.
        order: Number of lagged levels fed to the learner.
        sigma2: Concentrated innovation variance, ``ssr / nobs``.
        engine: Class name of the training backend.
        engine_config: Full repr of the backend, so the fit is reproducible.

    See Also:
        * :class:`~cultivars.univariate.mean_function.ARNNResult` -- one learner
          for the whole sample.
        * :class:`~cultivars.univariate.mean_function.TARNNResult` -- one
          learner per regime.
        * :class:`~cultivars_engine._internals._fits._MeanFunctionFit` -- the
          raw record it is assembled from.

    Example:
        A family reports its learner's size, and the base derives the fit
        measures and refuses the likelihood-ratio test:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._results import _MeanFunctionResult
        >>> @dataclass(frozen=True, kw_only=True, slots=True, repr=False)
        ... class Result(_MeanFunctionResult):
        ...     @property
        ...     def n_learner_parameters(self):
        ...         return 9
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(title="t", metadata=(), columns=("",), rows=())
        >>> y = np.array([0.0, 1.0, 2.0, 4.0, 3.0])
        >>> fitted = np.array([1.2, 1.8, 3.5, 3.3])
        >>> result = Result(
        ...     endog=y,
        ...     fittedvalues=fitted,
        ...     resid=y[1:] - fitted,
        ...     llf=-3.0,
        ...     nobs=4,
        ...     n_params=10.0,
        ...     order=1,
        ...     sigma2=0.1,
        ...     engine="numpy",
        ...     engine_config="NumpyMLPEngine()",
        ... )
        >>> round(result.ssr, 4), round(result.r_squared, 4), result.parameters_per_observation
        (0.42, 0.916, 2.25)
        >>> result.likelihood_ratio_test(result)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a chi-squared likelihood-ratio test ...
    """

    endog: npt.NDArray[np.float64]
    """The full input series."""
    fittedvalues: npt.NDArray[np.float64]
    """In-sample conditional means over the effective sample."""
    resid: npt.NDArray[np.float64]
    """Residuals against those means."""
    llf: float
    """Concentrated Gaussian log-likelihood at the fitted mean.

    A goodness-of-fit summary, not a maximized likelihood: the learner is
    penalized, so the fit does not maximize this.
    """
    nobs: int
    """Effective sample size after trimming for lags and delay."""
    n_params: float
    """Learner parameters plus the concentrated variance.

    And the threshold, where one is estimated.
    """
    order: int
    """Number of lagged levels fed to the learner."""
    sigma2: float
    """Concentrated innovation variance, ``ssr / nobs``."""
    engine: str
    """Class name of the training backend."""
    engine_config: str
    """Full repr of the backend, so the fit is reproducible."""

    @property
    def n_learner_parameters(self) -> int:
        """Weights and biases the backend fitted, excluding the variance.

        Returns:
            The nominal count.

        Note:
            The base raises :class:`NotImplementedError`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must report how many parameters its learners hold."
        )

    @property
    def ssr(self) -> float:
        """Sum of squared residuals over the effective sample.

        ``resid @ resid``.
        """
        return float(self.resid @ self.resid)

    @property
    def r_squared(self) -> float:
        """Share of the effective sample's variance the fitted mean explains.

        The headline number for this family, since there is no coefficient
        table and the log-likelihood is not a maximized one. Computed against
        the effective sample's own total sum of squares, so it is comparable
        across specifications only when they trim the same number of leading
        observations -- which is why ``compare`` refuses mismatched
        samples.

        Note this is an *in-sample* figure for a flexible learner, so it
        rewards capacity: a network with enough hidden units will drive it
        toward one without having learned anything that generalizes. Read it
        next to ``parameters_per_observation``.
        """
        target = self.endog[self.endog.shape[0] - self.nobs :]
        centered = target - target.mean()
        total = float(centered @ centered)
        if total <= 0.0:
            return 0.0
        return 1.0 - self.ssr / total

    @property
    def parameters_per_observation(self) -> float:
        """Nominal learner parameters divided by the effective sample size.

        The capacity canary. Weight decay means the *effective* count is lower
        than this, by an amount no closed form recovers, so treat it as an
        upper bound on how hard the learner could overfit rather than as a
        measurement of how hard it did.
        """
        return self.n_learner_parameters / self.nobs

    def _capacity_note(self) -> str:
        """One line on nominal capacity relative to the sample."""
        ratio = self.parameters_per_observation
        verdict = (
            "high -- the in-sample R-squared above is optimistic"
            if ratio > _CAPACITY_WARNING
            else "modest"
        )
        return (
            f"Capacity: {self.n_learner_parameters} learner parameters over "
            f"{self.nobs} observations ({ratio:.3f} per observation, {verdict}). "
            f"Weight decay lowers the effective count below the nominal one, so "
            f"this is an upper bound."
        )

    def _criteria_note(self) -> str:
        """One line on why the information criteria here are not comparable."""
        return (
            "AIC/BIC/HQIC penalize the nominal parameter count, which overstates "
            "a regularized learner's effective degrees of freedom. Use them to "
            "choose hidden units within one engine configuration, not to rank "
            "this model against a linear one. Against a linear fit, compare the "
            "sum of squared residuals or an out-of-sample error."
        )

    def _engine_note(self) -> str:
        """One line recording the backend, since it is part of the specification."""
        return f"Trained by {self.engine_config}."

    def _summary_metadata(self) -> tuple[tuple[str, str], ...]:
        """Left/right metadata pairs shared by both members."""
        ic: _InformationCriteria = self.information_criteria
        return (
            ("Model", self._comparison_label()),
            ("Log-likelihood", f"{self.llf:.3f}"),
            ("Engine", self.engine),
            ("AIC", f"{ic.aic:.3f}"),
            ("Lags", f"{self.order}"),
            ("BIC", f"{ic.bic:.3f}"),
            ("Observations", f"{self.nobs}"),
            ("HQIC", f"{ic.hqic:.3f}"),
            ("R-squared", f"{self.r_squared:.4f}"),
            ("sigma2", f"{self.sigma2:.4f}"),
        )

    def likelihood_ratio_test(self, unrestricted: _ComparisonMixin) -> _LikelihoodRatioTest:
        """Refuse the test: a network's weights are unidentified under a linear null.

        Args:
            unrestricted: The fit that would have been the alternative. It is
                not read.

        Raises:
            SpecificationError: Always.
        """
        raise SpecificationError(
            "a chi-squared likelihood-ratio test is not valid for a learned mean "
            "function: under the null the input-to-hidden weights are unidentified "
            "and the hidden-to-output weights sit on a boundary, so the statistic "
            "has a non-standard distribution. Use a bootstrap or the Terasvirta-"
            "Lin-Granger neural linearity test instead."
        )

    def _likelihood_ratio_obstacle(self, counterpart: _ComparisonMixin) -> str | None:
        """Block every chi-squared likelihood-ratio test involving this result.

        Under the null that the learned mean is linear, a hidden unit's
        input weights do not appear in the likelihood at all -- the unit's
        output weight is zero, so nothing multiplies them -- and that output
        weight itself sits on the boundary of the parameter space. Both
        conditions independently break the chi-squared limit. The Terasvirta
        LM test exists precisely because of this, and it is what to reach for.

        The reported log-likelihood is also penalized rather than maximized, so
        a ratio of two of them is not a likelihood ratio in the first place.

        Args:
            counterpart: Ignored; the obstacle is a property of this family.

        Returns:
            The explanatory message, always.
        """
        return (
            "a chi-squared likelihood-ratio test is not valid for a learned mean "
            "function: under linearity the hidden-layer input weights are "
            "unidentified and the output weights lie on the boundary at zero, and "
            "the reported log-likelihood is penalized rather than maximized. Use "
            "the Terasvirta neural-network linearity test, or a bootstrap."
        )


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _ObservedRegimeResult(_SummaryMixin, _SeriesMixin, _ComparisonMixin):
    """What every fitted observed-regime autoregression reports.

    Carries the two coefficient blocks, the transition variable they are
    indexed by, and the split point between them. Subclasses supply the
    regime weight, which is the one thing an abrupt and a smooth transition
    genuinely do differently.

    Attributes:
        endog: The full input series.
        fittedvalues: One-step fitted values over the effective sample.
        resid: Residuals over the effective sample.
        llf: Gaussian log-likelihood at the least-squares estimate.
        nobs: Effective sample size after trimming for lags and delay.
        n_params: Free parameters, including the innovation variance.
        order: Autoregressive order within each regime.
        delay: Delay of the transition variable.
        threshold: The regime split point, in the units of the transition
            variable.
        threshold_values: The transition variable, aligned with ``resid``.
        lower_params: Lower-regime coefficients, intercept first.
        upper_params: Upper-regime coefficients, intercept first.
        sigma2: Innovation variance, ``ssr / nobs``.
        ssr: Sum of squared residuals at the optimum.

    See Also:
        * :class:`~cultivars.univariate.threshold.SETARResult` -- an abrupt
          split.
        * :class:`~cultivars.univariate.smooth_transition.STARResult` -- a
          continuous transition.
        * :class:`~cultivars_engine._internals._results._VectorObservedRegimeResult`
          -- the multivariate counterpart.
        * :func:`~cultivars_engine._internals._simulators._simulate_two_regime`
          -- the recursion behind ``simulate``.

    Example:
        A family supplies the regime weight, here an abrupt split at zero:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._results import _ObservedRegimeResult
        >>> @dataclass(frozen=True, kw_only=True, slots=True, repr=False)
        ... class Result(_ObservedRegimeResult):
        ...     @property
        ...     def regime_weight(self):
        ...         return (self.threshold_values > self.threshold).astype(float)
        ...
        ...     def _weight_at(self, z):
        ...         return float(z > self.threshold)
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(title="t", metadata=(), columns=("",), rows=())
        >>> result = Result(
        ...     endog=np.array([0.2, -1.0, 0.5, 2.0, -0.3]),
        ...     fittedvalues=np.zeros(4),
        ...     resid=np.zeros(4),
        ...     llf=-6.0,
        ...     nobs=4,
        ...     n_params=6.0,
        ...     order=1,
        ...     delay=1,
        ...     threshold=0.0,
        ...     threshold_values=np.array([0.2, -1.0, 0.5, 2.0]),
        ...     lower_params=np.array([0.5, 0.9]),
        ...     upper_params=np.array([-0.5, 0.4]),
        ...     sigma2=1.0,
        ...     ssr=4.0,
        ... )
        >>> list(result.params)
        ['lower.const', 'lower.ar.L1', 'upper.const', 'upper.ar.L1', 'threshold', 'sigma2']
        >>> result.upper_fraction, result.is_regimewise_stationary
        (0.75, True)
        >>> lower, upper = result.lower_stability, result.upper_stability
        >>> round(lower.max_modulus, 4), round(upper.max_modulus, 4)
        (0.9, 0.4)
        >>> path = result.simulate(50, seed=0)
        >>> path.shape, bool(np.array_equal(path, result.simulate(50, seed=0)))
        ((50,), True)
    """

    endog: npt.NDArray[np.float64]
    """The full input series."""
    fittedvalues: npt.NDArray[np.float64]
    """One-step fitted values over the effective sample."""
    resid: npt.NDArray[np.float64]
    """Residuals over the effective sample."""
    llf: float
    """Gaussian log-likelihood at the least-squares estimate."""
    nobs: int
    """Effective sample size after trimming for lags and delay."""
    n_params: float
    """Free parameters, including the innovation variance."""
    order: int
    """Autoregressive order within each regime."""
    delay: int
    """Delay of the transition variable."""
    threshold: float
    """The regime split point, in the units of the transition variable."""
    threshold_values: npt.NDArray[np.float64]
    """The transition variable, aligned with ``resid``."""
    lower_params: npt.NDArray[np.float64]
    """Lower-regime coefficients, intercept first."""
    upper_params: npt.NDArray[np.float64]
    """Upper-regime coefficients, intercept first."""
    sigma2: float
    """Innovation variance, ``ssr / nobs``."""
    ssr: float
    """Sum of squared residuals at the optimum."""

    @property
    def regime_weight(self) -> npt.NDArray[np.float64]:
        """Weight on the upper regime at each observation, in ``[0, 1]``.

        Returns:
            An array of length ``nobs``.

        Raises:
            NotImplementedError: If the concrete result does not define one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define regime_weight to describe its transition."
        )

    def _weight_at(self, z: float) -> float:
        """Weight on the upper regime at one value of the transition variable.

        Args:
            z: The transition variable.

        Returns:
            A weight in ``[0, 1]``.

        Raises:
            NotImplementedError: If the concrete result does not define one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define _weight_at to simulate its transition."
        )

    def simulate(
        self,
        n: int = 200,
        *,
        seed: int | np.random.Generator | None = None,
        burn: int = _SIMULATION_BURN,
    ) -> npt.NDArray[np.float64]:
        """A fresh sample path at the fitted parameters.

        The transition variable is the series' own ``delay``-th lag, so
        the regime weight at each step is read from the simulated past
        through the fitted transition -- a hard switch or the smooth
        function -- and the two autoregressions are blended by it.
        ``burn`` initial periods from a zero start are discarded.

        Args:
            n: Observations kept.
            seed: Seed or generator.
            burn: Periods discarded from the start.

        Returns:
            An array of shape ``(n,)``.

        Raises:
            SpecificationError: If the counts are not usable, or the
                transition variable is an external series whose future
                the result cannot know.
        """
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        return _simulate_two_regime(
            n,
            lower=self.lower_params,
            upper=self.upper_params,
            order=self.order,
            delay=self.delay,
            sigma=float(np.sqrt(self.sigma2)),
            weight=self._weight_at,
            rng=rng,
            burn=burn,
        )

    def _series(self) -> dict[str, npt.NDArray[np.float64]]:
        """Aligned per-observation output, widened by the regime surface.

        Uses the two-argument ``super`` deliberately. ``@dataclass(slots=True)``
        builds a *new* class object and rebinds the name to it, so the
        ``__class__`` cell that zero-argument ``super()`` closes over still
        points at the original, pre-slots class -- which no subclass inherits
        from. ``super()._series()`` would therefore raise ``TypeError`` the
        moment a subclass called it, and only for subclasses, so it would
        survive any test that exercised the base alone.

        Returns:
            The observed/fitted/residual triple plus the transition variable
            and the upper-regime weight.
        """
        base = super(_ObservedRegimeResult, self)._series()
        base["threshold_variable"] = self.threshold_values
        base["regime_weight"] = self.regime_weight
        return base

    @property
    def upper_fraction(self) -> float:
        """Share of the effective sample assigned to the upper regime.

        For a hard threshold this is the exact proportion of observations above
        the split; for a smooth transition it is the mean transition weight,
        which is the natural continuous analogue.
        """
        return float(np.mean(self.regime_weight))

    @property
    def lower_stability(self) -> _StabilityAssessment:
        """Companion-eigenvalue verdict for the lower-regime AR block.

        The intercept is dropped; the lower regime is read as a linear
        autoregression.
        """
        return _StabilityAssessment.assess_stability(self.lower_params[1:])

    @property
    def upper_stability(self) -> _StabilityAssessment:
        """Companion-eigenvalue verdict for the upper-regime AR block.

        The intercept is dropped; the upper regime is read as a linear
        autoregression.
        """
        return _StabilityAssessment.assess_stability(self.upper_params[1:])

    @property
    def is_regimewise_stationary(self) -> bool:
        """Whether *both* regimes are stationary read as linear autoregressions.

        Sufficient for global stationarity of the nonlinear process, but not
        necessary: a model whose inner regime is explosive and whose outer
        regime contracts is globally stationary, because excursions are pulled
        back. A ``False`` here is a prompt to check the regime blocks
        individually, not a verdict that the process explodes.
        """
        return self.lower_stability.is_stable and self.upper_stability.is_stable

    def _transition_params(self) -> dict[str, float]:
        """Parameters describing the transition itself, keyed for display."""
        return {}

    @property
    def params(self) -> dict[str, float]:
        """Estimated parameters keyed by display name, in table order.

        The lower block, the upper block, the threshold, whatever the
        transition adds, and the innovation variance.
        """
        out: dict[str, float] = {}
        for label, block in (("lower", self.lower_params), ("upper", self.upper_params)):
            out[f"{label}.const"] = float(block[0])
            for i, value in enumerate(block[1:], start=1):
                out[f"{label}.ar.L{i}"] = float(value)
        out["threshold"] = self.threshold
        out.update(self._transition_params())
        out["sigma2"] = self.sigma2
        return out

    def likelihood_ratio_test(self, unrestricted: _ComparisonMixin) -> _LikelihoodRatioTest:
        """Refuse the test: the threshold is unidentified under the null.

        Args:
            unrestricted: Ignored.

        Returns:
            Never returns.

        Raises:
            SpecificationError: Always. Under linearity the threshold and the
                delay drop out of the likelihood entirely, so the likelihood
                ratio has no chi-squared limit and the nuisance parameters are
                present only under the alternative -- the Davies problem. The
                correct procedure is a bootstrap or a supremum-type test
                (Hansen 1996), not a chi-squared tail. Returning a well-formed
                and wrong p-value here would be worse than declining.
        """
        raise SpecificationError(
            "a chi-squared likelihood-ratio test is not valid for observed-regime "
            "autoregressions: the threshold and delay are not identified under the "
            "null of linearity, so the statistic has a non-standard distribution. "
            "Use a bootstrap or a supremum-type test instead."
        )

    def _summary_metadata(self) -> tuple[tuple[str, str], ...]:
        """Left/right metadata pairs shared by both transition shapes."""
        ic: _InformationCriteria = self.information_criteria
        return (
            ("Model", self._comparison_label()),
            ("Log-likelihood", f"{self.llf:.3f}"),
            ("Delay", f"{self.delay}"),
            ("AIC", f"{ic.aic:.3f}"),
            ("Threshold", f"{self.threshold:.4f}"),
            ("BIC", f"{ic.bic:.3f}"),
            ("Observations", f"{self.nobs}"),
            ("HQIC", f"{ic.hqic:.3f}"),
        )

    def _stationarity_note(self) -> str:
        """One line reporting each regime's largest companion root."""
        return (
            f"Regime-wise stationary: {self.is_regimewise_stationary}   "
            f"max |root| lower = {self.lower_stability.max_modulus:.4f}, "
            f"upper = {self.upper_stability.max_modulus:.4f}"
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class _VectorResult:
    """What every fitted multivariate result carries, whatever the family.

    Fourteen fields, and the test for membership is narrow: a field belongs here
    only if it means the same thing for a reduced-form autoregression, a
    fixed-effects panel, and an error-correction model. ``coefficients`` fails
    that test -- for a VECM it is a derived levels representation and for a
    conditional model it does not exist -- so it lives on the families that have
    one rather than here, which is what lets a conditional result be a
    first-class member of this hierarchy instead of a closed one with holes.

    The two prior fields live here rather than on the families because
    shrinkage is orthogonal to specification: any of them can be estimated
    under a prior, and putting the fields on the ancestor is what gave every
    family the Bayesian mode without a line of change to its own body.

    Attributes:
        endog: The sample the model was fitted to.
        names: Variable labels, in the order the columns appear.
        order: Autoregressive order, counted in the family's own convention.
        trend: Deterministic specification.
        sigma_u: Residual covariance with the degrees-of-freedom correction.
        sigma_ml: Residual covariance divided by the effective sample.
        resid: Residuals over the effective sample.
        fittedvalues: One-step conditional means over the effective sample.
        design: The regressor matrix as estimated.
        llf: Gaussian log-likelihood.
        nobs: Effective sample size.
        n_params: Parameters the fit spends, covariance included. Not an
            integer under shrinkage, which is the point: a shrunk model uses
            less freedom than its design has columns and an information
            criterion must charge it for what it used.
        posterior: The posterior covariance when a prior was applied,
            otherwise ``None``. Carried rather than rebuilt because under a
            prior there is nothing to rebuild it from.
        prior_label: What the prior was, for the summary.

    Note:
        Array fields are held as read-only views, so writing through the
        result raises. The view shares memory with the array it was given:
        whoever still holds that array can write to it, and the result then
        shows the change.

    See Also:
        * :class:`~cultivars_engine._internals._mixins._VectorInferenceMixin` --
          reads these fields.
        * :class:`~cultivars_engine._internals._fits._VectorAutoRegressionFit`
          -- the raw record it is assembled from.
        * :class:`~cultivars_engine._internals._results._ErrorCorrectionResult`
          -- adds the error-correction coordinates.
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.VARResult`
          -- a public result built on it.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._results import _VectorResult
        >>> covariance = np.eye(2)
        >>> result = _VectorResult(
        ...     endog=np.zeros((5, 2)),
        ...     names=("x", "y"),
        ...     order=1,
        ...     trend="c",
        ...     sigma_u=covariance,
        ...     sigma_ml=np.eye(2),
        ...     resid=np.zeros((4, 2)),
        ...     fittedvalues=np.zeros((4, 2)),
        ...     design=np.ones((4, 3)),
        ...     llf=-1.0,
        ...     nobs=4,
        ...     n_params=9.0,
        ... )
        >>> result.posterior is None, result.prior_label
        (True, 'none')
        >>> result.sigma_u[0, 0] = 5.0
        Traceback (most recent call last):
        ValueError: assignment destination is read-only
        >>> covariance.flags.writeable, bool(np.shares_memory(covariance, result.sigma_u))
        (True, True)
    """

    endog: npt.NDArray[np.float64]
    """The sample the model was fitted to."""
    names: tuple[str, ...]
    """Variable labels, in the order the columns appear."""
    order: int
    """Autoregressive order, counted in the family's own convention."""
    trend: str
    """Deterministic specification."""
    sigma_u: npt.NDArray[np.float64]
    """Residual covariance with the degrees-of-freedom correction."""
    sigma_ml: npt.NDArray[np.float64]
    """Residual covariance divided by the effective sample."""
    resid: npt.NDArray[np.float64]
    """Residuals over the effective sample."""
    fittedvalues: npt.NDArray[np.float64]
    """One-step conditional means over the effective sample."""
    design: npt.NDArray[np.float64]
    """The regressor matrix as estimated."""
    llf: float
    """Gaussian log-likelihood."""
    nobs: int
    """Effective sample size."""
    n_params: float
    """Parameters the fit spends, covariance included.

    Not an integer under shrinkage, which is the point: a shrunk model uses less
    freedom than its design has columns and an information criterion must charge it
    for what it used.
    """
    posterior: _CoefficientInference | None = None
    """The posterior covariance when a prior was applied, otherwise ``None``.

    Carried rather than rebuilt because under a prior there is nothing to rebuild
    it from.
    """
    prior_label: str = "none"
    """What the prior was, for the summary."""

    def __post_init__(self) -> None:
        """Hold every array field as a read-only view.

        The record is frozen, but a frozen dataclass only stops its fields
        from being rebound: the arrays they name stay writable, so a caller
        who assigns into ``result.resid``, or into a slice an accessor
        returned, would change the result under every later computation. Each
        array is replaced by a view with ``writeable`` off. The view shares
        its memory, so nothing is copied, and the array the estimator built
        stays writable for whoever else holds it. Writing through the result
        raises NumPy's ``ValueError: assignment destination is read-only``;
        ``result.resid.copy()`` is the way to get an array to change.
        """
        for spec in fields(self):
            value = getattr(self, spec.name)
            if isinstance(value, np.ndarray) and value.flags.writeable:
                locked = value.view()
                locked.flags.writeable = False
                object.__setattr__(self, spec.name, locked)


@dataclass(frozen=True, kw_only=True, slots=True)
class _ErrorCorrectionResult(_VectorResult):
    """The coordinates an error-correction model is actually estimated in.

    Shared by the closed and conditional families, which differ in what they can
    propagate and not in how they are parameterized. Everything here reads the
    short-run regression, so all of it is valid for both: the cointegrating
    space, the adjustment loadings, the lagged-difference coefficients, and the
    two tests that restrict them.

    Attributes:
        rank: Cointegrating rank.
        cointegration_trend: The Johansen case the model was estimated under.
        alpha: ``(k_y, r)`` adjustment loadings.
        beta: ``(k_y [+ k_x] [+ 1], r)`` cointegrating vectors.
        gamma: ``(p - 1, k_y, ...)`` coefficients on lagged differences.
        short_run_deterministic: ``(d_s, k_y)`` unrestricted deterministic terms.
        eigenvalues: The squared canonical correlations, descending.

    See Also:
        * :class:`~cultivars_engine._internals._fits._VectorErrorCorrectionFit`
          -- the raw record it is assembled from.
        * :class:`~cultivars.multivariate.reduced_form.error_correction.VECMResult`
          -- the closed family.
        * :class:`~cultivars.multivariate.reduced_form.error_correction.VECMXResult`
          -- the conditional family.
    """

    rank: int
    """Cointegrating rank."""
    cointegration_trend: CointegrationTrend
    """The Johansen case the model was estimated under."""
    alpha: npt.NDArray[np.float64]
    """``(k_y, r)`` adjustment loadings."""
    beta: npt.NDArray[np.float64]
    """``(k_y [+ k_x] [+ 1], r)`` cointegrating vectors."""
    gamma: npt.NDArray[np.float64]
    """``(p - 1, k_y, ...)`` coefficients on lagged differences."""
    short_run_deterministic: npt.NDArray[np.float64]
    """``(d_s, k_y)`` unrestricted deterministic terms."""
    eigenvalues: npt.NDArray[np.float64]
    """The squared canonical correlations, descending."""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _VectorObservedRegimeResult(_SummaryMixin, _ComparisonMixin):
    """What every fitted observed-regime vector autoregression reports.

    The multivariate counterpart of :class:`_ObservedRegimeResult`: two full
    coefficient stacks, the transition variable they are indexed by, and the
    split point between them. Subclasses supply the regime weight and the
    per-regime innovation covariance -- the two things an abrupt and a smooth
    transition genuinely do differently.

    What this base deliberately is *not* is a :class:`_VectorResult` with the
    propagation surface. A regime model has no single coefficient stack, no
    single companion matrix, and no single moving-average representation, so
    every propagation question must name a regime, and the linear answer it
    gets holds the regime frozen: it is the response *within* that regime,
    valid to the extent the shock does not itself move the transition
    variable across the split. The honest nonlinear objects -- generalized
    impulse responses averaged over histories and simulated paths, Koop-
    Pesaran-Potter (1996) -- are simulation-based and belong to a later
    inference layer; nothing here pretends to be them.

    Attributes:
        endog: The full observed panel.
        names: Variable labels, in column order.
        order: Autoregressive order within each regime.
        trend: Deterministic specification.
        delay: Delay of the transition variable.
        threshold: The regime split point, in the transition variable's units.
        threshold_name: The transition variable's label -- a variable name
            when self-exciting, ``"external"`` otherwise.
        threshold_values: The *delayed* transition variable :math:`z_t`, aligned
            with ``resid``; what the regime weight is evaluated on.
        transition_series: The raw transition series, aligned with ``endog``
            -- the column of ``endog`` when self-exciting, the external
            variable otherwise. Carried because a forecast needs the last
            ``delay`` raw values, which the delayed alignment cannot supply.
        lower_coefficients: ``(p, k, k)`` lag stack of the lower regime.
        upper_coefficients: ``(p, k, k)`` lag stack of the upper regime.
        lower_deterministic: Lower-regime deterministic coefficients.
        upper_deterministic: Upper-regime deterministic coefficients.
        resid: Residuals over the effective sample.
        fittedvalues: One-step conditional means over the effective sample.
        llf: Gaussian log-likelihood at the optimum.
        nobs: Effective sample size after trimming for lags and delay.
        n_params: Free parameters, covariances and transition included.

    See Also:
        * :class:`~cultivars.multivariate.nonlinear.threshold.TVARResult` -- an
          abrupt split.
        * :class:`~cultivars.multivariate.nonlinear.smooth_transition.STVARResult`
          -- a continuous transition.
        * :class:`~cultivars_engine._internals._results._ObservedRegimeResult`
          -- the univariate counterpart.
        * :class:`~cultivars_engine._internals._results._RegimeSystemResult` --
          one regime as a closed linear system.

    Example:
        A family supplies the regime weight and the covariance a regime
        propagates. The first forecast step reads the last observation of
        the transition variable, which is above the split, so it is the
        upper regime's map; the second reads the first forecast:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._results import _VectorObservedRegimeResult
        >>> @dataclass(frozen=True, kw_only=True, slots=True, repr=False)
        ... class Result(_VectorObservedRegimeResult):
        ...     sigma_u: np.ndarray
        ...
        ...     @property
        ...     def regime_weight(self):
        ...         return self._weight_at(self.threshold_values)
        ...
        ...     def _weight_at(self, values):
        ...         return (np.asarray(values) > self.threshold).astype(float)
        ...
        ...     def _regime_sigma(self, regime):
        ...         return self.sigma_u
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(title="t", metadata=(), columns=("",), rows=())
        >>> lower = np.array([[[0.5, 0.0], [0.2, 0.3]]])
        >>> upper = np.array([[[0.1, 0.0], [0.0, 0.1]]])
        >>> endog = np.array([[0.0, 0.0], [1.0, 0.5], [-0.5, 0.2], [0.8, -0.1]])
        >>> result = Result(
        ...     endog=endog,
        ...     names=("x", "y"),
        ...     order=1,
        ...     trend="c",
        ...     delay=1,
        ...     threshold=0.0,
        ...     threshold_name="x",
        ...     threshold_values=endog[:-1, 0],
        ...     transition_series=endog[:, 0],
        ...     lower_coefficients=lower,
        ...     upper_coefficients=upper,
        ...     lower_deterministic=np.array([[1.0, 0.0]]),
        ...     upper_deterministic=np.array([[-1.0, 0.0]]),
        ...     resid=np.zeros((3, 2)),
        ...     fittedvalues=np.zeros((3, 2)),
        ...     llf=-9.0,
        ...     nobs=3,
        ...     n_params=15.0,
        ...     sigma_u=np.array([[1.0, 0.5], [0.5, 2.0]]),
        ... )
        >>> result.regime_weight.tolist(), result.is_regimewise_stationary
        ([0.0, 1.0, 0.0], True)
        >>> forecast = result.forecast(2)
        >>> first = np.array([-1.0, 0.0]) + upper[0] @ endog[-1]
        >>> second = np.array([1.0, 0.0]) + lower[0] @ first
        >>> bool(np.allclose(forecast, [first, second]))
        True
        >>> bool(np.allclose(result.ma_representation(2, regime="lower")[2], lower[0] @ lower[0]))
        True
        >>> result.equation("y", regime="lower")
        {'const': 0.0, 'x.L1': 0.2, 'y.L1': 0.3}
        >>> result.irf(2, regime="middle")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: regime must be one of ...
    """

    endog: npt.NDArray[np.float64]
    """The full observed panel."""
    names: tuple[str, ...]
    """Variable labels, in column order."""
    order: int
    """Autoregressive order within each regime."""
    trend: str
    """Deterministic specification."""
    delay: int
    """Delay of the transition variable."""
    threshold: float
    """The regime split point, in the transition variable's units."""
    threshold_name: str
    """The transition variable's label.

    A variable name when self-exciting, ``"external"`` otherwise.
    """
    threshold_values: npt.NDArray[np.float64]
    """The *delayed* transition variable :math:`z_t`, aligned with ``resid``.

    What the regime weight is evaluated on.
    """
    transition_series: npt.NDArray[np.float64]
    """The raw transition series, aligned with ``endog``.

    The column of ``endog`` when self-exciting, the external variable
    otherwise. Carried because a forecast
    needs the last ``delay`` raw values, which the delayed alignment cannot supply.
    """
    lower_coefficients: npt.NDArray[np.float64]
    """``(p, k, k)`` lag stack of the lower regime."""
    upper_coefficients: npt.NDArray[np.float64]
    """``(p, k, k)`` lag stack of the upper regime."""
    lower_deterministic: npt.NDArray[np.float64]
    """Lower-regime deterministic coefficients."""
    upper_deterministic: npt.NDArray[np.float64]
    """Upper-regime deterministic coefficients."""
    resid: npt.NDArray[np.float64]
    """Residuals over the effective sample."""
    fittedvalues: npt.NDArray[np.float64]
    """One-step conditional means over the effective sample."""
    llf: float
    """Gaussian log-likelihood at the optimum."""
    nobs: int
    """Effective sample size after trimming for lags and delay."""
    n_params: float
    """Free parameters, covariances and transition included."""

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables.

        The length of ``names``.
        """
        return len(self.names)

    @property
    def regime_weight(self) -> npt.NDArray[np.float64]:
        """Weight on the upper regime at each observation, in ``[0, 1]``.

        Returns:
            An array of length ``nobs``.

        Raises:
            NotImplementedError: If the concrete result does not define one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define regime_weight to describe its transition."
        )

    def _weight_at(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The regime weight evaluated at arbitrary transition-variable values.

        Args:
            values: Transition-variable values.

        Returns:
            Weights in ``[0, 1]``, one per value.

        Raises:
            NotImplementedError: If the concrete result does not define one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define _weight_at to be forecastable."
        )

    def _regime_sigma(self, regime: Regime) -> npt.NDArray[np.float64]:
        """The innovation covariance the named regime propagates.

        Args:
            regime: ``"lower"`` or ``"upper"``.

        Returns:
            A ``(k, k)`` covariance.

        Raises:
            NotImplementedError: If the concrete result does not define one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define _regime_sigma to orthogonalize."
        )

    def _regime_stack(self, regime: Regime) -> npt.NDArray[np.float64]:
        """The named regime's lag stack, after validating the name.

        Args:
            regime: ``"lower"`` or ``"upper"``.

        Returns:
            That regime's ``(p, k, k)`` lag stack.

        Raises:
            SpecificationError: If the name is not one of the two regimes.
        """
        choice = _validate_choice(regime, Regime, "regime")
        return self.lower_coefficients if choice == "lower" else self.upper_coefficients

    @property
    def upper_fraction(self) -> float:
        """Share of the effective sample carried by the upper regime.

        The exact proportion above the split for a hard threshold; the mean
        transition weight for a smooth one.
        """
        return float(np.mean(self.regime_weight))

    @property
    def lower_stability(self) -> _StabilityAssessment:
        """Companion-eigenvalue verdict for the lower regime's lag stack."""
        return _StabilityAssessment.assess_stability(self.lower_coefficients)

    @property
    def upper_stability(self) -> _StabilityAssessment:
        """Companion-eigenvalue verdict for the upper regime's lag stack."""
        return _StabilityAssessment.assess_stability(self.upper_coefficients)

    @property
    def is_regimewise_stationary(self) -> bool:
        """Whether *both* regimes are stationary read as linear systems.

        Sufficient for global stationarity of the nonlinear process, but not
        necessary: a model whose inner regime is explosive and whose outer
        regime contracts is globally stationary, because excursions are
        pulled back. A ``False`` here is a prompt to inspect the regimes
        individually, not a verdict that the process explodes.
        """
        return self.lower_stability.is_stable and self.upper_stability.is_stable

    def ma_representation(self, horizon: int = 20, *, regime: Regime) -> npt.NDArray[np.float64]:
        r"""Moving-average matrices of one regime, held frozen.

        Args:
            horizon: Largest lead to return.
            regime: Which regime's dynamics to propagate.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` with :math:`\Psi_0 = I`.

        Raises:
            SpecificationError: If ``horizon`` is negative or the regime name
                is unknown.
        """
        if horizon < 0:
            raise SpecificationError(f"horizon must be non-negative; got {horizon}.")
        stack = self._regime_stack(regime)
        k, p = self.k_endog, self.order
        out = np.empty((horizon + 1, k, k), dtype=np.float64)
        selector = np.zeros((k, k * p), dtype=np.float64)
        selector[:, :k] = np.eye(k)
        power = np.eye(k * p, dtype=np.float64)
        companion = _companion_matrix(stack)
        for h in range(horizon + 1):
            out[h] = selector @ power @ selector.T
            power = power @ companion
        return out

    def irf(
        self,
        horizon: int = 20,
        *,
        regime: Regime,
        orthogonalized: bool = True,
        cumulative: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Impulse responses within one regime, held frozen.

        Two declarations are being made at once here, and both are named in
        the signature rather than defaulted out of sight. Freezing the regime
        is a *linearization*: the response is exact only while the shock does
        not push the transition variable across the split, so read it as
        "the dynamics prevailing in this regime", not as the response of the
        nonlinear process -- that object requires simulation over histories
        (Koop-Pesaran-Potter 1996) and is deliberately not faked here.
        Orthogonalization is the same recursive identifying restriction it is
        for a linear VAR, applied with this regime's own Cholesky factor.

        Args:
            horizon: Largest lead to return.
            regime: Which regime's dynamics to propagate.
            orthogonalized: Rotate by the regime's Cholesky factor; the
                ordering of ``names`` is then an identifying assumption.
            cumulative: Return running sums.

        Returns:
            An array of shape ``(horizon + 1, k, k)``; entry ``[h, i, j]`` is
            the response of variable :math:`i` at lead :math:`h` to shock :math:`j`.
        """
        psi = self.ma_representation(horizon, regime=regime)
        out = psi @ np.linalg.cholesky(self._regime_sigma(regime)) if orthogonalized else psi
        return np.cumsum(out, axis=0) if cumulative else out

    def fevd(self, horizon: int = 20, *, regime: Regime) -> npt.NDArray[np.float64]:
        """Forecast-error variance decomposition within one regime, held frozen.

        Args:
            horizon: Largest lead to return.
            regime: Which regime's dynamics and covariance to read.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` whose rows sum to one.
            Inherits both caveats of ``irf``: the regime is frozen and the
            ordering of ``names`` is an identifying assumption.
        """
        theta = self.irf(horizon, regime=regime, orthogonalized=True)
        contribution = np.cumsum(theta**2, axis=0)
        return contribution / contribution.sum(axis=2, keepdims=True)

    def forecast(
        self, steps: int = 1, *, transition_future: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.float64]:
        """Iterate the fitted skeleton forward, blending regimes as it goes.

        At each step the transition weight is evaluated on the path itself --
        the forecast re-enters the transition variable when the model is
        self-exciting -- and the two regimes' one-step maps are blended by
        that weight. This is the *skeleton* forecast: exact at one step, and
        an approximation beyond, because for a nonlinear model the multi-step
        conditional mean averages the transition over future shocks rather
        than evaluating it at the mean path. The gap is small when the path
        stays clear of the threshold and largest on top of it; a simulation-
        based conditional mean belongs to a later inference layer.

        Args:
            steps: Forecast horizon, at least one.
            transition_future: Future values of an *external* transition
                variable, at least ``steps - delay + 1`` of them when
                ``steps > delay``. Ignored for a self-exciting model, which
                generates its own transition path; required for an external
                one that must see past its observed history, refused rather
                than extrapolated otherwise.

        Returns:
            An array of shape ``(steps, k)``.

        Raises:
            SpecificationError: If ``steps`` is less than one, or an external
                transition path is needed and not supplied.
        """
        if steps < 1:
            raise SpecificationError(f"steps must be at least 1; got {steps}.")
        k, p, d, n = self.k_endog, self.order, self.delay, self.endog.shape[0]
        self_exciting = self.threshold_name in self.names
        column = self.names.index(self.threshold_name) if self_exciting else -1
        future = (
            None
            if transition_future is None
            else np.atleast_1d(np.asarray(transition_future, dtype=np.float64))
        )
        if not self_exciting and steps > d:
            needed = steps - d
            if future is None:
                raise SpecificationError(
                    "the transition variable is external, so forecasting "
                    f"{steps} steps needs its future path beyond the observed "
                    f"history: pass transition_future with at least {needed} "
                    "values. This model holds no process for the transition "
                    "variable and will not extrapolate one."
                )
            if future.shape[0] < needed:
                raise SpecificationError(
                    f"transition_future has {future.shape[0]} values but "
                    f"forecasting {steps} steps at delay {d} needs at least "
                    f"{needed}."
                )
        det = _deterministic_columns(self.trend, steps, start=n + 1)
        history = [self.endog[n - i - 1] for i in range(p)]
        out = np.empty((steps, k), dtype=np.float64)
        for h in range(steps):
            back = h - d
            if back < 0:
                z = float(self.transition_series[n + back])
            elif self_exciting:
                z = float(out[back, column])
            else:
                assert future is not None
                z = float(future[back])
            w = float(self._weight_at(np.asarray([z]))[0])
            lower = (
                det[h] @ self.lower_deterministic
                if self.lower_deterministic.shape[0]
                else np.zeros(k, dtype=np.float64)
            )
            upper = (
                det[h] @ self.upper_deterministic
                if self.upper_deterministic.shape[0]
                else np.zeros(k, dtype=np.float64)
            )
            for i in range(p):
                lower = lower + self.lower_coefficients[i] @ history[i]
                upper = upper + self.upper_coefficients[i] @ history[i]
            point = (1.0 - w) * lower + w * upper
            out[h] = point
            history = [point, *history[: p - 1]] if p else []
        return out

    def equation(self, name: str, *, regime: Regime) -> dict[str, float]:
        """One equation of one regime, keyed by regressor.

        Args:
            name: An endogenous variable.
            regime: Which regime's coefficients to read.

        Returns:
            Deterministic terms, then endogenous lags, in design order.

        Raises:
            SpecificationError: If the variable or regime is unknown.
        """
        if name not in self.names:
            raise SpecificationError(f"unknown variable {name!r}; expected one of {self.names}.")
        choice = _validate_choice(regime, Regime, "regime")
        stack = self._regime_stack(choice)
        deterministic = self.lower_deterministic if choice == "lower" else self.upper_deterministic
        row = self.names.index(name)
        out: dict[str, float] = {}
        labels = (["const"] if self.trend in ("c", "ct") else []) + (
            ["trend"] if self.trend == "ct" else []
        )
        for j, label in enumerate(labels):
            out[label] = float(deterministic[j, row])
        for lag in range(self.order):
            for j, source in enumerate(self.names):
                out[f"{source}.L{lag + 1}"] = float(stack[lag][row, j])
        return out

    def likelihood_ratio_test(self, unrestricted: _ComparisonMixin) -> _LikelihoodRatioTest:
        """Refuse the test: the threshold is unidentified under the null.

        Args:
            unrestricted: Ignored.

        Returns:
            Never returns.

        Raises:
            SpecificationError: Always. Under linearity the threshold, the
                delay, and any transition speed drop out of the likelihood
                entirely, so the likelihood ratio has no chi-squared limit --
                the Davies problem. The correct procedure is a bootstrap or a
                supremum-type test (Hansen 1996), and returning a well-formed
                and wrong p-value here would be worse than declining.
        """
        raise SpecificationError(
            "a chi-squared likelihood-ratio test is not valid for observed-regime "
            "vector autoregressions: the threshold and delay are not identified "
            "under the null of linearity, so the statistic has a non-standard "
            "distribution. Use a bootstrap or a supremum-type test instead."
        )

    def _stationarity_note(self) -> str:
        """One line reporting each regime's largest companion root."""
        return (
            f"Regime-wise stationary: {self.is_regimewise_stationary}   "
            f"max |root| lower = {self.lower_stability.max_modulus:.4f}, "
            f"upper = {self.upper_stability.max_modulus:.4f}"
        )

    def _regime_conditional_note(self) -> str:
        """The one caveat every propagation method here carries."""
        return (
            "irf(), fevd(), and ma_representation() are regime-conditional: each "
            "freezes one regime's dynamics, which linearizes the model and is "
            "exact only while the shock does not move the transition variable "
            "across the split. Orthogonalized responses additionally impose the "
            "recursive ordering of names, an identifying assumption this reduced "
            "form has not declared."
        )

    def _summary_metadata(self) -> tuple[tuple[str, str], ...]:
        """Left/right metadata pairs shared by both transition shapes."""
        ic: _InformationCriteria = self.information_criteria
        return (
            ("Model", self._comparison_label()),
            ("Log-likelihood", f"{self.llf:.3f}"),
            ("Variables", f"{self.k_endog}"),
            ("AIC", f"{ic.aic:.3f}"),
            ("Threshold", f"{self.threshold:.4f}"),
            ("BIC", f"{ic.bic:.3f}"),
            ("Transition variable", f"{self.threshold_name}.L{self.delay}"),
            ("HQIC", f"{ic.hqic:.3f}"),
            ("Observations", f"{self.nobs}"),
            ("Trend", self.trend),
        )

    def _own_lag_rows(self) -> tuple[tuple[str, ...], ...]:
        """Per-variable first-own-lag coefficients, one row per equation.

        The full stacks are ``k * k * p`` numbers per regime and belong in
        ``lower_coefficients`` / ``upper_coefficients`` or
        ``equation``, not in a summary table; the own first lag is the
        one coefficient per equation a reader scans to see how the regimes
        differ.

        Returns:
            One ``(name, lower, upper)`` row of formatted cells per variable.
        """
        return tuple(
            (
                name,
                f"{self.lower_coefficients[0][i, i]:.4f}",
                f"{self.upper_coefficients[0][i, i]:.4f}",
            )
            for i, name in enumerate(self.names)
        )


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _RegimeSystemResult:
    """One regime of a fitted regime model, dressed as a closed linear system.

    The interchange view of the regime families, on the pattern
    :class:`~cultivars_engine._internals._levels._ConditionalLevels` set for
    the global model: a public result produces it, the identification layer
    consumes it, and users receive it without ever constructing it. Conditional
    on its regime the model is a linear VAR, and this view exposes exactly the
    closed-system surface an identification model reads -- labels,
    coefficients, an innovation covariance, residuals, and a moving-average
    representation -- so it passes anywhere a fitted VAR result passes as an
    identification source.

    Two honesty notes on the statistical members. ``nobs`` is the *expected*
    number of periods governed by this regime -- the sum of its weights, a
    float, because under a latent chain no date belongs to a regime with
    certainty. ``resid`` is the full-sample residuals under this regime's
    parameters, weighted by the square root of the regime weights and scaled
    so their second moment matches ``sigma_u``; a scheme that only reads
    the covariance (recursive, long-run, short-run) is unaffected, while a
    scheme that reads residual moments directly is consuming a
    weight-averaged object and should be interpreted accordingly.

    Attributes:
        index: This regime's label under the producing fit's convention.
        names: Variable labels, in column order.
        order: Autoregressive order.
        trend: Deterministic specification.
        coefficients: ``(p, k, k)`` lag stack of this regime.
        deterministic: This regime's deterministic coefficients.
        sigma_u: This regime's innovation covariance.
        resid: Probability-weighted residuals, aligned with the effective
            sample.
        weight: This regime's weights -- smoothed probabilities for a
            latent chain -- one per effective row.
        nobs: Expected periods governed by this regime.

    See Also:
        * :class:`~cultivars.multivariate.regime_switching.markov_switching.RegimeSystemResult`
          -- the public name of this class.
        * :mod:`~cultivars.multivariate.regime_switching.markov_switching` --
          whose results build one per regime, through their ``regime`` method.
        * :class:`~cultivars_engine._core._protocols.ClosedSystemResult` -- the
          protocol this record satisfies.

    Example:
        The record is built by hand here. It satisfies the closed-system
        protocol an identification scheme reads, and its moving-average
        matrices are powers of the lag matrix:

        >>> import numpy as np
        >>> from cultivars_engine._core._protocols import ClosedSystemResult
        >>> from cultivars_engine._internals._results import _RegimeSystemResult
        >>> lag = np.array([[0.5, 0.0], [0.2, 0.3]])
        >>> regime = _RegimeSystemResult(
        ...     index=0,
        ...     names=("x", "y"),
        ...     order=1,
        ...     trend="c",
        ...     coefficients=lag[None],
        ...     deterministic=np.zeros((1, 2)),
        ...     sigma_u=np.eye(2),
        ...     resid=np.zeros((3, 2)),
        ...     weight=np.array([0.9, 0.8, 0.1]),
        ...     nobs=1.8,
        ... )
        >>> isinstance(regime, ClosedSystemResult), regime.is_stable, regime.k_endog
        (True, True, 2)
        >>> bool(np.allclose(regime.ma_representation(3)[3], np.linalg.matrix_power(lag, 3)))
        True
    """

    index: int
    """This regime's label under the producing fit's convention."""
    names: tuple[str, ...]
    """Variable labels, in column order."""
    order: int
    """Autoregressive order."""
    trend: str
    """Deterministic specification."""
    coefficients: npt.NDArray[np.float64] = field(repr=False)
    """``(p, k, k)`` lag stack of this regime."""
    deterministic: npt.NDArray[np.float64] = field(repr=False)
    """This regime's deterministic coefficients."""
    sigma_u: npt.NDArray[np.float64] = field(repr=False)
    """This regime's innovation covariance."""
    resid: npt.NDArray[np.float64] = field(repr=False)
    """Probability-weighted residuals, aligned with the effective sample."""
    weight: npt.NDArray[np.float64] = field(repr=False)
    """This regime's weights, one per effective row.

    Smoothed probabilities for a latent chain.
    """
    nobs: float
    """Expected periods governed by this regime."""

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables.

        The length of ``names``.
        """
        return len(self.names)

    def stability_check(self) -> _StabilityAssessment:
        """Companion-eigenvalue verdict for this regime's lag stack."""
        return _StabilityAssessment.assess_stability(self.coefficients)

    @property
    def is_stable(self) -> bool:
        """Whether this regime, read as a linear VAR, is stable.

        The ``is_stable`` field of ``stability_check()``.
        """
        return self.stability_check().is_stable

    def ma_representation(self, horizon: int = 20) -> npt.NDArray[np.float64]:
        r"""Moving-average matrices of this regime, held frozen.

        Args:
            horizon: Largest lead to return.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` with :math:`\Psi_0 = I`.

        Raises:
            SpecificationError: If ``horizon`` is negative.
        """
        if horizon < 0:
            raise SpecificationError(f"horizon must be non-negative; got {horizon}.")
        k, p = self.k_endog, self.order
        out = np.empty((horizon + 1, k, k), dtype=np.float64)
        if p == 0:
            out[:] = 0.0
            out[0] = np.eye(k)
            return out
        selector = np.zeros((k, k * p), dtype=np.float64)
        selector[:, :k] = np.eye(k)
        power = np.eye(k * p, dtype=np.float64)
        companion = _companion_matrix(self.coefficients)
        for h in range(horizon + 1):
            out[h] = selector @ power @ selector.T
            power = power @ companion
        return out


class _VectorPosteriorDrawsResult(_SummaryMixin, _ConvergenceMixin, _ReplicationMixin):
    """What every fitted Bayesian VAR with retained ``(B, Sigma)`` draws reports.

    The shared propagation surface of the conjugate family: point summaries
    are posterior means, and every method that propagates -- impulse
    responses, the predictive -- propagates draw by draw, so its bands are
    the posterior of the propagated object rather than the propagation of a
    point. Concrete results add what distinguishes their posteriors: the
    conjugate model its marginal likelihood, the hierarchical model its
    hyperparameter draws, the Student-t model its tail draws, the
    stochastic-volatility model its volatility paths.

    Deliberately absent everywhere in the family: ``llf``, ``n_params``,
    information criteria. A posterior has none of them.

    Attributes:
        endog: The observed panel.
        names: Variable labels, in column order.
        order: Autoregressive order.
        trend: Deterministic specification.
        coefficients: ``(p, k, k)`` lag stack at the posterior mean.
        deterministic: ``(n_det, k)`` deterministic block at the posterior
            mean.
        beta_mean: ``(w, k)`` full posterior mean coefficient matrix.
        sigma_u: ``(k, k)`` posterior mean innovation covariance -- for a
            heteroskedastic member, the covariance its own docstring names.
        beta_draws: ``(S, w, k)`` coefficient draws.
        sigma_draws: ``(S, k, k)`` covariance draws, one per kept draw.
        resid: Residuals at the posterior mean.
        fittedvalues: One-step means at the posterior mean.
        nobs: Effective sample size.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.bayesian.BVARResult` -- the
          conjugate member.
        * :class:`~cultivars_engine._internals._mixins._ReplicationMixin` --
          supplies the replications and ``simulate``.
        * :class:`~cultivars_engine._internals._mixins._ConvergenceMixin` --
          supplies ``convergence``.
        * :class:`~cultivars_engine._internals._fits._VectorConjugateFit` -- one
          of the raw records it is assembled from.

    Example:
        The base declares the fields and a family makes them a dataclass.
        Two hundred draws around a known lag matrix:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._results import _VectorPosteriorDrawsResult
        >>> @dataclass(frozen=True, kw_only=True, repr=False)
        ... class Result(_VectorPosteriorDrawsResult):
        ...     endog: np.ndarray
        ...     names: tuple
        ...     order: int
        ...     trend: str
        ...     coefficients: np.ndarray
        ...     deterministic: np.ndarray
        ...     beta_mean: np.ndarray
        ...     sigma_u: np.ndarray
        ...     beta_draws: np.ndarray
        ...     sigma_draws: np.ndarray
        ...     resid: np.ndarray
        ...     fittedvalues: np.ndarray
        ...     nobs: int
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(title="t", metadata=(), columns=("",), rows=())
        >>> rng = np.random.default_rng(0)
        >>> lag = np.array([[0.5, 0.0], [0.4, 0.3]])
        >>> beta = np.zeros((200, 3, 2))
        >>> beta[:, 1:] = lag.T + 0.05 * rng.standard_normal((200, 2, 2))
        >>> sigma = np.tile(np.array([[1.0, 0.5], [0.5, 2.0]]), (200, 1, 1))
        >>> mean = beta.mean(axis=0)
        >>> result = Result(
        ...     endog=rng.standard_normal((30, 2)),
        ...     names=("x", "y"),
        ...     order=1,
        ...     trend="c",
        ...     coefficients=mean[1:].T[None],
        ...     deterministic=mean[:1],
        ...     beta_mean=mean,
        ...     sigma_u=sigma.mean(axis=0),
        ...     beta_draws=beta,
        ...     sigma_draws=sigma,
        ...     resid=np.zeros((29, 2)),
        ...     fittedvalues=np.zeros((29, 2)),
        ...     nobs=29,
        ... )
        >>> result.n_kept, result.stable_share
        (200, 1.0)
        >>> low, centre, high = result.credible_interval("y", "x.L1")
        >>> bool(low < 0.4 < high), bool(np.isclose(centre, beta[:, 1, 1].mean()))
        (True, True)
        >>> bands = result.irf_bands(4)
        >>> bands.shape, bool(np.allclose(bands[..., 1], result.irf(4)))
        ((5, 2, 2, 3), True)
        >>> result.forecast(3, seed=0).shape, result.forecast_paths(3, seed=0).shape
        ((3, 2, 3), (200, 3, 2))
    """

    endog: npt.NDArray[np.float64]
    """The observed panel."""
    names: tuple[str, ...]
    """Variable labels, in column order."""
    order: int
    """Autoregressive order."""
    trend: str
    """Deterministic specification."""
    coefficients: npt.NDArray[np.float64]
    """``(p, k, k)`` lag stack at the posterior mean."""
    deterministic: npt.NDArray[np.float64]
    """``(n_det, k)`` deterministic block at the posterior mean."""
    beta_mean: npt.NDArray[np.float64]
    """``(w, k)`` full posterior mean coefficient matrix."""
    sigma_u: npt.NDArray[np.float64]
    """``(k, k)`` posterior mean innovation covariance.

    For a heteroskedastic member, the covariance its own docstring names.
    """
    beta_draws: npt.NDArray[np.float64]
    """``(S, w, k)`` coefficient draws."""
    sigma_draws: npt.NDArray[np.float64]
    """``(S, k, k)`` covariance draws, one per kept draw."""
    resid: npt.NDArray[np.float64]
    """Residuals at the posterior mean."""
    fittedvalues: npt.NDArray[np.float64]
    """One-step means at the posterior mean."""
    nobs: int
    """Effective sample size."""

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables.

        The length of ``names``.
        """
        return len(self.names)

    @property
    def n_kept(self) -> int:
        """Posterior draws retained.

        Every sampler that returns this record keeps
        ``ceil((n_draws - n_burn) / thin)`` draws, computed as
        ``(n_draws - n_burn + thin - 1) // thin``: the first iteration after
        burn-in is always kept and every ``thin``-th one after it, so a
        remainder rounds the count up, not down. The ``fit`` docstrings refer
        here instead of restating the rule.
        """
        return int(self.beta_draws.shape[0])

    def ma_representation(self, horizon: int = 20) -> npt.NDArray[np.float64]:
        r"""Moving-average matrices at the posterior-mean coefficients.

        The member that completes the closed-system surface: with it, a
        posterior result passes wherever a fitted VAR passes as the source of
        a spillover table, a spectral view, or an identification scheme, each
        of which reads the reduced form at a point.

        The matrices are those of ``coefficients``, the lag stack at the
        posterior mean. They are not the posterior mean of the moving-average
        matrices: :math:`\Psi_h` is a polynomial of degree :math:`h` in the
        lag matrices, so the mean of the matrices and the matrices of the mean
        differ at every lead past the first. The posterior of a response is
        read from the draws, not from this method.

        Args:
            horizon: Largest lead to return.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` with :math:`\Psi_0 = I`.

        Raises:
            SpecificationError: If ``horizon`` is not a non-negative integer.
        """
        horizon = _validate_order(horizon, "horizon", minimum=0)
        return _moving_average_from_stack(self.coefficients, horizon + 1)

    @property
    def _n_deterministic(self) -> int:
        """Deterministic columns per equation."""
        return {"n": 0, "c": 1, "ct": 2}[self.trend]

    def _regressor_labels(self) -> tuple[str, ...]:
        """Per-equation regressor labels, in design order."""
        det = ("const", "trend")[: self._n_deterministic]
        lags = tuple(f"{source}.L{lag + 1}" for lag in range(self.order) for source in self.names)
        return (*det, *lags)

    def credible_interval(self, equation: str, regressor: str) -> npt.NDArray[np.float64]:
        """One coefficient's posterior summary: 16th percentile, mean, 84th.

        Args:
            equation: An endogenous variable.
            regressor: A per-equation regressor label -- ``"const"``,
                ``"trend"``, or ``"{name}.L{lag}"``.

        Returns:
            A ``(3,)`` array ``(low, mean, high)``.

        Raises:
            SpecificationError: If the equation or regressor is unknown.
        """
        if equation not in self.names:
            raise SpecificationError(
                f"unknown variable {equation!r}; expected one of {self.names}."
            )
        labels = self._regressor_labels()
        if regressor not in labels:
            raise SpecificationError(f"unknown regressor {regressor!r}; expected one of {labels}.")
        draws = self.beta_draws[:, labels.index(regressor), self.names.index(equation)]
        return np.array(
            [float(np.quantile(draws, 0.16)), float(draws.mean()), float(np.quantile(draws, 0.84))]
        )

    def _stack_of(self, beta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Slice one ``(w, k)`` draw into its ``(p, k, k)`` lag stack.

        Args:
            beta: One coefficient draw, design columns by equations, with the
                deterministic rows first.

        Returns:
            The lag matrices ``A_1, ..., A_p`` of that draw, each transposed
            so that rows are equations; an empty stack when the order is zero.
        """
        k, offset = self.k_endog, self._n_deterministic
        if not self.order:
            return np.zeros((0, k, k))
        return np.stack(
            [beta[offset + lag * k : offset + (lag + 1) * k].T for lag in range(self.order)]
        )

    def _resolve_subset(self, chosen: Sequence[str] | None, label: str) -> npt.NDArray[np.intp]:
        """Column indices for a subset of variables, all of them when omitted.

        Args:
            chosen: Variable names to keep, in the order given.
            label: Argument name, for error messages.

        Returns:
            Index array into ``names``.

        Raises:
            SpecificationError: If a name is unknown.
        """
        if chosen is None:
            return np.arange(self.k_endog)
        for name in chosen:
            if name not in self.names:
                raise SpecificationError(
                    f"unknown variable {name!r} in {label}; expected names from {self.names}."
                )
        return np.asarray([self.names.index(name) for name in chosen], dtype=np.intp)

    def _irf_draws(
        self,
        horizon: int,
        *,
        orthogonalized: bool,
        response_index: npt.NDArray[np.intp] | None = None,
        shock_index: npt.NDArray[np.intp] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Impulse responses of every retained draw.

        Propagation runs the moving-average recursion ``Psi_h = sum_l A_l
        Psi_{h-l}`` directly on the ``(k, k)`` lag matrices rather than
        powering the ``(kp, kp)`` companion -- identical numbers, and the
        difference between seconds and an hour for a hundred-variable
        monthly system. Each draw's full response is computed and only the
        requested block stored, so subsetting bounds the memory of the
        returned array without changing any number in it.

        Args:
            horizon: Largest horizon; responses run from zero to it.
            orthogonalized: Whether each draw's responses are to its own Cholesky
                shocks, and not to unit innovations.
            response_index: Positions of the responding variables to keep; all
                when ``None``.
            shock_index: Positions of the shocks to keep; all when ``None``.

        Returns:
            ``(S, horizon + 1, len(response_index), len(shock_index))``.
        """
        if horizon < 0:
            raise SpecificationError(f"horizon must be non-negative; got {horizon}.")
        k, p, n_kept = self.k_endog, self.order, self.n_kept
        rows = np.arange(k) if response_index is None else response_index
        columns = np.arange(k) if shock_index is None else shock_index
        out = np.empty((n_kept, horizon + 1, rows.size, columns.size))
        for s in range(n_kept):
            stack = self._stack_of(self.beta_draws[s])
            psi = np.empty((horizon + 1, k, k))
            psi[0] = np.eye(k)
            for h in range(1, horizon + 1):
                step = np.zeros((k, k))
                for lag in range(1, min(h, p) + 1):
                    step += stack[lag - 1] @ psi[h - lag]
                psi[h] = step
            full = psi @ np.linalg.cholesky(self.sigma_draws[s]) if orthogonalized else psi
            out[s] = full[:, rows[:, None], columns[None, :]]
        return out

    def irf(
        self,
        horizon: int = 20,
        *,
        orthogonalized: bool = True,
        cumulative: bool = False,
        shocks: Sequence[str] | None = None,
        responses: Sequence[str] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Posterior mean impulse responses.

        The mean of each draw's response, not the response of the mean draw
        -- the distinction matters because propagation is nonlinear in the
        coefficients. Orthogonalization applies each draw's own Cholesky
        factor, so the ordering of ``names`` is an identifying assumption,
        as for any recursive scheme.

        Args:
            horizon: Largest lead to return.
            orthogonalized: Rotate each draw by its own Cholesky factor.
            cumulative: Return running sums.
            shocks: Shock variables to keep, in the order given; all when
                omitted. Subsetting changes what is stored, not what is
                computed, so it bounds memory for large systems.
            responses: Responding variables to keep; all when omitted.

        Returns:
            An array of shape ``(horizon + 1, n_responses, n_shocks)``;
            entry ``[h, i, j]`` is the response of variable :math:`i` at lead
            :math:`h` to shock :math:`j`.

        Raises:
            SpecificationError: If ``horizon`` is negative or a name is
                unknown.
        """
        out = self._irf_draws(
            horizon,
            orthogonalized=orthogonalized,
            response_index=self._resolve_subset(responses, "responses"),
            shock_index=self._resolve_subset(shocks, "shocks"),
        ).mean(axis=0)
        return np.cumsum(out, axis=0) if cumulative else out

    def irf_bands(
        self,
        horizon: int = 20,
        *,
        orthogonalized: bool = True,
        cumulative: bool = False,
        shocks: Sequence[str] | None = None,
        responses: Sequence[str] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Posterior bands of the impulse responses.

        Args:
            horizon: Largest lead to return.
            orthogonalized: Rotate each draw by its own Cholesky factor.
            cumulative: Band the running sums instead.
            shocks: Shock variables to keep, in the order given; all when
                omitted. Subsetting bounds the memory of the per-draw
                response array, which is the binding constraint for large
                systems.
            responses: Responding variables to keep; all when omitted.

        Returns:
            An array of shape ``(horizon + 1, n_responses, n_shocks, 3)``
            whose last axis is ``(16th percentile, mean, 84th percentile)``
            across draws.

        Raises:
            SpecificationError: If ``horizon`` is negative or a name is
                unknown.
        """
        draws = self._irf_draws(
            horizon,
            orthogonalized=orthogonalized,
            response_index=self._resolve_subset(responses, "responses"),
            shock_index=self._resolve_subset(shocks, "shocks"),
        )
        if cumulative:
            draws = np.cumsum(draws, axis=1)
        return np.stack(
            [
                np.quantile(draws, 0.16, axis=0),
                draws.mean(axis=0),
                np.quantile(draws, 0.84, axis=0),
            ],
            axis=-1,
        )

    def _predictive_noise(
        self, draw: int, steps: int, rng: np.random.Generator
    ) -> npt.NDArray[np.float64]:
        """One draw's future innovations, ``(steps, k)``.

        The hook a heteroskedastic member overrides: the base draws i.i.d.
        Gaussian innovations from the draw's covariance, which is exact for
        every homoskedastic member of the family.

        Args:
            draw: Index of the kept draw whose covariance is used.
            steps: Number of future periods.
            rng: Random generator.

        Returns:
            The innovations, ``(steps, k)``.

        Raises:
            numpy.linalg.LinAlgError: If the draw's covariance is not positive
                definite.
        """
        chol = np.linalg.cholesky(self.sigma_draws[draw])
        return np.asarray(rng.standard_normal((steps, self.k_endog)) @ chol.T, dtype=np.float64)

    def forecast_paths(
        self,
        steps: int = 8,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """The posterior predictive's raw simulated paths, one per kept draw.

        Each retained draw simulates its own future -- its coefficients, its
        covariance, its innovations -- and this method hands the paths over
        unsummarized: the object a forecast evaluation actually scores, and
        what a fan chart takes quantiles of. ``forecast`` is these paths'
        three-number summary.

        Args:
            steps: Horizons ahead.
            seed: Seed or generator for the predictive shocks.

        Returns:
            An array of shape ``(n_kept, steps, k)``.

        Raises:
            SpecificationError: If ``steps`` is not positive.
        """
        if steps < 1:
            raise SpecificationError(f"steps must be positive; got {steps}.")
        rng = np.random.default_rng(seed)
        k, p, n = self.k_endog, self.order, self.endog.shape[0]
        offset = self._n_deterministic
        paths = np.empty((self.n_kept, steps, k))
        for s in range(self.n_kept):
            beta = self.beta_draws[s]
            stack = self._stack_of(beta)
            noise = self._predictive_noise(s, steps, rng)
            history = list(self.endog[n - p :][::-1]) if p else []
            for h in range(steps):
                det = {"n": [], "c": [1.0], "ct": [1.0, float(n + h + 1)]}[self.trend]
                value = np.asarray(det, dtype=np.float64) @ beta[:offset]
                for lag in range(p):
                    value = value + stack[lag] @ history[lag]
                value = value + noise[h]
                paths[s, h] = value
                if p:
                    history = [value, *history[:-1]]
        return paths

    def forecast(
        self,
        steps: int = 8,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """The posterior predictive: parameter *and* shock uncertainty.

        The three-number summary of ``forecast_paths`` -- the bands are
        bands of the predictive distribution, which is the object a
        forecast evaluation actually scores through the raw paths.

        Args:
            steps: Horizons ahead.
            seed: Seed or generator for the predictive shocks.

        Returns:
            An array of shape ``(steps, k, 3)`` whose last axis is
            ``(16th percentile, mean, 84th percentile)``.

        Raises:
            SpecificationError: If ``steps`` is not positive.
        """
        paths = self.forecast_paths(steps, seed=seed)
        return np.stack(
            [
                np.quantile(paths, 0.16, axis=0),
                paths.mean(axis=0),
                np.quantile(paths, 0.84, axis=0),
            ],
            axis=-1,
        )

    def _stability_note(self) -> str:
        """The summary's stability sentence, deferring the eigenwork at scale.

        A summary must be cheap to print, and the exact stability share
        costs a dense eigendecomposition of the companion per draw. Past a
        500-dimensional companion the summary says so and defers instead of
        stalling; ``stable_share`` computes the exact number on demand.

        Returns:
            One sentence for the notes of the summary table.
        """
        if self.order and self.order * self.k_endog > 500:
            return (
                "Stability share not computed here: the companion is "
                f"{self.order * self.k_endog}-dimensional and the exact check "
                "costs a dense eigendecomposition per draw. stable_share "
                "computes it on demand."
            )
        return (
            f"Posterior probability of stability: {self.stable_share:.2f}. "
            "Mass near the unit circle is the random-walk prior speaking, "
            "not a defect."
        )

    @property
    def stable_share(self) -> float:
        """Posterior probability that the system is stable.

        The share of retained draws whose companion matrix has every root
        strictly inside the unit circle. Under a random-walk-centred prior
        this is routinely well below one, and that is information about the
        posterior, not a defect: near-unit-root mass is what the prior
        asserts.
        """
        if self.order == 0:
            return 1.0
        stable = 0
        for s in range(self.n_kept):
            radius = _companion_spectral_radius(self._stack_of(self.beta_draws[s]))
            stable += int(radius < 1.0)
        return stable / self.n_kept


@dataclass(frozen=True, kw_only=True, slots=True)
class _RtsSmootherResult(_SmootherResult):
    r"""Output of a Rauch-Tung-Striebel backward pass on a nonlinear model.

    Emitted by both the extended and the unscented smoother -- the
    backward recursion is Rauch's in each case; what differs is how the
    forward moments and the smoother gain were approximated, which
    ``method`` records.

    Attributes:
        smoothed_state: Smoothed state means :math:`a_{t \mid n}`, shape ``(n, m)``.
        smoothed_state_cov: Smoothed covariances :math:`V_{t \mid n}`, ``(n, m, m)``.
        method: ``"extended"`` or ``"unscented"``.

    See Also:
        * :class:`~cultivars.state_space.nonlinear.RtsSmootherResult` -- the
          public name of this class.
        * :meth:`._NonlinearStateSpace.extended_smoother` -- returns an
          instance.
        * :meth:`._NonlinearStateSpace.unscented_smoother` -- returns an
          instance.
        * :meth:`~cultivars.state_space.nonlinear.NonlinearSSM.extended_smoother`
          -- the first method under its public name.

    Example:
        On a linear model the two approximations are exact and agree:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _NonlinearStateSpace
        >>> model = _NonlinearStateSpace(
        ...     lambda states: 0.8 * states,
        ...     lambda states: states,
        ...     state_cov=[[0.5]],
        ...     obs_cov=[[1.0]],
        ...     initial_state=[0.0],
        ...     initial_state_cov=[[1.0]],
        ... )
        >>> y = np.array([0.4, 1.1, 0.3, -0.2, 0.6, 1.4])

        >>> extended, unscented = model.extended_smoother(y), model.unscented_smoother(y)
        >>> extended.method, unscented.method
        ('extended', 'unscented')
        >>> bool(np.allclose(extended.smoothed_state, unscented.smoothed_state, atol=1e-6))
        True
        >>> last = model.extended_filter(y).filtered_state[-1]
        >>> bool(np.allclose(extended.smoothed_state[-1], last))
        True
    """

    smoothed_state: npt.NDArray[np.float64]
    r"""Smoothed state means :math:`a_{t \mid n}`, shape ``(n, m)``."""
    smoothed_state_cov: npt.NDArray[np.float64]
    r"""Smoothed covariances :math:`V_{t \mid n}`, ``(n, m, m)``."""
    method: str
    """``"extended"`` or ``"unscented"``."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _ParticleSmootherResult(_SmootherResult):
    r"""Output of a forward-filtering backward-smoothing particle pass.

    As with the particle filter, the state distribution is carried as
    cloud moments; the smoothed weights themselves are quadratic-cost
    intermediates and are not retained.

    Attributes:
        smoothed_state: Smoothed cloud means :math:`\mathbb{E}[\alpha_t \mid y_{1:n}]`,
            shape ``(n, m)``.
        smoothed_state_std: Per-component smoothed cloud standard
            deviations, shape ``(n, m)``.
        n_particles: Particles carried through the forward pass.

    See Also:
        * :class:`~cultivars.state_space.nonlinear.ParticleSmootherResult` --
          the public name of this class.
        * :meth:`._NonlinearStateSpace.particle_smoother` -- returns an
          instance.
        * :meth:`~cultivars.state_space.nonlinear.NonlinearSSM.particle_smoother`
          -- the same method under its public name.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _NonlinearStateSpace
        >>> model = _NonlinearStateSpace(
        ...     lambda states: 0.8 * states,
        ...     lambda states: states,
        ...     state_cov=[[0.5]],
        ...     obs_cov=[[1.0]],
        ...     initial_state=[0.0],
        ...     initial_state_cov=[[1.0]],
        ... )
        >>> y = np.array([0.4, 1.1, 0.3, -0.2, 0.6, 1.4])

        >>> result = model.particle_smoother(y, n_particles=500, seed=0)
        >>> result.n_particles, result.smoothed_state.shape, result.smoothed_state_std.shape
        (500, (6, 1), (6, 1))
        >>> exact = model.extended_smoother(y)
        >>> bool(np.abs(result.smoothed_state - exact.smoothed_state).max() < 0.25)
        True
    """

    smoothed_state: npt.NDArray[np.float64]
    r"""Smoothed cloud means, shape ``(n, m)``.

    :math:`\mathbb{E}[\alpha_t \mid y_{1:n}]`, estimated by the reweighted clouds.
    """
    smoothed_state_std: npt.NDArray[np.float64]
    """Per-component smoothed cloud standard deviations, shape ``(n, m)``."""
    n_particles: int
    """Particles carried through the forward pass."""
