# filepath: /src/cultivars_engine/_core/_protocols.py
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

"""Structural contracts between fitted results and the tools that read them.

Each class here is a :class:`typing.Protocol`: a list of members that
a diagnostic, a forecast evaluation or an identification scheme needs
from the object it is handed, and nothing more. The contracts are
structural, not nominal. A result satisfies one by having the
members, whatever it inherits from, so a result defined outside the
package is accepted wherever one of the package's own is.

Two commitments shape the module. First, a protocol names the
smallest surface its reader uses and no more: a predictive check
needs the sample and a way to replicate it, so
:class:`ReplicatingResult` has two members, not the whole of a
Bayesian result. A narrow contract is what lets one tool serve every
model family. Second, the protocols carry no behaviour and are not
base classes of anything in the package. The classes that the
results do inherit, with the implementations, are the mixins of
:mod:`cultivars_engine._internals._mixins` and the identification
base in :mod:`cultivars_engine._internals._models`; they satisfy
these contracts by having the members, not by naming them.

Layout, by reader. Model comparison: :class:`FittedResult` and its
extension :class:`VolatilityResult`. Propagation and identification:
:class:`ClosedSystemResult`, read by the spectral tools and by every
identification scheme; :class:`Identification`, the scheme itself;
and :class:`StructuralResult`, what a scheme returns. Bayesian
evaluation: :class:`PredictiveResult` for forecast combination and
backtesting, :class:`ReplicatingResult` for posterior predictive
checks and :class:`ReplicatingModel` for prior predictive checks.
Simulation: :class:`SimulatingResult`. :class:`Identification` is
public as :class:`cultivars_engine.typing.Identification`; the others
are imported from here.

Warning:
    Three contracts are out of step with the package at present, and
    each class says so in its own docstring. No result exposes the
    ``aic``, ``bic`` and ``hqic`` members that :class:`FittedResult`
    lists, so nothing satisfies it or :class:`VolatilityResult`. The
    shipped identification schemes take their result at construction
    and define ``identify()`` without an argument, so none satisfies
    :class:`Identification`. And nothing in either distribution reads
    :class:`FittedResult`, :class:`VolatilityResult` or
    :class:`SimulatingResult`.

Note:
    All but :class:`Identification` are decorated with
    :func:`typing.runtime_checkable`, so ``isinstance`` works on
    them. That check asks only whether every member name is present.
    It does not look at signatures, return types or array shapes, and
    it passes for an object whose method of the right name does
    something else.

Example:
    A class written outside the package satisfies a contract by shape
    alone, and an object without the member does not:

    >>> import numpy as np
    >>> class Bootstrap:
    ...     def forecast_paths(self, steps=8, *, seed=None):
    ...         rng = np.random.default_rng(seed)
    ...         return rng.standard_normal((100, steps, 1))
    >>> isinstance(Bootstrap(), PredictiveResult)
    True
    >>> isinstance(object(), PredictiveResult)
    False
    >>> Bootstrap().forecast_paths(4, seed=0).shape
    (100, 4, 1)
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ._containers import _InformationCriteria

__all__ = [
    "ClosedSystemResult",
    "FittedResult",
    "Identification",
    "PredictiveResult",
    "ReplicatingModel",
    "ReplicatingResult",
    "SimulatingResult",
    "StructuralResult",
    "VolatilityResult",
]


@runtime_checkable
class FittedResult(Protocol):
    """A fitted result that has a likelihood and the criteria built on it.

    The members are what a comparison of fitted models reads: the
    maximized log-likelihood, the number of observations behind it, and
    the three information criteria, both as one record and one at a time.

    Warning:
        No result in the package satisfies this contract. Every result
        with a likelihood exposes ``llf``, ``nobs`` and
        ``information_criteria``, through
        :class:`~cultivars_engine._internals._mixins._ComparisonMixin`,
        and none exposes ``aic``, ``bic`` or ``hqic`` as members of its
        own; the three values are read from the record. Nothing in either
        distribution reads the contract either. The second example pins
        this.

    Note:
        ``isinstance`` checks that the six names are present and nothing
        else.

    See Also:
        * :class:`~cultivars_engine.summary.InformationCriteria` -- the
          record behind ``information_criteria``.
        * :class:`VolatilityResult` -- the extension for a result with a
          variance path.

    Example:
        A class with the six members satisfies the contract:

        >>> from cultivars_engine.summary import InformationCriteria
        >>> class Fit:
        ...     llf, nobs = -100.0, 200
        ...
        ...     @property
        ...     def information_criteria(self):
        ...         return InformationCriteria.from_likelihood(self.llf, self.nobs, 3)
        ...
        ...     aic = property(lambda self: self.information_criteria.aic)
        ...     bic = property(lambda self: self.information_criteria.bic)
        ...     hqic = property(lambda self: self.information_criteria.hqic)
        >>> isinstance(Fit(), FittedResult), Fit().aic
        (True, 206.0)

        The mixin behind the package's own results has the record and not
        the three shortcuts:

        >>> from cultivars_engine._internals._mixins import _ComparisonMixin
        >>> hasattr(_ComparisonMixin, "information_criteria")
        True
        >>> [name for name in ("aic", "bic", "hqic") if hasattr(_ComparisonMixin, name)]
        []
    """

    llf: float
    """Maximized log-likelihood of the fit."""
    nobs: int
    """Number of observations the likelihood was evaluated on."""

    @property
    def information_criteria(self) -> _InformationCriteria:
        """The Akaike, Schwarz and Hannan-Quinn criteria of the fit, as one record."""
        ...

    @property
    def aic(self) -> float:
        """Akaike information criterion; smaller is better."""
        ...

    @property
    def bic(self) -> float:
        """Schwarz (Bayesian) information criterion; smaller is better."""
        ...

    @property
    def hqic(self) -> float:
        """Hannan-Quinn information criterion; smaller is better."""
        ...


@runtime_checkable
class VolatilityResult(FittedResult, Protocol):
    r"""A fitted result that carries a conditional-variance path.

    Extends :class:`FittedResult` with the fitted variance
    :math:`\sigma_t^2` of a GARCH-type model and its square root.

    Warning:
        The contract inherits the six members of :class:`FittedResult`
        and with them its gap: a fitted GARCH result has the two variance
        members, through
        :class:`~cultivars_engine._internals._mixins._ConditionalVarianceMixin`,
        and still fails the check for want of ``aic``, ``bic`` and
        ``hqic``. Nothing in either distribution reads the contract.

    See Also:
        * :class:`FittedResult` -- the contract extended.
        * :func:`~cultivars_engine._core._recursions._linear_variance_recursion`
          -- one of the recursions that produces such a path.

    Example:
        The variance members alone are not enough; the inherited ones are
        required too:

        >>> import numpy as np
        >>> class Variance:
        ...     conditional_variance = np.array([1.0, 4.0])
        ...
        ...     @property
        ...     def conditional_volatility(self):
        ...         return np.sqrt(self.conditional_variance)
        >>> isinstance(Variance(), VolatilityResult)
        False
        >>> Variance().conditional_volatility
        array([1., 2.])
    """

    conditional_variance: npt.NDArray[np.float64]
    r"""Fitted conditional variance :math:`\sigma_t^2`, one value per observation."""

    @property
    def conditional_volatility(self) -> npt.NDArray[np.float64]:
        r"""Conditional standard deviation :math:`\sigma_t`, the root of the variance."""
        ...


@runtime_checkable
class ClosedSystemResult(Protocol):
    r"""What an identification scheme or a spectral tool reads from a reduced form.

    Deliberately the *propagation* subset rather than the full result
    surface. For a system with the moving-average representation

    .. math::

       y_t = \sum_{h=0}^{\infty} \Psi_h\, u_{t-h},
       \qquad \operatorname{Var}(u_t) = \Sigma_u ,

    identification turns the innovations :math:`u_t` into structural
    shocks, and a spectral density or a causality measure is a function
    of :math:`\Psi_h` and :math:`\Sigma_u`. Everything either needs is
    the innovation covariance, the residuals, the autoregressive
    coefficients, the moving-average matrices and the labels. A system is
    closed when every variable that drives it is modelled in it, which is
    what makes :math:`\Psi_h` well defined. Any closed result in the
    package satisfies the contract, a VAR, a VARMA, a panel, an
    error-correction model through its levels form, a mixed-frequency
    filter, and so does any user-defined result that exposes the same
    members.

    Note:
        ``isinstance`` checks that the seven names are present. The
        shapes in the member docstrings are what the readers assume and
        are not checked by the contract. ``nobs`` is annotated ``float``
        here and ``int`` on :class:`FittedResult`; the package's own
        results return an integer.

    See Also:
        * :class:`~cultivars_engine._internals._mixins._VectorPropagationMixin`
          -- the implementation the package's closed results inherit.
        * :class:`Identification` and :class:`StructuralResult` -- the
          scheme that reads the contract and what it returns.
        * :class:`~cultivars.spectral.causality.SpectralCausality` and
          :class:`~cultivars.spectral.density.SpectralDensity` -- readers
          that test for it with ``isinstance``.

    Example:
        A hand-written first-order system satisfies the contract:

        >>> import numpy as np
        >>> class System:
        ...     names = ("x", "y")
        ...     nobs = 100
        ...     k_endog = 2
        ...     sigma_u = np.eye(2)
        ...     resid = np.zeros((100, 2))
        ...     coefficients = np.array([[[0.5, 0.0], [0.2, 0.3]]])
        ...
        ...     def ma_representation(self, horizon=20):
        ...         a = self.coefficients[0]
        ...         return np.stack([np.linalg.matrix_power(a, h) for h in range(horizon + 1)])
        >>> system = System()
        >>> isinstance(system, ClosedSystemResult)
        True
        >>> psi = system.ma_representation(2)
        >>> psi.shape, bool(np.allclose(psi[0], np.eye(2)))
        ((3, 2, 2), True)
        >>> isinstance(object(), ClosedSystemResult)
        False
    """

    @property
    def names(self) -> tuple[str, ...]:
        """Labels of the :math:`k` variables, in column order."""
        ...

    @property
    def nobs(self) -> float:
        """Number of observations behind the estimates."""
        ...

    @property
    def sigma_u(self) -> npt.NDArray[np.float64]:
        r"""Innovation covariance :math:`\Sigma_u`, shape ``(k, k)``."""
        ...

    @property
    def resid(self) -> npt.NDArray[np.float64]:
        r"""Reduced-form residuals :math:`\hat u_t`, shape ``(nobs, k)``."""
        ...

    @property
    def coefficients(self) -> npt.NDArray[np.float64]:
        r"""Autoregressive matrices :math:`A_1, \dots, A_p`, shape ``(p, k, k)``."""
        ...

    @property
    def k_endog(self) -> int:
        """Number of variables :math:`k` in the system."""
        ...

    def ma_representation(self, horizon: int = ...) -> npt.NDArray[np.float64]:
        r"""Moving-average matrices :math:`\Psi_0, \dots, \Psi_H` of the system.

        Args:
            horizon: Largest lead :math:`H` to return.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` with
            :math:`\Psi_0 = I`.
        """
        ...


class Identification[R](Protocol):
    """An identification scheme: a reduced form in, a structural view out.

    The strategy-object contract behind ``result.identify(strategy)``. A
    scheme is a declaration, which restrictions turn correlated
    innovations into economic shocks, and this protocol is what lets
    that declaration be passed to any closed reduced-form result instead
    of being tied to one model family. The type parameter ``R`` is what
    the scheme returns: a single structural result for a
    point-identified scheme, the accepted set for a set-identified one.

    Warning:
        The schemes shipped in ``cultivars.multivariate.structural`` do
        not satisfy this contract. They follow the base class
        :class:`~cultivars_engine._internals._models._IdentificationModel`,
        which takes the result in its constructor and defines
        ``identify()`` with no argument, as in
        ``RecursiveSVAR(result).identify()``. Passing such a scheme to
        ``result.identify`` calls ``scheme.identify(result)`` and raises a
        ``TypeError``. Only a scheme written to the signature below works
        with ``result.identify``. The second example pins the mismatch.

    Note:
        The protocol is generic and is not decorated with
        :func:`typing.runtime_checkable`, so ``isinstance`` raises a
        ``TypeError`` on it; it is a contract for a type checker. It is
        public as :class:`cultivars_engine.typing.Identification`.

    See Also:
        * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.identify`
          -- the method of a closed result that takes a scheme.
        * :class:`~cultivars_engine._core._protocols.ClosedSystemResult`
          -- what the scheme is handed.
        * :class:`~cultivars_engine._core._protocols.StructuralResult` --
          what a point-identified scheme returns.

    Example:
        A scheme written to the contract, here the lower-triangular
        factor of the innovation covariance:

        >>> import numpy as np
        >>> class Triangular:
        ...     def identify(self, result):
        ...         return np.linalg.cholesky(result.sigma_u)
        >>> class System:
        ...     sigma_u = np.array([[4.0, 2.0], [2.0, 2.0]])
        >>> Triangular().identify(System())
        array([[2., 0.],
               [1., 1.]])

        The base class of the shipped schemes has the other signature:

        >>> import inspect
        >>> from cultivars_engine._internals._models import _IdentificationModel
        >>> list(inspect.signature(_IdentificationModel.identify).parameters)
        ['self']
        >>> list(inspect.signature(Identification.identify).parameters)
        ['self', 'result']
    """

    def identify(self, result: ClosedSystemResult) -> R:
        """Apply the scheme to a fitted reduced form.

        Args:
            result: The closed reduced-form result to identify.

        Returns:
            The structural view the scheme constructs, of type ``R``.
        """
        ...


@runtime_checkable
class StructuralResult(Protocol):
    r"""What a reader of an identification needs from its result.

    The contract a point-identified structural result satisfies: it
    remembers the closed system it was identified from, and it produces
    structural impulse responses

    .. math::

       \Theta_h = \Psi_h B ,

    with :math:`\Psi_h` the moving-average matrices of the source and
    :math:`B` the identified impact matrix. Anything that maps identified
    shocks onward, a factor-augmented model translating them onto its
    panel, a regime-switching model holding one identification per
    regime, programs against this and not against a concrete result
    class.

    Note:
        ``isinstance`` checks for the two names. A reduced-form result
        with an ``irf`` method does not qualify, because it has no
        ``source``.

    See Also:
        * :class:`ClosedSystemResult` -- the type of ``source``.
        * :class:`Identification` -- the scheme that returns one.
        * :class:`~cultivars.multivariate.structural.factor_augmented.FactorAugmentedSVAR`
          and
          :class:`~cultivars.multivariate.regime_switching.markov_switching.MarkovSwitchingSVAR`
          -- which accept one.

    Example:
        >>> import numpy as np
        >>> class Identified:
        ...     def __init__(self, source, impact):
        ...         self.source, self.impact = source, impact
        ...
        ...     def irf(self, horizon=20, *, cumulative=False):
        ...         theta = np.stack([self.impact] * (horizon + 1))
        ...         return theta.cumsum(axis=0) if cumulative else theta
        >>> view = Identified(source=object(), impact=np.eye(2))
        >>> isinstance(view, StructuralResult), view.irf(3).shape
        (True, (4, 2, 2))
        >>> float(view.irf(3, cumulative=True)[-1, 0, 0])
        4.0
    """

    @property
    def source(self) -> ClosedSystemResult:
        """The closed reduced-form result the structure was identified from."""
        ...

    def irf(self, horizon: int = ..., *, cumulative: bool = ...) -> npt.NDArray[np.float64]:
        """Structural impulse responses to the identified shocks.

        Args:
            horizon: Largest lead to return.
            cumulative: Whether to return running sums over the leads, for
                data in differences and questions about levels.

        Returns:
            An array of shape ``(horizon + 1, k, s)``; entry ``[h, i, j]`` is
            the response of variable ``i`` at lead ``h`` to identified shock
            ``j``.
        """
        ...


@runtime_checkable
class PredictiveResult(Protocol):
    """What a forecast evaluation reads from a fitted Bayesian result.

    A result that can hand over its posterior predictive as raw simulated
    paths, one per retained draw, is a result whose forecasts can be
    scored, fanned, and mixed with another model's. Summaries lose what a
    density score needs; the paths do not. Every sampled result in the
    package with a closed system satisfies the contract, and so does any
    user-defined result exposing the same member.

    Note:
        ``isinstance`` checks for the one name. The shape of the returned
        array is the reader's assumption and is checked where the paths
        are used, not by the contract.

    See Also:
        * :func:`~cultivars_engine._core._validators._validate_predictive`
          -- which tests a set of results against the contract.
        * :func:`~cultivars_engine._core._samplers._mix_predictive_paths`
          -- which pools the paths of several results.
        * :class:`~cultivars.forecast.backtest.Backtest` -- which scores a
          result as a density forecaster when it satisfies the contract.

    Example:
        >>> import numpy as np
        >>> class Bootstrap:
        ...     def forecast_paths(self, steps=8, *, seed=None):
        ...         rng = np.random.default_rng(seed)
        ...         return rng.standard_normal((100, steps, 1))
        >>> model = Bootstrap()
        >>> isinstance(model, PredictiveResult)
        True
        >>> paths = model.forecast_paths(4, seed=0)
        >>> paths.shape, bool(np.array_equal(paths, model.forecast_paths(4, seed=0)))
        ((100, 4, 1), True)
    """

    def forecast_paths(
        self, steps: int = ..., *, seed: int | np.random.Generator | None = ...
    ) -> npt.NDArray[np.float64]:
        """Simulated future paths from the posterior predictive, one per kept draw.

        Args:
            steps: Number of periods ahead.
            seed: Seed or generator for the predictive shocks; the same seed
                gives the same paths.

        Returns:
            An array of shape ``(draws, steps, k)``.
        """
        ...


@runtime_checkable
class ReplicatingResult(Protocol):
    r"""What a posterior predictive check reads from a fitted Bayesian result.

    A result that can replicate its own sample, that is simulate from
    each of a set of retained draws a data set of the same shape as the
    one it was fitted to, is a result whose fit can be checked against
    the features of the data it claims to explain. The check computes a
    statistic on the observed sample and on each replication and reports
    where the observed value falls,

    .. math::

       p = \Pr\bigl(T(y^{\mathrm{rep}}) \ge T(y) \mid y\bigr) .

    ``observed`` is the panel the replications are shaped like, which for
    a conditional model is the effective sample after the presample it
    conditions on.

    Note:
        ``isinstance`` checks for the two names. That the replications
        have the shape of ``observed`` is the reader's assumption.

    See Also:
        * :class:`~cultivars_engine._internals._mixins._ReplicationMixin`
          -- the implementation the package's sampled results inherit.
        * :func:`~cultivars_engine._core._estimators._predictive_pvalues`
          -- the comparison of observed and replicated statistics.
        * :func:`~cultivars.bayes.checks.posterior_predictive_check` --
          the public check.
        * :class:`ReplicatingModel` -- the counterpart for the prior.

    Example:
        >>> import numpy as np
        >>> class Sampled:
        ...     observed = np.zeros((50, 2))
        ...
        ...     def posterior_replications(self, n_replications=200, *, seed=None):
        ...         rng = np.random.default_rng(seed)
        ...         return rng.standard_normal((n_replications, *self.observed.shape))
        >>> result = Sampled()
        >>> isinstance(result, ReplicatingResult), isinstance(result, ReplicatingModel)
        (True, False)
        >>> result.posterior_replications(10, seed=0).shape
        (10, 50, 2)
    """

    @property
    def observed(self) -> npt.NDArray[np.float64]:
        """The sample the replications are shaped like, ``(nobs, k)``."""
        ...

    def posterior_replications(
        self, n_replications: int = ..., *, seed: int | np.random.Generator | None = ...
    ) -> npt.NDArray[np.float64]:
        """Replicated samples, each simulated from one posterior draw.

        Args:
            n_replications: Number of replicated data sets.
            seed: Seed or generator for the innovations.

        Returns:
            An array of shape ``(n_replications, nobs, k)`` aligned with
            :attr:`observed`.
        """
        ...


@runtime_checkable
class ReplicatingModel(Protocol):
    """What a prior predictive check reads from an unfitted Bayesian model.

    A model that can draw parameters from its prior and simulate a data
    set from each is a model whose prior can be inspected on the scale of
    the data before any sample touches it: a prior that looks harmless on
    the coefficients can imply series no one would call plausible.
    ``observed`` is the panel the replications are shaped like.

    Note:
        The contract is for the model, not its result: a fitted result
        has ``posterior_replications`` and not ``prior_replications``.
        ``isinstance`` checks for the two names.

    See Also:
        * :func:`~cultivars.bayes.checks.prior_predictive_check` -- the
          public check.
        * :class:`ReplicatingResult` -- the counterpart for the
          posterior.

    Example:
        >>> import numpy as np
        >>> class Specified:
        ...     observed = np.zeros((50, 2))
        ...
        ...     def prior_replications(self, n_replications=200, *, seed=None):
        ...         rng = np.random.default_rng(seed)
        ...         scale = rng.gamma(2.0, size=(n_replications, 1, 1))
        ...         return scale * rng.standard_normal((n_replications, *self.observed.shape))
        >>> model = Specified()
        >>> isinstance(model, ReplicatingModel), isinstance(model, ReplicatingResult)
        (True, False)
        >>> model.prior_replications(10, seed=0).shape
        (10, 50, 2)
    """

    @property
    def observed(self) -> npt.NDArray[np.float64]:
        """The sample the replications are shaped like, ``(nobs, k)``."""
        ...

    def prior_replications(
        self, n_replications: int = ..., *, seed: int | np.random.Generator | None = ...
    ) -> npt.NDArray[np.float64]:
        """Replicated samples, each simulated from one draw of the prior.

        Args:
            n_replications: Number of replicated data sets.
            seed: Seed or generator for the parameter draws and innovations.

        Returns:
            An array of shape ``(n_replications, nobs, k)`` aligned with
            :attr:`observed`.
        """
        ...


@runtime_checkable
class SimulatingResult(Protocol):
    """What a Monte Carlo study reads from a fitted result: a fresh sample.

    A result whose law of motion is closed can draw a new sample path of
    any length from the model it estimated, the parameters as fitted and
    the innovations fresh, which is the primitive behind every recovery
    test, every size study, and every predictive simulation the package
    runs. ``simulate`` returns ``(n,)`` for a univariate result and
    ``(n, k)`` for a multivariate one.

    Note:
        The fitted results of the package have a ``simulate`` method and
        satisfy the contract, but nothing in either distribution reads
        it: the simulations call the method on a result they already
        hold. ``isinstance`` checks for the one name.

    See Also:
        * :class:`PredictiveResult` -- simulation of the future from a
          posterior, where this contract simulates a whole sample from
          point estimates.

    Example:
        >>> import numpy as np
        >>> class Fitted:
        ...     phi = 0.5
        ...
        ...     def simulate(self, n=200, *, seed=None, burn=100):
        ...         e = np.random.default_rng(seed).standard_normal(n + burn)
        ...         y = np.zeros(n + burn)
        ...         for t in range(1, n + burn):
        ...             y[t] = self.phi * y[t - 1] + e[t]
        ...         return y[burn:]
        >>> isinstance(Fitted(), SimulatingResult)
        True
        >>> Fitted().simulate(50, seed=0).shape
        (50,)
    """

    def simulate(
        self, n: int = ..., *, seed: int | np.random.Generator | None = ..., burn: int = ...
    ) -> npt.NDArray[np.float64]:
        """Draw a new sample from the fitted model.

        Args:
            n: Number of observations to return.
            seed: Seed or generator for the innovations.
            burn: Number of initial periods simulated and discarded, so that
                the kept part does not depend on the starting values.

        Returns:
            An array of shape ``(n,)`` for a univariate result and ``(n, k)``
            for a multivariate one.
        """
        ...
