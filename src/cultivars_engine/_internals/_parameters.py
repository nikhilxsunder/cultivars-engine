# filepath: /src/cultivars_engine/_internals/_parameters.py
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

r"""Parameter records: a flat optimizer vector, named and on its natural scale.

An optimizer or a sampler moves in a flat vector :math:`\psi` of
unconstrained coordinates. A parameter record is what that vector
means,

.. math::

   \theta = T(\psi) ,

the same numbers split into named blocks and mapped back to the scale
the model is written in: variances exponentiated, persistences
squeezed into their admissible interval, autoregressive blocks
unpacked from partial autocorrelations.

Two commitments shape the module. First, every consumer downstream
of an objective reads the record and never the vector. Each
objective builds its record from a draw, and the system builders,
the emitters, the simulators and the fit and result records take it
from there. That is what keeps a transform from being applied twice
or not at all. Second, the records carry values only: no data, no
orders, no validation. They are frozen, keyword-only dataclasses,
and a record built by hand with an inadmissible value is accepted
here and fails wherever it is first used.

Layout. One record per model family. Mean models:
:class:`_AutoRegressionParameters`, :class:`_BoxJenkinsParameters`,
:class:`_FractionalIntegrationParameters` and
:class:`_SmoothTransitionParameters`. Conditional variance:
:class:`_VarianceParameters` and its two subclasses,
:class:`_ConditionalVarianceParameters` and
:class:`_FractionalVarianceParameters`. State-space models:
:class:`_StructuralParameters`, :class:`_NelsonSiegelParameters` and
:class:`_DecayNelsonSiegelParameters`. Stochastic volatility:
:class:`_StochasticVolatilityParameters`,
:class:`_TrendVolatilityParameters` and
:class:`_LongMemoryVolatilityParameters`. The maps :math:`T` live
with the objectives in :mod:`~cultivars_engine._internals._objectives`.

Example:
    A record is read by name and cannot be changed, and nothing
    stops an inadmissible value at construction:

    >>> from cultivars_engine._internals._parameters import _StochasticVolatilityParameters
    >>> params = _StochasticVolatilityParameters(mu=-1.0, phi=0.9, sigma2=0.04, mean=0.0)
    >>> params.phi, params.heavy_tailed, round(params.stationary_variance, 4)
    (0.9, False, 0.2105)
    >>> params.phi = 0.5
    Traceback (most recent call last):
    dataclasses.FrozenInstanceError: cannot assign to field 'phi'
    >>> _StochasticVolatilityParameters(mu=-1.0, phi=1.5, sigma2=-1.0, mean=0.0).phi
    1.5
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "_AutoRegressionParameters",
    "_BoxJenkinsParameters",
    "_ConditionalVarianceParameters",
    "_DecayNelsonSiegelParameters",
    "_FractionalIntegrationParameters",
    "_FractionalVarianceParameters",
    "_LongMemoryVolatilityParameters",
    "_NelsonSiegelParameters",
    "_SmoothTransitionParameters",
    "_StochasticVolatilityParameters",
    "_StructuralParameters",
    "_TrendVolatilityParameters",
    "_VarianceParameters",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _AutoRegressionParameters:
    r"""Structured parameters of an AR(p) exact-ML draw.

    The record is one point of the parameter space of

    .. math::

       y_t = c + \phi_1 y_{t-1} + \cdots + \phi_p y_{t-p} + \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),

    on the natural scale: :attr:`const` is :math:`c`, :attr:`ar_params` is
    :math:`(\phi_1, \ldots, \phi_p)` and :attr:`sigma2` is :math:`\sigma^2`. The
    optimizer never sees these values. It moves an unconstrained vector, partial
    autocorrelations for the lag polynomial and a log for the variance, so that
    every point it can reach is stationary with a positive variance; this record
    is what that vector unpacks to, and it is the form every consumer downstream
    reads.

    Attributes:
        const: Mean intercept; ``0.0`` when the specification has no constant.
        ar_params: Autoregressive coefficients, already mapped back from the
            partial-autocorrelation parameterization.
        sigma2: Innovation variance, already exponentiated.

    See Also:
        * :meth:`._AutoRegressionObjective.unpack` -- returns an instance.

    Example:
        The constant is an intercept, so the unconditional mean is it over
        one less the sum of the coefficients:

        >>> import numpy as np
        >>> params = _AutoRegressionParameters(
        ...     const=0.3, ar_params=np.array([0.5, 0.1]), sigma2=1.0
        ... )
        >>> round(float(params.const / (1.0 - params.ar_params.sum())), 4)
        0.75
    """

    const: float
    """Mean intercept; ``0.0`` when the specification has no constant."""
    ar_params: npt.NDArray[np.float64]
    """Autoregressive coefficients, ``(p,)``, on their natural scale."""
    sigma2: float
    """Innovation variance."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _BoxJenkinsParameters:
    r"""Structured parameters of a seasonal ARIMA-with-regressors draw.

    The record is one point of the parameter space of a regression with seasonal
    ARMA errors,

    .. math::

       \phi(L)\, \Phi(L^s)\, u_t = \theta(L)\, \Theta(L^s)\, \varepsilon_t,
       \qquad u_t = w_t - x_t^\top \beta,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),

    where :math:`w_t` is the series after whatever differencing the specification
    applies and :math:`x_t` stacks the deterministic and exogenous columns.
    :attr:`ar_params` and :attr:`seasonal_ar_params` are the coefficients of
    :math:`\phi(L)` and :math:`\Phi(L^s)`, :attr:`ma_params` and
    :attr:`seasonal_ma_params` those of :math:`\theta(L)` and :math:`\Theta(L^s)`,
    :attr:`beta` is :math:`\beta` and :attr:`sigma2` is :math:`\sigma^2`. All six
    are on the natural scale: the stationarity and invertibility maps and the log
    on the variance have already been undone.

    Note:
        The moving-average blocks are stored in the sign convention of the
        observation equation, not of the unconstrained vector they were unpacked
        from. A consumer that rebuilds :math:`\theta(L)` should read the attribute
        and not re-derive it from the packed parameters.

    Attributes:
        beta: Coefficients on the deterministic and exogenous block.
        ar_params: Non-seasonal AR coefficients.
        seasonal_ar_params: Seasonal AR coefficients.
        ma_params: Non-seasonal MA coefficients, in the sign convention of the
            observation equation.
        seasonal_ma_params: Seasonal MA coefficients.
        sigma2: Innovation variance.

    See Also:
        * :meth:`._BoxJenkinsObjective.unpack` -- returns an instance.

    Example:
        A block the specification lacks is present and empty:

        >>> import numpy as np
        >>> params = _BoxJenkinsParameters(
        ...     beta=np.array([0.2]),
        ...     ar_params=np.array([0.6]),
        ...     seasonal_ar_params=np.zeros(0),
        ...     ma_params=np.array([0.3]),
        ...     seasonal_ma_params=np.array([-0.4]),
        ...     sigma2=1.5,
        ... )
        >>> params.seasonal_ar_params.size, params.seasonal_ma_params.size, params.sigma2
        (0, 1, 1.5)
    """

    beta: npt.NDArray[np.float64]
    """Coefficients on the deterministic and exogenous regressors."""
    ar_params: npt.NDArray[np.float64]
    """Non-seasonal autoregressive coefficients, ``(p,)``."""
    seasonal_ar_params: npt.NDArray[np.float64]
    """Seasonal autoregressive coefficients, ``(P,)``."""
    ma_params: npt.NDArray[np.float64]
    r"""Non-seasonal moving-average coefficients, ``(q,)``.

    In the sign convention of the observation equation,
    :math:`\theta(L) = 1 + \theta_1 L + \cdots`.
    """
    seasonal_ma_params: npt.NDArray[np.float64]
    """Seasonal moving-average coefficients, ``(Q,)``, in the same sign convention."""
    sigma2: float
    """Innovation variance."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _FractionalIntegrationParameters:
    r"""Structured parameters of an ARFIMA(p, d, q) draw.

    The record is one point of the parameter space of

    .. math::

       \phi(L)\, (1 - L)^d\, (y_t - \mu) = \theta(L)\, \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),

    with :attr:`mean` as :math:`\mu`, :attr:`d` as the memory parameter,
    :attr:`ar_params` and :attr:`ma_params` as the short-memory polynomials and
    :attr:`sigma2` as :math:`\sigma^2`. The fractional difference
    :math:`(1 - L)^d = \sum_{k \ge 0} \pi_k L^k` has weights
    :math:`\pi_k = \pi_{k-1} (k - 1 - d) / k` with :math:`\pi_0 = 1`, which decay
    hyperbolically rather than geometrically; that slow decay is the long memory.
    The process is stationary and invertible for :math:`|d| < 1/2`, and the
    unconstrained map keeps :attr:`d` strictly inside the slightly narrower
    interval set by :data:`~cultivars_engine._core._defaults._D_MAX`.

    Attributes:
        mean: Estimated mean; ``0.0`` when the mean is not estimated.
        d: Fractional integration order, mapped into ``(-_D_MAX, _D_MAX)``.
        ar_params: Short-memory AR coefficients.
        ma_params: Short-memory MA coefficients.
        sigma2: Innovation variance.

    See Also:
        * :meth:`._FractionalIntegrationObjective.unpack` -- returns an
          instance.

    Example:
        >>> import numpy as np
        >>> params = _FractionalIntegrationParameters(
        ...     mean=0.0, d=0.3, ar_params=np.array([0.5]), ma_params=np.zeros(0), sigma2=1.0
        ... )
        >>> params.d, params.ar_params.size, params.ma_params.size
        (0.3, 1, 0)
    """

    mean: float
    """Estimated mean; ``0.0`` when the mean is not estimated."""
    d: float
    """Fractional integration order."""
    ar_params: npt.NDArray[np.float64]
    """Short-memory autoregressive coefficients, ``(p,)``."""
    ma_params: npt.NDArray[np.float64]
    """Short-memory moving-average coefficients, ``(q,)``."""
    sigma2: float
    """Innovation variance."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _VarianceParameters:
    r"""Parameters every conditional-variance draw carries.

    Every conditional-variance family writes the observation as

    .. math::

       y_t = m_t + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t,
       \qquad z_t \sim (0, 1),

    and differs only in the recursion that generates :math:`\sigma_t^2`. The two
    fields here are the part of a draw that does not depend on that recursion:
    :attr:`mean` parameterizes :math:`m_t`, and :attr:`omega` is the intercept
    :math:`\omega` of the recursion. The subclasses add the lag coefficients.

    Note:
        :attr:`omega` is on the scale of the recursion it belongs to: a variance
        for the families that recurse in :math:`\sigma_t^2`, a log variance for
        the family that recurses in :math:`\ln \sigma_t^2`. It is not comparable
        across families.

    Attributes:
        mean: Conditional-mean coefficients, intercept first when present.
        omega: Variance intercept, in levels or in logs depending on the family.

    See Also:
        * :class:`_ConditionalVarianceParameters` -- the finite-order families.
        * :class:`_FractionalVarianceParameters` -- the long-memory family.
        * :class:`~cultivars_engine._internals._means._MeanLayer` -- which
          interprets the ``mean`` block.

    Example:
        Both families carry the two fields and are instances of the base:

        >>> import numpy as np
        >>> finite = _ConditionalVarianceParameters(
        ...     mean=np.array([0.1]),
        ...     omega=0.05,
        ...     alpha=np.array([0.1]),
        ...     gamma=np.zeros(0),
        ...     beta=np.array([0.85]),
        ... )
        >>> isinstance(finite, _VarianceParameters), finite.omega, finite.mean.tolist()
        (True, 0.05, [0.1])
    """

    mean: npt.NDArray[np.float64]
    """Conditional-mean coefficients, intercept first when present.

    In the search coordinates of the mean layer that owns them.
    """
    omega: float
    """Variance intercept, in levels or in logs depending on the family."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _ConditionalVarianceParameters(_VarianceParameters):
    r"""Structured parameters of a finite-order variance draw.

    The three lag blocks enter one of two recursions. The families that recurse in
    levels use

    .. math::

       \sigma_t^2 = \omega + \sum_{i=1}^{p} \alpha_i \varepsilon_{t-i}^2
       + \sum_{k=1}^{o} \gamma_k \varepsilon_{t-k}^2\,
       \mathbf{1}[\varepsilon_{t-k} < 0]
       + \sum_{j=1}^{q} \beta_j \sigma_{t-j}^2,

    which is the symmetric model when :attr:`gamma` is empty and the
    sign-asymmetric one otherwise. The family that recurses in logs uses the
    standardized shock :math:`z_t = \varepsilon_t / \sigma_t`,

    .. math::

       \ln \sigma_t^2 = \omega
       + \sum_{i=1}^{p} \alpha_i \bigl( |z_{t-i}| - \sqrt{2/\pi} \bigr)
       + \sum_{k=1}^{o} \gamma_k z_{t-k}
       + \sum_{j=1}^{q} \beta_j \ln \sigma_{t-j}^2,

    where the magnitude term is centered by :math:`\mathbb{E}|z| = \sqrt{2/\pi}`
    so that a standard-normal shock adds no drift. :attr:`alpha` therefore loads
    on the size of a shock, :attr:`gamma` on its sign and :attr:`beta` on the
    past of the variance in both, but the coefficients are not interchangeable
    between the two recursions. The recursions themselves are
    :func:`~cultivars_engine._core._recursions._linear_variance_recursion` and
    :func:`~cultivars_engine._core._recursions._log_variance_recursion`.

    Attributes:
        alpha: Coefficients on the shock magnitude.
        gamma: Asymmetry coefficients; empty for the symmetric case.
        beta: Persistence coefficients.

    See Also:
        * :meth:`._ConditionalVarianceObjective.unpack` -- returns an instance.

    Example:
        A GARCH(1, 1) draw, its persistence and the unconditional variance
        it implies:

        >>> import numpy as np
        >>> params = _ConditionalVarianceParameters(
        ...     mean=np.array([0.1]),
        ...     omega=0.05,
        ...     alpha=np.array([0.1]),
        ...     gamma=np.zeros(0),
        ...     beta=np.array([0.85]),
        ... )
        >>> persistence = float(params.alpha.sum() + params.beta.sum())
        >>> round(persistence, 2), round(params.omega / (1.0 - persistence), 4)
        (0.95, 1.0)
    """

    alpha: npt.NDArray[np.float64]
    """Coefficients on the shock magnitude, one per shock lag."""
    gamma: npt.NDArray[np.float64]
    """Asymmetry coefficients; empty for a symmetric model."""
    beta: npt.NDArray[np.float64]
    """Persistence coefficients, one per lag of the variance."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _FractionalVarianceParameters(_VarianceParameters):
    r"""Structured parameters of a fractionally integrated variance draw.

    The variance is an intercept plus an infinite distributed lag of past squared
    residuals,

    .. math::

       \sigma_t^2 = \omega^{\ast} + \sum_{k \ge 1} \lambda_k \varepsilon_{t-k}^2,
       \qquad
       \lambda(L) = 1 - (1 - \beta L)^{-1} (1 - \phi L) (1 - L)^d,

    truncated at a fixed number of lags. :attr:`d` governs how slowly the weights
    :math:`\lambda_k` die out, hyperbolically for :math:`0 < d < 1`, so a shock to
    volatility is neither absorbed geometrically nor permanent; :attr:`phi` and
    :attr:`beta` shape the first few weights. The weights are generated by
    :func:`~cultivars_engine._core._recursions._arch_infinity_weights` and applied
    by :func:`~cultivars_engine._core._recursions._arch_infinity_variance`, which
    also fixes how the intercept :math:`\omega^{\ast}` is formed from
    :attr:`~_VarianceParameters.omega`.

    Attributes:
        phi: Short-memory numerator weight, in ``(0, 1)``.
        d: Fractional integration order, in ``(0, 1)``.
        beta: Denominator weight, in ``(0, 1)``.

    See Also:
        * :meth:`._FractionalVarianceObjective.unpack` -- returns an instance.

    Example:
        >>> import numpy as np
        >>> params = _FractionalVarianceParameters(
        ...     mean=np.zeros(0), omega=0.05, phi=0.2, d=0.4, beta=0.5
        ... )
        >>> isinstance(params, _VarianceParameters), params.d
        (True, 0.4)
    """

    phi: float
    """Short-memory numerator weight, in ``(0, 1)``."""
    d: float
    """Fractional integration order of the variance, in ``(0, 1)``."""
    beta: float
    """Denominator weight, in ``(0, 1)``."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _SmoothTransitionParameters:
    r"""Structured parameters of a smooth-transition draw.

    The regime coefficients are absent by design: they are concentrated out and
    recovered by :meth:`._SmoothTransitionObjective.least_squares`.

    With :math:`u_t = (z_t - c) / s` the transition variable centered at
    :attr:`threshold` (:math:`c`) and divided by the scale the objective holds
    fixed, the two parameters define the weight on the upper regime,

    .. math::

       G(u_t) = \frac{1}{1 + \exp(-\gamma u_t)}
       \quad \text{(logistic)},
       \qquad
       G(u_t) = 1 - \exp(-\gamma u_t^2)
       \quad \text{(exponential)},

    with :attr:`gamma` as :math:`\gamma > 0`. The logistic weight moves
    monotonically from one regime to the other as :math:`z_t` crosses the
    threshold; the exponential weight is symmetric about it, so the outer regime
    applies on both sides. A large :math:`\gamma` approaches a discrete threshold
    model in the logistic case.

    Attributes:
        gamma: Transition speed, strictly positive.
        threshold: Transition location, on the scale of the transition variable.

    See Also:
        * :meth:`._SmoothTransitionObjective.unpack` -- returns an instance.
        * :meth:`._VectorSmoothTransitionObjective.unpack` -- returns an
          instance.

    Example:
        At the threshold the logistic weight is one half, whatever the
        slope:

        >>> import numpy as np
        >>> params = _SmoothTransitionParameters(gamma=4.0, threshold=1.5)
        >>> float(1.0 / (1.0 + np.exp(-params.gamma * (1.5 - params.threshold))))
        0.5
    """

    gamma: float
    """Transition speed, strictly positive."""
    threshold: float
    """Transition location, on the scale of the transition variable."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _StructuralParameters:
    """The variance-and-cycle parameter record of a structural model.

    Fields for components the specification excludes are ``None``; the
    builder and the objective agree on that convention, so the record is
    the single meeting point between the flat optimizer vector and the
    system matrices.

    Attributes:
        sigma2_irregular: Observation noise variance.
        sigma2_level: Level innovation variance, or ``None`` when the
            level is smooth (no own noise).
        sigma2_slope: Slope innovation variance, or ``None`` without a
            stochastic slope.
        cycle_rho: Cycle damping in ``(0, 1)``, or ``None``.
        cycle_freq: Cycle frequency in ``(0, pi)``, or ``None``.
        sigma2_cycle: Cycle innovation variance, or ``None``.
        sigma2_seasonal: Shared seasonal innovation variance, or ``None``.

    See Also:
        * :meth:`._StructuralObjective.unpack` -- returns an instance.
        * :attr:`._StructuralFit.params` -- holds an instance.

    Example:
        A local level with a quarterly seasonal: the slope and the cycle
        fields are ``None``, and the builder reads the rest.

        >>> from cultivars_engine._internals._systems import _structural_matrices
        >>> params = _StructuralParameters(
        ...     sigma2_irregular=1.0,
        ...     sigma2_level=0.1,
        ...     sigma2_slope=None,
        ...     cycle_rho=None,
        ...     cycle_freq=None,
        ...     sigma2_cycle=None,
        ...     sigma2_seasonal=0.05,
        ... )
        >>> slices = _structural_matrices(params, trend="level", cycle=False, seasonal=4)[-1]
        >>> slices
        {'level': slice(0, 1, None), 'seasonal': slice(1, 4, None)}
    """

    sigma2_irregular: float
    """Observation noise variance."""
    sigma2_level: float | None
    """Level innovation variance; ``None`` when the level has no noise of its own."""
    sigma2_slope: float | None
    """Slope innovation variance; ``None`` without a stochastic slope."""
    cycle_rho: float | None
    """Cycle damping, in ``(0, 1)``; ``None`` without a cycle."""
    cycle_freq: float | None
    """Cycle frequency in radians, in ``(0, pi)``; ``None`` without a cycle."""
    sigma2_cycle: float | None
    """Cycle innovation variance; ``None`` without a cycle.

    Shared by both cycle states.
    """
    sigma2_seasonal: float | None
    """Seasonal innovation variance; ``None`` without a seasonal.

    Shared by every harmonic.
    """


@dataclass(frozen=True, kw_only=True, slots=True)
class _NelsonSiegelParameters:
    r"""The parameter record of the dynamic Nelson-Siegel state space.

    The yield at maturity :math:`\tau` loads on three latent factors, level,
    slope and curvature,

    .. math::

       y_t(\tau) = L_t + S_t\, \frac{1 - e^{-\lambda \tau}}{\lambda \tau}
       + C_t \left( \frac{1 - e^{-\lambda \tau}}{\lambda \tau}
       - e^{-\lambda \tau} \right)
       + e_t(\tau),

    and the factor vector :math:`f_t = (L_t, S_t, C_t)^\top` follows a first-order
    autoregression with a diagonal coefficient matrix,

    .. math::

       f_{t+1} - \mu = A\, (f_t - \mu) + \eta_{t+1},
       \qquad \eta_t \sim \mathcal{N}(0, C C^\top).

    :attr:`decay` is :math:`\lambda`, :attr:`mu` is :math:`\mu`, :attr:`ar` is the
    diagonal of :math:`A`, :attr:`state_chol` is the lower-triangular :math:`C`
    and :attr:`obs_var` holds the variances of the measurement errors
    :math:`e_t(\tau)`, one per maturity and mutually uncorrelated. The loadings
    are evaluated by
    :func:`~cultivars_engine._core._polynomials._nelson_siegel_loadings`.
    :math:`\lambda` fixes the maturity at which the curvature loading peaks, so
    it is identified by the shape of the cross-section, not by the dynamics.

    Attributes:
        decay: The loading decay :math:`\lambda`, strictly positive.
        mu: Factor means, shape ``(3,)``.
        ar: Diagonal factor persistences, shape ``(3,)``, each in
            ``(-1, 1)``.
        state_chol: Lower-Cholesky factor of the factor innovation
            covariance, shape ``(3, 3)``.
        obs_var: Per-maturity measurement variances, shape ``(p,)``.

    See Also:
        * :meth:`._NelsonSiegelObjective.unpack` -- returns an instance.
        * :attr:`._NelsonSiegelFit.params` -- holds an instance.
        * :attr:`._DecayNelsonSiegelObjective.warm` -- holds an instance.

    Example:
        The innovation covariance of the factors is the product of the
        stored factor with its transpose:

        >>> import numpy as np
        >>> params = _NelsonSiegelParameters(
        ...     decay=0.06,
        ...     mu=np.array([5.0, -1.0, 0.5]),
        ...     ar=np.array([0.95, 0.9, 0.8]),
        ...     state_chol=np.array([[0.2, 0.0, 0.0], [0.1, 0.3, 0.0], [0.0, 0.0, 0.4]]),
        ...     obs_var=0.01 * np.ones(4),
        ... )
        >>> (params.state_chol @ params.state_chol.T).round(2)[1].tolist()
        [0.02, 0.1, 0.0]
    """

    decay: float
    r"""The loading decay :math:`\lambda`, strictly positive."""
    mu: npt.NDArray[np.float64]
    """Means of the level, slope, and curvature factors, ``(3,)``."""
    ar: npt.NDArray[np.float64]
    """Diagonal factor persistences, ``(3,)``, each in ``(-1, 1)``."""
    state_chol: npt.NDArray[np.float64]
    """Lower-Cholesky factor of the factor innovation covariance, ``(3, 3)``."""
    obs_var: npt.NDArray[np.float64]
    """Measurement variances, one per maturity, ``(p,)``."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _StochasticVolatilityParameters:
    r"""The parameter record of the log-AR(1) stochastic-volatility model.

    The log variance follows
    :math:`h_{t+1} = \mu + \phi (h_t - \mu) + \sigma \eta_t` and the
    observation is :math:`y_t = c + \exp(h_t / 2)\, \varepsilon_t`.

    Attributes:
        mu: Unconditional mean of the log variance.
        phi: Persistence of the log variance, in ``(-1, 1)``.
        sigma2: Innovation variance of the log variance, strictly positive.
        mean: The observation mean ``c``, or ``0.0`` when the mean is fixed
            at zero.
        nu: Degrees of freedom of Student-t observation noise, or ``None``
            for Gaussian noise.
        rho: Correlation between the observation and log-variance
            innovations (leverage); ``0.0`` for none.

    See Also:
        * :meth:`._StochasticVolatilityModel._unpack` -- returns an instance.
        * :meth:`._QuasiVolatilityObjective.unpack` -- returns an instance.
        * :attr:`._StochasticVolatilityFit.params` -- holds an instance.

    Example:
        >>> params = _StochasticVolatilityParameters(
        ...     mu=-1.0, phi=0.9, sigma2=0.04, mean=0.0, rho=-0.5
        ... )
        >>> params.heavy_tailed, params.leveraged
        (False, True)
        >>> round(params.stationary_variance, 4), round(0.04 / (1.0 - 0.81), 4)
        (0.2105, 0.2105)
    """

    mu: float
    """Unconditional mean of the log variance."""
    phi: float
    """Persistence of the log variance, in ``(-1, 1)``."""
    sigma2: float
    """Innovation variance of the log variance, strictly positive."""
    mean: float
    """The observation mean ``c``; ``0.0`` when the mean is fixed at zero."""
    nu: float | None = None
    """Degrees of freedom of Student-t observation noise; ``None`` for Gaussian noise."""
    rho: float = 0.0
    """Correlation between the two innovations; ``0.0`` for none.

    Between the observation shock and the shock that moves the next log
    variance.
    """

    @property
    def stationary_variance(self) -> float:
        r"""The unconditional variance of the log variance.

        Returns:
            :math:`\sigma^2 / (1 - \phi^2)`. The value is meaningful only for
            :math:`|\phi| < 1`, which is not checked.
        """
        return float(self.sigma2 / (1.0 - self.phi**2))

    @property
    def heavy_tailed(self) -> bool:
        """Whether the observation noise is Student-t.

        Returns:
            ``True`` when ``nu`` is set.
        """
        return self.nu is not None

    @property
    def leveraged(self) -> bool:
        """Whether the innovations are correlated.

        Returns:
            ``True`` when ``rho`` is not exactly zero.
        """
        return self.rho != 0.0


@dataclass(frozen=True, kw_only=True, slots=True)
class _TrendVolatilityParameters:
    r"""The parameter record of the unobserved-components stochastic-volatility model.

    Stock and Watson's (2007) trend-inflation model: ``y_t = tau_t + exp(h_t
    / 2) eps_t``, :math:`\tau_{t+1} = \tau_t + \exp(q_t / 2)\, \eta_t`, with
    the two log variances random walks.

    Attributes:
        gamma2_irregular: Random-walk variance of the irregular's log
            variance :math:`h_t`.
        gamma2_trend: Random-walk variance of the trend innovation's log
            variance :math:`q_t`.
        h0: Initial log variance of the irregular.
        q0: Initial log variance of the trend innovation.
        tau0: Initial trend level.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._trend_volatility_state_space`
          -- builds the state space from the record.
        * :class:`~cultivars_engine._internals._priors._RandomWalkVolatilityPrior`
          -- the prior on the two variances.

    Example:
        The record feeds the emitter, whose state is the trend and the two
        log variances:

        >>> from cultivars_engine._internals._emitters import _trend_volatility_state_space
        >>> params = _TrendVolatilityParameters(
        ...     gamma2_irregular=0.04, gamma2_trend=0.04, h0=0.0, q0=-2.0, tau0=1.0
        ... )
        >>> _trend_volatility_state_space(params).k_states
        3
    """

    gamma2_irregular: float
    """Random-walk step variance of :math:`h_t`, the irregular's log variance."""
    gamma2_trend: float
    """Random-walk step variance of :math:`q_t`, the trend innovation's log variance."""
    h0: float
    """Initial log variance of the irregular."""
    q0: float
    """Initial log variance of the trend innovation."""
    tau0: float
    """Initial trend level."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _DecayNelsonSiegelParameters:
    """The dynamic Nelson-Siegel record with a time-varying loading decay.

    Extends :class:`_NelsonSiegelParameters` with an AR(1) in the log
    decay: ``log lambda_{t+1} = log_decay_mean + decay_ar (log lambda_t -
    log_decay_mean) + decay_sd eta_t``. The constant-decay model is the
    limit ``decay_ar = 0``, ``decay_sd = 0``.

    Attributes:
        mu: Factor means, shape ``(3,)``.
        ar: Diagonal factor persistences, shape ``(3,)``, each in
            ``(-1, 1)``.
        state_chol: Lower-Cholesky factor of the factor innovation
            covariance, shape ``(3, 3)``.
        obs_var: Per-maturity measurement variances, shape ``(p,)``.
        log_decay_mean: Unconditional mean of the log decay.
        decay_ar: Persistence of the log decay, in ``(-1, 1)``.
        decay_sd: Innovation standard deviation of the log decay,
            nonnegative.

    See Also:
        * :meth:`._DecayNelsonSiegelObjective.unpack` -- returns an instance.
        * :attr:`._DecayNelsonSiegelFit.params` -- holds an instance.

    Example:
        The decay is stored in logs and read back through the property:

        >>> import numpy as np
        >>> params = _DecayNelsonSiegelParameters(
        ...     mu=np.array([5.0, -1.0, 0.5]),
        ...     ar=np.array([0.95, 0.9, 0.8]),
        ...     state_chol=0.1 * np.eye(3),
        ...     obs_var=0.01 * np.ones(4),
        ...     log_decay_mean=float(np.log(0.06)),
        ...     decay_ar=0.9,
        ...     decay_sd=0.05,
        ... )
        >>> round(params.decay, 6)
        0.06
    """

    mu: npt.NDArray[np.float64]
    """Means of the level, slope, and curvature factors, ``(3,)``."""
    ar: npt.NDArray[np.float64]
    """Diagonal factor persistences, ``(3,)``, each in ``(-1, 1)``."""
    state_chol: npt.NDArray[np.float64]
    """Lower-Cholesky factor of the factor innovation covariance, ``(3, 3)``."""
    obs_var: npt.NDArray[np.float64]
    """Measurement variances, one per maturity, ``(p,)``."""
    log_decay_mean: float
    """Unconditional mean of the log decay."""
    decay_ar: float
    """Persistence of the log decay, in ``(-1, 1)``."""
    decay_sd: float
    """Innovation standard deviation of the log decay, nonnegative."""

    @property
    def decay(self) -> float:
        """The unconditional (median) decay ``exp(log_decay_mean)``.

        Returns:
            The decay at the mean of its log, strictly positive.
        """
        return float(np.exp(self.log_decay_mean))


@dataclass(frozen=True, kw_only=True, slots=True)
class _LongMemoryVolatilityParameters:
    r"""The parameter record of the long-memory stochastic-volatility model.

    The log variance is :math:`h_t = \mu + v_t` with ``(1 - phi L)(1 - L)**d
    v_t = eta_t``, an ARFIMA(1, d, 0) whose fractional order ``d`` in ``(0,
    0.5)`` is what makes volatility shocks decay hyperbolically rather than
    geometrically; the observation is
    :math:`y_t = c + \exp(h_t / 2)\, \varepsilon_t`.

    Attributes:
        mu: Level of the log variance.
        d: Fractional differencing order of the log variance, in ``(-0.5, 0.5)``.
        sigma2: Innovation variance of the fractional noise, strictly positive.
        phi: Short-memory AR(1) coefficient of the log variance, in
            ``(-1, 1)``; ``0.0`` when the law is pure fractional noise.
        mean: The observation mean ``c``, or ``0.0`` when fixed at zero.

    See Also:
        * :meth:`._WhittleVolatilityObjective.unpack` -- returns an instance.
        * :attr:`._LongMemoryVolatilityFit.params` -- holds an instance.

    Example:
        >>> params = _LongMemoryVolatilityParameters(
        ...     mu=-1.0, d=0.3, sigma2=0.04, phi=0.5, mean=0.0
        ... )
        >>> params.d, params.phi
        (0.3, 0.5)
    """

    mu: float
    """Level of the log variance."""
    d: float
    """Fractional differencing order of the log variance."""
    sigma2: float
    """Innovation variance of the fractional noise, strictly positive."""
    phi: float
    """Short-memory AR(1) coefficient of the log variance.

    ``0.0`` for pure fractional noise.
    """
    mean: float
    """The observation mean ``c``; ``0.0`` when fixed at zero."""
