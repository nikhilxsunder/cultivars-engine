# filepath: /src/cultivars_engine/_internals/_emitters.py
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
r"""Emitters: parameter records to state-space systems on the substrates.

An emitter takes the parameter record of one model and returns the
state space that model is filtered on. The general nonlinear form is

.. math::

   \alpha_{t+1} = f(\alpha_t) + \eta_t, \qquad
   y_t = g(\alpha_t) + \varepsilon_t, \qquad
   \eta_t \sim \mathcal{N}(0, Q), \quad
   \varepsilon_t \sim \mathcal{N}(0, R) ,

the additive-Gaussian form, which the extended, the unscented and the
particle filters all read. A model leaves that form by supplying a
hook: its own measurement density, its own transition sampler, or a
transition that conditions on the previous observation. A system
with a hook is read by the particle filter alone.

Two commitments shape the module. First, which hooks a model needs
is a modeling statement, so each emitter is written for one model
and states in its docstring which filters can read the system it
emits and why. Second, an emitter builds and does not estimate: it
is a deterministic function of the record, called once for every
evaluation of a likelihood, and holds no data.

Layout. On the nonlinear substrate: :func:`_volatility_state_space`
(stochastic volatility, outside the additive form),
:func:`_trend_volatility_state_space` (unobserved components with
stochastic volatility, outside it),
:func:`_decay_nelson_siegel_state_space` (Nelson-Siegel with a
time-varying decay, inside it) and :func:`_pruned_state_space` (the
second-order perturbation solution, inside it). On the
linear-Gaussian substrate, for systems that are linear after a
transformation or an approximation:
:func:`_quasi_volatility_state_space` and
:func:`_long_memory_quasi_state_space` (the log-squared
linearizations) and :func:`_linear_state_space` (the first-order
perturbation solution). :func:`_log_scale_mixture_moments` supplies
two constants of the heavy-tailed linearization. The linear
substrate builds the structural and the Nelson-Siegel systems
itself, in ``_from_structural_system`` and
``_from_nelson_siegel_system``.

References:
    Harvey, A., Ruiz, E., & Shephard, N. (1994). Multivariate
    stochastic variance models. *Review of Economic Studies*, 61(2),
    247-264.

    Andreasen, M. M., Fernandez-Villaverde, J., & Rubio-Ramirez, J. F.
    (2018). The pruned state-space system for non-linear DSGE
    models: Theory and empirical applications. *Review of Economic
    Studies*, 85(1), 1-49.

Example:
    The same parameter record emits a system outside the additive
    form for the exact model and a linear-Gaussian one for its
    linearization:

    >>> from cultivars_engine._internals._emitters import (
    ...     _quasi_volatility_state_space,
    ...     _volatility_state_space,
    ... )
    >>> from cultivars_engine._internals._parameters import _StochasticVolatilityParameters
    >>> params = _StochasticVolatilityParameters(mu=-1.0, phi=0.9, sigma2=0.04, mean=0.0)
    >>> exact = _volatility_state_space(params)
    >>> type(exact).__name__, exact.is_additive_gaussian
    ('_NonlinearStateSpace', False)
    >>> type(_quasi_volatility_state_space(params)).__name__
    '_LinearGaussianStateSpace'
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, gammaln, polygamma

from .._core._defaults import (
    _LOG_2PI,
    _LOG_CHI2_MEAN,
    _LOG_CHI2_VAR,
)
from .._core._matrices import (
    _companion_matrix,
    _discrete_lyapunov,
)
from .._core._transforms import (
    _fractional_difference_weights,
)
from ..exceptions import SpecificationError
from ._parameters import (
    _DecayNelsonSiegelParameters,
    _LongMemoryVolatilityParameters,
    _StochasticVolatilityParameters,
    _TrendVolatilityParameters,
)
from ._solutions import _PerturbationSolution
from ._substrates import _LinearGaussianStateSpace, _NonlinearStateSpace

__all__ = [
    "_decay_nelson_siegel_state_space",
    "_linear_state_space",
    "_log_scale_mixture_moments",
    "_long_memory_quasi_state_space",
    "_pruned_state_space",
    "_quasi_volatility_state_space",
    "_trend_volatility_state_space",
    "_volatility_state_space",
]


def _log_scale_mixture_moments(nu: float) -> tuple[float, float]:
    r"""Mean and variance of :math:`\log \lambda` for the Student-t mixing scale.

    The mixing scale is :math:`\lambda \sim \mathcal{IG}(\nu/2, \nu/2)`.

    Under the Student-t scale mixture
    :math:`\log \varepsilon^2 = \log z^2 + \log \lambda`, so the linearized
    measurement noise of the quasi-likelihood shifts by these two moments:
    :math:`\mathbb{E}[\log \lambda] = \log(\nu/2) - \psi(\nu/2)` and
    :math:`\operatorname{Var}[\log \lambda] = \psi'(\nu/2)`.

    Args:
        nu: Degrees of freedom of the Student-t observation noise.

    Returns:
        The mean and the variance of :math:`\log \lambda`.

    Note:
        ``nu`` is not validated; it must be positive.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._quasi_volatility_state_space`
          -- which shifts the measurement noise by these moments.

    Example:
        The two moments against a simulation of the mixing scale:

        >>> import numpy as np
        >>> mean, variance = _log_scale_mixture_moments(5.0)
        >>> round(mean, 4), round(variance, 4)
        (0.2131, 0.4904)
        >>> rng = np.random.default_rng(0)
        >>> log_scale = -np.log(rng.gamma(2.5, 1.0 / 2.5, 200000))
        >>> bool(abs(log_scale.mean() - mean) < 0.01), bool(abs(log_scale.var() - variance) < 0.01)
        (True, True)
    """
    half = 0.5 * nu
    return float(np.log(half) - digamma(np.float64(half))), float(polygamma(1, half))


def _volatility_state_space(
    params: _StochasticVolatilityParameters,
) -> _NonlinearStateSpace:
    r"""The stochastic-volatility model on the nonlinear substrate.

    The state is the log variance :math:`h_t` with a linear-Gaussian
    transition; the measurement :math:`y_t = c + \exp(h_t / 2)\, \varepsilon_t` is
    *multiplicative* in the state, so the Gaussian measurement density is
    replaced through ``observation_loglik`` and the emitted system is
    outside the additive form: the extended and unscented filters refuse
    it, and the particle filter is the reader. The ``observation`` map
    returns the observation mean ``c`` so the shape contract is honored;
    ``obs_cov`` is a placeholder the particle filter ignores.

    Heavy tails replace the Gaussian measurement density by the Student-t
    one. Leverage enters through ``observed_transition``: given the return,
    :math:`h_{t+1} = \mu + \phi (h_t - \mu) + \sigma \rho\, \varepsilon_t`
    with residual noise variance :math:`\sigma^2 (1 - \rho^2)`, which keeps
    the transition density intact for the particle smoother. The two
    departures are not combined: with heavy tails the correlated innovation
    is the Gaussian kernel :math:`z_t` rather than :math:`\varepsilon_t`,
    and recovering it from the return needs the mixture variable in the
    state, which this emitter does not carry.

    Args:
        params: The parameter record.

    Returns:
        The nonlinear state-space model.

    Raises:
        SpecificationError: If both ``nu`` and ``rho`` are set.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._quasi_volatility_state_space`
          -- the linearization of the same model.
        * :class:`~cultivars_engine._internals._parameters._StochasticVolatilityParameters`
          -- the record read.
        * :func:`~cultivars_engine._internals._simulators._simulate_stochastic_volatility`
          -- paths from the same law.
        * :meth:`._NonlinearStateSpace.particle_filter` -- the reader.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._parameters import _StochasticVolatilityParameters
        >>> params = _StochasticVolatilityParameters(mu=-1.0, phi=0.9, sigma2=0.04, mean=0.1)

        >>> model = _volatility_state_space(params)
        >>> model.k_states, model.k_endog, model.is_additive_gaussian
        (1, 1, False)

        The filters of the additive form refuse it, and the particle filter
        reads it:

        >>> y = np.array([0.3, -0.5, 0.2, 0.9, -0.1])
        >>> model.unscented_filter(y)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the unscented filter is defined only ...
        >>> result = model.particle_filter(y, n_particles=200, seed=0)
        >>> bool(np.isfinite(result.loglikelihood))
        True
    """
    mu, phi, sigma2, mean = params.mu, params.phi, params.sigma2, params.mean
    nu, rho = params.nu, params.rho
    if nu is not None and rho != 0.0:
        raise SpecificationError(
            "heavy tails and leverage are not offered together: the leverage "
            "correlation attaches to the Gaussian kernel of the t innovation, "
            "which the return alone does not reveal. Fit one departure at a time."
        )

    def transition(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Mean-reverting step of the log variance for a batch of states.

        Maps ``(n, 1)`` to ``(n, 1)``.
        """
        return mu + phi * (np.asarray(states, dtype=np.float64) - mu)

    def observation(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The constant observation mean for every particle, ``(n, 1) -> (n, 1)``."""
        return np.full((np.asarray(states).shape[0], 1), mean)

    if nu is None:

        def observation_loglik(
            y: npt.NDArray[np.float64], states: npt.NDArray[np.float64]
        ) -> npt.NDArray[np.float64]:
            """Gaussian log density of ``y`` given each particle's log variance."""
            h = np.asarray(states, dtype=np.float64)[:, 0]
            residual = float(y[0]) - mean
            return -0.5 * (_LOG_2PI + h + residual**2 * np.exp(-h))

    else:
        constant = float(
            gammaln(np.float64(0.5 * (nu + 1.0)))
            - gammaln(np.float64(0.5 * nu))
            - 0.5 * np.log(nu * np.pi)
        )

        def observation_loglik(
            y: npt.NDArray[np.float64], states: npt.NDArray[np.float64]
        ) -> npt.NDArray[np.float64]:
            """Student-t log density of ``y`` given each particle's log variance."""
            h = np.asarray(states, dtype=np.float64)[:, 0]
            residual = float(y[0]) - mean
            return constant - 0.5 * h - 0.5 * (nu + 1.0) * np.log1p(residual**2 * np.exp(-h) / nu)

    observed_transition = None
    state_cov = sigma2
    if rho != 0.0:
        state_cov = sigma2 * (1.0 - rho**2)
        loading = float(np.sqrt(sigma2) * rho)

        def observed_transition(
            states: npt.NDArray[np.float64], y_prev: npt.NDArray[np.float64]
        ) -> npt.NDArray[np.float64]:
            """Next log-variance mean given the previous return, which carries the leverage.

            A missing previous observation falls back to the unconditional step.
            """
            h = np.asarray(states, dtype=np.float64)
            previous = float(y_prev[0])
            if not np.isfinite(previous):
                return mu + phi * (h - mu)
            eps = (previous - mean) * np.exp(-0.5 * h)
            return mu + phi * (h - mu) + loading * eps

    return _NonlinearStateSpace(
        transition,
        observation,
        state_cov=[[state_cov]],
        obs_cov=[[1.0]],
        initial_state=[mu],
        initial_state_cov=[[params.stationary_variance]],
        observation_loglik=observation_loglik,
        observed_transition=observed_transition,
    )


def _quasi_volatility_state_space(
    params: _StochasticVolatilityParameters,
) -> _LinearGaussianStateSpace:
    r"""The Harvey-Ruiz-Shephard linearization on the linear substrate.

    Squaring and taking logs,
    :math:`\log (y_t - c)^2 = h_t + \log \varepsilon_t^2`, and
    :math:`\log \varepsilon_t^2` is replaced by a Gaussian with its mean
    ``-1.2704`` and variance :math:`\pi^2 / 2`. The Kalman filter on this
    system yields the *quasi*-likelihood: consistent for the parameters, not
    the exact likelihood, and the estimator that seeds both the Gibbs
    sampler and the particle chain. Under Student-t noise the moments shift
    by those of :math:`\log \lambda` (Ruiz 1994); the degrees of freedom are
    identified there only through the white part of the linearized noise
    variance, which the summary says.

    The emitted system is

    .. math::

       \log (y_t - c)^2 = h_t + \bar\kappa + \xi_t, \qquad
       h_{t+1} = \mu (1 - \phi) + \phi h_t + \sigma \eta_t ,

    with :math:`\bar\kappa` and :math:`\operatorname{Var} \xi_t` the mean
    and variance of :math:`\log \varepsilon_t^2`, started from the
    stationary law of :math:`h_t`.

    Args:
        params: The parameter record.

    Returns:
        The linear-Gaussian state-space model in the log-squared data.

    Raises:
        SpecificationError: If the record carries leverage, whose
            linearization needs the sign of the return as a second
            observation and is not offered here.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._volatility_state_space`
          -- the exact model.
        * :func:`~cultivars_engine._internals._emitters._log_scale_mixture_moments`
          -- the shift under heavy tails.
        * :data:`~cultivars_engine._core._defaults._LOG_CHI2_MEAN` -- and
          ``_LOG_CHI2_VAR``, the two Gaussian moments.

    References:
        Harvey, A., Ruiz, E., & Shephard, N. (1994). Multivariate stochastic
        variance models. *Review of Economic Studies*, 61(2), 247-264.

        Ruiz, E. (1994). Quasi-maximum likelihood estimation of stochastic
        volatility models. *Journal of Econometrics*, 63(1), 289-306.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._parameters import _StochasticVolatilityParameters
        >>> params = _StochasticVolatilityParameters(mu=-1.0, phi=0.9, sigma2=0.04, mean=0.1)

        >>> model = _quasi_volatility_state_space(params)
        >>> model.k_states, model.k_endog
        (1, 1)

        The quasi-likelihood is evaluated on the log of the squared,
        demeaned data:

        >>> y = np.array([0.3, -0.5, 0.2, 0.9, -0.1])
        >>> bool(np.isfinite(model.loglikelihood(np.log((y - params.mean) ** 2))))
        True

        A record with leverage is refused:

        >>> leverage = _StochasticVolatilityParameters(
        ...     mu=-1.0, phi=0.9, sigma2=0.04, mean=0.1, rho=-0.5
        ... )
        >>> _quasi_volatility_state_space(leverage)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the quasi-likelihood linearization ...
    """
    if params.rho != 0.0:
        raise SpecificationError(
            "the quasi-likelihood linearization discards the sign of the return, "
            "which is exactly what leverage acts through; the Harvey-Shephard "
            "sign-augmented system is not offered. Use the particle likelihood."
        )
    noise_mean, noise_var = _LOG_CHI2_MEAN, _LOG_CHI2_VAR
    if params.nu is not None:
        shift_mean, shift_var = _log_scale_mixture_moments(params.nu)
        noise_mean += shift_mean
        noise_var += shift_var
    return _LinearGaussianStateSpace(
        np.ones((1, 1)),
        np.array([[noise_var]]),
        np.array([[params.phi]]),
        np.eye(1),
        np.array([[params.sigma2]]),
        obs_intercept=np.array([noise_mean]),
        state_intercept=np.array([params.mu * (1.0 - params.phi)]),
        initial_state=np.array([params.mu]),
        initial_state_cov=np.array([[params.stationary_variance]]),
    )


def _trend_volatility_state_space(
    params: _TrendVolatilityParameters,
) -> _NonlinearStateSpace:
    r"""The unobserved-components stochastic-volatility model on the substrate.

    The state is ``(tau_t, h_t, q_t)``: the trend, the log variance of the
    irregular, and the log variance of the trend innovation. The trend's
    innovation variance depends on the state, so the transition noise is not
    additive: ``transition_sampler`` draws the state, and
    ``observation_loglik`` reads
    :math:`y_t \sim \mathcal{N}(\tau_t, \exp(h_t))`. Both hooks place the
    system outside the additive form, so only the particle filter reads it;
    the Gibbs sampler is the model's primary estimator and this emitter is
    for the likelihood and for filtering new data.

    .. math::

       y_t = \tau_t + e^{h_t / 2} \varepsilon_t, \qquad
       \tau_{t+1} = \tau_t + e^{q_t / 2} \eta_t, \qquad
       h_{t+1} = h_t + \gamma_h \nu_{h,t}, \qquad
       q_{t+1} = q_t + \gamma_q \nu_{q,t} .

    Args:
        params: The parameter record.

    Returns:
        The nonlinear state-space model.

    Note:
        The initial covariance is fixed and not a parameter: ten times the
        initial irregular variance for the trend, and one for each log
        variance.

    See Also:
        * :class:`~cultivars_engine._internals._parameters._TrendVolatilityParameters`
          -- the record read.
        * :class:`~cultivars.univariate.stochastic_volatility.UCSV` -- the
          public model.

    References:
        Stock, J. H., & Watson, M. W. (2007). Why has U.S. inflation become
        harder to forecast? *Journal of Money, Credit and Banking*, 39(s1),
        3-33.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._parameters import _TrendVolatilityParameters
        >>> params = _TrendVolatilityParameters(
        ...     gamma2_irregular=0.04, gamma2_trend=0.04, h0=0.0, q0=-2.0, tau0=1.0
        ... )
        >>> model = _trend_volatility_state_space(params)
        >>> model.k_states, model.k_endog, model.is_additive_gaussian
        (3, 1, False)
        >>> y = 1.0 + np.array([0.3, -0.5, 0.2, 0.9, -0.1])
        >>> bool(np.isfinite(model.particle_filter(y, n_particles=200, seed=0).loglikelihood))
        True
    """
    g_h, g_q = float(params.gamma2_irregular), float(params.gamma2_trend)

    def transition(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The state mean under the random-walk law: the states themselves."""
        return np.asarray(states, dtype=np.float64)

    def transition_sampler(
        states: npt.NDArray[np.float64], rng: np.random.Generator
    ) -> npt.NDArray[np.float64]:
        """Draw the next ``(tau, h, q)`` for each particle.

        The trend step uses the current ``q``.
        """
        block = np.asarray(states, dtype=np.float64)
        count = block.shape[0]
        out = np.empty_like(block)
        out[:, 0] = block[:, 0] + np.exp(0.5 * block[:, 2]) * rng.standard_normal(count)
        out[:, 1] = block[:, 1] + np.sqrt(g_h) * rng.standard_normal(count)
        out[:, 2] = block[:, 2] + np.sqrt(g_q) * rng.standard_normal(count)
        return out

    def observation(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The trend, the first state column, as the observation mean."""
        return np.asarray(states, dtype=np.float64)[:, :1]

    def observation_loglik(
        y: npt.NDArray[np.float64], states: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        r"""Gaussian log density of ``y`` around the trend of each particle.

        The variance is :math:`\exp(h)`.
        """
        block = np.asarray(states, dtype=np.float64)
        gap = float(y[0]) - block[:, 0]
        return -0.5 * (_LOG_2PI + block[:, 1] + gap**2 * np.exp(-block[:, 1]))

    state_cov = np.diag([np.exp(params.q0), g_h, g_q])
    return _NonlinearStateSpace(
        transition,
        observation,
        state_cov=state_cov,
        obs_cov=[[np.exp(params.h0)]],
        initial_state=[params.tau0, params.h0, params.q0],
        initial_state_cov=np.diag([np.exp(params.h0) * 10.0, 1.0, 1.0]),
        transition_sampler=transition_sampler,
        observation_loglik=observation_loglik,
    )


def _decay_nelson_siegel_state_space(
    params: _DecayNelsonSiegelParameters,
    maturities: npt.NDArray[np.float64],
) -> _NonlinearStateSpace:
    r"""The dynamic Nelson-Siegel model with a time-varying decay on the substrate.

    The state is ``(level, slope, curvature, log lambda)``; the transition
    is linear-Gaussian (diagonal AR(1) in each), and the measurement
    :math:`y_t(\tau) = L_t + S_t\, s(\tau, \lambda_t) + C_t\, c(\tau, \lambda_t)`
    is nonlinear only through the loadings' dependence on :math:`\lambda_t`.
    The system is additive-Gaussian, so the extended, unscented, and
    particle filters all read it; the unscented filter is the default reader
    because the loadings are smooth and bounded. The likelihoods those
    filters report are Gaussian approximations, labeled as such by the
    public result.

    The two loadings are

    .. math::

       s(\tau, \lambda) = \frac{1 - e^{-\lambda \tau}}{\lambda \tau},
       \qquad c(\tau, \lambda) = s(\tau, \lambda) - e^{-\lambda \tau} ,

    and the state starts from the stationary law of the four
    autoregressions.

    Args:
        params: The parameter record.
        maturities: Strictly positive maturities, ``(p,)``.

    Returns:
        The nonlinear state-space model.

    Note:
        ``maturities`` is not checked to be positive, and a persistence of
        one or more in ``ar`` or ``decay_ar`` gives a stationary covariance
        that is infinite or negative. A ``decay_sd`` of zero starts the log
        decay with a variance of ``1e-8``.

    See Also:
        * :class:`~cultivars_engine._internals._parameters._DecayNelsonSiegelParameters`
          -- the record read.
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- whose ``_from_nelson_siegel_system`` builds the model with a
          constant decay.

    References:
        Diebold, F. X., & Li, C. (2006). Forecasting the term structure of
        government bond yields. *Journal of Econometrics*, 130(2), 337-364.

        Koopman, S. J., Mallee, M. I. P., & Van der Wel, M. (2010). Analyzing
        the term structure of interest rates using the dynamic Nelson-Siegel
        model with time-varying parameters. *Journal of Business & Economic
        Statistics*, 28(3), 329-343.

    Example:
        Four states and one observable per maturity, inside the additive
        form, so the unscented filter reads it:

        >>> import numpy as np
        >>> from cultivars_engine._internals._parameters import _DecayNelsonSiegelParameters
        >>> maturities = np.array([3.0, 12.0, 60.0, 120.0])
        >>> params = _DecayNelsonSiegelParameters(
        ...     mu=np.array([5.0, -1.0, 0.5]),
        ...     ar=np.array([0.95, 0.9, 0.8]),
        ...     state_chol=0.1 * np.eye(3),
        ...     obs_var=0.01 * np.ones(4),
        ...     log_decay_mean=float(np.log(0.06)),
        ...     decay_ar=0.9,
        ...     decay_sd=0.05,
        ... )
        >>> model = _decay_nelson_siegel_state_space(params, maturities)
        >>> model.k_states, model.k_endog, model.is_additive_gaussian
        (4, 4, True)
        >>> yields = np.tile(np.array([4.2, 4.4, 4.8, 4.9]), (6, 1))
        >>> bool(np.isfinite(model.unscented_filter(yields).loglikelihood))
        True
    """
    grid = np.asarray(maturities, dtype=np.float64).ravel()
    mu = np.concatenate([params.mu, [params.log_decay_mean]])
    ar = np.concatenate([params.ar, [params.decay_ar]])
    state_cov = np.zeros((4, 4))
    state_cov[:3, :3] = params.state_chol @ params.state_chol.T
    state_cov[3, 3] = params.decay_sd**2

    def transition(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Diagonal AR(1) step of the three factors and the log decay about their means."""
        block = np.asarray(states, dtype=np.float64)
        return mu[None, :] + (block - mu[None, :]) * ar[None, :]

    def observation(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Yields at every maturity from each particle's factors and its own decay.

        The slope loading takes its limit of one where ``decay * maturity``
        is below ``1e-10``.
        """
        block = np.asarray(states, dtype=np.float64)
        decay = np.exp(block[:, 3])[:, None]
        x = decay * grid[None, :]
        safe = np.where(x > 1e-10, x, 1.0)
        slope = np.where(x > 1e-10, (1.0 - np.exp(-x)) / safe, 1.0)
        curvature = slope - np.exp(-x)
        return block[:, :1] + block[:, 1:2] * slope + block[:, 2:3] * curvature

    # diagonal AR with a full innovation covariance: P_ij = Q_ij / (1 - a_i a_j)
    stationary = state_cov / (1.0 - np.outer(ar, ar))
    if params.decay_sd <= 0.0:
        stationary[3, 3] = 1e-8
    return _NonlinearStateSpace(
        transition,
        observation,
        state_cov=state_cov,
        obs_cov=np.diag(params.obs_var),
        initial_state=mu,
        initial_state_cov=stationary,
    )


def _linear_state_space(
    solution: _PerturbationSolution,
    design: npt.NDArray[np.float64],
    intercept: npt.NDArray[np.float64],
    obs_cov: npt.NDArray[np.float64],
) -> _LinearGaussianStateSpace:
    r"""The first-order solution as an exact linear-Gaussian state space.

    The state is the deviation :math:`\hat x_t = x_t - \bar x`, and with
    :math:`D = (D_x, D_y)` the design over states and controls,

    .. math::

       \hat x_{t+1} = h_x \hat x_t + \eta\, \varepsilon_{t+1}, \qquad
       z_t = (D_x + D_y g_x)\, \hat x_t
       + D \begin{pmatrix} \bar x \\ \bar y \end{pmatrix} + d + e_t ,

    started from the stationary covariance of the state.

    Args:
        solution: The perturbation solution; only its first-order blocks are
            read.
        design: Measurement design over the stacked states and controls,
            ``(p, n_x + n_y)``.
        intercept: Measurement intercept, ``(p,)``.
        obs_cov: Measurement-error covariance, ``(p, p)``.

    Returns:
        The linear-Gaussian state space with transition ``h_x`` and state
        noise covariance ``eta @ eta.T``.

    Note:
        The shapes are not checked here; the model that calls the emitter
        validates the measurement blocks first. An unstable ``h_x`` has no
        stationary covariance.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._pruned_state_space` --
          the second-order counterpart.
        * :func:`~cultivars_engine._core._matrices._discrete_lyapunov` -- the
          stationary covariance.
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- the solution read.

    Example:
        One state and one control, both observed. The filter starts from
        the stationary variance of the state, :math:`\eta^2 / (1 - h_x^2)`:

        >>> import numpy as np
        >>> from cultivars_engine._internals._solutions import _PerturbationSolution
        >>> solution = _PerturbationSolution(
        ...     h_x=np.array([[0.8]]), g_x=np.array([[1.5]]), eta=np.array([[0.5]]),
        ...     h_xx=np.zeros((1, 1)), g_xx=np.zeros((1, 1)), h_ss=np.zeros(1),
        ...     g_ss=np.zeros(1), x_ss=np.array([1.0]), y_ss=np.array([2.0]), order=1,
        ... )
        >>> model = _linear_state_space(
        ...     solution, np.eye(2), np.zeros(2), 0.01 * np.eye(2)
        ... )
        >>> model.k_states, model.k_endog
        (1, 2)
        >>> first = model.filter(np.array([[1.0, 2.0]])).predicted_state_cov[0]
        >>> bool(np.isclose(first[0, 0], 0.25 / (1.0 - 0.64)))
        True
    """
    n_x = solution.n_states
    z_full = design @ np.vstack([np.eye(n_x), solution.g_x])
    d_full = design @ np.concatenate([solution.x_ss, solution.y_ss]) + intercept
    noise = solution.eta @ solution.eta.T
    return _LinearGaussianStateSpace(
        z_full,
        obs_cov,
        solution.h_x,
        np.eye(n_x),
        noise,
        obs_intercept=d_full,
        initial_state=np.zeros(n_x),
        initial_state_cov=_discrete_lyapunov(solution.h_x, noise),
    )


def _pruned_state_space(
    solution: _PerturbationSolution,
    design: npt.NDArray[np.float64],
    intercept: npt.NDArray[np.float64],
    obs_cov: npt.NDArray[np.float64],
) -> _NonlinearStateSpace:
    r"""The pruned second-order solution as an additive-Gaussian nonlinear state space.

    The state is ``(x_f, x_s)``: the first-order deviation and the
    second-order deviation. Noise enters only :math:`x_f`, so the state
    covariance is singular and the form is additive-Gaussian, which
    every filter on the substrate accepts.

    .. math::

       x^f_{t+1} = h_x x^f_t + \eta\, \varepsilon_{t+1}, \qquad
       x^s_{t+1} = h_x x^s_t + \tfrac{1}{2} h_{xx} (x^f_t \otimes x^f_t)
       + \tfrac{1}{2} h_{\sigma\sigma} ,

    with the observables read from :math:`x^f_t + x^s_t` and the
    second-order control policy. The first-order state starts at its
    stationary law and the second-order state at its unconditional mean
    :math:`(I - h_x)^{-1} \tfrac{1}{2} \bigl( h_{xx}
    \operatorname{vec}(P^f) + h_{\sigma\sigma} \bigr)` with no initial
    variance.

    Args:
        solution: The second-order perturbation solution.
        design: Measurement design over the stacked states and controls,
            ``(p, n_x + n_y)``.
        intercept: Measurement intercept, ``(p,)``.
        obs_cov: Measurement-error covariance, ``(p, p)``.

    Returns:
        The nonlinear state space over the ``2 * n_x`` pruned states.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._linear_state_space` --
          the first-order counterpart.
        * :func:`~cultivars_engine._internals._simulators._simulate_pruned` --
          the same law run through given shocks.
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- the solution read.

    References:
        Andreasen, M. M., Fernandez-Villaverde, J., & Rubio-Ramirez, J. F.
        (2018). The pruned state-space system for non-linear DSGE models:
        Theory and empirical applications. *Review of Economic Studies*,
        85(1), 1-49.

    Example:
        The pruned system doubles the state and stays inside the additive
        form:

        >>> import numpy as np
        >>> from cultivars_engine._internals._solutions import _PerturbationSolution
        >>> solution = _PerturbationSolution(
        ...     h_x=np.array([[0.8]]), g_x=np.array([[1.5]]), eta=np.array([[0.5]]),
        ...     h_xx=np.array([[0.3]]), g_xx=np.array([[0.4]]), h_ss=np.array([0.1]),
        ...     g_ss=np.array([0.2]), x_ss=np.array([1.0]), y_ss=np.array([2.0]), order=2,
        ... )
        >>> model = _pruned_state_space(solution, np.eye(2), np.zeros(2), 0.01 * np.eye(2))
        >>> model.k_states, model.k_endog, model.is_additive_gaussian
        (2, 2, True)
        >>> y = np.tile(np.array([1.8, 3.2]), (5, 1))
        >>> bool(np.isfinite(model.unscented_filter(y).loglikelihood))
        True
    """
    n_x = solution.n_states
    h_x, h_xx, h_ss = solution.h_x, solution.h_xx, solution.h_ss
    g_x, g_xx, g_ss = solution.g_x, solution.g_xx, solution.g_ss
    x_ss, y_ss = solution.x_ss, solution.y_ss

    def kron_square(block: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Row-wise ``x kron x`` for a batch of states, ``(n, n_x) -> (n, n_x * n_x)``."""
        return np.einsum("nj,nk->njk", block, block).reshape(block.shape[0], n_x * n_x)

    def transition(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """One pruned second-order step of the state.

        The first-order part :math:`x_f` moves by ``h_x``; the second-order part
        :math:`x_s` moves by ``h_x`` plus the square of :math:`x_f`.
        """
        block = np.asarray(states, dtype=np.float64)
        x_f = block[:, :n_x]
        x_s = block[:, n_x:]
        next_f = x_f @ h_x.T
        next_s = x_s @ h_x.T + 0.5 * kron_square(x_f) @ h_xx.T + 0.5 * h_ss[None, :]
        return np.hstack([next_f, next_s])

    def observation(states: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Observables implied by the pruned states.

        Read through the second-order control policy.
        """
        block = np.asarray(states, dtype=np.float64)
        x_f = block[:, :n_x]
        x_s = block[:, n_x:]
        x_dev = x_f + x_s
        y_dev = x_dev @ g_x.T + 0.5 * kron_square(x_f) @ g_xx.T + 0.5 * g_ss[None, :]
        full = np.hstack([x_dev + x_ss[None, :], y_dev + y_ss[None, :]])
        return full @ design.T + intercept[None, :]

    noise = solution.eta @ solution.eta.T
    state_cov = np.zeros((2 * n_x, 2 * n_x))
    state_cov[:n_x, :n_x] = noise
    p_first = _discrete_lyapunov(h_x, noise)
    mean_second = np.linalg.solve(np.eye(n_x) - h_x, 0.5 * (h_xx @ p_first.ravel() + h_ss))
    initial_state = np.concatenate([np.zeros(n_x), mean_second])
    initial_cov = np.zeros((2 * n_x, 2 * n_x))
    initial_cov[:n_x, :n_x] = p_first
    return _NonlinearStateSpace(
        transition,
        observation,
        state_cov=state_cov,
        obs_cov=obs_cov,
        initial_state=initial_state,
        initial_state_cov=initial_cov,
    )


def _long_memory_quasi_state_space(
    params: _LongMemoryVolatilityParameters, *, truncation: int
) -> _LinearGaussianStateSpace:
    r"""The linearized long-memory SV model as a truncated AR(inf) state space.

    :math:`\log (y_t - c)^2 = \mu + \mathbb{E}[\log \varepsilon^2] + v_t + \xi_t`
    with :math:`v_t` ARFIMA(1, d, 0). The fractional operator has no finite
    state representation, so :math:`v_t` is written in its autoregressive
    form :math:`v_t = \sum_j \pi_j v_{t-j} + \eta_t` and cut at
    ``truncation`` lags: a companion system of that dimension on the linear
    substrate, exact for the truncated law and an approximation of the
    long-memory one whose error decays like ``truncation**(-d)``. The
    initial state covariance is the truncated law's stationary covariance.
    Both the truncation and the :math:`\pi^2 / 2` measurement floor are the
    linearization's, so what the Kalman filter returns on this system is a
    truncated quasi-likelihood.

    Args:
        params: The parameter record.
        truncation: Autoregressive lags retained, at least 1.

    Returns:
        The linear-Gaussian state-space model in the log-squared data.

    Raises:
        SpecificationError: If ``truncation`` is not positive.

    Note:
        ``d`` and ``phi`` are not checked here. The stationary covariance
        exists only when the truncated autoregression is stable.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._quasi_volatility_state_space`
          -- the short-memory linearization.
        * :func:`~cultivars_engine._core._transforms._fractional_difference_weights`
          -- the weights of :math:`(1 - L)^d`.
        * :class:`~cultivars_engine._internals._parameters._LongMemoryVolatilityParameters`
          -- the record read.

    Example:
        With ``d = 0`` the model is the AR(1) of the short-memory case, so
        the filter starts the first state at the variance
        :math:`\sigma^2 / (1 - \phi^2)`:

        >>> import numpy as np
        >>> from cultivars_engine._internals._parameters import _LongMemoryVolatilityParameters
        >>> short = _LongMemoryVolatilityParameters(mu=-1.0, d=0.0, sigma2=0.04, phi=0.9, mean=0.0)
        >>> model = _long_memory_quasi_state_space(short, truncation=5)
        >>> first = model.filter(np.zeros(3)).predicted_state_cov[0]
        >>> model.k_states, bool(np.isclose(first[0, 0], 0.04 / 0.19))
        (5, True)
        >>> _long_memory_quasi_state_space(short, truncation=0)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: truncation must be at least 1; got 0.
    """
    if truncation < 1:
        raise SpecificationError(f"truncation must be at least 1; got {truncation}.")
    # AR(inf) of (1 - phi L)(1 - L)^d: weights of (1 - L)^d convolved with (1, -phi)
    frac = _fractional_difference_weights(params.d, truncation + 1)
    poly = np.convolve(frac, np.array([1.0, -params.phi]))[: truncation + 1]
    ar = -poly[1:]
    m = truncation
    transition = _companion_matrix(ar)
    selection = np.zeros((m, 1))
    selection[0, 0] = 1.0
    state_cov = np.array([[params.sigma2]])
    initial_cov = _discrete_lyapunov(transition, selection @ state_cov @ selection.T)
    design = np.zeros((1, m))
    design[0, 0] = 1.0
    return _LinearGaussianStateSpace(
        design,
        np.array([[_LOG_CHI2_VAR]]),
        transition,
        selection,
        state_cov,
        obs_intercept=np.array([params.mu + _LOG_CHI2_MEAN]),
        initial_state=np.zeros(m),
        initial_state_cov=initial_cov,
    )
