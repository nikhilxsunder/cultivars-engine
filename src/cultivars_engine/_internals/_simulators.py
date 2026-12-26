# filepath: /src/cultivars_engine/_internals/_simulators.py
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
r"""Simulators: sample paths generated from stated parameters.

Each function produces data from one model family, given its
parameters and either a random generator or an array of shocks drawn
by the caller: perturbation solutions through the pruned system,
vector autoregressions, the log-AR(1) stochastic-volatility model,
ARMA processes and their integration, the conditional-variance
families, and Markov-switching and two-regime autoregressions. They
back the ``simulate`` methods of the result records, the prior and
posterior replication checks, and the impulse responses of the
perturbation models.

Two commitments shape the module. First, the functions take
parameters, not result objects. The same routine therefore serves a
fitted model, a draw from a prior, and a test fixture, and nothing
here depends on how the parameters were obtained. Second, the
randomness is the caller's: a function either receives the generator
or receives the shocks already drawn, and none creates a generator
of its own, so a path is reproduced by reproducing the generator's
state.

Layout. Deterministic passes through given shocks:
:func:`_simulate_pruned`, :func:`_impulse_responses`,
:func:`_simulate_vector_autoregression` and :func:`_integrate`.
Paths drawn from a generator: :func:`_simulate_perturbation`,
:func:`_simulate_stochastic_volatility`, :func:`_simulate_arma`,
:func:`_simulate_conditional_variance`,
:func:`_simulate_markov_switching` and :func:`_simulate_two_regime`.
The recursions over time are Python loops.

Note:
    The parameters are checked only where a function says so. A
    count that is not usable is refused; a variance that is negative
    or a coefficient array of the wrong length generally is not, and
    gives ``nan`` or a raw NumPy exception.

Example:
    The same generator state gives the same path, and the sample
    variance of a long AR(1) path is near
    :math:`\sigma^2 / (1 - \phi^2)`:

    >>> import numpy as np
    >>> from cultivars_engine._internals._simulators import _simulate_arma
    >>> settings = dict(ar=np.array([0.5]), ma=np.zeros(0), sigma=1.0, burn=100)
    >>> first = _simulate_arma(20000, rng=np.random.default_rng(0), **settings)
    >>> again = _simulate_arma(20000, rng=np.random.default_rng(0), **settings)
    >>> bool(np.array_equal(first, again))
    True
    >>> bool(abs(first.var() - 1.0 / 0.75) < 0.1)
    True
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from .._core._defaults import _SQRT_2_OVER_PI
from .._core._matrices import _deterministic_columns, _psd_sqrt
from .._core._validators import _validate_order
from ..exceptions import DimensionError, SpecificationError
from ._solutions import _PerturbationSolution

__all__ = [
    "_impulse_responses",
    "_integrate",
    "_simulate_arma",
    "_simulate_conditional_variance",
    "_simulate_markov_switching",
    "_simulate_perturbation",
    "_simulate_pruned",
    "_simulate_stochastic_volatility",
    "_simulate_two_regime",
    "_simulate_vector_autoregression",
]


def _simulate_pruned(
    solution: _PerturbationSolution,
    shocks: npt.NDArray[np.float64],
    *,
    initial_first: npt.NDArray[np.float64] | None = None,
    initial_second: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Deterministic pass of the pruned system through a shock sequence.

    With :math:`x^f_t` the first-order and :math:`x^s_t` the second-order
    part of the state deviation, one period is

    .. math::

       x^f_t = h_x x^f_{t-1} + \eta\, \varepsilon_t, \qquad
       x^s_t = h_x x^s_{t-1}
       + \tfrac{1}{2} h_{xx} (x^f_{t-1} \otimes x^f_{t-1})
       + \tfrac{1}{2} h_{\sigma\sigma},

    .. math::

       y_t = g_x (x^f_t + x^s_t)
       + \tfrac{1}{2} g_{xx} (x^f_t \otimes x^f_t)
       + \tfrac{1}{2} g_{\sigma\sigma} .

    The quadratic terms are fed by the first-order state alone, which is
    what pruning means and what keeps the path from exploding. At first
    order the second-order blocks are zero and this is the linear
    recursion.

    Args:
        solution: The perturbation solution.
        shocks: ``(T, n_eps)`` structural shocks.
        initial_first: Starting first-order state, default zero.
        initial_second: Starting second-order state, default zero.

    Returns:
        ``(states, controls)`` as ``(T, n_x)`` and ``(T, n_y)`` *levels*
        (steady state added back), dated after each period's shock.

    Note:
        Nothing is validated: the shapes of ``shocks`` and of the two initial
        states are taken on trust.

    See Also:
        * :func:`~cultivars_engine._internals._simulators._simulate_perturbation`
          -- draws the shocks and adds the measurement.
        * :func:`~cultivars_engine._internals._simulators._impulse_responses` --
          differences two of these passes.
        * :func:`~cultivars_engine._internals._emitters._pruned_state_space` --
          the same law as a state space.
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- the coefficients read.

    Example:
        A first-order solution with one state: a unit shock decays at
        ``h_x`` and the control follows through ``g_x``, both reported
        around their steady states.

        >>> import numpy as np
        >>> from cultivars_engine._internals._solutions import _PerturbationSolution
        >>> solution = _PerturbationSolution(
        ...     h_x=np.array([[0.5]]), g_x=np.array([[2.0]]), eta=np.array([[1.0]]),
        ...     h_xx=np.zeros((1, 1)), g_xx=np.zeros((1, 1)), h_ss=np.zeros(1),
        ...     g_ss=np.zeros(1), x_ss=np.array([3.0]), y_ss=np.ones(1), order=1,
        ... )
        >>> states, controls = _simulate_pruned(solution, np.array([[1.0], [0.0], [0.0]]))
        >>> states.ravel().tolist(), controls.ravel().tolist()
        ([4.0, 3.5, 3.25], [3.0, 2.0, 1.5])
    """
    n_x = solution.n_states
    horizon = shocks.shape[0]
    x_f = np.zeros(n_x) if initial_first is None else np.asarray(initial_first, dtype=np.float64)
    x_s = np.zeros(n_x) if initial_second is None else np.asarray(initial_second, dtype=np.float64)
    states = np.empty((horizon, n_x))
    controls = np.empty((horizon, solution.n_controls))
    for t in range(horizon):
        previous = x_f
        x_f = solution.h_x @ previous + solution.eta @ shocks[t]
        x_s = (
            solution.h_x @ x_s
            + 0.5 * solution.h_xx @ np.kron(previous, previous)
            + 0.5 * solution.h_ss
        )
        x_dev = x_f + x_s
        y_dev = solution.g_x @ x_dev + 0.5 * solution.g_xx @ np.kron(x_f, x_f) + 0.5 * solution.g_ss
        states[t] = solution.x_ss + x_dev
        controls[t] = solution.y_ss + y_dev
    return states, controls


def _simulate_perturbation(
    solution: _PerturbationSolution,
    n: int,
    *,
    design: npt.NDArray[np.float64],
    intercept: npt.NDArray[np.float64],
    obs_cov: npt.NDArray[np.float64],
    rng: np.random.Generator,
    burn: int = 0,
) -> npt.NDArray[np.float64]:
    """One path of the observables of a perturbation solution.

    Standard-normal structural shocks drive the pruned system from the
    steady state; the first ``burn`` periods are discarded; the
    observables read ``design @ [states; controls] + intercept`` plus
    Gaussian measurement noise of covariance ``obs_cov``.

    Args:
        solution: The perturbation solution.
        n: Observations kept.
        design: ``(p, n_x + n_y)`` observation loading over
            ``[states; controls]``.
        intercept: ``(p,)`` observation intercept.
        obs_cov: ``(p, p)`` measurement-noise covariance; zero is allowed.
        rng: Random generator.
        burn: Periods discarded from the start.

    Returns:
        An ``(n, p)`` array.

    Raises:
        SpecificationError: If ``n < 1`` or ``burn < 0``.

    Note:
        ``design``, ``intercept`` and ``obs_cov`` are not checked against the
        solution; a design of the wrong width raises a raw ``ValueError`` from
        the matrix product.

    See Also:
        * :func:`~cultivars_engine._internals._simulators._simulate_pruned` --
          the pass through the shocks.
        * :func:`~cultivars_engine._core._matrices._psd_sqrt` -- the square root
          of ``obs_cov``.
        * :meth:`._PerturbationModelSpecification.observation` -- where the
          three measurement blocks come from.

    Example:
        >>> import numpy as np
        >>> from cultivars_engine._internals._solutions import _PerturbationSolution
        >>> sol = _PerturbationSolution(
        ...     h_x=np.array([[0.5]]), g_x=np.array([[2.0]]), eta=np.array([[1.0]]),
        ...     h_xx=np.zeros((1, 1)), g_xx=np.zeros((1, 1)), h_ss=np.zeros(1),
        ...     g_ss=np.zeros(1), x_ss=np.zeros(1), y_ss=np.ones(1), order=1,
        ... )
        >>> y = _simulate_perturbation(
        ...     sol, 2000, design=np.array([[0.0, 1.0]]), intercept=np.zeros(1),
        ...     obs_cov=np.zeros((1, 1)), rng=np.random.default_rng(0), burn=100,
        ... )
        >>> y.shape, bool(abs(y.mean() - 1.0) < 0.3)
        ((2000, 1), True)
    """
    n = _validate_order(n, "n", minimum=1)
    burn = _validate_order(burn, "burn", minimum=0)
    shocks = rng.standard_normal((burn + n, solution.n_shocks))
    states, controls = _simulate_pruned(solution, shocks)
    latent = np.hstack([states[burn:], controls[burn:]])
    p = design.shape[0]
    noise = rng.standard_normal((n, p)) @ _psd_sqrt(obs_cov).T
    return np.asarray(latent @ design.T + intercept + noise, dtype=np.float64)


def _impulse_responses(
    solution: _PerturbationSolution, *, horizon: int, size: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Responses of states and controls to each shock, ``(n_eps, horizon, n)``.

    At first order these are the usual linear responses. At second order
    the response depends on where the economy starts, and the convention
    here is the one Andreasen et al. call the response from the
    *stochastic* steady state: the pruned system is run without shocks
    until its second-order state settles, then a one-time impulse of
    ``size`` standard deviations is added, and the difference from the
    unshocked continuation is reported.

    The settling run is 500 periods long. ``horizon`` and ``size`` are not
    validated here; the callers check them.

    Args:
        solution: The perturbation solution to shock.
        horizon: Periods reported, the impulse period first.
        size: Impulse size in standard deviations of the shock.

    Returns:
        The state responses, ``(n_eps, horizon, n_x)``, and the control
        responses, ``(n_eps, horizon, n_y)``, one leading entry per shock.

    See Also:
        * :func:`~cultivars_engine._internals._simulators._simulate_pruned` --
          the pass each response is a difference of.
        * :class:`~cultivars.multivariate.structural.perturbation.PerturbationDSGE`
          -- the public model that reports these.

    References:
        Andreasen, M. M., Fernandez-Villaverde, J., & Rubio-Ramirez, J. F.
        (2018). The pruned state-space system for non-linear DSGE models:
        Theory and empirical applications. *Review of Economic Studies*,
        85(1), 1-49.

    Example:
        At first order the state response to an impulse of size two is
        :math:`h_x^j \eta` times two, and the control response is ``g_x``
        times it:

        >>> import numpy as np
        >>> from cultivars_engine._internals._solutions import _PerturbationSolution
        >>> blocks = dict(
        ...     h_x=np.array([[0.5]]), g_x=np.array([[2.0]]), eta=np.array([[1.0]]),
        ...     x_ss=np.array([3.0]), y_ss=np.ones(1),
        ... )
        >>> zero = dict(
        ...     h_xx=np.zeros((1, 1)), g_xx=np.zeros((1, 1)), h_ss=np.zeros(1), g_ss=np.zeros(1)
        ... )
        >>> linear = _PerturbationSolution(order=1, **blocks, **zero)
        >>> states, controls = _impulse_responses(linear, horizon=4, size=2.0)
        >>> states.shape, states.ravel().tolist(), controls.ravel().tolist()
        ((1, 4, 1), [2.0, 1.0, 0.5, 0.25], [4.0, 2.0, 1.0, 0.5])

        At second order a positive and a negative impulse of the same size
        do not mirror each other:

        >>> curved = dict(
        ...     h_xx=np.array([[0.4]]),
        ...     g_xx=np.array([[0.6]]),
        ...     h_ss=np.array([0.2]),
        ...     g_ss=np.array([0.1]),
        ... )
        >>> quadratic = _PerturbationSolution(order=2, **blocks, **curved)
        >>> up, _ = _impulse_responses(quadratic, horizon=3, size=1.0)
        >>> down, _ = _impulse_responses(quadratic, horizon=3, size=-1.0)
        >>> up.ravel().round(4).tolist(), down.ravel().round(4).tolist()
        ([1.0, 0.7, 0.4], [-1.0, -0.3, -0.1])
    """
    n_x, n_y, n_eps = solution.n_states, solution.n_controls, solution.n_shocks
    settle = 500
    quiet = np.zeros((settle, n_eps))
    states0, _ = _simulate_pruned(solution, quiet)
    base_first = np.zeros(n_x)
    base_second = states0[-1] - solution.x_ss
    zeros = np.zeros((horizon, n_eps))
    base_s, base_c = _simulate_pruned(
        solution, zeros, initial_first=base_first, initial_second=base_second
    )
    out_states = np.empty((n_eps, horizon, n_x))
    out_controls = np.empty((n_eps, horizon, n_y))
    for e in range(n_eps):
        shocks = zeros.copy()
        shocks[0, e] = size
        s_path, c_path = _simulate_pruned(
            solution, shocks, initial_first=base_first, initial_second=base_second
        )
        out_states[e] = s_path - base_s
        out_controls[e] = c_path - base_c
    return out_states, out_controls


def _simulate_vector_autoregression(
    beta: npt.NDArray[np.float64],
    noise: npt.NDArray[np.float64],
    *,
    order: int,
    trend: str,
    presample: npt.NDArray[np.float64],
    start: int,
) -> npt.NDArray[np.float64]:
    r"""Deterministic pass of a VAR through an innovation sequence.

    The recursion behind every replication and predictive path in the
    Bayesian VAR family: one ``(w, k)`` coefficient matrix in the design's
    column order -- deterministic block first, then the lag blocks -- a
    presample to start from, and the innovations already drawn.

    .. math::

       y_t = B_d^\top d_t + \sum_{\ell=1}^{p} A_\ell\, y_{t-\ell} + u_t ,

    where :math:`B_d` is the deterministic block of ``beta`` and
    :math:`A_\ell^\top` is its ``k`` rows for lag :math:`\ell`.

    Args:
        beta: ``(w, k)`` coefficients, ``w = n_det + k * order``.
        noise: ``(n, k)`` innovations, one row per simulated period.
        order: Autoregressive order.
        trend: Deterministic specification, ``"n"``, ``"c"`` or ``"ct"``.
        presample: ``(order, k)`` initial values, oldest first; ignored
            when the order is zero.
        start: Time index of the first simulated row, in the convention of
            :func:`~cultivars_engine._core._matrices._deterministic_columns`, so that a
            replication of the effective sample carries the trend values
            the sample had.

    Returns:
        The ``(n, k)`` simulated rows.

    Raises:
        DimensionError: If the coefficient width does not match the
            deterministic block and the lag blocks, or the presample does
            not have ``order`` rows.
        SpecificationError: If the trend is unknown.

    See Also:
        * :func:`~cultivars_engine._core._matrices._deterministic_columns` --
          the deterministic block and the meaning of ``start``.
        * :class:`~cultivars_engine._internals._moments._VectorMoments` -- whose
          ``coef`` has the layout of ``beta``.

    Example:
        A bivariate VAR(1) with a constant, run without noise from a
        presample of ones, is the recursion written out:

        >>> import numpy as np
        >>> beta = np.array([[1.0, 2.0], [0.5, 0.0], [0.1, 0.3]])
        >>> path = _simulate_vector_autoregression(
        ...     beta, np.zeros((3, 2)), order=1, trend="c", presample=np.ones((1, 2)), start=2
        ... )
        >>> lag, value, expected = beta[1:].T, np.ones(2), []
        >>> for _ in range(3):
        ...     value = beta[0] + lag @ value
        ...     expected.append(value)
        >>> bool(np.allclose(path, expected)), path[0].tolist()
        (True, [1.6, 2.3])
        >>> _simulate_vector_autoregression(  # doctest: +ELLIPSIS
        ...     beta, np.zeros((3, 2)), order=1, trend="x", presample=np.ones((1, 2)), start=2
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: trend must be 'n', 'c', or 'ct'; ...
    """
    n, k = noise.shape
    if trend not in ("n", "c", "ct"):
        raise SpecificationError(f"trend must be 'n', 'c', or 'ct'; got {trend!r}.")
    det = _deterministic_columns(trend, n, start=start)
    offset = det.shape[1]
    if beta.shape != (offset + k * order, k):
        raise DimensionError(
            f"beta has shape {beta.shape}; expected ({offset + k * order}, {k}) for "
            f"trend {trend!r}, order {order}, and {k} variables."
        )
    stack = [beta[offset + lag * k : offset + (lag + 1) * k].T for lag in range(order)]
    history = list(np.asarray(presample, dtype=np.float64)[::-1]) if order else []
    if len(history) != order:
        raise DimensionError(f"presample has {len(history)} rows; the order is {order}.")
    out = np.empty((n, k))
    level = det @ beta[:offset] + noise
    for t in range(n):
        value = level[t]
        for lag in range(order):
            value = value + stack[lag] @ history[lag]
        out[t] = value
        if order:
            history = [value, *history[:-1]]
    return out


def _simulate_stochastic_volatility(
    n: int,
    *,
    mu: float,
    phi: float,
    sigma2: float,
    mean: float,
    rng: np.random.Generator,
    nu: float | None = None,
    rho: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""One path of the log-AR(1) stochastic-volatility model.

    :math:`h_1` is drawn from the stationary distribution of the log variance,
    then

    .. math::

       h_{t+1} = \mu + \phi (h_t - \mu) + \sigma \eta_t, \qquad
       y_t = c + \exp(h_t / 2)\, \varepsilon_t ,

    with :math:`c` the argument ``mean``. Heavy tails make
    :math:`\varepsilon_t` Student-t with ``nu`` degrees of freedom
    (unscaled, as the model states it); leverage correlates
    :math:`\varepsilon_t` with the innovation that moves :math:`h_{t+1}`.

    Args:
        n: Observations to simulate.
        mu: Unconditional mean of the log variance.
        phi: Persistence, strictly inside ``(-1, 1)``.
        sigma2: Innovation variance of the log variance, positive.
        mean: The observation mean.
        rng: Random generator.
        nu: Degrees of freedom of the observation noise, or ``None`` for
            Gaussian.
        rho: Correlation between :math:`\varepsilon_t` and :math:`\eta_t`.

    Returns:
        ``(y, h)``, each ``(n,)``.

    Raises:
        SpecificationError: If ``phi`` is not inside ``(-1, 1)``, ``sigma2``
            is not positive, ``nu`` is not positive, ``rho`` is not inside
            ``(-1, 1)``, or heavy tails and leverage are both asked for.

    Note:
        ``n`` is not validated: ``n = 0`` raises a raw ``IndexError``. Under
        heavy tails the variance of :math:`\varepsilon_t` is
        :math:`\nu / (\nu - 2)`, not one.

    See Also:
        * :func:`~cultivars_engine._internals._emitters._volatility_state_space`
          -- the same model as a state space.
        * :class:`~cultivars_engine._internals._parameters._StochasticVolatilityParameters`
          -- the record the arguments are read from.

    Example:
        The log variance has its stationary mean and variance, and under
        leverage the return shock and the next variance shock have the
        stated correlation:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> settings = dict(mu=-1.0, phi=0.9, sigma2=0.04, mean=0.0, rng=rng)
        >>> y, h = _simulate_stochastic_volatility(100000, rho=-0.7, **settings)
        >>> bool(abs(h.mean() + 1.0) < 0.05), bool(abs(h.var() - 0.04 / 0.19) < 0.02)
        (True, True)
        >>> shock = y / np.exp(0.5 * h)
        >>> step = (h[1:] + 1.0 - 0.9 * (h[:-1] + 1.0)) / 0.2
        >>> bool(abs(np.corrcoef(shock[:-1], step)[0, 1] + 0.7) < 0.02)
        True
        >>> _simulate_stochastic_volatility(10, nu=5.0, rho=0.3, **settings)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: heavy tails and leverage are not ...
    """
    if not -1.0 < phi < 1.0 or sigma2 <= 0.0:
        raise SpecificationError(
            f"a stationary log variance needs |phi| < 1 and sigma2 > 0; got phi={phi}, "
            f"sigma2={sigma2}."
        )
    if nu is not None and rho != 0.0:
        raise SpecificationError("heavy tails and leverage are not offered together.")
    if nu is not None and nu <= 0.0:
        raise SpecificationError(f"nu must be positive; got {nu}.")
    if not -1.0 < rho < 1.0:
        raise SpecificationError(f"rho must lie strictly inside (-1, 1); got {rho}.")
    sigma = float(np.sqrt(sigma2))
    eps = rng.standard_normal(n)
    if nu is not None:
        eps = eps / np.sqrt(rng.gamma(0.5 * nu, 2.0 / nu, size=n))
    eta = rho * eps + float(np.sqrt(1.0 - rho**2)) * rng.standard_normal(n)
    h = np.empty(n)
    h[0] = mu + float(np.sqrt(sigma2 / (1.0 - phi**2))) * rng.standard_normal()
    for t in range(1, n):
        h[t] = mu + phi * (h[t - 1] - mu) + sigma * eta[t - 1]
    y = mean + np.exp(0.5 * h) * eps
    return np.asarray(y, dtype=np.float64), h


def _simulate_arma(
    n: int,
    *,
    ar: npt.NDArray[np.float64],
    ma: npt.NDArray[np.float64],
    sigma: float,
    rng: np.random.Generator,
    intercept: npt.NDArray[np.float64] | None = None,
    burn: int = 0,
) -> npt.NDArray[np.float64]:
    r"""One ARMA disturbance path plus an intercept path.

    The disturbance follows

    .. math::

       u_t = \sum_i \phi_i u_{t-i} + e_t + \sum_j \theta_j e_{t-j}.

    Started from zeros and run ``burn`` extra periods first, which is how
    a fresh sample from the stationary law is produced; ``intercept`` is
    added to the kept part after the recursion, so it is a deterministic
    mean path rather than a regressor inside the autoregression.

    Args:
        n: Observations kept.
        ar: ``(p,)`` autoregressive coefficients (expanded seasonal
            products included).
        ma: ``(q,)`` moving-average coefficients of :math:`1 + \theta_1 L + \cdots`.
        sigma: Innovation standard deviation.
        rng: Random generator.
        intercept: ``(n,)`` deterministic mean path added to the kept part.
        burn: Periods discarded from the start.

    Returns:
        The ``(n,)`` path.

    Raises:
        SpecificationError: If ``n < 1`` or ``burn < 0``.

    Note:
        ``sigma`` is not checked for sign, and an ``intercept`` of another
        length raises a raw ``ValueError``. Without ``burn`` the path starts
        from zero and is not a draw from the stationary law.

    See Also:
        * :func:`~cultivars_engine._internals._simulators._integrate` -- turns a
          simulated differenced path into levels.
        * :func:`~cultivars_engine._internals._simulators._simulate_conditional_variance`
          -- the same mean with a time-varying variance.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = _simulate_arma(500, ar=np.array([0.9]), ma=np.zeros(0), sigma=1.0, rng=rng, burn=99)
        >>> bool(abs(np.corrcoef(y[1:], y[:-1])[0, 1] - 0.9) < 0.05)
        True

        With no innovation variance the path is the intercept path:

        >>> quiet = dict(ar=np.zeros(0), ma=np.zeros(0), sigma=0.0, rng=rng)
        >>> _simulate_arma(4, intercept=np.arange(4.0), **quiet).tolist()
        [0.0, 1.0, 2.0, 3.0]
    """
    n = _validate_order(n, "n", minimum=1)
    burn = _validate_order(burn, "burn", minimum=0)
    p, q = ar.shape[0], ma.shape[0]
    total = n + burn
    shocks = sigma * rng.standard_normal(total)
    u = np.zeros(total)
    for t in range(total):
        value = shocks[t]
        for i in range(min(p, t)):
            value += ar[i] * u[t - 1 - i]
        for j in range(min(q, t)):
            value += ma[j] * shocks[t - 1 - j]
        u[t] = value
    out = u[burn:]
    if intercept is not None:
        out = out + intercept
    return np.asarray(out, dtype=np.float64)


def _integrate(
    w: npt.NDArray[np.float64], d: int, capital_d: int, s: int
) -> npt.NDArray[np.float64]:
    """Undo regular and seasonal differencing from zero initial levels.

    Seasonal integration is undone first, then the non-seasonal, so the
    order matches the differencing that produced ``w``.

    The inverse of :math:`(1 - L)^d (1 - L^s)^D` applied to a series whose
    values before the sample are zero.

    Args:
        w: The differenced series.
        d: Non-seasonal differences to undo.
        capital_d: Seasonal differences to undo.
        s: Seasonal period.

    Returns:
        The integrated series, the same length as ``w``, with every
        pre-sample level taken as zero.

    Note:
        Nothing is validated; ``s`` is read only when ``capital_d > 0``.

    See Also:
        * :func:`~cultivars_engine._internals._simulators._simulate_arma` --
          produces the differenced path.
        * :func:`~cultivars_engine._core._transforms._combined_difference` --
          the differencing this undoes.

    Example:
        >>> import numpy as np
        >>> _integrate(np.array([1.0, 1.0, 1.0]), 1, 0, 1)
        array([1., 2., 3.])

        Differencing the result, with zeros before the sample, returns the
        input:

        >>> w = np.arange(8.0)
        >>> levels = _integrate(w, 1, 1, 4)
        >>> seasonal = levels - np.concatenate([np.zeros(4), levels[:-4]])
        >>> bool(np.allclose(np.diff(seasonal, prepend=0.0), w))
        True
    """
    y = np.asarray(w, dtype=np.float64)
    for _ in range(capital_d):
        out = np.empty_like(y)
        for t in range(y.shape[0]):
            out[t] = y[t] + (out[t - s] if t >= s else 0.0)
        y = out
    for _ in range(d):
        y = np.cumsum(y)
    return y


def _simulate_conditional_variance(
    n: int,
    *,
    vol: str,
    omega: float,
    alpha: npt.NDArray[np.float64],
    gamma: npt.NDArray[np.float64],
    beta: npt.NDArray[np.float64],
    const: float,
    ar: npt.NDArray[np.float64],
    ma: npt.NDArray[np.float64],
    rng: np.random.Generator,
    burn: int = 0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""One path of an ARMA mean with a GARCH, GJR, or EGARCH variance.

    The variance recursions mirror the estimators' exactly: linear in past
    squared residuals and variances (with the sign-asymmetry term for
    GJR), or linear in the log variance driven by standardized residuals
    for EGARCH. Pre-sample terms start at the unconditional variance for
    the linear families and at
    :math:`\exp\bigl( \omega / (1 - \textstyle\sum_j \beta_j) \bigr)` for
    EGARCH.

    With :math:`\varepsilon_t = \sigma_t z_t` and :math:`z_t` standard
    normal, the linear families and EGARCH are

    .. math::

       \sigma_t^2 = \omega + \sum_i \alpha_i\, \varepsilon_{t-i}^2
       + \sum_k \gamma_k\, \varepsilon_{t-k}^2\,
       \mathbf{1}[\varepsilon_{t-k} < 0]
       + \sum_j \beta_j\, \sigma_{t-j}^2 ,

    .. math::

       \log \sigma_t^2 = \omega
       + \sum_i \alpha_i \bigl( \lvert z_{t-i} \rvert - \sqrt{2 / \pi} \bigr)
       + \sum_k \gamma_k\, z_{t-k} + \sum_j \beta_j \log \sigma_{t-j}^2 ,

    and the mean is :math:`y_t = c + \sum_i \phi_i y_{t-i} + \varepsilon_t
    + \sum_j \theta_j \varepsilon_{t-j}`, started from zeros.

    Args:
        n: Observations kept.
        vol: ``"GARCH"``, ``"GJR"`` or ``"EGARCH"``.
        omega: Variance intercept.
        alpha: Coefficients on the shock magnitude.
        gamma: Asymmetry coefficients; empty when symmetric.
        beta: Persistence coefficients.
        const: Mean intercept.
        ar: Conditional-mean AR coefficients.
        ma: Conditional-mean MA coefficients.
        rng: Random generator.
        burn: Periods discarded from the start.

    Returns:
        ``(y, sigma2)``, each ``(n,)``.

    Raises:
        SpecificationError: If the family is unknown, ``n < 1`` or
            ``burn < 0``.

    Note:
        The parameters are not checked for admissibility. A persistence of
        one or more starts the recursion at ``omega``; a negative ``omega``
        gives a negative variance and ``nan`` from its square root.

    See Also:
        * :func:`~cultivars_engine._core._recursions._linear_variance_recursion`
          -- the estimator's recursion for the linear families.
        * :func:`~cultivars_engine._internals._simulators._simulate_arma` -- the
          mean with a constant variance.
        * :class:`~cultivars.univariate.conditional_variance.ARMAGARCH` -- the
          public model whose results simulate through this.

    Example:
        A GARCH(1, 1) path has the unconditional variance
        :math:`\omega / (1 - \alpha - \beta)` and the stated mean:

        >>> import numpy as np
        >>> y, sigma2 = _simulate_conditional_variance(
        ...     100000,
        ...     vol="GARCH",
        ...     omega=0.1,
        ...     alpha=np.array([0.1]),
        ...     gamma=np.zeros(0),
        ...     beta=np.array([0.8]),
        ...     const=0.2,
        ...     ar=np.zeros(0),
        ...     ma=np.zeros(0),
        ...     rng=np.random.default_rng(0),
        ...     burn=500,
        ... )
        >>> bool(abs(sigma2.mean() - 1.0) < 0.05), bool(abs(y.mean() - 0.2) < 0.02)
        (True, True)
    """
    if vol not in ("GARCH", "GJR", "EGARCH"):
        raise SpecificationError(f"vol must be 'GARCH', 'GJR', or 'EGARCH'; got {vol!r}.")
    n = _validate_order(n, "n", minimum=1)
    burn = _validate_order(burn, "burn", minimum=0)
    total = n + burn
    p, o, q = alpha.size, gamma.size, beta.size
    persistence = float(alpha.sum() + beta.sum() + (0.5 * gamma.sum() if vol == "GJR" else 0.0))
    if vol == "EGARCH":
        start = float(np.exp(omega / max(1.0 - beta.sum(), 1e-6)))
    else:
        start = omega / max(1.0 - persistence, 1e-6) if persistence < 1.0 else omega
    z = rng.standard_normal(total)
    sigma2 = np.empty(total)
    resid = np.zeros(total)
    y = np.zeros(total)
    log_s2 = np.empty(total)
    for t in range(total):
        if vol == "EGARCH":
            s = omega
            for i in range(p):
                s += alpha[i] * ((abs(z[t - 1 - i]) - _SQRT_2_OVER_PI) if t - 1 - i >= 0 else 0.0)
            for k in range(o):
                s += gamma[k] * (z[t - 1 - k] if t - 1 - k >= 0 else 0.0)
            for j in range(q):
                s += beta[j] * (log_s2[t - 1 - j] if t - 1 - j >= 0 else np.log(start))
            log_s2[t] = s
            sigma2[t] = float(np.exp(s))
        else:
            s = omega
            for i in range(p):
                s += alpha[i] * (resid[t - 1 - i] ** 2 if t - 1 - i >= 0 else start)
            for k in range(o):
                if t - 1 - k >= 0:
                    s += gamma[k] * resid[t - 1 - k] ** 2 * float(resid[t - 1 - k] < 0.0)
                else:
                    s += gamma[k] * start * 0.5
            for j in range(q):
                s += beta[j] * (sigma2[t - 1 - j] if t - 1 - j >= 0 else start)
            sigma2[t] = s
        resid[t] = float(np.sqrt(sigma2[t])) * z[t]
        value = const + resid[t]
        for i in range(min(ar.size, t)):
            value += ar[i] * y[t - 1 - i]
        for j in range(min(ma.size, t)):
            value += ma[j] * resid[t - 1 - j]
        y[t] = value
    return np.asarray(y[burn:], dtype=np.float64), np.asarray(sigma2[burn:], dtype=np.float64)


def _simulate_markov_switching(
    n: int,
    *,
    transition: npt.NDArray[np.float64],
    intercepts: npt.NDArray[np.float64],
    ar_params: npt.NDArray[np.float64],
    variances: npt.NDArray[np.float64],
    rng: np.random.Generator,
    burn: int = 0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    r"""One path of a Markov-switching autoregression, with its regimes.

    The regime chain starts from its ergodic distribution and the series
    from zeros; ``burn`` periods are discarded.

    .. math::

       y_t = c_{S_t} + \sum_{i=1}^{p} \phi_{i, S_t}\, y_{t-i}
       + \sigma_{S_t}\, \varepsilon_t, \qquad
       \Pr(S_t = j \mid S_{t-1} = i) = P_{ij} .

    Args:
        n: Observations kept.
        transition: ``(K, K)`` matrix with ``transition[i, j] = P(s_t = j |
            s_{t-1} = i)``.
        intercepts: ``(K,)`` regime intercepts.
        ar_params: ``(K, p)`` regime autoregressive coefficients.
        variances: ``(K,)`` regime innovation variances.
        rng: Random generator.
        burn: Periods discarded from the start.

    Returns:
        ``(y, regimes)`` of shapes ``(n,)`` and ``(n,)``.

    Raises:
        DimensionError: If ``transition`` is not ``(K, K)`` for the ``K`` of
            ``ar_params``.
        SpecificationError: If ``n < 1`` or ``burn < 0``.

    Note:
        The rows of ``transition`` are not checked to sum to one (NumPy
        raises a raw ``ValueError`` when such a row is drawn from), and a
        negative variance gives ``nan``.

    See Also:
        * :func:`~cultivars_engine._internals._filters._hamilton_filter` --
          recovers the regime probabilities from a path.
        * :func:`~cultivars_engine._core._estimators._ergodic_distribution` --
          the distribution the chain starts from, computed here by an
          eigenvector.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y, s = _simulate_markov_switching(
        ...     200,
        ...     transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        ...     intercepts=np.array([-1.0, 1.0]),
        ...     ar_params=np.zeros((2, 0)),
        ...     variances=np.ones(2),
        ...     rng=rng,
        ...     burn=50,
        ... )
        >>> bool(y[s == 1].mean() > y[s == 0].mean())
        True

        The share of periods spent in a regime is its ergodic probability:

        >>> y, s = _simulate_markov_switching(
        ...     50000,
        ...     transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        ...     intercepts=np.array([-1.0, 1.0]),
        ...     ar_params=np.zeros((2, 0)),
        ...     variances=np.ones(2),
        ...     rng=rng,
        ... )
        >>> bool(abs((s == 1).mean() - 1.0 / 3.0) < 0.02)
        True
    """
    n = _validate_order(n, "n", minimum=1)
    burn = _validate_order(burn, "burn", minimum=0)
    n_regimes, p = ar_params.shape
    if transition.shape != (n_regimes, n_regimes):
        raise DimensionError(
            f"transition must be ({n_regimes}, {n_regimes}); got {transition.shape}."
        )
    total = n + burn
    values, vectors = np.linalg.eig(transition.T)
    ergodic = np.real(vectors[:, np.argmin(np.abs(values - 1.0))])
    ergodic = np.abs(ergodic) / np.abs(ergodic).sum()
    regimes = np.empty(total, dtype=np.int64)
    regimes[0] = rng.choice(n_regimes, p=ergodic)
    for t in range(1, total):
        regimes[t] = rng.choice(n_regimes, p=transition[regimes[t - 1]])
    y = np.zeros(total)
    shocks = rng.standard_normal(total)
    for t in range(total):
        k = regimes[t]
        value = intercepts[k] + float(np.sqrt(variances[k])) * shocks[t]
        for i in range(min(p, t)):
            value += ar_params[k, i] * y[t - 1 - i]
        y[t] = value
    return np.asarray(y[burn:], dtype=np.float64), regimes[burn:]


def _simulate_two_regime(
    n: int,
    *,
    lower: npt.NDArray[np.float64],
    upper: npt.NDArray[np.float64],
    order: int,
    delay: int,
    sigma: float,
    weight: Callable[[float], float],
    rng: np.random.Generator,
    burn: int = 0,
) -> npt.NDArray[np.float64]:
    r"""One path of a self-exciting two-regime autoregression, hard or smooth.

    .. math::

       y_t = (1 - w_t) \Bigl( c_L + \sum_i \phi_{L,i}\, y_{t-i} \Bigr)
       + w_t \Bigl( c_U + \sum_i \phi_{U,i}\, y_{t-i} \Bigr)
       + \sigma e_t ,

    with :math:`w_t = \operatorname{weight}(y_{t-d})`: the indicator
    :math:`y_{t-d} > \mathrm{threshold}` for a threshold model, a logistic or
    exponential function of it for a smooth-transition one.

    Args:
        n: Observations kept.
        lower: ``(order + 1,)`` lower-regime coefficients, intercept first.
        upper: ``(order + 1,)`` upper-regime coefficients, intercept first.
        order: Autoregressive order.
        delay: Delay of the transition variable, at least one.
        sigma: Innovation standard deviation.
        weight: Upper-regime weight as a function of :math:`y_{t-d}`.
        rng: Random generator.
        burn: Periods discarded from the start.

    Returns:
        The ``(n,)`` path.

    Raises:
        SpecificationError: If ``delay < 1``, ``n < 1`` or ``burn < 0``.

    Note:
        Before ``delay`` observations exist the weight is ``0.5``. The
        coefficient arrays are not checked against ``order``.

    See Also:
        * :class:`~cultivars_engine._internals._models._ThresholdModel` -- and
          the smooth-transition model, whose results simulate through this.
        * :func:`~cultivars_engine._internals._simulators._simulate_markov_switching`
          -- regimes driven by a hidden chain instead.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = _simulate_two_regime(
        ...     300, lower=np.array([0.5, 0.3]), upper=np.array([-0.5, 0.3]), order=1, delay=1,
        ...     sigma=1.0, weight=lambda z: float(z > 0.0), rng=rng, burn=50
        ... )
        >>> y.shape
        (300,)

        With a weight that is always zero the path is the lower regime's
        autoregression, whose mean is :math:`c_L / (1 - \phi_L)`:

        >>> y = _simulate_two_regime(
        ...     50000, lower=np.array([1.0, 0.5]), upper=np.array([-9.0, 0.0]), order=1, delay=1,
        ...     sigma=1.0, weight=lambda z: 0.0, rng=rng, burn=100
        ... )
        >>> bool(abs(y.mean() - 2.0) < 0.05)
        True
    """
    n = _validate_order(n, "n", minimum=1)
    burn = _validate_order(burn, "burn", minimum=0)
    if delay < 1:
        raise SpecificationError(f"delay must be at least 1; got {delay}.")
    total = n + burn
    y = np.zeros(total)
    shocks = sigma * rng.standard_normal(total)
    for t in range(total):
        w = weight(float(y[t - delay])) if t >= delay else 0.5
        low, up = lower[0], upper[0]
        for i in range(min(order, t)):
            low += lower[i + 1] * y[t - 1 - i]
            up += upper[i + 1] * y[t - 1 - i]
        y[t] = (1.0 - w) * low + w * up + shocks[t]
    return np.asarray(y[burn:], dtype=np.float64)
