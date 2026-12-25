# filepath: /src/cultivars_engine/_core/_recursions.py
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
r"""Variance filters and path recursions: the loops behind the volatility models.

A conditional-variance model is a rule that turns a path of residuals
into a path of variances, and the likelihood, the standardized
residuals, the forecast and the simulation all read that one path. The
three rules here are the short-memory recursion in levels,

.. math::

   \sigma_t^2 = \omega
   + \sum_{i=1}^{p} \alpha_i\, \varepsilon_{t-i}^2
   + \sum_{k=1}^{o} \gamma_k\, \varepsilon_{t-k}^2\,
     \mathbf{1}[\varepsilon_{t-k} < 0]
   + \sum_{j=1}^{q} \beta_j\, \sigma_{t-j}^2 ,

which is ARCH, GARCH and the sign-asymmetric GJR model; the recursion
in logs,

.. math::

   \ln \sigma_t^2 = \omega
   + \sum_{i=1}^{p} \alpha_i \bigl(\lvert z_{t-i} \rvert
       - \mathbb{E}\lvert z \rvert\bigr)
   + \sum_{k=1}^{o} \gamma_k\, z_{t-k}
   + \sum_{j=1}^{q} \beta_j \ln \sigma_{t-j}^2,
   \qquad z_t = \varepsilon_t / \sigma_t ,

which is EGARCH; and the infinite-order filter of a fractionally
integrated model,

.. math::

   \sigma_t^2 = \frac{\omega}{1 - \beta}
   + \sum_{i=1}^{\infty} \lambda_i\, \varepsilon_{t-i}^2,
   \qquad
   \lambda(L) = 1 - \frac{(1 - \phi L)(1 - L)^d}{1 - \beta L},

which is FIGARCH. A fourth recursion of the same shape, in vectors,
turns future structural shocks into future paths through the
moving-average representation.

Two commitments shape the module. First, every recursion states what it
does before the sample starts, because that choice is part of the
likelihood: lags that reach before the first observation are replaced
by a ``backcast`` variance the caller supplies, the asymmetric term
takes half of it, and the standardized residuals of the log recursion
take their expectation of zero. Second, the recursions check nothing.
They are evaluated inside an optimizer loop at parameter vectors the
objective has already admitted or will penalize, so positivity,
stationarity and the existence of a finite variance are decided by the
objectives' ``is_admissible`` and not here; a path with negative
entries is returned as it comes out.

Layout. :func:`_linear_variance_recursion` and
:func:`_log_variance_recursion` are the two short-memory filters, with
the same signature. :func:`_arch_infinity_weights` computes the
:math:`\lambda_i` and :func:`_arch_infinity_variance` applies them.
:func:`_moving_average_paths` is the vector recursion used by
conditional forecasts. The centering constant of the log recursion is
:data:`~cultivars_engine._core._defaults._SQRT_2_OVER_PI`, and the
fractional weights come from
:func:`~cultivars_engine._core._transforms._fractional_difference_weights`.
The loops are written in plain Python over the observations; their cost
is linear in the sample and in the lag count.

References:
    Bollerslev, T. (1986). Generalized autoregressive conditional
    heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.

    Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the
    relation between the expected value and the volatility of the
    nominal excess return on stocks. *Journal of Finance*, 48(5),
    1779-1801.

    Nelson, D. B. (1991). Conditional heteroskedasticity in asset
    returns: A new approach. *Econometrica*, 59(2), 347-370.

    Baillie, R. T., Bollerslev, T., & Mikkelsen, H. O. (1996).
    Fractionally integrated generalized autoregressive conditional
    heteroskedasticity. *Journal of Econometrics*, 74(1), 3-30.

Example:
    A GARCH(1,1) filter is its own infinite-order representation, so the
    fractional filter at :math:`d = 0` reproduces it once the weights
    have decayed, with :math:`\alpha = \phi - \beta`:

    >>> import numpy as np
    >>> resid = np.random.default_rng(0).standard_normal(500)
    >>> garch = _linear_variance_recursion(
    ...     resid, 0.1, np.array([0.2]), np.zeros(0), np.array([0.5]), 1.0
    ... )
    >>> filtered = _arch_infinity_variance(resid, 0.1, 0.7, 0.0, 0.5, 1.0, 400)
    >>> garch.shape, bool(np.allclose(garch[100:], filtered[100:]))
    ((500,), True)
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._defaults import _SQRT_2_OVER_PI
from ._transforms import _fractional_difference_weights

__all__ = [
    "_arch_infinity_variance",
    "_arch_infinity_weights",
    "_linear_variance_recursion",
    "_log_variance_recursion",
    "_moving_average_paths",
]


def _linear_variance_recursion(
    resid: npt.NDArray[np.float64],
    omega: float,
    alpha: npt.NDArray[np.float64],
    gamma: npt.NDArray[np.float64],
    beta: npt.NDArray[np.float64],
    backcast: float,
) -> npt.NDArray[np.float64]:
    r"""Linear recursion in past squared residuals and past variances.

    The conditional variance is

    .. math::

       \sigma_t^2 = \omega
       + \sum_{i=1}^{p} \alpha_i\, \varepsilon_{t-i}^2
       + \sum_{k=1}^{o} \gamma_k\, \varepsilon_{t-k}^2\,
         \mathbf{1}[\varepsilon_{t-k} < 0]
       + \sum_{j=1}^{q} \beta_j\, \sigma_{t-j}^2 .

    Covers the symmetric and the sign-asymmetric case in one pass: the
    asymmetry block is inert when ``gamma`` is empty, an empty ``beta``
    gives ARCH, and all three empty give a constant. Pre-sample squared
    residuals and variances are replaced by ``backcast``; the asymmetry
    term uses half the backcast, matching the unconditional probability of
    a negative shock.

    Args:
        resid: ``(n,)`` mean residuals :math:`\varepsilon_t`.
        omega: Variance intercept :math:`\omega`.
        alpha: ``(p,)`` coefficients on past squared residuals.
        gamma: ``(o,)`` coefficients on past squared residuals conditional
            on a negative shock; empty for the symmetric case.
        beta: ``(q,)`` coefficients on past variances.
        backcast: Pre-sample variance, used wherever a lag reaches before
            the first observation.

    Returns:
        The ``(n,)`` conditional-variance path, in levels. Entry :math:`t`
        uses residuals up to :math:`t - 1` only, so the first entry is
        built from the backcast alone.

    Note:
        Nothing is checked. Negative coefficients can produce a negative
        variance, and the path is returned as computed; admissibility is
        the objective's to decide. With a symmetric innovation the
        unconditional variance is
        :math:`\omega / (1 - \sum\alpha - \tfrac12 \sum\gamma - \sum\beta)`,
        which is the natural backcast and a fixed point of the recursion.

    See Also:
        * :func:`_log_variance_recursion` -- the recursion in logs, with
          the same signature.
        * :func:`_arch_infinity_variance` -- the long-memory filter.
        * :class:`~cultivars_engine._internals._objectives._ConditionalVarianceObjective`
          -- which evaluates this path inside the likelihood.
        * :class:`~cultivars.univariate.conditional_variance.GARCH` -- the
          public model.

    References:
        Bollerslev, T. (1986). Generalized autoregressive conditional
        heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.

        Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the
        relation between the expected value and the volatility of the
        nominal excess return on stocks. *Journal of Finance*, 48(5),
        1779-1801.

    Example:
        The first two variances by hand, with a backcast of one:

        >>> import numpy as np
        >>> resid = np.array([0.5, -2.0, 1.0])
        >>> alpha, beta, none = np.array([0.1]), np.array([0.8]), np.zeros(0)
        >>> path = _linear_variance_recursion(resid, 0.1, alpha, none, beta, 1.0)
        >>> first = 0.1 + 0.1 * 1.0 + 0.8 * 1.0
        >>> second = 0.1 + 0.1 * 0.5**2 + 0.8 * first
        >>> bool(np.allclose(path[:2], [first, second]))
        True

        The negative shock in the second period raises the third variance
        only when the asymmetry term is present:

        >>> skewed = _linear_variance_recursion(resid, 0.1, alpha, np.array([0.1]), beta, 1.0)
        >>> bool(skewed[2] - path[2] > 0.4)
        True

        Residuals at the unconditional standard deviation leave the path at
        the unconditional variance:

        >>> level = 0.1 / (1.0 - 0.1 - 0.8)
        >>> flat = _linear_variance_recursion(np.full(5, level**0.5), 0.1, alpha, none, beta, level)
        >>> bool(np.allclose(flat, level))
        True
    """
    n, p, o, q = resid.shape[0], alpha.size, gamma.size, beta.size
    sigma2 = np.empty(n)
    r2 = resid**2
    neg = (resid < 0.0).astype(np.float64)
    for t in range(n):
        s = omega
        for i in range(p):
            s += alpha[i] * (r2[t - 1 - i] if t - 1 - i >= 0 else backcast)
        for k in range(o):
            if t - 1 - k >= 0:
                s += gamma[k] * r2[t - 1 - k] * neg[t - 1 - k]
            else:
                s += gamma[k] * backcast * 0.5
        for j in range(q):
            s += beta[j] * (sigma2[t - 1 - j] if t - 1 - j >= 0 else backcast)
        sigma2[t] = s
    return sigma2


def _log_variance_recursion(
    resid: npt.NDArray[np.float64],
    omega: float,
    alpha: npt.NDArray[np.float64],
    gamma: npt.NDArray[np.float64],
    beta: npt.NDArray[np.float64],
    backcast: float,
) -> npt.NDArray[np.float64]:
    r"""Linear recursion in the log variance, driven by standardized residuals.

    The conditional variance satisfies

    .. math::

       \ln \sigma_t^2 = \omega
       + \sum_{i=1}^{p} \alpha_i \bigl(\lvert z_{t-i} \rvert
           - \sqrt{2/\pi}\bigr)
       + \sum_{k=1}^{o} \gamma_k\, z_{t-k}
       + \sum_{j=1}^{q} \beta_j \ln \sigma_{t-j}^2,
       \qquad z_t = \varepsilon_t / \sigma_t .

    Because the recursion is in logs the variance path is positive by
    construction, so no positivity constraint is needed on the coefficients.
    The magnitude term is centered by
    :math:`\mathbb{E}\lvert z \rvert = \sqrt{2/\pi}` so a standard-normal
    shock contributes zero drift. The signed term is what carries the
    leverage effect: with :math:`\gamma < 0` a negative shock raises the
    next variance and a positive one of the same size lowers it.

    Args:
        resid: ``(n,)`` mean residuals :math:`\varepsilon_t`.
        omega: Log-variance intercept :math:`\omega`.
        alpha: ``(p,)`` coefficients on the centered absolute standardized
            residual.
        gamma: ``(o,)`` coefficients on the signed standardized residual.
        beta: ``(q,)`` coefficients on the past log variance.
        backcast: Pre-sample variance, strictly positive; it enters in
            logs.

    Returns:
        The ``(n,)`` conditional-variance path, exponentiated back to
        levels.

    Note:
        Before the sample starts the past log variances are the log of the
        backcast and the past standardized residuals contribute nothing:
        both the centered magnitude and the signed term are set to their
        expectation of zero. The centering constant is the Gaussian one
        whatever the innovation law of the model, so under a fat-tailed law
        the intercept absorbs the difference. A zero backcast is not
        refused: its logarithm is minus infinity, NumPy warns, and with a
        lagged-variance term the whole path is zero.

    See Also:
        * :func:`_linear_variance_recursion` -- the recursion in levels.
        * :data:`~cultivars_engine._core._defaults._SQRT_2_OVER_PI` -- the
          centering constant.
        * :class:`~cultivars_engine._internals._objectives._ConditionalVarianceObjective`
          -- which chooses between the two recursions.
        * :class:`~cultivars.univariate.conditional_variance.EGARCH` -- the
          public model.

    References:
        Nelson, D. B. (1991). Conditional heteroskedasticity in asset
        returns: A new approach. *Econometrica*, 59(2), 347-370.

    Example:
        With no shock terms the log variance is a first-order difference
        equation that moves from the backcast toward
        :math:`\omega / (1 - \beta)`:

        >>> import numpy as np
        >>> none, beta = np.zeros(0), np.array([0.5])
        >>> path = _log_variance_recursion(np.zeros(4), 0.2, none, none, beta, 1.0)
        >>> np.log(path).round(6).tolist()
        [0.2, 0.3, 0.35, 0.375]

        A negative shock raises the next variance more than a positive one
        of the same size when :math:`\gamma < 0`, and a negative intercept
        cannot make the variance negative:

        >>> alpha, gamma = np.array([0.1]), np.array([-0.2])
        >>> down = _log_variance_recursion(np.array([-2.0, 0.0]), -1.0, alpha, gamma, beta, 1.0)
        >>> up = _log_variance_recursion(np.array([2.0, 0.0]), -1.0, alpha, gamma, beta, 1.0)
        >>> bool(down[1] > up[1]), bool(down.min() > 0.0)
        (True, True)
    """
    n, p, o, q = resid.shape[0], alpha.size, gamma.size, beta.size
    ln_sigma2 = np.empty(n)
    ln_backcast = float(np.log(backcast))
    e = np.zeros(n)
    for t in range(n):
        s = omega
        for i in range(p):
            s += alpha[i] * ((abs(e[t - 1 - i]) - _SQRT_2_OVER_PI) if t - 1 - i >= 0 else 0.0)
        for k in range(o):
            s += gamma[k] * (e[t - 1 - k] if t - 1 - k >= 0 else 0.0)
        for j in range(q):
            s += beta[j] * (ln_sigma2[t - 1 - j] if t - 1 - j >= 0 else ln_backcast)
        ln_sigma2[t] = s
        sigma = np.sqrt(np.exp(ln_sigma2[t]))
        e[t] = resid[t] / sigma if sigma > 0 else 0.0
    return np.exp(ln_sigma2)


def _arch_infinity_weights(
    phi: float, d: float, beta: float, truncation: int
) -> npt.NDArray[np.float64]:
    r"""Weights of the infinite-order representation of a fractional variance filter.

    A FIGARCH(1, d, 1) variance is a distributed lag of all past squared
    residuals,

    .. math::

       \sigma_t^2 = \frac{\omega}{1 - \beta}
       + \sum_{i=1}^{\infty} \lambda_i\, \varepsilon_{t-i}^2,
       \qquad
       \lambda(L) = 1 - \frac{(1 - \phi L)(1 - L)^d}{1 - \beta L},

    and the weights follow a first-order recursion. Writing
    :math:`(1 - L)^d = 1 - \sum_{i \ge 1} \delta_i L^i`,

    .. math::

       \lambda_1 = \phi - \beta + d, \qquad
       \lambda_i = \beta\, \lambda_{i-1} + \delta_i - \phi\, \delta_{i-1} .

    Uses the Chung (1999) recursion, which is better behaved numerically
    than expanding the fractional operator and dividing polynomials. For
    :math:`0 < d < 1` the weights decay hyperbolically, at the rate
    :math:`i^{-d-1}`, where those of a GARCH model decay geometrically;
    that slow decay is the long memory.

    Args:
        phi: The short-memory numerator weight :math:`\phi`.
        d: Fractional integration order :math:`d`.
        beta: The denominator weight :math:`\beta`.
        truncation: Number of weights to generate, at least one.

    Returns:
        The ``(truncation,)`` weights :math:`\lambda_1, \dots,
        \lambda_{\text{truncation}}`.

    Note:
        At :math:`d = 0` the weights are those of a GARCH(1,1) with
        :math:`\alpha = \phi - \beta`, namely
        :math:`(\phi - \beta) \beta^{i-1}`. For :math:`0 < d < 1` the
        infinite sequence sums to one, but slowly: with
        :math:`(\phi, d, \beta) = (0.2, 0.4, 0.5)` the first five thousand
        weights sum to about 0.96. Nothing is checked, so a ``truncation``
        below one raises ``IndexError``, and the weights are not guaranteed
        to be positive; the objective tests that.

    See Also:
        * :func:`_arch_infinity_variance` -- the variance path these
          weights produce.
        * :func:`~cultivars_engine._core._transforms._fractional_difference_weights`
          -- the :math:`\delta_i`.
        * :class:`~cultivars_engine._internals._objectives._FractionalVarianceObjective`
          -- whose admissibility test reads the weights.

    References:
        Baillie, R. T., Bollerslev, T., & Mikkelsen, H. O. (1996).
        Fractionally integrated generalized autoregressive conditional
        heteroskedasticity. *Journal of Econometrics*, 74(1), 3-30.

        Chung, C.-F. (1999). Estimating the fractionally integrated GARCH model.
        Working paper, National Taiwan University.

    Example:
        Without fractional integration the weights are geometric:

        >>> import numpy as np
        >>> weights = _arch_infinity_weights(0.7, 0.0, 0.5, 6)
        >>> bool(np.allclose(weights, 0.2 * 0.5 ** np.arange(6)))
        True

        With it the first weight is :math:`\phi - \beta + d`, every weight
        is positive at these parameters, and the sum approaches one from
        below:

        >>> long_memory = _arch_infinity_weights(0.2, 0.4, 0.5, 5000)
        >>> round(float(long_memory[0]), 10), bool(long_memory.min() > 0.0)
        (0.1, True)
        >>> bool(0.96 < long_memory.sum() < 1.0)
        True
    """
    delta = -_fractional_difference_weights(d, truncation + 1)[1:]
    lam = np.empty(truncation, dtype=np.float64)
    lam[0] = phi - beta + d
    for i in range(1, truncation):
        lam[i] = beta * lam[i - 1] + (delta[i] - phi * delta[i - 1])
    return lam


def _arch_infinity_variance(
    resid: npt.NDArray[np.float64],
    omega: float,
    phi: float,
    d: float,
    beta: float,
    backcast: float,
    truncation: int,
) -> npt.NDArray[np.float64]:
    r"""Variance path from the infinite-order representation, truncated.

    The path is

    .. math::

       \sigma_t^2 = \frac{\omega}{1 - \beta}
       + \sum_{i=1}^{M} \lambda_i\, \varepsilon_{t-i}^2 ,

    with :math:`M` the truncation and the :math:`\lambda_i` from
    :func:`_arch_infinity_weights`. Weights beyond the available history
    are applied to ``backcast``, so early in the sample the missing lags
    contribute a constant rather than being silently dropped.

    Args:
        resid: ``(n,)`` mean residuals :math:`\varepsilon_t`.
        omega: Variance intercept :math:`\omega`.
        phi: The short-memory numerator weight.
        d: Fractional integration order.
        beta: The denominator weight; it must differ from one.
        backcast: Pre-sample variance.
        truncation: Number of weights retained, :math:`M`.

    Returns:
        The ``(n,)`` conditional-variance path.

    Note:
        The weights after the truncation point are dropped, not backcast.
        Because the weights of a fractional filter sum to one only in the
        limit, and at the rate :math:`M^{-d}`, the dropped tail lowers the
        level of the path by its mass times the typical squared residual.
        With :math:`(\phi, \beta) = (0.2, 0.5)` a truncation of one
        thousand retains 0.93 of the mass at :math:`d = 0.4` and 0.65 at
        :math:`d = 0.2`.
        Nothing is checked: ``beta = 1`` raises ``ZeroDivisionError``.

    See Also:
        * :func:`_arch_infinity_weights` -- the weights.
        * :func:`_linear_variance_recursion` -- the short-memory filter it
          reduces to at :math:`d = 0`.
        * :data:`~cultivars_engine._core._defaults._DEFAULT_TRUNCATION` --
          the truncation the models use.
        * :class:`~cultivars.univariate.conditional_variance.FIGARCH` --
          the public model.

    References:
        Baillie, R. T., Bollerslev, T., & Mikkelsen, H. O. (1996).
        Fractionally integrated generalized autoregressive conditional
        heteroskedasticity. *Journal of Econometrics*, 74(1), 3-30.

    Example:
        At :math:`d = 0` the filter is a GARCH(1,1) with
        :math:`\alpha = \phi - \beta`, and the two paths agree once the
        geometric weights have died out:

        >>> import numpy as np
        >>> resid = np.random.default_rng(0).standard_normal(500)
        >>> filtered = _arch_infinity_variance(resid, 0.1, 0.7, 0.0, 0.5, 1.0, 400)
        >>> garch = _linear_variance_recursion(
        ...     resid, 0.1, np.array([0.2]), np.zeros(0), np.array([0.5]), 1.0
        ... )
        >>> bool(np.allclose(filtered[100:], garch[100:]))
        True

        The first variance is the intercept plus the backcast times the sum
        of the retained weights:

        >>> weights = _arch_infinity_weights(0.2, 0.4, 0.5, 1000)
        >>> path = _arch_infinity_variance(resid, 0.1, 0.2, 0.4, 0.5, 1.0, 1000)
        >>> bool(np.isclose(path[0], 0.1 / 0.5 + weights.sum())), bool(path.min() > 0.0)
        (True, True)
    """
    n = resid.shape[0]
    lam = _arch_infinity_weights(phi, d, beta, truncation)
    r2 = resid**2
    sigma2 = np.empty(n)
    intercept = omega / (1.0 - beta)
    for t in range(n):
        m = min(t, truncation)
        acc = intercept
        if m > 0:
            acc += float(np.dot(lam[:m], r2[t - 1 :: -1][:m]))
        if truncation > m:
            acc += backcast * float(lam[m:truncation].sum())
        sigma2[t] = acc
    return sigma2


def _moving_average_paths(
    psi: npt.NDArray[np.float64],
    impact: npt.NDArray[np.float64],
    shocks: npt.NDArray[np.float64],
    mean: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Future paths implied by stacked future shocks.

    For each draw the path is the unconditional forecast plus the
    accumulated effect of the structural shocks through the moving-average
    representation,

    .. math::

       y_{T+h} = \mu_h + \sum_{j=0}^{h-1} \Psi_j P\, \varepsilon_{T+h-j},
       \qquad h = 1, \dots, H .

    It is the forward map whose inverse problem
    :func:`~cultivars_engine._core._matrices._conditional_restrictions`
    sets up: that function writes conditions on the path as linear
    restrictions on the shocks, and this one turns shocks that satisfy them
    back into paths.

    Args:
        psi: ``(H, k, k)`` moving-average matrices :math:`\Psi_0, \dots,
            \Psi_{H-1}`.
        impact: ``(k, k)`` impact matrix :math:`P`.
        shocks: ``(S, H, k)`` standard shocks, one row of ``H`` future
            periods per draw, oldest horizon first.
        mean: ``(H, k)`` unconditional mean path :math:`\mu_h`.

    Returns:
        ``(S, H, k)`` paths, one per draw. ``mean`` is not modified.

    Note:
        Shapes are not checked. The cost is
        :math:`O(S H^2 k^2)`: every horizon revisits every earlier shock.

    See Also:
        * :func:`~cultivars_engine._core._matrices._conditional_restrictions`
          -- the restrictions the shocks are drawn under.
        * :func:`~cultivars_engine._core._matrices._moving_average_from_stack`
          -- which supplies ``psi``.
        * :func:`~cultivars.forecast.conditional.conditional_forecast` --
          the public function.

    References:
        Waggoner, D. F., & Zha, T. (1999). Conditional forecasts in dynamic
        multivariate models. *Review of Economics and Statistics*, 81(4),
        639-651.

    Example:
        A scalar AR(1) with coefficient one half and unit shocks in both
        periods: the second value carries half of the first shock.

        >>> import numpy as np
        >>> psi = np.array([[[1.0]], [[0.5]]])
        >>> _moving_average_paths(psi, np.eye(1), np.ones((1, 2, 1)), np.zeros((2, 1)))[0, :, 0]
        array([1. , 1.5])

        Shocks chosen to satisfy a restriction from
        :func:`~cultivars_engine._core._matrices._conditional_restrictions`
        produce a path that meets the condition:

        >>> from cultivars_engine._core._matrices import _conditional_restrictions
        >>> impact, target = np.array([[2.0]]), np.array([[np.nan], [1.0]])
        >>> R, r = _conditional_restrictions(psi, impact, target)
        >>> shocks = np.linalg.lstsq(R, r, rcond=None)[0].reshape(1, 2, 1)
        >>> path = _moving_average_paths(psi, impact, shocks, np.zeros((2, 1)))
        >>> round(float(path[0, 1, 0]), 10)
        1.0
    """
    horizon = psi.shape[0]
    structural = shocks @ impact.T  # (S, H, k)
    out = np.repeat(mean[None], shocks.shape[0], axis=0)
    for h in range(horizon):
        for j in range(h + 1):
            out[:, h] += structural[:, h - j] @ psi[j].T
    return np.asarray(out, dtype=np.float64)
