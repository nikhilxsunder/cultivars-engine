# filepath: /src/cultivars_engine/_core/_samplers.py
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

r"""Sampling primitives: the conditional draws the Gibbs samplers are built from.

A Gibbs sampler is a loop over blocks, each drawn from its distribution
given all the others, and most of the package's samplers share their
blocks: a covariance given residuals, a log-variance path given
residuals, the parameters of that path given the path. This module
holds the blocks. Its center is the stochastic-volatility model,

.. math::

   y_t = e^{h_t/2}\, \varepsilon_t,
   \qquad
   h_{t+1} = \mu + \phi\,(h_t - \mu) + \sigma\, \eta_t,

made conditionally linear and Gaussian by the device of Kim, Shephard
and Chib (1998): :math:`\log y_t^2 = h_t + \log \varepsilon_t^2`, and
the law of :math:`\log \varepsilon_t^2` is replaced by a seven-component
normal mixture whose component is drawn as one more block. Around it
sit the conjugate draws (inverse-Wishart, inverse-gamma), an exact
generalized-inverse-Gaussian sampler for the global-local shrinkage
priors, and the row draws of factor loadings and structural matrices.

Two commitments shape the module. First, every function here is either
an exact draw from the conditional its docstring states or a
Metropolis-Hastings step whose target is that conditional; no draw is
approximate. The one approximation in the volatility samplers is the
mixture itself, and it is a property of the model the sampler targets,
stated wherever it is used. Second, randomness is explicit and ordered:
every function takes the generator as an argument, draws from it in a
fixed order, and holds no state, so a seeded sampler reproduces its
chain. The functions that update an argument in place say so in their
first line and return nothing.

Nothing here imports from the internals layer. The models in
:mod:`cultivars_engine._internals._models` compose these blocks into
sweeps and own the loop over iterations; the one recursion over time
that lives here, :func:`_scalar_ffbs`, is a scalar Kalman filter and
backward sampler written out because the volatility blocks call it once
per equation per sweep.

Layout. :func:`_draw_inverse_wishart`, :func:`_draw_inverse_gamma` and
:func:`_gamma_from_mode` are the conjugate pieces.
:func:`_draw_generalized_inverse_gaussian` dispatches to
:func:`_gig_rou`, :func:`_gig_tail` and :func:`_gig_corner`. The
volatility blocks are :func:`_draw_mixture_indicators`,
:func:`_scalar_ffbs`, :func:`_draw_volatility_path`,
:func:`_draw_stationary_volatility_path`, :func:`_draw_persistence`,
:func:`_draw_volatility_parameters`,
:func:`_interweave_volatility_parameters`,
:func:`_draw_triangular_volatility_block`, and for Student-t errors
:func:`_draw_scale_mixture` and :func:`_draw_degrees_of_freedom`.
:func:`_draw_factors` and :func:`_draw_loading_rows` serve the factor
model and :func:`_draw_structural_rows` the structural one.
:func:`_mix_predictive_paths` and :func:`_draw_conditional_shocks`
draw forecasts, not parameters.

References:
    Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
    Likelihood inference and comparison with ARCH models. *Review of
    Economic Studies*, 65(3), 361-393.

    Kastner, G., & Frühwirth-Schnatter, S. (2014). Ancillarity-sufficiency
    interweaving strategy (ASIS) for boosting MCMC estimation of
    stochastic volatility models. *Computational Statistics & Data
    Analysis*, 76, 408-423.

    Primiceri, G. E. (2005). Time varying structural vector
    autoregressions and monetary policy. *Review of Economic Studies*,
    72(3), 821-852.

    Waggoner, D. F., & Zha, T. (2003). A Gibbs sampler for structural
    vector autoregressions. *Journal of Economic Dynamics and Control*,
    28(2), 349-366.

Example:
    One sweep of the stochastic-volatility sampler on a series whose
    variance steps up half way: the path block, the parameter block,
    then the interweaving step. After a few hundred sweeps the path has
    found the step.

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> scale = np.exp(0.5 * np.repeat([-2.0, 1.0], 150))
    >>> y = scale * rng.standard_normal(300)
    >>> h, mu, phi, sigma2 = np.zeros(300), 0.0, 0.9, 0.1
    >>> priors = {"prior_mu": (0.0, 10.0), "prior_phi": (20.0, 1.5)}
    >>> priors["prior_sigma2"] = (2.5, 0.025)
    >>> for _ in range(300):
    ...     h = _draw_stationary_volatility_path(y, h, mu=mu, phi=phi, sigma2=sigma2, rng=rng)
    ...     mu, phi, sigma2 = _draw_volatility_parameters(
    ...         h, mu=mu, phi=phi, sigma2=sigma2, rng=rng, **priors
    ...     )
    ...     h, mu, phi, sigma2 = _interweave_volatility_parameters(
    ...         y, h, mu=mu, phi=phi, sigma2=sigma2, rng=rng, **priors
    ...     )
    >>> bool(h[:150].mean() < -1.0 and h[150:].mean() > 0.0)
    True
    >>> bool(abs(phi) < 1.0 and sigma2 > 0.0)
    True
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import scipy.linalg as sla
import scipy.special as ssp
import scipy.stats as sst
from scipy.special import gammaln

from ..exceptions import NumericalError
from ._defaults import _GIG_MAX_ROUNDS, _GIG_TINY, _KSC_MEAN, _KSC_PROB, _KSC_VAR, _OFFSET

__all__ = [
    "_draw_conditional_shocks",
    "_draw_degrees_of_freedom",
    "_draw_factors",
    "_draw_generalized_inverse_gaussian",
    "_draw_inverse_gamma",
    "_draw_inverse_wishart",
    "_draw_loading_rows",
    "_draw_mixture_indicators",
    "_draw_persistence",
    "_draw_scale_mixture",
    "_draw_stationary_volatility_path",
    "_draw_structural_rows",
    "_draw_triangular_volatility_block",
    "_draw_volatility_parameters",
    "_draw_volatility_path",
    "_gamma_from_mode",
    "_gig_corner",
    "_gig_rou",
    "_gig_tail",
    "_interweave_volatility_parameters",
    "_mix_predictive_paths",
    "_scalar_ffbs",
]


def _draw_inverse_wishart(
    scale: npt.NDArray[np.float64], df: float, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    r"""One inverse-Wishart draw.

    .. math::

       \Sigma \sim \mathcal{IW}(S, \nu),
       \qquad
       p(\Sigma) \propto |\Sigma|^{-(\nu + k + 1)/2}
       \exp\!\bigl(-\tfrac12 \operatorname{tr}(S\, \Sigma^{-1})\bigr),

    with mean :math:`S / (\nu - k - 1)` for :math:`\nu > k + 1`. It is the
    conditional of an innovation covariance given the residuals under a
    normal-inverse-Wishart or independent normal-Wishart prior, where
    :math:`S` is the prior scale plus the residual cross-product and
    :math:`\nu` the prior degrees of freedom plus the sample size.

    Args:
        scale: ``(k, k)`` positive-definite scale matrix :math:`S`.
        df: Degrees of freedom :math:`\nu`, greater than ``k - 1``.
        rng: Random generator.

    Returns:
        A ``(k, k)`` positive-definite matrix. A one-dimensional problem
        returns a ``(1, 1)`` array, not a scalar.

    Raises:
        NumericalError: If the scale has lost positive definiteness, which
            in a Gibbs loop means an upstream block has collapsed.

    Note:
        Degrees of freedom at or below ``k - 1`` raise SciPy's
        ``ValueError``, and symmetry of the scale is not checked: only one
        triangle is read.

    See Also:
        * :func:`_draw_inverse_gamma` -- the scalar case, in a different
          parameterization.
        * :class:`~cultivars.multivariate.large_dim.bayesian.BVAR` and
          :class:`~cultivars.multivariate.large_dim.gibbs.GibbsBVAR` -- which
          draw their innovation covariance with it.
        * :class:`~cultivars.bayes.priors.NormalInverseWishartPrior` -- the
          conjugate prior.

    Example:
        Draws are symmetric and positive definite and average to
        :math:`S / (\nu - k - 1)`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> scale = np.array([[2.0, 0.5], [0.5, 1.0]])
        >>> draws = np.array([_draw_inverse_wishart(scale, 7.0, rng) for _ in range(2000)])
        >>> bool(np.allclose(draws, np.swapaxes(draws, 1, 2)))
        True
        >>> bool(np.linalg.eigvalsh(draws).min() > 0.0)
        True
        >>> bool(np.abs(draws.mean(axis=0) - scale / 4.0).max() < 0.03)
        True
        >>> indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
        >>> _draw_inverse_wishart(indefinite, 5.0, rng)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: an inverse-Wishart scale matrix lost ...
    """
    try:
        draw = np.asarray(
            sst.invwishart.rvs(df=df, scale=scale, random_state=rng),
            dtype=np.float64,
        )
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "an inverse-Wishart scale matrix lost positive definiteness during sampling."
        ) from error
    return np.atleast_2d(draw)


def _draw_inverse_gamma(shape: float, rate: float, rng: np.random.Generator) -> float:
    r"""One inverse-gamma draw under the shape/rate convention.

    .. math::

       x \sim \mathcal{IG}(a, b),
       \qquad
       p(x) \propto x^{-a-1} e^{-b/x},

    drawn as :math:`b / g` with :math:`g \sim \operatorname{Gamma}(a, 1)`.
    The mean is :math:`b / (a - 1)` for :math:`a > 1`. It is the
    conditional of a variance given Gaussian residuals: with prior
    :math:`\mathcal{IG}(a_0, b_0)` and :math:`n` residuals of sum of
    squares :math:`s`, the posterior is
    :math:`\mathcal{IG}(a_0 + n/2,\ b_0 + s/2)`.

    Args:
        shape: Shape parameter :math:`a`, positive.
        rate: Rate parameter :math:`b`, positive, so the mean is
            ``b / (a - 1)`` for ``a > 1``. It is the scale of the
            inverse-gamma and the rate of the gamma that the reciprocal
            follows.
        rng: Random generator.

    Returns:
        A positive scalar.

    Note:
        Neither parameter is checked. A negative rate returns a negative
        number, a zero shape divides by zero, and a negative shape raises
        NumPy's ``ValueError``.

    See Also:
        * :func:`_draw_inverse_wishart` -- the matrix case.
        * :func:`_draw_volatility_parameters` and
          :func:`_draw_triangular_volatility_block` -- which draw
          innovation variances with it.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> draws = np.array([_draw_inverse_gamma(3.0, 2.0, rng) for _ in range(20000)])
        >>> bool(draws.min() > 0.0), bool(abs(draws.mean() - 2.0 / (3.0 - 1.0)) < 0.03)
        (True, True)
        >>> bool(abs((1.0 / draws).mean() - 3.0 / 2.0) < 0.03)
        True
    """
    return float(rate / rng.gamma(shape, 1.0))


def _draw_mixture_indicators(
    log_squared: npt.NDArray[np.float64],
    log_variance: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.intp]:
    r"""Draw the KSC mixture component behind each observation.

    Kim, Shephard and Chib (1998) approximate the law of
    :math:`\log \varepsilon_t^2`, a log chi-squared with one degree of
    freedom, by a mixture of seven normals with weights :math:`q_j`, means
    :math:`m_j` and variances :math:`v_j^2`. Given the component
    :math:`s_t`, the transformed observation
    :math:`y^*_t = \log(e_t^2 + c)` is Gaussian around the log variance,
    and the component has the discrete conditional

    .. math::

       \Pr(s_t = j \mid y^*_t, h_t) \propto
       q_j\, v_j^{-1}
       \exp\!\Bigl(-\frac{(y^*_t - h_t - m_j)^2}{2 v_j^2}\Bigr),

    independently across periods. The draw is by inversion of the
    cumulative probabilities, one uniform per period, with the kernel
    formed in logs so a far outlier does not underflow every component.

    Args:
        log_squared: ``(n,)`` transformed observations
            ``log(e_t**2 + offset)``, one per period.
        log_variance: ``(n,)`` current log-variance path :math:`h_t`.
        rng: Random generator.

    Returns:
        ``(n,)`` component indices in ``0..6``, to be used as indices into
        the mixture constants.

    Note:
        The means in :data:`~cultivars_engine._core._defaults._KSC_MEAN`
        already include the log chi-squared mean of :math:`-1.2704`, so
        the conditional observation is
        :math:`y^*_t - m_{s_t} = h_t + v_{s_t} \xi_t` with no further
        centering.

    See Also:
        * :func:`_draw_volatility_path` and
          :func:`_draw_stationary_volatility_path` -- which draw the path
          given the components.
        * :func:`_interweave_volatility_parameters` -- which redraws them
          before its regression.
        * :data:`~cultivars_engine._core._defaults._KSC_PROB`,
          :data:`~cultivars_engine._core._defaults._KSC_MEAN` and
          :data:`~cultivars_engine._core._defaults._KSC_VAR` -- the
          constants.

    References:
        Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
        Likelihood inference and comparison with ARCH models. *Review of
        Economic Studies*, 65(3), 361-393.

    Example:
        The same observation and log variance in every period, so the
        frequencies of the draw estimate one conditional distribution:

        >>> import numpy as np
        >>> from cultivars_engine._core._defaults import _KSC_MEAN, _KSC_PROB, _KSC_VAR
        >>> rng = np.random.default_rng(0)
        >>> n = 100000
        >>> drawn = _draw_mixture_indicators(np.full(n, -3.0), np.zeros(n), rng)
        >>> gap = -3.0 - _KSC_MEAN
        >>> kernel = _KSC_PROB / np.sqrt(_KSC_VAR) * np.exp(-0.5 * gap**2 / _KSC_VAR)
        >>> exact = kernel / kernel.sum()
        >>> bool(np.abs(np.bincount(drawn, minlength=7) / n - exact).max() < 0.005)
        True
        >>> int(drawn.min()) >= 0 and int(drawn.max()) <= 6
        True
    """
    gap = log_squared[:, None] - log_variance[:, None] - _KSC_MEAN[None, :]
    log_kernel = (
        np.log(_KSC_PROB)[None, :]
        - 0.5 * np.log(_KSC_VAR)[None, :]
        - 0.5 * gap**2 / _KSC_VAR[None, :]
    )
    log_kernel -= log_kernel.max(axis=1, keepdims=True)
    prob = np.exp(log_kernel)
    prob /= prob.sum(axis=1, keepdims=True)
    uniform = np.asarray(rng.random(int(log_squared.shape[0])), dtype=np.float64)
    return np.asarray((prob.cumsum(axis=1) < uniform[:, None]).sum(axis=1), dtype=np.intp)


def _gig_rou(
    p: npt.NDArray[np.float64],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Ratio-of-uniforms with mode shift, for the concentrated region.

    The regime :math:`\omega = \sqrt{ab} \ge 1` of
    :func:`_draw_generalized_inverse_gaussian`, where the density
    :math:`f(x) \propto x^{p-1} e^{-(ax + b/x)/2}` is a single well-formed
    hump. With :math:`m` the mode, a pair :math:`(u, v)` uniform on the
    region

    .. math::

       \bigl\{(u, v):\ 0 < v \le \sqrt{f(m + u/v)}\bigr\}

    gives :math:`x = m + u/v` with density :math:`f`. The pair is proposed
    uniformly on the bounding rectangle of that region and accepted when it
    falls inside. The method is exact for :math:`\omega \ge 1`: the
    bounding box comes from the two stationary points of
    :math:`(x - m)^2 f(x)`, whose defining cubic is solved trigonometrically
    in the mode-scaled variable :math:`x / m` so its roots stay order one
    however extreme the raw parameters are.

    Args:
        p: ``(n,)`` orders.
        a: ``(n,)`` tilts, positive.
        b: ``(n,)`` chi parameters, positive.
        rng: Random generator.

    Returns:
        ``(n,)`` positive draws.

    Raises:
        NumericalError: If a bounding box cannot be bracketed (a parameter
            is not finite, for one), or an element is still not accepted
            after :data:`~cultivars_engine._core._defaults._GIG_MAX_ROUNDS`
            rounds.

    Note:
        All elements are proposed together and only the rejected ones are
        proposed again, so the number of generator calls depends on the
        draws; the stream is reproducible for a given seed and input, not
        aligned element by element across inputs. The arguments must be
        flat arrays of one length; the dispatcher guarantees it.

    See Also:
        * :func:`_draw_generalized_inverse_gaussian` -- the dispatcher, the
          only caller.
        * :func:`_gig_tail` and :func:`_gig_corner` -- the two samplers for
          :math:`\omega < 1`.

    References:
        Dagpunar, J. S. (1989). An easily implemented generalised inverse
        Gaussian generator. *Communications in Statistics - Simulation and
        Computation*, 18(2), 703-710.

        Hörmann, W., & Leydold, J. (2014). Generating generalized inverse
        Gaussian random variates. *Statistics and Computing*, 24(4), 547-557.

    Example:
        The mean of the distribution is
        :math:`\sqrt{b/a}\, K_{p+1}(\omega) / K_p(\omega)`:

        >>> import numpy as np
        >>> from scipy.special import kv
        >>> rng = np.random.default_rng(0)
        >>> p, a, b = np.full(50000, 0.5), np.full(50000, 4.0), np.full(50000, 9.0)
        >>> draws = _gig_rou(p, a, b, rng)
        >>> exact = np.sqrt(9.0 / 4.0) * kv(1.5, 6.0) / kv(0.5, 6.0)
        >>> bool(draws.min() > 0.0), bool(abs(draws.mean() / exact - 1.0) < 0.01)
        (True, True)
    """
    mode = np.where(
        p < 1.0,
        b / (np.sqrt((1.0 - p) ** 2 + a * b) + (1.0 - p)),
        ((p - 1.0) + np.sqrt((p - 1.0) ** 2 + a * b)) / a,
    )
    alpha = a * mode
    beta = b / mode
    cubic2 = -(4.0 + 2.0 * (p - 1.0) + alpha) / alpha
    cubic1 = -(beta - 2.0 * (p - 1.0)) / alpha
    cubic0 = beta / alpha
    shift = cubic2 / 3.0
    reduced_p = cubic1 - cubic2**2 / 3.0
    reduced_q = 2.0 * cubic2**3 / 27.0 - cubic2 * cubic1 / 3.0 + cubic0
    radius = np.sqrt(np.maximum(-reduced_p / 3.0, 1e-300))
    angle = np.arccos(np.clip(-reduced_q / (2.0 * radius**3), -1.0, 1.0))
    roots = np.stack(
        [2.0 * radius * np.cos((angle - 2.0 * np.pi * turn) / 3.0) - shift for turn in range(3)]
    )

    def log_kernel(
        y: npt.NDArray[np.float64], idx: npt.NDArray[np.intp] | slice
    ) -> npt.NDArray[np.float64]:
        """Log density at the mode-scaled point ``y``, normalized to zero at the mode."""
        return (p[idx] - 1.0) * np.log(y) - 0.5 * (
            alpha[idx] * (y - 1.0) + beta[idx] * (1.0 / y - 1.0)
        )

    below = np.where((roots > 0.0) & (roots < 1.0), roots, -np.inf).max(axis=0)
    above = np.where(roots > 1.0, roots, np.inf).min(axis=0)
    if not (np.all(np.isfinite(below)) and np.all(np.isfinite(above))):
        raise NumericalError(
            "a generalized-inverse-Gaussian bounding box could not be "
            "bracketed; the conditional's parameters have degenerated."
        )
    everything = slice(None)
    u_lo = (below - 1.0) * np.exp(0.5 * log_kernel(below, everything))
    u_hi = (above - 1.0) * np.exp(0.5 * log_kernel(above, everything))
    out = np.empty(p.size)
    active = np.arange(p.size)
    for _ in range(_GIG_MAX_ROUNDS):
        if not active.size:
            return out
        u = u_lo[active] + (u_hi[active] - u_lo[active]) * rng.random(active.size)
        v = np.asarray(rng.random(active.size), dtype=np.float64)
        y = 1.0 + u / v
        inside = y > 0.0
        log_height = np.full(active.size, -np.inf)
        log_height[inside] = log_kernel(y[inside], active[inside])
        accepted = 2.0 * np.log(v) <= log_height
        out[active[accepted]] = mode[active[accepted]] * y[accepted]
        active = active[~accepted]
    raise NumericalError(
        "generalized-inverse-Gaussian rejection sampling failed to accept; "
        "the conditional's parameters have degenerated."
    )


def _gig_tail(
    p: npt.NDArray[np.float64],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Boundary-proposal rejection, for the diffuse region away from zero order.

    The regime :math:`\omega = \sqrt{ab} < 1` with :math:`|p| \ge 0.2` of
    :func:`_draw_generalized_inverse_gaussian`. For :math:`\omega < 1` the
    density :math:`f(x) \propto x^{p-1} e^{-(ax + b/x)/2}` is close to the
    distribution it degenerates to, which is therefore an efficient and
    exactly dominating proposal:

    .. math::

       p < 0:&\quad x \sim \mathcal{IG}(-p,\ b/2),
       \quad \text{accepted with probability } e^{-ax/2}, \\
       p > 0:&\quad x \sim \operatorname{Gamma}(p,\ \text{scale } 2/a),
       \quad \text{accepted with probability } e^{-b/(2x)} .

    The factor dropped from the proposal is at most one, so it is the
    acceptance probability itself. Acceptance approaches one as
    :math:`\omega` falls.

    Args:
        p: ``(n,)`` orders, non-zero.
        a: ``(n,)`` tilts, positive.
        b: ``(n,)`` chi parameters, positive.
        rng: Random generator.

    Returns:
        ``(n,)`` positive draws.

    Raises:
        NumericalError: If an element is still not accepted after
            :data:`~cultivars_engine._core._defaults._GIG_MAX_ROUNDS`
            rounds.

    Note:
        The method is valid for any non-zero order; the dispatcher keeps
        it away from small :math:`|p|` because the acceptance rate falls
        there, which is the case :func:`_gig_corner` exists for. An order
        of exactly zero would ask NumPy for a gamma variate of shape zero.

    See Also:
        * :func:`_draw_generalized_inverse_gaussian` -- the dispatcher, the
          only caller.
        * :func:`_gig_rou` and :func:`_gig_corner` -- the other two
          regimes.

    Example:
        >>> import numpy as np
        >>> from scipy.special import kv
        >>> rng = np.random.default_rng(0)
        >>> p, a, b = np.full(50000, 3.0), np.full(50000, 0.5), np.full(50000, 0.5)
        >>> draws = _gig_tail(p, a, b, rng)
        >>> exact = kv(4.0, 0.5) / kv(3.0, 0.5)
        >>> bool(draws.min() > 0.0), bool(abs(draws.mean() / exact - 1.0) < 0.02)
        (True, True)
    """
    out = np.empty(p.size)
    active = np.arange(p.size)
    for _ in range(_GIG_MAX_ROUNDS):
        if not active.size:
            return out
        order = p[active]
        negative = order < 0.0
        x = np.empty(active.size)
        x[negative] = (b[active][negative] / 2.0) / rng.gamma(-order[negative], 1.0)
        x[~negative] = rng.gamma(order[~negative], 2.0 / a[active][~negative])
        log_accept = np.where(
            negative,
            -a[active] * x / 2.0,
            -b[active] / (2.0 * np.maximum(x, 1e-300)),
        )
        accepted = np.log(rng.random(active.size)) <= log_accept
        out[active[accepted]] = x[accepted]
        active = active[~accepted]
    raise NumericalError(
        "generalized-inverse-Gaussian rejection sampling failed to accept; "
        "the conditional's parameters have degenerated."
    )


def _gig_corner(
    p: npt.NDArray[np.float64],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Piecewise-hat rejection for the diffuse region near zero order.

    The regime :math:`\omega = \sqrt{ab} < 1` with :math:`|p| < 0.2` of
    :func:`_draw_generalized_inverse_gaussian`. With :math:`|p| < 1/2` and
    small :math:`\omega` the density
    :math:`f(x) = x^{p-1} e^{-(ax + b/x)/2}` is close to log-uniform
    between its two exponential cutoffs, so neither boundary distribution
    alone proposes well. The hat is exact and piecewise, with break points

    .. math::

       L = \frac{b}{2(1 - 2p)}, \qquad U = \frac{2(2p + 1)}{a} :

    a truncated inverse-Gamma below :math:`L`, the log-uniform envelope
    :math:`\propto 1/x` on :math:`[L, U]`, and a truncated Gamma above
    :math:`U`, each bounded by its regional supremum. A piece is chosen
    with probability proportional to its mass, a point is drawn from it by
    inversion, and the point is accepted with probability :math:`f` over
    the hat. The construction is valid whenever :math:`L < U`, that is
    :math:`\omega^2 < 4(2p + 1)(1 - 2p)`, which the caller's
    :math:`|p| < 0.2` and :math:`\omega < 1` guarantee.

    Args:
        p: ``(n,)`` orders, inside :math:`(-1/2, 1/2)`.
        a: ``(n,)`` tilts, positive.
        b: ``(n,)`` chi parameters, positive.
        rng: Random generator.

    Returns:
        ``(n,)`` positive draws.

    Raises:
        NumericalError: If an element is still not accepted after
            :data:`~cultivars_engine._core._defaults._GIG_MAX_ROUNDS`
            rounds.

    Note:
        The validity condition is the caller's to meet and is not checked
        here: with :math:`L \ge U` the middle piece has a non-positive
        mass and the result is not a draw from the density.

    See Also:
        * :func:`_draw_generalized_inverse_gaussian` -- the dispatcher, the
          only caller.
        * :func:`_gig_rou` and :func:`_gig_tail` -- the other two regimes.

    Example:
        An order of zero with small parameters, where the density is
        symmetric on the log scale about :math:`\tfrac12 \log(b/a)`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> p, a, b = np.zeros(50000), np.full(50000, 0.05), np.full(50000, 0.2)
        >>> draws = _gig_corner(p, a, b, rng)
        >>> bool(draws.min() > 0.0)
        True
        >>> bool(abs(np.log(draws).mean() - 0.5 * np.log(0.2 / 0.05)) < 0.03)
        True
    """
    lower = 0.5 * b / (1.0 - 2.0 * p)
    upper = 2.0 * (2.0 * p + 1.0) / a
    log_m1 = (p + 0.5) * np.log(lower)
    log_m2 = (p - 0.5) * np.log(upper)
    log_m3 = np.maximum(p * np.log(lower), p * np.log(upper))
    tail1 = np.asarray(ssp.gammaincc(0.5, 1.0 - 2.0 * p), dtype=np.float64)
    tail2 = np.asarray(ssp.gammaincc(0.5, 2.0 * p + 1.0), dtype=np.float64)
    root_pi = float(np.sqrt(np.pi))
    log_z1 = log_m1 + 0.5 * (np.log(2.0) - np.log(b)) + np.log(root_pi * tail1)
    log_z2 = log_m2 + 0.5 * (np.log(2.0) - np.log(a)) + np.log(root_pi * tail2)
    log_z3 = log_m3 + np.log(np.log(upper / lower))
    peak = np.maximum(np.maximum(log_z1, log_z2), log_z3)
    w1 = np.exp(log_z1 - peak)
    w2 = np.exp(log_z2 - peak)
    w3 = np.exp(log_z3 - peak)
    total = w1 + w2 + w3
    out = np.empty(p.size)
    active = np.arange(p.size)
    for _ in range(_GIG_MAX_ROUNDS):
        if not active.size:
            return out
        pick = rng.random(active.size) * total[active]
        in1 = pick < w1[active]
        in3 = ~in1 & (pick < (w1 + w3)[active])
        in2 = ~in1 & ~in3
        x = np.empty(active.size)
        idx1, idx3, idx2 = active[in1], active[in3], active[in2]
        draw = np.asarray(
            ssp.gammainccinv(0.5, rng.random(idx1.size) * tail1[idx1]),
            dtype=np.float64,
        )
        x[in1] = b[idx1] / (2.0 * draw)
        x[in3] = np.exp(
            np.log(lower[idx3])
            + (np.log(upper[idx3]) - np.log(lower[idx3])) * rng.random(idx3.size)
        )
        draw = np.asarray(
            ssp.gammainccinv(0.5, rng.random(idx2.size) * tail2[idx2]),
            dtype=np.float64,
        )
        x[in2] = 2.0 * draw / a[idx2]
        log_f = (p[active] - 1.0) * np.log(x) - 0.5 * (a[active] * x + b[active] / x)
        log_hat = np.empty(active.size)
        log_hat[in1] = log_m1[idx1] - 1.5 * np.log(x[in1]) - b[idx1] / (2.0 * x[in1])
        log_hat[in3] = log_m3[idx3] - np.log(x[in3])
        log_hat[in2] = log_m2[idx2] - 0.5 * np.log(x[in2]) - a[idx2] * x[in2] / 2.0
        accepted = np.log(rng.random(active.size)) <= log_f - log_hat
        out[active[accepted]] = x[accepted]
        active = active[~accepted]
    raise NumericalError(
        "generalized-inverse-Gaussian rejection sampling failed to accept; "
        "the conditional's parameters have degenerated."
    )


def _draw_generalized_inverse_gaussian(
    order: npt.NDArray[np.float64] | float,
    tilt: npt.NDArray[np.float64] | float,
    chi: npt.NDArray[np.float64] | float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Elementwise generalized-inverse-Gaussian draws.

    .. math::

       x \sim \operatorname{GIG}(p, a, b),
       \qquad
       f(x) \propto x^{p-1} \exp\!\bigl(-\tfrac12 (a x + b / x)\bigr),
       \quad x > 0,

    with :math:`p` the order, :math:`a` the tilt, and :math:`b` the chi
    parameter -- the conditional that the Dirichlet-Laplace and
    Normal-Gamma hierarchies both land on. Everything here is exact
    rejection sampling, vectorized over elements because a global-local
    Gibbs sweep redraws thousands of these with element-specific
    parameters and a per-element library call is three orders of magnitude
    too slow. Three interior regimes get three exact samplers --
    ratio-of-uniforms where the density is concentrated
    (:math:`\omega = \sqrt{ab} \ge 1`), boundary-distribution proposals
    where it is diffuse with the order away from zero, and a piecewise
    log-uniform hat where it is diffuse with the order near zero, the
    regime where the density is nearly flat on the log scale between its
    two exponential cutoffs. The two boundary faces are drawn as the
    distributions they are (:math:`b \to 0` a Gamma, :math:`a \to 0` an
    inverse-Gamma) rather than approached.

    Args:
        order: The order :math:`p`; any real, broadcast against the others.
        tilt: The rate-like parameter :math:`a`, non-negative.
        chi: The reciprocal-rate-like parameter :math:`b`, non-negative.
        rng: Random generator.

    Returns:
        Positive draws in the broadcast shape; a zero-dimensional array
        when all three parameters are scalars.

    Raises:
        NumericalError: If a boundary face has no proper limit (``chi``
            near zero needs positive order; ``tilt`` near zero needs
            negative order), a parameter is not finite, or rejection fails
            to accept.

    Note:
        The regimes, in the order they are tested per element:

        * ``chi <= 1e-12``: a Gamma with shape ``order`` and scale
          ``2 / tilt``.
        * ``tilt <= 1e-12``: an inverse-Gamma with shape ``-order`` and
          scale ``chi / 2``.
        * ``omega >= 1``: :func:`_gig_rou`.
        * ``omega < 1`` and ``abs(order) >= 0.2``: :func:`_gig_tail`.
        * otherwise: :func:`_gig_corner`.

        Negative parameters are not refused as such. A negative ``chi``
        falls on the Gamma face and is drawn as if it were zero; a negative
        ``tilt`` falls on the inverse-Gamma face. With both parameters at
        zero and a positive order the Gamma face is asked for an infinite
        scale and returns ``inf``.

    See Also:
        * :func:`_gig_rou`, :func:`_gig_tail` and :func:`_gig_corner` --
          the three interior samplers.
        * :class:`~cultivars.bayes.priors.DirichletLaplacePrior` and
          :class:`~cultivars.bayes.priors.NormalGammaPrior` -- whose local
          scales are drawn with it.

    References:
        Hörmann, W., & Leydold, J. (2014). Generating generalized inverse
        Gaussian random variates. *Statistics and Computing*, 24(4), 547-557.

        Bhattacharya, A., Pati, D., Pillai, N. S., & Dunson, D. B. (2015).
        Dirichlet-Laplace priors for optimal shrinkage. *Journal of the
        American Statistical Association*, 110(512), 1479-1490.

        Griffin, J. E., & Brown, P. J. (2010). Inference with normal-gamma
        prior distributions in regression problems. *Bayesian Analysis*,
        5(1), 171-188.

    Example:
        One call that covers the three interior regimes, one per column,
        checked against the exact mean
        :math:`\sqrt{b/a}\, K_{p+1}(\omega) / K_p(\omega)`:

        >>> import numpy as np
        >>> from scipy.special import kv
        >>> rng = np.random.default_rng(0)
        >>> order = np.array([0.5, 3.0, 0.1])
        >>> tilt = np.array([4.0, 0.5, 0.4])
        >>> chi = np.tile([9.0, 0.5, 0.3], (50000, 1))
        >>> draws = _draw_generalized_inverse_gaussian(order, tilt, chi, rng)
        >>> draws.shape
        (50000, 3)
        >>> omega = np.sqrt(tilt * chi[0])
        >>> exact = np.sqrt(chi[0] / tilt) * kv(order + 1.0, omega) / kv(order, omega)
        >>> bool(np.abs(draws.mean(axis=0) / exact - 1.0).max() < 0.03)
        True

        The face at ``chi = 0`` is a Gamma, and it needs a positive order:

        >>> face = _draw_generalized_inverse_gaussian(np.full(50000, 2.0), 3.0, 0.0, rng)
        >>> bool(abs(face.mean() - 2.0 * 2.0 / 3.0) < 0.02)
        True
        >>> _draw_generalized_inverse_gaussian(-1.0, 3.0, 0.0, rng)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: a generalized-inverse-Gaussian conditional ...
    """
    p, a, b = np.broadcast_arrays(
        np.asarray(order, dtype=np.float64),
        np.asarray(tilt, dtype=np.float64),
        np.asarray(chi, dtype=np.float64),
    )
    shape = p.shape
    p = p.ravel().astype(np.float64, copy=True)
    a = a.ravel().astype(np.float64, copy=True)
    b = b.ravel().astype(np.float64, copy=True)
    out = np.empty(p.size)
    gamma_face = b <= _GIG_TINY
    inverse_face = (a <= _GIG_TINY) & ~gamma_face
    interior = ~gamma_face & ~inverse_face
    if np.any(gamma_face):
        if np.any(p[gamma_face] <= 0.0):
            raise NumericalError(
                "a generalized-inverse-Gaussian conditional degenerated: "
                "chi near zero with non-positive order has no proper limit."
            )
        out[gamma_face] = rng.gamma(p[gamma_face], 2.0 / a[gamma_face])
    if np.any(inverse_face):
        if np.any(p[inverse_face] >= 0.0):
            raise NumericalError(
                "a generalized-inverse-Gaussian conditional degenerated: "
                "tilt near zero with non-negative order has no proper limit."
            )
        out[inverse_face] = (b[inverse_face] / 2.0) / rng.gamma(-p[inverse_face], 1.0)
    if np.any(interior):
        omega = np.sqrt(a[interior] * b[interior])
        concentrated = interior.copy()
        concentrated[interior] = omega >= 1.0
        diffuse_tail = interior.copy()
        diffuse_tail[interior] = (omega < 1.0) & (np.abs(p[interior]) >= 0.2)
        diffuse_corner = interior & ~concentrated & ~diffuse_tail
        if np.any(concentrated):
            out[concentrated] = _gig_rou(p[concentrated], a[concentrated], b[concentrated], rng)
        if np.any(diffuse_tail):
            out[diffuse_tail] = _gig_tail(p[diffuse_tail], a[diffuse_tail], b[diffuse_tail], rng)
        if np.any(diffuse_corner):
            out[diffuse_corner] = _gig_corner(
                p[diffuse_corner], a[diffuse_corner], b[diffuse_corner], rng
            )
    return out.reshape(shape)


def _gamma_from_mode(mode: float, sd: float) -> tuple[float, float]:
    r"""Gamma shape and scale matching a stated mode and standard deviation.

    The parameterization Giannone, Lenza and Primiceri (2015) state their
    hyperpriors in. A Gamma with shape :math:`a` and scale :math:`b` has
    mode :math:`m = (a - 1) b` and variance :math:`a b^2`, so
    :math:`s^2 = (m/b + 1)\, b^2` and the scale is the positive root of

    .. math::

       b^2 + m b - s^2 = 0,
       \qquad
       b = \tfrac12 \bigl(\sqrt{m^2 + 4 s^2} - m\bigr),
       \qquad
       a = \frac{m}{b} + 1 .

    A mode is easier to elicit than a mean for a tightness hyperparameter:
    it is the value the prior says is most plausible.

    Args:
        mode: The distribution's mode :math:`m`, non-negative.
        sd: The distribution's standard deviation :math:`s`, positive.

    Returns:
        ``(shape, scale)``. A zero mode gives a shape of one, the
        exponential distribution.

    Note:
        The arguments are not checked. A zero standard deviation divides
        by zero and returns an infinite shape with a NumPy warning; a
        negative mode returns a shape below one, whose density is
        unbounded at zero and has no interior mode.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.hierarchical.HierarchicalBVAR`
          -- which states its hyperpriors this way.

    References:
        Giannone, D., Lenza, M., & Primiceri, G. E. (2015). Prior selection
        for vector autoregressions. *Review of Economics and Statistics*,
        97(2), 436-451.

    Example:
        The hyperprior on overall tightness, mode 0.2 and standard
        deviation 0.4, and the round trip back to the two moments:

        >>> import numpy as np
        >>> shape, scale = _gamma_from_mode(0.2, 0.4)
        >>> round(float(shape), 4), round(scale, 4)
        (1.6404, 0.3123)
        >>> round(float((shape - 1.0) * scale), 12), round(float(np.sqrt(shape) * scale), 12)
        (0.2, 0.4)
        >>> _gamma_from_mode(0.0, 1.0)
        (np.float64(1.0), 1.0)
    """
    scale = 0.5 * (np.sqrt(mode**2 + 4.0 * sd**2) - mode)
    return mode / scale + 1.0, float(scale)


def _draw_factors(
    panel: npt.NDArray[np.float64],
    loadings: npt.NDArray[np.float64],
    h_factor: npt.NDArray[np.float64],
    h_idio: npt.NDArray[np.float64],
    *,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Draw the latent factors of a factor SV model, one Gaussian per period.

    The model is :math:`y_t = \Lambda f_t + u_t` with
    :math:`u_t \sim \mathcal{N}(0, D_t)` and
    :math:`f_t \sim \mathcal{N}(0, H_t)`, both covariances diagonal with
    entries :math:`e^{h_{it}}`. Given loadings and both sets of log
    variances the model is linear and Gaussian period by period:

    .. math::

       f_t \mid y_t \sim \mathcal{N}(m_t, V_t),
       \qquad
       V_t^{-1} = \Lambda^\top D_t^{-1} \Lambda + H_t^{-1},
       \qquad
       m_t = V_t\, \Lambda^\top D_t^{-1} y_t ,

    where :math:`D_t` and :math:`H_t` are the idiosyncratic and factor
    variances. The factors have no dynamics of their own, so the periods
    are independent given the variances and the :math:`T` small systems
    are solved in one batch.

    Args:
        panel: ``(T, k)`` demeaned observations.
        loadings: ``(k, r)`` loading matrix :math:`\Lambda`.
        h_factor: ``(T, r)`` factor log variances.
        h_idio: ``(T, k)`` idiosyncratic log variances.
        rng: Random generator.

    Returns:
        The ``(T, r)`` factor draw.

    Note:
        The precision is positive definite for any finite input because of
        the factor-variance term, so the Cholesky factorization fails only
        on a log variance that has overflowed, and then with NumPy's
        ``LinAlgError``.

    See Also:
        * :func:`_draw_loading_rows` -- the block that follows it in the
          sweep.
        * :func:`_draw_stationary_volatility_path` -- which draws both sets
          of log variances.
        * :class:`~cultivars.multivariate.large_dim.factor_volatility.FactorSV`
          -- the public model.

    References:
        Pitt, M. K., & Shephard, N. (1999). Time-varying covariances: A
        factor stochastic volatility approach. In *Bayesian Statistics 6*
        (pp. 547-570). Oxford University Press.

        Chib, S., Nardari, F., & Shephard, N. (2006). Analysis of high
        dimensional multivariate stochastic volatility models. *Journal of
        Econometrics*, 134(2), 341-371.

    Example:
        One period drawn many times, against its exact conditional mean:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> loadings = np.array([[1.0, 0.0], [0.5, 1.0], [0.3, -0.4]])
        >>> y = np.tile([1.0, -0.5, 2.0], (20000, 1))
        >>> h_factor, h_idio = np.zeros((20000, 2)), np.full((20000, 3), -1.0)
        >>> draws = _draw_factors(y, loadings, h_factor, h_idio, rng=rng)
        >>> weights = np.exp(1.0)
        >>> cov = np.linalg.inv(weights * loadings.T @ loadings + np.eye(2))
        >>> mean = cov @ loadings.T @ (weights * y[0])
        >>> draws.shape, bool(np.abs(draws.mean(axis=0) - mean).max() < 0.02)
        ((20000, 2), True)
        >>> bool(np.abs(np.cov(draws.T) - cov).max() < 0.02)
        True
    """
    nobs, r = h_factor.shape
    weights = np.exp(-h_idio)
    precision = np.einsum("kj,tk,kl->tjl", loadings, weights, loadings)
    precision[:, np.arange(r), np.arange(r)] += np.exp(-h_factor)
    rhs = np.einsum("kj,tk->tj", loadings, weights * panel)
    mean = np.linalg.solve(precision, rhs[:, :, None])[:, :, 0]
    chol = np.linalg.cholesky(precision)
    noise = np.linalg.solve(np.transpose(chol, (0, 2, 1)), rng.standard_normal((nobs, r, 1)))[
        :, :, 0
    ]
    return np.asarray(mean + noise, dtype=np.float64)


def _draw_loading_rows(
    panel: npt.NDArray[np.float64],
    factors: npt.NDArray[np.float64],
    loadings: npt.NDArray[np.float64],
    h_idio: npt.NDArray[np.float64],
    *,
    prior_precision: float,
    rng: np.random.Generator,
) -> None:
    r"""Draw the free loadings row by row, in place, under the triangular convention.

    A factor model is identified only up to rotation, and the convention
    here removes the freedom by making the leading block of the loading
    matrix unit lower triangular. Row :math:`i` loads on factors
    :math:`j < \min(i, r)` freely and, when :math:`i < r`, on factor
    :math:`i` with the loading fixed at one; rows :math:`i \ge r` load on
    every factor. Each row's free block :math:`\lambda_i` is a weighted
    Gaussian regression of the series on the factors with weights
    :math:`w_t = e^{-h_{it}}`, under an independent
    :math:`\mathcal{N}(0, 1/\kappa)` prior:

    .. math::

       \lambda_i \mid \cdot \sim \mathcal{N}(P^{-1} c,\ P^{-1}),
       \qquad
       P = \sum_t w_t f_t f_t^\top + \kappa I,
       \qquad
       c = \sum_t w_t f_t\, \tilde y_{it},

    with :math:`\tilde y_{it}` the series less the fixed unit loading's
    factor where there is one, and :math:`f_t` the factors the row is free
    on.

    Args:
        panel: ``(T, k)`` demeaned observations.
        factors: ``(T, r)`` current factors.
        loadings: ``(k, r)`` loading matrix, updated in place.
        h_idio: ``(T, k)`` idiosyncratic log variances.
        prior_precision: Prior precision :math:`\kappa` on each free
            loading.
        rng: Random generator.

    Returns:
        ``None``. The free entries of ``loadings`` are overwritten.

    Note:
        Only the free entries are written. The unit diagonal and the zeros
        above it are the caller's to set once and are never touched; the
        first row has no free entry and is skipped. The ordering of the
        series therefore matters: the first :math:`r` series name the
        factors.

    See Also:
        * :func:`_draw_factors` -- the block before it in the sweep.
        * :class:`~cultivars.multivariate.large_dim.factor_volatility.FactorSV`
          -- the public model.

    References:
        Chib, S., Nardari, F., & Shephard, N. (2006). Analysis of high
        dimensional multivariate stochastic volatility models. *Journal of
        Econometrics*, 134(2), 341-371.

    Example:
        Data generated from known loadings with little noise: one draw
        recovers the free entries and leaves the fixed ones alone.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> truth = np.array([[1.0, 0.0], [0.5, 1.0], [0.3, -0.4], [0.8, 0.2]])
        >>> factors = rng.standard_normal((400, 2))
        >>> panel = factors @ truth.T + 0.05 * rng.standard_normal((400, 4))
        >>> loadings = np.zeros((4, 2))
        >>> loadings[0, 0] = loadings[1, 1] = 1.0
        >>> h_idio = np.full((400, 4), np.log(0.05**2))
        >>> _draw_loading_rows(panel, factors, loadings, h_idio, prior_precision=1.0, rng=rng)
        >>> bool(np.abs(loadings - truth).max() < 0.02)
        True
        >>> loadings[0].tolist(), float(loadings[1, 1])
        ([1.0, 0.0], 1.0)
    """
    k, r = loadings.shape
    for i in range(k):
        n_free = min(i, r)
        if n_free == 0:
            continue
        weights = np.exp(-h_idio[:, i])
        target = panel[:, i] - (factors[:, i] if i < r else 0.0)
        design = factors[:, :n_free]
        precision = design.T @ (design * weights[:, None]) + prior_precision * np.eye(n_free)
        mean = np.linalg.solve(precision, design.T @ (weights * target))
        root = np.linalg.cholesky(np.linalg.inv(precision))
        loadings[i, :n_free] = mean + root @ rng.standard_normal(n_free)


def _scalar_ffbs(
    obs: npt.NDArray[np.float64],
    noise: npt.NDArray[np.float64],
    *,
    phi: float,
    drift: float,
    sigma2: float | npt.NDArray[np.float64],
    init_mean: float,
    init_var: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Forward-filter backward-sample one scalar Gaussian state path.

    The state follows

    .. math::

       h_{t+1} = c + \phi\, h_t + \eta_t,
       \quad \eta_t \sim \mathcal{N}(0, \sigma^2_t),
       \qquad
       h_1 \sim \mathcal{N}(m_0, P_0),

    with ``Var(eta_t) = sigma2`` (a scalar, or one value per period), and
    the observation is :math:`y_t = h_t + e_t` with known per-period
    variance :math:`r_t`. The forward pass is the Kalman filter,

    .. math::

       K_t = \frac{P_{t|t-1}}{P_{t|t-1} + r_t},
       \quad
       m_{t|t} = m_{t|t-1} + K_t (y_t - m_{t|t-1}),
       \quad
       P_{t|t} = (1 - K_t) P_{t|t-1},

    and the backward pass draws :math:`h_n` from the last filtered
    distribution and then each :math:`h_t` from its distribution given
    :math:`h_{t+1}` and the data to :math:`t`,

    .. math::

       h_t \mid h_{t+1}, y_{1:t} \sim \mathcal{N}\bigl(
       m_{t|t} + J_t (h_{t+1} - c - \phi m_{t|t}),\
       P_{t|t} - J_t \phi P_{t|t}\bigr),
       \qquad
       J_t = \frac{\phi P_{t|t}}{\phi^2 P_{t|t} + \sigma^2_t} .

    The result is one exact draw from the joint distribution of the path
    given all the data. This is the substrate's Kalman filter and
    simulation smoother specialized to one state and written out: the
    volatility samplers call it once per equation per sweep, where the
    general machinery's per-step overhead dominates the arithmetic.

    Args:
        obs: Observations with the mixture means removed, ``(n,)``.
        noise: Per-period observation variances :math:`r_t`, ``(n,)``.
        phi: State persistence :math:`\phi`.
        drift: State intercept :math:`c`.
        sigma2: State innovation variance, scalar or ``(n,)``; entry ``t``
            drives the step from ``t`` to ``t + 1``, so the last entry is
            not used.
        init_mean: Initial state mean :math:`m_0`.
        init_var: Initial state variance :math:`P_0`.
        rng: Random generator; ``n`` standard normals are drawn, last
            period first.

    Returns:
        One exact draw of the state path, ``(n,)``.

    Note:
        Every period is treated as observed; a missing observation is
        expressed by a very large ``noise`` entry. An observation variance
        of zero pins the state to the observation. An empty series raises
        ``IndexError``.

    See Also:
        * :func:`_draw_volatility_path` and
          :func:`_draw_stationary_volatility_path` -- the two volatility
          blocks built on it.
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- the general filter and simulation smoother.
        * :class:`~cultivars.univariate.stochastic_volatility.UCSV` -- whose
          trend is drawn with it as well.

    References:
        Carter, C. K., & Kohn, R. (1994). On Gibbs sampling for state space
        models. *Biometrika*, 81(3), 541-553.

        Frühwirth-Schnatter, S. (1994). Data augmentation and dynamic linear
        models. *Journal of Time Series Analysis*, 15(2), 183-202.

    Example:
        Four periods, drawn many times and compared with the mean and
        covariance of the path given the data, computed from the joint
        Gaussian directly:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> obs, noise = np.array([1.0, 2.0, 0.5, 1.5]), np.array([0.5, 1.0, 0.2, 2.0])
        >>> phi, drift, sigma2, m0, p0 = 0.8, 0.3, 0.5, 1.0, 2.0
        >>> prior_mean, prior_var = [m0], [p0]
        >>> for _ in range(3):
        ...     prior_mean.append(drift + phi * prior_mean[-1])
        ...     prior_var.append(phi**2 * prior_var[-1] + sigma2)
        >>> lag = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
        >>> first = np.minimum.outer(np.arange(4), np.arange(4))
        >>> prior_cov = np.array(prior_var)[first] * phi**lag
        >>> cov = np.linalg.inv(np.linalg.inv(prior_cov) + np.diag(1.0 / noise))
        >>> mean = cov @ (np.linalg.solve(prior_cov, prior_mean) + obs / noise)
        >>> kwargs = {"phi": phi, "drift": drift, "sigma2": sigma2, "init_mean": m0, "init_var": p0}
        >>> draws = np.array([_scalar_ffbs(obs, noise, rng=rng, **kwargs) for _ in range(20000)])
        >>> bool(np.abs(draws.mean(axis=0) - mean).max() < 0.02)
        True
        >>> bool(np.abs(np.cov(draws.T) - cov).max() < 0.02)
        True
    """
    n = obs.shape[0]
    state_var = np.broadcast_to(np.asarray(sigma2, dtype=np.float64), (n,))
    filtered_mean = np.empty(n)
    filtered_var = np.empty(n)
    mean, var = init_mean, init_var
    for t in range(n):
        gain = var / (var + noise[t])
        mean = mean + gain * (obs[t] - mean)
        var = var * (1.0 - gain)
        filtered_mean[t] = mean
        filtered_var[t] = var
        mean = drift + phi * mean
        var = phi**2 * var + state_var[t]
    path = np.empty(n)
    path[-1] = filtered_mean[-1] + np.sqrt(max(filtered_var[-1], 0.0)) * rng.standard_normal()
    for t in range(n - 2, -1, -1):
        predicted_var = phi**2 * filtered_var[t] + state_var[t]
        pull = filtered_var[t] * phi / max(predicted_var, 1e-300)
        cond_mean = filtered_mean[t] + pull * (path[t + 1] - drift - phi * filtered_mean[t])
        cond_var = filtered_var[t] - pull * phi * filtered_var[t]
        path[t] = cond_mean + np.sqrt(max(cond_var, 0.0)) * rng.standard_normal()
    return np.asarray(path, dtype=np.float64)


def _draw_volatility_path(
    residual: npt.NDArray[np.float64],
    log_variance: npt.NDArray[np.float64],
    vol_of_vol: float,
    *,
    prior_mean: float,
    prior_var: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Draw one equation's random-walk log-variance path, KSC-conditionally.

    The model for one orthogonalized residual is

    .. math::

       e_t = e^{h_t/2}\, \varepsilon_t,
       \qquad
       h_{t+1} = h_t + \eta_t,
       \quad \eta_t \sim \mathcal{N}(0, \sigma^2_\eta),
       \qquad
       h_1 \sim \mathcal{N}(m_0, P_0) .

    Given the current path, mixture indicators :math:`s_t` are drawn;
    conditional on them the observation
    :math:`y^*_t = \log(e_t^2 + c)` is linear-Gaussian in :math:`h_t`,

    .. math::

       y^*_t - m_{s_t} = h_t + v_{s_t}\, \xi_t,

    and the path is drawn exactly by the scalar forward-filter
    backward-sampler :func:`_scalar_ffbs`.

    Args:
        residual: ``(n,)`` orthogonalized residuals :math:`e_t` of the
            equation.
        log_variance: ``(n,)`` current path, used to draw the indicators.
        vol_of_vol: Current innovation variance :math:`\sigma^2_\eta` of
            the random walk.
        prior_mean: Prior mean :math:`m_0` of the initial log variance.
        prior_var: Prior variance :math:`P_0` of the initial log variance.
        rng: Random generator.

    Returns:
        A new ``(n,)`` log-variance path.

    Note:
        The indicators are drawn from the path that is about to be
        replaced, and the new path from the indicators: the order of Kim,
        Shephard and Chib, and the one Del Negro and Primiceri (2015) show
        the other blocks of a sweep have to be arranged around. The offset
        :math:`c` is :data:`~cultivars_engine._core._defaults._OFFSET`; it
        keeps the log finite at a residual of exactly zero and biases the
        log variance of very small residuals upward.

    See Also:
        * :func:`_draw_stationary_volatility_path` -- the mean-reverting
          counterpart.
        * :func:`_draw_mixture_indicators` and :func:`_scalar_ffbs` -- the
          two steps.
        * :func:`_draw_triangular_volatility_block` -- which calls it per
          equation.
        * :class:`~cultivars.univariate.stochastic_volatility.UCSV` -- which
          draws its two variance paths with it.

    References:
        Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
        Likelihood inference and comparison with ARCH models. *Review of
        Economic Studies*, 65(3), 361-393.

        Del Negro, M., & Primiceri, G. E. (2015). Time varying structural
        vector autoregressions and monetary policy: A corrigendum. *Review
        of Economic Studies*, 82(4), 1342-1345.

    Example:
        A residual whose log variance steps from :math:`-2` to :math:`1`;
        repeated draws, each starting from the last, find both levels:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = np.exp(0.5 * np.repeat([-2.0, 1.0], 200)) * rng.standard_normal(400)
        >>> h = np.zeros(400)
        >>> for _ in range(100):
        ...     h = _draw_volatility_path(e, h, 0.05, prior_mean=0.0, prior_var=4.0, rng=rng)
        >>> h.shape, bool(abs(h[:200].mean() + 2.0) < 0.5), bool(abs(h[200:].mean() - 1.0) < 0.5)
        ((400,), True, True)
    """
    star = np.log(residual**2 + _OFFSET)
    components = _draw_mixture_indicators(star, log_variance, rng)
    return _scalar_ffbs(
        star - _KSC_MEAN[components],
        _KSC_VAR[components],
        phi=1.0,
        drift=0.0,
        sigma2=float(vol_of_vol),
        init_mean=float(prior_mean),
        init_var=float(prior_var),
        rng=rng,
    )


def _draw_triangular_volatility_block(
    resid: npt.NDArray[np.float64],
    a_mat: npt.NDArray[np.float64],
    h_path: npt.NDArray[np.float64],
    vol_of_vol: npt.NDArray[np.float64],
    *,
    log_diag0: npt.NDArray[np.float64],
    k_vol: float,
    a_prior_prec: float,
    rng: np.random.Generator,
) -> None:
    r"""One Gibbs sweep of the Primiceri volatility block, in place.

    The reduced-form covariance is factored as

    .. math::

       A\, \Sigma_t A^\top = D_t,
       \qquad
       D_t = \operatorname{diag}(e^{h_{1t}}, \dots, e^{h_{kt}}),

    with :math:`A` unit lower triangular and constant, and each
    :math:`h_{it}` a random walk. Since :math:`A u_t = e_t` has independent
    components, row :math:`i` of :math:`A` is the coefficient vector of a
    regression of :math:`u_{it}` on :math:`-u_{1t}, \dots, -u_{i-1,t}` with
    error variance :math:`e^{h_{it}}`. The sweep draws the sub-diagonal
    rows of the unit-lower-triangular ``A`` by weighted least squares on
    the current log variances, orthogonalizes the residuals, then for each
    equation draws the random-walk log-variance path by
    :func:`_draw_volatility_path` and its innovation variance from

    .. math::

       \sigma^2_{\eta, i} \mid h_i \sim \mathcal{IG}\Bigl(
       2 + \frac{T - 1}{2},\
       2 k_W^2 + \tfrac12 \sum_{t} (h_{i,t+1} - h_{it})^2 \Bigr) .

    ``a_mat``, ``h_path`` and ``vol_of_vol`` are updated in place and
    nothing is returned, so the two callers -- the BVAR-SV and the
    TVP-VAR-SV engines -- cannot drift apart in what they keep.

    Args:
        resid: ``(T, k)`` reduced-form residuals at the current
            coefficients.
        a_mat: ``(k, k)`` unit-lower-triangular contemporaneous matrix
            :math:`A`; its sub-diagonal is overwritten.
        h_path: ``(T, k)`` current log-variance paths; overwritten.
        vol_of_vol: ``(k,)`` current innovation variances of the paths;
            overwritten.
        log_diag0: ``(k,)`` prior means of the initial log variances.
        k_vol: Primiceri's :math:`k_W`; the inverse-gamma prior on each
            innovation variance has shape 2 and rate :math:`2 k_W^2`, hence
            mean :math:`2 k_W^2`.
        a_prior_prec: Prior precision on each free element of :math:`A`,
            centered at zero.
        rng: Random generator.

    Returns:
        ``None``. The three arrays are updated in place.

    Note:
        The draw order is fixed: all rows of :math:`A`, then path and
        variance equation by equation. The prior variance of each initial
        log variance is fixed at 4. :math:`A` is constant here; the
        time-varying :math:`A_t` of Primiceri's full model is not drawn by
        this block. Because :math:`A` is triangular, the factorization
        depends on the ordering of the variables.

    See Also:
        * :func:`_draw_volatility_path` and :func:`_draw_inverse_gamma` --
          the two draws per equation.
        * :func:`_draw_structural_rows` -- the block for an unrestricted
          contemporaneous matrix.
        * :class:`~cultivars.multivariate.large_dim.volatility.BVARSV` and
          :class:`~cultivars.multivariate.nonlinear.time_varying.TVPVARSV`
          -- the public models.

    References:
        Primiceri, G. E. (2005). Time varying structural vector
        autoregressions and monetary policy. *Review of Economic Studies*,
        72(3), 821-852.

        Cogley, T., & Sargent, T. J. (2005). Drifts and volatilities:
        Monetary policies and outcomes in the post WWII US. *Review of
        Economic Dynamics*, 8(2), 262-302.

    Example:
        Residuals generated from a known triangular matrix and constant
        variances; the sweeps recover the matrix and keep its structure.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> truth = np.array([[1.0, 0.0], [0.5, 1.0]])
        >>> shocks = rng.standard_normal((300, 2)) * np.exp(0.5 * np.array([-1.0, 1.0]))
        >>> resid = np.linalg.solve(truth, shocks.T).T
        >>> a_mat, h_path, vol_of_vol = np.eye(2), np.zeros((300, 2)), np.full(2, 0.01)
        >>> kept = []
        >>> for sweep in range(150):
        ...     _draw_triangular_volatility_block(
        ...         resid, a_mat, h_path, vol_of_vol,
        ...         log_diag0=np.zeros(2), k_vol=0.1, a_prior_prec=0.1, rng=rng,
        ...     )
        ...     if sweep >= 50:
        ...         kept.append(a_mat[1, 0])
        >>> bool(abs(np.mean(kept) - 0.5) < 0.1)
        True
        >>> a_mat[0].tolist(), float(a_mat[1, 1])
        ([1.0, 0.0], 1.0)
        >>> bool(h_path[:, 0].mean() < h_path[:, 1].mean())
        True
    """
    nobs, k = resid.shape
    for i in range(1, k):
        weights = np.exp(-h_path[:, i])
        x_reg = -resid[:, :i]
        row_precision = x_reg.T @ (x_reg * weights[:, None]) + a_prior_prec * np.eye(i)
        row_mean = np.linalg.solve(row_precision, x_reg.T @ (resid[:, i] * weights))
        root = np.linalg.cholesky(np.linalg.inv(row_precision))
        a_mat[i, :i] = row_mean + root @ rng.standard_normal(i)
    ortho = resid @ a_mat.T
    for i in range(k):
        h_path[:, i] = _draw_volatility_path(
            ortho[:, i],
            h_path[:, i],
            float(vol_of_vol[i]),
            prior_mean=float(log_diag0[i]),
            prior_var=4.0,
            rng=rng,
        )
        steps = np.diff(h_path[:, i])
        vol_of_vol[i] = _draw_inverse_gamma(
            2.0 + 0.5 * (nobs - 1.0),
            2.0 * k_vol**2 + 0.5 * float(steps @ steps),
            rng,
        )


def _draw_stationary_volatility_path(
    residual: npt.NDArray[np.float64],
    log_variance: npt.NDArray[np.float64],
    *,
    mu: float,
    phi: float,
    sigma2: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Draw a mean-reverting log-variance path, KSC-conditionally.

    The stationary counterpart of :func:`_draw_volatility_path`: the log
    variance follows

    .. math::

       h_{t+1} = \mu + \phi\,(h_t - \mu) + \sigma\, \eta_t,
       \qquad
       h_1 \sim \mathcal{N}\Bigl(\mu,\ \frac{\sigma^2}{1 - \phi^2}\Bigr),

    and starts from its stationary distribution. Given the current path,
    mixture indicators are drawn; conditional on them the observation
    :math:`\log(e_t^2 + c)` is linear-Gaussian in :math:`h_t` and the path
    is drawn exactly by the scalar forward-filter backward-sampler
    :func:`_scalar_ffbs`, initialized at the stationary law.

    Args:
        residual: ``(n,)`` demeaned observations :math:`e_t`.
        log_variance: ``(n,)`` current path, used to draw the indicators.
        mu: Unconditional mean :math:`\mu` of the log variance.
        phi: Persistence :math:`\phi`, strictly inside :math:`(-1, 1)`.
        sigma2: Innovation variance :math:`\sigma^2` of the log variance.
        rng: Random generator.

    Returns:
        A new ``(n,)`` log-variance path.

    Note:
        The persistence is not checked. At or beyond the unit circle the
        initial variance is computed with :math:`1 - \phi^2` floored at
        ``1e-8``, so the draw goes ahead from a very diffuse start in place
        of an error; the parameter blocks never propose such a value.

    See Also:
        * :func:`_draw_volatility_path` -- the random-walk counterpart.
        * :func:`_draw_volatility_parameters` and
          :func:`_interweave_volatility_parameters` -- the blocks for
          :math:`(\mu, \phi, \sigma^2)` given the path.
        * :class:`~cultivars.univariate.stochastic_volatility.SV`,
          :class:`~cultivars.multivariate.large_dim.factor_volatility.FactorSV`
          and
          :class:`~cultivars.multivariate.structural.stochastic_volatility.StochasticVolatilitySVAR`
          -- the public models.

    References:
        Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
        Likelihood inference and comparison with ARCH models. *Review of
        Economic Studies*, 65(3), 361-393.

    Example:
        A residual whose log variance steps from :math:`-2` to :math:`1`.
        Repeated draws follow the step even though the process is pulled
        toward :math:`\mu = -0.5` throughout:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = np.exp(0.5 * np.repeat([-2.0, 1.0], 200)) * rng.standard_normal(400)
        >>> h = np.zeros(400)
        >>> for _ in range(100):
        ...     h = _draw_stationary_volatility_path(e, h, mu=-0.5, phi=0.95, sigma2=0.1, rng=rng)
        >>> h.shape, bool(h[:200].mean() < -1.0), bool(h[200:].mean() > 0.0)
        ((400,), True, True)
    """
    star = np.log(residual**2 + _OFFSET)
    components = _draw_mixture_indicators(star, log_variance, rng)
    return _scalar_ffbs(
        star - _KSC_MEAN[components],
        _KSC_VAR[components],
        phi=float(phi),
        drift=float(mu * (1.0 - phi)),
        sigma2=float(sigma2),
        init_mean=float(mu),
        init_var=float(sigma2 / max(1.0 - phi**2, 1e-8)),
        rng=rng,
    )


def _draw_persistence(
    centered: npt.NDArray[np.float64],
    *,
    phi: float,
    sigma2: float,
    prior_phi: tuple[float, float],
    rng: np.random.Generator,
) -> float:
    r"""Metropolis-Hastings step for the AR(1) persistence of a centered path.

    For a centered path :math:`c_t = h_t - \mu` with
    :math:`c_{t+1} = \phi c_t + \sigma \eta_t` and a stationary start, the
    conditional of :math:`\phi` is

    .. math::

       p(\phi \mid c) \propto
       \underbrace{\exp\!\Bigl(-\frac{\sum_t (c_{t+1} - \phi c_t)^2}
       {2\sigma^2}\Bigr)}_{\text{regression}}\;
       \underbrace{\sqrt{1 - \phi^2}\,
       \exp\!\Bigl(-\frac{(1 - \phi^2)\, c_1^2}{2\sigma^2}\Bigr)}_{
       \text{stationary start}}\;
       \underbrace{\Bigl(\frac{1 + \phi}{2}\Bigr)^{a - 1}
       \Bigl(\frac{1 - \phi}{2}\Bigr)^{b - 1}}_{\text{prior}} .

    The proposal is the Gaussian conditional of the regression of
    ``centered[1:]`` on ``centered[:-1]``,
    :math:`\mathcal{N}(\hat\phi,\ \sigma^2 / \sum_t c_t^2)`, which is the
    first factor exactly; the acceptance ratio therefore carries only the
    stationary-initialization term and the Beta prior on
    :math:`(\phi + 1)/2`, exactly as in Kim, Shephard, and Chib (1998,
    section 3.3). Serves both the centered path (innovation variance
    ``sigma2``) and the non-centered one (unit variance).

    Args:
        centered: ``(n,)`` path with its level removed.
        phi: Current persistence.
        sigma2: Innovation variance :math:`\sigma^2` of the path.
        prior_phi: ``(a, b)`` of the Beta prior on :math:`(\phi + 1)/2`.
        rng: Random generator.

    Returns:
        The persistence after the step: the proposal if it is accepted,
        the current value otherwise.

    Note:
        A proposal outside :math:`(-1, 1)` is rejected without drawing the
        acceptance uniform, so the number of generator calls is one or two.
        A path with no variation returns the current value with no draw at
        all. The current value is trusted to be inside :math:`(-1, 1)`;
        at :math:`\pm 1` its log target is :math:`-\infty` and any
        admissible proposal is accepted.

    See Also:
        * :func:`_draw_volatility_parameters` -- which calls it on the
          centered path.
        * :func:`_interweave_volatility_parameters` -- which calls it on
          the non-centered one.
        * :data:`~cultivars_engine._core._defaults._KSC_PHI_PRIOR` -- the
          default prior.

    References:
        Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
        Likelihood inference and comparison with ARCH models. *Review of
        Economic Studies*, 65(3), 361-393.

    Example:
        A simulated path with persistence 0.9; the chain settles near it,
        and nearly every proposal is accepted because the proposal is most
        of the target:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> path = np.zeros(500)
        >>> for t in range(1, 500):
        ...     path[t] = 0.9 * path[t - 1] + 0.3 * rng.standard_normal()
        >>> phi, chain = 0.0, []
        >>> for _ in range(1000):
        ...     phi = _draw_persistence(path, phi=phi, sigma2=0.09, prior_phi=(20.0, 1.5), rng=rng)
        ...     chain.append(phi)
        >>> bool(abs(np.mean(chain[100:]) - 0.9) < 0.05)
        True
        >>> bool(np.mean(np.diff(chain) != 0.0) > 0.9)
        True
        >>> _draw_persistence(np.zeros(5), phi=0.3, sigma2=1.0, prior_phi=(20.0, 1.5), rng=rng)
        0.3
    """
    sxx = float(centered[:-1] @ centered[:-1])
    sxy = float(centered[1:] @ centered[:-1])
    if not sxx > 0.0:
        return phi
    phi_hat = sxy / sxx
    phi_prop = float(phi_hat + rng.standard_normal() * np.sqrt(sigma2 / sxx))
    if not abs(phi_prop) < 1.0:
        return phi
    a, b = prior_phi

    def log_target_extra(value: float) -> float:
        """Log of the stationary-start and prior factors of the target at ``value``."""
        return (
            0.5 * np.log(1.0 - value**2)
            - 0.5 * (1.0 - value**2) * centered[0] ** 2 / sigma2
            + (a - 1.0) * np.log(0.5 * (1.0 + value))
            + (b - 1.0) * np.log(0.5 * (1.0 - value))
        )

    log_ratio = log_target_extra(phi_prop) - log_target_extra(phi)
    if np.log(rng.random()) < log_ratio:
        return phi_prop
    return phi


def _draw_volatility_parameters(
    log_variance: npt.NDArray[np.float64],
    *,
    mu: float,
    phi: float,
    sigma2: float,
    prior_mu: tuple[float, float],
    prior_phi: tuple[float, float],
    prior_sigma2: tuple[float, float],
    rng: np.random.Generator,
    draw_mean: bool = True,
) -> tuple[float, float, float]:
    r"""One sweep of the Kim-Shephard-Chib parameter blocks given a path.

    For :math:`h_{t+1} = \mu + \phi (h_t - \mu) + \sigma \eta_t` with a
    stationary start, the three parameters are drawn in turn given the
    path :math:`h_1, \dots, h_n`. ``mu`` is drawn from its Gaussian
    conditional,

    .. math::

       \mu \mid \cdot \sim \mathcal{N}\bigl(q / P,\ 1 / P\bigr),
       \qquad
       P = \frac{1}{v_0}
       + \frac{(1 - \phi^2) + (n - 1)(1 - \phi)^2}{\sigma^2},

    .. math::

       q = \frac{m_0}{v_0}
       + \frac{(1 - \phi^2)\, h_1
       + (1 - \phi) \sum_{t} (h_{t+1} - \phi h_t)}{\sigma^2} ;

    ``phi`` by a Metropolis-Hastings step whose proposal is the Gaussian
    conditional of the AR(1) regression and whose acceptance ratio carries
    the stationary-initialization term :math:`\sqrt{1 - \phi^2}` and the
    Beta prior on :math:`(\phi + 1)/2`, exactly as in Kim, Shephard, and
    Chib (1998, section 3.3); and ``sigma2`` from its inverse-gamma
    conditional,

    .. math::

       \sigma^2 \mid \cdot \sim \mathcal{IG}\Bigl(a_0 + \frac{n}{2},\
       b_0 + \tfrac12 \Bigl[(1 - \phi^2)(h_1 - \mu)^2
       + \sum_t \bigl(h_{t+1} - \mu - \phi (h_t - \mu)\bigr)^2\Bigr]\Bigr) .

    Args:
        log_variance: ``(n,)`` current path :math:`h`.
        mu: Current mean.
        phi: Current persistence.
        sigma2: Current innovation variance.
        prior_mu: ``(mean, variance)`` :math:`(m_0, v_0)` of the Gaussian
            prior on ``mu``.
        prior_phi: ``(a, b)`` of the Beta prior on :math:`(\phi + 1)/2`.
        prior_sigma2: ``(shape, rate)`` :math:`(a_0, b_0)` of the
            inverse-gamma prior.
        rng: Random generator.
        draw_mean: Whether to draw ``mu``; ``False`` holds it at the value
            passed in, which is how a model that carries the scale
            elsewhere (a structural impact matrix, say) pins the
            log-variance level.

    Returns:
        ``(mu, phi, sigma2)`` after one sweep.

    Note:
        These are the draws of the centered parameterization, in which the
        path is data for the parameters. When :math:`\sigma` is small the
        path determines :math:`\mu` and :math:`\sigma` almost exactly and
        the chain moves slowly, which is why every caller follows this
        sweep with :func:`_interweave_volatility_parameters`.

    See Also:
        * :func:`_draw_persistence` -- the step for ``phi``.
        * :func:`_draw_inverse_gamma` -- the draw for ``sigma2``.
        * :func:`_interweave_volatility_parameters` -- the non-centered
          half of the sweep.
        * :func:`_draw_stationary_volatility_path` -- the path block.
        * :data:`~cultivars_engine._core._defaults._KSC_MU_PRIOR`,
          :data:`~cultivars_engine._core._defaults._KSC_PHI_PRIOR` and
          :data:`~cultivars_engine._core._defaults._KSC_SIGMA2_PRIOR` --
          the default priors.

    References:
        Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
        Likelihood inference and comparison with ARCH models. *Review of
        Economic Studies*, 65(3), 361-393.

    Example:
        A known path, mean :math:`-1`, persistence 0.9, innovation variance
        0.09; the chain of parameter draws given it centers on the three:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> path = np.zeros(800)
        >>> for t in range(1, 800):
        ...     path[t] = 0.9 * path[t - 1] + 0.3 * rng.standard_normal()
        >>> h = path - 1.0
        >>> priors = {"prior_mu": (0.0, 10.0), "prior_phi": (20.0, 1.5)}
        >>> priors["prior_sigma2"] = (2.5, 0.025)
        >>> state, chain = (0.0, 0.5, 0.5), []
        >>> for _ in range(600):
        ...     state = _draw_volatility_parameters(
        ...         h, mu=state[0], phi=state[1], sigma2=state[2], rng=rng, **priors
        ...     )
        ...     chain.append(state)
        >>> mu, phi, sigma2 = np.mean(chain[100:], axis=0)
        >>> bool(abs(mu + 1.0) < 0.3), bool(abs(phi - 0.9) < 0.05), bool(abs(sigma2 - 0.09) < 0.02)
        (True, True, True)

        With ``draw_mean=False`` the level comes back untouched:

        >>> held = _draw_volatility_parameters(
        ...     h, mu=7.0, phi=0.9, sigma2=0.09, rng=rng, draw_mean=False, **priors
        ... )
        >>> held[0]
        7.0
    """
    h = log_variance
    n = h.shape[0]
    # -- mu | h, phi, sigma2 : Gaussian -------------------------------------
    if draw_mean:
        m0, v0 = prior_mu
        precision = 1.0 / v0 + ((1.0 - phi**2) + (n - 1) * (1.0 - phi) ** 2) / sigma2
        moment = (
            m0 / v0
            + ((1.0 - phi**2) * h[0] + (1.0 - phi) * float(np.sum(h[1:] - phi * h[:-1]))) / sigma2
        )
        mu = float(moment / precision + rng.standard_normal() / np.sqrt(precision))
    # -- phi | h, mu, sigma2 : MH with the regression conditional -----------
    centered = h - mu
    phi = _draw_persistence(centered, phi=phi, sigma2=sigma2, prior_phi=prior_phi, rng=rng)
    # -- sigma2 | h, mu, phi : inverse-gamma -------------------------------
    shape0, rate0 = prior_sigma2
    residual_ss = (1.0 - phi**2) * centered[0] ** 2 + float(
        np.sum((centered[1:] - phi * centered[:-1]) ** 2)
    )
    sigma2 = _draw_inverse_gamma(shape0 + 0.5 * n, rate0 + 0.5 * residual_ss, rng)
    return mu, phi, sigma2


def _interweave_volatility_parameters(
    residual: npt.NDArray[np.float64],
    log_variance: npt.NDArray[np.float64],
    *,
    mu: float,
    phi: float,
    sigma2: float,
    prior_mu: tuple[float, float],
    prior_phi: tuple[float, float],
    prior_sigma2: tuple[float, float],
    rng: np.random.Generator,
    draw_mean: bool = True,
) -> tuple[npt.NDArray[np.float64], float, float, float]:
    r"""The non-centered half of an ancillarity-sufficiency interweaving sweep.

    The centered parameterization
    :math:`h_t = \mu + \phi (h_{t-1} - \mu) + \sigma \eta_t` mixes badly
    when :math:`\sigma` is small: the path pins :math:`\mu` and
    :math:`\sigma` almost exactly, so their conditional draws barely move,
    and the inefficiency factor of ``sigma2`` runs into the hundreds or
    thousands. Kastner and Frühwirth-Schnatter (2014) showed that
    alternating with the non-centered path

    .. math::

       \tilde h_t = \frac{h_t - \mu}{\sigma},
       \qquad
       \tilde h_{t+1} = \phi\, \tilde h_t + \eta_t ,

    -- in which :math:`\mu` and :math:`\sigma` are regression coefficients
    of the observation equation and the path carries neither -- and
    transforming back, removes the problem in both regimes at the cost of
    one extra parameter draw per sweep.

    Called after :func:`_draw_volatility_parameters`, this step maps the
    path to its non-centered form, redraws ``phi`` from the unit-variance
    AR(1) regression, redraws the mixture indicators given the current
    path, proposes :math:`(\mu, \sigma)` from the weighted regression

    .. math::

       \log(e_t^2 + c) - m_{s_t} = \mu + \sigma\, \tilde h_t
       + v_{s_t}\, \xi_t

    (with the Gaussian prior on :math:`\mu` folded in and a flat prior on
    :math:`\sigma`), and accepts it by Metropolis-Hastings against the
    inverse-gamma prior on :math:`\sigma^2` with its Jacobian,

    .. math::

       \log p(\sigma) = -(2 a_0 + 1) \log|\sigma| - \frac{b_0}{\sigma^2}
       + \text{const} .

    The path is then rebuilt as :math:`\mu + \sigma \tilde h`;
    :math:`\sigma` may leave the step negative, which is the same path
    with the sign of :math:`\tilde h` flipped and is immaterial to the
    centered representation that follows.

    Args:
        residual: ``(n,)`` demeaned observations :math:`e_t`, already
            divided by any scale-mixture variables.
        log_variance: ``(n,)`` current centered path :math:`h`.
        mu: Current mean of the log variance.
        phi: Current persistence.
        sigma2: Current innovation variance.
        prior_mu: ``(mean, variance)`` of the Gaussian prior on ``mu``.
        prior_phi: ``(a, b)`` of the Beta prior on :math:`(\phi + 1)/2`.
        prior_sigma2: ``(shape, rate)`` :math:`(a_0, b_0)` of the
            inverse-gamma prior.
        rng: Random generator.
        draw_mean: Whether ``mu`` is a free parameter; ``False`` regresses
            on :math:`\sigma` alone with the level held at ``mu``.

    Returns:
        ``(log_variance, mu, phi, sigma2)`` after the non-centered move.
        The standardized path :math:`(h - \mu)/\sigma` is the same before
        and after, up to sign; only its location and scale change.

    Raises:
        NumericalError: If ``sigma2`` is not positive, if the regression
            loses positive definiteness, or if the path carries no
            variation to scale by.

    Note:
        The returned path is a new array even when the proposal is
        rejected. The returned ``sigma2`` is :math:`\sigma^2` and always
        non-negative, so the sign of :math:`\sigma` does not survive the
        call.

    See Also:
        * :func:`_draw_volatility_parameters` -- the centered half, called
          first.
        * :func:`_draw_persistence` and :func:`_draw_mixture_indicators` --
          two of its steps.
        * :class:`~cultivars.univariate.stochastic_volatility.SV` -- the
          public model whose Gibbs sampler interweaves.

    References:
        Kastner, G., & Frühwirth-Schnatter, S. (2014). Ancillarity-sufficiency
        interweaving strategy (ASIS) for boosting MCMC estimation of
        stochastic volatility models. *Computational Statistics & Data
        Analysis*, 76, 408-423.

        Yu, Y., & Meng, X.-L. (2011). To center or not to center: That is
        not the question -- an ancillarity-sufficiency interweaving strategy
        (ASIS) for boosting MCMC efficiency. *Journal of Computational and
        Graphical Statistics*, 20(3), 531-570.

    Example:
        The move changes the level and the scale of the path and leaves its
        standardized shape alone:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> h = -1.0 + 0.5 * np.sin(np.arange(300) / 20.0)
        >>> y = np.exp(h / 2.0) * rng.standard_normal(300)
        >>> priors = {"prior_mu": (0.0, 10.0), "prior_phi": (20.0, 1.5)}
        >>> priors["prior_sigma2"] = (2.5, 0.025)
        >>> new_h, mu, phi, sigma2 = _interweave_volatility_parameters(
        ...     y, h, mu=-1.0, phi=0.9, sigma2=0.04, rng=rng, **priors
        ... )
        >>> before = (h + 1.0) / 0.2
        >>> after = (new_h - mu) / np.sqrt(sigma2)
        >>> bool(np.allclose(after, before) or np.allclose(after, -before))
        True
        >>> _interweave_volatility_parameters(
        ...     y, h, mu=-1.0, phi=0.9, sigma2=0.0, rng=rng, **priors
        ... )  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: The log-variance innovation variance ...
    """
    sigma = float(np.sqrt(sigma2))
    if not sigma > 0.0:
        raise NumericalError("The log-variance innovation variance collapsed to zero.")
    tilde = (log_variance - mu) / sigma
    phi = _draw_persistence(tilde, phi=phi, sigma2=1.0, prior_phi=prior_phi, rng=rng)
    star = np.log(residual**2 + _OFFSET)
    components = _draw_mixture_indicators(star, log_variance, rng)
    target = star - _KSC_MEAN[components]
    weight = 1.0 / _KSC_VAR[components]
    shape0, rate0 = prior_sigma2

    def log_prior_sigma(value: float) -> float:
        """Log prior density of ``sigma`` implied by the inverse-gamma prior on its square."""
        # Inverse-gamma on sigma**2 with the Jacobian of the map sigma -> sigma**2.
        return -(2.0 * shape0 + 1.0) * np.log(abs(value)) - rate0 / value**2

    if draw_mean:
        m0, v0 = prior_mu
        design = np.column_stack([np.ones_like(tilde), tilde])
        precision = (design * weight[:, None]).T @ design
        precision[0, 0] += 1.0 / v0
        moment = design.T @ (weight * target)
        moment[0] += m0 / v0
        try:
            chol = np.linalg.cholesky(precision)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "The non-centered regression lost positive definiteness."
            ) from error
        center = np.linalg.solve(precision, moment)
        proposal = center + np.linalg.solve(chol.T, rng.standard_normal(2))
        mu_prop, sigma_prop = float(proposal[0]), float(proposal[1])
    else:
        precision_scalar = float(weight @ (tilde**2))
        if not precision_scalar > 0.0:
            raise NumericalError("The non-centered path carries no variation to scale by.")
        center_scalar = float(weight @ (tilde * (target - mu))) / precision_scalar
        mu_prop = mu
        sigma_prop = float(center_scalar + rng.standard_normal() / np.sqrt(precision_scalar))
    if sigma_prop != 0.0:
        log_ratio = log_prior_sigma(sigma_prop) - log_prior_sigma(sigma)
        if np.log(rng.random()) < log_ratio:
            mu, sigma = mu_prop, sigma_prop
    return mu + sigma * tilde, mu, phi, sigma * sigma


def _draw_scale_mixture(
    residual: npt.NDArray[np.float64],
    log_variance: npt.NDArray[np.float64],
    *,
    nu: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Draw the Student-t scale-mixture variables, one per observation.

    A Student-t error with :math:`\nu` degrees of freedom is a normal with
    a random variance: with :math:`\varepsilon_t = \sqrt{\lambda_t}\, z_t`
    and :math:`\lambda_t \sim \mathcal{IG}(\nu/2, \nu/2)` a priori, the
    conditional given the standardized residual
    :math:`e_t e^{-h_t/2}` is again inverse-gamma,

    .. math::

       \lambda_t \mid \cdot \sim \mathcal{IG}\Bigl(\frac{\nu + 1}{2},\
       \frac{\nu + e_t^2 e^{-h_t}}{2}\Bigr),

    with shape :math:`(\nu + 1)/2` and scale
    :math:`(\nu + e_t^2 e^{-h_t})/2`. An observation that is large for
    its variance gets a large :math:`\lambda_t`, which is how the model
    discounts an outlier without moving the volatility path. Dividing the
    residual by :math:`\sqrt{\lambda_t}` then returns the observation to
    the Gaussian form the KSC mixture step expects.

    Args:
        residual: ``(n,)`` demeaned observations :math:`e_t`.
        log_variance: ``(n,)`` current log-variance path.
        nu: Current degrees of freedom :math:`\nu`, positive.
        rng: Random generator.

    Returns:
        The ``(n,)`` mixture variables :math:`\lambda_t`.

    Note:
        ``nu`` is not checked; at or below :math:`-1` the gamma shape is
        not positive and the result is not finite.

    See Also:
        * :func:`_draw_degrees_of_freedom` -- the block for :math:`\nu`
          given these variables.
        * :func:`_draw_stationary_volatility_path` -- which is then given
          the rescaled residual.
        * :class:`~cultivars.univariate.stochastic_volatility.SV` -- whose
          heavy-tailed variant uses the pair.

    References:
        Geweke, J. (1993). Bayesian treatment of the independent Student-t
        linear model. *Journal of Applied Econometrics*, 8(S1), S19-S40.

    Example:
        All observations two standard deviations out, so the draws share
        one conditional, with mean :math:`(\nu + z^2)/(\nu - 1)`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e, h = np.full(50000, 4.0), np.full(50000, np.log(4.0))
        >>> lam = _draw_scale_mixture(e, h, nu=5.0, rng=rng)
        >>> lam.shape, bool(lam.min() > 0.0), bool(abs(lam.mean() - (5.0 + 4.0) / 4.0) < 0.03)
        ((50000,), True, True)
    """
    standardized_sq = residual**2 * np.exp(-log_variance)
    shape = 0.5 * (nu + 1.0)
    scale = 0.5 * (nu + standardized_sq)
    return np.asarray(scale / rng.gamma(shape, 1.0, size=residual.shape[0]), dtype=np.float64)


def _draw_degrees_of_freedom(
    mixture: npt.NDArray[np.float64],
    nu: float,
    *,
    prior_rate: float,
    step: float,
    rng: np.random.Generator,
) -> tuple[float, bool]:
    r"""One random-walk Metropolis step on the degrees of freedom.

    The conditional of :math:`\nu` given the mixture variables is the
    product of :math:`\mathcal{IG}(\nu/2, \nu/2)` densities times the
    prior :math:`\nu - 2 \sim \operatorname{Exponential}(r)`,

    .. math::

       \log p(\nu \mid \lambda) = n \Bigl[\frac{\nu}{2} \log\frac{\nu}{2}
       - \log\Gamma\Bigl(\frac{\nu}{2}\Bigr)\Bigr]
       - \Bigl(\frac{\nu}{2} + 1\Bigr) \sum_t \log \lambda_t
       - \frac{\nu}{2} \sum_t \frac{1}{\lambda_t}
       - r\,(\nu - 2) + \text{const} ;

    the walk is on :math:`\log(\nu - 2)` so the support is respected, with
    the log-Jacobian :math:`\log(\nu - 2)` folded in. The support starts
    at two because the variance of the error has to exist. This is the
    same prior the particle chain places on the coordinate, so the two
    samplers target one posterior.

    Args:
        mixture: The ``(n,)`` mixture variables :math:`\lambda_t`.
        nu: Current degrees of freedom, above two.
        prior_rate: Rate :math:`r` of the exponential prior on
            :math:`\nu - 2`.
        step: Standard deviation of the proposal on :math:`\log(\nu - 2)`.
        rng: Random generator.

    Returns:
        The new degrees of freedom and whether the proposal was accepted.

    Note:
        The mixture variables enter only through two sums, so the step
        costs the same at any sample size once they are formed. A current
        value at or below two is not refused: its log target is not
        finite, every proposal is rejected, and the chain stays where it
        is with a NumPy warning. The step size is fixed by the caller and
        not adapted here.

    See Also:
        * :func:`_draw_scale_mixture` -- the block that supplies
          ``mixture``.
        * :data:`~cultivars_engine._core._defaults._NU_PRIOR_RATE` -- the
          default prior rate.
        * :class:`~cultivars.univariate.stochastic_volatility.SV` -- the
          public model.

    References:
        Geweke, J. (1993). Bayesian treatment of the independent Student-t
        linear model. *Journal of Applied Econometrics*, 8(S1), S19-S40.

    Example:
        Mixture variables drawn at eight degrees of freedom; the chain
        settles near eight:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> lam = 4.0 / rng.gamma(4.0, 1.0, size=3000)
        >>> nu, chain, accepted = 20.0, [], 0
        >>> for _ in range(1500):
        ...     nu, moved = _draw_degrees_of_freedom(lam, nu, prior_rate=0.1, step=0.3, rng=rng)
        ...     chain.append(nu)
        ...     accepted += moved
        >>> bool(abs(np.mean(chain[300:]) - 8.0) < 1.0), bool(min(chain) > 2.0)
        (True, True)
        >>> bool(0.05 < accepted / 1500 < 0.6)
        True
    """
    n = mixture.shape[0]
    sum_log = float(np.sum(np.log(mixture)))
    sum_inv = float(np.sum(1.0 / mixture))

    def log_target(value: float) -> float:
        """Log conditional density of the degrees of freedom, on the proposal's scale."""
        half = 0.5 * value
        return (
            n * (half * np.log(half) - gammaln(np.float64(half)))
            - (half + 1.0) * sum_log
            - half * sum_inv
            - prior_rate * (value - 2.0)
            + np.log(value - 2.0)
        )

    current_z = np.log(nu - 2.0)
    proposal_z = current_z + step * rng.standard_normal()
    proposal = 2.0 + float(np.exp(proposal_z))
    log_ratio = log_target(proposal) - log_target(nu)
    if np.log(rng.uniform()) < log_ratio:
        return proposal, True
    return nu, False


def _draw_structural_rows(
    resid: npt.NDArray[np.float64],
    a_mat: npt.NDArray[np.float64],
    log_variance: npt.NDArray[np.float64],
    *,
    prior_precision: float,
    rng: np.random.Generator,
) -> None:
    r"""One Gibbs sweep over the rows of a structural matrix, Waggoner-Zha (2003).

    The model is :math:`A u_t = \varepsilon_t` with
    :math:`\varepsilon_{it} \sim \mathcal{N}(0, e^{h_{it}})`, so the
    likelihood in :math:`A` is

    .. math::

       p(u \mid A) \propto |\det A|^{T}
       \prod_{i=1}^{k} \exp\!\bigl(-\tfrac12\, a_i^\top S_i\, a_i\bigr),
       \qquad
       S_i = \sum_t e^{-h_{it}}\, u_t u_t^\top + \kappa I,

    with :math:`a_i` row :math:`i` and the prior precision :math:`\kappa`
    folded into :math:`S_i`. The determinant is linear in any one row
    given the others, :math:`\det A = a_i^\top c_i` with :math:`c_i` the
    cofactor vector, and Waggoner and Zha's construction turns that into
    an exact draw: rotate row :math:`i` into coordinates where the kernel
    is spherical, split off the one direction the determinant lives on,
    draw that coordinate from

    .. math::

       p(\beta) \propto |\beta|^{T} e^{-\beta^2/2}

    (a signed square root of a gamma variate) and the rest as standard
    normals. The draw is exact, so the sweep is Gibbs rather than
    Metropolis, and the sign of the determinant coordinate is drawn at
    random: the posterior is symmetric under column sign flips, and the
    caller normalizes signs after the fact.

    Args:
        resid: ``(T, k)`` reduced-form innovations :math:`u_t`.
        a_mat: ``(k, k)`` current structural matrix :math:`A = B^{-1}`;
            updated in place, row by row.
        log_variance: ``(T, k)`` current log variances of the structural
            shocks.
        prior_precision: Precision :math:`\kappa` of the
            :math:`\mathcal{N}(0, 1/\kappa)` prior on each element of
            :math:`A`.
        rng: Random generator.

    Returns:
        ``None``. ``a_mat`` is overwritten.

    Raises:
        NumericalError: If the current :math:`A` is singular, so the
            cofactor direction is undefined.

    Note:
        No row is restricted: identification comes entirely from the
        variation in the log variances, which must differ across shocks
        for the rows to be told apart. With constant, equal variances the
        sweep still runs and :math:`A` is identified only up to rotation.
        Non-finite residuals or log variances raise from the linear algebra
        (SciPy's ``ValueError`` or NumPy's ``LinAlgError``), not as a
        package exception. The determinant and inverse are recomputed for
        each row, which is cubic in :math:`k` per row.

    See Also:
        * :func:`_draw_triangular_volatility_block` -- the block for a
          triangular contemporaneous matrix.
        * :func:`_draw_stationary_volatility_path` -- which draws the log
          variances this block conditions on.
        * :class:`~cultivars.multivariate.structural.stochastic_volatility.StochasticVolatilitySVAR`
          -- the public model.

    References:
        Waggoner, D. F., & Zha, T. (2003). A Gibbs sampler for structural
        vector autoregressions. *Journal of Economic Dynamics and Control*,
        28(2), 349-366.

        Bertsche, D., & Braun, R. (2022). Identification of structural
        vector autoregressions by stochastic volatility. *Journal of
        Business & Economic Statistics*, 40(1), 328-341.

        Lewis, D. J. (2021). Identifying shocks via time-varying volatility.
        *Review of Economic Studies*, 88(6), 3086-3124.

    Example:
        Two shocks whose variances move in opposite directions half way
        through the sample, which identifies the impact matrix. After sign
        normalization the draws center on it:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> impact = np.array([[1.0, 0.5], [-0.4, 1.0]])
        >>> h = np.column_stack([np.repeat([0.0, 2.0], 300), np.repeat([1.0, 0.0], 300)])
        >>> resid = (rng.standard_normal((600, 2)) * np.exp(h / 2.0)) @ impact.T
        >>> a_mat, kept = np.eye(2), []
        >>> for sweep in range(300):
        ...     _draw_structural_rows(resid, a_mat, h, prior_precision=1e-4, rng=rng)
        ...     if sweep >= 50:
        ...         b = np.linalg.inv(a_mat)
        ...         kept.append(b * np.sign(np.diag(b)))
        >>> bool(np.abs(np.mean(kept, axis=0) - impact).max() < 0.1)
        True
        >>> singular = np.ones((2, 2))
        >>> _draw_structural_rows(  # doctest: +ELLIPSIS
        ...     resid, singular, h, prior_precision=1.0, rng=rng
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the structural matrix became singular ...
    """
    nobs, k = resid.shape
    weights = np.exp(-log_variance)
    for i in range(k):
        kernel = (resid * weights[:, i][:, None]).T @ resid + prior_precision * np.eye(k)
        chol = np.linalg.cholesky(kernel)
        det = float(np.linalg.det(a_mat))
        if not np.isfinite(det) or det == 0.0:
            raise NumericalError("the structural matrix became singular during the row sweep.")
        cofactor = det * np.linalg.inv(a_mat)[:, i]
        direction = sla.solve_triangular(chol, cofactor, lower=True)
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            raise NumericalError("the determinant direction of a structural row vanished.")
        basis = np.linalg.qr(np.column_stack([direction / norm, np.eye(k)]))[0][:, :k]
        if float(basis[:, 0] @ direction) < 0.0:
            basis[:, 0] = -basis[:, 0]
        coordinates = np.asarray(rng.standard_normal(k), dtype=np.float64)
        magnitude = float(np.sqrt(rng.gamma(0.5 * (nobs + 1.0), 2.0)))
        coordinates[0] = magnitude if rng.random() < 0.5 else -magnitude
        rotated = basis @ coordinates
        a_mat[i] = sla.solve_triangular(chol, rotated, lower=True, trans="T")


def _mix_predictive_paths(
    paths: Sequence[npt.NDArray[np.float64]],
    weights: npt.NDArray[np.float64],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Draw from a weighted mixture of simulated predictive paths.

    A combined forecast is the mixture of the models' predictive
    distributions,

    .. math::

       p(y_{T+1:T+h} \mid y_{1:T}) = \sum_{m=1}^{M} w_m\,
       p_m(y_{T+1:T+h} \mid y_{1:T}),

    which is not the distribution of a weighted average of their paths.
    Each draw picks a model with probability given by its weight and then
    one of that model's paths uniformly, with replacement, so the output
    is an equally weighted sample from the mixture predictive. Whole paths
    are kept together, so the dependence across horizons and variables
    within a model is preserved.

    Args:
        paths: One ``(S_m, h, k)`` array per model, all sharing ``(h, k)``.
        weights: ``(M,)`` non-negative weights summing to one.
        n_draws: Draws to return, at least one.
        rng: Random generator.

    Returns:
        ``(n_draws, h, k)`` mixed paths, in random order.

    Note:
        The number of draws per model is multinomial, not the rounded
        share, so the realized shares vary around the weights. The weights
        are not checked: NumPy's multinomial reads the last weight as the
        remainder of the others, so weights that sum to less than one give
        the last model the shortfall and weights that sum to more can
        starve it, both without an error. Zero draws, or a number of
        models different from the number of weights, raise a raw
        ``ValueError``.

    See Also:
        * :class:`~cultivars_engine._internals._selections._ModelCombinationSelection`
          -- which mixes the member models' simulated paths with it.
        * :func:`~cultivars.bayes.combination.bayesian_model_average` and
          :func:`~cultivars.bayes.combination.stacking` -- the public
          functions that produce the weights.

    References:
        Geweke, J., & Amisano, G. (2011). Optimal prediction pools. *Journal
        of Econometrics*, 164(1), 130-141.

        Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). Using
        stacking to average Bayesian predictive distributions. *Bayesian
        Analysis*, 13(3), 917-1007.

    Example:
        One model predicts zero and the other one. A weight of one on the
        second returns only its paths; a quarter and three quarters give a
        sample whose mean is close to three quarters, and every draw is
        still a path of one model or the other:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> a = np.zeros((50, 2, 1))
        >>> b = np.ones((30, 2, 1))
        >>> mixed = _mix_predictive_paths([a, b], np.array([0.0, 1.0]), n_draws=10, rng=rng)
        >>> float(mixed.mean())
        1.0
        >>> mixed = _mix_predictive_paths([a, b], np.array([0.25, 0.75]), n_draws=20000, rng=rng)
        >>> mixed.shape, bool(abs(mixed.mean() - 0.75) < 0.02)
        ((20000, 2, 1), True)
        >>> sorted(np.unique(mixed).tolist())
        [0.0, 1.0]
    """
    counts = rng.multinomial(n_draws, weights)
    pieces = []
    for block, count in zip(paths, counts, strict=True):
        if count:
            pieces.append(block[rng.integers(0, block.shape[0], size=count)])
    mixed = np.concatenate(pieces, axis=0)
    return np.asarray(mixed[rng.permutation(n_draws)], dtype=np.float64)


def _draw_conditional_shocks(
    restriction: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Standard normal shocks conditioned on linear restrictions.

    A conditional forecast fixes some future values of some variables.
    Stacking the structural shocks over the horizon into
    :math:`\varepsilon \sim \mathcal{N}(0, I_m)`, each fixed value is a
    linear restriction on them, :math:`R \varepsilon = r` (Waggoner and
    Zha, 1999). The conditional law of :math:`\varepsilon` given the
    restrictions is Gaussian,

    .. math::

       \varepsilon \mid R\varepsilon = r \sim \mathcal{N}\bigl(
       R^\top (R R^\top)^{-1} r,\
       I - R^\top (R R^\top)^{-1} R\bigr),

    with mean :math:`R^\top (R R^\top)^{-1} r` -- the minimum-norm shock
    that delivers the conditions -- and covariance the projector onto the
    null space of :math:`R`; a draw is the mean plus the projection of a
    fresh standard normal vector.

    Args:
        restriction: ``(q, m)`` restriction matrix :math:`R` of full row
            rank.
        target: ``(q,)`` targets :math:`r`.
        n_draws: Draws.
        rng: Random generator.

    Returns:
        ``(shocks, minimum_norm)``: ``(n_draws, m)`` conditional draws and
        the ``(m,)`` minimum-norm shock. With no restriction the draws are
        unconditional and the minimum-norm shock is zero.

    Raises:
        NumericalError: If the restrictions are linearly dependent, which
            includes more restrictions than shocks, or nearly so (a
            condition number of :math:`R R^\top` above ``1e12``).

    Note:
        Every draw satisfies the restrictions exactly, so the spread of the
        resulting forecasts at a conditioned cell is zero. The draws
        account for shock uncertainty only; parameter uncertainty enters
        when the caller repeats the call across posterior draws, each with
        its own :math:`R`.

    See Also:
        * :func:`~cultivars_engine._core._matrices._conditional_instruments`
          -- which builds :math:`R` and :math:`r` for the other
          conditional-forecast route.
        * :func:`~cultivars.forecast.conditional.conditional_forecast` --
          the public function.

    References:
        Waggoner, D. F., & Zha, T. (1999). Conditional forecasts in dynamic
        multivariate models. *Review of Economics and Statistics*, 81(4),
        639-651.

    Example:
        Two shocks constrained to sum to two: the minimum-norm solution
        splits the sum evenly, every draw meets the condition, and the
        draws vary only along the direction the condition leaves free.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> R, r = np.array([[1.0, 1.0]]), np.array([2.0])
        >>> draws, star = _draw_conditional_shocks(R, r, n_draws=5, rng=rng)
        >>> star, bool(np.allclose(draws.sum(axis=1), 2.0))
        (array([1., 1.]), True)
        >>> many, _ = _draw_conditional_shocks(R, r, n_draws=20000, rng=rng)
        >>> bool(np.abs(np.cov(many.T) - np.array([[0.5, -0.5], [-0.5, 0.5]])).max() < 0.02)
        True
        >>> dependent = np.array([[1.0, 1.0], [2.0, 2.0]])
        >>> _draw_conditional_shocks(  # doctest: +ELLIPSIS
        ...     dependent, np.ones(2), n_draws=1, rng=rng
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the conditions are linearly dependent: ...
    """
    q, m = restriction.shape
    if q == 0:
        return rng.standard_normal((n_draws, m)), np.zeros(m)
    gram = restriction @ restriction.T
    try:
        solved = np.linalg.solve(gram, np.column_stack([target, restriction]))
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the conditions are linearly dependent: some conditioned cell is implied by the "
            "others, or more cells are conditioned than the shocks can deliver."
        ) from error
    if float(np.linalg.cond(gram)) > 1e12:
        raise NumericalError(
            "the conditions are nearly dependent; the conditional shock is not determined."
        )
    minimum_norm = restriction.T @ solved[:, 0]
    projector = np.eye(m) - restriction.T @ solved[:, 1:]
    draws = minimum_norm[None, :] + rng.standard_normal((n_draws, m)) @ projector.T
    return np.asarray(draws, dtype=np.float64), np.asarray(minimum_norm, dtype=np.float64)
