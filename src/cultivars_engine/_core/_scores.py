# filepath: /src/cultivars_engine/_core/_scores.py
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

r"""Scoring primitives: exact functionals of a predictive sample.

A density forecast in this package is a sample: draws from a posterior
predictive, a bootstrap, or a simulation. Each function here evaluates
a strictly proper scoring rule -- or the probability integral transform
that calibration reads -- directly from that sample, using exact
finite-sample identities rather than density estimates wherever the
mathematics allows. The central object is the energy form of the
continuous ranked probability score,

.. math::

   \operatorname{CRPS}(F, y)
   = \mathbb{E}\,|X - y| - \tfrac12\, \mathbb{E}\,|X - X'|,
   \qquad X, X' \sim F \text{ independent},

whose expectation under the outcome's true distribution is minimized
only by forecasting that distribution. Its multivariate analogue, the
quantile loss whose integral over levels it is, and the transform
:math:`u = F(y)` complete the set. The last two functions score a
different object, a business-cycle chronology, and live here because
they are also plain functionals of a dated path.

Two commitments shape the module. First, the orientation convention is
stated once: every score is negatively oriented, smaller is better, so
rules and losses can share tables without a legend. A log score is
therefore returned as a *negative* log density. Second, draws are axis
zero everywhere and are scored as given: nothing here resamples, thins
or weights them, and the Monte Carlo error of a score is the caller's
to control through the number of draws. The one function that
estimates rather than evaluates, :func:`_kernel_log_score`, says so in
its own docstring.

Layout. :func:`_check_draws` is the shape guard the sample scores
share. :func:`_crps_from_draws`, :func:`_energy_score` and
:func:`_kernel_log_score` are the density scores; :func:`_pinball_loss`
scores a quantile forecast and :func:`_pit_from_draws` returns the
transform that calibration tests read. :func:`_concordance` and
:func:`_phase_statistics` summarize a turning-point chronology.

References:
    Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
    prediction, and estimation. *Journal of the American Statistical
    Association*, 102(477), 359-378.

    Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic
    forecasts, calibration and sharpness. *Journal of the Royal
    Statistical Society: Series B*, 69(2), 243-268.

    Harding, D., & Pagan, A. (2002). Dissecting the cycle: A
    methodological investigation. *Journal of Monetary Economics*,
    49(2), 365-381.

Example:
    A standard normal sample scored at its center: the sorted identity
    agrees with the pairwise definition, the energy score in one
    dimension is the same number, and the value is close to the
    closed form :math:`(\sqrt{2} - 1) / \sqrt{\pi}`:

    >>> import numpy as np
    >>> draws = np.random.default_rng(0).standard_normal((2000, 1))
    >>> outcome = np.zeros(1)
    >>> score = float(_crps_from_draws(draws, outcome)[0])
    >>> gaps = np.abs(draws[:, None, 0] - draws[None, :, 0]).mean()
    >>> brute = float(np.abs(draws).mean() - 0.5 * gaps)
    >>> bool(np.isclose(score, brute))
    True
    >>> bool(np.isclose(_energy_score(draws, outcome), score))
    True
    >>> bool(abs(score - (np.sqrt(2.0) - 1.0) / np.sqrt(np.pi)) < 0.01)
    True
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import numpy.typing as npt

from ..exceptions import DimensionError, SpecificationError

__all__ = [
    "_check_draws",
    "_concordance",
    "_crps_from_draws",
    "_energy_score",
    "_kernel_log_score",
    "_phase_statistics",
    "_pinball_loss",
    "_pit_from_draws",
]


def _check_draws(draws: npt.NDArray[np.float64], realized: npt.NDArray[np.float64]) -> None:
    """Reject a draw block and realization that cannot be scored together.

    A predictive sample is a matrix with one row per draw and one column
    per scored quantity, and the realization is the vector of those
    quantities. A single draw is refused because every score here needs a
    spread: the pairwise term of the CRPS and the bandwidth of the kernel
    score are both undefined for one point.

    Args:
        draws: The candidate ``(n_draws, m)`` predictive sample.
        realized: The candidate ``(m,)`` outcomes.

    Raises:
        DimensionError: If ``draws`` is not two-dimensional, ``realized``
            is not one-dimensional, or the column count and the length
            disagree.
        SpecificationError: If fewer than two draws are offered.

    Note:
        Only shapes are checked. Non-finite draws or outcomes pass and
        produce a ``nan`` score.

    See Also:
        * :func:`_crps_from_draws`, :func:`_energy_score`,
          :func:`_pit_from_draws` and :func:`_kernel_log_score` -- the
          scores that call it first.

    Example:
        >>> import numpy as np
        >>> _check_draws(np.zeros((5, 2)), np.zeros(2)) is None
        True
        >>> _check_draws(np.zeros((5, 2)), np.zeros(3))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: draws must be (n_draws, m) against ...
        >>> _check_draws(np.zeros((1, 2)), np.zeros(2))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: scoring a predictive sample needs ...
    """
    if draws.ndim != 2 or realized.ndim != 1 or draws.shape[1] != realized.shape[0]:
        raise DimensionError(
            f"draws must be (n_draws, m) against a (m,) realization; got "
            f"{draws.shape} against {realized.shape}."
        )
    if draws.shape[0] < 2:
        raise SpecificationError(
            f"scoring a predictive sample needs at least two draws; got {draws.shape[0]}."
        )


def _crps_from_draws(
    draws: npt.NDArray[np.float64], realized: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""The continuous ranked probability score, exactly, per column.

    The score of a predictive distribution :math:`F` at an outcome
    :math:`y` is the integrated squared distance between :math:`F` and the
    step function at :math:`y`, which has the energy form

    .. math::

       \operatorname{CRPS}(F, y)
       = \int_{-\infty}^{\infty} \bigl(F(x) - \mathbf{1}\{x \ge y\}\bigr)^2 dx
       = \mathbb{E}\,|X - y| - \tfrac12\, \mathbb{E}\,|X - X'| .

    It is evaluated on the empirical distribution of the draws. The
    pairwise term is computed by the sorted identity

    .. math::

       \frac{1}{2 n^2} \sum_{i,j} |x_i - x_j|
       = \frac{1}{n^2} \sum_{i=1}^{n} (2i - n - 1)\, x_{(i)},

    so it costs a sort rather than a quadratic sweep. The score is strictly
    proper for distributions with finite mean; negatively oriented; in the
    units of the variable, which is why it is the headline score for a
    single series. For a point forecast it reduces to the absolute error.

    Args:
        draws: ``(n_draws, m)`` predictive sample, one column per scored
            quantity.
        realized: ``(m,)`` outcomes.

    Returns:
        The ``(m,)`` scores, non-negative.

    Raises:
        DimensionError: If the shapes disagree.
        SpecificationError: If fewer than two draws are offered.

    Note:
        This is the score of the empirical distribution, with the pairwise
        term divided by :math:`n^2`. As an estimate of the score of the
        distribution the draws come from it is biased upward by a term of
        order :math:`1/n`; the "fair" version divides by
        :math:`n (n - 1)` instead. With the draw counts a posterior
        predictive supplies the difference is far below the sampling
        variation of the score across forecast origins.

    See Also:
        * :func:`_energy_score` -- the multivariate generalization.
        * :func:`_pinball_loss` -- whose integral over levels is half this
          score.
        * :func:`_kernel_log_score` -- the local alternative, sensitive to
          the tails where this one is not.
        * :class:`~cultivars.forecast.scoring.DensityScore` -- the public
          class.

    References:
        Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
        prediction, and estimation. *Journal of the American Statistical
        Association*, 102(477), 359-378.

        Matheson, J. E., & Winkler, R. L. (1976). Scoring rules for
        continuous probability distributions. *Management Science*,
        22(10), 1087-1096.

    Example:
        A standard normal sample at its center approaches the closed form,
        and a sample with no spread is scored by its absolute error:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> draws = rng.standard_normal((200000, 1))
        >>> value = float(_crps_from_draws(draws, np.zeros(1))[0])
        >>> theory = 1.0 / np.sqrt(np.pi) * (np.sqrt(2.0) - 1.0)
        >>> bool(abs(value - theory) < 5e-3)
        True
        >>> _crps_from_draws(np.full((5, 1), 2.0), np.array([3.5]))
        array([1.5])
    """
    _check_draws(draws, realized)
    count = draws.shape[0]
    ordered = np.sort(draws, axis=0)
    absolute = np.abs(draws - realized[None, :]).mean(axis=0)
    ranks = 2.0 * np.arange(1, count + 1, dtype=np.float64) - count - 1.0
    spread = (ranks[:, None] * ordered).sum(axis=0) / count**2
    return np.asarray(absolute - spread, dtype=np.float64)


def _energy_score(draws: npt.NDArray[np.float64], realized: npt.NDArray[np.float64]) -> float:
    r"""The energy score of a multivariate predictive sample.

    .. math::

       \operatorname{ES}(F, y)
       = \mathbb{E}\,\lVert X - y \rVert
       - \tfrac12\, \mathbb{E}\,\lVert X - X' \rVert

    in the Euclidean norm: the multivariate generalization of the CRPS (to
    which it reduces exactly at one dimension), strictly proper, negatively
    oriented. It scores the joint distribution, so a forecast that gets
    every margin right and the dependence wrong is penalized, which no sum
    of univariate scores can do. Computed from the sample by direct
    pairwise norms, chunked so memory stays linear in the draw count.

    Args:
        draws: ``(n_draws, k)`` predictive sample.
        realized: ``(k,)`` outcome vector.

    Returns:
        The score.

    Raises:
        DimensionError: If the shapes disagree.
        SpecificationError: If fewer than two draws are offered.

    Note:
        The pairwise term is quadratic in the number of draws in time,
        unlike the sorted identity available in one dimension. The norm is
        not scaled, so the score is dominated by the components with the
        largest variance; series on different scales should be
        standardized by the caller before they are scored jointly. The
        score is also known to discriminate weakly between dependence
        structures when the margins are right.

    See Also:
        * :func:`_crps_from_draws` -- the univariate case, by a faster
          identity.
        * :class:`~cultivars.forecast.scoring.DensityScore` -- the public
          class.

    References:
        Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
        prediction, and estimation. *Journal of the American Statistical
        Association*, 102(477), 359-378.

        Székely, G. J., & Rizzo, M. L. (2013). Energy statistics: A class of
        statistics based on distances. *Journal of Statistical Planning and
        Inference*, 143(8), 1249-1272.

    Example:
        The chunked sum agrees with the direct definition, and one column
        scored alone gives the CRPS:

        >>> import numpy as np
        >>> draws = np.random.default_rng(0).standard_normal((500, 2))
        >>> outcome = np.array([0.3, -1.0])
        >>> apart = np.linalg.norm(draws[:, None, :] - draws[None, :, :], axis=2)
        >>> direct = np.linalg.norm(draws - outcome, axis=1).mean() - 0.5 * apart.mean()
        >>> bool(np.isclose(_energy_score(draws, outcome), direct))
        True
        >>> one = _energy_score(draws[:, :1], outcome[:1])
        >>> bool(np.isclose(one, _crps_from_draws(draws[:, :1], outcome[:1])[0]))
        True
    """
    _check_draws(draws, realized)
    count = draws.shape[0]
    first = float(np.linalg.norm(draws - realized[None, :], axis=1).mean())
    pairwise = 0.0
    step = max(1, 2_000_000 // (count * draws.shape[1] + 1))
    for start in range(0, count, step):
        block = draws[start : start + step]
        pairwise += float(np.linalg.norm(block[:, None, :] - draws[None, :, :], axis=2).sum())
    return first - pairwise / (2.0 * count**2)


def _pit_from_draws(
    draws: npt.NDArray[np.float64], realized: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""The probability integral transform of each realization, per column.

    The predictive sample's empirical distribution function evaluated at
    the outcome, with the half-count tie convention,

    .. math::

       u = \frac{\#\{x_i < y\} + \tfrac12\, \#\{x_i = y\}}{n},
       \qquad
       u \leftarrow \min\bigl\{\max\{u,\ \tfrac{1}{2n}\},\
       1 - \tfrac{1}{2n}\bigr\} .

    Under a correctly calibrated predictive the transforms are uniform on
    :math:`(0, 1)` and, one step ahead, independent across origins; a
    histogram that is hump-shaped signals a predictive that is too wide,
    a U-shape one that is too narrow, and a slope a bias. The values are
    clipped away from the exact endpoints by half a draw's worth of
    probability, so a normal-quantile transform downstream cannot produce
    infinities from a finite sample.

    Args:
        draws: ``(n_draws, m)`` predictive sample.
        realized: ``(m,)`` outcomes.

    Returns:
        The ``(m,)`` transforms, interior to :math:`(0, 1)`.

    Raises:
        DimensionError: If the shapes disagree.
        SpecificationError: If fewer than two draws are offered.

    Note:
        The transform takes values on a grid of spacing :math:`1/(2n)`, so
        with few draws it is discrete, and an outcome beyond every draw is
        recorded at the clip, not at zero or one. A test for uniformity
        read from it is therefore conservative about tail misfit at small
        draw counts.

    See Also:
        * :class:`~cultivars.forecast.calibration.Calibration` -- which
          collects the transforms across origins and tests them.
        * :func:`~cultivars_engine._core._estimators._berkowitz_likelihood_ratio`
          -- the likelihood-ratio test on their normal scores.

    References:
        Diebold, F. X., Gunther, T. A., & Tay, A. S. (1998). Evaluating
        density forecasts with applications to financial risk management.
        *International Economic Review*, 39(4), 863-883.

        Berkowitz, J. (2001). Testing density forecasts, with applications to
        risk management. *Journal of Business & Economic Statistics*, 19(4),
        465-474.

    Example:
        Ten equally spaced draws: a tied outcome counts half, an outcome
        between draws counts those below, and one beyond the sample is held
        half a draw from the end:

        >>> import numpy as np
        >>> draws = np.arange(10.0)[:, None]
        >>> [float(_pit_from_draws(draws, np.array([y]))[0]) for y in (4.0, 4.5)]
        [0.45, 0.5]
        >>> [float(_pit_from_draws(draws, np.array([y]))[0]) for y in (-4.0, 40.0)]
        [0.05, 0.95]
    """
    _check_draws(draws, realized)
    count = draws.shape[0]
    below = (draws < realized[None, :]).sum(axis=0).astype(np.float64)
    ties = (draws == realized[None, :]).sum(axis=0).astype(np.float64)
    value = (below + 0.5 * ties) / count
    return np.asarray(np.clip(value, 0.5 / count, 1.0 - 0.5 / count), dtype=np.float64)


def _kernel_log_score(
    draws: npt.NDArray[np.float64], realized: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Negative log predictive density at the outcome, per column, by Gaussian kernel.

    The logarithmic score :math:`-\log f(y)` is the only proper score that
    depends on the predictive density at the outcome alone, and it needs a
    density, which a sample does not supply. The density is estimated on
    the draws,

    .. math::

       \hat f(y) = \frac{1}{n h} \sum_{i=1}^{n}
       \varphi\!\Bigl(\frac{y - x_i}{h}\Bigr),
       \qquad
       h = 0.9\, \min\{s,\ \mathrm{IQR}/1.34\}\; n^{-1/5},

    with Silverman's rule of thumb (the smaller of the standard deviation
    and the interquartile range over 1.34, times :math:`0.9\, n^{-1/5}`),
    floored so that a degenerate column still scores. The sum is formed in
    logs around its largest term, so an outcome far in the tail gives a
    large finite score and not an infinity. This is the one *estimated*
    score in the package: the CRPS and energy score are exact functionals
    of the sample; this one is a kernel estimate, and the most sensitive to
    tail misfit.

    Args:
        draws: ``(n_draws, m)`` predictive sample.
        realized: ``(m,)`` outcomes.

    Returns:
        The ``(m,)`` negative log scores.

    Raises:
        DimensionError: If the shapes disagree.
        SpecificationError: If fewer than two draws are offered.

    Note:
        Smoothing inflates the variance of the estimated density by
        :math:`h^2`, so the score of a well-calibrated sample is biased
        slightly upward, by about 0.004 for 20,000 standard normal draws.
        Beyond the range of the draws the estimate has the tail of a single
        kernel, so the score there grows with the squared distance to the
        nearest draw over :math:`h^2` and reflects the bandwidth more than
        the forecast. A column with no spread is scored with a width of
        ``1e-8`` times the larger of one and its standard deviation, which
        rewards an exact hit with a large negative score and punishes any
        miss without limit.

    See Also:
        * :func:`_crps_from_draws` -- the exact score, less sensitive to
          the tails.
        * :class:`~cultivars.forecast.scoring.DensityScore` -- the public
          class, which reports both.

    References:
        Silverman, B. W. (1986). *Density Estimation for Statistics and Data
        Analysis*. Chapman & Hall.

        Good, I. J. (1952). Rational decisions. *Journal of the Royal
        Statistical Society: Series B*, 14(1), 107-114.

    Example:
        At the center of a standard normal sample the score approaches
        :math:`\tfrac12 \log 2\pi`, and an outcome eight standard
        deviations out is scored finite and large:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> value = float(_kernel_log_score(rng.standard_normal((20000, 1)), np.zeros(1))[0])
        >>> bool(abs(value - 0.5 * np.log(2.0 * np.pi)) < 0.05)
        True
        >>> far = float(_kernel_log_score(rng.standard_normal((200, 1)), np.array([8.0]))[0])
        >>> bool(np.isfinite(far) and far > 0.5 * 8.0**2)
        True
    """
    _check_draws(draws, realized)
    count = draws.shape[0]
    spread = draws.std(axis=0, ddof=1)
    quartiles = np.quantile(draws, [0.25, 0.75], axis=0)
    robust = (quartiles[1] - quartiles[0]) / 1.34
    width = 0.9 * np.minimum(spread, np.where(robust > 0.0, robust, spread))
    width = np.maximum(width * count ** (-0.2), 1e-8 * np.maximum(spread, 1.0))
    gap = (draws - realized[None, :]) / width[None, :]
    peak = (-0.5 * gap**2).max(axis=0)
    total = np.exp(-0.5 * gap**2 - peak[None, :]).sum(axis=0)
    return np.asarray(
        -(peak + np.log(total) - np.log(count) - np.log(width) - 0.5 * np.log(2.0 * np.pi)),
        dtype=np.float64,
    )


def _pinball_loss(
    realized: npt.NDArray[np.float64], quantile: npt.NDArray[np.float64], tau: float
) -> npt.NDArray[np.float64]:
    r"""The pinball (check) loss of a quantile forecast, elementwise.

    .. math::

       \rho_\tau(y - q) = \bigl(\tau - \mathbf{1}\{y < q\}\bigr)\,(y - q),

    the loss whose expectation a conditional :math:`\tau`-quantile
    minimizes, so it is the proper score for a quantile forecast the way
    the squared error is for a conditional mean. An outcome above the
    forecast costs :math:`\tau` per unit and one below costs
    :math:`1 - \tau`, which is what pulls the minimizer to the quantile.
    Negatively oriented; in the variable's units.

    Args:
        realized: Outcomes, any shape.
        quantile: Quantile forecasts of the same shape.
        tau: The level forecast, strictly inside :math:`(0, 1)`.

    Returns:
        The losses, same shape, non-negative.

    Raises:
        DimensionError: If the shapes disagree.
        SpecificationError: If the level is outside :math:`(0, 1)`.

    Note:
        At :math:`\tau = 1/2` the loss is half the absolute error. Twice
        its integral over all levels, with the quantiles of one predictive
        distribution as the forecasts, is that distribution's CRPS, which
        is why a quantile-weighted score can be built from the same
        function.

    See Also:
        * :func:`_crps_from_draws` -- the integral over levels.
        * :func:`~cultivars.forecast.scoring.pinball_loss` -- the public
          function.
        * :class:`~cultivars.forecast.backtest.BacktestResult` -- which
          reports it for the quantiles a backtest stores.

    References:
        Koenker, R., & Bassett, G. (1978). Regression quantiles.
        *Econometrica*, 46(1), 33-50.

        Gneiting, T. (2011). Making and evaluating point forecasts. *Journal
        of the American Statistical Association*, 106(494), 746-762.

    Example:
        A forecast of the ninth decile is charged nine times as much for
        falling short as for overshooting by the same amount, and the
        average over a grid of levels recovers the CRPS:

        >>> import numpy as np
        >>> _pinball_loss(np.array([1.0, -1.0]), np.zeros(2), 0.9)
        array([0.9, 0.1])
        >>> draws = np.random.default_rng(0).standard_normal((500, 1))
        >>> outcome = np.array([0.3])
        >>> levels = np.linspace(0.005, 0.995, 100)
        >>> cuts = np.quantile(draws[:, 0], levels)
        >>> losses = [_pinball_loss(outcome, np.array([q]), t)[0] for q, t in zip(cuts, levels)]
        >>> crps = float(_crps_from_draws(draws, outcome)[0])
        >>> bool(abs(2.0 * np.mean(losses) - crps) < 1e-3)
        True
        >>> _pinball_loss(np.zeros(2), np.zeros(2), 1.0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: tau must lie strictly inside (0, 1); ...
    """
    if not 0.0 < tau < 1.0:
        raise SpecificationError(f"tau must lie strictly inside (0, 1); got {tau}.")
    if realized.shape != quantile.shape:
        raise DimensionError(
            f"realized and quantile forecasts must share a shape; got {realized.shape} and "
            f"{quantile.shape}."
        )
    gap = realized - quantile
    return np.asarray(np.where(gap >= 0.0, tau * gap, (tau - 1.0) * gap), dtype=np.float64)


def _concordance(first: npt.NDArray[np.bool_], second: npt.NDArray[np.bool_]) -> float:
    r"""Harding-Pagan concordance of two binary chronologies.

    The share of dates on which the two series are in the same phase,

    .. math::

       I = \frac{1}{T} \sum_{t=1}^{T}
       \bigl[S_{1t} S_{2t} + (1 - S_{1t})(1 - S_{2t})\bigr],

    with :math:`S_{it}` the expansion indicator of series :math:`i`. It
    measures synchronization of cycles without reference to their
    amplitude.

    Args:
        first: ``(T,)`` phase indicators of the first series.
        second: ``(T,)`` phase indicators of the second, on the same dates.

    Returns:
        The index, in :math:`[0, 1]`.

    Note:
        The index is not centered. Two independent chronologies that each
        spend a share :math:`p_1` and :math:`p_2` of their time in
        expansion agree on a share :math:`p_1 p_2 + (1 - p_1)(1 - p_2)` of
        dates, which is well above one half when expansions dominate, so a
        high value alone is not evidence of synchronization. The arrays
        are compared elementwise as given; a length mismatch surfaces as
        NumPy's broadcasting ``ValueError``.

    See Also:
        * :func:`_phase_statistics` -- the other summary of a chronology.
        * :func:`~cultivars.spectral.cycles.concordance` -- the public
          function, which validates the chronologies.

    References:
        Harding, D., & Pagan, A. (2002). Dissecting the cycle: A
        methodological investigation. *Journal of Monetary Economics*,
        49(2), 365-381.

        Harding, D., & Pagan, A. (2006). Synchronization of cycles.
        *Journal of Econometrics*, 132(1), 59-79.

    Example:
        Two chronologies that disagree on one date in four, and the
        agreement of two unrelated ones that are both in expansion four
        dates in five:

        >>> import numpy as np
        >>> a = np.array([True, True, False, False])
        >>> _concordance(a, np.array([True, False, False, False]))
        0.75
        >>> rng = np.random.default_rng(0)
        >>> one, two = rng.random((2, 100000)) < 0.8
        >>> bool(abs(_concordance(one, two) - (0.8 * 0.8 + 0.2 * 0.2)) < 0.01)
        True
    """
    return float(np.mean(first == second))


def _phase_statistics(
    y: npt.NDArray[np.float64], turns: list[tuple[int, bool]]
) -> tuple[tuple[int, int, bool, int, float, float], ...]:
    r"""Duration, amplitude and Harding-Pagan excess of every completed phase.

    A phase runs from one turning point to the next. For a phase from
    :math:`s` to :math:`e`, its duration is :math:`D = e - s`, its
    amplitude the change :math:`A = y_e - y_s`, and its excess

    .. math::

       E = \frac{\displaystyle \sum_{t=s}^{e}{}^{\!*}\,
       \Bigl(y_t - y_s - A\, \tfrac{t - s}{D}\Bigr)}{\tfrac12\, D\, |A|},

    the area between the path and the straight line joining its ends (by
    the trapezoid rule, which the starred sum denotes), relative to the
    triangle that line closes. It is positive when the path bows above the
    line. A phase that moves at a constant rate has zero excess; an
    expansion that is fast early and slow late has a positive one.

    Args:
        y: ``(T,)`` path, in the units the chronology was dated in, usually
            log levels.
        turns: The turning points in date order, each ``(index, is_peak)``.

    Returns:
        One row per completed phase, ``(start, end, is_contraction,
        duration, amplitude, excess)``. A phase that starts at a peak is a
        contraction. Fewer than two turns give no rows.

    Note:
        The stretches before the first turn and after the last are
        incomplete phases and are not reported. A phase with zero
        amplitude has an excess of zero by convention. The turns are
        trusted to alternate and to be strictly increasing in date; two
        turns on one date divide by a zero duration.

    See Also:
        * :func:`_concordance` -- synchronization of two chronologies.
        * :class:`~cultivars.spectral.cycles.TurningPoints` -- the dating
          rule that supplies the turns.
        * :class:`~cultivars.spectral.cycles.TurningPointsResult` -- which
          stores the rows.

    References:
        Harding, D., & Pagan, A. (2002). Dissecting the cycle: A
        methodological investigation. *Journal of Monetary Economics*,
        49(2), 365-381.

    Example:
        An expansion that rises fast and then slows, followed by a
        contraction that falls fast and then slows, and a phase at a
        constant rate:

        >>> import numpy as np
        >>> y = np.array([0.0, 2.0, 3.0, 1.0, 0.0])
        >>> rows = _phase_statistics(y, [(0, False), (2, True), (4, False)])
        >>> [(r[2], r[3], r[4], round(r[5], 3)) for r in rows]
        [(False, 2, 3.0, 0.167), (True, 2, -3.0, -0.167)]
        >>> _phase_statistics(np.arange(5.0), [(0, False), (4, True)])
        ((0, 4, False, 4, 4.0, 0.0),)
        >>> _phase_statistics(y, [(0, False)])
        ()
    """
    rows = []
    for (start, is_peak), (end, _) in pairwise(turns):
        duration = end - start
        amplitude = float(y[end] - y[start])
        line = y[start] + amplitude * np.arange(duration + 1) / duration
        area = float(np.trapezoid(y[start : end + 1] - line))
        triangle = 0.5 * duration * abs(amplitude)
        excess = area / triangle if triangle > 0.0 else 0.0
        rows.append((int(start), int(end), bool(is_peak), int(duration), amplitude, float(excess)))
    return tuple(rows)
