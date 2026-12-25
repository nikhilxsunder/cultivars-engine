# filepath: /src/cultivars_engine/_core/_transforms.py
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

r"""Data transforms: differencing, detrending, standardizing and rank-normalizing.

Most estimators in the package are written for a stationary, centered
series, and most data are neither. This module holds the operations
that take a series from the one to the other and, where it matters,
back again. The differencing family is powers of the lag operator,

.. math::

   (1 - L)^d\, (1 - L^s)^D\, y_t,
   \qquad
   (1 - L)^d = \sum_{k=0}^{\infty} b_k L^k,
   \quad b_k = b_{k-1}\, \frac{k - 1 - d}{k},

integer in a Box-Jenkins model and fractional in a long-memory one,
where the coefficients :math:`b_k` no longer terminate. The detrending
family removes a deterministic or smooth component: a least-squares
fit, the quasi-differenced fit of Elliott, Rothenberg and Stock, or the
trend that solves

.. math::

   \min_{\tau}\; \sum_t (y_t - \tau_t)^2
   + \lambda \sum_t (\Delta^m \tau_t)^2 ,

which for :math:`m = 2` is the Hodrick-Prescott filter. The last group
serves a different consumer, the convergence diagnostics of a sampler,
which split chains in half and replace draws by the normal scores of
their ranks before comparing them.

Two commitments shape the module. First, time runs along the first
axis and a transform never reorders, pads or imputes: an output is
shorter than its input by exactly the observations the operator
consumes, or the same length where the operator is truncated in place
of the series, and each docstring says which. Missing values are
refused where an input is validated at all, because a difference
across a gap is not a difference; handling them belongs to the
state-space layer. Second, a transform that a result must undo carries
what the inverse needs. Differencing is inverted from its anchor
values and standardizing returns its location and scale with the data,
so a forecast made on the transformed scale can be reported on the
original one.

Layout. :func:`_difference`, :func:`_seasonal_difference` and
:func:`_combined_difference` are the integer operators and
:func:`_undifference` their inverse; :func:`_fractional_difference`
applies the coefficients of :func:`_fractional_difference_weights`.
:func:`_ols_detrend`, :func:`_gls_detrend` and :func:`_penalized_trend`
remove a trend. :func:`_log_transform` and :func:`_standardize` change
scale. :func:`_split_chains` and :func:`_rank_normalize` prepare
sampler output for the diagnostics in
:mod:`~cultivars_engine._core._estimators`. :func:`_as_finite` is the
finiteness guard the validated transforms share. Three of these,
:func:`_log_transform`, :func:`_standardize` and :func:`_undifference`,
have no caller in either distribution at present.

References:
    Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M.
    (2015). *Time Series Analysis: Forecasting and Control*, 5th ed.
    Wiley.

    Hosking, J. R. M. (1981). Fractional differencing. *Biometrika*,
    68(1), 165-176.

    Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests
    for an autoregressive unit root. *Econometrica*, 64(4), 813-836.

    Hodrick, R. J., & Prescott, E. C. (1997). Postwar U.S. business
    cycles: An empirical investigation. *Journal of Money, Credit and
    Banking*, 29(1), 1-16.

    Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C.
    (2021). Rank-normalization, folding, and localization: An improved
    :math:`\widehat{R}` for assessing convergence of MCMC. *Bayesian
    Analysis*, 16(2), 667-718.

Example:
    A quadratic trend is removed by two differences and restored from
    its two anchor values; the fractional operator at an integer order
    is the ordinary difference; and a fractional difference is undone
    by the operator of the opposite order:

    >>> import numpy as np
    >>> y = np.arange(8.0) ** 2
    >>> twice = _difference(y, 2)
    >>> twice.tolist()
    [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    >>> anchors = [_difference(y, 1)[0], y[0]]
    >>> bool(np.array_equal(_undifference(twice, anchors, d=2), y))
    True
    >>> bool(np.allclose(_fractional_difference(y, 1.0)[1:], _difference(y)))
    True
    >>> x = np.random.default_rng(0).standard_normal(200)
    >>> back = _fractional_difference(_fractional_difference(x, 0.3), -0.3)
    >>> bool(np.allclose(back, x))
    True
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.linalg import solveh_banded
from scipy.stats import norm, rankdata

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._containers import _Standardized
from ._matrices import _deterministic_columns

__all__ = [
    "_as_finite",
    "_combined_difference",
    "_difference",
    "_fractional_difference",
    "_fractional_difference_weights",
    "_gls_detrend",
    "_log_transform",
    "_ols_detrend",
    "_penalized_trend",
    "_rank_normalize",
    "_seasonal_difference",
    "_split_chains",
    "_standardize",
    "_undifference",
]


def _as_finite(y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Convert to a float array and refuse non-finite values.

    The guard every validated transform in this module starts with. A
    ``nan`` or an infinity in a series is almost always a missing
    observation, and a transform applied across one produces values that
    look ordinary and are wrong: a difference whose neighbour is missing, a
    mean that is ``nan`` for the whole column. Refusing at the door keeps
    that from propagating.

    Args:
        y: Array-like data of any shape.

    Returns:
        The data as a ``float64`` array. No copy is made when the input
        already is one.

    Raises:
        NumericalError: If any value is ``nan`` or infinite. The message
            points to the state-space layer, where missing observations are
            handled.

    See Also:
        * :func:`_difference`, :func:`_seasonal_difference`,
          :func:`_log_transform`, :func:`_standardize` and
          :func:`_undifference` -- the transforms that call it.

    Example:
        >>> import numpy as np
        >>> _as_finite([1, 2, 3]).dtype
        dtype('float64')
        >>> _as_finite([1.0, np.nan])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: Input contains non-finite values; handle ...
    """
    arr = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise NumericalError(
            "Input contains non-finite values; handle missing data at the "
            "state-space layer before transforming."
        )
    return arr


def _difference(y: npt.ArrayLike, d: int = 1, *, axis: int = 0) -> npt.NDArray[np.float64]:
    r"""Apply the ``d``-th difference :math:`(1 - L)^d`.

    .. math::

       \Delta^d y_t = \sum_{k=0}^{d} (-1)^k \binom{d}{k}\, y_{t-k} .

    One difference removes a stochastic trend, a unit root, or equally a
    deterministic linear trend; two remove a quadratic one. The order
    :math:`d` of an ARIMA(p, d, q) model is the number of differences after
    which the series is treated as stationary.

    Args:
        y: Input array, time along ``axis``.
        d: Non-negative order of differencing. ``d == 0`` returns a copy.
        axis: Axis along which to difference.

    Returns:
        The differenced array, shorter by ``d`` along ``axis``. An order at
        or above the length returns an empty array, not an error.

    Raises:
        SpecificationError: If ``d`` is negative.
        NumericalError: If ``y`` contains non-finite values.

    See Also:
        * :func:`_undifference` -- the inverse, given the anchor values.
        * :func:`_seasonal_difference` -- the operator :math:`(1 - L^s)^D`.
        * :func:`_fractional_difference` -- a non-integer order.
        * :func:`_combined_difference` -- the two integer operators
          together, as a Box-Jenkins model applies them.

    Example:
        The first difference of the triangular numbers is the integers, and
        the second is constant:

        >>> import numpy as np
        >>> y = np.array([1.0, 3.0, 6.0, 10.0])
        >>> _difference(y)
        array([2., 3., 4.])
        >>> _difference(y, 2)
        array([1., 1.])
        >>> panel = np.arange(6.0).reshape(3, 2)
        >>> _difference(panel).tolist()
        [[2.0, 2.0], [2.0, 2.0]]
        >>> _difference(y, -1)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: Differencing order d must be >= 0; got -1.
    """
    if d < 0:
        raise SpecificationError(f"Differencing order d must be >= 0; got {d}.")
    arr = _as_finite(y)
    if d == 0:
        return arr.copy()
    return np.diff(arr, n=d, axis=axis)


def _seasonal_difference(
    y: npt.ArrayLike, s: int, capital_d: int = 1, *, axis: int = 0
) -> npt.NDArray[np.float64]:
    r"""Apply the seasonal difference :math:`(1 - L^s)^D`.

    One seasonal difference is

    .. math::

       \Delta_s y_t = y_t - y_{t-s},

    the change from the same season one cycle earlier. It removes a
    seasonal unit root and, with it, any fixed seasonal pattern and any
    linear trend, since :math:`1 - L^s = (1 - L)(1 + L + \cdots + L^{s-1})`
    contains the ordinary difference as a factor.

    Args:
        y: Input array, time along ``axis``.
        s: Seasonal period (e.g. 4 for quarterly, 12 for monthly); must be
            at least one.
        capital_d: Non-negative number of seasonal differences :math:`D`.
            Zero returns the validated input.
        axis: Axis along which to difference.

    Returns:
        The seasonally differenced array, shorter by ``s * capital_d`` along
        ``axis``.

    Raises:
        SpecificationError: If ``s < 1`` or ``capital_d < 0``.
        DimensionError: If the series is too short for the requested
            differencing, that is, if a pass would leave no observation.
        NumericalError: If ``y`` contains non-finite values.

    See Also:
        * :func:`_difference` -- the non-seasonal operator.
        * :func:`_combined_difference` -- both applied in sequence.
        * :func:`~cultivars_engine._core._polynomials._expand_ar` -- the
          seasonal polynomial on the model side.

    Example:
        Quarterly data with a fixed seasonal pattern on a linear trend: one
        seasonal difference leaves a constant, four times the slope.

        >>> import numpy as np
        >>> t = np.arange(12.0)
        >>> pattern = np.tile([3.0, -1.0, 0.0, -2.0], 3)
        >>> _seasonal_difference(0.5 * t + pattern, 4).tolist()
        [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        >>> _seasonal_difference(np.arange(8.0) ** 2, 4)
        array([16., 24., 32., 40.])
        >>> _seasonal_difference(np.arange(4.0), 4)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: Series too short for seasonal differencing ...
    """
    if s < 1:
        raise SpecificationError(f"Seasonal period s must be >= 1; got {s}.")
    if capital_d < 0:
        raise SpecificationError(f"Seasonal order must be >= 0; got {capital_d}.")
    out = _as_finite(y)
    for _ in range(capital_d):
        if out.shape[axis] <= s:
            raise DimensionError(f"Series too short for seasonal differencing at period {s}.")
        lead = np.take(out, indices=range(s, out.shape[axis]), axis=axis)
        lag = np.take(out, indices=range(0, out.shape[axis] - s), axis=axis)
        out = lead - lag
    return out


def _log_transform(y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Natural logarithm, with an explicit positivity guard.

    The log turns multiplicative growth into additive growth, so that a
    first difference of the result is a growth rate, and it stabilizes a
    variance that scales with the level. NumPy returns ``-inf`` or ``nan``
    with a warning for a non-positive value; here it is an error, because a
    zero or negative entry in a series meant to be logged is a data problem
    the user has to see.

    Args:
        y: Array-like data, strictly positive.

    Returns:
        The elementwise natural logarithm, as a ``float64`` array of the
        same shape.

    Raises:
        SpecificationError: If any value is non-positive.
        NumericalError: If ``y`` contains non-finite values.

    Note:
        Nothing in either distribution calls this function at present;
        series are logged by the user before they reach a model.

    See Also:
        * :func:`_difference` -- which turns the result into growth rates.
        * :func:`_standardize` -- the other change of scale.

    Example:
        The difference of the log is the growth rate:

        >>> import numpy as np
        >>> level = 100.0 * 1.02 ** np.arange(4)
        >>> _difference(_log_transform(level)).round(6).tolist()
        [0.019803, 0.019803, 0.019803]
        >>> _log_transform([0.0, 1.0])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: log_transform requires strictly ...
    """
    arr = _as_finite(y)
    if np.any(arr <= 0.0):
        raise SpecificationError("log_transform requires strictly positive values.")
    return np.log(arr)


def _standardize(y: npt.ArrayLike, *, axis: int = 0, ddof: int = 0) -> _Standardized:
    r"""Center and scale to zero mean and unit standard deviation.

    .. math::

       z_{tj} = \frac{y_{tj} - \bar{y}_j}{s_j},

    column by column. The result carries the location and scale with the
    standardized data, so the transform can be undone on values that were
    not in the original sample, such as a forecast.

    Args:
        y: Input array.
        axis: Axis over which to compute the mean and standard deviation.
        ddof: Delta degrees of freedom for the standard deviation. The
            default of zero divides by :math:`n`; one divides by
            :math:`n - 1`.

    Returns:
        A :class:`~cultivars_engine._core._containers._Standardized`
        carrying ``values``, ``mean`` and ``scale``, with the reduced axis
        removed from the last two.

    Raises:
        NumericalError: If any column has zero standard deviation, or ``y``
            contains non-finite values.

    Note:
        The record's ``inverse`` broadcasts ``scale`` and ``mean`` against
        its argument, which is right for the default ``axis=0`` and a panel
        with series in columns. Nothing in either distribution calls this
        function at present; the models that standardize a panel do so
        themselves.

    See Also:
        * :class:`~cultivars_engine._core._containers._Standardized` -- the
          record returned, with its ``inverse``.
        * :func:`_ols_detrend` -- centering alone, or centering with a
          linear trend.

    Example:
        Two columns on different scales come out identical, and the record
        maps standardized values back:

        >>> import numpy as np
        >>> panel = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        >>> z = _standardize(panel)
        >>> z.values.round(4).tolist()
        [[-1.2247, -1.2247], [0.0, 0.0], [1.2247, 1.2247]]
        >>> z.mean.tolist(), z.scale.round(4).tolist()
        ([2.0, 20.0], [0.8165, 8.165])
        >>> bool(np.allclose(z.inverse(z.values), panel))
        True
        >>> _standardize(np.ones(3))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: Cannot standardize a series with zero ...
    """
    arr = _as_finite(y)
    mean = np.mean(arr, axis=axis, keepdims=True)
    scale = np.std(arr, axis=axis, ddof=ddof, keepdims=True)
    if np.any(scale == 0.0):
        raise NumericalError("Cannot standardize a series with zero standard deviation.")
    values = (arr - mean) / scale
    return _Standardized(
        values=values,
        mean=np.squeeze(mean, axis=axis),
        scale=np.squeeze(scale, axis=axis),
    )


def _undifference(
    dx: npt.ArrayLike, initials: npt.ArrayLike, *, d: int = 1
) -> npt.NDArray[np.float64]:
    r"""Invert ``d``-th differencing along the first axis.

    Differencing discards one level per order, and integration needs it
    back: each pass cumulates the series and adds the anchor,

    .. math::

       x_t = x_0 + \sum_{j=1}^{t} \Delta x_j ,

    applied :math:`d` times, from the highest-order difference down to the
    levels. It reconstructs the original ``T x k`` (or length-``T``) series
    from its ``d``-th difference and the ``d`` anchor values, and it is how
    a forecast of a differenced series becomes a forecast of the level.

    Args:
        dx: The ``d``-th differenced series along axis 0.
        initials: The ``d`` anchor values, highest order first:
            :math:`[\Delta^{d-1} x_0, \dots, \Delta x_0, x_0]`. Shape
            ``(d,)`` for a scalar series or ``(d, k)`` for a ``k``-column
            series.
        d: Order of differencing to invert; must be at least one.

    Returns:
        The reconstructed series, longer by ``d`` along axis 0.

    Raises:
        SpecificationError: If ``d < 1`` or ``initials`` does not supply
            exactly ``d`` anchor values.
        NumericalError: If ``dx`` or ``initials`` contain non-finite values.

    Note:
        The anchors are the first value of each lower-order difference of
        the *original* series, not the last values of the sample. To extend
        a sample with forecasts of its differences, anchor at the last
        observed values and drop the leading rows of the result. Unlike
        :func:`_difference`, the axis is fixed. Nothing in either
        distribution calls this function at present.

    See Also:
        * :func:`_difference` -- the operator inverted.

    Example:
        One and two orders, and a panel:

        >>> import numpy as np
        >>> x = np.array([1.0, 3.0, 6.0, 10.0, 15.0])
        >>> _undifference(_difference(x), [1.0])
        array([ 1.,  3.,  6., 10., 15.])
        >>> anchors = [_difference(x)[0], x[0]]
        >>> _undifference(_difference(x, 2), anchors, d=2)
        array([ 1.,  3.,  6., 10., 15.])
        >>> panel = np.arange(6.0).reshape(3, 2)
        >>> bool(np.array_equal(_undifference(_difference(panel), panel[:1]), panel))
        True
        >>> _undifference([1.0], [1.0, 2.0])
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: Expected 1 anchor value(s) for d=1; got 2.
    """
    if d < 1:
        raise SpecificationError(f"undifference requires d >= 1; got {d}.")
    cur = _as_finite(dx)
    anchors = _as_finite(initials)
    if anchors.shape[0] != d:
        raise SpecificationError(f"Expected {d} anchor value(s) for d={d}; got {anchors.shape[0]}.")
    for order in range(d):
        cumulative = np.cumsum(cur, axis=0)
        anchor = anchors[order]
        prefix = np.asarray(anchor, dtype=np.float64)[np.newaxis, ...]
        cur = np.concatenate([prefix, anchor + cumulative], axis=0)
    return cur


def _fractional_difference_weights(d: float, length: int) -> npt.NDArray[np.float64]:
    r"""Return the first coefficients of the operator :math:`(1 - L)^d`.

    For any real :math:`d` the binomial series

    .. math::

       (1 - L)^d = \sum_{k=0}^{\infty} b_k L^k,
       \qquad
       b_0 = 1, \quad b_k = b_{k-1}\, \frac{k - 1 - d}{k}
           = \frac{\Gamma(k - d)}{\Gamma(-d)\, \Gamma(k + 1)},

    defines the fractional difference. For an integer order the
    coefficients terminate and are the signed binomial coefficients. For
    :math:`0 < d < 1` they are negative for :math:`k \ge 1` and decay like
    :math:`k^{-d-1}` -- the slow, hyperbolic decay that encodes long
    memory, against the geometric decay of any ARMA filter.

    Args:
        d: The fractional differencing order; any real number. A negative
            order gives the coefficients of fractional integration.
        length: Number of coefficients to return, at least one.

    Returns:
        The ``(length,)`` coefficients :math:`[b_0, \dots,
        b_{\text{length}-1}]`.

    Raises:
        SpecificationError: If ``length < 1``.

    Note:
        For :math:`d > 0` the coefficients sum to zero in the limit, since
        the operator annihilates a constant, but the partial sums approach
        it only at the rate :math:`k^{-d}`: any truncation leaves a small
        positive weight on the level of the series.

    See Also:
        * :func:`_fractional_difference` -- the filter built from these
          coefficients.
        * :func:`~cultivars_engine._core._recursions._arch_infinity_weights`
          -- which applies them to a variance equation.
        * :func:`~cultivars_engine._internals._emitters._long_memory_quasi_state_space`
          -- which truncates them into an autoregression.

    References:
        Granger, C. W. J., & Joyeux, R. (1980). An introduction to
        long-memory time series models and fractional differencing. *Journal
        of Time Series Analysis*, 1(1), 15-29.

        Hosking, J. R. M. (1981). Fractional differencing. *Biometrika*,
        68(1), 165-176.

    Example:
        Half a difference, a whole one, and the decay rate checked across a
        doubling of the lag:

        >>> import numpy as np
        >>> _fractional_difference_weights(0.5, 4).round(4).tolist()
        [1.0, -0.5, -0.125, -0.0625]
        >>> (_fractional_difference_weights(1.0, 4) + 0.0).tolist()
        [1.0, -1.0, 0.0, 0.0]
        >>> long = _fractional_difference_weights(0.4, 4001)
        >>> bool(abs(long[2000] / long[4000] - 2.0**1.4) < 0.01)
        True
        >>> _fractional_difference_weights(0.5, 0)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: length must be >= 1; got 0.
    """
    if length < 1:
        raise SpecificationError(f"length must be >= 1; got {length}.")
    weights = np.empty(length, dtype=np.float64)
    weights[0] = 1.0
    for k in range(1, length):
        weights[k] = weights[k - 1] * (k - 1 - d) / k
    return weights


def _fractional_difference(
    y: npt.ArrayLike, d: float, *, truncation: int | None = None
) -> npt.NDArray[np.float64]:
    r"""Apply the truncated fractional difference :math:`(1 - L)^d`.

    .. math::

       w_t = \sum_{k=0}^{\min(t, M) - 1} b_k\, y_{t-k},

    with :math:`b_k` the coefficients of
    :func:`_fractional_difference_weights` and :math:`M` the truncation.
    Uses all available history at each :math:`t`, so the series is not
    shortened. At the sample start the filter is necessarily truncated,
    inducing a transient that is conditioned on in the same way a
    conditional sum of squares conditions on its first observations.

    Args:
        y: Input series (1-D array-like).
        d: Fractional differencing order. A negative order integrates.
        truncation: Maximum filter length :math:`M`; defaults to the series
            length, which uses every available lag.

    Returns:
        The fractionally differenced series, same length as ``y``.

    Raises:
        DimensionError: If ``y`` is not one-dimensional.
        NumericalError: If ``y`` contains non-finite values.
        SpecificationError: If ``truncation < 1``.

    Note:
        The series is treated as zero before the sample, the "type II"
        convention. Under it the operators of orders :math:`d` and
        :math:`-d` are exact inverses on a finite sample, which is why a
        fit and its simulation agree. The first value is always left
        unchanged, since :math:`b_0 = 1`. The cost is a full convolution,
        :math:`O(n M)`.

    See Also:
        * :func:`_fractional_difference_weights` -- the coefficients.
        * :func:`_difference` -- the integer operator, which shortens the
          series instead of truncating the filter.
        * :class:`~cultivars_engine._internals._objectives._FractionalIntegrationObjective`
          -- which differences the series at each trial order.
        * :class:`~cultivars.univariate.fractional_integration.ARFIMA` --
          the public model.

    References:
        Hosking, J. R. M. (1981). Fractional differencing. *Biometrika*,
        68(1), 165-176.

    Example:
        At :math:`d = 1` the filter is the first difference, with the
        first observation kept where the integer operator drops it:

        >>> import numpy as np
        >>> y = np.array([1.0, 2.0, 4.0, 7.0])
        >>> _fractional_difference(y, 1.0)
        array([1., 1., 2., 3.])

        Differencing and then integrating by the same fractional order
        returns the series:

        >>> x = np.random.default_rng(0).standard_normal(200)
        >>> back = _fractional_difference(_fractional_difference(x, 0.3), -0.3)
        >>> bool(np.allclose(back, x))
        True
        >>> _fractional_difference(np.ones((2, 2)), 0.5)
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: y must be one-dimensional; got shape (2, 2).
    """
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise DimensionError(f"y must be one-dimensional; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise NumericalError("y contains non-finite values.")
    n = arr.shape[0]
    m = n if truncation is None else int(truncation)
    if m < 1:
        raise SpecificationError(f"truncation must be >= 1; got {m}.")
    weights = _fractional_difference_weights(d, min(m, n))
    return np.convolve(arr, weights)[:n]


def _combined_difference(
    y: npt.NDArray[np.float64], d: int, capital_d: int, s: int
) -> npt.NDArray[np.float64]:
    r"""Apply non-seasonal then seasonal differencing.

    The operator of a seasonal ARIMA model,

    .. math::

       w_t = (1 - L)^d\, (1 - L^s)^D\, y_t .

    The two factors commute, so the order of application does not change
    the result; the non-seasonal one is applied first.

    Args:
        y: The series, time along the first axis.
        d: Non-seasonal differencing order.
        capital_d: Seasonal differencing order :math:`D`.
        s: Seasonal period; read only when ``capital_d`` is positive.

    Returns:
        The differenced series, shorter by ``d + s * capital_d``. With both
        orders zero the input array itself is returned, not a copy.

    Raises:
        DimensionError: If the series is too short for the seasonal
            differencing.
        SpecificationError: If ``s`` is below one while ``capital_d`` is
            positive.
        NumericalError: If the series contains non-finite values and at
            least one order is positive.

    Note:
        An order that is zero skips its operator entirely, including the
        finiteness check, so a series passed with both orders zero is not
        validated here.

    See Also:
        * :func:`_difference` and :func:`_seasonal_difference` -- the two
          operators.
        * :class:`~cultivars_engine._internals._models._BoxJenkinsModel` --
          which differences the sample with it before building the
          objective.

    Example:
        A quadratic trend with period four: one ordinary and one seasonal
        difference leave a constant, and eight observations are consumed.

        >>> import numpy as np
        >>> y = np.arange(13.0) ** 2
        >>> _combined_difference(y, 1, 1, 4).tolist()
        [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]
        >>> same = _seasonal_difference(_difference(y, 1), 4, 1)
        >>> other = _difference(_seasonal_difference(y, 4, 1), 1)
        >>> bool(np.array_equal(same, other))
        True
        >>> _combined_difference(y, 0, 0, 4) is y
        True
    """
    w = y
    if d > 0:
        w = _difference(w, d)
    if capital_d > 0:
        w = _seasonal_difference(w, s, capital_d)
    return w


def _penalized_trend(
    y: npt.NDArray[np.float64], penalty: float, order: int
) -> npt.NDArray[np.float64]:
    r"""The smooth trend that solves a penalized least-squares problem.

    The trend minimizes

    .. math::

       \sum_{t=1}^{T} (y_t - \tau_t)^2
       + \lambda \sum_{t} (\Delta^m \tau_t)^2 ,

    a trade between fidelity to the data and smoothness of the trend,
    measured by its :math:`m`-th difference. The first-order condition is
    the linear system

    .. math::

       (I + \lambda D^\top D)\, \tau = y,

    with :math:`D` the :math:`(T - m) \times T` difference matrix, a
    symmetric positive-definite system of bandwidth :math:`m` solved in
    banded form at a cost linear in :math:`T`. Order two is the
    Hodrick-Prescott filter, a general order the Butterworth sine filter of
    Gomez (2001). Columns of a panel are filtered together.

    Args:
        y: ``(T,)`` or ``(T, k)`` data.
        penalty: The smoothing weight :math:`\lambda`, non-negative.
        order: Differences penalized :math:`m`, at least 1.

    Returns:
        The trend, with the shape of ``y``. The cycle is ``y`` minus it.

    Note:
        A polynomial of degree :math:`m - 1` has a zero :math:`m`-th
        difference, so it is its own trend at any penalty; as the penalty
        grows the trend of any series tends to its least-squares polynomial
        of that degree, and at a zero penalty it is the series. The
        residual is therefore orthogonal to polynomials of degree
        :math:`m - 1` for every penalty. Nothing is checked: a negative
        penalty makes the system indefinite and raises SciPy's
        ``LinAlgError``, and the end-point behaviour that makes the
        two-sided filter unsuitable for real-time use is a property of the
        problem, not of this solver.

    See Also:
        * :func:`_ols_detrend` -- the limit of an infinite penalty at
          orders one and two.
        * :class:`~cultivars.spectral.filters.HodrickPrescottFilter` and
          :class:`~cultivars.spectral.filters.ButterworthFilter` -- the
          public filters.

    References:
        Hodrick, R. J., & Prescott, E. C. (1997). Postwar U.S. business
        cycles: An empirical investigation. *Journal of Money, Credit and
        Banking*, 29(1), 1-16.

        Gomez, V. (2001). The use of Butterworth filters for trend and cycle
        estimation in economic time series. *Journal of Business & Economic
        Statistics*, 19(3), 365-373.

        Hamilton, J. D. (2018). Why you should never use the Hodrick-Prescott
        filter. *Review of Economics and Statistics*, 100(5), 831-843.

    Example:
        A straight line is its own Hodrick-Prescott trend:

        >>> import numpy as np
        >>> t = np.arange(50.0)
        >>> bool(np.allclose(_penalized_trend(2.0 + 0.5 * t, 1600.0, 2), 2.0 + 0.5 * t))
        True

        For a line with a cycle on it, the banded solve agrees with the
        dense normal equations, and the cycle left over has no mean and no
        linear trend:

        >>> y = 2.0 + 0.5 * t + np.sin(t)
        >>> trend = _penalized_trend(y, 1600.0, 2)
        >>> D = np.diff(np.eye(50), 2, axis=0)
        >>> bool(np.allclose(trend, np.linalg.solve(np.eye(50) + 1600.0 * D.T @ D, y)))
        True
        >>> cycle = y - trend
        >>> bool(abs(cycle.sum()) < 1e-8), bool(abs((cycle * t).sum()) < 1e-6)
        (True, True)
        >>> _penalized_trend(np.column_stack([y, y]), 100.0, 2).shape
        (50, 2)
    """
    n = y.shape[0]
    coefficients = np.array([1.0])
    for _ in range(order):
        coefficients = np.convolve(coefficients, [1.0, -1.0])
    rows = n - order
    upper = np.zeros((order + 1, n))
    index = np.arange(n)
    for k in range(order + 1):
        band = np.zeros(n)
        for m in range(order + 1 - k):
            valid = (index - m >= 0) & (index - m < rows)
            band += coefficients[m] * coefficients[m + k] * valid
        upper[order - k, k:] = penalty * band[: n - k]
    upper[order] += 1.0
    solution = solveh_banded(upper, y)
    return np.asarray(solution, dtype=np.float64).reshape(y.shape)


def _split_chains(chains: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Halve every chain, so ``(C, N)`` becomes ``(2C, N // 2)``.

    The split-chain diagnostics treat the two halves of each chain as
    separate chains. A chain that is still drifting has halves with
    different means, so comparing them detects non-stationarity *within* a
    chain, which a between-chain comparison misses when every chain drifts
    the same way, and it makes the comparison possible with a single
    chain.

    Args:
        chains: ``(C, N)`` draws, one chain per row.

    Returns:
        ``(2C, N // 2)`` draws: the first halves of all chains, in order,
        followed by the second halves. An odd trailing draw is dropped, so
        both halves have the same length.

    Note:
        The halves are views into slices of the input copied by the
        concatenation, so the result does not alias ``chains``. Fewer than
        two draws per chain returns an array with no columns.

    See Also:
        * :func:`_rank_normalize` -- the step that follows in the
          rank-normalized diagnostics.
        * :func:`~cultivars_engine._core._estimators._rhat` and
          :func:`~cultivars_engine._core._estimators._ess_bulk` -- the
          diagnostics that split first.
        * :func:`~cultivars.bayes.chains.rhat` -- the public function.

    References:
        Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C.
        (2021). Rank-normalization, folding, and localization: An improved
        :math:`\widehat{R}` for assessing convergence of MCMC. *Bayesian
        Analysis*, 16(2), 667-718.

    Example:
        One chain of nine draws becomes two of four, and two chains of four
        become four of two with the first halves leading:

        >>> import numpy as np
        >>> _split_chains(np.arange(9.0)[None, :]).tolist()
        [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
        >>> _split_chains(np.arange(8.0).reshape(2, 4)).tolist()
        [[0.0, 1.0], [4.0, 5.0], [2.0, 3.0], [6.0, 7.0]]
    """
    half = chains.shape[1] // 2
    return np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)


def _rank_normalize(chains: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Replace every draw by the normal score of its rank among all draws.

    With :math:`r` the rank of a draw among all :math:`S` draws pooled
    across chains, its score is

    .. math::

       z = \Phi^{-1}\!\Bigl(\frac{r - 3/8}{S + 1/4}\Bigr),

    the Blom offset before the normal quantile, which keeps the scores
    finite at both extremes. Ties are given their average rank. The
    transform is monotone, so it preserves the ordering and the dependence
    structure of the draws while replacing their marginal distribution by
    a normal one; a convergence diagnostic computed on the scores is then
    well defined for a posterior with heavy tails or no finite variance,
    where the same diagnostic on the raw draws is not.

    Args:
        chains: Draws of any shape, usually ``(C, N)``.

    Returns:
        The normal scores, same shape.

    Note:
        The ranks are pooled, not computed within each chain, so chains
        located in different places keep different scores, which is what
        the diagnostic is meant to see. The scores of a full sample are
        symmetric about zero.

    See Also:
        * :func:`_split_chains` -- the step that precedes it.
        * :func:`~cultivars_engine._core._estimators._rhat` and
          :func:`~cultivars_engine._core._estimators._ess_bulk` -- which
          are computed on the scores.

    References:
        Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C.
        (2021). Rank-normalization, folding, and localization: An improved
        :math:`\widehat{R}` for assessing convergence of MCMC. *Bayesian
        Analysis*, 16(2), 667-718.

        Blom, G. (1958). *Statistical Estimates and Transformed
        Beta-Variables*. Wiley.

    Example:
        Four distinct draws get four symmetric scores, whatever their
        spacing, and tied draws share one:

        >>> import numpy as np
        >>> _rank_normalize(np.array([[1.0, 2.0, 3.0, 4.0]])).round(4).tolist()
        [[-1.0491, -0.2993, 0.2993, 1.0491]]
        >>> _rank_normalize(np.array([[5.0, 1.0], [3.0, 900.0]])).round(4).tolist()
        [[0.2993, -1.0491], [-0.2993, 1.0491]]
        >>> _rank_normalize(np.array([[1.0, 1.0, 3.0]])).round(4).tolist()
        [[-0.3957, -0.3957, 0.8694]]
    """
    ranks = rankdata(chains, method="average", axis=None).reshape(chains.shape)
    size = chains.size
    return np.asarray(norm.ppf((ranks - 0.375) / (size + 0.25)), dtype=np.float64)


def _gls_detrend(y: npt.NDArray[np.float64], trend: str, c_bar: float) -> npt.NDArray[np.float64]:
    r"""Elliott-Rothenberg-Stock GLS detrending under a local alternative.

    A unit-root test has little power against a root close to one when the
    deterministic terms are estimated by ordinary least squares. Estimating
    them instead under the local alternative
    :math:`\bar\alpha = 1 + \bar c / T` recovers most of it. The series and
    the deterministic terms :math:`z_t` are quasi-differenced,

    .. math::

       \tilde y_1 = y_1, \quad \tilde y_t = y_t - \bar\alpha\, y_{t-1},
       \qquad
       \tilde z_1 = z_1, \quad \tilde z_t = z_t - \bar\alpha\, z_{t-1},

    the deterministic coefficients estimated by least squares on the
    quasi-differenced pair, and the fitted deterministic part removed from
    the *levels*:

    .. math::

       y^d_t = y_t - z_t^\top \hat\delta .

    Args:
        y: ``(T,)`` series.
        trend: ``"c"`` for a constant or ``"ct"`` for a constant and a
            linear trend.
        c_bar: The local-to-unity constant :math:`\bar c`, negative. The
            values at which the asymptotic power envelope is tangent at
            one half are :math:`-7` for ``"c"`` and :math:`-13.5` for
            ``"ct"``.

    Returns:
        The detrended ``(T,)`` series, to which a Dickey-Fuller regression
        without deterministic terms is then applied.

    Note:
        ``trend`` is not validated: any value other than ``"c"``, including
        ``"n"``, is treated as ``"ct"``. A series that is exactly the
        deterministic terms is removed entirely.

    See Also:
        * :func:`_ols_detrend` -- the least-squares fit this replaces.
        * :data:`~cultivars_engine._core._mappings._GLS_DETREND_C` -- the
          constants by trend.
        * :func:`~cultivars.diagnostics.unit_roots.dfgls` and
          :func:`~cultivars.diagnostics.unit_roots.ng_perron` -- the tests
          built on it.

    References:
        Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient tests
        for an autoregressive unit root. *Econometrica*, 64(4), 813-836.

    Example:
        A pure linear trend is removed exactly, and with a constant only
        the first observation is the anchor:

        >>> import numpy as np
        >>> y = np.arange(1.0, 11.0)
        >>> bool(np.abs(_gls_detrend(y, "ct", -13.5)).max() < 1e-8)
        True
        >>> walk = np.cumsum(np.random.default_rng(0).standard_normal(200))
        >>> detrended = _gls_detrend(walk, "c", -7.0)
        >>> bool(np.allclose(np.diff(detrended), np.diff(walk)))
        True
        >>> bool(abs(detrended.mean()) > 1e-6)
        True
    """
    nobs = y.shape[0]
    alpha = 1.0 + c_bar / nobs
    z = (
        np.ones((nobs, 1))
        if trend == "c"
        else np.column_stack([np.ones(nobs), np.arange(1, nobs + 1, dtype=np.float64)])
    )
    y_q = np.concatenate([[y[0]], y[1:] - alpha * y[:-1]])
    z_q = np.vstack([z[:1], z[1:] - alpha * z[:-1]])
    coef, _, _, _ = np.linalg.lstsq(z_q, y_q, rcond=None)
    return np.asarray(y - z @ coef, dtype=np.float64)


def _ols_detrend(panel: npt.NDArray[np.float64], trend: str) -> npt.NDArray[np.float64]:
    r"""Remove the least-squares fit of the deterministic terms from every column.

    Each column is regressed on the deterministic block
    :math:`d_t = (1, t)^\top`, truncated to the terms the trend code asks
    for, and replaced by its residual,

    .. math::

       \hat u_t = y_t - d_t^\top (D^\top D)^{-1} D^\top y .

    With a constant the columns are demeaned, and with a trend they are
    also orthogonal to time. A spectrum estimated without this step puts
    the mean and the trend of the series into its lowest frequencies.

    Args:
        panel: ``(T, k)`` data; a ``(T,)`` series is accepted as well.
        trend: ``"n"`` (unchanged), ``"c"`` (demean) or ``"ct"`` (linear
            detrend).

    Returns:
        The residual panel, shape preserved. For ``"n"`` the input array
        itself is returned, not a copy.

    Raises:
        SpecificationError: If ``trend`` is not one of the three codes.

    Note:
        The data are not checked for finiteness, so a missing value turns
        its whole column into ``nan``.

    See Also:
        * :func:`_gls_detrend` -- the quasi-differenced fit used by the
          efficient unit-root tests.
        * :func:`_penalized_trend` -- a smooth trend in place of a
          polynomial one.
        * :func:`~cultivars_engine._core._matrices._deterministic_columns`
          -- the regressors.
        * :class:`~cultivars.spectral.periodogram.WelchSpectrum` -- one of
          the spectrum estimators that detrend first.

    Example:
        A line is removed entirely, and demeaning leaves the slope:

        >>> import numpy as np
        >>> t = np.arange(10.0)
        >>> bool(np.allclose(_ols_detrend((1.0 + 2.0 * t)[:, None], "ct"), 0.0))
        True
        >>> demeaned = _ols_detrend((1.0 + 2.0 * t)[:, None], "c")
        >>> demeaned[:3, 0].round(6).tolist(), bool(abs(demeaned.sum()) < 1e-10)
        ([-9.0, -7.0, -5.0], True)
        >>> panel = np.column_stack([t, t**2])
        >>> _ols_detrend(panel, "n") is panel
        True
    """
    if trend == "n":
        return panel
    design = _deterministic_columns(trend, panel.shape[0])
    beta, _, _, _ = np.linalg.lstsq(design, panel, rcond=None)
    return np.asarray(panel - design @ beta, dtype=np.float64)
