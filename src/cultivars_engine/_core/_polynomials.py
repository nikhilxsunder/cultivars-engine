# filepath: /src/cultivars_engine/_core/_polynomials.py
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
r"""Weighting kernels: seasonal lag polynomials, aggregation and MIDAS weights, curve loadings.

Several models in the package reach their data through a short vector of
weights that a few parameters determine, and this module holds the maps
from the parameters to the weights. A seasonal ARMA model multiplies two
lag polynomials,

.. math::

   \phi(L)\, \Phi(L^s)\, y_t = \theta(L)\, \Theta(L^s)\, \varepsilon_t,

and is filtered, simulated and tested for stationarity through the
single expanded polynomial on each side. A mixed-frequency model
observes a low-frequency series as a weighted sum of a latent
high-frequency path, and a MIDAS regression compresses a long
high-frequency lag window into one regressor with exponential Almon
weights,

.. math::

   w_j(\theta) = \frac{\exp(\theta_1 j + \theta_2 j^2)}
                      {\sum_{i=1}^{K} \exp(\theta_1 i + \theta_2 i^2)},
   \qquad j = 1, \dots, K .

A yield curve is three factors read through the Nelson-Siegel loadings,
a functional series is its least-squares coordinates in a basis, and a
global model averages each variable across the other units.

Two commitments shape the module. First, the conventions are fixed here
and nowhere else. An autoregressive polynomial is
:math:`1 - \phi_1 L - \cdots` and a moving-average polynomial is
:math:`1 + \theta_1 L + \cdots`, so the two expansion functions differ
only in sign; every weight vector over sub-periods runs newest first;
and the weights of a flow and of a MIDAS window sum to one, so that the
scale of a regressor lives in its coefficient and not in the kernel.
Second, a weight vector is always a deterministic function of its
arguments. Nothing here estimates, draws or holds state, which is what
lets an objective call these maps inside an optimizer loop and a result
call them again afterwards and obtain the same numbers.

Layout. :func:`_expand_ar` and :func:`_expand_ma` compose the seasonal
polynomials. :func:`_aggregation_weights`, :func:`_midas_weights` and
:func:`_midas_windows` serve the mixed-frequency models, the first for
the state-space form and the other two for the regression form.
:func:`_nelson_siegel_loadings` and :func:`_projection_scores` serve the
term-structure and functional models. :func:`_star_variables` builds
the foreign aggregates of a global system; its matrix counterpart is
:func:`~cultivars_engine._core._matrices._link_matrix`. The frequency
codes are :data:`~cultivars_engine.typing.Frequency`.

References:
    Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M.
    (2015). *Time Series Analysis: Forecasting and Control*, 5th ed.
    Wiley.

    Ghysels, E., Santa-Clara, P., & Valkanov, R. (2004). The MIDAS touch:
    Mixed data sampling regression models. CIRANO Working Paper 2004s-20.

    Mariano, R. S., & Murasawa, Y. (2003). A new coincident index of business
    cycles based on monthly and quarterly series. *Journal of Applied
    Econometrics*, 18(4), 427-443.

    Nelson, C. R., & Siegel, A. F. (1987). Parsimonious modeling of yield
    curves. *Journal of Business*, 60(4), 473-489.

    Pesaran, M. H., Schuermann, T., & Weiner, S. M. (2004). Modeling
    regional interdependencies using a global error-correcting
    macroeconometric model. *Journal of Business & Economic Statistics*,
    22(2), 129-162.

Example:
    One kernel of each kind. A quarterly seasonal autoregression expands
    to five lags with a cross term at lag five; a MIDAS window with a
    negative quadratic term puts most of its weight on the latest
    sub-period; and a yield curve built from three factors is recovered
    from its Nelson-Siegel loadings by projection:

    >>> import numpy as np
    >>> (_expand_ar(np.array([0.5]), np.array([0.4]), 4) + 0.0).round(3).tolist()
    [0.5, 0.0, 0.0, 0.4, -0.2]
    >>> weights = _midas_weights([0.0, -0.5], 4)
    >>> round(float(weights.sum()), 12), bool(weights[0] > 0.8)
    (1.0, True)
    >>> maturities = np.array([0.25, 1.0, 2.0, 5.0, 10.0, 30.0])
    >>> loadings = _nelson_siegel_loadings(maturities, 0.6)
    >>> factors = np.array([[5.0, -2.0, 1.0]])
    >>> _projection_scores(factors @ loadings.T, loadings).round(8).tolist()
    [[5.0, -2.0, 1.0]]
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import get_args

import numpy as np
import numpy.typing as npt

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._types import Frequency

__all__ = [
    "_aggregation_weights",
    "_expand_ar",
    "_expand_ma",
    "_midas_weights",
    "_midas_windows",
    "_nelson_siegel_loadings",
    "_projection_scores",
    "_star_variables",
]


def _expand_ar(
    ar: npt.NDArray[np.float64], seasonal_ar: npt.NDArray[np.float64], period: int
) -> npt.NDArray[np.float64]:
    r"""Expand the seasonal autoregressive product into one coefficient vector.

    The multiplicative seasonal polynomial is

    .. math::

       \phi(L)\, \Phi(L^s)
       = \Bigl(1 - \sum_{i=1}^{p} \phi_i L^i\Bigr)
         \Bigl(1 - \sum_{j=1}^{P} \Phi_j L^{s j}\Bigr)
       = 1 - \sum_{m=1}^{p + sP} \phi^*_m L^m ,

    and the function returns the :math:`\phi^*_m`. A seasonal model's
    stationarity is governed by the composed polynomial, not by either
    factor alone, so this is what the stationarity check must be applied
    to; it is also the lag vector the state-space form and the simulator
    run on. The product introduces cross terms: :math:`\phi_i \Phi_j` enters
    at lag :math:`i + s j` with a minus sign.

    Args:
        ar: Non-seasonal coefficients :math:`\phi_1, \dots, \phi_p`.
        seasonal_ar: Seasonal coefficients :math:`\Phi_1, \dots, \Phi_P`;
            empty for a non-seasonal model.
        period: The seasonal period :math:`s`.

    Returns:
        The expanded coefficients, of length ``p + s * P``. With no seasonal
        term it is a copy of ``ar``.

    Raises:
        SpecificationError: If seasonal terms are present but ``period`` is
            below one.

    Note:
        ``period`` is read only when ``seasonal_ar`` is non-empty, so a
        non-seasonal model may pass zero. Exact zeros in the result can
        carry a negative sign, which is harmless in arithmetic and shows
        when the array is printed.

    See Also:
        * :func:`_expand_ma` -- the same product with the moving-average
          sign convention.
        * :func:`~cultivars_engine._core._matrices._companion_matrix` --
          whose eigenvalues, taken on the expanded vector, decide
          stationarity.
        * :class:`~cultivars_engine._internals._objectives._BoxJenkinsObjective`
          -- which builds the state space from the expanded polynomials.
        * :class:`~cultivars.univariate.box_jenkins.ARMAResult` -- which
          tests and simulates through them.

    References:
        Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M.
        (2015). *Time Series Analysis: Forecasting and Control*, 5th ed.
        Wiley.

    Example:
        :math:`(1 - 0.5 L)(1 - 0.4 L^4)` has the cross term
        :math:`+0.2 L^5`, so the coefficient at lag five is :math:`-0.2`.
        The roots of the product are the roots of the factors, so its
        largest companion root is that of the seasonal factor,
        :math:`0.4^{1/4}`:

        >>> import numpy as np
        >>> from cultivars_engine._core._matrices import _companion_spectral_radius
        >>> expanded = _expand_ar(np.array([0.5]), np.array([0.4]), 4)
        >>> (expanded + 0.0).round(3).tolist()
        [0.5, 0.0, 0.0, 0.4, -0.2]
        >>> radius = _companion_spectral_radius(expanded.reshape(-1, 1, 1))
        >>> bool(np.isclose(radius, 0.4**0.25))
        True
        >>> _expand_ar(np.array([0.5, 0.2]), np.zeros(0), 0).tolist()
        [0.5, 0.2]
        >>> _expand_ar(np.array([0.5]), np.array([0.4]), 0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: seasonal period must be >= 1 to expand ...
    """
    poly = np.concatenate(([1.0], -np.asarray(ar, dtype=np.float64)))
    if seasonal_ar.size:
        if period < 1:
            raise SpecificationError(
                f"seasonal period must be >= 1 to expand a seasonal polynomial; got {period}."
            )
        seasonal = np.zeros(period * seasonal_ar.size + 1, dtype=np.float64)
        seasonal[0] = 1.0
        for i, value in enumerate(seasonal_ar, start=1):
            seasonal[period * i] = -value
        poly = np.convolve(poly, seasonal)
    return -poly[1:]


def _expand_ma(
    ma: npt.NDArray[np.float64], seasonal_ma: npt.NDArray[np.float64], period: int
) -> npt.NDArray[np.float64]:
    r"""Expand the seasonal moving-average product into one coefficient vector.

    The moving-average counterpart of :func:`_expand_ar`, with the sign
    convention of a moving-average polynomial:

    .. math::

       \theta(L)\, \Theta(L^s)
       = \Bigl(1 + \sum_{i=1}^{q} \theta_i L^i\Bigr)
         \Bigl(1 + \sum_{j=1}^{Q} \Theta_j L^{s j}\Bigr)
       = 1 + \sum_{m=1}^{q + sQ} \theta^*_m L^m .

    The cross term :math:`\theta_i \Theta_j` enters at lag :math:`i + s j`
    with a plus sign. Invertibility is a property of the expanded
    polynomial, for the reason stationarity is on the other side.

    Args:
        ma: Non-seasonal coefficients :math:`\theta_1, \dots, \theta_q`.
        seasonal_ma: Seasonal coefficients :math:`\Theta_1, \dots,
            \Theta_Q`; empty for a non-seasonal model.
        period: The seasonal period :math:`s`.

    Returns:
        The expanded coefficients, of length ``q + s * Q``. With no seasonal
        term it is a copy of ``ma``.

    Raises:
        SpecificationError: If seasonal terms are present but ``period`` is
            below one.

    Note:
        An invertibility test through a companion matrix reads its argument
        with the autoregressive sign, so the expanded vector is negated
        before it is passed; see
        :meth:`~cultivars_engine._internals._assessments._StabilityAssessment.is_invertible`.

    See Also:
        * :func:`_expand_ar` -- the autoregressive side.
        * :class:`~cultivars_engine._internals._objectives._BoxJenkinsObjective`
          -- which builds the state space from the expanded polynomials.
        * :class:`~cultivars.univariate.box_jenkins.ARMAResult` -- which
          tests invertibility and simulates through them.

    References:
        Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M.
        (2015). *Time Series Analysis: Forecasting and Control*, 5th ed.
        Wiley.

    Example:
        The same factors as the autoregressive example, with every sign
        positive:

        >>> import numpy as np
        >>> _expand_ma(np.array([0.5]), np.array([0.4]), 4).round(3).tolist()
        [0.5, 0.0, 0.0, 0.4, 0.2]

        The expansion is the polynomial product, so it agrees with a
        convolution of the two coefficient sequences:

        >>> seasonal = np.array([1.0, 0.0, 0.0, 0.0, 0.4])
        >>> product = np.convolve(np.array([1.0, 0.5]), seasonal)
        >>> bool(np.allclose(product[1:], _expand_ma(np.array([0.5]), np.array([0.4]), 4)))
        True
    """
    poly = np.concatenate(([1.0], np.asarray(ma, dtype=np.float64)))
    if seasonal_ma.size:
        if period < 1:
            raise SpecificationError(
                f"seasonal period must be >= 1 to expand a seasonal polynomial; got {period}."
            )
        seasonal = np.zeros(period * seasonal_ma.size + 1, dtype=np.float64)
        seasonal[0] = 1.0
        for i, value in enumerate(seasonal_ma, start=1):
            seasonal[period * i] = value
        poly = np.convolve(poly, seasonal)
    return poly[1:]


def _star_variables(
    panel: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    unit_of_column: Sequence[int],
    variable_of_column: Sequence[int],
) -> tuple[npt.NDArray[np.float64], ...]:
    r"""Build each unit's foreign aggregates from the global panel.

    For unit :math:`i` and each variable it carries, the star series is

    .. math::

       x^*_{it} = \sum_{j} w_{ij}\, x_{jt},

    the weighted average of *that same variable* across the other units, so
    the construction needs to know which global column is which variable as
    well as which unit owns it. A unit that lacks a variable some other unit
    has simply does not get a star series for it, which is the ordinary
    situation once the sample spans economies with different data.

    Args:
        panel: The ``(nobs, k)`` global panel, all units side by side.
        weights: A validated ``(n_units, n_units)`` matrix; ``weights[i, j]``
            is the weight unit ``i`` places on unit ``j``.
        unit_of_column: Owning unit index for each global column.
        variable_of_column: Variable identity for each global column, shared
            across units so that like is averaged with like.

    Returns:
        One ``(nobs, k_i)`` array per unit, columns in the same order as that
        unit's own columns appear in the panel.

    Raises:
        DimensionError: If the label sequences do not match the panel width.

    Note:
        The weights are used as given. When a unit lacks a variable, the
        weights of the units that have it are not renormalized, so that star
        series is a weighted sum with total weight below one. The weight
        matrix itself is not validated here. Nothing in either distribution
        calls this function at present: the global solver works through the
        link matrices, which encode the same sums as rows.

    See Also:
        * :func:`~cultivars_engine._core._matrices._link_matrix` -- the
          matrix :math:`W_i` whose star rows applied to the global vector
          give exactly these series.
        * :class:`~cultivars.multivariate.reduced_form.closed_global.GVAR`
          -- the public model.

    References:
        Pesaran, M. H., Schuermann, T., & Weiner, S. M. (2004). Modeling
        regional interdependencies using a global error-correcting
        macroeconometric model. *Journal of Business & Economic Statistics*,
        22(2), 129-162.

    Example:
        Three units, each with one variable. The star series of unit 0 is
        the weighted sum of the other two columns:

        >>> import numpy as np
        >>> panel = np.array([[1.0, 2.0, 4.0], [2.0, 0.0, 8.0]])
        >>> weights = np.array([[0.0, 0.5, 0.5], [0.8, 0.0, 0.2], [0.3, 0.7, 0.0]])
        >>> stars = _star_variables(
        ...     panel, weights, unit_of_column=(0, 1, 2), variable_of_column=(0, 0, 0)
        ... )
        >>> [star.shape for star in stars], stars[0][:, 0].tolist()
        ([(2, 1), (2, 1), (2, 1)], [3.0, 4.0])
        >>> _star_variables(
        ...     panel, weights, unit_of_column=(0, 1), variable_of_column=(0, 0, 0)
        ... )  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: unit_of_column and variable_of_column must ...
    """
    data = np.asarray(panel, dtype=np.float64)
    matrix = np.asarray(weights, dtype=np.float64)
    width = data.shape[1]
    owners = tuple(int(u) for u in unit_of_column)
    kinds = tuple(int(v) for v in variable_of_column)
    if len(owners) != width or len(kinds) != width:
        raise DimensionError(
            f"unit_of_column and variable_of_column must each have one entry per global "
            f"column ({width}); got {len(owners)} and {len(kinds)}."
        )
    out: list[npt.NDArray[np.float64]] = []
    for unit in range(matrix.shape[0]):
        own = [c for c in range(width) if owners[c] == unit]
        block = np.zeros((data.shape[0], len(own)), dtype=np.float64)
        for position, column in enumerate(own):
            for source in range(width):
                if kinds[source] == kinds[column]:
                    block[:, position] += matrix[unit, owners[source]] * data[:, source]
        out.append(block)
    return tuple(out)


def _aggregation_weights(
    kind: Frequency, period: int, *, weights: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    r"""Sub-period weights a single low-frequency reading places on the latent path.

    A series observed once every :math:`m` sub-periods is a linear function
    of the latent high-frequency path,

    .. math::

       y^{L}_t = \sum_{j=0}^{m-1} \omega_j\, x_{t-j},

    and the kind of series decides the weights: a stock, or a series that
    is observed every sub-period, reads the latest value, and a flow
    averages the :math:`m` sub-periods. The weights are what the
    measurement equation of a mixed-frequency state space places on the
    stacked state.

    Args:
        kind: One of :data:`~cultivars_engine.typing.Frequency`. ``"high"``
            and ``"stock"`` observe the latest sub-period; ``"flow"``
            averages the ``period`` sub-periods.
        period: Sub-periods per low-frequency period :math:`m`, at least
            one.
        weights: Explicit weights, newest sub-period first, which replace
            the default for any kind. They are returned as given, without
            normalization.

    Returns:
        A vector of length ``period``, newest sub-period first.

    Raises:
        SpecificationError: If the kind or period is unrecognized, or
            explicit weights do not have exactly ``period`` entries or are
            not finite.

    Note:
        The window is one low-frequency period long. A series in
        log-differences aggregates with the Mariano-Murasawa triangular
        weights, which span :math:`2m - 1` sub-periods
        (:math:`\tfrac13, \tfrac23, 1, \tfrac23, \tfrac13` for months in a
        quarter); a vector of that length is refused here, so that case
        cannot be expressed through ``weights`` and the default simple
        average of a flow is not a substitute for it, because summing
        growth rates is not averaging levels.

    See Also:
        * :func:`_midas_weights` -- the parametric weights of the regression
          approach to the same problem.
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- whose ``mixed_frequency_state_space`` writes these weights into
          the design matrix.
        * :class:`~cultivars.multivariate.reduced_form.mixed_frequency.MFVAR`
          -- the public model.

    References:
        Mariano, R. S., & Murasawa, Y. (2003). A new coincident index of business
        cycles based on monthly and quarterly series. *Journal of Applied
        Econometrics*, 18(4), 427-443.

    Example:
        >>> _aggregation_weights("flow", 3)
        array([0.33333333, 0.33333333, 0.33333333])
        >>> _aggregation_weights("stock", 3)
        array([1., 0., 0.])
        >>> _aggregation_weights("flow", 3, weights=[0.5, 0.3, 0.2]).tolist()
        [0.5, 0.3, 0.2]

        The triangular weights of a quarterly growth rate have five entries
        and are refused:

        >>> triangular = [1 / 3, 2 / 3, 1.0, 2 / 3, 1 / 3]
        >>> _aggregation_weights("flow", 3, weights=triangular)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: weights must have one entry per ...
        >>> _aggregation_weights("monthly", 3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: kind must be one of ('high', 'stock', ...
    """
    options = get_args(Frequency.__value__)
    if kind not in options:
        raise SpecificationError(f"kind must be one of {options}; got {kind!r}.")
    if period < 1:
        raise SpecificationError(f"period must be at least 1; got {period}.")
    if weights is not None:
        supplied = np.asarray(weights, dtype=np.float64).ravel()
        if supplied.shape != (period,):
            raise SpecificationError(
                f"weights must have one entry per sub-period ({period}); got {supplied.shape}."
            )
        if not np.all(np.isfinite(supplied)):
            raise SpecificationError("weights must be finite.")
        return supplied
    out = np.zeros(period, dtype=np.float64)
    if kind == "flow":
        out[:] = 1.0 / period
    else:
        out[0] = 1.0
    return out


def _midas_weights(theta: npt.ArrayLike, lags: int) -> npt.NDArray[np.float64]:
    r"""Normalized exponential Almon weights, most recent sub-period first.

    The two-parameter family of Ghysels, Santa-Clara, and Valkanov,

    .. math::

       w_j(\theta) = \frac{\exp(\theta_1 j + \theta_2 j^2)}
                          {\sum_{i=1}^{K} \exp(\theta_1 i + \theta_2 i^2)},
       \qquad j = 1, \dots, K,

    normalized to sum to one so that the scale of the regressor lives in its
    slope coefficient rather than in the polynomial. Two parameters are
    enough to give flat weights (:math:`\theta = 0`), geometrically
    declining ones (:math:`\theta_2 = 0`, :math:`\theta_1 < 0`), and a hump
    (:math:`\theta_1 > 0 > \theta_2`), which is why a window of sixty daily
    lags can be estimated with two numbers. The exponent is shifted by its
    maximum before exponentiating, so the normalization is exact for any
    finite parameters and no clipping is needed.

    Args:
        theta: The two polynomial parameters :math:`(\theta_1, \theta_2)`.
        lags: Window length :math:`K` in sub-periods, at least one.

    Returns:
        Weights of length ``lags`` summing to one, weight on the most recent
        sub-period first. Every weight is non-negative.

    Raises:
        SpecificationError: If ``theta`` does not hold exactly two finite
            values, or ``lags`` is less than one.

    Note:
        The slope and the weights are identified separately only when the
        slope is not zero: at a zero slope the likelihood is flat in
        :math:`\theta`. Extreme parameters concentrate the whole weight on
        one lag, to machine precision, without overflow.

    See Also:
        * :func:`_midas_windows` -- the lag windows these weights compress.
        * :func:`_aggregation_weights` -- fixed weights, for the state-space
          treatment of the same data.
        * :class:`~cultivars_engine._internals._objectives._MidasProfileObjective`
          -- which profiles the regression over :math:`\theta`.
        * :class:`~cultivars.multivariate.reduced_form.mixed_frequency.MIDASVAR`
          -- the public model.

    References:
        Ghysels, E., Santa-Clara, P., & Valkanov, R. (2004). The MIDAS touch:
        Mixed data sampling regression models. CIRANO Working Paper 2004s-20.

        Ghysels, E., Sinko, A., & Valkanov, R. (2007). MIDAS regressions: Further
        results and new directions. *Econometric Reviews*, 26(1), 53-90.

    Example:
        Zero parameters give equal weights and a negative quadratic term a
        monotone decline:

        >>> import numpy as np
        >>> _midas_weights([0.0, 0.0], 3)
        array([0.33333333, 0.33333333, 0.33333333])
        >>> w = _midas_weights([0.0, -0.5], 4)
        >>> bool(w[0] > w[1] > w[2] > w[3]), round(float(w.sum()), 12)
        (True, 1.0)

        A parameter that would overflow a plain exponential is handled, and
        the weight collapses onto one lag:

        >>> _midas_weights([500.0, -1.0], 6).round(6).tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        >>> _midas_weights([0.0, 0.0, 0.0], 3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: theta must hold exactly two parameters ...
    """
    if lags < 1:
        raise SpecificationError(f"lags must be at least 1; got {lags}.")
    values = np.asarray(theta, dtype=np.float64).ravel()
    if values.shape[0] != 2:
        raise SpecificationError(
            f"theta must hold exactly two parameters (theta_1, theta_2); got {values.shape[0]}."
        )
    if not np.all(np.isfinite(values)):
        raise SpecificationError("theta must be finite.")
    j = np.arange(1, lags + 1, dtype=np.float64)
    exponent = values[0] * j + values[1] * j**2
    weights = np.exp(exponent - exponent.max())
    return weights / weights.sum()


def _midas_windows(
    exog_high: npt.NDArray[np.float64], *, nobs: int, period: int, lags: int, start: int
) -> npt.NDArray[np.float64]:
    """Stack the high-frequency history behind each low-frequency row.

    Low-frequency period :math:`t` ends at high-frequency index
    :math:`(t + 1) m - 1`, with :math:`m` sub-periods per period, and the
    window behind it is the ``lags`` readings up to and including that
    index, newest first. A MIDAS regressor is this window contracted with
    :func:`_midas_weights` along its second axis.

    Args:
        exog_high: ``(nobs * period, m)`` high-frequency panel,
            chronological.
        nobs: Number of low-frequency periods the panel spans.
        period: Sub-periods per low-frequency period.
        lags: Window length in sub-periods. It may exceed ``period``, in
            which case the window reaches into earlier low-frequency
            periods.
        start: First low-frequency row to keep. The caller guarantees the
            window behind it does not reach before the sample.

    Returns:
        A ``(nobs - start, lags, m)`` array whose ``[t, j]`` entry is the
        ``j``-th most recent sub-period reading at the end of low-frequency
        period ``start + t``.

    Note:
        Nothing is checked. If the window behind ``start`` reaches before
        the first observation, the negative indices wrap around and the
        window silently takes values from the end of the sample. The
        smallest safe ``start`` is ``ceil(lags / period) - 1``.

    See Also:
        * :func:`_midas_weights` -- the weights applied along the window.
        * :class:`~cultivars.multivariate.reduced_form.mixed_frequency.MIDASVAR`
          -- which builds its design and its forecasts from these windows.

    Example:
        Four quarters of monthly data and a window of four months. The
        first quarter has only three months behind it, so the rows start at
        the second:

        >>> import numpy as np
        >>> months = np.arange(12.0).reshape(12, 1)
        >>> windows = _midas_windows(months, nobs=4, period=3, lags=4, start=1)
        >>> windows.shape, windows[:, :, 0].tolist()
        ((3, 4, 1), [[5.0, 4.0, 3.0, 2.0], [8.0, 7.0, 6.0, 5.0], [11.0, 10.0, 9.0, 8.0]])

        Contracted with flat weights it is the trailing four-month mean:

        >>> (windows[:, :, 0] @ _midas_weights([0.0, 0.0], 4)).tolist()
        [3.5, 6.5, 9.5]
    """
    ends = (np.arange(start, nobs) + 1) * period - 1
    idx = ends[:, np.newaxis] - np.arange(lags)[np.newaxis, :]
    return exog_high[idx]


def _nelson_siegel_loadings(grid: npt.NDArray[np.float64], decay: float) -> npt.NDArray[np.float64]:
    r"""The level, slope, and curvature loadings at one decay.

    The Nelson-Siegel curve at maturity :math:`\tau` is

    .. math::

       y(\tau) = \beta_1
       + \beta_2\, \frac{1 - e^{-\lambda \tau}}{\lambda \tau}
       + \beta_3 \Bigl( \frac{1 - e^{-\lambda \tau}}{\lambda \tau}
                        - e^{-\lambda \tau} \Bigr),

    and the function returns the three loadings on a grid of maturities.
    The first is constant, so :math:`\beta_1` moves every yield together
    and is the long end of the curve. The second falls from one to zero, so
    :math:`\beta_2` is the short rate relative to the long. The third is
    zero at both ends and peaks where :math:`\lambda \tau \approx 1.79`, so
    :math:`\beta_3` bends the middle; the decay is therefore a statement
    about *where* the curvature sits, and Diebold and Li's
    :math:`\lambda = 0.0609` on maturities in months puts it near thirty.

    Args:
        grid: ``(n_points,)`` maturities, strictly positive, in any unit.
        decay: The exponential decay rate :math:`\lambda`, in the reciprocal
            of that unit.

    Returns:
        An ``(n_points, 3)`` matrix; columns are level ``1``, slope
        :math:`(1 - e^{-\lambda\tau}) / (\lambda\tau)`, and curvature
        :math:`(1 - e^{-\lambda\tau}) / (\lambda\tau) - e^{-\lambda\tau}`.

    Note:
        Neither argument is checked. Where :math:`\lambda \tau` is at or
        below :math:`10^{-10}` the slope loading is set to its limit of
        one, so a zero maturity or a zero decay returns ``(1, 1, 0)`` and
        not a division by zero. At a zero decay the slope column equals the
        level column and the curvature column vanishes, so the three
        factors are no longer distinguishable; a large decay has the same
        effect on the last two columns at long maturities.

    See Also:
        * :func:`_projection_scores` -- the factors of an observed curve
          given these loadings.
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- whose ``_from_nelson_siegel_system`` uses the loadings as the
          design of a state space.
        * :class:`~cultivars.multivariate.reduced_form.term_structure.DynamicNelsonSiegel`
          -- the public model.

    References:
        Nelson, C. R., & Siegel, A. F. (1987). Parsimonious modeling of yield
        curves. *Journal of Business*, 60(4), 473-489.

        Diebold, F. X., & Li, C. (2006). Forecasting the term structure of
        government bond yields. *Journal of Econometrics*, 130(2), 337-364.

    Example:
        At a short maturity the slope loading is near one and the curvature
        near zero, and at a long one both have decayed:

        >>> import numpy as np
        >>> loadings = _nelson_siegel_loadings(np.array([0.25, 2.0, 30.0]), 0.6)
        >>> loadings.round(4).tolist()
        [[1.0, 0.9286, 0.0679], [1.0, 0.5823, 0.2811], [1.0, 0.0556, 0.0556]]

        With Diebold and Li's decay the curvature loading peaks just short
        of thirty months:

        >>> months = np.linspace(0.01, 120.0, 12000)
        >>> curvature = _nelson_siegel_loadings(months, 0.0609)[:, 2]
        >>> peak = float(months[curvature.argmax()])
        >>> bool(29.0 < peak < 30.0), bool(abs(0.0609 * peak - 1.793) < 0.01)
        (True, True)
        >>> _nelson_siegel_loadings(np.array([0.0]), 0.6).tolist()
        [[1.0, 1.0, 0.0]]
    """
    x = decay * grid
    slope = np.where(x > 1e-10, (1.0 - np.exp(-x)) / np.where(x > 1e-10, x, 1.0), 1.0)
    curvature = slope - np.exp(-x)
    return np.column_stack([np.ones_like(grid), slope, curvature])


def _projection_scores(
    curves: npt.NDArray[np.float64], basis: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Least-squares coordinates of each curve in a basis.

    Each row of the panel is a curve observed on a grid, and its scores are
    the coefficients of the basis functions that fit it best in the
    least-squares sense on that grid,

    .. math::

       \hat{s}_t = (B^\top B)^{-1} B^\top c_t,

    with :math:`B` the basis evaluated at the grid points. The scores are
    the low-dimensional series a functional model then treats as a vector
    autoregression.

    Args:
        curves: The ``(nobs, n_points)`` panel, one curve per row.
        basis: The ``(n_points, r)`` basis matrix, one function per column.

    Returns:
        The ``(nobs, r)`` score panel.

    Raises:
        NumericalError: If the basis is rank-deficient on this grid.

    Note:
        The fit weights every grid point equally. On an irregular grid that
        is not the :math:`L^2` projection of the underlying function, which
        would weight each point by the spacing around it. Rank deficiency is
        detected only when the normal equations are exactly singular; a
        basis that is nearly collinear on the grid is solved and returns
        scores of arbitrary size.

    See Also:
        * :func:`_nelson_siegel_loadings` -- one basis these scores are
          taken in.
        * :class:`~cultivars.multivariate.reduced_form.functional.FunctionalVAR`
          -- the public model, which fits a VAR to the scores.

    References:
        Ramsay, J. O., & Silverman, B. W. (2005). *Functional Data Analysis*.
        Springer.

    Example:
        Curves built from known factors return those factors, and a basis
        with a repeated column is refused:

        >>> import numpy as np
        >>> basis = _nelson_siegel_loadings(np.array([0.25, 1.0, 2.0, 5.0, 10.0, 30.0]), 0.6)
        >>> factors = np.array([[5.0, -2.0, 1.0], [4.0, -1.0, 0.5]])
        >>> _projection_scores(factors @ basis.T, basis).round(8).tolist()
        [[5.0, -2.0, 1.0], [4.0, -1.0, 0.5]]
        >>> repeated = np.column_stack([basis[:, 0], basis[:, 0]])
        >>> _projection_scores(factors @ basis.T, repeated)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the basis is rank-deficient on this grid: ...
    """
    gram = basis.T @ basis
    try:
        return np.linalg.solve(gram, basis.T @ curves.T).T
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the basis is rank-deficient on this grid: two of its functions are "
            "numerically indistinguishable at the observed points, so the "
            "projection has no unique answer. Fewer components, fewer spline "
            "degrees of freedom, or a larger decay usually resolves it."
        ) from error
