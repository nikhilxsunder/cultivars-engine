# filepath: /src/cultivars_engine/_core/_validators.py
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

"""Input validation primitives: one place where arguments are checked and coerced.

The public constructors and functions route their argument checking
through this module, so a malformed input produces the same exception
type and the same message shape regardless of which model raised it.
Each failure is one of three kinds, and the exception says which:

* :class:`~cultivars_engine.exceptions.DimensionError` -- the geometry
  is wrong: a rank, a shape, two arrays that do not align.
* :class:`~cultivars_engine.exceptions.NumericalError` -- the values
  are not usable numbers: a ``nan`` or an infinity where data are
  expected, a design without full rank.
* :class:`~cultivars_engine.exceptions.SpecificationError` -- the
  request does not describe a model: an order that is not an integer,
  an option that is not offered, a parameter outside its range, a
  sample too short for what is asked of it.

Two commitments shape the module. First, a validator returns the
object the caller should go on to use: the array as ``float64`` with
the promised rank, the order as an ``int``, a declaration compiled to
indices. Checking and coercing are one step, so the thing that was
checked is the thing that is used. Nothing is copied when the input
already has the right type, so the result may be the argument itself.
Second, a message names the argument, states the requirement and
shows what was received, and where a wrong input would have run and
meant something else it says what: a weight matrix with a non-zero
diagonal, a panel that looks transposed. The checks run in a fixed
order, shape, then finiteness, then meaning, so the first error
reported is the most basic one.

The validators differ on purpose in what they accept, and the
difference is the reason there are several for arrays of the same
rank. A vector autoregression refuses a panel with more columns than
rows; a factor model's informational panel and a sample of curves are
routinely wider than they are long; a mixed-frequency panel has
missing values by construction. Each docstring states its rule and
why it differs from its neighbours.

Layout. Data: :func:`_validate_endog`, :func:`_validate_endog_matrix`,
:func:`_validate_exog`, :func:`_validate_exog_matrix`,
:func:`_validate_aligned`, :func:`_validate_observed`,
:func:`_validate_panel`, :func:`_validate_wide_panel`,
:func:`_validate_curves`, :func:`_validate_regression`,
:func:`_validate_seasonal`, :func:`_validate_semiparametric`,
:func:`_validate_spectrum_panel` and :func:`_validate_specification`.
Scalars and options: :func:`_validate_order`,
:func:`_validate_order_tuple`, :func:`_validate_named_order_tuple`,
:func:`_validate_choice`, :func:`_validate_open_interval`,
:func:`_validate_band`, :func:`_bandwidth`, :func:`_validate_quantiles`,
:func:`_validate_hyperparameter_pair` and
:func:`_validate_draw_schedule`. Structural declarations:
:func:`_validate_ordering`, :func:`_validate_sign_patterns`,
:func:`_validate_impact_pattern`, :func:`_validate_narrative_events`,
:func:`_validate_regimes`, :func:`_validate_transition` and
:func:`_validate_weights`. Inputs to evaluation and to Bayesian
summaries: :func:`_validate_posterior_draws`,
:func:`_validate_log_density_matrix`, :func:`_validate_statistics`,
:func:`_validate_replications`, :func:`_validate_conditions`,
:func:`_validate_aligned_series`, :func:`_validate_predictive`,
:func:`_validate_names` and :func:`_validate_chronology`.

Example:
    The three kinds of failure on one argument, and the coercion a
    successful check performs:

    >>> import numpy as np
    >>> _validate_endog([1, 2, 3])
    array([1., 2., 3.])
    >>> _validate_endog([[1.0, 2.0]])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    cultivars_engine.exceptions.DimensionError: endog must be one-dimensional; got ...
    >>> _validate_endog([1.0, np.nan])
    Traceback (most recent call last):
    cultivars_engine.exceptions.NumericalError: endog contains non-finite values.
    >>> _validate_order(2.0, "lags")
    Traceback (most recent call last):
    cultivars_engine.exceptions.SpecificationError: lags must be an integer; got 2.0.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TypeAliasType, cast, get_args

import numpy as np
import numpy.typing as npt

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._converters import _variable_names
from ._defaults import _MIN_SEASONAL_CYCLES
from ._matrices import _deterministic_columns
from ._protocols import PredictiveResult

__all__ = [
    "_bandwidth",
    "_validate_aligned",
    "_validate_aligned_series",
    "_validate_band",
    "_validate_choice",
    "_validate_chronology",
    "_validate_conditions",
    "_validate_curves",
    "_validate_draw_schedule",
    "_validate_endog",
    "_validate_endog_matrix",
    "_validate_exog",
    "_validate_exog_matrix",
    "_validate_hyperparameter_pair",
    "_validate_impact_pattern",
    "_validate_log_density_matrix",
    "_validate_named_order_tuple",
    "_validate_names",
    "_validate_narrative_events",
    "_validate_observed",
    "_validate_open_interval",
    "_validate_order",
    "_validate_order_tuple",
    "_validate_ordering",
    "_validate_panel",
    "_validate_posterior_draws",
    "_validate_predictive",
    "_validate_quantiles",
    "_validate_regimes",
    "_validate_regression",
    "_validate_replications",
    "_validate_seasonal",
    "_validate_semiparametric",
    "_validate_sign_patterns",
    "_validate_specification",
    "_validate_spectrum_panel",
    "_validate_statistics",
    "_validate_transition",
    "_validate_weights",
    "_validate_wide_panel",
]


def _validate_endog(endog: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Coerce and check an endogenous series.

    The check every univariate model and every scalar diagnostic starts
    with: the series must be one-dimensional and every value finite. A
    missing value is refused here because no univariate estimator in the
    package treats one; the state-space models that do take their data
    through :func:`_validate_observed`.

    Args:
        endog: The observed univariate series (1-D array-like).

    Returns:
        A 1-D ``float64`` array; the argument itself when it already is
        one.

    Raises:
        DimensionError: If ``endog`` is not one-dimensional.
        NumericalError: If ``endog`` contains non-finite values.

    Note:
        There is no minimum length: an empty series passes, and the
        sample-size requirement is each caller's own. A ``(T, 1)`` column
        is refused, not squeezed. Values that cannot be read as numbers at
        all, such as strings, raise NumPy's ``ValueError`` from the
        conversion; booleans and integers are converted.

    See Also:
        * :func:`_validate_endog_matrix` -- the counterpart for vector
          models, which promotes a series to a column.
        * :func:`_validate_observed` -- for data in which ``nan`` means
          "not observed".
        * :func:`~cultivars_engine._core._transforms._as_finite` -- the
          finiteness check alone.
        * :func:`~cultivars.diagnostics.unit_roots.adf` and
          :class:`~cultivars.spectral.wavelets.MODWT` -- two of the many
          entry points that call it.
        * :class:`~cultivars_engine._internals._models._BaseModel` --
          through which the univariate models pass their series.

    Example:
        >>> import numpy as np
        >>> _validate_endog([1, 2, 3])
        array([1., 2., 3.])
        >>> _validate_endog(np.ones((3, 1)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: endog must be one-dimensional; got ...
        >>> _validate_endog([1.0, np.inf])
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: endog contains non-finite values.
    """
    arr = np.asarray(endog, dtype=np.float64)
    if arr.ndim != 1:
        raise DimensionError(f"endog must be one-dimensional; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise NumericalError("endog contains non-finite values.")
    return arr


def _validate_exog(exog: npt.ArrayLike | None, nobs: int) -> npt.NDArray[np.float64]:
    """Coerce optional exogenous regressors to a ``(nobs, k)`` matrix.

    A univariate family may or may not carry regressors, so absence is a
    valid input here: ``None`` becomes a matrix with ``nobs`` rows and no
    columns, which stacks and multiplies like any other and spares the
    caller a branch. A 1-D input is promoted to a single column.

    Args:
        exog: Regressors, or ``None`` when the model has none.
        nobs: Required number of rows.

    Returns:
        A ``(nobs, k)`` float array; ``k`` is zero when ``exog`` is
        ``None``.

    Raises:
        DimensionError: If ``exog`` cannot be shaped to ``(nobs, k)``.
        NumericalError: If ``exog`` contains non-finite values.

    Note:
        The return is never ``None``. Collinearity among the columns, or
        with a constant, is not examined here;
        :func:`_validate_regression` checks the rank of a full design.

    See Also:
        * :func:`_validate_exog_matrix` -- the counterpart for models that
          require regressors.
        * :func:`_validate_regression` -- which joins the result to the
          deterministic terms.
        * :func:`_validate_aligned` -- for a single covariate that must
          stay one-dimensional.

    Example:
        >>> _validate_exog(None, 4).shape
        (4, 0)
        >>> _validate_exog([1.0, 2.0, 3.0], 3).shape
        (3, 1)
        >>> _validate_exog([1.0, 2.0], 3)
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: exog must have shape (3, k); got (2, 1).
    """
    if exog is None:
        return np.empty((nobs, 0), dtype=np.float64)
    x = np.asarray(exog, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] != nobs:
        raise DimensionError(f"exog must have shape ({nobs}, k); got {x.shape}.")
    if not np.all(np.isfinite(x)):
        raise NumericalError("exog contains non-finite values.")
    return x


def _validate_aligned(values: npt.ArrayLike, nobs: int, label: str) -> npt.NDArray[np.float64]:
    """Coerce a covariate that must align one-to-one with the endogenous series.

    For a second series that plays a role of its own next to the data: an
    external threshold variable, an observed regime indicator, the second
    series of a coherence. It has to be one-dimensional and of exactly the
    length of the series it accompanies.

    Args:
        values: The covariate (e.g. an external threshold variable).
        nobs: Required length.
        label: Argument name, used in error messages.

    Returns:
        A 1-D float array of length ``nobs``.

    Raises:
        DimensionError: If the length or rank does not match.
        NumericalError: If the covariate contains non-finite values.

    Note:
        Alignment is by position. The validator cannot tell a covariate
        that is shifted by a period from one that is not; dating is the
        caller's.

    See Also:
        * :func:`_validate_exog` -- for a block of regressors.
        * :class:`~cultivars.spectral.wavelets.WaveletCoherence` -- which
          checks its second series with it.
        * :class:`~cultivars_engine._internals._models._ThresholdModel` --
          which checks an external threshold variable with it.

    Example:
        >>> _validate_aligned([0.1, 0.4, 0.2], 3, "threshold_variable")
        array([0.1, 0.4, 0.2])
        >>> _validate_aligned([0.1, 0.4], 3, "threshold_variable")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: threshold_variable must be one-dimensional ...
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != nobs:
        raise DimensionError(
            f"{label} must be one-dimensional with length {nobs}; got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise NumericalError(f"{label} contains non-finite values.")
    return arr


def _validate_order(value: object, label: str, *, minimum: int = 0) -> int:
    """Check a single integral order term.

    A lag length, a differencing order, a horizon, a number of regimes:
    any argument that counts something. ``bool`` is rejected explicitly:
    ``isinstance(True, int)`` is ``True`` in Python, so without this guard
    ``order=True`` would silently mean ``1``. A float is rejected even
    when it is whole, because ``lags=2.0`` is more often the result of an
    arithmetic slip than a deliberate choice.

    Args:
        value: The candidate order.
        label: Argument name, used in error messages.
        minimum: Smallest permitted value.

    Returns:
        The order as an ``int``; a NumPy integer is converted.

    Raises:
        SpecificationError: If ``value`` is not integral or is below
            ``minimum``.

    Note:
        There is no upper bound here. Whether the sample can carry the
        order is a separate question, answered where the sample is known.

    See Also:
        * :func:`_validate_order_tuple` -- several orders at once.
        * :func:`_validate_choice` -- for a categorical option.
        * :func:`_validate_open_interval` -- for a real-valued parameter.

    Example:
        >>> import numpy as np
        >>> _validate_order(np.int64(2), "lags")
        2
        >>> _validate_order(True, "lags")
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: lags must be an integer; got True.
        >>> _validate_order(0, "lags", minimum=1)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: lags must be >= 1; got 0.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise SpecificationError(f"{label} must be an integer; got {value!r}.")
    out = int(value)
    if out < minimum:
        raise SpecificationError(f"{label} must be >= {minimum}; got {out}.")
    return out


def _validate_order_tuple(
    order: Sequence[int], labels: Sequence[str], *, minimum: int = 0
) -> tuple[int, ...]:
    """Check a tuple of integral order terms such as ``(p, d, q)``.

    The arity is checked first, against the number of labels, so a tuple
    that is too short is reported as such and not as a bad element; each
    element then goes through :func:`_validate_order` under its own name.

    Args:
        order: The candidate order tuple.
        labels: One name per element, used in error messages.
        minimum: Smallest permitted value for every element.

    Returns:
        The validated orders as a tuple of ``int``.

    Raises:
        SpecificationError: If the arity is wrong or any element is
            invalid.

    Note:
        The argument is called ``order`` in an arity message;
        :func:`_validate_named_order_tuple` takes the name. Something
        without a length, such as a bare integer, raises ``TypeError``.

    See Also:
        * :func:`_validate_named_order_tuple` -- the same check under
          another argument name.
        * :class:`~cultivars.univariate.box_jenkins.ARMA` and
          :class:`~cultivars.multivariate.reduced_form.moving_average.VARMA`
          -- which check their ``order`` with it.

    Example:
        >>> _validate_order_tuple((1, 0, 2), ("p", "d", "q"))
        (1, 0, 2)
        >>> _validate_order_tuple((1, 2), ("p", "d", "q"))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: order must have 3 elements ('p', ...
        >>> _validate_order_tuple((1, -1, 0), ("p", "d", "q"))
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: d must be >= 0; got -1.
    """
    return _validate_named_order_tuple(order, labels, name="order", minimum=minimum)


def _validate_named_order_tuple(
    order: Sequence[int], labels: Sequence[str], *, name: str, minimum: int = 0
) -> tuple[int, ...]:
    """Check integral order terms and name the argument in arity errors.

    The general form of :func:`_validate_order_tuple`, for a model with
    more than one order argument: a seasonal order next to a non-seasonal
    one has to be reported under its own name.

    Args:
        order: The candidate order tuple.
        labels: One name per element, used in element errors.
        name: The tuple's argument name, used in arity errors.
        minimum: Smallest permitted value for every element.

    Returns:
        The validated orders as a tuple of ``int``.

    Raises:
        SpecificationError: If the arity is wrong or any element is
            invalid.

    Note:
        One minimum applies to every element. An element with a floor of
        its own, such as a seasonal period of at least two, has to be
        checked again by the caller.

    See Also:
        * :func:`_validate_order_tuple` -- the same check with the name
          fixed at ``order``.
        * :func:`_validate_order` -- the check applied to each element.
        * :class:`~cultivars_engine._internals._models._BoxJenkinsModel`
          -- which checks its seasonal order with it.

    Example:
        >>> labels = ("P", "D", "Q", "s")
        >>> _validate_named_order_tuple((1, 0, 1, 4), labels, name="seasonal_order")
        (1, 0, 1, 4)
        >>> _validate_named_order_tuple((1, 0), labels, name="seasonal_order")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: seasonal_order must have 4 elements ...
    """
    if len(order) != len(labels):
        raise SpecificationError(
            f"{name} must have {len(labels)} elements {tuple(labels)}; got {tuple(order)}."
        )
    return tuple(
        _validate_order(v, lab, minimum=minimum) for v, lab in zip(order, labels, strict=True)
    )


def _validate_choice[T](value: T, allowed: object, label: str) -> T:
    """Check a categorical specification against its permitted values.

    Accepts either a plain sequence of options or a PEP 695 ``type`` alias
    over a :data:`~typing.Literal`, which is how every categorical option
    in this package is declared. A ``TypeAliasType`` is not iterable, so
    passing one to a naive ``value not in allowed`` raises ``TypeError``
    rather than validating anything; the alias is unwrapped through
    ``__value__`` first. Reading the options from the alias keeps the
    runtime check and the static type in one declaration, so adding an
    option cannot update one and miss the other.

    Args:
        value: The candidate option.
        allowed: A ``type`` alias over a ``Literal``, or any iterable of
            the permitted options.
        label: Argument name, used in error messages.

    Returns:
        The value unchanged, so the call can sit inside an assignment.

    Raises:
        SpecificationError: If ``value`` is not among the permitted
            options.

    Note:
        Membership is by equality, so the match is case-sensitive and
        ``1`` matches ``True``. A string passed as ``allowed`` is an
        iterable of its characters. An array as ``value`` raises NumPy's
        ``ValueError`` from the comparison.

    See Also:
        * :mod:`~cultivars_engine._core._types` -- the aliases.
        * :func:`_validate_order` -- for a counting argument.
        * :func:`~cultivars.diagnostics.unit_roots.adf` -- one of the many
          entry points that check a trend code with it.

    Example:
        >>> from typing import Literal
        >>> type Trend = Literal["n", "c", "ct"]
        >>> _validate_choice("c", Trend, "trend")
        'c'
        >>> _validate_choice("c", ("n", "c", "ct"), "trend")
        'c'
        >>> _validate_choice("t", Trend, "trend")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: trend must be one of ('n', 'c', ...
    """
    if isinstance(allowed, TypeAliasType):
        options: tuple[object, ...] = get_args(allowed.__value__)
    else:
        options = tuple(cast("Iterable[object]", allowed))
    if value not in options:
        raise SpecificationError(f"{label} must be one of {options}; got {value!r}.")
    return value


def _validate_open_interval(value: float, label: str, *, low: float, high: float) -> float:
    r"""Check that a float lies strictly inside an open interval.

    For a parameter that is meaningful only strictly between two bounds,
    :math:`\text{low} < x < \text{high}`: a trimming fraction in
    :math:`(0, 1/2)`, a quantile level in :math:`(0, 1)`, a significance
    level. Both end points are excluded, and ``nan`` is refused with the
    same message, since it compares false with everything.

    Args:
        value: The candidate value.
        label: Argument name, used in error messages.
        low: Exclusive lower bound.
        high: Exclusive upper bound.

    Returns:
        The value as a ``float``.

    Raises:
        SpecificationError: If ``value`` is non-finite or outside the
            interval.

    Note:
        The value is converted with ``float`` first, so something that is
        not a number raises ``ValueError`` or ``TypeError`` from the
        conversion, not a package exception.

    See Also:
        * :func:`_validate_quantiles` -- several levels in
          :math:`(0, 1)`.
        * :func:`_validate_band` -- a pair of bounds.
        * :func:`~cultivars.diagnostics.nonlinearity.hansen_threshold` --
          which checks its trimming fraction with it.

    Example:
        >>> _validate_open_interval(0.15, "trim", low=0.0, high=0.5)
        0.15
        >>> _validate_open_interval(0.5, "trim", low=0.0, high=0.5)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: trim must lie in (0.0, 0.5); got 0.5.
    """
    out = float(value)
    if not np.isfinite(out) or not (low < out < high):
        raise SpecificationError(f"{label} must lie in ({low}, {high}); got {out}.")
    return out


def _validate_transition(transition: npt.ArrayLike, n_regimes: int) -> npt.NDArray[np.float64]:
    r"""Check a row-stochastic Markov transition matrix.

    .. math::

       P = [p_{ij}], \qquad
       p_{ij} = \Pr(s_{t+1} = j \mid s_t = i), \qquad
       p_{ij} \ge 0, \quad \sum_{j} p_{ij} = 1 .

    Row :math:`i` is the distribution of next period's regime given that
    this period's is :math:`i`. The convention matters because the
    transpose of a transition matrix is usually not one, and a filter run
    with a column-stochastic matrix read as row-stochastic returns numbers
    that look like probabilities and are not.

    Args:
        transition: Candidate ``(K, K)`` transition matrix.
        n_regimes: The expected number of regimes ``K``.

    Returns:
        The validated ``(K, K)`` float array.

    Raises:
        DimensionError: If the shape is not ``(K, K)``.
        NumericalError: If the matrix contains non-finite values.
        SpecificationError: If any entry is negative or any row does not
            sum to 1, within
            :data:`~cultivars_engine._core._defaults._ROW_SUM_ATOL`.

    Note:
        Any negative entry is refused, however small, so a matrix built
        by subtraction may need clipping first. The rows are not
        renormalized: a matrix within tolerance is used as it is.
        Irreducibility is not checked, so an absorbing regime passes.

    See Also:
        * :func:`~cultivars_engine._internals._filters._hamilton_filter`
          and :func:`~cultivars_engine._internals._smoothers._kim_smoother`
          -- which check their transition matrix with it.
        * :func:`_validate_weights` -- the other row-normalized matrix.

    Example:
        A matrix whose columns sum to one is refused:

        >>> _validate_transition([[0.9, 0.1], [0.2, 0.8]], 2).tolist()
        [[0.9, 0.1], [0.2, 0.8]]
        >>> _validate_transition([[0.9, 0.2], [0.1, 0.8]], 2)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: transition rows must each sum to 1.
    """
    from ._defaults import _ROW_SUM_ATOL

    mat = np.asarray(transition, dtype=np.float64)
    if mat.shape != (n_regimes, n_regimes):
        raise DimensionError(
            f"transition must have shape ({n_regimes}, {n_regimes}); got {mat.shape}."
        )
    if not np.all(np.isfinite(mat)):
        raise NumericalError("transition contains non-finite values.")
    if np.any(mat < 0.0):
        raise SpecificationError("transition contains negative probabilities.")
    if not np.allclose(mat.sum(axis=1), 1.0, atol=_ROW_SUM_ATOL):
        raise SpecificationError("transition rows must each sum to 1.")
    return mat


def _validate_endog_matrix(endog: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Coerce and check an endogenous panel for a vector model.

    The counterpart to :func:`_validate_endog` for models whose observation
    is a vector rather than a scalar. A one-dimensional input is promoted
    to a single column rather than rejected, so a one-variable VAR is
    reachable without a reshape and behaves like the autoregression it is.
    A panel with no more rows than columns is refused: a system of
    :math:`k` equations cannot be estimated from :math:`k` observations,
    and far more often than not such an array has variables down the rows.

    Args:
        endog: The observed panel, shape ``(nobs, k)``, or a 1-D series.

    Returns:
        A 2-D float array with time down the rows.

    Raises:
        DimensionError: If the input is not two-dimensional after
            promotion, has no columns, or has no more rows than columns.
        NumericalError: If the panel contains non-finite values.

    Note:
        The rows-against-columns rule is a floor, not a sufficiency test:
        ``nobs = k + 1`` passes and no model can be fitted to it. The
        message of that rule says the panel is "almost certainly
        transposed", which is the wrong diagnosis for a short square
        sample such as a single observation of one variable. Data that are
        legitimately wide go through :func:`_validate_wide_panel` or
        :func:`_validate_curves`.

    See Also:
        * :func:`_validate_endog` -- the univariate counterpart.
        * :func:`_validate_wide_panel` and :func:`_validate_curves` -- for
          panels that may be wider than long.
        * :func:`_validate_observed` -- for a panel with missing entries.
        * :class:`~cultivars.multivariate.large_dim.dynamic_factor.DFM` and
          :class:`~cultivars.spectral.filters.ButterworthFilter` -- two of
          the classes that take their data through it.

    Example:
        >>> import numpy as np
        >>> _validate_endog_matrix(np.arange(6.0)).shape
        (6, 1)
        >>> _validate_endog_matrix([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).shape
        (3, 2)
        >>> _validate_endog_matrix(np.ones((2, 5)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: endog has 2 observations for 5 variables; ...
    """
    arr = np.asarray(endog, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise DimensionError(
            f"endog must be two-dimensional (nobs, k); got a {arr.ndim}-dimensional "
            f"array of shape {arr.shape}."
        )
    nobs, k = arr.shape
    if k < 1:
        raise DimensionError("endog must have at least one column.")
    if nobs <= k:
        raise DimensionError(
            f"endog has {nobs} observations for {k} variables; a vector model reads "
            f"time down the rows, so this is almost certainly transposed."
        )
    if not np.all(np.isfinite(arr)):
        raise NumericalError("endog contains non-finite values.")
    return arr


def _validate_exog_matrix(
    exog: npt.ArrayLike, *, nobs: int, label: str = "exog", rows_label: str | None = None
) -> npt.NDArray[np.float64]:
    """Coerce a required exogenous regressor block and align it to a time index.

    The multivariate counterpart of :func:`_validate_exog`, standing to it
    as :func:`_validate_endog_matrix` stands to :func:`_validate_endog`.
    The split is the same one and it is about the contract rather than the
    shape: a univariate family may or may not carry exogenous regressors,
    so its validator accepts ``None`` and hands back an empty block; a
    VARX is defined by having them, so requiring one here puts that in the
    signature instead of in a runtime guard, and no caller downstream has
    to handle a value that was never going to be absent.

    Carries no minimum-length rule and no transpose heuristic. An
    exogenous block has no sample of its own -- it is only ever meaningful
    alongside an endogenous panel -- so the one structural question worth
    asking is whether its rows line up with that panel, and a mismatch
    there is unambiguous in a way that a shape guess never is.

    Args:
        exog: The regressor block. A one-dimensional input is promoted to
            a single column, since one exogenous variable is the common
            case and requiring a trailing axis for it is friction with no
            payoff.
        nobs: Number of rows the endogenous panel carries.
        label: Name used in error messages, so a second block in the same
            call -- a future path, an instrument set -- reports under its
            own name.
        rows_label: What ``nobs`` counts when it is not the rows of an
            endogenous panel -- ``"steps"`` for a future path read against
            a forecast horizon. ``None`` keeps the message about the panel.

    Returns:
        A ``(nobs, m)`` float array.

    Raises:
        DimensionError: If the input is not one- or two-dimensional, has
            no columns, or has a row count other than ``nobs``.
        NumericalError: If the block contains non-finite values.

    Note:
        ``None`` is not accepted and is reported as a zero-dimensional
        array. The number of columns is not compared with anything; a
        forecast's future path must have the columns of the estimation
        block, and that comparison is the caller's.

    See Also:
        * :func:`_validate_exog` -- the optional, univariate counterpart.
        * :class:`~cultivars.multivariate.large_dim.factor_augmented.FAVAR`
          -- which checks its observed block with it.
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.VARXResult`
          -- whose ``forecast`` checks the future path with it.

    Example:
        >>> _validate_exog_matrix([1.0, 2.0, 3.0], nobs=3).shape
        (3, 1)
        >>> _validate_exog_matrix(  # doctest: +ELLIPSIS
        ...     [1.0, 2.0], nobs=3, label="exog_future", rows_label="steps"
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: exog_future has 2 rows but steps is 3; ...
        >>> _validate_exog_matrix([1.0, 2.0], nobs=3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: exog has 2 rows but the endogenous panel ...
    """
    arr = np.asarray(exog, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise DimensionError(
            f"{label} must be two-dimensional (nobs, m); got a {arr.ndim}-dimensional "
            f"array of shape {arr.shape}."
        )
    if arr.shape[1] < 1:
        raise DimensionError(f"{label} must have at least one column.")
    if arr.shape[0] != nobs and rows_label is not None:
        raise DimensionError(
            f"{label} has {arr.shape[0]} rows but {rows_label} is {nobs}; "
            f"{label} needs one row for each."
        )
    if arr.shape[0] != nobs:
        raise DimensionError(
            f"{label} has {arr.shape[0]} rows but the endogenous panel has {nobs}; "
            "the two are read against the same time index and must be aligned."
        )
    if not np.all(np.isfinite(arr)):
        raise NumericalError(f"{label} contains non-finite values.")
    return arr


def _validate_panel(
    panel: npt.ArrayLike | Sequence[npt.ArrayLike], *, label: str = "panel"
) -> tuple[npt.NDArray[np.float64], ...]:
    """Coerce a collection of per-unit series into a tuple of aligned matrices.

    Two input shapes are accepted and they mean different things. A
    three-dimensional array is a balanced panel indexed ``(unit, time,
    variable)``. A sequence of two-dimensional arrays is the general case
    and may be ragged, which is what an unbalanced panel is.

    The per-unit checks deliberately omit the transpose heuristic that
    :func:`_validate_endog_matrix` applies. That heuristic reads "more
    columns than rows" as a transposed series, which is sound for one long
    series and wrong for a panel unit, where a short ``T`` next to a
    moderate number of variables is ordinary rather than suspicious. The
    stacked panel is validated as a whole downstream, which is where the
    heuristic still has purchase.

    Args:
        panel: A ``(n_units, nobs, k)`` array, or a sequence of
            ``(nobs_i, k)`` arrays. One-dimensional units are promoted to
            a single column.
        label: Name used in error messages.

    Returns:
        One float matrix per unit, in the order given.

    Raises:
        DimensionError: If the input is an array of rank other than three,
            is not a sequence, is empty, contains a unit of rank other
            than one or two, contains a unit with no columns, or mixes
            column counts.
        NumericalError: If any unit contains non-finite values.

    Note:
        The units must carry the same variables in the same order; only
        the count can be checked. A two-dimensional array is refused, not
        read as one unit, because it could as well be a stack of
        one-variable units. An iterator is not a sequence and is refused;
        a nested list is read unit by unit.

    See Also:
        * :func:`_validate_endog_matrix` -- the check for one unit's
          worth of data in a single-unit model.
        * :func:`_validate_weights` -- the cross-unit weights of a global
          model.
        * :class:`~cultivars_engine._internals._models._PanelVectorAutoRegressionModel`
          -- the model that takes its data through it.

    Example:
        A balanced panel as an array, and an unbalanced one as a list:

        >>> import numpy as np
        >>> units = _validate_panel(np.zeros((3, 20, 2)))
        >>> len(units), units[0].shape
        (3, (20, 2))
        >>> [unit.shape for unit in _validate_panel([np.zeros((5, 2)), np.zeros((8, 2))])]
        [(5, 2), (8, 2)]
        >>> _validate_panel([np.zeros((5, 2)), np.zeros((5, 3))])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: every unit of panel must carry the same ...
    """
    if isinstance(panel, np.ndarray):
        if panel.ndim != 3:
            raise DimensionError(
                f"{label} given as an array must be three-dimensional "
                f"(units, time, variables); got shape {panel.shape}. Pass a sequence of "
                "two-dimensional arrays for an unbalanced panel."
            )
        raw: list[npt.ArrayLike] = [panel[i] for i in range(panel.shape[0])]
    elif isinstance(panel, Sequence):
        raw = list(panel)
    else:
        raise DimensionError(
            f"{label} must be a three-dimensional array or a sequence of two-dimensional "
            f"arrays; got {type(panel).__name__}."
        )
    if not raw:
        raise DimensionError(f"{label} must contain at least one unit.")
    blocks: list[npt.NDArray[np.float64]] = []
    for index, unit in enumerate(raw):
        arr = np.asarray(unit, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise DimensionError(
                f"unit {index} of {label} must be two-dimensional (nobs, k); got a "
                f"{arr.ndim}-dimensional array of shape {arr.shape}."
            )
        if arr.shape[1] < 1:
            raise DimensionError(f"unit {index} of {label} must have at least one column.")
        if not np.all(np.isfinite(arr)):
            raise NumericalError(f"unit {index} of {label} contains non-finite values.")
        blocks.append(arr)
    widths = {block.shape[1] for block in blocks}
    if len(widths) != 1:
        raise DimensionError(
            f"every unit of {label} must carry the same variables in the same order; got "
            f"column counts {sorted(widths)}."
        )
    return tuple(blocks)


def _validate_weights(
    weights: npt.ArrayLike, *, n_units: int, label: str = "weights"
) -> npt.NDArray[np.float64]:
    r"""Coerce and check a cross-unit weight matrix.

    A global model links its units through weighted aggregates of the
    others,

    .. math::

       x^{*}_{it} = \sum_{j \ne i} w_{ij}\, x_{jt},
       \qquad w_{ii} = 0, \quad w_{ij} \ge 0, \quad \sum_j w_{ij} = 1 .

    Row ``i`` says how unit ``i`` sees the rest of the world: ``w_ij`` is
    the share unit ``j`` contributes to unit ``i``'s foreign aggregate.
    Three properties are checked rather than assumed, because each failure
    produces a model that estimates cleanly and means something different
    from what was intended.

    A non-zero diagonal makes a unit part of its own foreign aggregate,
    which puts the dependent variable on both sides of the equation and
    destroys the weak exogeneity the whole construction rests on. Rows
    that do not sum to one silently rescale the foreign variables, so a
    coefficient on them is no longer the elasticity anyone thinks it is.
    Negative weights are not obviously wrong -- a net-position matrix can
    carry them -- but they are unusual enough that passing one by accident
    is far more likely than passing one on purpose, so they are refused.

    Args:
        weights: An ``(n_units, n_units)`` array.
        n_units: Number of units the global system links.
        label: Name used in error messages.

    Returns:
        An ``(n_units, n_units)`` float array.

    Raises:
        DimensionError: If the matrix is not square of the expected size.
        NumericalError: If it contains non-finite values.
        SpecificationError: If the diagonal is non-zero, a row does not
            sum to one, or any weight is negative.

    Note:
        The tolerances are ``1e-12`` on the diagonal and on the sign and
        ``1e-8`` on the row sums. The matrix need not be symmetric: trade
        shares are not. There is no option to admit negative weights. A
        single unit cannot pass, since its only weight has to be zero and
        its row has to sum to one.

    See Also:
        * :func:`~cultivars_engine._core._polynomials._star_variables` --
          the aggregates the weights define.
        * :func:`_validate_panel` -- the per-unit data.
        * :func:`_validate_transition` -- the other row-normalized matrix.
        * :class:`~cultivars.multivariate.reduced_form.closed_global.GVAR`
          -- the model that checks its weights with it.

    Example:
        >>> _validate_weights([[0.0, 1.0], [1.0, 0.0]], n_units=2).shape
        (2, 2)
        >>> _validate_weights([[0.5, 0.5], [1.0, 0.0]], n_units=2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: weights must have a zero diagonal; ...
        >>> _validate_weights([[0.0, 0.9], [1.0, 0.0]], n_units=2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: every row of weights must sum to one; ...
    """
    arr = np.asarray(weights, dtype=np.float64)
    if arr.shape != (n_units, n_units):
        raise DimensionError(
            f"{label} must be ({n_units}, {n_units}), one row and column per unit; "
            f"got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise NumericalError(f"{label} contains non-finite values.")
    diagonal = np.diag(arr)
    if np.any(np.abs(diagonal) > 1e-12):
        offenders = tuple(int(i) for i in np.flatnonzero(np.abs(diagonal) > 1e-12))
        raise SpecificationError(
            f"{label} must have a zero diagonal; units {offenders} carry weight on "
            "themselves, which would put a unit inside its own foreign aggregate and "
            "destroy the weak exogeneity the linkage depends on."
        )
    if np.any(arr < -1e-12):
        raise SpecificationError(
            f"{label} contains negative entries. A net-position matrix can legitimately "
            "have them, but passing one unintentionally is the far more common case, so "
            "they are refused here; take the absolute value and renormalize if the sign "
            "is meant."
        )
    sums = arr.sum(axis=1)
    bad = np.flatnonzero(np.abs(sums - 1.0) > 1e-8)
    if bad.size:
        worst = int(bad[np.argmax(np.abs(sums[bad] - 1.0))])
        raise SpecificationError(
            f"every row of {label} must sum to one; row {worst} sums to {sums[worst]:.6g}. "
            "Unnormalized rows rescale the foreign variables, so the coefficients on them "
            "stop being the elasticities they are read as."
        )
    return arr


def _validate_observed(endog: npt.ArrayLike, *, label: str = "endog") -> npt.NDArray[np.float64]:
    """Coerce a panel in which missing entries are meaningful rather than errors.

    Every other validator in the package rejects non-finite input, because
    everywhere else a NaN is a data problem. Here it is the specification:
    an unobserved month of a quarterly series is how the calendar is
    expressed. Infinities are still rejected -- those are never meaningful
    -- and so is a column with no observations at all, which cannot inform
    anything and whose presence is almost always an alignment mistake.

    Args:
        endog: The ``(nobs, k)`` panel at the high frequency, with ``nan``
            in every period a series is not observed.
        label: Name used in error messages.

    Returns:
        A float64 array of shape ``(nobs, k)``, missing entries preserved.

    Raises:
        DimensionError: If the input is not two-dimensional after
            promotion, or has no rows or columns.
        NumericalError: If any entry is infinite.
        SpecificationError: If any column is entirely missing.

    Note:
        The pattern of missing values is not checked against a calendar:
        a quarterly series observed in the wrong month of each quarter
        passes. A row that is entirely missing also passes; the filter
        treats it as a period with no observation.

    See Also:
        * :func:`_validate_endog_matrix` -- the check for complete data.
        * :func:`~cultivars_engine._core._converters._mixed_frequency_system`
          -- the state-space form the panel is filtered through.
        * :class:`~cultivars.multivariate.reduced_form.mixed_frequency.MFVAR`
          -- the model that takes its data through it.

    Example:
        A monthly series next to a quarterly one observed every third
        month:

        >>> import numpy as np
        >>> panel = np.column_stack([np.arange(6.0), [np.nan, np.nan, 1.0, np.nan, np.nan, 2.0]])
        >>> checked = _validate_observed(panel)
        >>> checked.shape, int(np.isnan(checked).sum())
        ((6, 2), 4)
        >>> _validate_observed([[1.0, np.nan], [2.0, np.nan]])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: endog columns [1] are entirely missing. ...
        >>> _validate_observed([[1.0, np.inf]])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: endog contains infinite values. ...
    """
    arr = np.asarray(endog, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise DimensionError(f"{label} must be at most two-dimensional; got {arr.ndim}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise DimensionError(f"{label} must have at least one row and column; got {arr.shape}.")
    if np.isinf(arr).any():
        raise NumericalError(
            f"{label} contains infinite values. Missing observations must be "
            "nan; an infinity is never a valid observation."
        )
    empty = [int(j) for j in range(arr.shape[1]) if not np.isfinite(arr[:, j]).any()]
    if empty:
        raise SpecificationError(
            f"{label} columns {empty} are entirely missing. A series with no "
            "observations cannot be identified from the others; drop it or "
            "check the frequency alignment."
        )
    return arr


def _validate_curves(curves: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Coerce and check a panel of discretized curves.

    Deliberately not :func:`_validate_endog_matrix`: that validator rejects
    a panel with more columns than rows, which for a VAR is the right
    guard and for curves is wrong on its face -- a daily yield curve
    observed at thirty maturities over twenty days is a perfectly good
    functional sample.

    Args:
        curves: The ``(nobs, n_points)`` panel, one curve per row.

    Returns:
        A 2-D float array.

    Raises:
        DimensionError: If the input is not two-dimensional or has fewer
            than two rows or two columns.
        NumericalError: If any entry is non-finite.

    Note:
        The grid the curves are observed on is not part of the check; the
        columns are taken to share one grid, in order. The rule is the
        same as that of :func:`_validate_wide_panel`, with messages that
        speak of curves.

    See Also:
        * :func:`_validate_wide_panel` -- the same rule for an
          informational panel.
        * :func:`~cultivars_engine._core._polynomials._projection_scores`
          -- which projects the curves on a basis.
        * :class:`~cultivars.multivariate.reduced_form.functional.FunctionalVAR`
          -- the model that takes its data through it.

    Example:
        >>> import numpy as np
        >>> _validate_curves(np.ones((20, 30))).shape
        (20, 30)
        >>> _validate_curves(np.ones(30))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: curves must be 2-D with one curve per ...
    """
    arr = np.asarray(curves, dtype=np.float64)
    if arr.ndim != 2:
        raise DimensionError(
            f"curves must be 2-D with one curve per row; got {arr.ndim} dimension(s)."
        )
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise DimensionError(
            f"curves must have at least two rows and two columns; got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise NumericalError("curves must be finite.")
    return arr


def _validate_ordering(names: tuple[str, ...], order: Sequence[str] | None) -> tuple[int, ...]:
    """Map a declared variable ordering onto column indices.

    Recursive identification depends on the order of the variables: the
    first is taken not to respond within the period to any shock but its
    own, the second to the first two, and so on. The ordering is declared
    by name, so it does not depend on how the columns of the data happen
    to be arranged, and compiled here to the permutation the factorization
    is applied in.

    Args:
        names: The result's variable labels.
        order: The declared ordering, or ``None`` for the labels as given.

    Returns:
        A permutation of ``range(k)``: entry ``i`` is the column of the
        variable ordered ``i``-th.

    Raises:
        SpecificationError: If ``order`` is not a permutation of
            ``names``.

    Note:
        The names are trusted to be distinct. With a repeated name the
        declaration can pass the comparison and the result is then not a
        permutation, because every occurrence maps to the first column of
        that name. The entries of ``order`` are converted to strings, and
        a bare string is read as one name per character.

    See Also:
        * :func:`_validate_names` -- which enforces distinct labels.
        * :class:`~cultivars.multivariate.structural.zero_restrictions.RecursiveSVAR`
          and
          :class:`~cultivars.multivariate.structural.zero_restrictions.LongRunSVAR`
          -- the models that take an ordering.
        * :func:`~cultivars_engine._core._matrices._lower_cholesky` -- the
          factorization the permutation is applied around.

    Example:
        >>> names = ("gdp", "cpi", "rate")
        >>> _validate_ordering(names, None)
        (0, 1, 2)
        >>> _validate_ordering(names, ["rate", "gdp", "cpi"])
        (2, 0, 1)
        >>> _validate_ordering(names, ["rate", "gdp"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: order must be a permutation of the ...
    """
    if order is None:
        return tuple(range(len(names)))
    declared = tuple(str(name) for name in order)
    if sorted(declared) != sorted(names):
        raise SpecificationError(
            f"order must be a permutation of the variable names {names}; got {declared}."
        )
    return tuple(names.index(name) for name in declared)


def _validate_sign_patterns(
    restrictions: Mapping[str, Mapping[str, str]], names: tuple[str, ...]
) -> tuple[tuple[tuple[int, float], ...], ...]:
    """Compile declared sign patterns into per-column (variable, sign) pairs.

    Sign identification names a shock by what it does: a demand shock
    raises output and prices, a supply shock raises output and lowers
    prices. Each declared shock becomes one column of the impact matrix
    and its pattern the list of cells whose sign is restricted. The
    declaration is compiled to indices so the acceptance step of the
    sampler compares numbers, not strings.

    Args:
        restrictions: Mapping from shock label to its pattern, itself a
            mapping from variable name to ``"+"`` or ``"-"``.
        names: The result's variable labels.

    Returns:
        One tuple of ``(variable index, +-1.0)`` pairs per restricted
        column, in declaration order.

    Raises:
        SpecificationError: If the declaration is empty, names more shocks
            than the system has, restricts a shock with no signs,
            references an unknown variable, or uses a symbol other than
            ``"+"`` or ``"-"``.

    Note:
        The shock labels are not returned; the caller keeps them, in the
        same order. Two shocks with the same pattern are accepted,
        although the signs then cannot tell them apart. The horizons the
        signs apply at are not part of the declaration and are handled by
        the caller.

    See Also:
        * :func:`_validate_narrative_events` -- the restrictions on
          particular dates that can be added to these.
        * :func:`~cultivars_engine._core._rotations._accepted_rotations` --
          which reads the compiled patterns.
        * :class:`~cultivars.multivariate.structural.sign_restrictions.SignRestrictedSVAR`
          and
          :class:`~cultivars.multivariate.structural.set_identification.SetIdentifiedSVAR`
          -- the models that take the declaration.

    Example:
        >>> names = ("gdp", "cpi", "rate")
        >>> declared = {"demand": {"gdp": "+", "cpi": "+"}, "supply": {"gdp": "+", "cpi": "-"}}
        >>> _validate_sign_patterns(declared, names)
        (((0, 1.0), (1, 1.0)), ((0, 1.0), (1, -1.0)))
        >>> _validate_sign_patterns({"demand": {"gdp": "up"}}, names)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: sign for 'gdp' in shock 'demand' must be ...
    """
    if not restrictions:
        raise SpecificationError(
            "restrictions must declare at least one shock; an empty declaration identifies nothing."
        )
    if len(restrictions) > len(names):
        raise SpecificationError(
            f"{len(restrictions)} restricted shocks exceed the {len(names)} shocks the system has."
        )
    compiled: list[tuple[tuple[int, float], ...]] = []
    for label, pattern in restrictions.items():
        if not pattern:
            raise SpecificationError(f"shock {label!r} declares no signs; drop it or restrict it.")
        cells: list[tuple[int, float]] = []
        for variable, sign in pattern.items():
            if variable not in names:
                raise SpecificationError(
                    f"unknown variable {variable!r} in shock {label!r}; expected one of {names}."
                )
            if sign not in ("+", "-"):
                raise SpecificationError(
                    f"sign for {variable!r} in shock {label!r} must be '+' or '-'; got {sign!r}."
                )
            cells.append((names.index(variable), 1.0 if sign == "+" else -1.0))
        compiled.append(tuple(cells))
    return tuple(compiled)


def _validate_impact_pattern(
    pattern: npt.ArrayLike | None,
    *,
    size: int,
    label: str,
    default_diagonal: float | None = None,
) -> tuple[npt.NDArray[np.float64], tuple[tuple[int, int], ...]]:
    r"""Split a contemporaneous-restriction pattern into fixed values and free cells.

    In the AB model, :math:`A u_t = B \varepsilon_t`, identification comes
    from fixing enough entries of the two matrices. The convention is the
    one the SVAR literature writes on paper: a finite entry is a
    restriction -- almost always zero, sometimes a normalization of one --
    and ``nan`` marks a coefficient the likelihood must estimate.

    Args:
        pattern: The ``(size, size)`` pattern, or ``None`` for the default
            described under ``default_diagonal``.
        size: System dimension.
        label: Which matrix this is, for error messages.
        default_diagonal: When ``pattern`` is ``None``, the value fixed on
            the diagonal of the default pattern, whose off-diagonal
            entries are fixed at zero and which has no free cell. ``None``
            forbids omission.

    Returns:
        The matrix of fixed values with zeros in the free cells, and the
        free cell coordinates in row-major order.

    Raises:
        SpecificationError: If the pattern is omitted without a default,
            has the wrong shape, or contains an infinity.

    Note:
        Only the pattern's form is checked. Whether the restrictions are
        enough to identify the model, the order condition and the rule
        that a diagonal may not be free, is the caller's to decide once it
        has both patterns. A wrong shape raises ``SpecificationError``
        here, where most validators raise ``DimensionError``.

    See Also:
        * :func:`_validate_ordering` -- the declaration for recursive
          identification.
        * :class:`~cultivars.multivariate.structural.zero_restrictions.ShortRunSVAR`
          and
          :class:`~cultivars.multivariate.structural.zero_restrictions.MixedSVAR`
          -- the models that take patterns.
        * :class:`~cultivars_engine._internals._objectives._ShortRunObjective`
          -- the likelihood over the free cells.

    Example:
        A unit diagonal, a zero above it and one free coefficient below:

        >>> import numpy as np
        >>> base, free = _validate_impact_pattern([[1.0, 0.0], [np.nan, 1.0]], size=2, label="a")
        >>> base.tolist(), free
        ([[1.0, 0.0], [0.0, 1.0]], ((1, 0),))
        >>> base, free = _validate_impact_pattern(None, size=2, label="a", default_diagonal=1.0)
        >>> base.tolist(), free
        ([[1.0, 0.0], [0.0, 1.0]], ())
        >>> _validate_impact_pattern(None, size=2, label="b")
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: b must be supplied for this model.
    """
    if pattern is None:
        if default_diagonal is None:
            raise SpecificationError(f"{label} must be supplied for this model.")
        base = np.eye(size, dtype=np.float64) * default_diagonal
        return base, ()
    arr = np.asarray(pattern, dtype=np.float64)
    if arr.shape != (size, size):
        raise SpecificationError(f"{label} must have shape ({size}, {size}); got {arr.shape}.")
    if np.isinf(arr).any():
        raise SpecificationError(
            f"{label} entries must be finite restrictions or nan for a free "
            "coefficient; infinities restrict nothing."
        )
    free = tuple((int(i), int(j)) for i in range(size) for j in range(size) if np.isnan(arr[i, j]))
    base = np.where(np.isnan(arr), 0.0, arr)
    return np.asarray(base, dtype=np.float64), free


def _validate_narrative_events(
    shock_signs: Sequence[tuple[str, int, str]],
    contributions: Sequence[tuple[str, str, int, str]],
    *,
    labels: tuple[str, ...],
    names: tuple[str, ...],
    nobs: int,
) -> tuple[
    tuple[tuple[tuple[int, float], ...], ...],
    tuple[tuple[int, int, int, bool], ...],
    tuple[int, ...],
]:
    """Compile narrative restrictions into index form against one sample.

    Narrative identification adds what is known about particular dates to
    a set of sign restrictions: that a named shock was positive or
    negative in a given period, or that it was the main driver of a
    variable's unexpected movement then. Each event is checked against the
    shock labels, the variable names and the sample, and the periods the
    events mention are collected once, so the sampler evaluates structural
    shocks and historical contributions at those dates only.

    Args:
        shock_signs: Declared shock-sign events, each ``(shock label,
            period, sign)`` with the period indexing the effective sample
            -- one row per residual row of the result being identified.
        contributions: Declared contribution events, each ``(shock label,
            variable, period, kind)`` with ``kind`` one of ``"most"`` or
            ``"overwhelming"``.
        labels: The shock labels, one per column, in column order.
        names: The result's variable labels.
        nobs: Rows of the effective sample the periods index.

    Returns:
        Per-column shock-sign requirements as ``(event index, +-1.0)``
        pairs; contribution requirements as ``(column, variable index,
        event index, overwhelming?)``; and the unique periods the events
        reference, in order of first mention, which is what the event
        indices index into.

    Raises:
        SpecificationError: If an event references an unknown shock label
            or variable, a period outside the effective sample, or an
            unrecognized sign or kind.

    Note:
        Periods count rows of the effective sample from zero, not dates
        and not rows of the original data: the lags burned at the start
        shift them. A period is converted with ``int``, so a fractional
        one is truncated. Events are not compared with one another: the
        same event stated twice is kept twice, and two events that
        contradict each other, a shock both positive and negative in one
        period, are both kept, which leaves the sampler with nothing it
        can accept. With no event at all the result is empty and nothing
        is raised.

    See Also:
        * :func:`_validate_sign_patterns` -- the sign restrictions the
          events are added to.
        * :func:`~cultivars_engine._core._rotations._narrative_rotations`
          -- which reads the compiled events.
        * :class:`~cultivars.multivariate.structural.sign_restrictions.NarrativeSignRestrictedSVAR`
          -- the model that takes the declaration.

    References:
        Antolín-Díaz, J., & Rubio-Ramírez, J. F. (2018). Narrative sign
        restrictions for SVARs. *American Economic Review*, 108(10),
        2802-2829.

    Example:
        A tightening in period 10, and a period 40 in which demand fell
        and policy eased, with policy the main driver of the rate in
        period 10:

        >>> labels, names = ("demand", "supply", "policy"), ("gdp", "cpi", "rate")
        >>> signs = [("policy", 10, "+"), ("demand", 40, "-"), ("policy", 40, "-")]
        >>> shares = [("policy", "rate", 10, "most")]
        >>> per_shock, driven, periods = _validate_narrative_events(
        ...     signs, shares, labels=labels, names=names, nobs=100
        ... )
        >>> periods
        (10, 40)
        >>> per_shock
        (((1, -1.0),), (), ((0, 1.0), (1, -1.0)))
        >>> driven
        ((2, 2, 0, False),)
        >>> _validate_narrative_events(  # doctest: +ELLIPSIS
        ...     [("policy", 100, "+")], [], labels=labels, names=names, nobs=100
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: shock-sign event on 'policy' references ...
    """
    periods: list[int] = []

    def _event_index(period: int, what: str) -> int:
        """Position of a period among the referenced periods, registering it on first use."""
        moment = int(period)
        if not 0 <= moment < nobs:
            raise SpecificationError(
                f"{what} references period {period}, outside the effective "
                f"sample of {nobs} residual rows. Narrative periods index the "
                "effective sample -- the estimation sample minus the burned "
                "lags -- exactly as a proxy's instrument rows do."
            )
        if moment not in periods:
            periods.append(moment)
        return periods.index(moment)

    per_column: list[list[tuple[int, float]]] = [[] for _ in labels]
    for label, period, sign in shock_signs:
        if label not in labels:
            raise SpecificationError(
                f"unknown shock {label!r} in a shock-sign event; expected one of {labels}."
            )
        if sign not in ("+", "-"):
            raise SpecificationError(f"sign for shock {label!r} must be '+' or '-'; got {sign!r}.")
        index = _event_index(period, f"shock-sign event on {label!r}")
        per_column[labels.index(label)].append((index, 1.0 if sign == "+" else -1.0))

    compiled_contributions: list[tuple[int, int, int, bool]] = []
    for label, variable, period, kind in contributions:
        if label not in labels:
            raise SpecificationError(
                f"unknown shock {label!r} in a contribution event; expected one of {labels}."
            )
        if variable not in names:
            raise SpecificationError(
                f"unknown variable {variable!r} in a contribution event; expected one of {names}."
            )
        if kind not in ("most", "overwhelming"):
            raise SpecificationError(
                f"contribution kind must be 'most' or 'overwhelming'; got {kind!r}."
            )
        index = _event_index(period, f"contribution event on {label!r}")
        compiled_contributions.append(
            (
                labels.index(label),
                names.index(variable),
                index,
                kind == "overwhelming",
            )
        )
    return (
        tuple(tuple(cells) for cells in per_column),
        tuple(compiled_contributions),
        tuple(periods),
    )


def _validate_regimes(
    regimes: npt.ArrayLike, *, nobs: int
) -> tuple[tuple[str, ...], npt.NDArray[np.int64]]:
    """Coerce a per-period regime assignment over one effective sample.

    Identification through heteroskedasticity needs the sample split into
    regimes with different shock variances: the covariance of the
    residuals in each regime supplies the equations that pin the impact
    matrix down. The split is stated as one label per period, and compiled
    to integers.

    Args:
        regimes: One regime label per residual row of the result being
            identified -- the effective sample, exactly as a proxy's
            instrument rows index it. Labels may be anything hashable a
            string can name.
        nobs: Rows of the effective sample.

    Returns:
        The regime labels in order of first appearance, as strings, and
        the ``int64`` assignment mapping each period to its label's
        position.

    Raises:
        SpecificationError: If the assignment does not align with the
            effective sample or names fewer than two regimes.

    Note:
        Labels are compared as strings. The integer ``1`` and the string
        ``"1"`` are therefore one regime, ``1`` and ``1.0`` are two, and a
        ``nan`` is a regime of its own named ``"nan"``. Regimes need not
        be contiguous in time. The number of periods in each regime is not
        checked, so a regime of one period passes, and its covariance
        cannot be estimated. A misaligned assignment raises
        ``SpecificationError`` here, where most validators raise
        ``DimensionError``.

    See Also:
        * :class:`~cultivars.multivariate.structural.heteroskedasticity.HeteroskedasticSVAR`
          -- the model that takes the assignment.
        * :func:`_validate_chronology` -- the two-state case as booleans.

    References:
        Rigobon, R. (2003). Identification through heteroskedasticity.
        *Review of Economics and Statistics*, 85(4), 777-792.

        Lanne, M., & Lütkepohl, H. (2008). Identifying monetary policy
        shocks via changes in volatility. *Journal of Money, Credit and
        Banking*, 40(6), 1131-1149.

    Example:
        >>> labels, assignment = _validate_regimes(["calm", "calm", "crisis", "calm"], nobs=4)
        >>> labels, assignment.tolist()
        (('calm', 'crisis'), [0, 0, 1, 0])
        >>> _validate_regimes([0, 0, 0], nobs=3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: heteroskedasticity identifies through ...
    """
    values = np.asarray(regimes)
    if values.ndim != 1 or values.shape[0] != nobs:
        raise SpecificationError(
            f"regimes must assign one label per residual row ({nobs}), the "
            f"effective sample after the burned lags; got shape {values.shape}."
        )
    labels: list[str] = []
    assignment = np.empty(nobs, dtype=np.int64)
    for position, raw in enumerate(values):
        label = str(raw)
        if label not in labels:
            labels.append(label)
        assignment[position] = labels.index(label)
    if len(labels) < 2:
        raise SpecificationError(
            "heteroskedasticity identifies through variance *change*: at "
            f"least two regimes are needed, got {labels}."
        )
    return tuple(labels), assignment


def _validate_wide_panel(panel: npt.ArrayLike, *, label: str = "panel") -> npt.NDArray[np.float64]:
    """Coerce an informational panel that may be wider than it is long.

    The counterpart of :func:`_validate_endog_matrix` for data that
    summarize rather than get modelled equation by equation: a factor
    model's informational panel routinely carries more series than
    observations, so the rows-versus-columns guard that protects a VAR
    would reject perfectly good input here.

    Args:
        panel: The ``(nobs, n_series)`` panel, one period per row.
        label: Name used in error messages.

    Returns:
        A 2-D float array.

    Raises:
        DimensionError: If the input is not two-dimensional or has fewer
            than two rows or two columns.
        NumericalError: If any entry is non-finite.

    Note:
        A one-dimensional input is refused, not promoted: a single series
        has no common component to extract. With the transpose guard gone,
        orientation is the caller's to get right, and a transposed panel
        passes.

    See Also:
        * :func:`_validate_endog_matrix` -- for a panel that is modelled
          equation by equation.
        * :func:`_validate_curves` -- the same rule for functional data.
        * :class:`~cultivars.multivariate.large_dim.factor_augmented.FAVAR`
          -- which takes its informational panel through it.

    Example:
        >>> import numpy as np
        >>> _validate_wide_panel(np.ones((5, 40))).shape
        (5, 40)
        >>> _validate_wide_panel(np.ones((5, 1)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: panel must have at least two rows and two ...
    """
    arr = np.asarray(panel, dtype=np.float64)
    if arr.ndim != 2:
        raise DimensionError(
            f"{label} must be 2-D with one period per row; got {arr.ndim} dimension(s)."
        )
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise DimensionError(
            f"{label} must have at least two rows and two columns; got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise NumericalError(f"{label} must be finite.")
    return arr


def _validate_band(low: float, high: float) -> None:
    r"""Reject a band that does not describe periods.

    A band-pass filter keeps cycles whose period lies between ``low`` and
    ``high`` observations, that is, frequencies between
    :math:`2\pi/\text{high}` and :math:`2\pi/\text{low}`. The shortest
    period a sampled series can represent is two observations, the Nyquist
    frequency :math:`\pi`, so the band has to satisfy

    .. math::

       2 \le \text{low} < \text{high} .

    Args:
        low: Shortest period kept, in observations per cycle.
        high: Longest period kept.

    Returns:
        ``None`` when the band is admissible.

    Raises:
        SpecificationError: If the band is malformed: ``low`` below two,
            ``low`` not below ``high``, or either bound ``nan``.

    Note:
        An infinite ``high`` passes. It puts the lower edge of the band at
        frequency zero, which makes the filter a high-pass one that no
        longer removes a trend.

    See Also:
        * :func:`~cultivars_engine._core._spectra._ideal_weights` -- the
          weights of the band.
        * :class:`~cultivars.spectral.band_pass.BaxterKingFilter` and
          :class:`~cultivars.spectral.band_pass.ChristianoFitzgeraldFilter`
          -- the filters that check their band with it.

    Example:
        The business-cycle band of 6 to 32 quarters passes; a band that
        starts below the Nyquist period does not:

        >>> _validate_band(6, 32) is None
        True
        >>> _validate_band(1.5, 32)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the band needs 2 <= low < high in ...
    """
    if not 2.0 <= low < high:
        raise SpecificationError(
            f"the band needs 2 <= low < high in periods (observations per "
            f"cycle); got {low}, {high}. Two observations per cycle is the "
            "shortest period the sampling can represent."
        )


def _validate_draw_schedule(n_draws: int, n_burn: int, thin: int) -> int:
    r"""Check a sampler's draw bookkeeping and return the number of kept draws.

    Every sampler runs ``n_draws`` sweeps, discards the first ``n_burn``
    and keeps every ``thin``-th of the rest, which leaves

    .. math::

       \Bigl\lceil \frac{n_{\text{draws}} - n_{\text{burn}}}
       {\text{thin}} \Bigr\rceil

    draws. The checks refuse the schedules that would otherwise run and
    return something other than what was asked for: a negative burn-in,
    which indexes past the kept arrays, and a thinning interval longer
    than the post-burn run, which keeps a single draw.

    Args:
        n_draws: Total sweeps, burn-in included.
        n_burn: Leading sweeps discarded.
        thin: Keep every ``thin``-th post-burn sweep.

    Returns:
        The number of kept draws, ``ceil((n_draws - n_burn) / thin)``.

    Raises:
        SpecificationError: If ``n_burn`` is negative, ``n_draws`` does
            not exceed ``n_burn``, ``thin`` is below one, or ``thin``
            exceeds the post-burn run.

    Note:
        The arguments are compared, not type-checked: a float schedule is
        accepted and returns a float count. A thinning interval equal to
        the post-burn run passes and keeps one draw. Every caller at
        present calls for the check alone and does not read the count.

    See Also:
        * :func:`_validate_order` -- the integer check the schedule does
          not apply.
        * :class:`~cultivars_engine._internals._chains._ParticleMarginalChain`
          -- one of the samplers that check their schedule with it.
        * :class:`~cultivars.univariate.stochastic_volatility.SV` -- one
          of the public models whose ``sample`` passes its schedule here.

    Example:
        >>> _validate_draw_schedule(1000, 200, 4)
        200
        >>> _validate_draw_schedule(10, 3, 3)
        3
        >>> _validate_draw_schedule(30, 10, 200)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        cultivars_engine.exceptions.SpecificationError: thin (200) must not exceed the post-burn ...
    """
    if n_burn < 0:
        raise SpecificationError(f"n_burn must be non-negative; got {n_burn}.")
    if n_draws <= n_burn:
        raise SpecificationError(f"n_draws ({n_draws}) must exceed n_burn ({n_burn}).")
    if thin < 1:
        raise SpecificationError(f"thin must be at least 1; got {thin}.")
    if thin > n_draws - n_burn:
        raise SpecificationError(
            f"thin ({thin}) must not exceed the post-burn run of {n_draws - n_burn} draws "
            "(n_draws - n_burn); it would keep a single draw."
        )
    return (n_draws - n_burn + thin - 1) // thin


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    """Coerce probability levels to floats, each strictly inside the unit interval.

    A pointwise posterior band is read off at stated probability levels:
    the median and a 68% band are the levels 0.16, 0.5 and 0.84. A level
    of zero or one is the minimum or maximum of the draws, which is not a
    quantile estimate, so both end points are refused.

    Args:
        quantiles: Probability levels for pointwise quantile summaries.

    Returns:
        The levels as a tuple of floats, in the order given.

    Raises:
        SpecificationError: If any level is outside the open unit
            interval, ``nan`` included.

    Note:
        The levels are neither sorted nor de-duplicated, so the output
        columns follow the request exactly. An empty request returns an
        empty tuple. A bare float is not a sequence and raises
        ``TypeError``.

    See Also:
        * :func:`_validate_open_interval` -- the check for one value.
        * :class:`~cultivars.multivariate.structural.sign_restrictions.SignRestrictedSVARResult`
          -- whose ``irf`` and ``fevd`` check their levels with it.

    Example:
        >>> _validate_quantiles([0.16, 0.5, 0.84])
        (0.16, 0.5, 0.84)
        >>> _validate_quantiles([0.0, 0.5])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: quantiles must lie in (0, 1); got ...
    """
    levels = tuple(float(q) for q in quantiles)
    if any(not 0.0 < q < 1.0 for q in levels):
        raise SpecificationError(f"quantiles must lie in (0, 1); got {levels}.")
    return levels


def _validate_posterior_draws(
    draws: npt.ArrayLike, log_kernel: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Coerce posterior draws and their log-kernel values for an evidence estimate.

    The marginal-likelihood estimators that work from a sample fit a
    Gaussian to the draws and compare the posterior kernel with it. They
    need the draws, one row each, the log of the unnormalized posterior at
    each draw, and enough draws for the fitted covariance to be positive
    definite with room to spare:

    .. math::

       S > 2d + 2 .

    Args:
        draws: ``(S,)`` draws of one parameter or ``(S, d)`` draws of
            :math:`d`.
        log_kernel: ``(S,)`` log prior plus log likelihood at each draw.

    Returns:
        ``(draws, log_kernel)`` as a ``(S, d)`` and a ``(S,)`` float
        array.

    Raises:
        DimensionError: If the draws are not one- or two-dimensional, or
            there is not one kernel value per draw.
        SpecificationError: If there are not more draws than twice the
            dimension plus two.
        NumericalError: If a draw or a kernel value is not finite.

    Note:
        The floor on the number of draws makes the estimate computable,
        not accurate; the estimators' own diagnostics speak to accuracy.
        A kernel value of ``-inf``, a draw outside the prior's support, is
        refused with the rest.

    See Also:
        * :func:`~cultivars_engine._core._estimators._bridge_sampling` and
          :func:`~cultivars_engine._core._estimators._modified_harmonic_mean`
          -- the estimators that start with it.
        * :func:`~cultivars_engine._core._converters._as_chains` -- the
          layout check for convergence diagnostics.

    Example:
        >>> import numpy as np
        >>> theta, values = _validate_posterior_draws(np.zeros(10), np.zeros(10))
        >>> theta.shape, values.shape
        ((10, 1), (10,))
        >>> _validate_posterior_draws(np.zeros((6, 2)), np.zeros(6))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: Need more draws than twice the dimension ...
    """
    theta = np.asarray(draws, dtype=np.float64)
    if theta.ndim == 1:
        theta = theta[:, None]
    if theta.ndim != 2:
        raise DimensionError(f"draws must be (S,) or (S, d); got shape {theta.shape}.")
    values = np.asarray(log_kernel, dtype=np.float64)
    if values.shape != (theta.shape[0],):
        raise DimensionError(
            f"log_kernel must have one value per draw, shape ({theta.shape[0]},); "
            f"got {values.shape}."
        )
    if theta.shape[0] <= 2 * theta.shape[1] + 2:
        raise SpecificationError(
            f"Need more draws than twice the dimension plus two to fit a Gaussian "
            f"envelope; got {theta.shape[0]} draws in {theta.shape[1]} dimensions."
        )
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(values))):
        raise NumericalError("draws and log_kernel must be finite.")
    return theta, values


def _validate_log_density_matrix(log_density: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Coerce held-out predictive log densities to a validated ``(T, M)`` matrix.

    Stacking chooses the weights that maximize the log score of the
    mixture over held-out observations,

    .. math::

       \max_{w \in \Delta^{M-1}} \sum_{t=1}^{T}
       \log \sum_{m=1}^{M} w_m\, p_m(y_t \mid y_{1:t-1}),

    and its input is the matrix of :math:`\log p_m(y_t \mid \cdot)`, one
    row per evaluation origin and one column per model.

    Args:
        log_density: One row per evaluation origin, one column per model.

    Returns:
        The ``(T, M)`` float array.

    Raises:
        DimensionError: If the input is not two-dimensional.
        SpecificationError: If there are fewer than two models or fewer
            origins than models.
        NumericalError: If any entry is not finite.

    Note:
        A model that assigns an outcome zero density has a log density of
        ``-inf`` there and is refused; a mixture can absorb such a model,
        but the optimizer cannot start from it. The floor of as many
        origins as models makes the weights determinate, not precise.

    See Also:
        * :func:`_validate_predictive` and :func:`_validate_names` -- the
          other checks of a combination.
        * :func:`~cultivars_engine._core._scores._kernel_log_score` -- one
          source of the entries, with the opposite sign.
        * :func:`~cultivars.bayes.combination.stacking` -- the public
          function.

    Example:
        >>> import numpy as np
        >>> _validate_log_density_matrix(np.zeros((10, 2))).shape
        (10, 2)
        >>> _validate_log_density_matrix(np.zeros((2, 3)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: Stacking weights over 3 models need at ...
    """
    matrix = np.asarray(log_density, dtype=np.float64)
    if matrix.ndim != 2:
        raise DimensionError(f"log densities must be (T, M); got shape {matrix.shape}.")
    n_origins, n_models = matrix.shape
    if n_models < 2:
        raise SpecificationError(f"Combination needs at least two models; got {n_models}.")
    if n_origins < n_models:
        raise SpecificationError(
            f"Stacking weights over {n_models} models need at least {n_models} evaluation "
            f"origins; got {n_origins}."
        )
    if not np.all(np.isfinite(matrix)):
        raise NumericalError("log densities must be finite.")
    return matrix


def _validate_statistics(
    statistics: Sequence[str] | None, *, known: Sequence[str], default: Sequence[str]
) -> tuple[str, ...]:
    """Resolve the discrepancy statistics a predictive check computes.

    A predictive check compares a statistic of the data with the same
    statistic of data sets simulated from the model. The statistics are
    chosen by name from a registry, and the request is resolved here: the
    default set when none is asked for, otherwise the names asked for,
    each of which the registry must know.

    Args:
        statistics: Requested names, or ``None`` for the default set.
        known: Every name the registry offers.
        default: The set used when none is requested.

    Returns:
        The names in the order given, duplicates removed.

    Raises:
        SpecificationError: If a name is unknown or the request is empty.

    Note:
        The default set is checked against the registry like any other
        request. A bare string is read as one name per character and
        reported as that many unknown statistics.

    See Also:
        * :func:`_validate_replications` -- the check on the data sets the
          statistics are computed from.
        * :data:`~cultivars_engine._core._estimators._DISCREPANCY_NAMES` --
          the registry's names.
        * :func:`~cultivars.bayes.checks.replication_check` -- the public
          function.

    Example:
        >>> _validate_statistics(None, known=("mean", "sd"), default=("sd",))
        ('sd',)
        >>> _validate_statistics(["sd", "mean", "sd"], known=("mean", "sd"), default=("sd",))
        ('sd', 'mean')
        >>> _validate_statistics(  # doctest: +ELLIPSIS
        ...     ["max"], known=("mean", "sd"), default=("sd",)
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: unknown discrepancy statistic(s) ...
    """
    chosen = tuple(default) if statistics is None else tuple(dict.fromkeys(statistics))
    if not chosen:
        raise SpecificationError("at least one discrepancy statistic is required.")
    unknown = [name for name in chosen if name not in known]
    if unknown:
        raise SpecificationError(
            f"unknown discrepancy statistic(s) {unknown}; known: {', '.join(known)}."
        )
    return chosen


def _bandwidth(nobs: int, m: int | None, exponent: float) -> int:
    r"""Resolve the number of Fourier frequencies for a semiparametric estimator.

    A semiparametric estimate of long memory uses only the lowest
    :math:`m` Fourier frequencies, where the spectrum is governed by the
    memory parameter alone. The bandwidth is a bias-variance choice: more
    frequencies lower the variance, of order :math:`1/m`, and admit
    short-run dynamics that bias the estimate. The default rule is

    .. math::

       m = \lfloor n^{\alpha} \rfloor, \qquad 0 < \alpha < 1,

    which grows with the sample and more slowly than it.

    Args:
        nobs: Series length :math:`n`.
        m: Explicit bandwidth, or ``None`` to derive it from ``exponent``.
        exponent: Exponent :math:`\alpha` in the default rule.

    Returns:
        The bandwidth, never below 2.

    Raises:
        SpecificationError: If an explicit ``m`` is below 2, or
            ``exponent`` does not lie in :math:`(0, 1)`.

    Note:
        An explicit ``m`` is returned as given: the exponent is then not
        looked at, a fractional value is truncated toward zero, and no
        upper bound is applied here. :func:`_validate_semiparametric` adds
        the bound of :math:`n/2` frequencies.

    See Also:
        * :func:`_validate_semiparametric` -- which checks the series and
          bounds the bandwidth.
        * :func:`~cultivars_engine._core._estimators._local_whittle_d` --
          the estimator that also resolves its bandwidth here.
        * :func:`~cultivars.diagnostics.long_memory.gph` -- one of the
          public estimators.

    Example:
        >>> _bandwidth(400, None, 0.5)
        20
        >>> _bandwidth(400, None, 0.65)
        49
        >>> _bandwidth(400, 30, 0.65)
        30
        >>> _bandwidth(400, None, 1.0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: bandwidth_exponent must lie in (0, ...
    """
    if m is not None:
        if m < 2:
            raise SpecificationError(f"bandwidth m must be >= 2; got {m}.")
        return int(m)
    if not (0.0 < exponent < 1.0):
        raise SpecificationError(f"bandwidth_exponent must lie in (0, 1); got {exponent}.")
    return max(2, int(np.floor(nobs**exponent)))


def _validate_semiparametric(
    endog: npt.ArrayLike, m: int | None, exponent: float, *, minimum: int
) -> tuple[npt.NDArray[np.float64], int]:
    r"""Coerce a series for a frequency-domain estimator and resolve its bandwidth.

    Three checks in order: the series is a finite one-dimensional array,
    it is long enough for the estimator, and the bandwidth, explicit or
    from the rule :math:`m = \lfloor T^{\alpha} \rfloor`, does not exceed
    the :math:`\lfloor T/2 \rfloor` Fourier frequencies the sample has.

    Args:
        endog: The series.
        m: Explicit bandwidth, or ``None`` to derive it from ``exponent``.
        exponent: Exponent of the rule ``m = floor(T ** exponent)``.
        minimum: Fewest observations accepted.

    Returns:
        ``(y, m)``: the series as a flat float array and the bandwidth.

    Raises:
        DimensionError: If the series is not one-dimensional.
        NumericalError: If it is not finite.
        SpecificationError: If it is shorter than ``minimum``, or the
            bandwidth is unusable or exceeds the Fourier frequencies
            available.

    Note:
        A bandwidth at the upper bound passes, although an estimate that
        uses every frequency is no longer a local one.

    See Also:
        * :func:`_bandwidth` -- the bandwidth rule.
        * :func:`_validate_endog` -- the series check.
        * :func:`~cultivars.diagnostics.long_memory.gph`,
          :func:`~cultivars.diagnostics.long_memory.local_whittle` and
          :func:`~cultivars.diagnostics.long_memory.exact_local_whittle`
          -- the estimators that start with it.

    Example:
        >>> import numpy as np
        >>> y, m = _validate_semiparametric(np.arange(400.0), None, 0.5, minimum=64)
        >>> y.shape, m
        ((400,), 20)
        >>> _validate_semiparametric(  # doctest: +ELLIPSIS
        ...     np.arange(100.0), 60, 0.5, minimum=64
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: bandwidth 60 exceeds the 50 Fourier ...
    """
    y = _validate_endog(endog)
    n = y.shape[0]
    if n < minimum:
        raise SpecificationError(
            f"a semiparametric estimate needs at least {minimum} observations; got {n}."
        )
    resolved = _bandwidth(n, m, exponent)
    if resolved > n // 2:
        raise SpecificationError(
            f"bandwidth {resolved} exceeds the {n // 2} Fourier frequencies available."
        )
    return y, resolved


def _validate_spectrum_panel(
    data: npt.ArrayLike, detrend: str, names: tuple[str, ...] | None, *, minimum: int
) -> tuple[npt.NDArray[np.float64], str, tuple[str, ...]]:
    """Coerce a panel for a spectrum estimate and resolve its detrending and labels.

    The shared front door of the nonparametric spectrum estimators. The
    panel is checked as a vector model's would be, the detrending code is
    checked against the three the estimators offer, the sample is held to
    a minimum length, and each series gets a label.

    Args:
        data: ``(T, k)`` panel or one-dimensional series.
        detrend: ``"n"``, ``"c"`` or ``"ct"``.
        names: Series labels, or ``None`` to read them from the source or
            fall back to numbered defaults.
        minimum: Fewest observations accepted.

    Returns:
        ``(panel, detrend, labels)`` with the panel untouched -- the
        detrending itself is a transform, applied by the caller.

    Raises:
        DimensionError: If the panel is malformed.
        NumericalError: If it is not finite.
        SpecificationError: If the trend is unknown, the panel is shorter
            than ``minimum``, or the label count is wrong.

    Note:
        The labels are counted and not compared: two series may be given
        the same name, unlike in :func:`_validate_names`. A bare string
        is read as one label per character.

    See Also:
        * :func:`_validate_endog_matrix` and :func:`_validate_choice` --
          the first two checks.
        * :func:`~cultivars_engine._core._converters._variable_names` --
          the default labels.
        * :func:`~cultivars_engine._core._transforms._ols_detrend` -- the
          detrending the caller applies next.
        * :class:`~cultivars.spectral.periodogram.WelchSpectrum` -- one of
          the three estimators that start with it.

    Example:
        >>> import numpy as np
        >>> panel, trend, labels = _validate_spectrum_panel(
        ...     np.ones((40, 2)), "c", None, minimum=32
        ... )
        >>> panel.shape, trend, labels
        ((40, 2), 'c', ('y1', 'y2'))
        >>> _validate_spectrum_panel(np.ones((20, 2)), "c", None, minimum=32)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a nonparametric spectrum needs at least ...
    """
    panel = _validate_endog_matrix(data)
    detrend = _validate_choice(detrend, ("n", "c", "ct"), "detrend")
    n, k = panel.shape
    if n < minimum:
        raise SpecificationError(
            f"a nonparametric spectrum needs at least {minimum} observations; got {n}."
        )
    labels = _variable_names(data, k) if names is None else tuple(names)
    if len(labels) != k:
        raise SpecificationError(f"names must have {k} entries; got {len(labels)}.")
    return panel, detrend, labels


def _validate_replications(
    observed: npt.ArrayLike, replicated: npt.ArrayLike, *, minimum: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Check an observed panel against its replications.

    A predictive check locates the observed data among data sets the
    model generates. The replications have to be data sets of the same
    shape as the observed one, and there have to be enough of them for a
    tail probability to have any resolution: with :math:`R` replications
    the probability moves in steps of :math:`1/R`.

    Args:
        observed: ``(n,)`` or ``(n, k)`` data.
        replicated: ``(R, n)`` or ``(R, n, k)`` replicated data sets.
        minimum: Fewest replications accepted.

    Returns:
        ``(observed, replicated)`` as ``(n, k)`` and ``(R, n, k)`` float
        arrays.

    Raises:
        DimensionError: If the shapes disagree or there are too few
            replications.
        NumericalError: If a replication or the observed panel is not
            finite.

    Note:
        A replication that is not finite is reported as a simulator that
        diverged, which is what it almost always is: an explosive draw of
        the parameters. The replications are checked before the observed
        panel. Too few replications is a ``DimensionError`` here, where a
        sample that is too short is a ``SpecificationError`` elsewhere in
        the module.

    See Also:
        * :func:`_validate_statistics` -- the statistics computed on both.
        * :func:`~cultivars.bayes.checks.replication_check` -- the public
          function.

    Example:
        >>> import numpy as np
        >>> y, rep = _validate_replications(np.zeros(5), np.zeros((3, 5)), minimum=2)
        >>> y.shape, rep.shape
        ((5, 1), (3, 5, 1))
        >>> _validate_replications(np.zeros(5), np.zeros((3, 4)), minimum=2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: each replication has shape (4, 1); ...
    """
    data = np.asarray(observed, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise DimensionError(f"observed must be 1-D or 2-D; got {data.ndim}-D.")
    reps = np.asarray(replicated, dtype=np.float64)
    if reps.ndim == 2:
        reps = reps[:, :, None]
    if reps.ndim != 3:
        raise DimensionError(f"replicated must be 2-D or 3-D; got {reps.ndim}-D.")
    if reps.shape[1:] != data.shape:
        raise DimensionError(
            f"each replication has shape {reps.shape[1:]}; the observed panel has {data.shape}."
        )
    if reps.shape[0] < minimum:
        raise DimensionError(
            f"{reps.shape[0]} replications; at least {minimum} are needed for a tail "
            "probability with any resolution."
        )
    if not np.all(np.isfinite(reps)):
        raise NumericalError("a replicated data set is not finite; the simulator diverged.")
    if not np.all(np.isfinite(data)):
        raise NumericalError("the observed panel is not finite.")
    return data, reps


def _validate_hyperparameter_pair(
    value: Iterable[float], *, name: str, positive_first: bool
) -> tuple[float, float]:
    """Check a two-number prior hyperparameter.

    The priors of the volatility models are stated as pairs: a Gaussian as
    ``(mean, variance)``, an inverse-gamma as ``(shape, rate)``, a Beta as
    ``(a, b)``. The second entry is a variance, a rate or a Beta parameter
    and must be positive in every case; the first is positive except when
    it is a mean.

    Args:
        value: The pair as given.
        name: Argument name, for error messages.
        positive_first: Whether the first entry must be positive as well
            as the second (a shape or a Beta parameter, as opposed to a
            mean).

    Returns:
        The pair as floats.

    Raises:
        SpecificationError: If the pair is not two finite numbers or a
            required entry is not positive.

    Note:
        Any iterable of two things that convert to float is a pair. A
        two-character digit string is one, read digit by digit, so
        ``"25"`` is accepted as ``(2.0, 5.0)``.

    See Also:
        * :class:`~cultivars_engine._internals._priors._VolatilityPrior`
          and
          :class:`~cultivars_engine._internals._priors._RandomWalkVolatilityPrior`
          -- the two records that check their fields with it.
        * :func:`~cultivars_engine._core._samplers._draw_volatility_parameters`
          -- which reads the validated pairs.

    Example:
        >>> _validate_hyperparameter_pair((20, 1.5), name="phi", positive_first=True)
        (20.0, 1.5)
        >>> _validate_hyperparameter_pair((-1.0, 10.0), name="mu", positive_first=False)
        (-1.0, 10.0)
        >>> _validate_hyperparameter_pair(  # doctest: +ELLIPSIS
        ...     (1.0, 0.0), name="sigma2", positive_first=True
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the second entry of sigma2 must be ...
    """
    try:
        first, second = (float(entry) for entry in value)
    except (TypeError, ValueError) as error:
        raise SpecificationError(f"{name} must be a pair of numbers; got {value!r}.") from error
    if not (np.isfinite(first) and np.isfinite(second)):
        raise SpecificationError(f"{name} must be finite; got {value!r}.")
    if second <= 0.0:
        raise SpecificationError(f"the second entry of {name} must be positive; got {value!r}.")
    if positive_first and first <= 0.0:
        raise SpecificationError(f"both entries of {name} must be positive; got {value!r}.")
    return first, second


def _validate_conditions(
    conditions: Mapping[str, Sequence[float | None]], names: tuple[str, ...], steps: int
) -> npt.NDArray[np.float64]:
    """Lay stated future values on a ``(steps, k)`` grid, ``nan`` where free.

    A conditional forecast fixes the future path of some variables at
    some horizons and asks what that implies for everything else. The
    conditions are stated per variable by name; here they become a grid
    with one row per horizon and one column per variable, in which a
    finite cell is a value to be hit and ``nan`` a cell left to the model.

    Args:
        conditions: Variable name to its conditioned path from the first
            horizon; ``None`` or ``nan`` leaves a horizon free, and a path
            shorter than ``steps`` leaves the rest free.
        names: The system's variable names, fixing the column order.
        steps: Forecast horizons.

    Returns:
        The ``(steps, k)`` grid.

    Raises:
        SpecificationError: If nothing is conditioned, a name is unknown,
            or every stated value is free.
        DimensionError: If a path is longer than ``steps``.

    Note:
        Any value that is not finite leaves its cell free, so an infinite
        condition is dropped without a word, like ``nan``. Whether the
        conditions can all be met, at most as many per horizon as there
        are shocks to meet them, is decided later, by
        :func:`~cultivars_engine._core._samplers._draw_conditional_shocks`.
        A path that is not a sequence, or a value that is not a number,
        raises ``TypeError`` or ``ValueError`` from the conversion.

    See Also:
        * :func:`~cultivars_engine._core._matrices._conditional_instruments`
          -- which turns the grid into restrictions.
        * :func:`~cultivars.forecast.conditional.conditional_forecast` --
          the public function.

    Example:
        The second variable is held at one in the first period only:

        >>> _validate_conditions({"b": [1.0, None]}, ("a", "b"), 3)
        array([[nan,  1.],
               [nan, nan],
               [nan, nan]])
        >>> _validate_conditions({"b": [1.0, 2.0, 3.0, 4.0]}, ("a", "b"), 3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: the condition on 'b' states 4 horizons; ...
        >>> _validate_conditions({"b": [None, None]}, ("a", "b"), 3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: every stated condition is None or nan; ...
    """
    if not conditions:
        raise SpecificationError("at least one variable must be conditioned.")
    grid = np.full((steps, len(names)), np.nan)
    for name, path in conditions.items():
        if name not in names:
            raise SpecificationError(f"unknown variable {name!r}; expected one of {names}.")
        values = list(path)
        if len(values) > steps:
            raise DimensionError(
                f"the condition on {name!r} states {len(values)} horizons; the forecast has "
                f"{steps}."
            )
        for h, value in enumerate(values):
            if value is None:
                continue
            number = float(value)
            if np.isfinite(number):
                grid[h, names.index(name)] = number
    if not np.any(np.isfinite(grid)):
        raise SpecificationError("every stated condition is None or nan; nothing to condition on.")
    return grid


def _validate_regression(
    endog: npt.ArrayLike, exog: npt.ArrayLike | None, trend: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Coerce a target and its design: deterministic terms, then regressors.

    The structural-break tests work on a regression
    :math:`y_t = x_t^\top \beta + u_t` whose design is the deterministic
    terms the trend code asks for followed by any regressors. The design
    is assembled here and checked for the one property the tests cannot
    do without: full column rank, so that the coefficients whose stability
    is being tested are defined.

    Args:
        endog: The ``(T,)`` target.
        exog: ``(T, k)`` or ``(T,)`` regressors, or ``None``.
        trend: ``"n"``, ``"c"`` or ``"ct"``.

    Returns:
        ``(y, design)`` with ``design`` of shape ``(T, q)``, ``q >= 1``,
        the deterministic columns first.

    Raises:
        SpecificationError: If the trend is unknown or the design has no
            columns.
        DimensionError: If the target is not one-dimensional or the
            regressors do not align.
        NumericalError: If a value is not finite or the design is rank
            deficient.

    Note:
        The rank is computed by NumPy at its default tolerance, so a
        design that is collinear only to rounding may pass. A design with
        more columns than rows is reported as rank deficient. Full rank
        over the whole sample does not carry over to the sub-samples a
        break test splits it into.

    See Also:
        * :func:`_validate_endog`, :func:`_validate_exog` and
          :func:`_validate_choice` -- the three checks it composes.
        * :func:`~cultivars_engine._core._matrices._deterministic_columns`
          -- the deterministic block.
        * :func:`~cultivars.diagnostics.breaks.sup_wald`,
          :func:`~cultivars.diagnostics.breaks.bai_perron` and
          :func:`~cultivars.diagnostics.breaks.cusum` -- the tests that
          start with it.

    Example:
        >>> y, x = _validate_regression([1.0, 2.0, 3.0, 5.0], [0.0, 1.0, 0.0, 1.0], "c")
        >>> x.tolist()
        [[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        >>> _validate_regression([1.0, 2.0, 3.0, 5.0], [1.0, 1.0, 1.0, 1.0], "c")
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the regression design is rank deficient.
        >>> _validate_regression([1.0, 2.0, 3.0, 5.0], None, "n")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the regression has no coefficients: ...
    """
    _validate_choice(trend, ("n", "c", "ct"), "trend")
    y = _validate_endog(endog)
    nobs = y.shape[0]
    design = np.hstack([_deterministic_columns(trend, nobs), _validate_exog(exog, nobs)])
    if design.shape[1] == 0:
        raise SpecificationError("the regression has no coefficients: pass exog or a trend.")
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise NumericalError("the regression design is rank deficient.")
    return y, design


def _validate_aligned_series(
    *series: npt.ArrayLike, horizon: int, minimum: int, labels: str
) -> tuple[list[npt.NDArray[np.float64]], int]:
    r"""Check origin-aligned evaluation series for a comparison at one horizon.

    Tests of predictive ability compare series indexed by forecast origin:
    outcomes against forecasts, one model's losses against another's. They
    need the series to be of one length and finite, enough origins for the
    asymptotics to be worth quoting, and a horizon :math:`h` that is short
    next to the window, because an :math:`h`-step forecast error is
    serially correlated to order :math:`h - 1` and the variance estimate
    has to absorb that:

    .. math::

       T \ge \text{minimum}, \qquad 1 \le h < \lfloor T/2 \rfloor .

    Args:
        *series: Two or more ``(T,)`` series -- outcomes, forecasts, or
            losses -- aligned origin by origin.
        horizon: The forecast horizon behind them.
        minimum: Fewest origins accepted.
        labels: What the series are, for error messages.

    Returns:
        ``(blocks, count)``: the series as flat float arrays, and ``T``.

    Raises:
        DimensionError: If the shapes disagree.
        SpecificationError: If there are fewer than ``minimum`` origins,
            the horizon is not positive, or it is too long for the window.
        NumericalError: If a series is not finite.

    Note:
        Each series is flattened before the lengths are compared, so a
        two-dimensional array passes as a series of all its entries and
        can match a one-dimensional one of the same size. A single series
        is accepted; none at all raises ``IndexError``. Alignment is by
        position: that entry ``t`` of every series belongs to the same
        origin cannot be checked.

    See Also:
        * :func:`~cultivars.forecast.comparison.giacomini_white`,
          :func:`~cultivars.forecast.comparison.clark_west`,
          :func:`~cultivars.forecast.comparison.encompassing` and
          :func:`~cultivars.forecast.comparison.mincer_zarnowitz` -- the
          tests that start with it.
        * :func:`_validate_aligned` -- alignment of one covariate with a
          sample.

    Example:
        >>> import numpy as np
        >>> blocks, count = _validate_aligned_series(
        ...     np.zeros(20), np.ones(20), horizon=2, minimum=8, labels="losses"
        ... )
        >>> len(blocks), count
        (2, 20)
        >>> _validate_aligned_series(  # doctest: +ELLIPSIS
        ...     np.zeros(20), np.ones(20), horizon=10, minimum=8, labels="losses"
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a horizon of 10 needs more than 20 ...
    """
    blocks = [np.asarray(block, dtype=np.float64).ravel() for block in series]
    if any(block.shape != blocks[0].shape for block in blocks):
        raise DimensionError(
            f"{labels} must align origin by origin; got shapes "
            f"{', '.join(str(block.shape) for block in blocks)}."
        )
    count = blocks[0].shape[0]
    if count < minimum:
        raise SpecificationError(
            f"a comparison over {count} origins has no power and unreliable size; provide at "
            f"least {minimum}."
        )
    if not all(np.all(np.isfinite(block)) for block in blocks):
        raise NumericalError(f"{labels} must be finite.")
    if horizon < 1:
        raise SpecificationError(f"horizon must be at least 1; got {horizon}.")
    if horizon >= count // 2:
        raise SpecificationError(
            f"a horizon of {horizon} needs more than {2 * horizon} evaluation origins; got {count}."
        )
    return blocks, count


def _validate_predictive(
    results: Sequence[object], *, minimum: int = 2, purpose: str = "a combination"
) -> tuple[PredictiveResult, ...]:
    """Check that every result simulates its predictive and that there are enough.

    A combination of models mixes their predictive distributions, and it
    can only mix what it can draw from: each result has to expose
    ``forecast_paths``, the member of
    :class:`~cultivars_engine._core._protocols.PredictiveResult`. A
    maximum-likelihood result without simulated paths is refused with the
    name of its class, so the caller sees which of its models does not
    qualify.

    Args:
        results: Candidate fitted results.
        minimum: Fewest results the caller can work with.
        purpose: What the results are for, used in messages.

    Returns:
        The results as a tuple, typed as
        :class:`~cultivars_engine._core._protocols.PredictiveResult`.

    Raises:
        SpecificationError: If there are too few results or one exposes
            no ``forecast_paths``.

    Note:
        The test is the runtime protocol check, which looks for an
        attribute of that name and nothing more. The signature of the
        method, and whether the results describe the same variables over
        the same sample, are not examined.

    See Also:
        * :class:`~cultivars_engine._core._protocols.PredictiveResult` --
          the protocol.
        * :func:`_validate_names` and :func:`_validate_log_density_matrix`
          -- the other checks of a combination.
        * :func:`~cultivars.bayes.combination.bayesian_model_average` and
          :func:`~cultivars.bayes.combination.stacking` -- the public
          functions.

    Example:
        >>> class Sampled:
        ...     def forecast_paths(self, steps=1, *, seed=None):
        ...         return None
        >>> len(_validate_predictive([Sampled(), Sampled()]))
        2
        >>> _validate_predictive([Sampled()])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a combination needs at least 2 ...
        >>> _validate_predictive([object()], minimum=1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        cultivars_engine.exceptions.SpecificationError: object exposes no forecast_paths(); ...
    """
    if len(results) < minimum:
        raise SpecificationError(f"{purpose} needs at least {minimum} models; got {len(results)}.")
    checked: list[PredictiveResult] = []
    for result in results:
        if not isinstance(result, PredictiveResult):
            raise SpecificationError(
                f"{type(result).__name__} exposes no forecast_paths(); {purpose} can only use "
                "results that simulate their posterior predictive."
            )
        checked.append(result)
    return tuple(checked)


def _validate_names(
    names: Sequence[str] | None, fallback: Sequence[str], *, label: str = "models"
) -> tuple[str, ...]:
    """Resolve optional labels against a default, distinct and of the right count.

    A table that compares models identifies each row by a label, and a
    weight vector is read by label too, so two models with one name make
    the output ambiguous. Labels supplied by the caller replace the
    defaults; either way there must be one per item and no two alike.

    Args:
        names: Labels supplied by the caller, or ``None`` for the default.
        fallback: Default labels, one per item; also fixes the count.
        label: What is being named, used in messages.

    Returns:
        The labels as a tuple of strings.

    Raises:
        DimensionError: If the count does not match.
        SpecificationError: If a label repeats.

    Note:
        The defaults are held to the same rule, so two results of one
        class, whose default labels coincide, are refused until the caller
        names them. Supplied labels are converted to strings, and a bare
        string is read as one label per character.

    See Also:
        * :func:`~cultivars_engine._core._converters._variable_names` --
          the labels of variables, which fall back silently.
        * :func:`_validate_predictive` -- the check on the items named.
        * :func:`~cultivars.bayes.combination.stacking` and
          :func:`~cultivars.forecast.confidence_set.model_confidence_set`
          -- two of the functions that label their models with it.

    Example:
        >>> _validate_names(None, ["a", "b"])
        ('a', 'b')
        >>> _validate_names(["bvar", "tvp"], ["a", "b"])
        ('bvar', 'tvp')
        >>> _validate_names(["x", "x"], ["a", "b"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        cultivars_engine.exceptions.SpecificationError: models names must be distinct; ...
    """
    labels = tuple(fallback) if names is None else tuple(str(name) for name in names)
    if len(labels) != len(fallback):
        raise DimensionError(f"{len(labels)} names for {len(fallback)} {label}.")
    if len(set(labels)) != len(labels):
        raise SpecificationError(f"{label} names must be distinct; got {labels}.")
    return labels


def _validate_seasonal(endog: npt.ArrayLike, period: int) -> npt.NDArray[np.float64]:
    r"""Coerce the series and check the seasonal period against it.

    The seasonal unit-root and stability tests work frequency by
    frequency, and their regressors are built for an even period: a zero
    frequency, a Nyquist frequency and :math:`s/2 - 1` harmonic pairs in
    between. An odd period has no Nyquist frequency, so it is refused. The
    sample must hold at least
    :data:`~cultivars_engine._core._defaults._MIN_SEASONAL_CYCLES` full
    cycles, :math:`T \ge 6 s`, for the statistics to mean anything.

    Args:
        endog: The series.
        period: The seasonal period :math:`s`: an even integer of at
            least two.

    Returns:
        The series as a 1-D float array.

    Raises:
        DimensionError: If the series is not one-dimensional.
        NumericalError: If it is not finite.
        SpecificationError: If the period is not an integer, is odd or
            below 2, or the series holds fewer than
            ``_MIN_SEASONAL_CYCLES`` full cycles.

    Note:
        The validated period is not returned; the caller keeps using its
        own argument, which the check has shown to be an integer.

    See Also:
        * :func:`~cultivars_engine._core._spectra._seasonal_frequencies`
          -- the harmonic frequencies, which rely on the even period.
        * :func:`~cultivars_engine._core._converters._frequency_labels` --
          their labels.
        * :func:`~cultivars.diagnostics.seasonality.hegy` and
          :func:`~cultivars.diagnostics.seasonality.canova_hansen` -- the
          tests that start with it.

    Example:
        >>> import numpy as np
        >>> _validate_seasonal(np.arange(40.0), 4).shape
        (40,)
        >>> _validate_seasonal(np.arange(40.0), 5)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: period must be even; got 5.
        >>> _validate_seasonal(np.arange(10.0), 4)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a seasonal unit-root test at period 4 ...
    """
    y = _validate_endog(endog)
    period = _validate_order(period, "period", minimum=2)
    if period % 2:
        raise SpecificationError(f"period must be even; got {period}.")
    if y.shape[0] < _MIN_SEASONAL_CYCLES * period:
        raise SpecificationError(
            f"a seasonal unit-root test at period {period} needs at least "
            f"{_MIN_SEASONAL_CYCLES * period} observations; got {y.shape[0]}."
        )
    return y


def _validate_chronology(value: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    r"""Coerce a binary chronology: booleans as given, probabilities cut at one half.

    A chronology says, period by period, which of two phases a series is
    in. It can come as flags, from a dating rule, or as probabilities,
    from a regime-switching model, and the two have to be comparable. A
    probability series is turned into flags by

    .. math::

       S_t = \mathbf{1}\{p_t > 1/2\},

    the phase that is more likely than not.

    Args:
        value: ``(T,)`` boolean flags or a probability series such as a
            Markov-switching model's smoothed regime probability.

    Returns:
        ``(T,)`` boolean flags.

    Raises:
        DimensionError: If the input is not one-dimensional.
        NumericalError: If a probability series is non-finite.

    Note:
        Anything that is not boolean is read as probabilities, integers
        included, so ``0`` and ``1`` come out as expected. The values are
        not held to :math:`[0, 1]`. A probability of exactly one half is
        ``False``. A boolean array is returned as it is, not copied.

    See Also:
        * :func:`~cultivars_engine._core._scores._concordance` -- the
          index computed from two chronologies.
        * :func:`_validate_regimes` -- an assignment with more than two
          states.
        * :func:`~cultivars.spectral.cycles.concordance` -- the public
          function.

    Example:
        >>> _validate_chronology([True, False, True]).tolist()
        [True, False, True]
        >>> _validate_chronology([0.9, 0.4, 0.5]).tolist()
        [True, False, False]
        >>> _validate_chronology([[0.9, 0.4]])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: a chronology must be one-dimensional; ...
    """
    array = np.asarray(value)
    if array.ndim != 1:
        raise DimensionError(f"a chronology must be one-dimensional; got shape {array.shape}.")
    if array.dtype == np.bool_:
        return np.asarray(array, dtype=np.bool_)
    probabilities = array.astype(np.float64)
    if not np.all(np.isfinite(probabilities)):
        raise NumericalError("a probability chronology must be finite.")
    return np.asarray(probabilities > 0.5, dtype=np.bool_)


def _validate_specification(y: npt.NDArray[np.float64], order: int, delay: int) -> None:
    r"""Refuse an order or delay the series cannot carry.

    The nonlinearity tests fit an autoregression of order :math:`p` and
    then an auxiliary regression that adds powers and cross-products of
    the lags, with the transition variable taken at delay :math:`d`. The
    largest of them, the cubic regression of the Teräsvirta test, has
    :math:`4p` slope coefficients, and :math:`\max(p, d)` observations
    are lost to lags, so the sample must satisfy

    .. math::

       T \ge \max(p, d) + 4p + 10,

    which leaves at least ten degrees of freedom.

    Args:
        y: The ``(T,)`` series, already validated.
        order: Autoregressive order :math:`p`.
        delay: Delay :math:`d` of the transition variable.

    Returns:
        ``None`` when the sample is long enough.

    Raises:
        SpecificationError: If the sample is shorter than the auxiliary
            regression needs.

    Note:
        The bound is a floor for the regression to be estimable with some
        freedom left, not a guarantee of power. The order and the delay
        are taken as validated integers.

    See Also:
        * :func:`_validate_endog` and :func:`_validate_order` -- the
          checks that precede it.
        * :func:`~cultivars.diagnostics.nonlinearity.terasvirta`,
          :func:`~cultivars.diagnostics.nonlinearity.tsay`,
          :func:`~cultivars.diagnostics.nonlinearity.ramsey_reset` and
          :func:`~cultivars.diagnostics.nonlinearity.hansen_threshold` --
          the tests that call it.

    Example:
        Order two and delay one need twenty observations:

        >>> import numpy as np
        >>> _validate_specification(np.zeros(20), 2, 1) is None
        True
        >>> _validate_specification(np.zeros(19), 2, 1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: a nonlinearity test of order 2 and ...
    """
    needed = max(order, delay) + 4 * order + 10
    if y.shape[0] < needed:
        raise SpecificationError(
            f"a nonlinearity test of order {order} and delay {delay} needs at least {needed} "
            f"observations; got {y.shape[0]}."
        )
