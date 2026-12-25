# filepath: /src/cultivars_engine/_core/_converters.py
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

r"""Converters: frames, chain layouts, labels and a mixed-frequency form.

Everything here changes the shape or the naming of something that has
already been computed and estimates nothing. Four groups share the
module. The frame builders hand a result's columns to pandas or polars.
The chain helpers bring posterior draws, however the caller holds
them, to the one layout the convergence diagnostics read. The label
functions decide what a summary prints for a variable, a model, a
frequency or a strength of evidence. And one function assembles the
state-space form of a mixed-frequency autoregression, in which a
low-frequency reading is a fixed linear function of the latent
high-frequency state,

.. math::

   y^{\text{obs}}_{it} = \sum_{j=0}^{m-1} w_{ij}\, z_{i,t-j},
   \qquad
   \alpha_t = (z_t^\top, z_{t-1}^\top, \dots, z_{t-d+1}^\top)^\top,
   \quad d = \max(p, m) .

Two commitments shape the module. First, every computational path in
this package is numpy and scipy only. Dataframes are an *output*
convenience, so the libraries that provide them are optional extras
rather than runtime dependencies, and nothing here is imported until a
user actually asks for a frame. That import is deferred rather than
guarded at module scope for two reasons: it keeps
``import cultivars_engine`` free of a pandas import even when pandas
happens to be installed, and it lets the error message name the extra
to install rather than surfacing a bare :exc:`ModuleNotFoundError`
from three frames down. Second, a label is decided in one place. The
same model must not be called ``AR(2)`` in one table and
``ARMA(2, 0)`` in another, nor the same Bayes factor "strong" in one
result and "positive" in the next, so the wording lives here and the
results ask for it.

Layout. :func:`_to_pandas_frame` and :func:`_to_polars_frame` build
frames, with :func:`_check_equal_length` as their guard.
:func:`_as_chains`, :func:`_stack` and :func:`_per_column` lay out
posterior draws. :func:`_variable_names`, :func:`_source_label`,
:func:`_mean_label`, :func:`_evidence_label`,
:func:`_frequency_labels` and :func:`_critical_value_table` produce
labels and keyed tables. :func:`_mixed_frequency_system` builds the
state-space matrices.

References:
    Mariano, R. S., & Murasawa, Y. (2003). A new coincident index of
    business cycles based on monthly and quarterly series. *Journal of
    Applied Econometrics*, 18(4), 427-443.

    Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of the
    American Statistical Association*, 90(430), 773-795.

Example:
    Two chains of one quantity, given as separate arrays, stacked and
    reduced by a statistic; then the same columns as a labelled table:

    >>> import numpy as np
    >>> first, second = np.arange(8.0), np.arange(8.0) + 1.0
    >>> stack, scalar = _stack((first, second))
    >>> stack.shape, scalar
    ((2, 8, 1), True)
    >>> _per_column((first, second), lambda chains: float(chains.mean()))
    4.0
    >>> _evidence_label(7.0), _mean_label((2, 0), has_const=True)
    ('strong', 'AR(2)')
    >>> frame = _to_pandas_frame({"first": first, "second": second}, index_name="draw")
    >>> frame.shape, list(frame.columns), frame.index.name
    ((8, 2), ['first', 'second'], 'draw')
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._defaults import _CRITICAL_LEVELS, _MIN_CHAIN_DRAWS
from ._loaders import _require_optional
from ._mappings import _KASS_RAFTERY_SCALE
from ._polynomials import _aggregation_weights
from ._spectra import _seasonal_frequencies
from ._types import Frequency

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Mapping, Sequence

    import pandas as pd
    import polars as pl

__all__ = [
    "_as_chains",
    "_check_equal_length",
    "_critical_value_table",
    "_evidence_label",
    "_frequency_labels",
    "_mean_label",
    "_mixed_frequency_system",
    "_per_column",
    "_source_label",
    "_stack",
    "_to_pandas_frame",
    "_to_polars_frame",
    "_variable_names",
]


def _variable_names(source: object, k: int) -> tuple[str, ...]:
    """The result's or model's variable labels, or numbered defaults.

    A table or a plot needs a name per variable. A result built from a
    labelled frame carries the names; one built from a bare array does
    not, and the default keeps the output readable without asking the
    caller to supply names it does not have.

    Args:
        source: Any object. Its ``names`` attribute is used when it is a
            tuple or a list of exactly ``k`` entries.
        k: Number of variables.

    Returns:
        ``k`` labels: the source's names as strings, or ``("y1", ...,
        "yk")``, or ``("y",)`` for a single variable.

    Note:
        The fallback is silent. Names of the wrong length, or held in
        anything but a tuple or a list (an array, an index), are ignored
        and the defaults returned, so a caller that expects its own labels
        and sees ``y1`` has a length or a type mismatch. A ``k`` of zero
        returns ``("y",)``.

    See Also:
        * :func:`_source_label` -- the title for the object as a whole.
        * :func:`~cultivars.bayes.checks.posterior_predictive_check` and
          :class:`~cultivars.forecast.backtest.Backtest` -- which label
          their columns with it.

    Example:
        >>> class Fitted:
        ...     names = ("gdp", "cpi")
        >>> _variable_names(Fitted(), 2)
        ('gdp', 'cpi')
        >>> _variable_names(Fitted(), 3)
        ('y1', 'y2', 'y3')
        >>> _variable_names(object(), 1)
        ('y',)
    """
    names = getattr(source, "names", None)
    if isinstance(names, tuple | list) and len(names) == k:
        return tuple(str(name) for name in names)
    return tuple(f"y{i + 1}" for i in range(k)) if k > 1 else ("y",)


def _source_label(source: object) -> str:
    """A title for the object a check or a forecast was computed from.

    A posterior carries a method that describes it, with its model and
    order; anything else is named by its class. The title heads the
    summary of a predictive check or a conditional forecast, so the reader
    can tell which fit a table belongs to.

    Args:
        source: Any object. Its ``_convergence_label`` method is called
            when it has one.

    Returns:
        The label the object gives itself, or its class name.

    Note:
        An attribute of that name which is not callable is ignored, and the
        class name is used.

    See Also:
        * :func:`_variable_names` -- the labels of the object's variables.
        * :func:`~cultivars.bayes.checks.posterior_predictive_check` and
          :func:`~cultivars.forecast.conditional.conditional_forecast` --
          which title their results with it.

    Example:
        >>> class Posterior:
        ...     def _convergence_label(self):
        ...         return "BVAR(2), 4 chains"
        >>> _source_label(Posterior())
        'BVAR(2), 4 chains'
        >>> _source_label(3.5)
        'float'
    """
    label = getattr(source, "_convergence_label", None)
    if callable(label):
        return str(label())
    return type(source).__name__


def _critical_value_table(values: tuple[float, float, float]) -> dict[str, float]:
    """Key three critical values by their significance levels.

    Every tabulated test in the package stores its critical values at the
    same three levels, in the order of
    :data:`~cultivars_engine._core._defaults._CRITICAL_LEVELS`, and
    reports them as a mapping from the level's label to the value.

    Args:
        values: Critical values at the 1%, 5% and 10% levels, in that
            order.

    Returns:
        ``{"1%": ..., "5%": ..., "10%": ...}``, with Python floats as
        values.

    Note:
        The order is the caller's responsibility: for a left-tailed test
        the 1% value is the most negative, for a right-tailed test the
        largest, and nothing here can tell which was meant. A tuple that
        does not have exactly three entries raises a raw ``ValueError``
        from ``zip``.

    See Also:
        * :data:`~cultivars_engine._core._defaults._CRITICAL_LEVELS` -- the
          labels.
        * :func:`~cultivars.diagnostics.unit_roots.kpss` and
          :func:`~cultivars.diagnostics.unit_roots.dfgls` -- two of the
          tests that report their values through it.

    Example:
        >>> _critical_value_table((-3.43, -2.86, -2.57))
        {'1%': -3.43, '5%': -2.86, '10%': -2.57}
    """
    return dict(zip(_CRITICAL_LEVELS, (float(v) for v in values), strict=True))


def _mean_label(mean_order: tuple[int, int], *, has_const: bool) -> str:
    r"""Name the conditional mean the way a reader expects to see it.

    A volatility model has a mean equation,
    :math:`\phi(L)(y_t - c) = \theta(L) \varepsilon_t`, whose orders may
    be zero. The label names the smallest model that describes it, so a
    pure autoregression is not labelled as an ARMA with an empty block.

    Args:
        mean_order: The pair ``(ar_lags, ma_lags)``.
        has_const: Whether an intercept was estimated. It only decides
            between the two labels of a mean with no dynamics.

    Returns:
        ``"ARMA(p, q)"``, ``"AR(p)"``, ``"MA(q)"``, ``"const"``, or
        ``"zero"``.

    See Also:
        * :class:`~cultivars.univariate.conditional_variance.ARMAGARCHResult`
          and
          :class:`~cultivars.univariate.conditional_variance.ARMAFIGARCHResult`
          -- which print it in their summaries and comparison rows.

    Example:
        >>> _mean_label((1, 1), has_const=True), _mean_label((2, 0), has_const=True)
        ('ARMA(1, 1)', 'AR(2)')
        >>> _mean_label((0, 3), has_const=False)
        'MA(3)'
        >>> _mean_label((0, 0), has_const=True), _mean_label((0, 0), has_const=False)
        ('const', 'zero')
    """
    ar, ma = mean_order
    if ar and ma:
        return f"ARMA({ar}, {ma})"
    if ar:
        return f"AR({ar})"
    if ma:
        return f"MA({ma})"
    return "const" if has_const else "zero"


def _to_pandas_frame(
    columns: Mapping[str, npt.NDArray[Any]],
    *,
    index: npt.ArrayLike | None = None,
    index_name: str | None = None,
) -> pd.DataFrame:
    """Build a :class:`pandas.DataFrame` from equal-length columns.

    The one place a result becomes a pandas object. The columns are
    checked for a common length first, so a ragged set is reported with
    the name and length of every column, not as a failure inside pandas.

    Args:
        columns: Column name to one-dimensional array. All arrays must
            share a length. The order of the mapping is the order of the
            columns.
        index: Optional row index; defaults to a zero-based integer range.
        index_name: Optional name for the index.

    Returns:
        The assembled ``DataFrame``.

    Note:
        The errors here are builtin ones, not package exceptions:
        ``ImportError`` if pandas is not installed, with the extra to
        install in its message, and ``ValueError`` if the columns are not
        all the same length. An index of the wrong length, or a column
        that is not one-dimensional, is refused by pandas itself.

    See Also:
        * :func:`_to_polars_frame` -- the polars counterpart.
        * :func:`_check_equal_length` -- the guard.
        * :func:`~cultivars_engine._core._loaders._require_optional` -- the
          deferred import.
        * :class:`~cultivars_engine._internals._mixins._SeriesMixin` --
          whose ``to_pandas`` every result with series inherits.

    Example:
        >>> import numpy as np
        >>> columns = {"mean": np.array([0.1, 0.2, 0.3]), "sd": np.ones(3)}
        >>> frame = _to_pandas_frame(columns, index=[10, 11, 12], index_name="t")
        >>> frame.shape, list(frame.columns), frame.index.tolist(), frame.index.name
        ((3, 2), ['mean', 'sd'], [10, 11, 12], 't')
        >>> _to_pandas_frame({"a": np.ones(3), "b": np.ones(2)})
        Traceback (most recent call last):
        ValueError: columns must share a length; got {'a': 3, 'b': 2}.
    """
    pd = _require_optional("pandas")
    _check_equal_length(columns)
    frame = pd.DataFrame(dict(columns), index=None if index is None else np.asarray(index))
    if index_name is not None:
        frame.index.name = index_name
    return frame


def _to_polars_frame(columns: Mapping[str, npt.NDArray[Any]]) -> pl.DataFrame:
    """Build a :class:`polars.DataFrame` from equal-length columns.

    Polars has no row index, so any positional information must be passed
    as an explicit column by the caller rather than smuggled in as an
    index.

    Args:
        columns: Column name to one-dimensional array. The order of the
            mapping is the order of the columns.

    Returns:
        The assembled ``DataFrame``.

    Note:
        The errors here are builtin ones, not package exceptions:
        ``ImportError`` if polars is not installed, with the extra to
        install in its message, and ``ValueError`` if the columns are not
        all the same length.

    See Also:
        * :func:`_to_pandas_frame` -- the pandas counterpart, which takes
          an index.
        * :func:`_check_equal_length` -- the guard.
        * :class:`~cultivars_engine._internals._mixins._SeriesMixin` --
          whose ``to_polars`` every result with series inherits.

    Example:
        >>> import numpy as np
        >>> frame = _to_polars_frame({"t": np.arange(3), "mean": np.array([0.1, 0.2, 0.3])})
        >>> frame.shape, frame.columns
        ((3, 2), ['t', 'mean'])
    """
    pl = _require_optional("polars")
    _check_equal_length(columns)
    return pl.DataFrame({name: np.asarray(values) for name, values in columns.items()})


def _check_equal_length(columns: Mapping[str, npt.NDArray[Any]]) -> None:
    """Reject ragged column sets before handing them to a frame constructor.

    Args:
        columns: Column name to array. Each value is measured along its
            first axis.

    Returns:
        ``None`` when every column has the same length, or there is none.

    Note:
        A mismatch raises the builtin ``ValueError``, with every column's
        name and length in the message, not a package exception. A
        zero-dimensional value has no first axis and raises ``IndexError``.

    See Also:
        * :func:`_to_pandas_frame` and :func:`_to_polars_frame` -- the two
          callers.

    Example:
        >>> import numpy as np
        >>> _check_equal_length({"a": np.ones(3), "b": np.zeros(3)}) is None
        True
        >>> _check_equal_length({"a": np.ones(3), "b": np.ones(2)})
        Traceback (most recent call last):
        ValueError: columns must share a length; got {'a': 3, 'b': 2}.
    """
    lengths = {name: int(np.asarray(values).shape[0]) for name, values in columns.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"columns must share a length; got {lengths}.")


def _mixed_frequency_system(
    coefficients: npt.NDArray[np.float64],
    sigma_u: npt.NDArray[np.float64],
    *,
    kinds: Sequence[Frequency],
    period: int,
    weights: Sequence[npt.ArrayLike | None] | None = None,
    intercept: npt.NDArray[np.float64] | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    r"""Put a latent high-frequency autoregression into observable form.

    The latent vector follows a VAR at the high frequency,
    :math:`z_t = c + A_1 z_{t-1} + \cdots + A_p z_{t-p} + u_t`, and each
    observed series is either the latent variable itself or a weighted
    combination of its last :math:`m` values, seen once every :math:`m`
    sub-periods. The state stacks ``depth = max(order, period)`` lags of
    the latent vector,

    .. math::

       \alpha_t = (z_t^\top, \dots, z_{t-d+1}^\top)^\top,
       \qquad
       \alpha_{t+1} = \tilde c + T \alpha_t + R\, u_{t+1},
       \qquad
       y_t = Z \alpha_t,

    with :math:`T` the companion matrix of the coefficients, :math:`R`
    the selection of the first block, and row :math:`i` of :math:`Z`
    holding the weight :math:`w_{ij}` in the column of variable :math:`i`
    at lag :math:`j`. The stack is deep enough that a low-frequency
    reading spanning ``period`` sub-periods is a linear function of the
    *contemporaneous* state. That is what keeps the observation matrix
    constant across time: the calendar is not in :math:`Z`, it is in
    which rows of the data are missing.

    Args:
        coefficients: ``(order, k, k)`` latent autoregressive
            coefficients.
        sigma_u: ``(k, k)`` innovation covariance of the latent process.
        kinds: One :data:`~cultivars_engine._core._types.Frequency` per
            latent variable: ``"high"``, ``"stock"`` or ``"flow"``.
        period: High-frequency sub-periods per low-frequency period.
        weights: Optional explicit sub-period weights, one entry per
            variable, newest sub-period first; ``None`` for a variable
            keeps its kind's default.
        intercept: Optional ``(k,)`` latent intercept :math:`c`.

    Returns:
        The tuple ``(design, obs_cov, transition, selection, state_cov,
        state_intercept)``, the first five in the positional order of
        :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
        and the last its ``state_intercept`` keyword. With
        :math:`d = \max(p, m)` the shapes are ``(k, k d)``, ``(k, k)``,
        ``(k d, k d)``, ``(k d, k)``, ``(k, k)`` and ``(k d,)``.

    Raises:
        SpecificationError: If a kind is not recognized, the period is
            below one, or explicit weights have the wrong length or are
            not finite.

    Note:
        The observation covariance is zero: readings are exact functions
        of the state. ``state_cov`` is ``sigma_u`` itself, not a copy. A
        ``"high"`` variable always loads on its current value, so explicit
        weights supplied for it are validated and then not used. The
        length of ``kinds`` is not compared with :math:`k`: a shorter
        sequence leaves the remaining rows of the design at zero, which
        makes those variables unobserved without a word, and a longer one
        raises ``IndexError``. Weights are limited to one low-frequency
        period, which rules out the triangular weights of a
        log-differenced flow.

    See Also:
        * :func:`~cultivars_engine._core._polynomials._aggregation_weights`
          -- the weights by kind.
        * :func:`~cultivars_engine._core._matrices._companion_matrix` --
          the same transition without the extra depth.
        * :class:`~cultivars.multivariate.reduced_form.mixed_frequency.MFVAR`
          -- the public model, which wraps the matrices in a state space.

    References:
        Mariano, R. S., & Murasawa, Y. (2003). A new coincident index of
        business cycles based on monthly and quarterly series. *Journal of
        Applied Econometrics*, 18(4), 427-443.

    Example:
        A monthly variable and a quarterly flow, one lag. The state holds
        three months of both; the flow's reading averages its three
        months, and the transition is the companion matrix padded to that
        depth:

        >>> import numpy as np
        >>> A = np.array([[[0.5, 0.1], [0.0, 0.4]]])
        >>> system = _mixed_frequency_system(A, np.eye(2), kinds=["high", "flow"], period=3)
        >>> design, obs_cov, transition, selection, state_cov, state_intercept = system
        >>> [m.shape for m in system]
        [(2, 6), (2, 2), (6, 6), (6, 2), (2, 2), (6,)]
        >>> design.round(3).tolist()
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.333, 0.0, 0.333, 0.0, 0.333]]
        >>> bool(np.array_equal(transition[:2, :2], A[0]))
        True
        >>> bool(np.array_equal(transition[2:, :4], np.eye(4))), float(np.abs(obs_cov).max())
        (True, 0.0)

        A stock reads the last month only:

        >>> stock = _mixed_frequency_system(A, np.eye(2), kinds=["high", "stock"], period=3)
        >>> stock[0][1].tolist()
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    """
    order, size = coefficients.shape[0], coefficients.shape[1]
    depth = max(order, period)
    width = size * depth

    transition = np.zeros((width, width), dtype=np.float64)
    for lag in range(order):
        transition[:size, lag * size : (lag + 1) * size] = coefficients[lag]
    if depth > 1:
        transition[size:, : size * (depth - 1)] = np.eye(size * (depth - 1))

    selection = np.zeros((width, size), dtype=np.float64)
    selection[:size] = np.eye(size)

    design = np.zeros((size, width), dtype=np.float64)
    for i, kind in enumerate(kinds):
        w = _aggregation_weights(kind, period, weights=None if weights is None else weights[i])
        if kind == "high":
            design[i, i] = 1.0
        else:
            for j in range(period):
                design[i, j * size + i] = w[j]

    state_intercept = np.zeros(width, dtype=np.float64)
    if intercept is not None:
        state_intercept[:size] = intercept

    obs_cov = np.zeros((size, size), dtype=np.float64)
    return design, obs_cov, transition, selection, sigma_u, state_intercept


def _evidence_label(two_log_bf: float) -> str:
    r"""Kass and Raftery's verbal reading of a Bayes factor.

    The scale is stated on :math:`2 \log B`, twice the log Bayes factor in
    favour of a model, which is on the scale of a deviance or a
    likelihood-ratio statistic:

    .. math::

       |2 \log B| <  2:&\ \text{not worth more than a bare mention} \\
       2 \le |2 \log B| <  6:&\ \text{positive} \\
       6 \le |2 \log B| < 10:&\ \text{strong} \\
       |2 \log B| \ge 10:&\ \text{very strong}

    The label reads the magnitude; the sign, which says which of the two
    models is favoured, is the caller's to report.

    Args:
        two_log_bf: Twice the log Bayes factor, :math:`2 \log B`.

    Returns:
        One of the four labels of
        :data:`~cultivars_engine._core._mappings._KASS_RAFTERY_SCALE`.

    Note:
        A ``nan`` is below no bound and falls through to the last label,
        so an undefined Bayes factor is read as "very strong". Callers
        must not pass one.

    See Also:
        * :data:`~cultivars_engine._core._mappings._KASS_RAFTERY_SCALE` --
          the bounds and labels.
        * :func:`~cultivars_engine._core._scales._kass_raftery` -- the same
          scale, with no caller.
        * :class:`~cultivars_engine._internals._selections._MarginalLikelihoodSelection`
          -- whose comparison table prints it.

    References:
        Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of the
        American Statistical Association*, 90(430), 773-795.

    Example:
        >>> _evidence_label(7.0)
        'strong'
        >>> _evidence_label(-1.0)
        'not worth more than a bare mention'
        >>> [_evidence_label(v) for v in (2.0, 6.0, 10.0)]
        ['positive', 'strong', 'very strong']
        >>> _evidence_label(-7.0) == _evidence_label(7.0)
        True
    """
    magnitude = abs(two_log_bf)
    for bound, label in _KASS_RAFTERY_SCALE:
        if magnitude < bound:
            return label
    return _KASS_RAFTERY_SCALE[-1][1]


def _as_chains(draws: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Coerce one quantity's draws to a validated ``(C, N)`` float array.

    Every convergence diagnostic compares chains, so every one reads the
    same layout: one row per chain, one column per kept draw. A single
    chain is a one-row array, which the split-chain diagnostics can still
    work with.

    Args:
        draws: ``(N,)`` for one chain or ``(C, N)`` for several.

    Returns:
        The ``(C, N)`` array. An input that already is a two-dimensional
        ``float64`` array is returned as it is, not copied.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If a chain is shorter than
            :data:`~cultivars_engine._core._defaults._MIN_CHAIN_DRAWS`.
        NumericalError: If any draw is not finite.

    See Also:
        * :func:`_stack` -- the layout for several quantities at once.
        * :func:`~cultivars_engine._core._estimators._rhat`,
          :func:`~cultivars_engine._core._estimators._ess_bulk` and
          :func:`~cultivars_engine._core._estimators._geweke` -- three of
          the diagnostics that start with it.
        * :func:`~cultivars_engine._core._transforms._split_chains` -- the
          step that usually follows.

    Example:
        >>> import numpy as np
        >>> _as_chains(np.arange(10.0)).shape
        (1, 10)
        >>> _as_chains(np.zeros((4, 250))).shape
        (4, 250)
        >>> _as_chains(np.arange(7.0))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: Each chain needs at least 8 kept draws ...
    """
    chains = np.asarray(draws, dtype=np.float64)
    if chains.ndim == 1:
        chains = chains[None, :]
    elif chains.ndim != 2:
        raise DimensionError(
            f"draws must be (N,) for one chain or (C, N) for several; got shape {chains.shape}."
        )
    if chains.shape[1] < _MIN_CHAIN_DRAWS:
        raise SpecificationError(
            f"Each chain needs at least {_MIN_CHAIN_DRAWS} kept draws for a convergence "
            f"diagnostic; got {chains.shape[1]}."
        )
    if not np.all(np.isfinite(chains)):
        raise NumericalError("Chain draws contain non-finite values.")
    return chains


def _stack(chains: tuple[npt.ArrayLike, ...]) -> tuple[npt.NDArray[np.float64], bool]:
    """Stack ``(S,)`` or ``(S, d)`` chains into ``(C, S, d)``.

    The public diagnostics take chains as separate arguments, one array
    per chain, each holding one quantity or several in columns. This
    brings them to one array with chains first, draws second and
    quantities last.

    Args:
        chains: One array per chain, each ``(S,)`` or ``(S, d)``, all of
            one shape.

    Returns:
        The ``(C, S, d)`` stack and whether every chain was
        one-dimensional, so the caller can return a scalar rather than a
        length-one array.

    Raises:
        SpecificationError: If no chain is given.
        DimensionError: If a chain is not one- or two-dimensional, or the
            chains differ in shape.

    Note:
        A one-dimensional chain and an ``(S, 1)`` chain stack together,
        and the flag is then ``False``. The draws are not checked for
        finiteness or for a minimum length here; :func:`_as_chains` does
        that per quantity.

    See Also:
        * :func:`_per_column` -- which applies a statistic along the last
          axis of the stack.
        * :func:`_as_chains` -- the layout of one quantity.
        * :func:`~cultivars.bayes.chains.convergence` and
          :func:`~cultivars.bayes.chains.geweke` -- which call it directly.

    Example:
        >>> import numpy as np
        >>> stack, scalar = _stack((np.arange(4.0), np.arange(4.0)))
        >>> stack.shape, scalar
        ((2, 4, 1), True)
        >>> stack, scalar = _stack((np.ones((4, 3)),))
        >>> stack.shape, scalar
        ((1, 4, 3), False)
        >>> _stack((np.arange(4.0), np.arange(5.0)))
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: Chains differ in shape: [(4, 1), (5, 1)].
    """
    if not chains:
        raise SpecificationError("At least one chain is required.")
    arrays = [np.asarray(chain, dtype=np.float64) for chain in chains]
    scalar = all(array.ndim == 1 for array in arrays)
    columns: list[npt.NDArray[np.float64]] = []
    for array in arrays:
        if array.ndim == 1:
            columns.append(array[:, None])
        elif array.ndim == 2:
            columns.append(array)
        else:
            raise DimensionError(f"A chain must be (S,) or (S, d); got shape {array.shape}.")
    shapes = {column.shape for column in columns}
    if len(shapes) != 1:
        raise DimensionError(f"Chains differ in shape: {sorted(shapes)}.")
    return np.stack(columns), scalar


def _per_column(
    chains: tuple[npt.ArrayLike, ...], statistic: Callable[[npt.NDArray[np.float64]], float]
) -> float | npt.NDArray[np.float64]:
    """Apply a chain statistic to every quantity in a stack of chains.

    Args:
        chains: One array per chain, each ``(S,)`` or ``(S, d)``.
        statistic: A function of a ``(C, S)`` array of one quantity's
            draws that returns a float.

    Returns:
        A float when every chain was one-dimensional, otherwise the
        ``(d,)`` array of the statistic per quantity.

    Raises:
        SpecificationError: If no chain is given.
        DimensionError: If a chain is not one- or two-dimensional, or the
            chains differ in shape.

    Note:
        Quantities are processed one at a time in a Python loop, so the
        statistic sees no cross-quantity information. Whatever the
        statistic raises passes through.

    See Also:
        * :func:`_stack` -- the layout step.
        * :func:`~cultivars.bayes.chains.rhat`,
          :func:`~cultivars.bayes.chains.ess_bulk`,
          :func:`~cultivars.bayes.chains.ess_tail` and
          :func:`~cultivars.bayes.chains.mcse` -- the public diagnostics
          built on it.

    Example:
        >>> import numpy as np
        >>> first, second = np.arange(4.0), np.arange(4.0) + 1.0
        >>> _per_column((first, second), lambda chains: float(chains.mean()))
        2.0
        >>> wide = (np.ones((4, 3)), 2.0 * np.ones((4, 3)))
        >>> _per_column(wide, lambda chains: float(chains.mean())).tolist()
        [1.5, 1.5, 1.5]
    """
    stack, scalar = _stack(chains)
    values = np.array([statistic(stack[:, :, j]) for j in range(stack.shape[2])])
    return float(values[0]) if scalar else values


def _frequency_labels(period: int) -> tuple[str, ...]:
    r"""Names of the seasonal frequencies, Nyquist first.

    A seasonal unit-root or stability test reports one statistic per
    seasonal frequency. The labels name them in the order the estimators
    return them: the Nyquist frequency :math:`\pi`, then the harmonic
    pairs :math:`2\pi k / s` for :math:`k = 1, \dots, s/2 - 1`, each with
    its value in radians.

    Args:
        period: The seasonal period :math:`s`, even.

    Returns:
        ``s / 2`` labels.

    Note:
        The zero frequency is not a seasonal one and has no label here;
        the test that also reports it names it separately. For an odd
        period the labels would include a Nyquist frequency the period
        does not have and omit its highest harmonic; the seasonal tests
        refuse an odd period before they ask.

    See Also:
        * :func:`~cultivars_engine._core._spectra._seasonal_frequencies` --
          the frequencies named.
        * :func:`~cultivars.diagnostics.seasonality.hegy` and
          :func:`~cultivars.diagnostics.seasonality.canova_hansen` -- the
          tests that print the labels.

    Example:
        >>> _frequency_labels(4)
        ('pi (Nyquist)', '2 pi 1 / 4 (1.571)')
        >>> len(_frequency_labels(12))
        6
    """
    labels = ["pi (Nyquist)"]
    for k, theta in enumerate(_seasonal_frequencies(period), start=1):
        labels.append(f"2 pi {k} / {period} ({theta:.3f})")
    return tuple(labels)
