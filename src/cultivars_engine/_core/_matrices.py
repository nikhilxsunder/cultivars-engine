# filepath: /src/cultivars_engine/_core/_matrices.py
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
r"""Matrix primitives: lag designs, companion forms, factors, rotations and solvers.

At the point of computation every model in the package is a statement
about a handful of matrices, and this module holds the constructions that
more than one of them needs. A vector autoregression

.. math::

   y_t = D d_t + A_1 y_{t-1} + \cdots + A_p y_{t-p} + u_t,
   \qquad u_t \sim (0, \Sigma_u),

is estimated from the design :math:`[d_t, y_{t-1}, \dots, y_{t-p}]`,
propagated through its companion matrix

.. math::

   \mathbf{A} =
   \begin{pmatrix}
   A_1 & \cdots & A_{p-1} & A_p \\
   I_{k(p-1)} & & & 0
   \end{pmatrix},
   \qquad \Psi_h = J \mathbf{A}^h J^\top,
   \quad J = [I_k, 0, \dots, 0],

and identified through a factor of :math:`\Sigma_u` and a rotation of that
factor. The functions here build each of those objects once: the
deterministic and lag blocks of the design, the companion form with its
spectral radius and moving-average matrices, the closed-form long-run
matrix :math:`A(1)^{-1}`, the Cholesky and semidefinite factors, and the
Givens parameterization of a rotation. Beside them sit four constructions
with a single family of consumers each, kept here because they are pure
linear algebra: the face geometry that exact set-identified bounds are
read from, the linear-restriction form of a conditional forecast, the link
matrices of a global system, and the numerical derivatives and
generalized-Schur solve behind the perturbation solution of a dynamic
equilibrium model.

Two commitments shape the module. First, nothing here knows what a model
is. Every function takes arrays and returns arrays, holds no state, and
draws no random number, so each can be checked against a closed form in a
doctest and reused by a consumer that did not exist when it was written;
the same companion matrix serves a stability verdict, an invertibility
check, a regime-specific moving-average representation and the state
space of an autoregression. Second, where a failure has a meaning for the
model, the function says what it means. A covariance that is not positive
definite, a unit root under a long-run restriction, a failed
Blanchard-Kahn count and an empty identified set are raised as
:class:`~cultivars_engine.exceptions.NumericalError` or
:class:`~cultivars_engine.exceptions.SpecificationError` with a message
written for the user of the model, not as the ``LinAlgError`` the linear
algebra would raise. The second commitment has a boundary, and the
docstrings mark it: shapes, counts and finiteness that the validators in
:mod:`~cultivars_engine._core._validators` have already established for
every caller are not checked again here; the ``Note`` of a function records
what it leaves to its caller wherever that has a consequence worth knowing.

Layout. The design builders are :func:`_n_deterministic`,
:func:`_deterministic_columns`, :func:`_lag_matrix`,
:func:`_trailing_lag`, :func:`_conditional_design` and
:func:`_conditional_instruments`. The companion form is
:func:`_as_coefficient_stack`, :func:`_companion_matrix`,
:func:`_selector_matrix`, :func:`_companion_spectral_radius`,
:func:`_moving_average_from_stack` and :func:`_long_run_matrix`. The
factors and moments are :func:`_lower_cholesky`, :func:`_psd_sqrt`,
:func:`_discrete_lyapunov` and :func:`_quantiles`. Rotations and the
geometry of an identified set are :func:`_orthogonal_from_angles`,
:func:`_null_basis`, :func:`_null_basis_or_none`,
:func:`_face_projectors` and :func:`_sphere_extrema`.
:func:`_conditional_restrictions` serves conditional forecasts and
:func:`_link_matrix` the global system. The perturbation solver uses
:func:`_stack_point`, :func:`_numerical_jacobian`,
:func:`_numerical_hessian`, :func:`_first_order` and
:func:`_second_order`. The rank tolerance and the trend widths are
:data:`~cultivars_engine._core._defaults._RANK_TOL` and
:data:`~cultivars_engine._core._defaults._TREND_WIDTH`.

References:
    Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
    Analysis*. Springer. Chapter 2.

    Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University
    Press. Chapters 1 and 10.

    Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th
    ed.). Johns Hopkins University Press.

    Klein, P. (2000). Using the generalized Schur form to solve a
    multivariate linear rational expectations model. *Journal of Economic
    Dynamics and Control*, 24(10), 1405-1423.

    Schmitt-Grohé, S., & Uribe, M. (2004). Solving dynamic general
    equilibrium models using a second-order approximation to the policy
    function. *Journal of Economic Dynamics and Control*, 28(4), 755-775.

    Gafarov, B., Meier, M., & Montiel Olea, J. L. (2018). Delta-method
    inference for a class of set-identified SVARs. *Journal of
    Econometrics*, 203(2), 316-327.

Example:
    A bivariate VAR(2) taken through the module by hand. The design has a
    constant and two lags of each variable; the companion matrix gives the
    stability verdict; its powers, read through the selector, are the
    moving-average matrices; and their infinite sum is the long-run matrix
    that :func:`_long_run_matrix` returns without summing anything:

    >>> import numpy as np
    >>> y = np.arange(12.0).reshape(6, 2)
    >>> design = np.column_stack([_deterministic_columns("c", 4, start=3), _lag_matrix(y, 2)])
    >>> design.shape, design[0].tolist()
    ((4, 5), [1.0, 2.0, 3.0, 0.0, 1.0])
    >>> A = np.array([[[0.5, 0.1], [0.0, 0.4]], [[0.2, 0.0], [0.0, 0.1]]])
    >>> companion = _companion_matrix(A)
    >>> companion.shape, round(_companion_spectral_radius(A), 3)
    ((4, 4), 0.762)
    >>> psi = _moving_average_from_stack(A, 400)
    >>> J = _selector_matrix(2, 2)
    >>> bool(np.allclose(psi[3], J @ np.linalg.matrix_power(companion, 3) @ J.T))
    True
    >>> bool(np.allclose(psi.sum(axis=0), _long_run_matrix(A)))
    True
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import scipy.linalg as sla

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._defaults import _RANK_TOL, _TREND_WIDTH

__all__ = [
    "_as_coefficient_stack",
    "_companion_matrix",
    "_companion_spectral_radius",
    "_conditional_design",
    "_conditional_instruments",
    "_conditional_restrictions",
    "_deterministic_columns",
    "_discrete_lyapunov",
    "_face_projectors",
    "_first_order",
    "_lag_matrix",
    "_link_matrix",
    "_long_run_matrix",
    "_lower_cholesky",
    "_moving_average_from_stack",
    "_n_deterministic",
    "_null_basis",
    "_null_basis_or_none",
    "_numerical_hessian",
    "_numerical_jacobian",
    "_orthogonal_from_angles",
    "_psd_sqrt",
    "_quantiles",
    "_second_order",
    "_selector_matrix",
    "_sphere_extrema",
    "_stack_point",
    "_trailing_lag",
]


def _companion_matrix(ar_coeffs: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Build the companion matrix of an autoregressive lag polynomial.

    The VAR(p) :math:`y_t = A_1 y_{t-1} + \cdots + A_p y_{t-p} + u_t` is a
    first-order system in the stacked state
    :math:`Y_t = (y_t^\top, \dots, y_{t-p+1}^\top)^\top`,

    .. math::

       Y_t = \mathbf{A} Y_{t-1} + U_t,
       \qquad
       \mathbf{A} =
       \begin{pmatrix}
       A_1 & A_2 & \cdots & A_p \\
       I_k & 0 & \cdots & 0 \\
       & \ddots & & \vdots \\
       0 & & I_k & 0
       \end{pmatrix},

    so every question about the lag polynomial becomes a question about one
    matrix. The eigenvalues of :math:`\mathbf{A}` are the reciprocals of the
    roots of :math:`\det(I - A_1 z - \cdots - A_p z^p)`, the system is stable
    when all of them lie strictly inside the unit circle, and the
    moving-average matrix at lead :math:`h` is the leading :math:`k \times k`
    block of :math:`\mathbf{A}^h`.

    Args:
        ar_coeffs: The coefficients :math:`A_1, \dots, A_p`: a ``(p,)``
            sequence for a scalar autoregression, or a ``(p, k, k)`` stack
            with ``ar_coeffs[i][r, c]`` the effect of variable ``c`` at lag
            ``i + 1`` on equation ``r``.

    Returns:
        The ``(k * p, k * p)`` companion matrix: the lag matrices side by
        side in the top ``k`` rows and an identity on the block sub-diagonal.
        For ``p = 1`` it is :math:`A_1` itself.

    Raises:
        DimensionError: If ``ar_coeffs`` is neither one- nor
            three-dimensional, if its matrices are not square, or if it
            holds no lag.
        NumericalError: If any coefficient is not finite.

    Note:
        The argument is read as the coefficients of
        :math:`y_t = \sum_i A_i y_{t-i} + u_t`. A polynomial written with
        plus signs, such as the moving-average polynomial
        :math:`\theta(L) = 1 + \theta_1 L + \cdots + \theta_q L^q`, has to be
        passed negated for its roots to be the ones tested, which is what
        :meth:`~cultivars_engine._internals._assessments._StabilityAssessment.is_invertible`
        documents for its own argument.

    See Also:
        * :func:`_companion_spectral_radius` -- the largest eigenvalue
          modulus of this matrix, the number a stability verdict reads.
        * :func:`_moving_average_from_stack` -- the leading blocks of its
          powers.
        * :func:`_selector_matrix` -- the matrix that reads those blocks.
        * :class:`~cultivars_engine._internals._assessments._StabilityAssessment`
          -- the record that classifies the roots.

    References:
        Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
        Analysis*. Springer. Chapter 2.

        Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University
        Press. Chapter 1.

    Example:
        For the AR(2) :math:`y_t = 0.5 y_{t-1} + 0.3 y_{t-2} + u_t` the
        eigenvalue moduli are the reciprocals of the roots of
        :math:`1 - 0.5 z - 0.3 z^2`:

        >>> import numpy as np
        >>> companion = _companion_matrix([0.5, 0.3])
        >>> companion.tolist()
        [[0.5, 0.3], [1.0, 0.0]]
        >>> moduli = np.sort(np.abs(np.linalg.eigvals(companion)))
        >>> roots = np.roots([-0.3, -0.5, 1.0])
        >>> bool(np.allclose(moduli, np.sort(1.0 / np.abs(roots))))
        True

        A matrix stack keeps the lag matrices in the top block row:

        >>> A = np.array([[[0.5, 0.1], [0.0, 0.4]], [[0.2, 0.0], [0.0, 0.1]]])
        >>> wide = _companion_matrix(A)
        >>> wide.shape, bool(np.array_equal(wide[:2], np.hstack([A[0], A[1]])))
        ((4, 4), True)
        >>> _companion_matrix(np.eye(2))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: AR coefficients must be rank 1 (scalar) or ...
    """
    ar = _as_coefficient_stack(ar_coeffs)
    p, k = ar.shape[0], ar.shape[1]
    if p < 1:
        raise DimensionError("companion_matrix requires at least one lag (p >= 1).")
    size = k * p
    companion = np.zeros((size, size), dtype=np.float64)
    companion[:k, :] = np.concatenate([ar[i] for i in range(p)], axis=1)
    if p > 1:
        companion[k:, : k * (p - 1)] = np.eye(k * (p - 1))
    return companion


def _selector_matrix(k: int, p: int) -> npt.NDArray[np.float64]:
    r"""The selector :math:`J = [I_k, 0, \dots, 0]` that reads the leading block.

    The companion state stacks :math:`p` lags of the :math:`k` variables,
    and :math:`J` picks out the current one: :math:`y_t = J Y_t`. Sandwiching
    a companion power between :math:`J` and its transpose projects it back
    to the original variables, which is the textbook statement of the
    reduced-form moving-average matrices,

    .. math::

       \Psi_h = J \mathbf{A}^h J^\top .

    Args:
        k: System dimension, at least one.
        p: Lag order, at least one.

    Returns:
        The ``(k, k * p)`` matrix with an identity in its first ``k``
        columns and zeros elsewhere.

    Raises:
        DimensionError: If ``k`` or ``p`` is below one.

    Note:
        Nothing in either distribution calls this at present. The code that
        needs :math:`J \mathbf{A}^h J^\top` slices the leading block
        directly, as :func:`_moving_average_from_stack` does, which is the
        same number without forming two extra products. The function is kept
        as the explicit form of that slice.

    See Also:
        * :func:`_companion_matrix` -- the matrix whose powers it reads.
        * :func:`_moving_average_from_stack` -- the same blocks by slicing.

    References:
        Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
        Analysis*. Springer. Chapter 2.

    Example:
        The sandwich equals the slice at every lead:

        >>> import numpy as np
        >>> _selector_matrix(2, 2).tolist()
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        >>> A = np.array([[[0.5, 0.1], [0.0, 0.4]], [[0.2, 0.0], [0.0, 0.1]]])
        >>> J, companion = _selector_matrix(2, 2), _companion_matrix(A)
        >>> psi = _moving_average_from_stack(A, 5)
        >>> powers = [J @ np.linalg.matrix_power(companion, h) @ J.T for h in range(5)]
        >>> bool(np.allclose(psi, powers))
        True
        >>> _selector_matrix(2, 0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: selector_matrix requires k >= 1 and p >= 1; ...
    """
    if k < 1 or p < 1:
        raise DimensionError(f"selector_matrix requires k >= 1 and p >= 1; got k={k}, p={p}.")
    selector = np.zeros((k, k * p), dtype=np.float64)
    selector[:, :k] = np.eye(k)
    return selector


def _n_deterministic(trend: str) -> int:
    """Number of deterministic regressors a trend specification implies.

    The three codes are nested: ``"n"`` is no deterministic term, ``"c"`` a
    constant, and ``"ct"`` a constant and a linear trend, so the count is
    also the column at which the lag block of a design starts. Every offset
    into a coefficient vector that sits behind the deterministic block is
    computed from this number.

    Args:
        trend: ``"n"``, ``"c"`` or ``"ct"``.

    Returns:
        ``0``, ``1`` or ``2``.

    Raises:
        SpecificationError: If ``trend`` is not one of the three codes. The
            message lists them.

    See Also:
        * :func:`_deterministic_columns` -- the block this counts.
        * :data:`~cultivars_engine._core._defaults._TREND_WIDTH` -- the
          table it reads.
        * :data:`~cultivars_engine.typing.Trend` -- the alias for the codes.

    Example:
        >>> [_n_deterministic(code) for code in ("n", "c", "ct")]
        [0, 1, 2]
        >>> _n_deterministic("t")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: trend must be one of ('n', 'c', 'ct'); ...
    """
    try:
        return _TREND_WIDTH[trend]
    except KeyError:
        raise SpecificationError(
            f"trend must be one of {tuple(_TREND_WIDTH)}; got {trend!r}."
        ) from None


def _deterministic_columns(trend: str, nobs: int, *, start: int = 1) -> npt.NDArray[np.float64]:
    r"""Build the deterministic regressor block of a design.

    Row :math:`i` of the block is :math:`d_t = (1, t)^\top` truncated to the
    terms the trend code asks for, with :math:`t = \text{start} + i`. The
    time index is absolute, not relative to the block: a conditional sample
    that begins at observation :math:`p + 1` passes ``start = p + 1`` and a
    forecast that continues a sample of :math:`n` observations passes
    ``start = n + 1``, so the trend coefficient estimated on one block means
    the same thing on the other.

    Args:
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        nobs: Number of rows.
        start: Time index of the first row. The default of one numbers the
            rows :math:`1, \dots, \text{nobs}`.

    Returns:
        An ``(nobs, d)`` array with ``d`` from :func:`_n_deterministic`:
        no columns for ``"n"``, a column of ones for ``"c"``, and ones
        followed by the time index for ``"ct"``.

    Raises:
        SpecificationError: If ``trend`` is not one of the three codes.

    Note:
        ``nobs`` is not checked here. A negative count reaches NumPy and
        raises its ``ValueError``; every caller passes an effective sample
        size it has already validated.

    See Also:
        * :func:`_n_deterministic` -- the width of the block.
        * :func:`_lag_matrix` -- the block that follows it in a design.
        * :func:`_conditional_design` -- the two assembled for a univariate
          autoregression.

    Example:
        A block for the three observations that follow the first, and the
        block a two-step forecast appends to them:

        >>> _deterministic_columns("ct", 3, start=2)
        array([[1., 2.],
               [1., 3.],
               [1., 4.]])
        >>> _deterministic_columns("ct", 2, start=5)[:, 1].tolist()
        [5.0, 6.0]
        >>> _deterministic_columns("c", 2).tolist(), _deterministic_columns("n", 2).shape
        ([[1.0], [1.0]], (2, 0))
    """
    width = _n_deterministic(trend)
    out = np.empty((nobs, width), dtype=np.float64)
    if width >= 1:
        out[:, 0] = 1.0
    if width == 2:
        out[:, 1] = np.arange(start, start + nobs, dtype=np.float64)
    return out


def _trailing_lag(
    series: npt.NDArray[np.float64], *, delay: int, length: int
) -> npt.NDArray[np.float64]:
    r"""Take the last ``length`` values of ``series`` shifted back by ``delay``.

    For a series :math:`z_1, \dots, z_n` and an effective sample made of the
    last ``length`` periods, the result is :math:`z_{t - d}` for each period
    :math:`t` of that sample, with :math:`d` the delay. It is the slice a
    regime-indexed model needs to line its transition variable up with an
    already-trimmed effective sample. Deriving the trim from ``length``
    rather than recomputing it from an order and a delay keeps the result
    correct when the delay was *searched*: the selected delay can be shorter
    than the one that set the trim.

    Args:
        series: The full-length variable to slice, time along the first
            axis.
        delay: Periods to shift back, zero or more. Zero returns the last
            ``length`` values themselves.
        length: Length of the effective sample to align with.

    Returns:
        The ``length`` values :math:`z_{n - \text{length} - d + 1}, \dots,
        z_{n - d}`. It is a view of ``series``, not a copy.

    Raises:
        DimensionError: If the requested window runs off the front of the
            series, which means the caller trimmed by less than ``delay``.

    See Also:
        * :func:`_lag_matrix` -- several lags at once, as columns.
        * :class:`~cultivars_engine._internals._results._ObservedRegimeResult`
          -- the record whose ``threshold_values`` are built this way.

    Example:
        A series of six with an effective sample of three: at delay two the
        sample periods 4, 5, 6 read the values of periods 2, 3, 4.

        >>> import numpy as np
        >>> z = np.arange(6.0)
        >>> _trailing_lag(z, delay=2, length=3)
        array([1., 2., 3.])
        >>> _trailing_lag(z, delay=0, length=3)
        array([3., 4., 5.])
        >>> _trailing_lag(z, delay=4, length=3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: a lag of 4 needs at least 4 observations ...
    """
    n = series.shape[0]
    start = n - length
    if start - delay < 0:
        raise DimensionError(
            f"a lag of {delay} needs at least {delay} observations ahead of an "
            f"effective sample of {length}; the series has {n}."
        )
    return series[start - delay : n - delay]


def _lag_matrix(
    y: npt.NDArray[np.float64], order: int, *, start: int | None = None
) -> npt.NDArray[np.float64]:
    r"""Build the matrix of lagged levels :math:`[y_{t-1}, \dots, y_{t-p}]`.

    Row :math:`i` holds the :math:`p` values that precede observation
    ``start + i``, most recent first. A two-dimensional ``y`` of shape
    ``(n, k)`` is lagged as a block: the first ``k`` columns are
    :math:`y_{t-1}`, the next ``k`` are :math:`y_{t-2}`, and so on, which is
    the column order every vector design in the package uses and the order
    in which a coefficient matrix reshapes to an ``(p, k, k)`` stack.

    Args:
        y: The series, ``(n,)`` or ``(n, k)``, time down the rows.
        order: Number of lags :math:`p`; ``0`` yields a matrix with no
            columns.
        start: First time index retained, counted from zero. Defaults to
            ``order``, which drops exactly the observations that have no
            complete lag history. A larger value drops more, which is how
            two designs of different order are put on a common sample.

    Returns:
        An ``(n - start, order)`` array for a one-dimensional series and
        ``(n - start, order * k)`` for a panel.

    Raises:
        DimensionError: If ``start`` is smaller than ``order``, which would
            reference lags before the beginning of the series.

    See Also:
        * :func:`_deterministic_columns` -- the block that precedes this one
          in a design.
        * :func:`_conditional_design` -- target, deterministic block and lag
          block together.
        * :func:`_trailing_lag` -- one lag aligned to a trimmed sample.

    Example:
        >>> import numpy as np
        >>> _lag_matrix(np.arange(5.0), 2)
        array([[1., 0.],
               [2., 1.],
               [3., 2.]])
        >>> _lag_matrix(np.arange(5.0), 2, start=3)
        array([[2., 1.],
               [3., 2.]])

        A panel is lagged block by block, lag one first:

        >>> panel = np.arange(10.0).reshape(5, 2)
        >>> _lag_matrix(panel, 2)[0].tolist()
        [2.0, 3.0, 0.0, 1.0]
        >>> _lag_matrix(np.arange(5.0), 0).shape
        (5, 0)
        >>> _lag_matrix(np.arange(5.0), 2, start=1)
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: start (1) must be at least order (2).
    """
    n = y.shape[0]
    first = order if start is None else start
    if first < order:
        raise DimensionError(f"start ({first}) must be at least order ({order}).")
    if order == 0:
        return np.zeros((n - first, 0), dtype=np.float64)
    return np.column_stack([y[first - i : n - i] for i in range(1, order + 1)])


def _conditional_design(
    y: npt.NDArray[np.float64], order: int, trend: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    r"""Build the target and regressor matrix for a conditional least-squares fit.

    The autoregression

    .. math::

       y_t = \delta^\top d_t + \phi_1 y_{t-1} + \cdots + \phi_p y_{t-p} + e_t,
       \qquad t = p + 1, \dots, n,

    is fitted *conditionally* on its first :math:`p` observations: they
    appear only as regressors, and the effective sample is the
    :math:`n - p` periods that have a complete lag history. The
    deterministic block keeps the time index of the full sample, so the
    first retained row carries :math:`t = p + 1`, not :math:`t = 1`.

    Args:
        y: The series, time along the first axis.
        order: Autoregressive order :math:`p`.
        trend: ``"n"``, ``"c"`` or ``"ct"``.

    Returns:
        ``(target, design, nobs)``: ``target`` is ``y[order:]``, ``design``
        is the ``(nobs, d + order)`` matrix with the deterministic block
        ahead of the lag block, and ``nobs`` is the effective sample size
        ``n - order``.

    Raises:
        DimensionError: If the series is not longer than ``order``.
        SpecificationError: If ``trend`` is not one of the three codes.

    Note:
        The check is only that one row survives. Whether ``nobs`` exceeds
        the number of regressors, so that the least-squares problem is
        determined, is the caller's to establish.

    See Also:
        * :func:`_deterministic_columns` and :func:`_lag_matrix` -- the two
          blocks it stacks.
        * :class:`~cultivars_engine._internals._models._AutoRegressionModel`
          -- whose conditional-sum-of-squares fit solves this design.

    Example:
        The layout on a short series, then least squares on the design
        recovering an AR(1) with an intercept:

        >>> import numpy as np
        >>> target, design, nobs = _conditional_design(np.arange(6.0), 2, "c")
        >>> target.tolist(), nobs, design[0].tolist()
        ([2.0, 3.0, 4.0, 5.0], 4, [1.0, 1.0, 0.0])
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(400)
        >>> for t in range(1, 400):
        ...     y[t] = 1.0 + 0.6 * y[t - 1] + rng.standard_normal()
        >>> target, design, nobs = _conditional_design(y, 1, "c")
        >>> const, phi = np.linalg.lstsq(design, target, rcond=None)[0]
        >>> design.shape, bool(abs(phi - 0.6) < 0.05), bool(abs(const - 1.0) < 0.05)
        ((399, 2), True, True)
        >>> _conditional_design(np.arange(2.0), 2, "c")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: series of length 2 is too short for a ...
    """
    n = y.shape[0]
    if n <= order:
        raise DimensionError(
            f"series of length {n} is too short for a conditional design of order {order}."
        )
    eff = n - order
    det = _deterministic_columns(trend, eff, start=order + 1)
    lags = _lag_matrix(y, order)
    return y[order:], np.column_stack([det, lags]), eff


def _conditional_instruments(
    differential: npt.NDArray[np.float64],
    extra: npt.NDArray[np.float64] | None,
    *,
    horizon: int,
    lags: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Target and instrument matrix of a Giacomini-White regression.

    The test of conditional predictive ability regresses the loss
    differential :math:`d_t` on instruments :math:`h_t` known when the
    forecast was made and asks whether any of them predicts it. A loss
    indexed by its forecast origin :math:`t` is realized at
    :math:`t + \tau`, with :math:`\tau` the horizon, so the most recent
    differential *known* at origin :math:`t` is :math:`d_{t - \tau}`, not
    :math:`d_{t-1}`. With :math:`q` lagged differentials the instrument row
    is

    .. math::

       h_t = (1,\; d_{t - \tau},\; \dots,\; d_{t - \tau - q + 1},\;
       x_t^\top)^\top,

    and the sample loses its first :math:`\tau + q - 1` origins. A constant
    leads, and any caller instruments :math:`x_t` follow, trimmed to the
    same origins.

    Args:
        differential: ``(T,)`` loss differential by origin.
        extra: Optional ``(T, m)`` caller instruments, each row known at
            that origin, or ``None``.
        horizon: The forecast horizon :math:`\tau` behind the differential.
        lags: Lagged differentials :math:`q` to include; ``0`` keeps only
            the constant and ``extra``, and then no origin is dropped.

    Returns:
        ``(target, instruments)``: the differential over the retained
        origins and its ``(T - drop, 1 + lags + m)`` instrument matrix, with
        ``drop = horizon + lags - 1`` when ``lags`` is positive and zero
        otherwise.

    Note:
        Nothing is validated here. A differential shorter than ``drop``
        reaches NumPy and raises its ``ValueError``;
        :func:`~cultivars.forecast.comparison.giacomini_white` checks the
        number of origins against the number of instruments before it
        calls.

    See Also:
        * :func:`~cultivars.forecast.comparison.giacomini_white` -- the test
          built on this design.
        * :class:`~cultivars.forecast.comparison.ForecastComparison` --
          which runs it with a constant and one lag.

    References:
        Giacomini, R., & White, H. (2006). Tests of conditional predictive
        ability. *Econometrica*, 74(6), 1545-1578.

    Example:
        At horizon two with one lag, the differential at origin :math:`t` is
        paired with the one from two origins earlier and the first two
        origins are lost:

        >>> import numpy as np
        >>> d = np.arange(6.0)
        >>> target, h = _conditional_instruments(d, None, horizon=2, lags=1)
        >>> target, h[:, 1]
        (array([2., 3., 4., 5.]), array([0., 1., 2., 3.]))

        Caller instruments are appended after the lags and trimmed with
        them; with no lag only the constant and the caller columns remain:

        >>> x = np.arange(12.0).reshape(6, 2)
        >>> _, wide = _conditional_instruments(d, x, horizon=1, lags=2)
        >>> wide.shape, wide[0].tolist()
        ((4, 5), [1.0, 1.0, 0.0, 4.0, 5.0])
        >>> _conditional_instruments(d, None, horizon=3, lags=0)[1].shape
        (6, 1)
    """
    drop = horizon + lags - 1 if lags > 0 else 0
    count = differential.shape[0] - drop
    columns = [np.ones(count)]
    for j in range(lags):
        offset = horizon + j
        columns.append(differential[drop - offset : drop - offset + count])
    if extra is not None:
        columns.append(extra[drop:])
    return differential[drop:], np.column_stack(columns)


def _psd_sqrt(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""A matrix square root valid for symmetric positive-semidefinite input.

    From the eigendecomposition :math:`\Sigma = V \Lambda V^\top` the factor
    is

    .. math::

       S = V \Lambda_+^{1/2}, \qquad S S^\top = \Sigma,

    with :math:`\Lambda_+` the eigenvalues clipped at zero. Negative
    eigenvalues arising from round-off are removed that way, so a covariance
    that is singular or marginally indefinite still yields a usable factor
    rather than a NaN. It is the factor to use for drawing
    :math:`S z \sim \mathcal{N}(0, \Sigma)` from a state covariance that
    loses rank, as the covariance of a companion-form state always does.

    Args:
        matrix: A symmetric positive-semidefinite ``(n, n)`` matrix.

    Returns:
        An ``(n, n)`` factor ``S`` with ``S @ S.T`` equal to ``matrix``. It
        is neither triangular nor symmetric: its columns are the
        eigenvectors scaled by the root eigenvalues, in ascending order.

    Raises:
        DimensionError: If ``matrix`` is not square.
        NumericalError: If the eigenvalues are not finite, which is what a
            non-finite entry produces.

    Note:
        The clip has no size limit. A matrix with a genuinely negative
        eigenvalue is factored as its positive-semidefinite part without a
        warning, and ``S @ S.T`` then differs from the input by that
        eigenvalue's contribution. Symmetry is not checked either: only the
        lower triangle is read.

    See Also:
        * :func:`_lower_cholesky` -- the triangular factor, which requires
          positive definiteness and is the one that carries an identifying
          ordering.
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- which draws state and observation disturbances through this
          factor.

    References:
        Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th
        ed.). Johns Hopkins University Press.

    Example:
        A rank-one covariance has no Cholesky factor and has this one:

        >>> import numpy as np
        >>> sigma = np.ones((2, 2))
        >>> root = _psd_sqrt(sigma)
        >>> bool(np.allclose(root @ root.T, sigma))
        True
        >>> _lower_cholesky(sigma, "sigma")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: sigma is not positive definite, so no ...

        An indefinite matrix is clipped, not refused; the eigenvalue of
        :math:`-1` is dropped and the eigenvalue of :math:`3` kept:

        >>> clipped = _psd_sqrt(np.array([[1.0, 2.0], [2.0, 1.0]]))
        >>> (clipped @ clipped.T).round(6).tolist()
        [[1.5, 1.5], [1.5, 1.5]]
        >>> _psd_sqrt(np.ones((2, 3)))
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: psd_sqrt requires a square matrix; got (2, 3).
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise DimensionError(f"psd_sqrt requires a square matrix; got {matrix.shape}.")
    eigvals, eigvecs = np.linalg.eigh(matrix)
    if not np.all(np.isfinite(eigvals)):
        raise NumericalError("psd_sqrt eigendecomposition produced non-finite values.")
    root = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 0.0, None)))
    return np.asarray(root, dtype=np.float64)


def _as_coefficient_stack(ar_coeffs: npt.ArrayLike) -> npt.NDArray[np.float64]:
    r"""Return autoregressive coefficients as a ``(p, k, k)`` float stack.

    The one place where the scalar and the matrix conventions meet. A scalar
    autoregression is written as a flat sequence
    :math:`(\phi_1, \dots, \phi_p)` and a vector one as a stack of
    :math:`k \times k` matrices; reshaping the first to ``(p, 1, 1)`` lets
    the companion form, the spectral radius and the moving-average
    recursion be written once for both.

    Args:
        ar_coeffs: A ``(p,)`` sequence of scalar coefficients or a
            ``(p, k, k)`` stack of lag matrices.

    Returns:
        A ``(p, k, k)`` ``float64`` array, with ``k = 1`` for scalar input.
        An empty sequence returns shape ``(0, 1, 1)``.

    Raises:
        DimensionError: If the input is neither one- nor three-dimensional,
            or its trailing dimensions are not square. A single
            ``(k, k)`` matrix is refused: a VAR(1) is passed as
            ``matrix[None]``.
        NumericalError: If any coefficient is not finite.

    See Also:
        * :func:`_companion_matrix` -- the only caller.

    Example:
        >>> import numpy as np
        >>> _as_coefficient_stack([0.5, 0.3]).shape
        (2, 1, 1)
        >>> _as_coefficient_stack(0.5 * np.eye(2)[None]).shape
        (1, 2, 2)
        >>> _as_coefficient_stack(np.eye(2))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: AR coefficients must be rank 1 (scalar) or ...
        >>> _as_coefficient_stack([0.5, np.nan])
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: AR coefficients contain non-finite values.
    """
    ar = np.asarray(ar_coeffs, dtype=np.float64)
    if ar.ndim == 1:
        ar = ar.reshape(ar.shape[0], 1, 1)
    elif ar.ndim == 3:
        if ar.shape[1] != ar.shape[2]:
            raise DimensionError(
                f"Matrix AR coefficients must be square; got trailing dimensions "
                f"{ar.shape[1]}x{ar.shape[2]}."
            )
    else:
        raise DimensionError(
            f"AR coefficients must be rank 1 (scalar) or rank 3 (matrix); got rank {ar.ndim}."
        )
    if not np.all(np.isfinite(ar)):
        raise NumericalError("AR coefficients contain non-finite values.")
    return ar


def _link_matrix(
    unit: int,
    *,
    weights: npt.ArrayLike,
    unit_of_column: Sequence[int],
    variable_of_column: Sequence[int],
) -> npt.NDArray[np.float64]:
    r"""The link matrix :math:`W_i` with :math:`z_{it} = W_i x_t` for one unit.

    A global VAR conditions each unit's variables :math:`x_{it}` on foreign
    aggregates :math:`x^*_{it} = \sum_j w_{ij} x_{jt}`, the weighted
    averages of the same variables in the other units. Stacking the unit's
    own variables above its star variables,

    .. math::

       z_{it} = \begin{pmatrix} x_{it} \\ x^*_{it} \end{pmatrix} = W_i x_t,

    writes both as a matrix acting on the global vector :math:`x_t`: the
    own rows are plain selections out of it, and the star rows are the
    weighted combinations
    :func:`~cultivars_engine._core._polynomials._star_variables` computes.
    Expressing the foreign variables this way is the whole trick behind a
    global system. Once every unit's equations are written against
    :math:`x_t` rather than against its own private mixture, they stack into
    one square system that can be solved.

    Args:
        unit: Index of the unit, a row of ``weights``.
        weights: A validated ``(n_units, n_units)`` weight matrix;
            ``weights[i, j]`` is the weight unit ``i`` places on unit ``j``.
        unit_of_column: Owning unit index for each of the ``k`` global
            columns.
        variable_of_column: Variable identity for each global column, shared
            across units so that like is averaged with like.

    Returns:
        A ``(2 * k_i, k)`` array for a unit that owns ``k_i`` global
        columns: its own rows first, in panel order, then one star row per
        own variable in the same order.

    Note:
        A star row sums the weights over the units that have the variable.
        When some unit lacks it, the row sums to less than one; the weights
        are not renormalized, here or in
        :func:`~cultivars_engine._core._polynomials._star_variables`, so
        the two agree exactly. Nothing is validated: the label sequences
        and the weight matrix are checked by the caller.

    See Also:
        * :func:`~cultivars_engine._core._polynomials._star_variables` --
          the star series themselves, computed from the panel.
        * :func:`~cultivars_engine._internals._solvers._solve_global` --
          which stacks the unit equations through these matrices.
        * :class:`~cultivars.multivariate.reduced_form.closed_global.GVAR`
          -- the public model.

    References:
        Pesaran, M. H., Schuermann, T., & Weiner, S. M. (2004). Modeling
        regional interdependencies using a global error-correcting
        macroeconometric model. *Journal of Business & Economic Statistics*,
        22(2), 129-162.

    Example:
        Three units; the first two carry two variables and the third only
        the first. Applied to the global panel, the link matrix of unit 0
        returns its own columns and exactly the star series built from the
        data:

        >>> import numpy as np
        >>> from cultivars_engine._core._polynomials import _star_variables
        >>> weights = np.array([[0.0, 0.6, 0.4], [0.5, 0.0, 0.5], [0.3, 0.7, 0.0]])
        >>> owners, kinds = (0, 0, 1, 1, 2), (0, 1, 0, 1, 0)
        >>> link = _link_matrix(0, weights=weights, unit_of_column=owners, variable_of_column=kinds)
        >>> link.shape, link[2].tolist(), link[3].tolist()
        ((4, 5), [0.0, 0.0, 0.6, 0.0, 0.4], [0.0, 0.0, 0.0, 0.6, 0.0])
        >>> panel = np.random.default_rng(0).standard_normal((20, 5))
        >>> stars = _star_variables(
        ...     panel, weights, unit_of_column=owners, variable_of_column=kinds
        ... )
        >>> own, star = np.hsplit(panel @ link.T, 2)
        >>> bool(np.allclose(own, panel[:, :2])), bool(np.allclose(star, stars[0]))
        (True, True)
    """
    matrix = np.asarray(weights, dtype=np.float64)
    owners = tuple(int(u) for u in unit_of_column)
    kinds = tuple(int(v) for v in variable_of_column)
    width = len(owners)
    own = [c for c in range(width) if owners[c] == unit]
    rows = [np.eye(width, dtype=np.float64)[c] for c in own]
    for column in own:
        row = np.zeros(width, dtype=np.float64)
        for source in range(width):
            if kinds[source] == kinds[column]:
                row[source] += matrix[unit, owners[source]]
        rows.append(row)
    return np.vstack(rows)


def _lower_cholesky(matrix: npt.NDArray[np.float64], label: str) -> npt.NDArray[np.float64]:
    r"""The lower Cholesky factor, with a numerical error rather than LinAlgError.

    For a positive-definite :math:`\Sigma` the factor is the unique
    lower-triangular :math:`P` with positive diagonal and

    .. math::

       \Sigma = P P^\top .

    In a structural model it is more than a factorization: with
    :math:`u_t = P \varepsilon_t` the first variable responds on impact to
    the first shock only, the second to the first two, and so on, so the
    order of the rows is a recursive identifying restriction. The matrix is
    symmetrized first, so a covariance that is symmetric only to rounding
    does not fail on the asymmetry.

    Args:
        matrix: A symmetric ``(k, k)`` matrix expected to be positive
            definite.
        label: What the matrix is, for the error message, as a noun phrase
            that can start a sentence (``"the long-run covariance"``).

    Returns:
        The ``(k, k)`` lower-triangular factor of ``(matrix + matrix.T) / 2``.

    Raises:
        NumericalError: If the matrix is not positive definite, which means
            one innovation is an exact linear combination of the others and
            no factorization into ``k`` independent shocks exists.

    Note:
        Only the failure of the factorization is translated. A matrix that
        holds a NaN is returned as a factor of NaNs, and one that is not
        square raises NumPy's ``ValueError`` from the symmetrization; both
        are excluded for every caller by the covariance validation
        upstream.

    See Also:
        * :func:`_psd_sqrt` -- a factor that survives a singular covariance,
          at the price of not being triangular.
        * :func:`_orthogonal_from_angles` -- the rotations that turn this
          factor into every other one.
        * :class:`~cultivars.multivariate.structural.zero_restrictions.RecursiveSVAR`
          -- the model that declares the ordering this factor imposes.

    References:
        Sims, C. A. (1980). Macroeconomics and reality. *Econometrica*, 48(1),
        1-48.

        Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th
        ed.). Johns Hopkins University Press.

    Example:
        The factor reproduces the covariance and is triangular, and a
        singular covariance is refused in the model's terms:

        >>> import numpy as np
        >>> sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
        >>> factor = _lower_cholesky(sigma, "sigma_u")
        >>> bool(np.allclose(factor @ factor.T, sigma)), float(factor[0, 1])
        (True, 0.0)
        >>> _lower_cholesky(np.ones((2, 2)), "sigma_u")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: sigma_u is not positive definite, so no ...
    """
    try:
        return np.linalg.cholesky(0.5 * (matrix + matrix.T))
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            f"{label} is not positive definite, so no factorization into "
            "independent shocks exists; one innovation is an exact linear "
            "combination of the others."
        ) from error


def _long_run_matrix(
    coefficients: npt.NDArray[np.float64],
    ma_coefficients: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    r"""The cumulated response of a closed system to its innovations, in closed form.

    For a stable VARMA with autoregressive matrices :math:`A_i` and
    moving-average matrices :math:`M_j`, the responses to a reduced-form
    innovation cumulate to

    .. math::

       \Xi = \sum_{h=0}^{\infty} \Psi_h
           = (I - A_1 - \cdots - A_p)^{-1} (I + M_1 + \cdots + M_q)
           = A(1)^{-1} M(1),

    the sum of the moving-average matrices without truncating the infinite
    series. A pure autoregression passes no moving-average stack and gets
    :math:`A(1)^{-1}`. It is the object long-run identification restricts:
    :math:`\Xi P` is the permanent effect of the structural shocks on the
    levels of variables that enter the system in differences.

    Args:
        coefficients: ``(p, k, k)`` autoregressive stack; ``p = 0`` is
            allowed and contributes nothing.
        ma_coefficients: Optional ``(q, k, k)`` moving-average stack, with
            the sign convention :math:`u_t + M_1 u_{t-1} + \cdots`.

    Returns:
        The ``(k, k)`` long-run impact matrix of the innovations.

    Raises:
        SpecificationError: If the autoregressive polynomial has a unit
            root, in which case cumulated responses diverge and no long-run
            object exists; difference the integrated variables first, which
            is what Blanchard and Quah do with output.

    Warning:
        The unit root is detected as :math:`|\det A(1)| < 10^{-12}`, an
        absolute threshold on a number that is the product of the :math:`k`
        eigenvalues of :math:`A(1)` and so shrinks geometrically with the
        dimension. A stable and well-conditioned system is refused once
        that product falls below the threshold: eight variables with
        :math:`A(1) = 0.03 I` are, since :math:`0.03^8 < 10^{-12}`. The
        example shows it.

    See Also:
        * :func:`_moving_average_from_stack` -- the matrices this sums.
        * :func:`_lower_cholesky` -- the factor of the long-run covariance
          :math:`\Xi \Sigma_u \Xi^\top` that the Blanchard-Quah scheme takes.
        * :class:`~cultivars.multivariate.structural.zero_restrictions.LongRunSVAR`
          -- the model that restricts :math:`\Xi P`.

    References:
        Blanchard, O. J., & Quah, D. (1989). The dynamic effects of aggregate
        demand and supply disturbances. *American Economic Review*, 79(4),
        655-673.

        Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
        Analysis*. Springer. Chapter 2.

    Example:
        The closed form equals the truncated sum of the moving-average
        matrices, and a moving-average part multiplies it by :math:`M(1)`:

        >>> import numpy as np
        >>> A = np.array([[[0.5, 0.1], [0.0, 0.4]], [[0.2, 0.0], [0.0, 0.1]]])
        >>> total = _long_run_matrix(A)
        >>> bool(np.allclose(total, _moving_average_from_stack(A, 400).sum(axis=0)))
        True
        >>> _long_run_matrix(np.array([[[0.5]]]), np.array([[[0.4]]])).round(6).tolist()
        [[2.8]]
        >>> _long_run_matrix(np.array([[[1.0]]]))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the autoregressive polynomial has a ...

        The refusal the warning describes, on a system whose largest root is
        0.97:

        >>> _long_run_matrix(0.97 * np.eye(7)[None]).shape
        (7, 7)
        >>> _long_run_matrix(0.97 * np.eye(8)[None])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the autoregressive polynomial has a ...
    """
    k = int(coefficients.shape[1])
    identity = np.eye(k)
    ar_sum = coefficients.sum(axis=0) if coefficients.shape[0] else np.zeros((k, k))
    ma_sum = identity + (
        ma_coefficients.sum(axis=0)
        if ma_coefficients is not None and ma_coefficients.shape[0]
        else 0.0
    )
    lhs = identity - ar_sum
    if abs(float(np.linalg.det(lhs))) < 1e-12:
        raise SpecificationError(
            "the autoregressive polynomial has a (near-)unit root, so cumulated "
            "responses diverge and the long-run impact matrix does not exist. "
            "Long-run identification lives in a stationary representation: "
            "difference the integrated variables first."
        )
    return np.linalg.solve(lhs, ma_sum)


def _orthogonal_from_angles(angles: npt.NDArray[np.float64], size: int) -> npt.NDArray[np.float64]:
    r"""Compose Givens rotations into a special orthogonal matrix.

    A Givens rotation :math:`G_{ij}(\theta)` is the identity except in the
    :math:`(i, j)` coordinate plane, where it is

    .. math::

       \begin{pmatrix} \cos\theta & -\sin\theta \\
       \sin\theta & \cos\theta \end{pmatrix},

    and the matrix returned is their product over the planes in row-major
    order,

    .. math::

       Q(\theta) = \prod_{i < j} G_{ij}(\theta_{ij}) .

    One rotation per coordinate plane, ``size (size - 1) / 2`` in all, which
    is exactly the dimension of the rotation group: the parameterization is
    neither redundant nor short, so a search over the angles is a search over
    rotations with no flat directions built in. Reflections -- the other
    component of the orthogonal group -- are unreachable by construction;
    callers that need them compose a fixed sign flip, which is how a shock
    and its negative differ anyway.

    Args:
        angles: The plane-rotation angles in radians, in the row-major plane
            order ``(0, 1), (0, 2), ..., (size - 2, size - 1)``. Any shape
            with the right number of entries; it is flattened.
        size: Matrix dimension.

    Returns:
        A ``(size, size)`` orthogonal matrix with determinant one. Zero
        angles give the identity, and ``size = 1`` with no angle gives
        ``[[1.]]``.

    Raises:
        DimensionError: If the angle count does not match the plane count.

    Note:
        The map from angles to rotations is onto but not one-to-one: angles
        that differ by :math:`2\pi` give the same matrix, and the factors do
        not commute, so the order of the planes is part of the
        parameterization. An optimizer over the angles needs no constraint,
        which is the reason to use it.

    See Also:
        * :func:`_lower_cholesky` -- the factor these rotations are applied
          to: every :math:`B` with :math:`B B^\top = \Sigma_u` is
          :math:`P Q` for some orthogonal :math:`Q`.
        * :class:`~cultivars_engine._internals._objectives._MixedHorizonObjective`
          and
          :class:`~cultivars_engine._internals._objectives._CoDiagonalObjective`
          -- the two objectives that search over the angles.

    References:
        Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th
        ed.). Johns Hopkins University Press.

    Example:
        A quarter turn in the plane, then three angles in three dimensions:

        >>> import numpy as np
        >>> _orthogonal_from_angles(np.array([np.pi / 2]), 2).round(12).tolist()
        [[0.0, -1.0], [1.0, 0.0]]
        >>> Q = _orthogonal_from_angles(np.array([0.3, -1.1, 2.0]), 3)
        >>> bool(np.allclose(Q @ Q.T, np.eye(3))), round(float(np.linalg.det(Q)), 10)
        (True, 1.0)

        A rotated factor reproduces the same covariance:

        >>> factor = _lower_cholesky(np.array([[4.0, 2.0], [2.0, 3.0]]), "sigma")
        >>> rotated = factor @ _orthogonal_from_angles(np.array([0.7]), 2)
        >>> bool(np.allclose(rotated @ rotated.T, factor @ factor.T))
        True
        >>> _orthogonal_from_angles(np.array([0.3]), 3)
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: a 3-dimensional rotation needs 3 angles; got 1.
    """
    expected = size * (size - 1) // 2
    values = np.asarray(angles, dtype=np.float64).ravel()
    if values.shape[0] != expected:
        raise DimensionError(
            f"a {size}-dimensional rotation needs {expected} angles; got {values.shape[0]}."
        )
    out = np.eye(size, dtype=np.float64)
    position = 0
    for i in range(size - 1):
        for j in range(i + 1, size):
            cos = float(np.cos(values[position]))
            sin = float(np.sin(values[position]))
            rotation = np.eye(size, dtype=np.float64)
            rotation[i, i] = cos
            rotation[j, j] = cos
            rotation[i, j] = -sin
            rotation[j, i] = sin
            out = out @ rotation
            position += 1
    return out


def _null_basis(rows: npt.NDArray[np.float64], size: int) -> npt.NDArray[np.float64]:
    r"""An orthonormal basis of the null space of a stack of row constraints.

    For constraint rows :math:`R` the result is a matrix :math:`N` with

    .. math::

       R N = 0, \qquad N^\top N = I_d, \qquad d = n - \operatorname{rank} R,

    so every vector that satisfies the equalities is :math:`N w` for a
    unique :math:`w`, and a unit :math:`w` gives a unit vector. That is how
    zero restrictions on one column of a rotation are removed before the
    sign restrictions are imposed: the search moves to the :math:`d`
    coordinates in which the zeros hold identically.

    Args:
        rows: ``(p, size)`` constraint rows; an empty stack constrains
            nothing.
        size: Ambient dimension :math:`n`.

    Returns:
        A ``(size, d)`` matrix with orthonormal columns. With no rows it is
        the identity.

    Raises:
        SpecificationError: If the constraints leave no direction at all,
            that is, if their rank equals ``size``.

    Note:
        The rank is numerical: a singular value counts when it exceeds
        :data:`~cultivars_engine._core._defaults._RANK_TOL` times the larger
        of one and the largest singular value, so redundant or nearly
        redundant rows cost no dimension. The basis comes from the singular
        value decomposition and is unique only up to a rotation within the
        null space.

    See Also:
        * :func:`_null_basis_or_none` -- the same basis where an empty null
          space is an ordinary outcome and not an error.
        * :func:`_face_projectors` -- which applies it to every subset of
          inequalities.
        * :class:`~cultivars.multivariate.structural.set_identification.SetIdentifiedSVAR`
          -- which reduces its zero restrictions away with it.

    Example:
        One zero restriction in three dimensions leaves a plane, and a
        repeated row leaves the same plane:

        >>> import numpy as np
        >>> rows = np.array([[1.0, 0.0, 0.0]])
        >>> basis = _null_basis(rows, 3)
        >>> basis.shape, bool(np.allclose(rows @ basis, 0.0))
        ((3, 2), True)
        >>> bool(np.allclose(basis.T @ basis, np.eye(2)))
        True
        >>> _null_basis(np.vstack([rows, 2.0 * rows]), 3).shape
        (3, 2)
        >>> _null_basis(np.zeros((0, 3)), 3).shape
        (3, 3)
        >>> _null_basis(np.eye(2), 2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the equality restrictions span the whole ...
    """
    if rows.shape[0] == 0:
        return np.eye(size, dtype=np.float64)
    _, singular, vt = np.linalg.svd(rows, full_matrices=True)
    rank = int(np.sum(singular > _RANK_TOL * max(1.0, float(singular[0]))))
    if rank >= size:
        raise SpecificationError(
            "the equality restrictions span the whole space, leaving no "
            "direction for the shock; drop at least one zero restriction."
        )
    return np.ascontiguousarray(vt[rank:].T)


def _face_projectors(
    inequalities: npt.NDArray[np.float64], *, cap: int = 20000
) -> tuple[npt.NDArray[np.float64], ...]:
    r"""Orthonormal bases of every face span of a polyhedral cone.

    The cone is :math:`\{v : S v \ge 0\}` for inequality rows :math:`S`. An
    extremum of a linear functional over its intersection with the unit
    sphere lies on some face, the set where a subset :math:`\mathcal{A}` of
    the inequalities holds with equality, and on that face the candidate is
    a projection onto the span

    .. math::

       \{v : s_i^\top v = 0 \ \text{for all } i \in \mathcal{A}\}.

    One basis of that span is returned per subset of constraints treated as
    active, from the empty set -- the interior, where the basis is the
    identity -- up to dimension-minus-one constraints, which is as many as
    a face of the sphere intersection can bind generically: one more would
    leave only the origin, which is not on the sphere. The bases depend on
    the restrictions alone, so they are computed once and reused for every
    bound.

    Args:
        inequalities: ``(m, d)`` inequality rows :math:`s^\top v \ge 0`.
        cap: Largest subset count this will enumerate before refusing, since
            the face count is combinatorial in the restrictions.

    Returns:
        The face bases, the empty-set identity first, then subsets in
        increasing size and lexicographic order. Each is ``(d, r)`` with
        orthonormal columns. A subset whose rows span the whole space
        contributes no basis, so the tuple can be shorter than the subset
        count.

    Raises:
        SpecificationError: If the subset count
            :math:`\sum_{j=0}^{\min(m, d - 1)} \binom{m}{j}` exceeds the
            cap.

    Note:
        The count is taken before anything is enumerated, so a refusal is
        immediate. Whether a face is *feasible*, that is, whether it
        contains a point satisfying the inactive inequalities, is not
        decided here; :func:`_sphere_extrema` tests each candidate.

    See Also:
        * :func:`_sphere_extrema` -- the bounds read off these bases.
        * :func:`_null_basis_or_none` -- the basis of one subset.
        * :class:`~cultivars.multivariate.structural.set_identification.SetIdentifiedSVARResult`
          -- which stores the tuple so that a bound at any horizon is a
          query.

    References:
        Gafarov, B., Meier, M., & Montiel Olea, J. L. (2018). Delta-method
        inference for a class of set-identified SVARs. *Journal of
        Econometrics*, 203(2), 316-327.

    Example:
        Two sign restrictions in the plane: the interior and one line per
        restriction, three faces in all.

        >>> import numpy as np
        >>> faces = _face_projectors(np.eye(2))
        >>> [face.shape for face in faces]
        [(2, 2), (2, 1), (2, 1)]
        >>> np.abs(faces[1][:, 0]).tolist(), np.abs(faces[2][:, 0]).tolist()
        ([0.0, 1.0], [1.0, 0.0])
        >>> [face.shape for face in _face_projectors(np.zeros((0, 3)))]
        [(3, 3)]
        >>> _face_projectors(np.ones((30, 10)), cap=100)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: 30 sign restrictions in dimension 10 ...
    """
    m, dim = inequalities.shape
    total = 1
    running = 1
    for size in range(1, min(m, dim - 1) + 1):
        running = running * (m - size + 1) // size
        total += running
    if total > cap:
        raise SpecificationError(
            f"{m} sign restrictions in dimension {dim} generate {total} faces "
            f"to enumerate, past the cap of {cap}; exact bounds need a "
            "smaller declaration."
        )
    bases: list[npt.NDArray[np.float64]] = [np.eye(dim, dtype=np.float64)]
    for size in range(1, min(m, dim - 1) + 1):
        for subset in combinations(range(m), size):
            active = inequalities[list(subset)]
            basis = _null_basis_or_none(active, dim)
            if basis is not None:
                bases.append(basis)
    return tuple(bases)


def _null_basis_or_none(rows: npt.NDArray[np.float64], size: int) -> npt.NDArray[np.float64] | None:
    """The null-space basis of a constraint stack, or ``None`` when it is empty.

    The same computation as :func:`_null_basis` with the other answer to a
    full-rank stack. When the faces of a cone are enumerated, a subset of
    inequalities whose rows span the whole space is an ordinary outcome
    that means "no such face", not a mistake in the declaration, so it is
    reported as ``None`` and skipped.

    Args:
        rows: ``(p, size)`` constraint rows, at least one.
        size: Ambient dimension.

    Returns:
        A ``(size, d)`` matrix with orthonormal columns and
        ``d = size - rank(rows)``, or ``None`` when the rank equals
        ``size``.

    Note:
        An empty stack is not supported: with no row there is no leading
        singular value to scale the rank tolerance by and the lookup raises
        ``IndexError``. :func:`_face_projectors`, the only caller, handles
        the empty subset itself and never passes one.

    See Also:
        * :func:`_null_basis` -- which accepts an empty stack and raises on
          an empty null space.
        * :func:`_face_projectors` -- the only caller.

    Example:
        >>> import numpy as np
        >>> np.abs(_null_basis_or_none(np.array([[1.0, 0.0]]), 2)).round(12).tolist()
        [[0.0], [1.0]]
        >>> _null_basis_or_none(np.eye(2), 2) is None
        True
    """
    _, singular, vt = np.linalg.svd(rows, full_matrices=True)
    rank = int(np.sum(singular > _RANK_TOL * max(1.0, float(singular[0]))))
    if rank >= size:
        return None
    return np.ascontiguousarray(vt[rank:].T)


def _sphere_extrema(
    targets: npt.NDArray[np.float64],
    inequalities: npt.NDArray[np.float64],
    projectors: tuple[npt.NDArray[np.float64], ...],
    *,
    tolerance: float = 1e-9,
) -> npt.NDArray[np.float64]:
    r"""Exact extrema of linear functionals over the sphere-cone intersection.

    For each objective row :math:`c` the problem is

    .. math::

       \min_v \ \text{and} \ \max_v \quad c^\top v
       \qquad \text{subject to} \quad \lVert v \rVert = 1, \quad S v \ge 0,

    which is the range a set-identified impulse response can take when one
    column of the rotation is restricted by signs. The stationarity
    conditions on the sphere-and-cone region split the extrema into two
    kinds, and both are scanned. Where the multiplier on the sphere
    constraint is nonzero, the extremum is the normalized projection of the
    objective -- or its negative, for the minimum -- onto some face's span.
    Where it is zero, the objective is a conic combination of the active
    rows, the value is exactly zero, and zero enters the candidate set
    whenever the face is certifiably feasible -- certified by probing the
    face's basis directions and the projections of the constraint rows and
    their inward sum onto its span. Every candidate is tested against all
    the inequalities before its value counts, so the bounds are attained by
    admissible vectors and are not relaxations.

    Args:
        targets: ``(n, d)`` objective rows, one per bound wanted.
        inequalities: ``(m, d)`` inequality rows :math:`s^\top v \ge 0`;
            ``m = 0`` leaves the whole sphere.
        projectors: Face bases from :func:`_face_projectors`, computed from
            the same ``inequalities``.
        tolerance: Feasibility slack. A candidate passes when every
            :math:`s^\top v \ge -\text{tolerance} \cdot
            \max(\lVert s \rVert, 1)`.

    Returns:
        An ``(n, 2)`` array of ``(lower, upper)`` bounds, one row per
        objective.

    Raises:
        NumericalError: If no face yields a feasible candidate, which means
            the declared restrictions are infeasible on the sphere -- no
            rotation column satisfies them all.

    Note:
        The cost is one projection per objective per face, so it is linear
        in the number of bounds and combinatorial only through the face
        count that :func:`_face_projectors` has already capped. With no
        inequality the bounds are :math:`\pm \lVert c \rVert`.

    See Also:
        * :func:`_face_projectors` -- the enumeration this scans.
        * :func:`_null_basis` -- which removes zero restrictions before the
          objectives and inequalities are formed.
        * :class:`~cultivars.multivariate.structural.set_identification.SetIdentifiedSVARResult`
          -- whose bounds at every horizon are one call to this function.

    References:
        Gafarov, B., Meier, M., & Montiel Olea, J. L. (2018). Delta-method
        inference for a class of set-identified SVARs. *Journal of
        Econometrics*, 203(2), 316-327.

        Giacomini, R., & Kitagawa, T. (2021). Robust Bayesian inference for
        set-identified models. *Econometrica*, 89(4), 1519-1556.

    Example:
        The admissible vectors are the quarter of the unit circle with both
        coordinates non-negative. The first coordinate ranges over
        :math:`[0, 1]`, with its minimum on a boundary face; the sum of the
        two is smallest at either axis and largest in the interior, at
        :math:`\sqrt{2}`:

        >>> import numpy as np
        >>> signs = np.eye(2)
        >>> faces = _face_projectors(signs)
        >>> targets = np.array([[1.0, 0.0], [1.0, 1.0]])
        >>> _sphere_extrema(targets, signs, faces).round(6).tolist()
        [[0.0, 1.0], [1.0, 1.414214]]

        Without restrictions the bounds are the norm with both signs, and
        contradictory restrictions leave nothing:

        >>> free = np.zeros((0, 2))
        >>> _sphere_extrema(np.array([[3.0, 4.0]]), free, _face_projectors(free)).tolist()
        [[-5.0, 5.0]]
        >>> box = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        >>> _sphere_extrema(targets, box, _face_projectors(box))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: no rotation column satisfies the declared ...
    """
    n = targets.shape[0]
    out = np.empty((n, 2), dtype=np.float64)
    scale = (
        np.maximum(np.linalg.norm(inequalities, axis=1), 1.0) if inequalities.size else np.ones(0)
    )
    inward = inequalities.sum(axis=0) if inequalities.size else np.zeros(0)

    def _feasible(candidate: npt.NDArray[np.float64]) -> bool:
        """Whether a unit vector satisfies every inequality within the scaled tolerance."""
        return not inequalities.size or bool(np.all(inequalities @ candidate >= -tolerance * scale))

    for position in range(n):
        best_upper = -np.inf
        best_lower = np.inf
        objective = targets[position]
        for basis in projectors:
            projected = basis @ (basis.T @ objective)
            norm = float(np.linalg.norm(projected))
            if norm > _RANK_TOL:
                for candidate in (projected / norm, -projected / norm):
                    if not _feasible(candidate):
                        continue
                    value = float(objective @ candidate)
                    best_upper = max(best_upper, value)
                    best_lower = min(best_lower, value)
                continue
            probes = [basis[:, column] for column in range(basis.shape[1])]
            if inequalities.size:
                probes.append(basis @ (basis.T @ inward))
                probes.extend(basis @ (basis.T @ row) for row in inequalities)
            for probe in probes:
                for oriented in (probe, -probe):
                    norm = float(np.linalg.norm(oriented))
                    if norm <= _RANK_TOL:
                        continue
                    candidate = oriented / norm
                    if not _feasible(candidate):
                        continue
                    value = float(objective @ candidate)
                    best_upper = max(best_upper, value)
                    best_lower = min(best_lower, value)
                    break
        if not np.isfinite(best_upper):
            raise NumericalError(
                "no rotation column satisfies the declared restrictions: the "
                "identified set is empty at this reduced form. Loosen a sign "
                "or drop a zero."
            )
        out[position, 0] = best_lower
        out[position, 1] = best_upper
    return out


def _companion_spectral_radius(stack: npt.NDArray[np.float64]) -> float:
    r"""Largest companion-root modulus of a lag stack, computed exactly.

    The number is

    .. math::

       \rho(\mathbf{A}) = \max_i \lvert \lambda_i(\mathbf{A}) \rvert,

    with :math:`\mathbf{A}` the companion matrix of the stack; the system is
    stable when it is below one. Dense eigendecomposition, deliberately:
    Krylov methods for the single largest-modulus root misconverge silently
    on companion matrices whose moduli cluster near the spectral edge --
    exactly the spectra posterior draws produce -- and a wrong stability
    verdict is worse than a slow one. The cost is :math:`O((kp)^3)` per
    call, about a second for a hundred-variable monthly system, which is why
    summaries defer this check at that scale rather than approximate it.

    Args:
        stack: ``(p, k, k)`` lag stack, ``p`` at least one. A ``(p,)``
            sequence of scalar coefficients is accepted as well.

    Returns:
        The spectral radius of the companion matrix, a non-negative float.

    Raises:
        DimensionError: If the stack holds no lag, or is not a valid
            coefficient stack.
        NumericalError: If any coefficient is not finite.

    See Also:
        * :func:`_companion_matrix` -- the matrix whose eigenvalues are
          taken.
        * :class:`~cultivars_engine._internals._assessments._StabilityAssessment`
          -- the full verdict, with the roots and a tolerance.
        * :class:`~cultivars_engine._internals._results._VectorPosteriorDrawsResult`
          -- whose ``stable_share`` is this number compared with one, draw
          by draw.

    References:
        Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
        Analysis*. Springer. Chapter 2.

    Example:
        A triangular VAR(1) has its diagonal as roots, and an AR(2) the
        larger root of its characteristic polynomial:

        >>> import numpy as np
        >>> round(_companion_spectral_radius(np.array([[[0.5, 0.1], [0.0, 0.4]]])), 12)
        0.5
        >>> radius = _companion_spectral_radius(np.array([[[0.5]], [[0.3]]]))
        >>> round(radius, 6), bool(radius < 1.0)
        (0.85208, True)
        >>> round(_companion_spectral_radius(np.array([[[0.5]], [[0.5]]])), 12)
        1.0
    """
    eigenvalues = np.linalg.eigvals(_companion_matrix(stack))
    return float(np.abs(eigenvalues).max(initial=0.0))


def _quantiles(
    draws: npt.NDArray[np.float64], levels: tuple[float, ...]
) -> npt.NDArray[np.float64]:
    """Column quantiles of a block of posterior draws.

    Each column of the block is one quantity and each row one draw; the
    result is the pointwise quantile of every quantity at each requested
    level, the band a posterior summary reports around a path.

    Args:
        draws: ``(S, n)`` draws, one row per draw.
        levels: Probabilities in :math:`[0, 1]`, in the order wanted.

    Returns:
        A ``(len(levels), n)`` array; row ``j`` is the ``levels[j]``
        quantile of every column.

    Note:
        The estimator is NumPy's default, linear interpolation between
        order statistics, and the bands are pointwise: the path formed by
        the median of each column need not be any single draw. Levels
        outside the unit interval raise NumPy's ``ValueError``.

    See Also:
        * :class:`~cultivars_engine._internals._posteriors._SVPosterior`
          and :class:`~cultivars_engine._internals._posteriors._UCSVPosterior`
          -- whose volatility and trend bands are computed here.

    Example:
        >>> import numpy as np
        >>> draws = np.arange(10.0).reshape(5, 2)
        >>> _quantiles(draws, (0.1, 0.5, 0.9)).tolist()
        [[0.8, 1.8], [4.0, 5.0], [7.2, 8.2]]
    """
    return np.asarray(np.quantile(draws, levels, axis=0), dtype=np.float64)


def _numerical_jacobian(
    fun: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    point: npt.NDArray[np.float64],
    *,
    step: float = 1e-6,
) -> npt.NDArray[np.float64]:
    r"""Central-difference Jacobian of a vector map.

    Column :math:`j` is

    .. math::

       \frac{\partial f}{\partial x_j}(x) \approx
       \frac{f(x + h_j e_j) - f(x - h_j e_j)}{2 h_j},
       \qquad h_j = \text{step} \cdot \max(1, \lvert x_j \rvert),

    so the step is relative for a large coordinate and absolute for a small
    one. The truncation error is :math:`O(h_j^2)` and the map is evaluated
    :math:`2 n + 1` times for :math:`n` inputs, once at the point to learn
    the output size.

    Args:
        fun: The map, from an ``(n_in,)`` array to an array that is
            flattened to ``(n_out,)``.
        point: The ``(n_in,)`` point of differentiation, a float array. An
            integer array would truncate the perturbation to zero.
        step: The relative step. The default of ``1e-6`` balances
            truncation against rounding for a smooth map in double
            precision.

    Returns:
        The ``(n_out, n_in)`` Jacobian, ``out[i, j]`` the derivative of
        output ``i`` with respect to input ``j``.

    See Also:
        * :func:`_numerical_hessian` -- second derivatives of the same map.
        * :func:`_stack_point` -- the argument order the perturbation solver
          differentiates in.
        * :func:`~cultivars_engine._internals._solvers._solve_perturbation`
          -- which differentiates the equilibrium conditions at the steady
          state.

    Example:
        For :math:`f(x) = (x_0^2, x_0 x_1)` at :math:`(1, 2)` the Jacobian
        is :math:`[[2, 0], [2, 1]]`, and the error on a smooth map is far
        below the step:

        >>> import numpy as np
        >>> def f(v):
        ...     return np.array([v[0] ** 2, v[0] * v[1]])
        >>> _numerical_jacobian(f, np.array([1.0, 2.0])).round(6).tolist()
        [[2.0, 0.0], [2.0, 1.0]]
        >>> slope = _numerical_jacobian(lambda v: np.exp(v), np.array([1.0]))
        >>> bool(abs(slope[0, 0] - np.e) < 1e-8)
        True
    """
    base = np.asarray(fun(point), dtype=np.float64).ravel()
    out = np.empty((base.shape[0], point.shape[0]))
    for j in range(point.shape[0]):
        h = step * max(1.0, abs(float(point[j])))
        up = point.copy()
        down = point.copy()
        up[j] += h
        down[j] -= h
        out[:, j] = (np.asarray(fun(up)).ravel() - np.asarray(fun(down)).ravel()) / (2.0 * h)
    return out


def _numerical_hessian(
    fun: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    point: npt.NDArray[np.float64],
    *,
    step: float = 1e-4,
) -> npt.NDArray[np.float64]:
    r"""Central-difference Hessian of a vector map.

    For each output the diagonal entries use the three-point stencil and
    the off-diagonal entries the symmetric four-point stencil,

    .. math::

       \frac{\partial^2 f}{\partial x_j^2} &\approx
       \frac{f(x + h_j e_j) - 2 f(x) + f(x - h_j e_j)}{h_j^2}, \\
       \frac{\partial^2 f}{\partial x_j \partial x_k} &\approx
       \frac{f(x + h_j e_j + h_k e_k) - f(x + h_j e_j - h_k e_k)
       - f(x - h_j e_j + h_k e_k) + f(x - h_j e_j - h_k e_k)}{4 h_j h_k},

    with :math:`h_j = \text{step} \cdot \max(1, \lvert x_j \rvert)`. Each
    mixed derivative is computed once and written to both positions, so the
    result is symmetric by construction. The map is evaluated
    :math:`1 + 2 n^2` times for :math:`n` inputs.

    Args:
        fun: The map, from an ``(n_in,)`` array to an array that is
            flattened to ``(n_out,)``.
        point: The ``(n_in,)`` point of differentiation.
        step: The relative step. The default of ``1e-4`` is larger than the
            Jacobian's because a second difference divides rounding error
            by the square of the step.

    Returns:
        The ``(n_out, n_in, n_in)`` array of Hessians, ``out[i]`` the
        symmetric Hessian of output ``i``.

    See Also:
        * :func:`_numerical_jacobian` -- first derivatives of the same map.
        * :func:`_second_order` -- which contracts this array with the
          first-order solution.

    Example:
        For :math:`f(x) = x_0^2 x_1` at :math:`(1, 2)` the Hessian is
        :math:`[[4, 2], [2, 0]]`, and a linear map has none:

        >>> import numpy as np
        >>> hess = _numerical_hessian(lambda v: np.array([v[0] ** 2 * v[1]]), np.array([1.0, 2.0]))
        >>> hess.shape, np.abs(hess.round(4)).tolist()
        ((1, 2, 2), [[[4.0, 2.0], [2.0, 0.0]]])
        >>> flat = _numerical_hessian(lambda v: np.array([v[0] + v[1]]), np.array([1.0, 2.0]))
        >>> bool(np.allclose(flat, 0.0, atol=1e-6))
        True
    """
    base = np.asarray(fun(point), dtype=np.float64).ravel()
    n_out, n_in = base.shape[0], point.shape[0]
    steps = np.array([step * max(1.0, abs(float(v))) for v in point])
    out = np.empty((n_out, n_in, n_in))

    def at(shift: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Evaluate the map at ``point + shift`` as a flat vector."""
        return np.asarray(fun(point + shift), dtype=np.float64).ravel()

    for j in range(n_in):
        ej = np.zeros(n_in)
        ej[j] = steps[j]
        out[:, j, j] = (at(ej) - 2.0 * base + at(-ej)) / steps[j] ** 2
        for k in range(j + 1, n_in):
            ek = np.zeros(n_in)
            ek[k] = steps[k]
            mixed = (at(ej + ek) - at(ej - ek) - at(-ej + ek) + at(-ej - ek)) / (
                4.0 * steps[j] * steps[k]
            )
            out[:, j, k] = mixed
            out[:, k, j] = mixed
    return out


def _stack_point(
    y_next: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    x_next: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Flatten the arguments of an equilibrium system into one vector.

    The equilibrium conditions of a dynamic model are written
    :math:`f(y_{t+1}, y_t, x_{t+1}, x_t)`, controls before states and next
    period before current. The derivative routines differentiate a map of
    one vector, so the four blocks are concatenated in that order, and the
    order is a convention the rest of the solver depends on: the columns of
    the Jacobian and both trailing axes of the Hessian are indexed by it.

    Args:
        y_next: ``(n_y,)`` controls next period.
        y: ``(n_y,)`` controls this period.
        x_next: ``(n_x,)`` states next period.
        x: ``(n_x,)`` states this period.

    Returns:
        The ``(2 * n_y + 2 * n_x,)`` vector ``[y_next, y, x_next, x]``.

    See Also:
        * :func:`_numerical_jacobian` and :func:`_numerical_hessian` --
          which differentiate with respect to this vector.
        * :func:`_first_order` and :func:`_second_order` -- which read the
          derivative blocks back in the same order.

    Example:
        At a steady state the next-period and current blocks coincide:

        >>> import numpy as np
        >>> y_ss, x_ss = np.array([2.0]), np.array([0.5, 0.1])
        >>> _stack_point(y_ss, y_ss, x_ss, x_ss).tolist()
        [2.0, 2.0, 0.5, 0.1, 0.5, 0.1]
    """
    return np.concatenate([y_next, y, x_next, x])


def _first_order(
    f_y_next: npt.NDArray[np.float64],
    f_y: npt.NDArray[np.float64],
    f_x_next: npt.NDArray[np.float64],
    f_x: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Klein's generalized-Schur solution of the linearized system.

    The model is :math:`E_t f(y_{t+1}, y_t, x_{t+1}, x_t) = 0` with
    :math:`n_x` predetermined states :math:`x` and :math:`n_y` controls
    :math:`y`, and the solution sought is the pair of linear policy rules

    .. math::

       y_t = g_x x_t, \qquad x_{t+1} = h_x x_t + \eta\, \varepsilon_{t+1},

    in deviations from the steady state. Substituting them into the
    linearized conditions gives

    .. math::

       f_{y'} g_x h_x + f_y g_x + f_{x'} h_x + f_x = 0 .

    With :math:`w = (x, y)` the system is :math:`A E_t w' = B w`,
    :math:`A = [f_{x'}, f_{y'}]`, :math:`B = -[f_x, f_y]`. The generalized
    Schur form :math:`A = Q S Z^\top`, :math:`B = Q T Z^\top` is ordered
    with the stable generalized eigenvalues first, and partitioning
    :math:`Z` conformably with the states gives

    .. math::

       g_x = Z_{21} Z_{11}^{-1}, \qquad
       h_x = Z_{11} S_{11}^{-1} T_{11} Z_{11}^{-1} .

    The decomposition does not invert :math:`A`, so static equations, which
    make it singular and put eigenvalues at infinity, are handled without
    being substituted out first.

    Args:
        f_y_next: ``(n, n_y)`` derivative of the conditions with respect to
            next-period controls, with ``n = n_x + n_y`` equations.
        f_y: ``(n, n_y)`` derivative with respect to current controls.
        f_x_next: ``(n, n_x)`` derivative with respect to next-period
            states.
        f_x: ``(n, n_x)`` derivative with respect to current states.

    Returns:
        ``(h_x, g_x)``: the ``(n_x, n_x)`` state transition and the
        ``(n_y, n_x)`` control policy.

    Raises:
        NumericalError: If the Blanchard-Kahn count fails, that is, if the
            number of generalized eigenvalues strictly inside the unit
            circle differs from ``n_x``: more means indeterminacy, fewer
            means no stable solution. Also raised if the decomposition
            fails, or if :math:`Z_{11}` is singular, in which case the
            stable subspace is not a graph over the states.

    Note:
        Stability is strict, so a state with a root on the unit circle
        fails the count. The singularity of :math:`Z_{11}` is judged by
        :math:`|\det Z_{11}| < 10^{-14}`, an absolute threshold. The
        ordered decomposition is computed twice in the current code; the
        second call repeats the first and its results are the ones used.

    See Also:
        * :func:`_second_order` -- the quadratic terms built on this
          solution.
        * :func:`_numerical_jacobian` -- which supplies the four blocks.
        * :func:`~cultivars_engine._internals._solvers._solve_perturbation`
          -- the solver that calls both.
        * :class:`~cultivars.multivariate.structural.perturbation.PerturbationDSGE`
          -- the public model.

    References:
        Klein, P. (2000). Using the generalized Schur form to solve a
        multivariate linear rational expectations model. *Journal of Economic
        Dynamics and Control*, 24(10), 1405-1423.

        Blanchard, O. J., & Kahn, C. M. (1980). The solution of linear
        difference models under rational expectations. *Econometrica*, 48(5),
        1305-1311.

    Example:
        A forward-looking control :math:`y_t = \beta E_t y_{t+1} + x_t`
        driven by :math:`x_{t+1} = \rho x_t`. Solving forward gives
        :math:`y_t = x_t / (1 - \beta \rho)`. The two conditions are
        :math:`x' - \rho x = 0` and :math:`\beta y' - y + x = 0`:

        >>> import numpy as np
        >>> rho, beta = 0.9, 0.95
        >>> f_y_next, f_y = np.array([[0.0], [beta]]), np.array([[0.0], [-1.0]])
        >>> f_x_next, f_x = np.array([[1.0], [0.0]]), np.array([[-rho], [1.0]])
        >>> h_x, g_x = _first_order(f_y_next, f_y, f_x_next, f_x)
        >>> bool(np.allclose(h_x, rho)), bool(np.allclose(g_x, 1.0 / (1.0 - beta * rho)))
        (True, True)

        With :math:`\beta > 1` the control's root moves inside the unit
        circle and the solution is no longer unique; with an explosive state
        there is none:

        >>> _first_order(np.array([[0.0], [1.25]]), f_y, f_x_next, f_x)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: Blanchard-Kahn conditions fail: 2 stable ...
        >>> _first_order(f_y_next, f_y, f_x_next, np.array([[-1.1], [1.0]]))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: Blanchard-Kahn conditions fail: 0 stable ...
    """
    n_x = f_x.shape[1]
    a_mat = np.hstack([f_x_next, f_y_next])
    b_mat = -np.hstack([f_x, f_y])

    def stable(
        alpha: npt.NDArray[np.complexfloating[Any, Any]] | npt.NDArray[np.floating[Any]],
        beta: npt.NDArray[np.complexfloating[Any, Any]] | npt.NDArray[np.floating[Any]],
    ) -> npt.NDArray[np.bool_]:
        """Select the generalized eigenvalues strictly inside the unit circle."""
        # the eigenvalues of s' = S^{-1} T s are beta / alpha; keep those inside
        return np.abs(beta) < np.abs(alpha)

    try:
        # scipy vectorizes the sort callable over the eigenvalue arrays; the
        # stubs type it scalar-to-bool, so the cast states the real contract.
        s_mat, t_mat, alpha, beta, _, z_mat = sla.ordqz(
            a_mat,
            b_mat,
            sort=cast("Callable[[float, float], bool]", stable),
            output="real",
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        raise NumericalError("the generalized Schur decomposition failed.") from error
    n_stable = int(np.count_nonzero(stable(alpha, beta)))

    try:
        s_mat, t_mat, alpha, beta, _, z_mat = sla.ordqz(
            a_mat,
            b_mat,
            sort=cast("Callable[[float, float], bool]", stable),
            output="real",
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        raise NumericalError("the generalized Schur decomposition failed.") from error
    n_stable = int(np.sum(stable(alpha, beta)))
    if n_stable != n_x:
        raise NumericalError(
            f"Blanchard-Kahn conditions fail: {n_stable} stable eigenvalues for "
            f"{n_x} predetermined states (need exactly {n_x})."
        )
    z11 = z_mat[:n_x, :n_x]
    z21 = z_mat[n_x:, :n_x]
    s11 = s_mat[:n_x, :n_x]
    t11 = t_mat[:n_x, :n_x]
    if abs(np.linalg.det(z11)) < 1e-14:
        raise NumericalError("the stable invariant subspace is not a graph over the states.")
    z11_inv = np.linalg.inv(z11)
    g_x = z21 @ z11_inv
    h_x = z11 @ np.linalg.solve(s11, t11) @ z11_inv
    return np.real(h_x), np.real(g_x)


def _second_order(
    jac: npt.NDArray[np.float64],
    hess: npt.NDArray[np.float64],
    h_x: npt.NDArray[np.float64],
    g_x: npt.NDArray[np.float64],
    eta: npt.NDArray[np.float64],
    *,
    n_x: int,
    n_y: int,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    r"""The Schmitt-Grohe-Uribe second-order blocks of the policy rules.

    To second order, and with the perturbation parameter set to one so that
    :math:`\eta` carries the scale of the shocks, the rules are

    .. math::

       y_t &= g_x x_t + \tfrac{1}{2} g_{xx} (x_t \otimes x_t)
              + \tfrac{1}{2} g_{\sigma\sigma}, \\
       x_{t+1} &= h_x x_t + \tfrac{1}{2} h_{xx} (x_t \otimes x_t)
              + \tfrac{1}{2} h_{\sigma\sigma} + \eta\, \varepsilon_{t+1},

    in deviations from the steady state. Given the first-order solution the
    quadratic coefficients solve one linear system. Writing
    :math:`D = [g_x h_x;\, g_x;\, h_x;\, I]` for the derivative of the
    stacked argument with respect to the state and :math:`K` for the
    Hessian of each equation contracted with :math:`D` on both sides,

    .. math::

       f_{y'} g_{xx} (h_x \otimes h_x) + f_y g_{xx}
       + (f_{y'} g_x + f_{x'}) h_{xx} = -K .

    The constants, which are the correction for risk, solve a second one,

    .. math::

       (f_{y'} + f_y)\, g_{\sigma\sigma}
       + (f_{y'} g_x + f_{x'})\, h_{\sigma\sigma}
       = -\bigl(f_{y'} g_{xx} \operatorname{vec}(\eta \eta^\top) + \tau\bigr),

    with :math:`\tau_i = \operatorname{tr}(H_i M M^\top)` and
    :math:`M = [g_x \eta;\, 0;\, \eta;\, 0]` the derivative of the stacked
    argument with respect to the shock. The cross terms in the state and
    the perturbation parameter are zero and are not returned.

    Args:
        jac: ``(n, 2 * n_y + 2 * n_x)`` Jacobian of the conditions, columns
            in the order of :func:`_stack_point`, with ``n = n_x + n_y``.
        hess: ``(n, v, v)`` Hessians of the conditions in the same order,
            ``v = 2 * n_y + 2 * n_x``.
        h_x: ``(n_x, n_x)`` first-order state transition.
        g_x: ``(n_y, n_x)`` first-order control policy.
        eta: ``(n_x, n_eps)`` loading of the shocks on the states.
        n_x: Number of states.
        n_y: Number of controls.

    Returns:
        ``(h_xx, g_xx, h_ss, g_ss)`` with ``h_xx`` of shape
        ``(n_x, n_x**2)`` and ``g_xx`` of shape ``(n_y, n_x**2)``, both
        acting on the row-major Kronecker square ``x kron x``, and the risk
        corrections ``h_ss`` of shape ``(n_x,)`` and ``g_ss`` of shape
        ``(n_y,)``.

    Raises:
        NumericalError: If either linear system is singular.

    Note:
        The factor of one half is in the rule, not in the coefficients:
        ``g_xx`` is the second derivative of the policy, so
        :math:`y = x^2` has ``g_xx = 2``. The first system has
        :math:`n\, n_x^2` unknowns and is solved densely, which is the
        cost that confines the solver to models with a modest number of
        states.

    See Also:
        * :func:`_first_order` -- the solution these blocks extend.
        * :func:`_numerical_hessian` -- which supplies ``hess``.
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- the record that holds all six blocks.
        * :func:`~cultivars_engine._internals._emitters._pruned_state_space`
          -- which evaluates the rules above.

    References:
        Schmitt-Grohé, S., & Uribe, M. (2004). Solving dynamic general
        equilibrium models using a second-order approximation to the policy
        function. *Journal of Economic Dynamics and Control*, 28(4), 755-775.

    Example:
        A model with a closed form. The state follows
        :math:`x_{t+1} = \rho x_t + \eta \varepsilon_{t+1}` and the control
        is :math:`y_t = E_t x_{t+1}^2 = \rho^2 x_t^2 + \eta^2`, which is
        quadratic exactly, so the second-order rule reproduces it:
        :math:`g_{xx} = 2 \rho^2` and :math:`g_{\sigma\sigma} = 2 \eta^2`.

        >>> import numpy as np
        >>> rho, eta = 0.9, np.array([[0.1]])
        >>> def conditions(v):
        ...     y_next, y, x_next, x = v
        ...     return np.array([x_next - rho * x, y - x_next**2])
        >>> point = _stack_point(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))
        >>> jac = _numerical_jacobian(conditions, point)
        >>> hess = _numerical_hessian(conditions, point)
        >>> h_x, g_x = _first_order(jac[:, :1], jac[:, 1:2], jac[:, 2:3], jac[:, 3:])
        >>> h_xx, g_xx, h_ss, g_ss = _second_order(jac, hess, h_x, g_x, eta, n_x=1, n_y=1)
        >>> bool(np.allclose(g_xx, 2 * rho**2)), bool(np.allclose(g_ss, 2 * eta[0, 0] ** 2))
        (True, True)
        >>> bool(np.allclose(h_xx, 0.0)), bool(np.allclose(h_ss, 0.0)), bool(np.allclose(g_x, 0.0))
        (True, True, True)
    """
    n_eq = jac.shape[0]
    f_yn = jac[:, :n_y]
    f_y = jac[:, n_y : 2 * n_y]
    f_xn = jac[:, 2 * n_y : 2 * n_y + n_x]
    # dv/dx, v = (y', y, x', x)
    d_mat = np.vstack([g_x @ h_x, g_x, h_x, np.eye(n_x)])
    known = np.einsum("iab,aj,bk->ijk", hess, d_mat, d_mat).reshape(n_eq, n_x * n_x)
    kron_h = np.kron(h_x, h_x)
    eye_sq = np.eye(n_x * n_x)
    lhs_g = np.kron(f_yn, kron_h.T) + np.kron(f_y, eye_sq)
    lhs_h = np.kron(f_yn @ g_x + f_xn, eye_sq)
    lhs = np.hstack([lhs_g, lhs_h])
    rhs = -known.ravel()
    try:
        solution = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError as error:
        raise NumericalError("the second-order system is singular.") from error
    g_xx = solution[: n_y * n_x * n_x].reshape(n_y, n_x * n_x)
    h_xx = solution[n_y * n_x * n_x :].reshape(n_x, n_x * n_x)
    # risk correction: dv/deps at sigma = 0
    m_mat = np.vstack(
        [g_x @ eta, np.zeros((n_y, eta.shape[1])), eta, np.zeros((n_x, eta.shape[1]))]
    )
    trace_term = np.einsum("iab,ae,be->i", hess, m_mat, m_mat)
    eta_sq = (eta @ eta.T).ravel()
    rhs_ss = -(f_yn @ g_xx @ eta_sq + trace_term)
    lhs_ss = np.hstack([f_yn + f_y, f_yn @ g_x + f_xn])
    try:
        ss = np.linalg.solve(lhs_ss, rhs_ss)
    except np.linalg.LinAlgError as error:
        raise NumericalError("the risk-correction system is singular.") from error
    g_ss = ss[:n_y]
    h_ss = ss[n_y:]
    return h_xx, g_xx, h_ss, g_ss


def _discrete_lyapunov(
    transition: npt.NDArray[np.float64], noise: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Solve the discrete Lyapunov equation for a stationary covariance.

    A first-order system :math:`\alpha_{t+1} = T \alpha_t + \eta_t` with
    :math:`\operatorname{Var}(\eta_t) = Q` has a time-invariant state
    covariance when :math:`P` solves

    .. math::

       P = T P T^\top + Q,
       \qquad
       \operatorname{vec}(P) = (I - T \otimes T)^{-1} \operatorname{vec}(Q) .

    When every eigenvalue of :math:`T` lies inside the unit circle the
    solution is the unconditional covariance
    :math:`\sum_{j \ge 0} T^j Q (T^\top)^j`, which is the initial state
    covariance a stationary state-space model starts its filter from.

    Args:
        transition: ``(m, m)`` transition matrix :math:`T`.
        noise: ``(m, m)`` disturbance covariance :math:`Q`; it may be
            singular, as it is for a companion-form state.

    Returns:
        The ``(m, m)`` solution :math:`P`.

    Raises:
        NumericalError: If the equation has no unique solution, which
            happens when two eigenvalues of ``transition`` multiply to one
            and so whenever it has a unit root, or if the shapes do not
            conform.

    Note:
        The equation is solved, not the series summed, so a solution is
        returned for an explosive ``transition`` as well. It is then not a
        covariance: a scalar transition of two with unit noise gives
        :math:`-1/3`. Stability is the caller's to establish, and each of
        the three callers passes a transition that is stable by
        construction.

    See Also:
        * :func:`_psd_sqrt` -- the factor used to draw from the result.
        * :func:`~cultivars_engine._internals._emitters._linear_state_space`
          and
          :func:`~cultivars_engine._internals._emitters._pruned_state_space`
          -- which initialize the perturbation state space with it.

    References:
        Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University
        Press. Chapter 10.

        Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
        Analysis*. Springer. Chapter 2.

    Example:
        A scalar autoregression has variance :math:`q / (1 - t^2)`, and a
        matrix solution satisfies the equation it was solved from:

        >>> import numpy as np
        >>> _discrete_lyapunov(np.array([[0.5]]), np.array([[1.0]])).round(6).tolist()
        [[1.333333]]
        >>> T = np.array([[0.5, 0.1], [0.0, 0.4]])
        >>> Q = np.array([[1.0, 0.3], [0.3, 2.0]])
        >>> P = _discrete_lyapunov(T, Q)
        >>> bool(np.allclose(P, T @ P @ T.T + Q)), bool(np.all(np.linalg.eigvalsh(P) > 0))
        (True, True)
        >>> _discrete_lyapunov(np.array([[1.0]]), np.array([[1.0]]))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the first-order transition has no stationary ...
        >>> _discrete_lyapunov(np.array([[2.0]]), np.array([[1.0]])).round(6).tolist()
        [[-0.333333]]
    """
    try:
        return np.asarray(sla.solve_discrete_lyapunov(transition, noise), dtype=np.float64)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise NumericalError("the first-order transition has no stationary covariance.") from error


def _moving_average_from_stack(
    stack: npt.NDArray[np.float64], horizon: int
) -> npt.NDArray[np.float64]:
    r"""Moving-average matrices of an autoregressive lag stack.

    A stable VAR(p) has the representation
    :math:`y_t = \sum_{h \ge 0} \Psi_h u_{t-h}` with

    .. math::

       \Psi_0 = I_k, \qquad
       \Psi_h = \sum_{i=1}^{\min(h, p)} A_i \Psi_{h-i},

    and :math:`\Psi_h` is the leading :math:`k \times k` block of the
    :math:`h`-th power of the companion matrix, which is how it is computed
    here. Column :math:`j` of :math:`\Psi_h` is the response of every
    variable, :math:`h` periods on, to a unit reduced-form innovation in
    variable :math:`j`.

    Args:
        stack: ``(p, k, k)`` autoregressive matrices; ``p = 0`` is white
            noise.
        horizon: Number of matrices, at least one.

    Returns:
        ``(horizon, k, k)`` holding :math:`\Psi_0, \dots,
        \Psi_{\text{horizon} - 1}`, with :math:`\Psi_0 = I`. For white
        noise every matrix after the first is zero.

    Raises:
        DimensionError: If the lag matrices are not square.
        NumericalError: If a coefficient is not finite.

    Note:
        The matrices are defined for any stack, stable or not; for an
        unstable one they do not decay and the representation they belong
        to does not converge. ``horizon`` is not checked: a value below one
        raises ``IndexError`` when the identity is written.

    See Also:
        * :func:`_companion_matrix` -- the matrix whose powers these are.
        * :func:`_long_run_matrix` -- their infinite sum, in closed form.
        * :func:`_conditional_restrictions` -- which loads them with an
          impact matrix.
        * :class:`~cultivars_engine._internals._mixins._VectorPropagationMixin`
          -- the impulse responses and decompositions built on them.

    References:
        Lütkepohl, H. (2005). *New Introduction to Multiple Time Series
        Analysis*. Springer. Chapter 2.

    Example:
        An AR(1) decays geometrically, and a VAR(2) obeys the recursion:

        >>> import numpy as np
        >>> _moving_average_from_stack(np.array([[[0.5]]]), 3)[:, 0, 0]
        array([1.  , 0.5 , 0.25])
        >>> A = np.array([[[0.5, 0.1], [0.0, 0.4]], [[0.2, 0.0], [0.0, 0.1]]])
        >>> psi = _moving_average_from_stack(A, 6)
        >>> bool(np.allclose(psi[5], A[0] @ psi[4] + A[1] @ psi[3]))
        True
        >>> _moving_average_from_stack(np.zeros((0, 2, 2)), 2)[1].tolist()
        [[0.0, 0.0], [0.0, 0.0]]
    """
    p, k = stack.shape[0], stack.shape[-1]
    out = np.zeros((horizon, k, k), dtype=np.float64)
    out[0] = np.eye(k)
    if p == 0 or horizon == 1:
        return out
    companion = _companion_matrix(stack)
    power = np.eye(k * p, dtype=np.float64)
    for h in range(1, horizon):
        power = companion @ power
        out[h] = power[:k, :k]
    return out


def _conditional_restrictions(
    psi: npt.NDArray[np.float64],
    impact: npt.NDArray[np.float64],
    deviation: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Stack conditions on future values as linear restrictions on future shocks.

    With :math:`P` an impact matrix, :math:`P P^\top = \Sigma_u`, the
    deviation of a future value from its unconditional forecast is a linear
    function of the structural shocks still to come,

    .. math::

       y_{T+h} - \mu_h = \sum_{j=0}^{h-1} \Psi_j P\, \varepsilon_{T+h-j},
       \qquad h = 1, \dots, H .

    With the future shocks stacked oldest first as
    :math:`\varepsilon = (\varepsilon_{T+1}^\top, \dots,
    \varepsilon_{T+H}^\top)^\top`, a condition on variable :math:`i` at
    horizon :math:`h` is therefore one row of

    .. math::

       R\, \varepsilon = r

    (Waggoner & Zha, 1999). The conditional forecast is then the
    distribution of the path given that the shocks lie in that affine set.
    Cells of ``deviation`` that are ``nan`` are unconditioned.

    Args:
        psi: ``(H, k, k)`` reduced-form moving-average matrices
            :math:`\Psi_0, \dots, \Psi_{H-1}`.
        impact: ``(k, k)`` impact matrix :math:`P` with
            :math:`P P^\top = \Sigma_u`.
        deviation: ``(H, k)`` conditioned values minus the unconditional
            mean path, ``nan`` where free.

    Returns:
        ``(R, r)`` of shapes ``(q, H * k)`` and ``(q,)`` for ``q``
        conditioned cells, the rows ordered by horizon and then by
        variable. With nothing conditioned both are empty, of shapes
        ``(0, H * k)`` and ``(0,)``.

    Note:
        The restriction matrix depends on the impact matrix but the
        conditional distribution of the path does not: replacing :math:`P`
        by :math:`P Q` for an orthogonal :math:`Q` rotates the shocks and
        the rows together. What the factor changes is which shocks the
        conditions are attributed to. A condition at horizon :math:`h`
        leaves the shocks after :math:`h` unrestricted, so its row is zero
        beyond block :math:`h`.

    See Also:
        * :func:`_moving_average_from_stack` -- which supplies ``psi``.
        * :func:`_lower_cholesky` -- the usual source of ``impact``.
        * :func:`~cultivars.forecast.conditional.conditional_forecast` --
          the public function that solves the restricted problem.

    References:
        Waggoner, D. F., & Zha, T. (1999). Conditional forecasts in dynamic
        multivariate models. *Review of Economics and Statistics*, 81(4),
        639-651.

    Example:
        A scalar AR(1) with coefficient one half and impact two, conditioned
        two periods ahead only. The value at :math:`T + 2` loads the first
        shock through :math:`\Psi_1 P = 1` and the second through
        :math:`\Psi_0 P = 2`:

        >>> import numpy as np
        >>> psi = np.array([[[1.0]], [[0.5]]])
        >>> R, r = _conditional_restrictions(psi, np.array([[2.0]]), np.array([[np.nan], [1.0]]))
        >>> R, r
        (array([[1., 2.]]), array([1.]))

        Shocks that satisfy the restriction reproduce the conditioned
        deviation when the path is simulated forward:

        >>> shocks = np.linalg.lstsq(R, r, rcond=None)[0]
        >>> first = 2.0 * shocks[0]
        >>> second = 0.5 * first + 2.0 * shocks[1]
        >>> round(float(second), 10)
        1.0
        >>> free = np.full((2, 1), np.nan)
        >>> [part.shape for part in _conditional_restrictions(psi, np.array([[2.0]]), free)]
        [(0, 2), (0,)]
    """
    horizon, k = deviation.shape
    loaded = np.stack([psi[j] @ impact for j in range(horizon)])  # (H, k, k)
    rows: list[npt.NDArray[np.float64]] = []
    targets: list[float] = []
    for h in range(horizon):
        for i in range(k):
            value = deviation[h, i]
            if np.isnan(value):
                continue
            row = np.zeros(horizon * k, dtype=np.float64)
            for j in range(h + 1):
                block = h - j
                row[block * k : (block + 1) * k] = loaded[j, i]
            rows.append(row)
            targets.append(float(value))
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), horizon * k), np.asarray(
        targets, dtype=np.float64
    )
