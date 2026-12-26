# filepath: /src/cultivars_engine/exceptions.py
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
"""Public exception hierarchy for cultivars.

Every failure the package detects is raised as one of three
exceptions, and the three are distinguished by *where* the failure was
found rather than by which module found it. :class:`DimensionError` is
the geometry of an input: a rank, a shape, a length that does not
conform. :class:`SpecificationError` is the content of a choice: an
option outside its closed list, an order below its floor, a sample too
short for the depth asked of it, a result handed to a consumer that
does not expose the surface it reads. :class:`NumericalError` is the
arithmetic: a non-finite value, a covariance that is not positive
semidefinite, a singular system, an unstable transition where a
stationary solution was required. A user reading a traceback learns
from the class alone whether to reshape the data, change the
specification, or look at the numbers; the message then names the
argument and the permitted values.

Two commitments shape the surface. First, the hierarchy is complete: all
three derive from :class:`CultivarsError`, so ``except CultivarsError``
catches everything the package raises on purpose and nothing it raises
by accident -- an ``AssertionError`` or a library error escaping from
``numpy`` is a bug and propagates. Second, the hierarchy is compatible:
each exception also derives from the builtin that best matches its
failure mode, ``ValueError`` for the two that concern the argument and
``RuntimeError`` for the one that concerns the computation, so code
written against the builtins keeps working.

Layout. The four classes are the whole module; there is no
``__init__`` logic, no error-code table, and no message formatting
helper, because the raise sites across ``_core`` and ``_internals``
compose their own messages in one shape -- what was expected, what was
got -- and a central formatter would only hide which check fired.
The validators that raise most of them are in
:mod:`~cultivars_engine._core._validators` (``_validate_endog_matrix``,
``_validate_order``, ``_validate_choice``, ``_validate_transition`` and
their kin), and :mod:`~cultivars_engine.typing` holds the closed lists
a :class:`SpecificationError` quotes.

Note:
    A result that was produced and means something other than its name
    promises is not a failure and is not raised. The categories for
    that, :class:`~cultivars_engine.warnings.StabilityWarning` among
    them, are in :mod:`~cultivars_engine.warnings`.

    The first commitment describes the three classes and not every
    ``raise`` in the engine. A few builtins are raised on purpose
    beside them: ``NotImplementedError`` by members a subclass must
    supply, ``ImportError`` by the loader of an optional dependency,
    ``AssertionError`` on branches that cannot be reached, and one
    ``TypeError`` and one ``ValueError`` at internal checks.
    ``except CultivarsError`` does not catch those.

Example:
    The class says what kind of fix is needed; the builtin ancestry
    keeps generic handlers working. The three checks below are the ones
    every model runs on its arguments:

    >>> import numpy as np
    >>> from cultivars_engine._core._validators import (
    ...     _validate_choice,
    ...     _validate_endog,
    ...     _validate_endog_matrix,
    ... )
    >>> from cultivars_engine.exceptions import CultivarsError
    >>> from cultivars_engine.typing import Trend
    >>> attempts = (
    ...     lambda: _validate_endog_matrix(np.zeros((50, 2, 2))),
    ...     lambda: _validate_choice("quadratic", Trend, "trend"),
    ...     lambda: _validate_endog([1.0, 2.0, np.nan]),
    ... )
    >>> for attempt in attempts:
    ...     try:
    ...         attempt()
    ...     except CultivarsError as error:
    ...         print(type(error).__name__, isinstance(error, ValueError))
    DimensionError True
    SpecificationError True
    NumericalError False
"""

from __future__ import annotations

__all__ = [
    "CultivarsError",
    "DimensionError",
    "NumericalError",
    "SpecificationError",
]


class CultivarsError(Exception):
    """Base class for every exception raised by cultivars.

    Catch this to handle any failure the package itself detects --
    a malformed input, an inconsistent specification, a computation
    that cannot proceed -- while letting genuine bugs (``AssertionError``,
    ``NotImplementedError``, library errors escaping from ``numpy`` or
    ``scipy``) propagate. Never raised directly; every raise site uses
    one of the three subclasses, each of which also derives from the
    builtin that matches its failure mode.

    See Also:
        * :class:`DimensionError` -- the geometry of an input is wrong.
        * :class:`SpecificationError` -- the content of a choice is wrong.
        * :class:`NumericalError` -- the arithmetic could not be carried out.
        * :class:`~cultivars_engine.warnings.CultivarsWarning` -- the base
          of what is emitted when a result is produced and needs a caveat.

    Example:
        One handler on the base class catches a refusal by any check, here
        information criteria asked of two observations:

        >>> from cultivars_engine.exceptions import CultivarsError
        >>> from cultivars_engine.summary import InformationCriteria
        >>> try:
        ...     InformationCriteria.from_likelihood(llf=-3.2, nobs=2, n_params=1)
        ... except CultivarsError as error:
        ...     print(type(error).__name__, "-", error)
        SpecificationError - nobs must be >= 3 to form criteria; got 2.
        >>> CultivarsError.__mro__[1:3]
        (<class 'Exception'>, <class 'BaseException'>)
    """


class DimensionError(CultivarsError, ValueError):
    """An array has the wrong shape, rank, or is non-conformable.

    The input was understood but its geometry does not fit: a series
    where a panel was expected, a coefficient block whose trailing shape
    disagrees with the state dimension, two series of different lengths
    handed to a bivariate test. Also a ``ValueError``, so code that
    already catches that keeps working. Raised mostly by the shape
    validators of :mod:`~cultivars_engine._core._validators`
    (``_validate_endog``, ``_validate_endog_matrix``,
    ``_validate_aligned``, ``_validate_panel``) before any model logic
    runs.

    See Also:
        * :class:`SpecificationError` -- when the shape is fine and the
          choice is not.

    Example:
        A three-dimensional array where a panel of series is expected:

        >>> import numpy as np
        >>> from cultivars_engine._core._validators import _validate_endog_matrix
        >>> from cultivars_engine.exceptions import CultivarsError
        >>> _validate_endog_matrix(np.zeros((50, 2, 2)))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        cultivars_engine.exceptions.DimensionError: endog must be two-dimensional (nobs, k); ...
        >>> try:
        ...     _validate_endog_matrix(np.zeros((50, 2, 2)))
        ... except ValueError as error:
        ...     print(isinstance(error, CultivarsError))
        True
    """


class SpecificationError(CultivarsError, ValueError):
    """A model, polynomial, or coefficient set is invalid or inconsistent.

    The shapes are fine but the choice is not: an unknown categorical
    option, an order below its minimum, a sample too short for the
    requested depth, a result handed to a consumer that does not expose
    the surface it reads, a transition matrix whose rows do not sum to
    one. The most common exception in the package, and the one a
    misspelled keyword lands on. Also a ``ValueError``. The closed lists
    a message quotes are the ``Literal`` aliases in
    :mod:`~cultivars_engine.typing`, and the check that fires is usually
    ``_validate_choice``, ``_validate_order`` or ``_validate_transition``
    in :mod:`~cultivars_engine._core._validators`.

    See Also:
        * :class:`DimensionError` -- when the choice is fine and the
          shape is not.
        * :class:`~cultivars_engine.warnings.DegenerateCaseWarning` --
          emitted, not raised, when the choice is inside its range and on
          its edge.
        * :mod:`~cultivars_engine.typing` -- the permitted values quoted in the
          messages.

    Example:
        An option outside its closed list, an order below its floor, and a
        transition matrix that is not stochastic:

        >>> import numpy as np
        >>> from cultivars_engine._core._validators import (
        ...     _validate_choice,
        ...     _validate_order,
        ...     _validate_transition,
        ... )
        >>> from cultivars_engine.typing import Trend
        >>> _validate_choice("quadratic", Trend, "trend")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        cultivars_engine.exceptions.SpecificationError: trend must be one of ('n', 'c', 'ct'); ...
        >>> _validate_order(-1, "order")
        Traceback (most recent call last):
            ...
        cultivars_engine.exceptions.SpecificationError: order must be >= 0; got -1.
        >>> _validate_transition(np.array([[0.5, 0.4], [0.5, 0.5]]), 2)
        Traceback (most recent call last):
            ...
        cultivars_engine.exceptions.SpecificationError: transition rows must each sum to 1.
    """


class NumericalError(CultivarsError, RuntimeError):
    """A computation failed numerically (non-finite input, singular system).

    The specification and shapes were valid but the arithmetic could
    not be carried out or would return nonsense: a ``nan`` or ``inf``
    in the data or a system matrix, a covariance that is not positive
    semidefinite, a lag polynomial exactly singular at some frequency,
    an unstable transition matrix where a stationary solution was asked
    for, an identification whose restrictions no factorization can
    honor. A ``RuntimeError`` rather than a ``ValueError`` because the
    failure is discovered in the computation, not in the argument, so a
    handler written for bad arguments does not swallow it.

    See Also:
        * :class:`~cultivars_engine.warnings.StabilityWarning` -- the
          warning category for a fit that succeeded but is non-stationary,
          which is not an error.

    Example:
        A missing value in a series, and the handler it reaches:

        >>> import numpy as np
        >>> from cultivars_engine._core._validators import _validate_endog
        >>> _validate_endog([1.0, 2.0, np.nan])
        Traceback (most recent call last):
            ...
        cultivars_engine.exceptions.NumericalError: endog contains non-finite values.
        >>> try:
        ...     _validate_endog([1.0, 2.0, np.nan])
        ... except ValueError:
        ...     print("argument handler")
        ... except RuntimeError:
        ...     print("computation handler")
        computation handler
    """
