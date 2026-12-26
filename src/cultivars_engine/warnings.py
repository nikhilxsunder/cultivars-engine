# filepath: /src/cultivars_engine/warnings.py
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
"""Public warning hierarchy for cultivars.

A warning is the register for a result that was produced, reads like any
other, and means something other than its name promises. That is the
line between the three ways the package speaks about a problem. When
the object cannot be produced at all, one of the three exceptions in
:mod:`~cultivars_engine.exceptions` is raised. When a caveat is true of
the method whatever the data -- a Cholesky ordering, pointwise quantile
bands across rotations -- it is a note in the result's summary, where it
travels with the object. A warning is for the case between: the call
returned, nothing in the returned numbers shows that anything is
unusual, and the user would otherwise learn of it only by knowing to
look.

The categories are distinguished by *what* is compromised rather than
by which module noticed. :class:`DegenerateCaseWarning` is the choice:
an argument inside its admissible range that collapses the method to a
limiting case. :class:`StabilityWarning` is the fit: an estimate that is
non-stationary, so that forecasts and impulse responses computed from it
are not the objects their names promise. :class:`ExperimentalWarning` is
the surface: a name from :mod:`cultivars.experimental`, which may change
in any minor release. A user reading the category alone learns whether
to change an argument, reread a result, or pin a version; the message
then names the argument or the quantity and says what it collapsed to.

Two commitments shape the surface. First, the hierarchy is complete:
every category derives from :class:`CultivarsWarning`, so one filter on
that class silences, records or promotes to an error everything the
package warns about on purpose, and nothing else -- a ``RuntimeWarning``
from ``numpy`` or ``scipy`` passing through is not the package's and is
left alone. Second, the ancestry is single: :class:`CultivarsWarning` is
a ``UserWarning`` and no category derives from a second builtin. The
exceptions pair each class with the builtin that matches its failure
mode, but the same pairing here would put a package warning under
``RuntimeWarning``, the category commonly ignored wholesale to quiet
floating-point noise, and a filter written for ``numpy`` would silently
take the package's warnings with it. ``UserWarning`` is shown by default
and is rarely filtered as a class, which is what a caveat about a result
needs.

Layout. The four classes are the whole module; there is no emit helper,
no registry and no message formatting, because the sites that warn
compose their own messages in one shape -- what was asked, what it
collapses to, what to do instead -- exactly as the raise sites do for
errors. :class:`DegenerateCaseWarning` is emitted during argument
validation, before any computation, so that it arrives even if the call
later fails. :class:`ExperimentalWarning` is emitted on import.
:class:`StabilityWarning` describes an outcome and belongs after the fit
that produced it.

Note:
    The module is not imported by ``import cultivars_engine`` and is
    not re-exported by cultivars; import it by name, as
    ``cultivars.experimental`` does.

    The layout describes where each category belongs, and only one of
    them has an emitter at present. No site in the engine emits a
    warning. In cultivars, :class:`ExperimentalWarning` is emitted when
    :mod:`cultivars.experimental` is imported, and the one-particle
    case that motivates :class:`DegenerateCaseWarning` is reported by
    ``PerturbationDSGE`` as a plain ``UserWarning``, which a filter on
    :class:`CultivarsWarning` does not reach.

Example:
    One filter on the base class covers every category and leaves other
    warnings alone:

    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warnings.filterwarnings("ignore", category=CultivarsWarning)
    ...     warnings.warn("one particle", DegenerateCaseWarning)
    ...     warnings.warn("root on the unit circle", StabilityWarning)
    ...     warnings.warn("something else", UserWarning)
    >>> [w.category.__name__ for w in caught]
    ['UserWarning']

    A single category can be promoted to an error, which is how a
    simulation study discards the replications it does not want, and
    the base class catches it:

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("error", DegenerateCaseWarning)
    ...     try:
    ...         warnings.warn("one particle", DegenerateCaseWarning)
    ...     except CultivarsWarning as error:
    ...         print(type(error).__name__, isinstance(error, UserWarning))
    DegenerateCaseWarning True
"""

from __future__ import annotations

__all__ = [
    "CultivarsWarning",
    "DegenerateCaseWarning",
    "ExperimentalWarning",
    "StabilityWarning",
]


class CultivarsWarning(UserWarning):
    """Base class for every warning emitted by cultivars.

    Filter on this to silence, record or promote everything the package
    warns about on purpose -- a degenerate choice, a non-stationary fit,
    an unstable name -- while leaving alone the warnings it merely lets
    through, such as a ``RuntimeWarning`` from ``numpy`` or ``scipy``.
    Never emitted directly; every site uses one of the subclasses. A
    ``UserWarning``, so it is shown by default, and the only builtin in
    the ancestry of any category.

    See Also:
        * :class:`DegenerateCaseWarning` -- an admissible choice
          collapses the method to a limiting case.
        * :class:`StabilityWarning` -- a fit is non-stationary.
        * :class:`ExperimentalWarning` -- a name is outside the
          stability contract.
        * :class:`~cultivars_engine.exceptions.CultivarsError` -- the
          base of what is raised when a result cannot be produced.

    Example:
        >>> CultivarsWarning.__mro__[1:3]
        (<class 'UserWarning'>, <class 'Warning'>)
        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     warnings.warn("one particle", DegenerateCaseWarning)
        >>> issubclass(caught[0].category, CultivarsWarning)
        True
    """


class DegenerateCaseWarning(CultivarsWarning):
    """An admissible choice collapses the method to a degenerate case.

    The argument is inside its permitted range, so nothing is refused,
    but at this value the method stops being the method its name
    describes and becomes a limiting case of it. The motivating instance
    is a particle filter asked for one particle: with ``n_particles=1``
    the filter is a single-draw Monte Carlo estimate of the likelihood,
    which is valid and returned, and whose variance is far too high for
    inference. The category is the warning-side counterpart of
    :class:`~cultivars_engine.exceptions.SpecificationError`: that is
    raised when a choice is outside its range, this is emitted when the
    choice is inside the range and on its edge.

    Emitted while the arguments are validated, before any computation,
    so that it arrives even if the call later fails. The message names
    the argument and its value, says what the method collapses to, and
    says what to pass instead. Filter it when the degenerate case is the
    point of the exercise -- a smoke test, a timing run, a comparison
    against the limiting case.

    Note:
        The name is about the *choice*, not about the run. Weight
        degeneracy in a particle filter, where the effective sample size
        collapses during filtering, is an outcome of the computation and
        is not this category.

        No site emits the category at present. The one-particle case
        above is reported by ``PerturbationDSGE`` as a plain
        ``UserWarning``.

    See Also:
        * :class:`~cultivars_engine.exceptions.SpecificationError` --
          raised, not warned, when the choice is outside its permitted
          range.

    Example:
        The category can be recorded on its own:

        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     warnings.warn(
        ...         "n_particles=1 collapses the particle filter to a single draw",
        ...         DegenerateCaseWarning,
        ...     )
        >>> caught[0].category.__name__, issubclass(caught[0].category, UserWarning)
        ('DegenerateCaseWarning', True)

        Silencing it leaves the other categories in place:

        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     warnings.filterwarnings("ignore", category=DegenerateCaseWarning)
        ...     warnings.warn("one particle", DegenerateCaseWarning)
        ...     warnings.warn("root on the unit circle", StabilityWarning)
        >>> [w.category.__name__ for w in caught]
        ['StabilityWarning']
    """


class StabilityWarning(CultivarsWarning):
    """The warning category for a fitted model that is non-stationary.

    A fit that converged to a companion matrix with a root on or outside
    the unit circle is still a fit -- the estimates are reported, and the
    result's ``is_stable`` and ``stability_check()`` say what it found
    -- but forecasts, impulse responses and spectral densities from it
    are not the objects their names promise. This is the category a
    layer uses when it chooses to warn about that rather than refuse; a
    :class:`CultivarsWarning` rather than a
    :class:`~cultivars_engine.exceptions.CultivarsError` because nothing
    has failed. Filter it with :func:`warnings.filterwarnings` when the
    non-stationarity is the point of the exercise. Results also report
    instability in their summary notes, which are not affected by the
    filter.

    Note:
        No layer emits the category at present. A non-stationary fit is
        reported through ``is_stable``, ``stability_check()`` and the
        summary notes of its result.

    See Also:
        * :class:`~cultivars_engine.exceptions.NumericalError` --
          raised, not warned, when a computation *requires* stationarity
          and does not have it.

    Example:
        The category can be silenced or promoted on its own, leaving
        other warnings alone:

        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     warnings.warn("root on the unit circle", StabilityWarning)
        >>> issubclass(caught[0].category, UserWarning), caught[0].category.__name__
        (True, 'StabilityWarning')
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     warnings.filterwarnings("ignore", category=StabilityWarning)
        ...     warnings.warn("root on the unit circle", StabilityWarning)
        ...     warnings.warn("something else", UserWarning)
        >>> [w.category.__name__ for w in caught]
        ['UserWarning']
    """


class ExperimentalWarning(CultivarsWarning):
    """Emitted once when :mod:`cultivars.experimental` is imported.

    The experimental subpackage holds models from recent papers under a
    looser contract than the rest of the package: a name there may change
    or be removed in any minor release. The warning is a
    :class:`CultivarsWarning`, and so a ``UserWarning`` that is shown by
    default, and its own class so that it can be silenced precisely once
    the terms are accepted.

    See Also:
        * :mod:`cultivars.experimental` -- the subpackage that emits it.
        * :class:`CultivarsWarning` -- the base class a single filter
          covers.

    Example:
        The category can be recorded on its own:

        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     warnings.warn("unstable", ExperimentalWarning)
        >>> caught[0].category.__name__, issubclass(caught[0].category, UserWarning)
        ('ExperimentalWarning', True)
    """
