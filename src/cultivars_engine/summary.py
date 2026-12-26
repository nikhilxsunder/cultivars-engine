# filepath: /src/cultivars_engine/summary.py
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
r"""The reporting surface: the records every fitted result renders itself through.

A fitted result is a frozen record, and ``summary()`` does not format
it; it returns a :class:`SummaryTable`, a second record holding the
*structure* of the report -- a title, a block of scalar metadata, one
coefficient table, and the closing notes that state what the numbers
assume -- which renders on demand as fixed-width text, as HTML in a
notebook, or as a dataframe. :class:`InformationCriteria` is the record
behind every ``information_criteria`` property: the three penalized
likelihoods,

.. math::

   \mathrm{AIC} = -2\ell + 2k, \qquad
   \mathrm{BIC} = -2\ell + k \log n, \qquad
   \mathrm{HQIC} = -2\ell + 2k \log\log n,

for a maximized log-likelihood :math:`\ell`, parameter count :math:`k`
and sample size :math:`n`, with the convention for :math:`k` stated by
the result that produced it.

Two commitments shape the surface. First, the two records are defined
once, in ``_core``, and this module is their public name: every
``summary()`` and ``information_criteria`` in the package returns an
instance of the classes documented here, so their methods and fields are
stable API, and the engine pages document the same objects only as
internals. Second, nothing here is specific to a model family; a record
that needs more structure than a title, metadata, one table and notes
belongs beside the result that needs it.

Layout. :class:`SummaryTable` with its ``to_text``, ``to_pandas`` and
``to_polars`` renderers and the ``_repr_html_`` a notebook calls, and
:class:`InformationCriteria` with ``from_likelihood``. Both are defined
in :mod:`~cultivars_engine._core._containers` and are bound to this
module so that annotations, pickles and the API reference all name
them here.

Note:
    The binding rewrites ``__module__``, ``__name__`` and
    ``__qualname__`` of the two classes, and three things follow from
    it. The classes are one object under three paths, here, in
    ``_core._containers`` and in ``cultivars.summary``.
    :func:`inspect.getsource` cannot find their source, because it
    looks in this file. And a doctest run of either module does not
    collect the examples in their methods.

    The frame renderers import ``pandas`` or ``polars`` when called and
    not before; both are optional extras of the engine.

Example:
    Both records are built by hand here; a fitted result builds them
    the same way. The criteria are the three formulas above:

    >>> import math
    >>> from cultivars_engine.summary import InformationCriteria, SummaryTable
    >>> ic = InformationCriteria.from_likelihood(llf=-120.5, nobs=200, n_params=4)
    >>> math.isclose(ic.aic, 241.0 + 2 * 4), math.isclose(ic.bic, 241.0 + 4 * math.log(200))
    (True, True)
    >>> math.isclose(ic.hqic, 241.0 + 2 * 4 * math.log(math.log(200)))
    True
    >>> ic.aic < ic.hqic < ic.bic
    True

    A table holds strings and formats nothing until it is rendered:

    >>> table = SummaryTable(
    ...     title="AR(1)",
    ...     metadata=(("No. observations", "120"), ("Method", "css")),
    ...     columns=("", "coef", "std err"),
    ...     rows=(("const", "0.012", "0.091"), ("ar.L1", "0.503", "0.080")),
    ...     notes=("Standard errors are conditional on the first observation.",),
    ... )
    >>> lines = table.to_text().splitlines()
    >>> lines[0].strip(), lines[6], lines[-1] == table.notes[0]
    ('AR(1)', 'ar.L1     0.503     0.080', True)
    >>> str(table) == table.to_text(), table._repr_html_().startswith("<div")
    (True, True)

    The classes carry this module's name, and a pickle goes through it:

    >>> import pickle
    >>> SummaryTable.__module__, SummaryTable.__qualname__
    ('cultivars_engine.summary', 'SummaryTable')
    >>> pickle.loads(pickle.dumps(table)) == table
    True
"""

from ._core._containers import _InformationCriteria as InformationCriteria
from ._core._containers import _SummaryTable as SummaryTable

__all__ = ["InformationCriteria", "SummaryTable"]

# Bind the records to their public name, so reprs, pickles, annotations and
# the API reference all say ``cultivars_engine.summary.SummaryTable`` rather than
# the private ``_core`` spelling. Pickles resolve ``__module__.__qualname__``,
# so both must name an attribute that exists here.
for _record, _public in (
    (InformationCriteria, "InformationCriteria"),
    (SummaryTable, "SummaryTable"),
):
    _record.__module__ = __name__
    _record.__name__ = _record.__qualname__ = _public
del _record, _public
