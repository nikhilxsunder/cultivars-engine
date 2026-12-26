# filepath: /src/cultivars_engine/_core/__init__.py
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

"""Primitive layer: constants, value records, contracts and pure functions.

Nothing in this subpackage knows what a model is. Its functions take
arrays and plain values and return arrays, tuples and small records;
the models, the results and the estimation mechanisms that call them
live in :mod:`cultivars_engine._internals`, and the public classes in
``cultivars``.

Two commitments shape the layer. First, the dependency runs one way.
No module here imports from :mod:`cultivars_engine._internals`, so
anything in the layer can be read, tested and reused without a model
in sight, and every module above it may import from it freely.
Second, a symbol belongs here when it has more than one consumer.
That is the test for ``_core`` rather than ``_internals``, which
houses the plumbing of a single mechanism beside the mechanism that
uses it.

Layout. Constants and vocabulary:
:mod:`~cultivars_engine._core._defaults` (numbers),
:mod:`~cultivars_engine._core._mappings` (published tables and code
maps), :mod:`~cultivars_engine._core._notes` (shared wording) and
:mod:`~cultivars_engine._core._types` (option aliases). Records and
contracts: :mod:`~cultivars_engine._core._containers` and
:mod:`~cultivars_engine._core._protocols`. Input and output:
:mod:`~cultivars_engine._core._validators`,
:mod:`~cultivars_engine._core._converters` and
:mod:`~cultivars_engine._core._loaders`. Linear algebra and lag
polynomials: :mod:`~cultivars_engine._core._matrices`,
:mod:`~cultivars_engine._core._polynomials`,
:mod:`~cultivars_engine._core._rotations` and
:mod:`~cultivars_engine._core._scales`. Transforms and recursions:
:mod:`~cultivars_engine._core._transforms`,
:mod:`~cultivars_engine._core._reparams` and
:mod:`~cultivars_engine._core._recursions`. Estimation, testing and
sampling: :mod:`~cultivars_engine._core._estimators`,
:mod:`~cultivars_engine._core._scores` and
:mod:`~cultivars_engine._core._samplers`. The frequency domain:
:mod:`~cultivars_engine._core._spectra` and
:mod:`~cultivars_engine._core._wavelets`.

Note:
    The second commitment is the intent and does not hold for every
    name at present. Some have a single consumer, as the Kalman
    record :class:`~cultivars_engine._core._containers._ForwardPass`
    has, and some have none, as
    :class:`~cultivars_engine._core._containers._LagPolynomial` has;
    the docstring of each such name says so. Every name is private:
    the public surface of the engine is
    :mod:`cultivars_engine.typing`, :mod:`cultivars_engine.summary`
    and :mod:`cultivars_engine.exceptions`.

Example:
    The layer has twenty-one modules, and none of them imports from
    the layer above:

    >>> import ast
    >>> import pathlib
    >>> import cultivars_engine._core as core
    >>> len(core.__all__), core.__all__[0], core.__all__[-1]
    (21, '_containers', '_wavelets')
    >>> def imported(path):
    ...     tree = ast.parse(path.read_text())
    ...     return {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    >>> root = pathlib.Path(core.__file__).parent
    >>> any("_internals" in name for path in root.glob("*.py") for name in imported(path))
    False
"""

from __future__ import annotations

from . import (
    _containers,
    _converters,
    _defaults,
    _estimators,
    _loaders,
    _mappings,
    _matrices,
    _notes,
    _polynomials,
    _protocols,
    _recursions,
    _reparams,
    _rotations,
    _samplers,
    _scales,
    _scores,
    _spectra,
    _transforms,
    _types,
    _validators,
    _wavelets,
)

__all__ = [
    "_containers",
    "_converters",
    "_defaults",
    "_estimators",
    "_loaders",
    "_mappings",
    "_matrices",
    "_notes",
    "_polynomials",
    "_protocols",
    "_recursions",
    "_reparams",
    "_rotations",
    "_samplers",
    "_scales",
    "_scores",
    "_spectra",
    "_transforms",
    "_types",
    "_validators",
    "_wavelets",
]
