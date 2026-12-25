# filepath: /src/cultivars_engine/_core/_loaders.py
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
"""Optional imports: reaching pandas and polars only when a conversion asks for them.

The engine computes on NumPy arrays and depends on nothing else at
import time. Dataframes appear in exactly one place, the ``to_pandas``
and ``to_polars`` renderers of the summary and result records, and the
library that backs each is imported at the moment the renderer is
called. This module is that deferred import.

Two commitments shape the module. First, importing the package never
imports a dataframe library, so a user who works in arrays pays nothing
for the renderers, in start-up time or in installed dependencies.
Second, a missing library is reported as an instruction. The error
names the module that is missing and the extra that installs it,
because a bare ``ModuleNotFoundError`` raised from inside a renderer
says neither which feature needed it nor what to do.

Layout. :func:`_require_optional` is the whole module. The mapping from
a module name to the extra that provides it is
:data:`~cultivars_engine._core._defaults._EXTRA`, and the callers are
the frame builders in :mod:`~cultivars_engine._core._converters` and
the renderers of
:class:`~cultivars_engine._core._containers._SummaryTable`.

Example:
    A module that is installed is returned as it is, and one that is
    not is refused with the command that would install it:

    >>> _require_optional("math").sqrt(4.0)
    2.0
    >>> _require_optional("not_a_frame_library")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ImportError: not_a_frame_library is required for this conversion but is not installed; ...
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

from ._defaults import _EXTRA


def _require_optional(module: str) -> ModuleType:
    """Import an optional frame backend, or explain how to install it.

    A thin wrapper over :func:`importlib.import_module` whose only purpose
    is the error: a missing module is turned from ``ModuleNotFoundError``
    into an ``ImportError`` that names the feature and the install command.

    Args:
        module: Top-level module name, ``"pandas"`` or ``"polars"``.

    Returns:
        The imported module. A module that is already imported is returned
        from the import cache, so repeated calls cost a dictionary lookup.

    Raises:
        ImportError: If the module is not installed, naming the extra that
            provides it. The original ``ModuleNotFoundError`` is chained.

    Note:
        The message gives the extra on the ``cultivars`` distribution
        (``pip install cultivars[pandas]``), which is how a user of the
        public package installs it; ``cultivars-engine`` declares extras of
        the same names. A name that is not in
        :data:`~cultivars_engine._core._defaults._EXTRA` is used as its own
        extra, which is correct for no distribution, so the function is for
        the two frame backends only. An ``ImportError`` raised *inside* an
        installed module is not caught and propagates unchanged.

    See Also:
        * :data:`~cultivars_engine._core._defaults._EXTRA` -- module name
          to extra.
        * :func:`~cultivars_engine._core._converters._to_pandas_frame` and
          :func:`~cultivars_engine._core._converters._to_polars_frame` --
          the frame builders that call it.
        * :class:`~cultivars_engine._core._containers._SummaryTable` --
          whose renderers call it.

    Example:
        >>> _require_optional("numpy").__name__
        'numpy'
        >>> _require_optional("not_a_frame_library")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ImportError: not_a_frame_library is required for this conversion but is not installed; ...
    """
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on env
        extra = _EXTRA.get(module, module)
        raise ImportError(
            f"{module} is required for this conversion but is not installed; "
            f"install it with `pip install cultivars[{extra}]`."
        ) from exc
