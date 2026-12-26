# filepath: /src/cultivars_engine/__init__.py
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
"""cultivars-engine: the numerical engine beneath cultivars.

This distribution holds what sits under the public models of cultivars:
the primitives that know nothing about any model, and the model
machinery the public classes subclass, call and re-export. It is
published on its own so that it can be released, typed and tested
separately, and every cultivars release pins exactly one release of it.
It is not the package to install for modelling. Install cultivars,
which brings along the engine release it was built against.

The package has one rule that every module keeps: imports run downward
only. ``_core`` imports from ``numpy``, ``scipy``, the standard library
and :mod:`~cultivars_engine.exceptions`; ``_internals`` imports from
``_core`` and the same four; nothing here imports from ``cultivars``.
``pandas`` and ``polars`` are optional and are imported only inside
the frame renderers that return them. A symbol belongs in
``_core`` when it has more than one consumer and can be stated without
reference to a model class, and in ``_internals`` the moment it knows
what a model is.

Almost every name is private. The two layers and everything in them
carry a leading underscore and no compatibility promise: a name, a
signature or a numerical detail can change in any release, which is
why cultivars pins the engine exactly and why any other code that
imports from them must do the same. The four public modules are the
exception. cultivars re-exports three of them as
``cultivars.exceptions``, ``cultivars.summary`` and
``cultivars.typing``, the classes are the same objects under either
import path, and their stability follows cultivars' policy. The
fourth, :mod:`~cultivars_engine.warnings`, is imported from here by
name.

Layout. :mod:`~cultivars_engine._core` is the primitive layer:
validators, matrix and lag-polynomial routines, estimators,
single-draw sampling primitives, transforms and reparameterizations,
spectra, wavelets, scoring rules, the value objects behind every
summary, structural protocols and package-wide defaults.
:mod:`~cultivars_engine._internals` is the model layer: the state-space
substrates with their filters and smoothers, objectives, solvers,
priors, simulators, the fit, posterior and result records, the
protected base classes the public models subclass and the mixins
results take behavior from. :mod:`~cultivars_engine.exceptions` holds
the error hierarchy every module raises from,
:mod:`~cultivars_engine.warnings` the warning categories,
:mod:`~cultivars_engine.summary` the records every ``summary()`` and
``information_criteria`` returns, and :mod:`~cultivars_engine.typing`
the aliases for categorical options.

Note:
    ``import cultivars_engine`` loads both private layers and three of
    the public modules. :mod:`~cultivars_engine.warnings` is not among
    the names the package imports or lists in ``__all__``, so
    ``cultivars_engine.warnings`` is an attribute of the package only
    after ``import cultivars_engine.warnings``. The version and the
    identity strings are in ``cultivars_engine.__about__``.

Example:
    The public modules work without cultivars installed:

    >>> from cultivars_engine.exceptions import CultivarsError, SpecificationError
    >>> issubclass(SpecificationError, CultivarsError), issubclass(SpecificationError, ValueError)
    (True, True)
    >>> from cultivars_engine.summary import InformationCriteria
    >>> ic = InformationCriteria.from_likelihood(llf=-120.5, nobs=200, n_params=4)
    >>> round(ic.aic, 2), round(ic.bic, 2), round(ic.hqic, 2)
    (249.0, 262.19, 254.34)

    The package lists five names, and the warnings module is not one
    of them:

    >>> import cultivars_engine
    >>> cultivars_engine.__all__
    ['_core', '_internals', 'exceptions', 'summary', 'typing']
    >>> from cultivars_engine.warnings import CultivarsWarning
    >>> issubclass(CultivarsWarning, UserWarning)
    True
"""

from __future__ import annotations

from . import (
    _core,
    _internals,
    exceptions,
    summary,
    typing,
)

__all__ = [
    "_core",
    "_internals",
    "exceptions",
    "summary",
    "typing",
]
