# filepath: /src/cultivars_engine/_internals/__init__.py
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
"""Model layer: records, substrates, objectives and estimation bases.

:mod:`cultivars_engine._core` holds the numerical primitives, which
know nothing about any model. This subpackage holds everything that
does: the state-space substrates the models are written on, the
surfaces their optimizers search, the samplers, the estimation bases
the public models subclass and the records that carry results between
those pieces.

Two commitments shape the layer. First, the dependency runs one way.
Every module here may import from :mod:`cultivars_engine._core` and
none is imported by it, so the primitives can be read and tested
without a model in sight. Second, nothing here is public by name. The
public classes in ``cultivars`` subclass or re-export what they need
under their own names; the three names without a leading underscore
are the ones outside code implements or passes in.

Layout. The modules, by role:

* Records that carry state between pieces:
  :mod:`~cultivars_engine._internals._parameters`,
  :mod:`~cultivars_engine._internals._fits`,
  :mod:`~cultivars_engine._internals._results`,
  :mod:`~cultivars_engine._internals._posteriors`,
  :mod:`~cultivars_engine._internals._moments`,
  :mod:`~cultivars_engine._internals._coefficients`,
  :mod:`~cultivars_engine._internals._levels`,
  :mod:`~cultivars_engine._internals._layouts`,
  :mod:`~cultivars_engine._internals._states` and
  :mod:`~cultivars_engine._internals._solutions`.
* Verdicts and uncertainty:
  :mod:`~cultivars_engine._internals._assessments`,
  :mod:`~cultivars_engine._internals._selections`,
  :mod:`~cultivars_engine._internals._tests`, and
  :mod:`~cultivars_engine._internals._covariances` behind the
  :mod:`~cultivars_engine._internals._inferences` protocol.
* Interfaces outside code implements:
  :mod:`~cultivars_engine._internals._priors`,
  :mod:`~cultivars_engine._internals._predictors`,
  :mod:`~cultivars_engine._internals._engines` and
  :mod:`~cultivars_engine._internals._specifications`.
* Machinery: :mod:`~cultivars_engine._internals._substrates` with
  :mod:`~cultivars_engine._internals._filters` and
  :mod:`~cultivars_engine._internals._smoothers`;
  :mod:`~cultivars_engine._internals._systems` and
  :mod:`~cultivars_engine._internals._emitters`;
  :mod:`~cultivars_engine._internals._objectives` and
  :mod:`~cultivars_engine._internals._means`;
  :mod:`~cultivars_engine._internals._solvers`,
  :mod:`~cultivars_engine._internals._simulators` and
  :mod:`~cultivars_engine._internals._chains`.
* Bases: :mod:`~cultivars_engine._internals._models`, the estimation engines
  of the public models, and :mod:`~cultivars_engine._internals._mixins`, the
  behavior their results share.

Note:
    Every submodule is imported here, so the package is fully loaded on
    first import and the import order is fixed in one place. The
    modules are not layered among themselves beyond what their roles
    imply: thirteen of them import no sibling, and
    :mod:`~cultivars_engine._internals._models` imports twenty-three.

Example:
    The layer has thirty-one modules, three names without a leading
    underscore, and thirteen modules that import no sibling:

    >>> import ast
    >>> import pathlib
    >>> import cultivars_engine._internals as internals
    >>> len(internals.__all__), internals.__all__[0], internals.__all__[-1]
    (31, '_assessments', '_tests')
    >>> root = pathlib.Path(internals.__file__).parent
    >>> trees = {
    ...     path.stem: ast.parse(path.read_text())
    ...     for path in sorted(root.glob("_*.py"))
    ...     if path.stem != "__init__"
    ... }
    >>> sorted(trees) == sorted(internals.__all__)
    True
    >>> kinds = (ast.ClassDef, ast.FunctionDef)
    >>> sorted(
    ...     node.name
    ...     for tree in trees.values()
    ...     for node in tree.body
    ...     if isinstance(node, kinds) and not node.name.startswith("_")
    ... )
    ['MeanFunctionEngine', 'MeanPredictor', 'NumpyMLPEngine']
    >>> def siblings(tree):
    ...     found = set()
    ...     for node in ast.walk(tree):
    ...         if isinstance(node, ast.ImportFrom) and node.level == 1:
    ...             found.add(node.module or "")
    ...     return found
    >>> sum(not siblings(tree) for tree in trees.values()), len(siblings(trees["_models"]))
    (13, 23)
"""

from . import (
    _assessments,
    _chains,
    _coefficients,
    _covariances,
    _emitters,
    _engines,
    _filters,
    _fits,
    _inferences,
    _layouts,
    _levels,
    _means,
    _mixins,
    _models,
    _moments,
    _objectives,
    _parameters,
    _posteriors,
    _predictors,
    _priors,
    _results,
    _selections,
    _simulators,
    _smoothers,
    _solutions,
    _solvers,
    _specifications,
    _states,
    _substrates,
    _systems,
    _tests,
)

__all__ = [
    "_assessments",
    "_chains",
    "_coefficients",
    "_covariances",
    "_emitters",
    "_engines",
    "_filters",
    "_fits",
    "_inferences",
    "_layouts",
    "_levels",
    "_means",
    "_mixins",
    "_models",
    "_moments",
    "_objectives",
    "_parameters",
    "_posteriors",
    "_predictors",
    "_priors",
    "_results",
    "_selections",
    "_simulators",
    "_smoothers",
    "_solutions",
    "_solvers",
    "_specifications",
    "_states",
    "_substrates",
    "_systems",
    "_tests",
]
