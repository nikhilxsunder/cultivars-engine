# filepath: /src/cultivars_engine/_core/_types.py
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

"""Type aliases for the options a specification takes in words.

Where the aliases of :mod:`cultivars_engine.typing` are defined. A
model specification is a few numbers and a few words, ``trend="ct"``,
``vol="GJR"``, ``frequency="flow"``, and each word comes from a closed
list. The lists are stated here once, as PEP 695 ``type`` aliases over
:data:`~typing.Literal`, and the public module re-exports every name
in this one.

Two commitments shape the module. First, one statement of a list
serves both the type checker and the run-time check. An alias used as
an annotation lets a checker reject a misspelled option where the
call is written, and
:func:`~cultivars_engine._core._validators._validate_choice` unwraps
the same alias to its permitted values, so the annotation and the
error message cannot drift apart. Second, a value of an alias is a
specification choice with statistical content and never a display
option: :data:`CointegrationTrend` selects the null law of the rank
test, :data:`Frequency` what a low-frequency reading constrains,
:data:`PanelEffects` whether the estimator carries the Nickell bias.
A family that needs different arguments is a different surface and is
left out of the list on purpose, as the fractionally integrated
family is left out of :data:`Vol`.

Layout, by the surface an alias governs. Conditional mean:
:data:`Trend`, :data:`Method`, :data:`Transition`, :data:`Activation`
and :data:`LongMemoryMethod`. Conditional variance: :data:`Mean` and
:data:`Vol`. Systems: :data:`CointegrationTrend`, :data:`PanelEffects`,
:data:`Penalty`, :data:`Frequency` and :data:`FunctionalBasis`.
Regimes: :data:`ProbabilityType` and :data:`Regime`. Optimization:
:data:`OptimizerMethod` and :data:`OptimizerOptions`. Two names are
structural types and not lists of options: :data:`Residuals`, the
signature of a model's equilibrium conditions, and :data:`FTest`, the
tuple the nonlinearity tests return.

Note:
    The aliases are lazily evaluated, so importing the module
    evaluates no ``Literal``. Not every signature uses them: a number
    of constructors, in the engine and in ``cultivars``, annotate a
    categorical option as ``str`` and rely on the run-time check
    alone, so a type checker sees those calls as taking any string.
    :data:`Activation` and :data:`LongMemoryMethod` annotate nothing
    in either distribution at present.

Example:
    An alias lists its own values, and the validator reads them from
    it:

    >>> import typing
    >>> from cultivars_engine._core._types import Trend
    >>> from cultivars_engine._core._validators import _validate_choice
    >>> typing.get_args(Trend.__value__)
    ('n', 'c', 'ct')
    >>> _validate_choice("ct", Trend, "trend")
    'ct'
    >>> _validate_choice("linear", Trend, "trend")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    cultivars_engine.exceptions.SpecificationError: trend must be one of ('n', 'c', 'ct'); ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from scipy.optimize._minimize import _MinimizeOptions as OptimizerOptions
else:
    OptimizerOptions = dict
    """Keyword options accepted by :func:`scipy.optimize.minimize`.

    Aliased from the ``scipy-stubs`` ``TypedDict`` so that a mistyped option key or
    value is a type error rather than a silently ignored dictionary entry. The name
    is private to the stubs and does not exist at runtime, hence the guard; the
    runtime fallback keeps ``typing.get_type_hints`` working for Sphinx autodoc.
    """

__all__ = [
    "Activation",
    "CointegrationTrend",
    "FTest",
    "Frequency",
    "FunctionalBasis",
    "LongMemoryMethod",
    "Mean",
    "Method",
    "OptimizerMethod",
    "OptimizerOptions",
    "PanelEffects",
    "Penalty",
    "ProbabilityType",
    "Regime",
    "Residuals",
    "Transition",
    "Trend",
    "Vol",
]

type CointegrationTrend = Literal[
    "none", "restricted_constant", "constant", "restricted_trend", "trend"
]
"""Where a deterministic term sits relative to the cointegrating space.

Johansen's five cases. A constant or trend can enter inside the
cointegrating relations, outside them in the short-run equation, or
not at all, and the three say different things about the long run: a
constant restricted to the cointegrating space allows the relations a
non-zero equilibrium level without giving the levels a drift, while
an unrestricted one does both. The asymptotic distribution of the
rank statistics depends on which of the five holds, so this is not a
display option.

In order of generality: ``"none"`` has no deterministic term;
``"restricted_constant"`` a constant inside the relations;
``"constant"`` an unrestricted constant; ``"restricted_trend"`` an
unrestricted constant and a trend inside the relations; ``"trend"``
an unrestricted constant and trend.

See Also:
    * :data:`~cultivars_engine._core._mappings._UNRESTRICTED_TREND`
      and :data:`~cultivars_engine._core._mappings._LEVELS_TREND` --
      what each case means for the short-run regression and for the
      levels form.
    * :func:`~cultivars_engine._core._estimators._simulate_cointegration_null`
      -- the null law of the rank statistics by case.
"""

type OptimizerMethod = Literal["L-BFGS-B", "Nelder-Mead"]
"""Minimizer an objective asks :func:`scipy.optimize.minimize` to use.

Deliberately narrower than the full scipy list: an objective that
needs a third algorithm adds it here, which keeps the set of
minimizers the package actually exercises visible in one place.
``"L-BFGS-B"`` is the quasi-Newton method with box bounds, for smooth
likelihoods; ``"Nelder-Mead"`` is the derivative-free simplex, for
objectives that are simulated or not differentiable.
"""

type Method = Literal["css", "exact"]
"""Estimator of a conditional-mean model.

``"css"`` minimizes the conditional sum of squares, which treats the
observations before the sample as fixed and is a least-squares
problem. ``"exact"`` maximizes the exact Gaussian likelihood, which
integrates over them. The two agree asymptotically for a stationary
model and differ most in a short sample or near a unit root.
"""

type Trend = Literal["n", "c", "ct"]
"""Deterministic terms of a regression, as ``"n"``, ``"c"`` or ``"ct"``.

None, a constant, or a constant and a linear trend. The same three
codes are used wherever a deterministic block is built, so a unit-root
test, an autoregression and the levels form of an error-correction
model mean the same thing by them.

See Also:
    * :func:`~cultivars_engine._core._matrices._deterministic_columns`
      -- the columns each code produces.
    * :data:`~cultivars_engine._core._defaults._TREND_WIDTH` -- how
      many there are.
"""

type Mean = Literal["constant", "zero"]
"""Conditional-mean specification of a volatility model.

``"constant"`` estimates a mean and models the variance of the
deviations from it; ``"zero"`` takes the series as already centered,
as for residuals of another model.
"""

type Vol = Literal["GARCH", "GJR", "EGARCH"]
"""Finite-order conditional-variance family.

``"GARCH"`` is the symmetric recursion, ``"GJR"`` adds a term for
negative shocks, and ``"EGARCH"`` models the log variance. The
fractionally integrated family is deliberately absent: its order is
fixed at ``(1, d, 1)`` and it takes a truncation lag instead of
``p``, ``o``, ``q``, so it is a different specification surface
rather than another value of this option.

See Also:
    * :func:`~cultivars_engine._core._recursions._linear_variance_recursion`
      and
      :func:`~cultivars_engine._core._recursions._log_variance_recursion`
      -- the recursions behind the three.
"""

type Transition = Literal["logistic", "exponential"]
"""Transition function of a smooth-transition model.

``"logistic"`` moves monotonically from one regime to the other as
the transition variable crosses the location, the LSTAR model, so the
regimes are low and high values. ``"exponential"`` is symmetric about
the location, the ESTAR model, so the regimes are near it and far
from it.
"""

type Activation = Literal["tanh", "relu"]
"""Hidden-layer activation of a neural mean function.

``"tanh"`` or ``"relu"``. Nothing is annotated with the alias at
present; the fitted network takes its activation as a string.
"""

type LongMemoryMethod = Literal["gph", "local_whittle"]
"""Semiparametric estimator of the fractional differencing parameter.

``"gph"`` is the log-periodogram regression and ``"local_whittle"``
the local Whittle estimator. Nothing is annotated with the alias at
present, and the exact local Whittle estimator, which the package
also has, is not among its values.
"""

type ProbabilityType = Literal["smoothed", "filtered", "predicted"]
"""Which regime probabilities of a Markov-switching model are meant.

``"predicted"`` conditions on the observations before the date,
``"filtered"`` on those up to it, and ``"smoothed"`` on the whole
sample: the three posteriors a Hamilton filter and a Kim smoother
produce.
"""

type PanelEffects = Literal["none", "unit"]
"""Which intercepts a panel vector autoregression lets vary across units.

``"unit"`` estimates one intercept per unit as a dummy block, which
is the least-squares dummy-variable estimator and carries the Nickell
bias. ``"none"`` pools the deterministic terms, which is only
defensible when the units are known to share a mean. Slopes are
pooled under both -- unit-varying dynamics are a different
specification, not a value of this option.
"""

type Frequency = Literal["high", "stock", "flow"]
"""How often a variable is seen, and what a low-frequency reading measures.

``"high"`` is observed every sub-period. ``"stock"`` is a level read
at the end of the low-frequency period -- a survey balance, an
end-of-quarter position -- so the reading is the last sub-period's
value and nothing else. ``"flow"`` is accumulated across the period
-- output, spending, hours -- so the reading is a weighted
combination of every sub-period in it.

The distinction is not presentational. A stock reading pins down one
latent value; a flow reading pins down a weighted sum and leaves the
individual sub-periods free to move against each other. Treating a
flow as a stock throws away two thirds of a quarterly constraint and
silently changes what the model is fitted to.

See Also:
    * :func:`~cultivars_engine._core._polynomials._aggregation_weights`
      -- the weights a flow reading puts on its sub-periods.
"""

type FunctionalBasis = Literal["fpca", "nelson-siegel", "bspline"]
"""Basis in which a functional model represents its curves.

``"fpca"`` uses the leading functional principal components of the
sample, ``"nelson-siegel"`` the level, slope and curvature loadings,
and ``"bspline"`` a B-spline basis.
"""

type Regime = Literal["lower", "upper"]
"""Which regime of an observed-regime model an operation reads.

``"lower"`` is the regime in force when the threshold variable is at
or below the threshold, ``"upper"`` the one above it.
"""

type Penalty = Literal["lasso", "adaptive", "scad", "mcp", "group"]
"""Penalty family of a sparse vector autoregression.

``"lasso"`` penalizes each coefficient by its absolute value;
``"adaptive"`` reweights that penalty by a pilot estimate;
``"scad"`` and ``"mcp"`` are the nonconvex penalties that stop
shrinking large coefficients; ``"group"`` penalizes all coefficients
of a lag together, so a lag enters or leaves as a block.
"""

type Residuals = Callable[
    [
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
    npt.NDArray[np.float64],
]
"""Signature of a model's equilibrium conditions, for the perturbation solver.

A callable taking four vectors, the controls of the next period and of
this one and the states of the next period and of this one,
``(y_next, y, x_next, x)``, and returning the residuals of the
:math:`n_x + n_y` conditions, which are zero at the steady state.

See Also:
    * :func:`~cultivars_engine._internals._solvers._solve_perturbation`
      -- which differentiates the callable around the steady state.
"""

type FTest = tuple[float, float, int, int]
"""An F test as ``(statistic, p-value, numerator df, denominator df)``.

See Also:
    * :func:`~cultivars_engine._core._estimators._terasvirta_lm` --
      which returns four of them.
"""
