# filepath: /src/cultivars_engine/_core/_mappings.py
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
"""Lookup tables: published critical values, response surfaces and code maps.

The tables a test or a model reads by key. Most are numbers copied
from the paper that derived them: MacKinnon's response surfaces for
the Dickey-Fuller law, and the critical values of the KPSS, DF-GLS,
Ng-Perron, Zivot-Andrews and CUSUM tests. The rest translate one
vocabulary into another: Johansen's deterministic cases into trend
codes, a Bayes factor into Kass and Raftery's words, a data frequency
into the censoring rules of a turning-point dating.

Two commitments shape the module. First, a table holds what its
source tabulates and its docstring names the source and the layout,
so a value can be checked against the page it came from. Nothing here
is computed. Second, a table is used only where the reference law is
fixed. Where the law depends on the specification or the sample size,
it is simulated in :mod:`cultivars_engine._core._estimators` instead:
the cointegration rank statistics, the break-test functionals, the
seasonal unit-root statistics.

Layout. Code maps: :data:`_UNRESTRICTED_TREND`, :data:`_LEVELS_TREND`,
:data:`_KASS_RAFTERY_SCALE` and :data:`_TURNING_POINT_RULES`. The
Dickey-Fuller law: the p-value surfaces :data:`_MACKINNON_TAU_SMALL`
and :data:`_MACKINNON_TAU_LARGE` with their limits
:data:`_MACKINNON_TAU_STAR`, :data:`_MACKINNON_TAU_MIN` and
:data:`_MACKINNON_TAU_MAX`, and the critical-value surfaces
:data:`_MACKINNON_CRITICAL_2010`. Other unit-root tests:
:data:`_KPSS_CRITICAL`, :data:`_DFGLS_CRITICAL`,
:data:`_NG_PERRON_CRITICAL` with the detrending constants
:data:`_GLS_DETREND_C`, and :data:`_ZIVOT_ANDREWS_CRITICAL`. Stability:
:data:`_CUSUM_BOUNDARY`.

Note:
    The tables that hold three critical values hold them in the order
    of :data:`~cultivars_engine._core._defaults._CRITICAL_LEVELS`,
    1%, 5%, 10%. The dictionaries are annotated ``Final`` and are
    ordinary mutable dictionaries: nothing prevents a caller from
    changing an entry for every later test in the process.

Example:
    The two readings of the Dickey-Fuller law agree: at the limit of
    each critical-value surface the p-value surface returns the
    level.

    >>> from cultivars_engine._core import _mappings as m
    >>> from cultivars_engine._core._estimators import _mackinnon_pvalue
    >>> [row[0] for row in m._MACKINNON_CRITICAL_2010["c"]]
    [-3.43035, -2.86154, -2.56677]
    >>> [round(_mackinnon_pvalue(row[0], "c"), 2) for row in m._MACKINNON_CRITICAL_2010["c"]]
    [0.01, 0.05, 0.1]
    >>> m._KPSS_CRITICAL["c"][1], m._NG_PERRON_CRITICAL["c"]["MZa"]
    ((0.05, 0.463), (-13.8, -8.1, -5.7))
    >>> sorted(m._UNRESTRICTED_TREND) == sorted(m._LEVELS_TREND)
    True
"""

from __future__ import annotations

from typing import Final

from ._types import CointegrationTrend, Trend

__all__ = [
    "_CUSUM_BOUNDARY",
    "_DFGLS_CRITICAL",
    "_GLS_DETREND_C",
    "_KASS_RAFTERY_SCALE",
    "_KPSS_CRITICAL",
    "_LEVELS_TREND",
    "_MACKINNON_CRITICAL_2010",
    "_MACKINNON_TAU_LARGE",
    "_MACKINNON_TAU_MAX",
    "_MACKINNON_TAU_MIN",
    "_MACKINNON_TAU_SMALL",
    "_MACKINNON_TAU_STAR",
    "_NG_PERRON_CRITICAL",
    "_TURNING_POINT_RULES",
    "_UNRESTRICTED_TREND",
    "_ZIVOT_ANDREWS_CRITICAL",
]

_UNRESTRICTED_TREND: dict[CointegrationTrend, Trend] = {
    "none": "n",
    "restricted_constant": "n",
    "constant": "c",
    "restricted_trend": "c",
    "trend": "ct",
}
"""Trend code of the unrestricted deterministic terms, by Johansen case.

The terms that enter the differenced equations of an error-correction
model freely, outside the cointegrating relations: none for
``"none"`` and ``"restricted_constant"``, a constant for
``"constant"`` and ``"restricted_trend"``, a constant and a trend for
``"trend"``. A restricted term is not in this block; it is appended
to the lagged levels and estimated inside the relations.

See Also:
    * :data:`~cultivars_engine.typing.CointegrationTrend` -- the five
      cases.
    * :data:`_LEVELS_TREND` -- the terms of the implied levels form.
"""

_LEVELS_TREND: dict[CointegrationTrend, Trend] = {
    "none": "n",
    "restricted_constant": "c",
    "constant": "c",
    "restricted_trend": "ct",
    "trend": "ct",
}
"""Trend code of the levels form implied by each Johansen case.

Written as a vector autoregression in levels, an error-correction
model has a constant whenever a constant enters either inside or
outside the cointegrating relations, and a trend whenever a trend
does: ``"n"`` for ``"none"``, ``"c"`` for the two constant cases and
``"ct"`` for the two trend cases.

See Also:
    * :data:`_UNRESTRICTED_TREND` -- the short-run block of the same
      cases.
"""

_KASS_RAFTERY_SCALE: tuple[tuple[float, str], ...] = (
    (2.0, "not worth more than a bare mention"),
    (6.0, "positive"),
    (10.0, "strong"),
    (float("inf"), "very strong"),
)
r"""Kass and Raftery's (1995) verbal scale for a Bayes factor.

Pairs of an upper bound on :math:`\lvert 2 \log B \rvert` and the
words for evidence up to it: up to 2 "not worth more than a bare
mention", up to 6 "positive", up to 10 "strong", beyond that "very
strong". The scale is on twice the log Bayes factor so that it reads
like a likelihood-ratio statistic.

See Also:
    * :func:`~cultivars_engine._core._converters._evidence_label` --
      which reads the scale.

References:
    Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of
    the American Statistical Association*, 90(430), 773-795.
"""

_MACKINNON_TAU_SMALL: Final[dict[str, tuple[float, ...]]] = {
    "n": (0.6344, 1.2378, 3.2496e-2),
    "c": (2.1659, 1.4412, 3.8269e-2),
    "ct": (3.2512, 1.6047, 4.9588e-2),
}
"""MacKinnon's (1994) lower-tail p-value surface for the Dickey-Fuller law.

Keyed by trend code. The three coefficients are those of a quadratic
in the statistic, in increasing power, whose value the standard
normal distribution function turns into a p-value. It applies at and
below :data:`_MACKINNON_TAU_STAR`, the region where the test rejects.

See Also:
    * :func:`~cultivars_engine._core._estimators._mackinnon_pvalue` --
      which evaluates it.

References:
    MacKinnon, J. G. (1994). Approximate asymptotic distribution
    functions for unit-root and cointegration tests. *Journal of
    Business & Economic Statistics*, 12(2), 167-176.
"""

_MACKINNON_TAU_LARGE: Final[dict[str, tuple[float, ...]]] = {
    "n": (0.4797, 9.3557e-1, -0.6999e-1, 3.3066e-2),
    "c": (1.7339, 9.3202e-1, -1.2745e-1, -1.0368e-2),
    "ct": (2.5261, 6.1654e-1, -3.7956e-1, -6.0285e-2),
}
"""MacKinnon's (1994) p-value surface for the rest of the Dickey-Fuller law.

Keyed by trend code. The four coefficients are those of a cubic in
the statistic, in increasing power, used above
:data:`_MACKINNON_TAU_STAR`.
"""

_MACKINNON_TAU_STAR: Final[dict[str, float]] = {"n": -1.04, "c": -1.61, "ct": -2.89}
"""Statistic above which the p-value switches from the quadratic to the cubic."""

_MACKINNON_TAU_MIN: Final[dict[str, float]] = {"n": -19.0, "c": -18.83, "ct": -16.18}
"""Statistic below which the p-value is reported as zero.

The lower end of the range the surfaces were fitted on.
"""

_MACKINNON_TAU_MAX: Final[dict[str, float]] = {"n": 1.51, "c": 2.74, "ct": 0.7}
"""Statistic above which the p-value is reported as one.

The upper end of the range the surfaces were fitted on.
"""

_MACKINNON_CRITICAL_2010: Final[dict[str, tuple[tuple[float, float, float, float], ...]]] = {
    "n": (
        (-2.56574, -2.2358, -3.627, 0.0),
        (-1.94100, -0.2686, -3.365, 31.223),
        (-1.61682, 0.2656, -2.714, 25.364),
    ),
    "c": (
        (-3.43035, -6.5393, -16.786, -79.433),
        (-2.86154, -2.8903, -4.234, -40.040),
        (-2.56677, -1.5384, -2.809, 0.0),
    ),
    "ct": (
        (-3.95877, -9.0531, -28.428, -134.155),
        (-3.41049, -4.3904, -9.036, -45.374),
        (-3.12705, -2.5856, -3.925, -22.380),
    ),
}
r"""MacKinnon's (2010) critical-value surfaces for the Dickey-Fuller law.

Keyed by trend code; the rows are the 1%, 5% and 10% levels. Each row
is :math:`(\beta_\infty, \beta_1, \beta_2, \beta_3)` in

.. math::

   c(T) = \beta_\infty + \frac{\beta_1}{T} + \frac{\beta_2}{T^2}
   + \frac{\beta_3}{T^3} ,

so the first entry is the asymptotic critical value and the rest
correct it for the sample size.

See Also:
    * :func:`~cultivars_engine._core._estimators._mackinnon_critical_values`
      -- which evaluates the surfaces.

References:
    MacKinnon, J. G. (2010). Critical values for cointegration tests.
    Queen's Economics Department Working Paper No. 1227.
"""

_KPSS_CRITICAL: Final[dict[str, tuple[tuple[float, float], ...]]] = {
    "c": ((0.10, 0.347), (0.05, 0.463), (0.025, 0.574), (0.01, 0.739)),
    "ct": ((0.10, 0.119), (0.05, 0.146), (0.025, 0.176), (0.01, 0.216)),
}
"""Critical values of the KPSS statistic, from Kwiatkowski et al. (1992).

Keyed by trend code, ``"c"`` for stationarity around a level and
``"ct"`` around a trend. Each entry is a tuple of ``(level, critical
value)`` pairs at 10%, 5%, 2.5% and 1%, in increasing order of the
critical value, which is the order the interpolation of the p-value
needs.

See Also:
    * :func:`~cultivars_engine._core._estimators._kpss_pvalue` --
      which interpolates in the table.

References:
    Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y.
    (1992). Testing the null hypothesis of stationarity against the
    alternative of a unit root. *Journal of Econometrics*, 54(1-3),
    159-178.
"""

_DFGLS_CRITICAL: Final[dict[str, tuple[float, float, float]]] = {
    "c": (-2.58, -1.95, -1.62),
    "ct": (-3.48, -2.89, -2.57),
}
"""Asymptotic critical values of the DF-GLS statistic, by trend code.

From Elliott, Rothenberg and Stock (1996), at 1%, 5% and 10%. With a
constant the statistic has the Dickey-Fuller law of a regression
without deterministic terms, so the first row is that law's critical
values to two decimals; with a trend the law is its own.

References:
    Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient
    tests for an autoregressive unit root. *Econometrica*, 64(4),
    813-836.
"""

_NG_PERRON_CRITICAL: Final[dict[str, dict[str, tuple[float, float, float]]]] = {
    "c": {
        "MZa": (-13.8, -8.1, -5.7),
        "MZt": (-2.58, -1.98, -1.62),
        "MSB": (0.174, 0.233, 0.275),
        "MPT": (1.78, 3.17, 4.45),
    },
    "ct": {
        "MZa": (-23.8, -17.3, -14.2),
        "MZt": (-3.42, -2.91, -2.62),
        "MSB": (0.143, 0.168, 0.185),
        "MPT": (4.03, 5.48, 6.67),
    },
}
"""Asymptotic critical values of the four Ng-Perron statistics.

Keyed by trend code and then by statistic, ``"MZa"``, ``"MZt"``,
``"MSB"`` and ``"MPT"``, at 1%, 5% and 10%, from Table 1 of Ng and
Perron (2001) for GLS-detrended data. All four reject for values
below the critical value.

See Also:
    * :func:`~cultivars_engine._core._estimators._ng_perron_statistics`
      -- the statistics.

References:
    Ng, S., & Perron, P. (2001). Lag length selection and the
    construction of unit root tests with good size and power.
    *Econometrica*, 69(6), 1519-1554.
"""

_GLS_DETREND_C: Final[dict[str, float]] = {"c": -7.0, "ct": -13.5}
r"""Local-to-unity constants of GLS detrending, by trend code.

Elliott, Rothenberg and Stock detrend after quasi-differencing with
:math:`\bar\alpha = 1 + \bar c / T`. The constants, :math:`-7` with a
constant and :math:`-13.5` with a trend, are the alternatives at
which the asymptotic power envelope of a 5% test is one half.
"""

_ZIVOT_ANDREWS_CRITICAL: Final[dict[str, tuple[float, float, float]]] = {
    "c": (-5.34, -4.80, -4.58),
    "t": (-4.93, -4.42, -4.11),
    "ct": (-5.57, -5.08, -4.82),
}
"""Critical values of the Zivot-Andrews statistic, by break model.

From Zivot and Andrews (1992), at 1%, 5% and 10%. ``"c"`` breaks the
intercept (their model A), ``"t"`` the trend slope (model B) and
``"ct"`` both (model C). They are asymptotic values for a break date
chosen to minimize the statistic, which is why they lie well below
the Dickey-Fuller ones.

See Also:
    * :func:`~cultivars_engine._core._estimators._zivot_andrews` --
      the statistic.

References:
    Zivot, E., & Andrews, D. W. K. (1992). Further evidence on the
    great crash, the oil-price shock, and the unit-root hypothesis.
    *Journal of Business & Economic Statistics*, 10(3), 251-270.
"""

_CUSUM_BOUNDARY: Final[dict[str, float]] = {"1%": 1.143, "5%": 0.948, "10%": 0.850}
r"""Multipliers of the CUSUM boundary of Brown, Durbin and Evans (1975).

Keyed by level. With :math:`n` recursive residuals the path of scaled
cumulative sums is compared with the pair of lines

.. math::

   \pm a \bigl( \sqrt{n} + 2 t / \sqrt{n} \bigr), \qquad
   t = 1, \dots, n ,

and :math:`a` is the multiplier that gives the probability of
crossing under constant coefficients its level.

See Also:
    * :func:`~cultivars_engine._core._estimators._recursive_residuals`
      -- the residuals that are cumulated.

References:
    Brown, R. L., Durbin, J., & Evans, J. M. (1975). Techniques for
    testing the constancy of regression relationships over time.
    *Journal of the Royal Statistical Society: Series B*, 37(2),
    149-163.
"""

_TURNING_POINT_RULES: Final[dict[str, tuple[int, int, int]]] = {
    "quarterly": (2, 2, 5),
    "monthly": (5, 6, 15),
}
"""Window and minimum durations of a turning-point dating, by frequency.

Each entry is ``(window, min_phase, min_cycle)`` in observations: the
half-width within which a turn must be the extreme, the shortest
phase and the shortest full cycle that survive censoring. The
quarterly triple is Harding and Pagan's, the monthly one follows Bry
and Boschan.

See Also:
    * :func:`~cultivars_engine._core._estimators._candidate_turns` and
      :func:`~cultivars_engine._core._estimators._enforce_durations`
      -- which apply the window and the durations.
"""
