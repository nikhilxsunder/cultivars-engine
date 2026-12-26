# filepath: /src/cultivars_engine/_core/_defaults.py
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

r"""Named numerical constants and estimator defaults.

The numbers the engine and ``cultivars`` share: mathematical
constants, bounds that keep a parameter inside its admissible region,
tolerances, default tuning values of estimators and samplers, minimum
sample sizes, simulation counts, published approximations and priors,
and a few display labels. Each is a ``Final`` module attribute with a
docstring that says what it is for and, where the value is a choice,
why it is this one.

Two commitments shape the module. First, a number that more than one
function must agree on, or that a user would want to look up, has one
definition here and is imported where it is used, so a default cannot
differ between a model and the diagnostic that reproduces it. Second,
the constants are private by naming convention because they are
implementation detail: changing one changes fitted output, so none is
public API, and a default that a user may want to change is an
argument of the function that reads it.

Layout, in the order of the file. Mathematical constants and
parameter bounds (:data:`_LOG_2PI` to :data:`_TINY`); estimator
defaults (:data:`_DEFAULT_TRUNCATION` to :data:`_RANK_TOL`); the
stochastic-volatility approximation of Kim, Shephard and Chib and the
sampler settings around it (:data:`_KSC_PROB` to
:data:`_LEVERAGE_START_GRID`); convergence diagnostics, marginal
likelihoods and predictive checks (:data:`_MIN_CHAIN_DRAWS` to
:data:`_EXTREME_PVALUE`); priors (:data:`_KSC_MU_PRIOR` to
:data:`_UCSV_VOL_OF_VOL_PRIOR`); forecast comparison
(:data:`_MIN_COMPARISON_ORIGINS` to :data:`_MCS_ALPHA`); test
conventions and simulation counts (:data:`_CRITICAL_LEVELS` to
:data:`_MIN_SEASONAL_CYCLES`); filters, spectra and wavelets
(:data:`_METHOD_TITLES` to :data:`_SCALING_FILTERS`).

Note:
    Not every number in the package is here. Literals remain in the
    functions, ``1e-300`` among them although :data:`_TINY` holds the
    same value, and two constants are read by nothing at present:
    :data:`_PERSISTENCE_MAX` and :data:`_STABILITY_TOL`, whose values
    are written out where they are used. Some values carry a
    guarantee that a test pins: see ``tests/_core/test_defaults.py``
    and ``tests/_core/test_named_floors.py``.

Example:
    The seven-component mixture reproduces the first two moments of
    the law it approximates, the log of a :math:`\chi^2_1` variate,
    and the wavelet filters have unit energy and sum to
    :math:`\sqrt{2}`:

    >>> import numpy as np
    >>> from cultivars_engine._core import _defaults as d
    >>> mean = float(d._KSC_PROB @ d._KSC_MEAN)
    >>> second = float(d._KSC_PROB @ (d._KSC_VAR + d._KSC_MEAN**2))
    >>> round(mean, 3), d._LOG_CHI2_MEAN
    (-1.27, -1.2704)
    >>> round(second - mean**2, 2), round(d._LOG_CHI2_VAR, 2)
    (4.93, 4.93)
    >>> [(name, round(float(np.sum(np.square(g))), 8), bool(np.isclose(sum(g), d._SQRT2)))
    ...  for name, g in d._SCALING_FILTERS.items()]
    [('haar', 1.0, True), ('d4', 1.0, True), ('la8', 1.0, True)]
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "_ADAPTIVE_PILOT_RIDGE",
    "_ADAPTIVE_WEIGHT_FLOOR",
    "_ADAPT_FLOOR",
    "_BDS_RADIUS",
    "_BRIDGE_MAX_ITER",
    "_BRIDGE_TOL",
    "_CAPACITY_WARNING",
    "_COHERENCE_SURROGATES",
    "_CRITICAL_ALPHAS",
    "_CRITICAL_LEVELS",
    "_DEFAULT_ALPHA",
    "_DEFAULT_GRID",
    "_DEFAULT_MAX_ITER",
    "_DEFAULT_STARTS",
    "_DEFAULT_TOL",
    "_DEFAULT_TRIM",
    "_DEFAULT_TRUNCATION",
    "_DISCREPANCY_STATISTICS",
    "_D_MAX",
    "_ELW_BOUNDS",
    "_EXTRA",
    "_EXTREME_PVALUE",
    "_FACTOR_SV_MIN_OBS",
    "_GIG_MAX_ROUNDS",
    "_GIG_TINY",
    "_GPH_EXPONENT",
    "_HANSEN_REPLICATIONS",
    "_HEGY_REPLICATIONS",
    "_KSC_MEAN",
    "_KSC_MU_PRIOR",
    "_KSC_PHI_PRIOR",
    "_KSC_PROB",
    "_KSC_SIGMA2_PRIOR",
    "_KSC_VAR",
    "_LEVERAGE_START_GRID",
    "_LOG_2PI",
    "_LOG_CHI2_MEAN",
    "_LOG_CHI2_VAR",
    "_LW_BOUNDS",
    "_MCS_ALPHA",
    "_MCS_BOOTSTRAP",
    "_METHOD_LABELS",
    "_METHOD_TITLES",
    "_MHM_TAU",
    "_MIN_CHAIN_DRAWS",
    "_MIN_COMPARISON_ORIGINS",
    "_MIN_ESS_PER_CHAIN",
    "_MIN_LONG_MEMORY_OBS",
    "_MIN_REPLICATIONS",
    "_MIN_SEASONAL_CYCLES",
    "_MIN_SPECTRUM_OBS",
    "_MORLET_OMEGA0",
    "_NS_MIN_DATES",
    "_NS_MIN_MATURITIES",
    "_NU_PRIOR_RATE",
    "_OFFSET",
    "_PACF_CLIP",
    "_PENALTY",
    "_PERSISTENCE_MAX",
    "_RANK_TOL",
    "_RHAT_TOL",
    "_ROW_SUM_ATOL",
    "_SCALES_PER_OCTAVE",
    "_SCALING_FILTERS",
    "_SCHEMA_VERSION",
    "_SIMULATION_BURN",
    "_SPECTRAL_METHOD_TITLES",
    "_SQRT2",
    "_SQRT_2_OVER_PI",
    "_STABILITY_TOL",
    "_STUDENT_DF_GRID",
    "_STUDENT_DF_START",
    "_TARGET_ACCEPTANCE",
    "_TINY",
    "_TREND_WIDTH",
    "_UCSV_VOL_OF_VOL_PRIOR",
    "_WHITTLE_EXPONENT",
]

_SCHEMA_VERSION: Final[int] = 1
"""Serialization schema version stamped onto every result object.

The default of the ``schema_version`` field of the base result
record, so that a saved result carries the layout it was written
under.
"""

_LOG_2PI: Final[float] = float(np.log(2.0 * np.pi))
r"""The Gaussian log-likelihood constant, :math:`\log 2\pi`.

One definition for every likelihood in the package, so that
log-likelihoods computed by different routes agree to the last digit.
"""

_SQRT_2_OVER_PI: Final[float] = float(np.sqrt(2.0 / np.pi))
r"""The mean absolute value :math:`\sqrt{2/\pi}` of a standard normal variate.

The centering term of the EGARCH magnitude effect
:math:`\lvert z_t \rvert - \mathbb{E}\lvert z_t \rvert`, read by
:func:`~cultivars_engine._core._recursions._log_variance_recursion`
and by the simulator of the same model.
"""

_PACF_CLIP: Final[float] = 0.999
r"""Bound applied to partial autocorrelations before the arctanh transform.

:func:`~cultivars_engine._core._reparams._pack_stationary` maps
partial autocorrelations in :math:`(-1, 1)` to the real line by
:math:`\operatorname{arctanh}`, which is infinite at the ends. The
bound keeps a coefficient vector on the edge of stationarity at a
finite starting point.
"""

_D_MAX: Final[float] = 0.499
r"""Bound on the absolute fractional differencing parameter.

The stationary and invertible region is :math:`\lvert d \rvert <
1/2`; the fractional models map their parameter into
:math:`(-0.499, 0.499)`, and the default search interval of
:func:`~cultivars_engine._core._estimators._local_whittle_d` ends at
the same value, so an estimate of 0.499 means the bound was reached.
"""

_PERSISTENCE_MAX: Final[float] = 0.999
"""Upper bound on total variance persistence for a covariance-stationary fit.

Not read by anything at present: the admissibility checks of the
variance objectives compare with the literal ``0.999``.
"""

_ROW_SUM_ATOL: Final[float] = 1e-6
"""Absolute tolerance when checking that probabilities sum to one.

Applied to the rows of a transition matrix by
:func:`~cultivars_engine._core._validators._validate_transition` and
to an initial regime distribution by the Hamilton filter.
"""

_STABILITY_TOL: Final[float] = 1e-8
"""Default modulus tolerance for unit-root and explosive-root classification.

Not read by anything at present: the stability assessment declares
the same value, ``1e-8``, as the default of its own ``tol`` argument.
"""

_TINY: Final[float] = 1e-300
"""Floor guarding logarithms and ratios against underflow to zero.

The smallest probability the Hamilton filter takes a logarithm of
and the Kim smoother divides by. Several functions write the same
value as a literal.
"""

_DEFAULT_TRUNCATION: Final[int] = 1000
r"""Default truncation lag of an ARCH(:math:`\infty`) representation.

The fractionally integrated variance models write the conditional
variance as an infinite weighted sum of past squared shocks whose
weights decay hyperbolically, and keep this many terms.

See Also:
    * :func:`~cultivars_engine._core._recursions._arch_infinity_weights`
      -- the weights that are truncated.
"""

_DEFAULT_GRID: Final[int] = 300
"""Default number of candidate thresholds in a threshold grid search.

Read by the threshold autoregressions and by Hansen's threshold test.
The candidates are quantiles of the threshold variable between the
trimming bounds, so the count sets the resolution of the estimate
and the cost of the search.
"""

_DEFAULT_TRIM: Final[float] = 0.15
"""Default fraction trimmed from each tail of a threshold grid.

With 15% excluded at each end every candidate split leaves each
regime at least that share of the sample, the conventional choice in
the threshold literature.
"""

_DEFAULT_MAX_ITER: Final[int] = 500
"""Default cap on the iterations of an iterative estimator.

Read by the EM algorithm of the Markov-switching models and by the
optimizer of the neural mean engine.
"""

_DEFAULT_TOL: Final[float] = 1e-6
"""Default convergence tolerance of the EM algorithm.

The iterations stop when the log-likelihood rises by less than this
amount from one iteration to the next. It is an absolute increment,
not a relative one.
"""

_DEFAULT_STARTS: Final[int] = 10
"""Default number of random restarts for a multimodal likelihood.

A Markov-switching likelihood has local maxima. This many starts
are each run for a few iterations, and the best is continued to
convergence.
"""

_GPH_EXPONENT: Final[float] = 0.5
r"""Default bandwidth exponent of the log-periodogram estimator.

The number of frequencies is :math:`m = \lfloor n^{0.5} \rfloor`, the
rate Geweke and Porter-Hudak proposed; 31 at 1,000 observations.

See Also:
    * :func:`~cultivars_engine._core._validators._bandwidth` -- the
      rule that reads it.
"""

_WHITTLE_EXPONENT: Final[float] = 0.65
r"""Default bandwidth exponent of the local Whittle estimators.

:math:`m = \lfloor n^{0.65} \rfloor`, 89 at 1,000 observations: a
wider band than the log-periodogram default, which lowers the
variance and admits more bias from the short-run dynamics.
"""

_TREND_WIDTH: Final[dict[str, int]] = {"n": 0, "c": 1, "ct": 2}
"""Number of deterministic columns implied by each trend code.

Keyed by the values of :data:`~cultivars_engine.typing.Trend`.
"""

_PENALTY: Final[float] = 1e10
"""Criterion value returned for an inadmissible or numerically failed draw.

Large enough that no admissible parameter vector competes with it, finite so
that a gradient-based optimizer can still step away from it.
"""

_EXTRA: Final[dict[str, str]] = {"pandas": "pandas", "polars": "polars"}
"""Distribution to install for each optional frame backend, by module name.

Read by :func:`~cultivars_engine._core._loaders._require_optional`
to name the package in the ``ImportError`` it raises.
"""

_CAPACITY_WARNING: Final[float] = 0.1
"""Parameters per observation above which a neural summary flags capacity.

The summary of a neural mean function reports the ratio of learner
parameters to observations and calls it high above this value, one
parameter for every ten observations, where the in-sample fit is
optimistic.
"""

_DEFAULT_ALPHA: Final[float] = 0.05
"""Significance level assumed by a bare ``reject()`` call and by the repr.

Also the default level of the wavelet-variance band and of the
wavelet-coherence significance threshold.
"""

_RANK_TOL: Final[float] = 1e-10
"""Relative tolerance for the numerical rank of a matrix.

A singular value counts as zero when it does not exceed this
multiple of the largest singular value, or of one when the largest
is below one.

See Also:
    * :func:`~cultivars_engine._core._matrices._null_basis` -- the
      rank decision that reads it.
"""

_KSC_PROB: Final[npt.NDArray[np.float64]] = np.array(
    [0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750]
)
r"""Mixture weights of the seven-component log chi-squared approximation.

Kim, Shephard and Chib (1998) approximate the law of
:math:`\log \varepsilon_t^2`, for standard normal
:math:`\varepsilon_t`, by a mixture of seven normals, which turns the
stochastic-volatility model into a conditionally linear Gaussian
state space. The weights sum to one.

See Also:
    * :data:`_KSC_MEAN` and :data:`_KSC_VAR` -- the components.
    * :func:`~cultivars_engine._core._samplers._draw_mixture_indicators`
      -- which draws the component of each observation.

References:
    Kim, S., Shephard, N., & Chib, S. (1998). Stochastic volatility:
    Likelihood inference and comparison with ARCH models. *Review of
    Economic Studies*, 65(3), 361-393.
"""

_KSC_MEAN: Final[npt.NDArray[np.float64]] = (
    np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819]) - 1.2704
)
r"""Component means of the mixture, shifted by the log chi-squared mean.

The published means are for :math:`\log \varepsilon_t^2 + 1.2704`;
subtracting the constant here gives means for
:math:`\log \varepsilon_t^2` itself, so the mixture mean is
:data:`_LOG_CHI2_MEAN`.
"""

_KSC_VAR: Final[npt.NDArray[np.float64]] = np.array(
    [5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261]
)
"""Component variances of the mixture, in the order of :data:`_KSC_PROB`."""

_OFFSET: Final[float] = 1e-6
r"""Offset :math:`c` in the transform :math:`\log(e_t^2 + c)`.

Keeps the logarithm finite when a residual is exactly zero. The
offset is Kim, Shephard and Chib's device.
"""


_STUDENT_DF_GRID: Final[npt.NDArray[np.float64]] = np.concatenate(
    [np.arange(3.0, 30.0), np.array([30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 100.0])]
)
"""Grid of candidate degrees of freedom for the Student-t innovations.

The grid starts at three, not two: a Student-t with two degrees of freedom has
no variance, so a draw there makes the innovation covariance
``scale * df / (df - 2)`` infinite.
"""

_STUDENT_DF_START: Final[float] = 10.0
"""Where the chain for an estimated tail index starts.

A point of :data:`_STUDENT_DF_GRID` in its moderate range: tails heavy enough
that the first sweep's mixture weights differ from one, light enough that the
first covariance draw is not dominated by a handful of observations. The
prior-predictive path draws its starting value from the grid instead, since
there the start is itself a draw from the prior.
"""

_ADAPTIVE_PILOT_RIDGE: Final[float] = 0.01
"""Ridge added to the Gram matrix for the adaptive lasso's pilot estimate.

On the standardized scale the solver works in, so the regressors have unit
variance and the ridge is one percent of each diagonal entry: enough to make
the pilot computable when the design is wide, small enough that it barely
shrinks a well-determined coefficient.
"""

_ADAPTIVE_WEIGHT_FLOOR: Final[float] = 1e-3
"""Smallest pilot magnitude used in an adaptive-lasso weight.

The weight on a coefficient is the reciprocal of its pilot estimate; the floor
caps that weight at a thousand, so a pilot that lands on zero penalizes its
coefficient heavily but does not make the problem ill-posed.
"""

_FACTOR_SV_MIN_OBS: Final[int] = 50
"""Fewest observations a factor stochastic-volatility model is fitted to.

A heuristic, not an identification condition: each series and each factor
carries its own log-variance path, and below a few dozen dates those paths are
set by their priors.
"""

_NS_MIN_MATURITIES: Final[int] = 4
"""Fewest maturities a Nelson-Siegel state space is fitted to.

An identification condition: three factors plus measurement noise cannot be
separated on three points of the curve.
"""

_NS_MIN_DATES: Final[int] = 30
"""Fewest dates a Nelson-Siegel state space is fitted to.

A heuristic for the factor dynamics: a three-variable autoregression with an
intercept and a covariance has little to say on fewer.
"""

_GIG_TINY: Final[float] = 1e-12
"""Parameter floor below which a GIG boundary face is drawn as its limit.

When one of the two rate parameters of a generalized inverse Gaussian
law is below the floor, the law is a gamma or an inverse gamma to
working precision and is drawn as one.

See Also:
    * :func:`~cultivars_engine._core._samplers._draw_generalized_inverse_gaussian`
      -- the sampler.
"""

_GIG_MAX_ROUNDS: Final[int] = 500
"""Vectorized rejection rounds before a conditional is declared degenerate.

Each round redraws only the entries not yet accepted, so a
well-conditioned draw finishes in a few; reaching the cap means the
parameters are outside the range the sampler handles and an error is
raised.
"""

_LOG_CHI2_MEAN: Final[float] = -1.2704
r"""Mean of :math:`\log \varepsilon^2` for standard normal :math:`\varepsilon`.

:math:`\psi(1/2) + \log 2 = -1.2704`, with :math:`\psi` the digamma
function. The quasi-likelihood of the stochastic-volatility model
centers the transformed observations with it.
"""

_LOG_CHI2_VAR: Final[float] = float(np.pi**2 / 2.0)
r"""Variance of :math:`\log \varepsilon^2` for standard normal :math:`\varepsilon`.

:math:`\pi^2 / 2`, the measurement variance of the quasi-likelihood
state space.
"""

_TARGET_ACCEPTANCE: Final[float] = 0.234
"""Acceptance rate a random-walk Metropolis proposal is tuned toward.

The asymptotically optimal rate of Roberts, Gelman and Gilks (1997)
for a random-walk proposal on a target of many dimensions, 0.234. The
adaptation raises the proposal scale when the running rate is above
it and lowers it when below.
"""

_ADAPT_FLOOR: Final[float] = 1e-8
"""Diagonal jitter added to the adapted proposal covariance.

Keeps the covariance positive definite when the draws so far span
fewer directions than the parameter has.
"""

_NU_PRIOR_RATE: Final[float] = 0.1
r"""Rate of the exponential prior on the Student-t degrees of freedom.

The prior is a shifted exponential, :math:`\nu - 2 \sim
\operatorname{Exp}(0.1)`, with mean 12: support where the variance
exists and most of its mass on moderately heavy tails.
"""

_LEVERAGE_START_GRID: Final[tuple[float, ...]] = (-0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8)
"""Leverage correlations profiled to choose the start of the particle fit.

The quasi-likelihood warm start of the stochastic-volatility model
carries no information on the correlation, and zero is left out on
purpose: a Nelder-Mead simplex built at a zero coordinate perturbs it
by ``2.5e-4``, which pins the search at no leverage whatever the data
say.
"""

_MIN_CHAIN_DRAWS: Final[int] = 8
"""Fewest kept draws per chain a convergence diagnostic will accept.

Split-R-hat halves each chain and the Geyer sequence needs a few lags on each
half, so anything shorter has no autocorrelation structure to estimate from
and the statistic would be a number wearing the name of a diagnostic.
"""

_RHAT_TOL: Final[float] = 1.01
"""Rank-normalized split-R-hat above which a parameter is flagged.

Vehtari et al. (2021) tightened the classical 1.1 to 1.01 after showing that
chains with R-hat between the two can still disagree materially in their
tails.
"""

_MIN_ESS_PER_CHAIN: Final[float] = 100.0
"""Bulk and tail effective draws per chain below which a parameter is flagged.

The same paper's floor: enough draws that the Monte Carlo standard error of a
posterior quantile is small relative to its posterior spread.
"""

_MHM_TAU: Final[float] = 0.9
"""Probability mass of the Gaussian envelope the harmonic mean retains.

Geweke's modification truncates the envelope to its central region of
this mass, which keeps the ratio of envelope to kernel bounded in the
tails of the posterior.

See Also:
    * :func:`~cultivars_engine._core._estimators._modified_harmonic_mean`
      -- the estimator.
"""

_BRIDGE_TOL: Final[float] = 1e-10
"""Relative change in the log evidence at which the bridge recursion stops.

See Also:
    * :func:`~cultivars_engine._core._estimators._bridge_sampling` --
      the recursion.
"""

_BRIDGE_MAX_ITER: Final[int] = 1000
"""Iterations of the bridge recursion before it is declared not to converge."""

_DISCREPANCY_STATISTICS: Final[tuple[str, ...]] = ("mean", "sd", "acf1", "kurtosis", "arch1")
"""Per-variable discrepancy statistics a predictive check computes by default.

Location, scale, first-order persistence, tail weight, and first-order
persistence of the squares: the five features a stationary time-series model
is most often asked to reproduce, and the ones whose failure names the
misspecification (a Gaussian innovation cannot match ``kurtosis``; a constant
covariance cannot match ``arch1``).
"""

_MIN_REPLICATIONS: Final[int] = 20
"""Fewest replicated data sets a predictive p-value is reported from.

Below this a tail probability has a resolution coarser than 0.05, and the
verdict would be a rounding artefact.
"""

_EXTREME_PVALUE: Final[float] = 0.05
"""Predictive p-value beyond which a statistic is flagged, in either tail.

A statistic is flagged when its p-value is below this value or above
one minus it. A posterior predictive p-value is not uniform under the
true model -- it is conservative, concentrated near one half (Meng,
1994) -- so a flag at this level understates the evidence against the
model rather than overstating it.
"""

_KSC_MU_PRIOR: Final[tuple[float, float]] = (0.0, 10.0)
"""Gaussian ``(mean, variance)`` prior on the mean of the log variance.

The diffuse prior of Kim, Shephard and Chib (1998).
"""

_KSC_PHI_PRIOR: Final[tuple[float, float]] = (20.0, 1.5)
"""Kim, Shephard and Chib's ``(a, b)`` of the Beta prior on ``(phi + 1) / 2``.

Prior mean ``2a / (a + b) - 1 = 0.86``: persistent volatility, with mass kept
off the unit root so the stationary log variance is well defined.
"""

_KSC_SIGMA2_PRIOR: Final[tuple[float, float]] = (2.5, 0.025)
"""Inverse-gamma ``(shape, rate)`` prior on the log-variance step variance.

The prior of Kim, Shephard and Chib (1998) on ``sigma2``. Its mean is
``rate / (shape - 1) = 0.0167``, a volatility path that moves slowly
relative to the returns it scales.
"""

_UCSV_VOL_OF_VOL_PRIOR: Final[tuple[float, float]] = (3.0, 0.04)
"""Inverse-gamma ``(shape, rate)`` prior on a log-variance step variance.

The prior on each random-walk log-variance innovation variance of the
unobserved-components model with stochastic volatility. Its mean is
``rate / (shape - 1) = 0.02``. That is half of the value the model
holds when the volatility of volatility is stated and not estimated:
the default ``gamma = 0.2`` of Stock and Watson (2007) gives
``gamma**2 = 0.04``.
"""

_MIN_COMPARISON_ORIGINS: Final[int] = 8
"""Fewest evaluation origins a forecast comparison test accepts.

Below this the long-run variance of a loss differential is estimated from
too few observations for either the Diebold-Mariano or the Clark-West
statistic to have usable size.
"""

_MCS_BOOTSTRAP: Final[int] = 1000
"""Stationary-bootstrap replications behind the model confidence set.

The p-values of the set move in steps of one over this count.
"""

_MCS_ALPHA: Final[float] = 0.1
"""Confidence level complement of the model confidence set.

Hansen, Lunde and Nason (2011) report the 90% set: at 10% the set is
informative on the short evaluation windows macroeconomic forecasting has,
where a 95% set routinely retains every model.
"""

_CRITICAL_LEVELS: Final[tuple[str, str, str]] = ("1%", "5%", "10%")
"""Labels of the three levels every critical-value record carries, in order.

The keys of every dictionary of critical values the package returns,
tabulated or simulated.
"""

_CRITICAL_ALPHAS: Final[tuple[float, float, float]] = (0.01, 0.05, 0.10)
"""The sizes behind :data:`_CRITICAL_LEVELS`, in the same order."""

_SIMULATION_BURN: Final[int] = 100
"""Periods a fresh simulated sample discards before the kept part begins.

Enough for a stationary autoregression of moderate persistence to forget a
zero start; a near-unit-root or long-memory law needs more, and every
``simulate`` takes ``burn`` explicitly.
"""

_HANSEN_REPLICATIONS: Final[int] = 1000
"""Fixed-regressor simulations behind Hansen's sup-F p-value.

See Also:
    * :func:`~cultivars_engine._core._estimators._hansen_threshold` --
      the test.
"""

_BDS_RADIUS: Final[float] = 1.5
"""Default BDS radius, in standard deviations of the series.

Inside the range of one half to two standard deviations in common
use. At this radius the test is close to its nominal size on 500
observations and rejects too often on 200; see
:func:`~cultivars_engine._core._estimators._bds`.
"""


_LW_BOUNDS: Final[tuple[float, float]] = (-0.5, 1.0)
"""Search interval of the local Whittle estimator for :math:`d`.

The estimator is consistent for :math:`d` in :math:`(-1/2, 1)`; an
estimate at the upper end means the series is at least as persistent
as a unit root and the exact estimator should be used.
"""

_ELW_BOUNDS: Final[tuple[float, float]] = (-0.5, 2.0)
"""Search interval of the exact local Whittle estimator for :math:`d`.

Wide enough for a series integrated of order one and a half, since
the exact estimator is consistent in the nonstationary region.
"""

_METHOD_LABELS: Final[dict[str, str]] = {
    "gph": "GPH",
    "local_whittle": "Local Whittle",
    "exact_local_whittle": "Exact Local Whittle",
}
"""Display names of the long-memory estimators, by method code."""

_MIN_LONG_MEMORY_OBS: Final[int] = 64
"""Fewest observations a semiparametric long-memory estimate accepts.

At 64 observations the default log-periodogram bandwidth is eight
frequencies; below that the estimate is a regression on a handful of
points.
"""

_HEGY_REPLICATIONS: Final[int] = 2000
"""Seasonal random walks simulated behind the HEGY p-values.

See Also:
    * :func:`~cultivars_engine._core._estimators._hegy_null_draws` --
      the simulation.
"""

_MIN_SEASONAL_CYCLES: Final[int] = 6
"""Fewest full seasonal cycles a seasonal unit-root test accepts.

See Also:
    * :func:`~cultivars_engine._core._validators._validate_seasonal`
      -- the check that reads it.
"""

_METHOD_TITLES: Final[dict[str, str]] = {
    "hodrick-prescott": "Hodrick-Prescott",
    "butterworth": "Butterworth",
    "hamilton": "Hamilton",
    "beveridge-nelson": "Beveridge-Nelson",
}
"""Display names of the trend-cycle decompositions, by method code."""

_MIN_SPECTRUM_OBS: Final[int] = 32
"""Fewest observations a spectral or wavelet estimate accepts."""

_SPECTRAL_METHOD_TITLES: Final[dict[str, str]] = {
    "daniell": "Smoothed Periodogram",
    "multitaper": "Multitaper",
    "welch": "Welch",
}
"""Display names of the nonparametric spectral estimators, by method code."""

_MORLET_OMEGA0: Final[float] = 6.0
r"""Default centre frequency :math:`\omega_0` of the Morlet wavelet.

At six the wavelet satisfies the admissibility condition to working
precision and its Fourier period is 1.03 times the scale, so scale
can be read as period.

See Also:
    * :func:`~cultivars_engine._core._wavelets._morlet_transform` --
      the transform.
"""

_SCALES_PER_OCTAVE: Final[int] = 8
"""Default number of scales per octave on the wavelet scale grid.

Eight voices per octave: adjacent scales differ by a factor of
:math:`2^{1/8}`.
"""

_COHERENCE_SURROGATES: Final[int] = 300
"""AR(1) surrogate pairs behind a wavelet-coherence significance level.

The level at each scale is a quantile of the coherence between
independent AR(1) series with the lag-one autocorrelations and
variances of the data.

See Also:
    * :func:`~cultivars_engine._core._wavelets._coherence_surrogates`
      -- the simulation.
"""

_SQRT2: Final[float] = float(np.sqrt(2.0))
"""The square root of two.

The sum of the coefficients of an orthonormal scaling filter.
"""

_SCALING_FILTERS: Final[dict[str, tuple[float, ...]]] = {
    "haar": (1.0 / _SQRT2, 1.0 / _SQRT2),
    "d4": (
        0.4829629131445341,
        0.8365163037378079,
        0.2241438680420134,
        -0.1294095225512604,
    ),
    "la8": (
        -0.07576571478934,
        -0.02963552764600,
        0.49761866763246,
        0.80373875180538,
        0.29785779560554,
        -0.09921954357694,
        -0.01260396726226,
        0.03222310060407,
    ),
}
r"""Orthonormal wavelet scaling filters :math:`g`, by name.

The Haar filter, the Daubechies filter of width four, and the least
asymmetric filter of width eight, with the coefficients of Percival
and Walden (2000). Each has unit energy, sums to :math:`\sqrt{2}`,
and is orthogonal to its own even shifts.

See Also:
    * :func:`~cultivars_engine._core._wavelets._modwt_filters` --
      which derives the wavelet filter from a scaling filter.

References:
    Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for
    Time Series Analysis*. Cambridge University Press.
"""
