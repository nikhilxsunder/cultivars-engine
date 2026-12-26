# filepath: /src/cultivars_engine/_core/_estimators.py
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
r"""Estimators, test statistics and simulated null laws behind the diagnostics.

The numerical layer under the public tests and estimators of
``cultivars``: each function takes arrays that have already been
validated and returns numbers, arrays or tuples of them. A test is
split into its statistic and its reference law, and where the law is
not standard it is drawn here,

.. math::

   \hat p = \frac{1}{R} \sum_{r=1}^{R} 1\{\xi_r^{*} \ge \xi\},

with :math:`\xi` the statistic and :math:`\xi_r^{*}` draws of the
limit functional or of the statistic itself on data generated under
the null.

Two commitments shape the module. First, nothing here holds a result
or knows about a public class: the functions return plain tuples, and
the records, tables and wording live with the public callers and in
:mod:`cultivars_engine._internals`. Arguments are checked only where
the numerics need it; the checks on user input are those of
:mod:`cultivars_engine._core._validators`, run by the caller first,
and each docstring says in a ``Note`` what is left unchecked. Second,
a null law that depends on the specification is simulated at that
specification and not interpolated from a table: the cointegration
rank functionals, the break-test functionals, the seasonal unit-root
statistics at the sample size in hand, the CUSUM-of-squares path and
Hansen's threshold statistic. Tables are used where a response
surface or a short table is the published reference, for the
Dickey-Fuller and KPSS laws, and they are held in
:mod:`cultivars_engine._core._mappings`.

Layout. The functions are grouped by the public module they serve, in
this order. Regression and likelihood kernels: :func:`_ols`,
:func:`_concentrated_gaussian`, :func:`_gaussian_negloglik`,
:func:`_periodogram`, :func:`_local_whittle_d`,
:func:`_ewma_mean_square`, :func:`_ergodic_distribution`,
:func:`_minnesota_scales`, :func:`_cumulant_slices`,
:func:`_principal_components` and :func:`_variance_ratio_test`, with
the cointegration null of :func:`_null_functional` and
:func:`_simulate_cointegration_null`. Marginal likelihoods and chain
diagnostics: :func:`_gaussian_envelope`,
:func:`_modified_harmonic_mean`, :func:`_bridge_sampling`,
:func:`_chib_independent_normal_wishart`, the convergence measures
from :func:`_autocovariance` to :func:`_log_mean_mcse`,
:func:`_stacking_weights`, and the posterior predictive checks of
:func:`_discrepancy_statistics` and :func:`_predictive_pvalues`, whose
statistics are registered in :data:`_DISCREPANCIES`. Forecast
evaluation: :func:`_berkowitz_likelihood_ratio`,
:func:`_bartlett_long_run_variance`, :func:`_clark_west`,
:func:`_stationary_bootstrap_indices`, :func:`_model_confidence_set`,
:func:`_mincer_zarnowitz`, :func:`_forecast_encompassing` and
:func:`_giacomini_white`. Unit roots: the bandwidth rules and
:func:`_long_run_variance`, the Dickey-Fuller regression with its lag
selection and MacKinnon's surfaces, :func:`_kpss_statistic`,
:func:`_phillips_perron`, :func:`_ng_perron_statistics` and
:func:`_zivot_andrews`. Structural breaks: :func:`_segment_ssr`,
:func:`_bai_perron_partition`, :func:`_bridge_functionals`,
:func:`_simulated_critical_values`, :func:`_recursive_residuals` and
:func:`_cusum_squares_quantiles`. Nonlinearity:
:func:`_nested_f_test`, :func:`_autoregressive_design`,
:func:`_terasvirta_lm`, :func:`_tsay_arranged`, :func:`_reset_test`,
:func:`_bds` and :func:`_hansen_threshold`. Long memory: :func:`_gph`
and :func:`_exact_local_whittle`. Seasonal unit roots: the HEGY
functions from :func:`_hegy_regressors` to :func:`_hegy_null_draws`,
then :func:`_von_mises_draws` and :func:`_canova_hansen`. Trend and
cycle: :func:`_hamilton_regression`, :func:`_beveridge_nelson` and the
turning-point rules :func:`_candidate_turns`, :func:`_alternate_turns`
and :func:`_enforce_durations`. The module imports from its siblings
in ``_core`` and from :mod:`cultivars_engine.exceptions` only.

References:
    Hamilton, J. D. (1994). *Time Series Analysis*. Princeton
    University Press.

    Hayashi, F. (2000). *Econometrics*. Princeton University Press.

Example:
    A statistic and its two kinds of reference law: a Dickey-Fuller
    statistic read against MacKinnon's surface, and a break-test
    supremum read against simulated draws.

    >>> import numpy as np
    >>> from cultivars_engine._core._estimators import (
    ...     _bridge_functionals,
    ...     _dickey_fuller_regression,
    ...     _mackinnon_pvalue,
    ...     _simulated_critical_values,
    ... )
    >>> rng = np.random.default_rng(0)
    >>> noise = rng.standard_normal(300)
    >>> tau = _dickey_fuller_regression(noise, 0, "c")[0]
    >>> bool(_mackinnon_pvalue(tau, "c") < 0.01)
    True
    >>> sup, _, _ = _bridge_functionals(1, 0.15, n_draws=500, grid=200, rng=rng)
    >>> pvalue, critical = _simulated_critical_values(sup, 30.0)
    >>> pvalue, list(critical)
    (0.0, ['1%', '5%', '10%'])
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import chi2, invwishart, norm
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._converters import _as_chains
from ._defaults import (
    _BRIDGE_MAX_ITER,
    _BRIDGE_TOL,
    _CRITICAL_LEVELS,
    _LOG_2PI,
    _MHM_TAU,
    _MIN_CHAIN_DRAWS,
    _PENALTY,
)
from ._mappings import (
    _GLS_DETREND_C,
    _KPSS_CRITICAL,
    _MACKINNON_CRITICAL_2010,
    _MACKINNON_TAU_LARGE,
    _MACKINNON_TAU_MAX,
    _MACKINNON_TAU_MIN,
    _MACKINNON_TAU_SMALL,
    _MACKINNON_TAU_STAR,
)
from ._matrices import _deterministic_columns, _lag_matrix
from ._spectra import _seasonal_frequencies
from ._transforms import _fractional_difference_weights, _rank_normalize, _split_chains
from ._types import CointegrationTrend, FTest
from ._validators import _bandwidth, _validate_choice, _validate_posterior_draws

__all__ = [
    "_DISCREPANCIES",
    "_DISCREPANCY_NAMES",
    "_alternate_turns",
    "_andrews_bandwidth",
    "_autocovariance",
    "_autoregressive_design",
    "_bai_perron_partition",
    "_bartlett_long_run_variance",
    "_bds",
    "_berkowitz_likelihood_ratio",
    "_beveridge_nelson",
    "_bridge_functionals",
    "_bridge_sampling",
    "_candidate_turns",
    "_canova_hansen",
    "_chib_independent_normal_wishart",
    "_clark_west",
    "_concentrated_gaussian",
    "_cumulant_slices",
    "_cusum_squares_quantiles",
    "_dickey_fuller_design",
    "_dickey_fuller_regression",
    "_discrepancy_statistics",
    "_effective_sample_size",
    "_enforce_durations",
    "_ergodic_distribution",
    "_ess_bulk",
    "_ess_mean",
    "_ess_tail",
    "_ewma_mean_square",
    "_exact_local_whittle",
    "_excess_kurtosis",
    "_forecast_encompassing",
    "_gaussian_envelope",
    "_gaussian_negloglik",
    "_geweke",
    "_giacomini_white",
    "_gph",
    "_hamilton_regression",
    "_hansen_threshold",
    "_hegy_design",
    "_hegy_null_draws",
    "_hegy_regressors",
    "_hegy_statistics",
    "_kpss_pvalue",
    "_kpss_statistic",
    "_lag_one_autocorrelation",
    "_local_whittle_d",
    "_log_mean_mcse",
    "_long_run_variance",
    "_mackinnon_critical_values",
    "_mackinnon_pvalue",
    "_mcse_mean",
    "_mincer_zarnowitz",
    "_minnesota_scales",
    "_model_confidence_set",
    "_modified_harmonic_mean",
    "_nested_f_test",
    "_newey_west_bandwidth",
    "_ng_perron_statistics",
    "_null_functional",
    "_ols",
    "_periodogram",
    "_phillips_perron",
    "_potential_scale_reduction",
    "_predictive_pvalues",
    "_principal_components",
    "_recursive_residuals",
    "_reset_test",
    "_resolve_dickey_fuller_lags",
    "_rhat",
    "_schwert_max_lags",
    "_seasonal_deterministics",
    "_seasonal_trig_columns",
    "_segment_ssr",
    "_select_dickey_fuller_lags",
    "_select_hegy_lags",
    "_simulate_cointegration_null",
    "_simulated_critical_values",
    "_skewness",
    "_stacking_weights",
    "_standardized",
    "_stationary_bootstrap_indices",
    "_terasvirta_lm",
    "_tsay_arranged",
    "_variance_ratio_test",
    "_von_mises_draws",
    "_zivot_andrews",
]


def _ols(
    design: npt.NDArray[np.float64], target: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], float]:
    r"""Least-squares fit returning coefficients and the residual sum of squares.

    .. math::

       \hat\beta = \arg\min_\beta \lVert y - X\beta \rVert^2,
       \qquad
       \mathrm{SSR} = \lVert y - X\hat\beta \rVert^2 .

    The regression behind most of the tests in this module, which need the
    coefficients, the residual sum of squares, or both, and compute their
    own standard errors where they need any. Uses ``lstsq`` rather than
    the normal equations so a rank-deficient design yields the
    minimum-norm solution instead of raising.

    Args:
        design: Regressor matrix :math:`X` of shape ``(n, k)``.
        target: Response vector :math:`y` of shape ``(n,)``.

    Returns:
        A tuple ``(beta, ssr)``: the ``(k,)`` coefficients and the
        residual sum of squares as a float.

    Raises:
        DimensionError: If the design is not two-dimensional or its rows
            do not match the target.

    Note:
        With a rank-deficient design the coefficients are not unique and
        the ones returned are the shortest; the residual sum of squares is
        still the minimum. Nothing signals the deficiency, so a caller
        that reads individual coefficients has to check the rank itself.
        A two-dimensional target is not supported and fails inside NumPy.

    See Also:
        * :func:`_concentrated_gaussian` -- the likelihood at the
          residual sum of squares.
        * :func:`~cultivars_engine._core._validators._validate_regression`
          -- which checks a design for full rank before it gets here.
        * :func:`_reset_test`, :func:`_terasvirta_lm` and
          :func:`_hegy_statistics` -- three of the tests built on it.

    Example:
        A regression on a constant returns the mean, and a duplicated
        column splits the coefficient without changing the fit:

        >>> import numpy as np
        >>> beta, ssr = _ols(np.ones((5, 1)), np.arange(5.0))
        >>> round(float(beta[0]), 10), round(ssr, 10)
        (2.0, 10.0)
        >>> beta, ssr = _ols(np.ones((5, 2)), np.arange(5.0))
        >>> beta.round(10).tolist(), round(ssr, 10)
        ([1.0, 1.0], 10.0)
        >>> _ols(np.ones((5, 2)), np.arange(4.0))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: design (5, 2) is not conformable with ...
    """
    if design.ndim != 2 or design.shape[0] != target.shape[0]:
        raise DimensionError(
            f"design {design.shape} is not conformable with target {target.shape}."
        )
    beta, _residuals, _rank, _sv = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    return np.asarray(beta, dtype=np.float64), float(resid @ resid)


def _concentrated_gaussian(ssr: float, nobs: int) -> tuple[float, float]:
    r"""Concentrated Gaussian variance and log-likelihood from an SSR.

    With Gaussian errors the likelihood of a regression is maximized over
    the variance in closed form, at
    :math:`\hat\sigma^2 = \mathrm{SSR}/n`, and what is left is a function
    of the residual sum of squares alone:

    .. math::

       \ell = -\frac{n}{2} \bigl(\log 2\pi + \log \hat\sigma^2 + 1\bigr) .

    A model fitted by least squares can therefore report a log-likelihood,
    and with it information criteria, without a separate optimization.

    Args:
        ssr: Residual sum of squares, positive.
        nobs: Number of observations :math:`n` the sum runs over.

    Returns:
        ``(sigma2, llf)``: the maximum-likelihood variance, with divisor
        :math:`n` and no degrees-of-freedom correction, and the
        log-likelihood at it.

    Note:
        A residual sum of squares of zero, a perfect fit, gives a variance
        of zero and a log-likelihood of ``inf`` with a NumPy warning.

    See Also:
        * :func:`_ols` -- which supplies the sum of squares.
        * :func:`_gaussian_negloglik` -- the likelihood when the variance
          changes over time.
        * :class:`~cultivars_engine._internals._models._NeuralAutoRegressionModel`
          -- which reports its likelihood through it.

    Example:
        >>> import numpy as np
        >>> sigma2, llf = _concentrated_gaussian(2.0, 10)
        >>> sigma2, round(float(llf), 6)
        (0.2, -6.142196)
        >>> bool(np.isclose(llf, -5.0 * (np.log(2.0 * np.pi) + np.log(0.2) + 1.0)))
        True
    """
    sigma2 = ssr / nobs
    return sigma2, -0.5 * nobs * (_LOG_2PI + np.log(sigma2) + 1.0)


def _periodogram(
    y: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Positive Fourier frequencies and the periodogram, with the DC term dropped.

    .. math::

       I(\lambda_j) = \frac{1}{n} \Bigl| \sum_{t=1}^{n}
       (y_t - \bar y)\, e^{-i \lambda_j t} \Bigr|^2,
       \qquad \lambda_j = \frac{2\pi j}{n}, \quad
       j = 1, \dots, \lfloor n/2 \rfloor .

    The series is mean-centered first, which makes the zero frequency
    uninformative; it is discarded so that log-periodogram regressions are
    not anchored by a structurally zero ordinate.

    Args:
        y: The series, shape ``(n,)``.

    Returns:
        A tuple ``(freqs, ordinates)``, each of length ``floor(n / 2)``,
        in increasing frequency. For an even ``n`` the last frequency is
        :math:`\pi`.

    Raises:
        SpecificationError: If the series has fewer than two observations.

    Note:
        The normalization is :math:`1/n`, without the :math:`1/(2\pi)` of
        a spectral density, so for white noise the ordinates average to
        the variance and not to :math:`\sigma^2/(2\pi)`. The long-memory
        estimators that read it use only ratios and logs of ordinates,
        for which the constant does not matter;
        :func:`~cultivars_engine._core._spectra._cross_periodogram` is the
        estimate in the density normalization. No taper is applied.

    See Also:
        * :func:`_local_whittle_d` and :func:`_gph` -- the estimators that
          read the lowest ordinates.
        * :func:`~cultivars_engine._core._spectra._cross_periodogram` --
          the multivariate periodogram with the :math:`1/(2\pi)` factor.
        * :class:`~cultivars_engine._internals._objectives._WhittleVolatilityObjective`
          -- which fits a spectrum to it.

    Example:
        Sixty-four observations give thirty-two frequencies ending at
        :math:`\pi`, and the ordinates add up to the sample variance:

        >>> import numpy as np
        >>> y = np.random.default_rng(0).standard_normal(64)
        >>> freqs, ordinates = _periodogram(y)
        >>> freqs.shape, bool(np.isclose(freqs[0], 2.0 * np.pi / 64))
        ((32,), True)
        >>> bool(np.isclose(freqs[-1], np.pi))
        True
        >>> bool(np.isclose((2.0 * ordinates[:-1].sum() + ordinates[-1]) / 64, y.var()))
        True
        >>> _periodogram(np.ones(1))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: periodogram requires at least 2 ...
    """
    n = y.shape[0]
    if n < 2:
        raise SpecificationError(f"periodogram requires at least 2 observations; got {n}.")
    transform = np.fft.rfft(y - y.mean())
    ordinates = (np.abs(transform) ** 2) / n
    freqs = 2.0 * np.pi * np.arange(transform.shape[0]) / n
    return freqs[1:], ordinates[1:]


def _local_whittle_d(
    y: npt.NDArray[np.float64],
    m: int | None = None,
    exponent: float = 0.65,
    *,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, int]:
    r"""Local Whittle estimate of the fractional differencing parameter.

    Near frequency zero the spectral density of a long-memory process is
    :math:`f(\lambda) \approx G \lambda^{-2d}`, whatever its short-run
    dynamics. The local Whittle estimator fits that power law to the
    lowest :math:`m` periodogram ordinates by a Gaussian likelihood in the
    frequency domain; concentrating out :math:`G` leaves

    .. math::

       \hat d = \arg\min_d\;
       \log\Bigl(\frac{1}{m} \sum_{j=1}^{m} \lambda_j^{2d}\, I(\lambda_j)
       \Bigr) - \frac{2d}{m} \sum_{j=1}^{m} \log \lambda_j ,

    minimized over a bounded interval. It is consistent without a model
    for the short-run dynamics and asymptotically normal with variance
    :math:`1/(4m)`.

    Args:
        y: The series.
        m: Explicit bandwidth, or ``None`` for the default rule.
        exponent: Exponent in the default bandwidth rule
            :math:`m = \lfloor n^{\alpha} \rfloor`.
        bounds: Search interval; ``None`` confines it to the stationary
            range ``(-_D_MAX, _D_MAX)`` an ARFIMA start value needs.

    Returns:
        A tuple ``(d_hat, m_eff)``: the estimate and the bandwidth used,
        which is the requested one capped at the number of positive
        Fourier frequencies.

    Raises:
        SpecificationError: If the series has fewer than two
            observations, or the bandwidth or its exponent is not
            admissible.

    Note:
        The search is bounded, and an estimate at a bound is returned like
        any other: a random walk comes back as ``0.499`` under the default
        interval, and so does a constant series, for which the objective
        is flat. A caller that tests for a unit root has to widen the
        bounds or difference first. The estimator assumes
        :math:`|d| < 1/2` for its asymptotics; :func:`_exact_local_whittle`
        is the version that remains valid beyond.

    See Also:
        * :func:`_periodogram` -- the ordinates.
        * :func:`~cultivars_engine._core._validators._bandwidth` -- the
          bandwidth rule.
        * :func:`_gph` and :func:`_exact_local_whittle` -- the other two
          semiparametric estimators.
        * :func:`~cultivars.diagnostics.long_memory.local_whittle` -- the
          public function.

    References:
        Künsch, H. R. (1987). Statistical aspects of self-similar processes.
        In *Proceedings of the First World Congress of the Bernoulli
        Society* (Vol. 1, pp. 67-74). VNU Science Press.

        Robinson, P. M. (1995). Gaussian semiparametric estimation of long
        range dependence. *Annals of Statistics*, 23(5), 1630-1661.

    Example:
        White noise fractionally integrated to :math:`d = 0.3`, and a
        random walk that stops at the upper bound:

        >>> import numpy as np
        >>> from cultivars_engine._core._transforms import _fractional_difference
        >>> rng = np.random.default_rng(0)
        >>> y = _fractional_difference(rng.standard_normal(4000), -0.3)
        >>> d_hat, m = _local_whittle_d(y)
        >>> m, bool(abs(d_hat - 0.3) < 2.0 / np.sqrt(4 * m))
        (219, True)
        >>> walk = np.cumsum(rng.standard_normal(2000))
        >>> round(_local_whittle_d(walk)[0], 2)
        0.5
        >>> bool(abs(_local_whittle_d(walk, bounds=(-1.0, 2.0))[0] - 1.0) < 0.15)
        True
    """
    from scipy.optimize import minimize_scalar

    from ._defaults import _D_MAX

    low, high = (-_D_MAX, _D_MAX) if bounds is None else bounds
    freqs, ordinates = _periodogram(y)
    m_eff = min(_bandwidth(y.shape[0], m, exponent), freqs.shape[0])
    lam = freqs[:m_eff]
    power = ordinates[:m_eff]
    log_lam_mean = float(np.log(lam).mean())

    def objective(d: float) -> float:
        """Concentrated local Whittle objective at ``d``; a large constant where it is undefined."""
        g = float(np.mean(lam ** (2.0 * d) * power))
        if not np.isfinite(g) or g <= 0.0:
            return 1e10
        return float(np.log(g) - 2.0 * d * log_lam_mean)

    result = minimize_scalar(objective, bounds=(low, high), method="bounded")
    return float(result.x), m_eff


def _ewma_mean_square(
    x: npt.NDArray[np.float64], *, decay: float = 0.94, window: int = 75
) -> float:
    r"""Exponentially weighted pre-sample variance estimate.

    A conditional-variance recursion needs a value for the variance before
    the first observation. The backcast is a weighted mean of the first
    squared residuals,

    .. math::

       \hat\sigma^2_0 = \sum_{t=0}^{\tau - 1} w_t\, x_t^2,
       \qquad
       w_t = \frac{\lambda^t}{\sum_{s=0}^{\tau-1} \lambda^s},
       \qquad \tau = \min(\text{window}, n),

    with the largest weight on the first observation, the one closest to
    the pre-sample period, and geometrically less on those after it. It
    tracks the level of variance at the start of the sample, where the
    unconditional variance of the whole sample would be wrong whenever
    volatility has drifted.

    Args:
        x: Mean residuals.
        decay: Exponential decay factor :math:`\lambda`; 0.94 is the
            RiskMetrics value for daily data.
        window: Number of observations to include in the weighted mean.

    Returns:
        The weighted mean squared residual over the first ``window``
        observations of ``x``.

    Note:
        The weights fall in time, the reverse of a filter that forecasts
        forward from the end of a sample. An empty series returns zero,
        which is not a usable variance. The arguments are not checked.

    See Also:
        * :func:`~cultivars_engine._core._recursions._linear_variance_recursion`
          -- which starts from the backcast.
        * :class:`~cultivars_engine._internals._models._ShortMemoryVarianceModel`
          and
          :class:`~cultivars_engine._internals._models._FractionalVarianceModel`
          -- which compute it.

    Example:
        A constant residual of two has a mean square of four at any decay,
        and a single large first observation dominates:

        >>> import numpy as np
        >>> _ewma_mean_square(np.full(100, 2.0))
        4.0
        >>> weights = 0.94 ** np.arange(75)
        >>> first = _ewma_mean_square(np.r_[10.0, np.zeros(99)])
        >>> bool(np.isclose(first, 100.0 * weights[0] / weights.sum()))
        True
    """
    tau = min(window, x.shape[0])
    w = decay ** np.arange(tau)
    w /= w.sum()
    return float(np.sum(w * x[:tau] ** 2))


def _ergodic_distribution(
    transition: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Stationary distribution of a row-stochastic Markov transition matrix.

    .. math::

       \pi^\top P = \pi^\top, \qquad \sum_k \pi_k = 1 .

    The long-run share of time the chain spends in each regime, and the
    distribution a regime-switching likelihood starts from when the first
    regime is not known. Solves the two conditions together as a
    constrained least-squares problem, which stays well behaved when the
    chain is near-reducible and an eigenvector approach would return a
    near-degenerate solution.

    Args:
        transition: A ``(K, K)`` row-stochastic matrix.

    Returns:
        The ergodic probabilities, shape ``(K,)``, non-negative and
        summing to one.

    Raises:
        NumericalError: If no valid distribution can be recovered.

    Note:
        The matrix is taken as validated. When the chain is reducible the
        stationary distribution is not unique and the minimum-norm
        solution is returned: for the identity that is the uniform
        distribution, which is one of infinitely many. For a periodic
        chain the result is its stationary distribution, although the
        chain does not converge to it. Small negative entries from
        rounding are clipped to zero before normalizing. A matrix with
        ``nan`` raises NumPy's ``LinAlgError``.

    See Also:
        * :func:`~cultivars_engine._core._validators._validate_transition`
          -- the check on the matrix.
        * :func:`~cultivars_engine._internals._filters._hamilton_filter`
          -- which starts from the distribution.
        * :class:`~cultivars_engine._internals._models._MarkovSwitchingModel`
          -- which reports it.

    References:
        Hamilton, J. D. (1989). A new approach to the economic analysis of
        nonstationary time series and the business cycle. *Econometrica*,
        57(2), 357-384.

    Example:
        A regime that is left with probability 0.1 and re-entered with
        probability 0.2 holds two thirds of the time:

        >>> import numpy as np
        >>> P = np.array([[0.9, 0.1], [0.2, 0.8]])
        >>> pi = _ergodic_distribution(P)
        >>> np.round(pi, 4)
        array([0.6667, 0.3333])
        >>> bool(np.allclose(pi @ P, pi))
        True
        >>> _ergodic_distribution(np.eye(2)).round(4).tolist()
        [0.5, 0.5]
    """
    k = transition.shape[0]
    augmented = np.vstack([transition.T - np.eye(k), np.ones((1, k))])
    rhs = np.zeros(k + 1)
    rhs[-1] = 1.0
    solution, _res, _rank, _sv = np.linalg.lstsq(augmented, rhs, rcond=None)
    pi = np.clip(np.asarray(solution, dtype=np.float64), 0.0, None)
    total = pi.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise NumericalError("transition matrix admits no valid ergodic distribution.")
    return np.asarray(pi / total, dtype=np.float64)


def _gaussian_negloglik(resid: npt.NDArray[np.float64], sigma2: npt.NDArray[np.float64]) -> float:
    r"""Negative Gaussian log-likelihood given a conditional-variance path.

    .. math::

       -\ell = \frac12 \sum_{t=1}^{T} \Bigl( \log 2\pi + \log \sigma_t^2
       + \frac{\varepsilon_t^2}{\sigma_t^2} \Bigr),

    the objective a GARCH-type model minimizes. Under Gaussian errors it
    is the likelihood; under any other error distribution with the mean
    and variance correctly specified it is a quasi-likelihood whose
    maximizer is still consistent.

    Args:
        resid: Mean residuals :math:`\varepsilon_t`.
        sigma2: The conditional-variance path :math:`\sigma_t^2`, same
            length as ``resid``.

    Returns:
        The negative log-likelihood, or
        :data:`~cultivars_engine._core._defaults._PENALTY` if the variance
        path is non-positive or non-finite anywhere, or the sum overflows.

    Note:
        The penalty is how an optimizer is told that a trial parameter
        vector is inadmissible without an exception: the value is large,
        finite and the same everywhere outside the admissible region, so
        the surface there is flat and gives a gradient-based method no
        direction back. Starting values must be admissible.

    See Also:
        * :func:`~cultivars_engine._core._recursions._linear_variance_recursion`
          and
          :func:`~cultivars_engine._core._recursions._log_variance_recursion`
          -- which produce the variance path.
        * :func:`_concentrated_gaussian` -- the constant-variance case.
        * :class:`~cultivars_engine._internals._objectives._VarianceObjective`
          -- the objective that calls it.

    References:
        Bollerslev, T. (1986). Generalized autoregressive conditional
        heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.

    Example:
        >>> import numpy as np
        >>> value = _gaussian_negloglik(np.array([1.0, -1.0]), np.array([1.0, 1.0]))
        >>> bool(np.isclose(value, np.log(2.0 * np.pi) + 1.0))
        True
        >>> _gaussian_negloglik(np.array([1.0, -1.0]), np.array([1.0, 0.0]))
        10000000000.0
    """
    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 <= 0.0):
        return _PENALTY
    value = 0.5 * float(np.sum(_LOG_2PI + np.log(sigma2) + resid**2 / sigma2))
    return value if np.isfinite(value) else _PENALTY


def _null_functional(
    walk: npt.NDArray[np.float64], grid: npt.NDArray[np.float64], case: CointegrationTrend
) -> npt.NDArray[np.float64]:
    r"""Build the regressor process the limiting distribution is written against.

    The Johansen statistics converge to a functional of a Brownian motion
    :math:`B` and a process :math:`F` built from it, which depends on the
    deterministic terms of the model:

    * ``"none"``: :math:`F = B`.
    * ``"restricted_constant"``: :math:`F = (B^\top, 1)^\top`.
    * ``"constant"``: :math:`F = B - \bar B`, the demeaned motion.
    * ``"restricted_trend"``:
      :math:`F = ((B - \bar B)^\top,\ u - \tfrac12)^\top`.
    * ``"trend"``: :math:`F` is :math:`B` with a constant and a linear
      trend projected out.

    Args:
        walk: ``(reps, steps, n)`` discretized paths of the motion, lagged
            one step.
        grid: ``(steps, 1)`` points of the unit interval.
        case: One of
            :data:`~cultivars_engine._core._types.CointegrationTrend`.

    Returns:
        ``(reps, steps, m)`` paths of :math:`F`, with ``m = n`` or
        ``n + 1`` when a restricted term adds a coordinate.

    Warning:
        For the two unrestricted cases the functional is the one that
        holds when the unrestricted term does not put a trend of the next
        order into the data: no drift under ``"constant"``, no quadratic
        trend under ``"trend"``. When the data do drift, one direction of
        :math:`F` is a deterministic trend, not a Brownian motion, and the
        distribution is the one tabulated as case 3 (or 5) by MacKinnon,
        Haug and Michelis (1999), whose critical values are lower. See
        :func:`_simulate_cointegration_null`.

    See Also:
        * :func:`_simulate_cointegration_null` -- the only caller.

    References:
        Johansen, S. (1995). *Likelihood-Based Inference in Cointegrated
        Vector Autoregressive Models*. Oxford University Press.

    Example:
        >>> import numpy as np
        >>> walk = np.random.default_rng(0).standard_normal((2, 50, 3)).cumsum(axis=1)
        >>> grid = (np.arange(1, 51) / 50.0)[:, None]
        >>> _null_functional(walk, grid, "none") is walk
        True
        >>> _null_functional(walk, grid, "restricted_trend").shape
        (2, 50, 4)
        >>> demeaned = _null_functional(walk, grid, "constant")
        >>> bool(np.allclose(demeaned.mean(axis=1), 0.0))
        True
        >>> detrended = _null_functional(walk, grid, "trend")
        >>> bool(np.allclose((detrended * grid).sum(axis=1), 0.0))
        True
    """
    reps, steps, _ = walk.shape
    if case == "none":
        return walk
    if case == "restricted_constant":
        return np.concatenate([walk, np.ones((reps, steps, 1))], axis=2)
    centred = walk - walk.mean(axis=1, keepdims=True)
    if case == "constant":
        return centred
    if case == "restricted_trend":
        return np.concatenate([centred, np.broadcast_to(grid - 0.5, (reps, steps, 1))], axis=2)
    ramp = np.broadcast_to(grid, (reps, steps, 1))
    ramp = ramp - ramp.mean(axis=1, keepdims=True)
    slope = (centred * ramp).sum(axis=1, keepdims=True) / (ramp * ramp).sum(axis=1, keepdims=True)
    return centred - slope * ramp


@lru_cache(maxsize=128)
def _simulate_cointegration_null(
    n: int,
    case: CointegrationTrend,
    *,
    n_exog: int = 0,
    simulations: int = 25_000,
    steps: int = 500,
    seed: int = 20260819,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Draw from the asymptotic null distribution of the Johansen rank statistics.

    Both statistics converge to functionals of an :math:`n`-dimensional
    Brownian motion, where :math:`n = k - r` is the number of common
    trends under the null:

    .. math::

       \mathcal{M} = \int_0^1 dB\, F^\top
       \Bigl(\int_0^1 F F^\top du\Bigr)^{-1}
       \int_0^1 F\, dB^\top,
       \qquad
       \text{trace} \Rightarrow \operatorname{tr} \mathcal{M},
       \quad
       \lambda_{\max} \Rightarrow \text{largest eigenvalue of } \mathcal{M},

    with :math:`F` the process of :func:`_null_functional`. The limit has
    no closed form and depends on which deterministic terms the
    specification carries, so it is obtained here by simulating the
    functional directly on a discretized path.

    Simulating rather than tabulating is a deliberate choice. The
    published route is MacKinnon, Haug and Michelis (1999), who fit a
    two-moment gamma response surface so that a printed table can be
    compressed to three coefficients per cell; the approximation is
    excellent to the upper decile and drifts by most of a point by the
    99.5th percentile. Having the draws in hand removes the reason for
    that compression -- the empirical distribution is exact up to Monte
    Carlo error, extends to any :math:`n` without a new table, and reports
    its own resolution through ``simulations``.

    A conditional specification shifts the distribution rather than
    leaving it alone. When ``n_exog`` weakly exogenous integrated
    regressors enter without equations of their own, they widen the
    process being projected onto while contributing no innovations of
    their own to project, so the statistic grows and the critical values
    with it -- under ``"constant"``, at five percent and one modelled
    common trend, from 8.0 with no exogenous block to 11.3 with one.
    Reading a conditional statistic against the unconditional table would
    over-reject badly, which is why this is an argument rather than a
    footnote.

    Args:
        n: Number of *modelled* common trends under the null. For a closed
            system that is ``k - r``; for a conditional one it is
            ``k_y - r``, counting only the equations that were estimated.
        case: One of
            :data:`~cultivars_engine._core._types.CointegrationTrend`.
        n_exog: Weakly exogenous integrated regressors carried without
            equations. Zero recovers the standard Johansen distribution.
        simulations: Replications. Tail resolution is ``1 / simulations``.
        steps: Discretization of the unit interval. Coarse grids bias the
            statistic downward; 500 places the five percent point within
            about two tenths of a unit of the published value.
        seed: Fixed so that a p-value is reproducible.

    Returns:
        Sorted trace and maximum-eigenvalue draws, each ``(simulations,)``.

    Raises:
        SpecificationError: If ``n`` is not positive, ``n_exog`` is
            negative, the case is unrecognized, or the simulation controls
            are not positive.

    Warning:
        Under ``"constant"`` and ``"trend"`` the draws are from the
        distribution that holds when the data have no drift (no quadratic
        trend). For data that do drift the statistic has a different
        limit with lower critical values: at one common trend the five
        percent point of the trace is 3.84 (MacKinnon, Haug and Michelis,
        case 3) against 8.0 here, and at two it is 15.5 against 17.9. A
        test read against these draws is then conservative; in simulation
        a nominal five percent test of rank one against two rejected in
        under one percent of drifting samples. The two restricted cases
        and ``"none"`` are not affected.

    Note:
        Results are memoized on the full argument tuple, so a model that
        tests several ranks pays for each :math:`n` once. The cache hands
        back the same arrays on every call: they must not be modified in
        place.

    See Also:
        * :func:`_null_functional` -- the process :math:`F` by case.
        * :class:`~cultivars_engine._internals._models._VectorErrorCorrectionModel`
          -- whose ``rank_test`` reads p-values off the draws.
        * :class:`~cultivars_engine._internals._tests._JohansenRankTest` --
          the record of the test.
        * :class:`~cultivars.multivariate.reduced_form.error_correction.VECM`
          -- the public model.

    References:
        Johansen, S. (1991). Estimation and hypothesis testing of
        cointegration vectors in Gaussian vector autoregressive models.
        *Econometrica*, 59(6), 1551-1580.

        Johansen, S. (1995). *Likelihood-Based Inference in Cointegrated
        Vector Autoregressive Models*. Oxford University Press.

        MacKinnon, J. G., Haug, A. A., & Michelis, L. (1999). Numerical
        distribution functions of likelihood ratio tests for cointegration.
        *Journal of Applied Econometrics*, 14(5), 563-577.

        Harbo, I., Johansen, S., Nielsen, B., & Rahbek, A. (1998).
        Asymptotic inference on cointegrating rank in partial systems.
        *Journal of Business & Economic Statistics*, 16(4), 388-399.

    Example:
        With one common trend the two statistics coincide. The five
        percent point with a restricted constant is close to the published
        9.16, an exogenous regressor raises it, and a second call returns
        the cached arrays:

        >>> import numpy as np
        >>> controls = {"simulations": 4000, "steps": 200}
        >>> trace, maximum = _simulate_cointegration_null(1, "restricted_constant", **controls)
        >>> trace.shape, bool(np.allclose(trace, maximum))
        ((4000,), True)
        >>> bool(abs(np.quantile(trace, 0.95) - 9.16) < 0.5)
        True
        >>> wider, _ = _simulate_cointegration_null(1, "restricted_constant", n_exog=1, **controls)
        >>> bool(np.quantile(wider, 0.95) > np.quantile(trace, 0.95) + 1.0)
        True
        >>> _simulate_cointegration_null(1, "restricted_constant", **controls)[0] is trace
        True
        >>> _simulate_cointegration_null(0, "constant")
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: n must be at least 1; got 0.
    """
    if n < 1:
        raise SpecificationError(f"n must be at least 1; got {n}.")
    if n_exog < 0:
        raise SpecificationError(f"n_exog must be non-negative; got {n_exog}.")
    _validate_choice(case, CointegrationTrend, "case")
    if simulations < 1 or steps < 1:
        raise SpecificationError("simulations and steps must both be positive.")
    rng = np.random.default_rng(seed)
    trace = np.empty(simulations, dtype=np.float64)
    maximum = np.empty(simulations, dtype=np.float64)
    grid = (np.arange(1, steps + 1, dtype=np.float64) / steps)[:, None]
    width = n + n_exog
    chunk = max(1, min(2000, simulations))
    done = 0
    while done < simulations:
        size = min(chunk, simulations - done)
        increments = rng.standard_normal((size, steps, width)) / np.sqrt(steps)
        walk = np.cumsum(increments, axis=1)
        lagged = np.concatenate([np.zeros((size, 1, width)), walk[:, :-1]], axis=1)
        regressor = _null_functional(lagged, grid, case)
        cross = np.einsum("msi,msj->mij", increments[:, :, :n], regressor)
        gram = np.einsum("msi,msj->mij", regressor, regressor) / steps
        quad = cross @ np.linalg.solve(gram, np.swapaxes(cross, 1, 2))
        quad = (quad + np.swapaxes(quad, 1, 2)) / 2.0
        trace[done : done + size] = np.trace(quad, axis1=1, axis2=2)
        maximum[done : done + size] = np.linalg.eigvalsh(quad)[:, -1]
        done += size
    return np.sort(trace), np.sort(maximum)


def _minnesota_scales(endog: npt.NDArray[np.float64], order: int) -> npt.NDArray[np.float64]:
    r"""Per-variable residual scale, from univariate autoregressions.

    Each variable is regressed on a constant and its own first
    :math:`p` lags, and the scale is the residual standard deviation with
    a degrees-of-freedom correction,

    .. math::

       \hat\sigma_i = \sqrt{\frac{\sum_t \hat u_{it}^2}{T - p - (p + 1)}} .

    This is the :math:`\sigma_i` every Minnesota variance is written
    against, where the ratio :math:`\sigma_i / \sigma_j` puts the lags of
    variable :math:`j` in equation :math:`i` on a common scale. The choice
    of estimator here is structural rather than conventional. Taking the
    scales from univariate fits keeps the prior independent of the system
    it regularizes; taking them from an unrestricted vector autoregression
    would make the prior depend on an estimate that, for the large systems
    this prior exists to serve, cannot be computed without it. For
    :math:`N` greater than :math:`T` the unrestricted fit does not exist
    at all, which is precisely the case where the prior is doing the most
    work.

    Args:
        endog: The ``(nobs, k)`` sample.
        order: Autoregressive order :math:`p` for the univariate fits.

    Returns:
        One residual standard deviation per variable, shape ``(k,)``.

    Raises:
        DimensionError: If the sample is too short for the order.

    Note:
        The length check asks for more rows than ``order + 1``, which does
        not guarantee a positive number of degrees of freedom:
        ``2 * order + 1`` rows or fewer divide by zero or by a negative
        number. An order of zero gives the sample standard deviation.

    See Also:
        * :class:`~cultivars.bayes.priors.MinnesotaPrior` -- the prior
          whose variances are written against the scales.
        * :class:`~cultivars_engine._internals._models._VectorAutoRegressionModel`
          -- which computes them for the prior context.

    References:
        Litterman, R. B. (1986). Forecasting with Bayesian vector
        autoregressions: Five years of experience. *Journal of Business &
        Economic Statistics*, 4(1), 25-38.

        Banbura, M., Giannone, D., & Reichlin, L. (2010). Large Bayesian
        vector auto regressions. *Journal of Applied Econometrics*, 25(1),
        71-92.

    Example:
        Three independent series with standard deviations one, two and
        three, and a panel with more series than observations:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = rng.standard_normal((400, 3)) * np.array([1.0, 2.0, 3.0])
        >>> scales = _minnesota_scales(y, 2)
        >>> bool(np.abs(scales / np.array([1.0, 2.0, 3.0]) - 1.0).max() < 0.1)
        True
        >>> bool(np.allclose(_minnesota_scales(y, 0), y.std(axis=0, ddof=1)))
        True
        >>> _minnesota_scales(rng.standard_normal((10, 40)), 1).shape
        (40,)
        >>> _minnesota_scales(y[:3], 2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: a sample of 3 rows cannot support ...
    """
    rows, size = endog.shape
    if rows <= order + 1:
        raise DimensionError(
            f"a sample of {rows} rows cannot support univariate fits of order {order}."
        )
    out = np.empty(size, dtype=np.float64)
    for index in range(size):
        design = np.column_stack(
            [np.ones(rows - order)]
            + [endog[order - lag : rows - lag, index] for lag in range(1, order + 1)]
        )
        target = endog[order:, index]
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        resid = target - design @ coef
        out[index] = float(np.sqrt(resid @ resid / (resid.shape[0] - design.shape[1])))
    return out


def _cumulant_slices(
    whitened: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    r"""Third- and fourth-order cumulant slices of a whitened panel.

    For a whitened vector :math:`z` the slices are the matrices

    .. math::

       M_i = \mathbb{E}[z_i\, z z^\top],
       \qquad
       Q_{ij} = \mathbb{E}[z_i z_j\, z z^\top] - \delta_{ij} I
       - E_{ij} - E_{ji},

    with :math:`E_{ij}` the matrix with a one in cell :math:`(i, j)`. For
    mutually independent unit-variance sources every one of these matrices
    is diagonal, and a rotation of the panel rotates them all congruently
    -- which is what turns independent-component analysis into joint
    diagonalization. The third-order slices carry skewness, the
    fourth-order slices carry excess kurtosis, and including both is what
    identifies a shock that is non-Gaussian through either.

    Args:
        whitened: The ``(nobs, k)`` panel, unit covariance by
            construction.

    Returns:
        ``k`` third-order slices :math:`M_i` followed by
        ``k (k + 1) / 2`` fourth-order cumulant slices :math:`Q_{ij}` for
        :math:`i \le j`, each ``(k, k)`` and symmetrized.

    Note:
        The correction terms of the fourth-order slices assume an identity
        covariance; the panel is not checked for it, and slices of data
        that are not whitened are not cumulants. For Gaussian data every
        slice is zero up to sampling error, which is why a Gaussian system
        cannot be identified this way. Fourth moments are estimated
        slowly: the sampling error of a slice falls with
        :math:`1/\sqrt{T}` and is large for heavy tails.

    See Also:
        * :class:`~cultivars.multivariate.structural.non_gaussian.NonGaussianSVAR`
          -- which jointly diagonalizes the slices.

    References:
        Cardoso, J.-F., & Souloumiac, A. (1993). Blind beamforming for
        non-Gaussian signals. *IEE Proceedings F*, 140(6), 362-370.

        Comon, P. (1994). Independent component analysis, a new concept?
        *Signal Processing*, 36(3), 287-314.

    Example:
        Three independent sources: a skewed one, a heavy-tailed one and a
        Gaussian one. The first third-order slice has the skewness of the
        first source in its corner and nothing else of note:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> n = 200000
        >>> skewed = rng.exponential(1.0, n) - 1.0
        >>> heavy = rng.standard_t(8, n) / np.sqrt(8.0 / 6.0)
        >>> sources = np.column_stack([skewed, heavy, rng.standard_normal(n)])
        >>> slices = _cumulant_slices(sources)
        >>> len(slices), slices[0].shape
        (9, (3, 3))
        >>> bool(abs(slices[0][0, 0] - 2.0) < 0.2)
        True
        >>> off_diagonal = slices[0] - np.diag(np.diag(slices[0]))
        >>> bool(np.abs(off_diagonal).max() < 0.1)
        True
        >>> bool(np.allclose(slices[4], slices[4].T))
        True
    """
    nobs, k = whitened.shape
    identity = np.eye(k)
    out: list[npt.NDArray[np.float64]] = []
    for i in range(k):
        slice_third = (whitened * whitened[:, i : i + 1]).T @ whitened / nobs
        out.append((slice_third + slice_third.T) / 2.0)
    for i in range(k):
        for j in range(i, k):
            weight = whitened[:, i] * whitened[:, j]
            raw = (whitened * weight[:, np.newaxis]).T @ whitened / nobs
            correction = np.zeros((k, k))
            if i == j:
                correction += identity
            correction[i, j] += 1.0
            correction[j, i] += 1.0
            slice_fourth = raw - correction
            out.append((slice_fourth + slice_fourth.T) / 2.0)
    return tuple(out)


def _principal_components(
    standardized: npt.NDArray[np.float64], count: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Principal-component scores, loadings, and variance shares of a panel.

    From the singular value decomposition :math:`X = U S V^\top` of the
    standardized panel, the first :math:`r` components are

    .. math::

       \Lambda = V_{1:r}, \qquad F = X \Lambda, \qquad
       \text{share}_j = \frac{s_j^2}{\sum_i s_i^2} .

    The normalization is the plain one: loadings are the orthonormal right
    singular vectors, scores are the panel's projection onto them, so
    ``standardized ~ scores @ loadings.T`` and the approximation is exact
    when ``count`` spans the panel. Factor models built on top are
    identified only up to rotation, and consumers say so rather than
    pretending the basis is unique.

    Args:
        standardized: The ``(nobs, n_series)`` panel, already
            standardized.
        count: Components to keep, at least one.

    Returns:
        ``(scores, loadings, shares)``: the ``(nobs, count)`` scores, the
        ``(n_series, count)`` orthonormal loadings, and the ``(count,)``
        explained-variance shares.

    Note:
        The scores are mutually uncorrelated and have variance
        :math:`s_j^2 / T`, not one; a consumer that wants unit-variance
        factors rescales and moves the scale into the loadings. The sign
        of each component is arbitrary and is whatever the decomposition
        returns. The panel is not standardized or centered here, and
        ``count`` is not checked: a value above the rank returns as many
        components as there are.

    See Also:
        * :class:`~cultivars.multivariate.large_dim.dynamic_factor.DFM`
          and
          :class:`~cultivars.multivariate.large_dim.factor_augmented.FAVAR`
          -- which extract their factors with it.
        * :func:`~cultivars_engine._core._validators._validate_wide_panel`
          -- the check on the panel.

    References:
        Stock, J. H., & Watson, M. W. (2002). Forecasting using principal
        components from a large number of predictors. *Journal of the
        American Statistical Association*, 97(460), 1167-1179.

        Bai, J., & Ng, S. (2002). Determining the number of factors in
        approximate factor models. *Econometrica*, 70(1), 191-221.

    Example:
        >>> import numpy as np
        >>> panel = np.random.default_rng(0).standard_normal((100, 5))
        >>> panel = (panel - panel.mean(axis=0)) / panel.std(axis=0)
        >>> scores, loadings, shares = _principal_components(panel, 2)
        >>> scores.shape, loadings.shape, shares.shape
        ((100, 2), (5, 2), (2,))
        >>> bool(np.allclose(loadings.T @ loadings, np.eye(2)))
        True
        >>> bool(abs(np.corrcoef(scores.T)[0, 1]) < 1e-10)
        True
        >>> every, basis, all_shares = _principal_components(panel, 5)
        >>> bool(np.allclose(every @ basis.T, panel)), round(float(all_shares.sum()), 10)
        (True, 1.0)
    """
    _, singular, vt = np.linalg.svd(standardized, full_matrices=False)
    shares = singular**2 / float(np.sum(singular**2))
    loadings = vt[:count].T
    return standardized @ loadings, loadings, shares[:count]


def _variance_ratio_test(
    shocks: npt.NDArray[np.float64], *, n_blocks: int = 10, window: int = 9
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Test, pair by pair, whether two shocks' variance ratio moves over time.

    The identifying condition of volatility-based schemes is that the
    shocks' variance paths are not proportional. Whatever the common path
    does, under proportionality the *ratio* of two shocks' variances is
    constant, so its block-by-block log estimate scatters only by sampling
    noise. With the sample cut into :math:`B` blocks and

    .. math::

       r_b = \log \frac{\overline{\varepsilon_i^2}_{(b)}}
       {\overline{\varepsilon_j^2}_{(b)}},
       \qquad
       \bar r = \frac{\sum_b \omega_b r_b}{\sum_b \omega_b},
       \qquad
       Q = \sum_{b=1}^{B} \omega_b\, (r_b - \bar r)^2,

    the statistic is the precision-weighted dispersion of the block
    log-ratios, with each block's precision
    :math:`\omega_b = n^{\text{eff}}_b / 4` read off a smoothed proxy of
    the pair's common variance so that a volatile common path does not
    masquerade as a moving ratio; under the null it is chi-squared with
    :math:`B - 1` degrees of freedom. The direction of any miscalibration
    is toward calling identification weak rather than strong.

    Args:
        shocks: ``(T, k)`` structural shocks.
        n_blocks: Contiguous sample blocks :math:`B`; at least 3.
        window: Length of the centered moving average used as the
            common-variance proxy; odd and at least 1.

    Returns:
        ``(statistics, p_values)``, each ``(k, k)`` symmetric with zeros
        (statistics) and ones (p-values) on the diagonal.

    Raises:
        SpecificationError: If the block or window settings are malformed
            or the sample is too short for them.

    Note:
        A small p-value is evidence for identification: the null is the
        case in which the scheme does not identify the pair. The pairs are
        tested one at a time with no adjustment for their number, and the
        shocks are estimates, whose sampling error the reference
        distribution ignores. In simulation at 400 observations the test
        rejected in about 3.5% of samples at a nominal 5%, both for
        constant variances and for a common stochastic-volatility path.
        A shock that is identically zero gives ``nan``.

    See Also:
        * :class:`~cultivars.multivariate.structural.stochastic_volatility.StochasticVolatilitySVAR`
          -- the model whose result reports it as ``identification_test``.
        * :func:`~cultivars_engine._core._samplers._draw_structural_rows`
          -- the sampler whose identification the test speaks to.

    References:
        Lewis, D. J. (2021). Identifying shocks via time-varying volatility.
        *Review of Economic Studies*, 88(6), 3086-3124.

        Bertsche, D., & Braun, R. (2022). Identification of structural
        vector autoregressions by stochastic volatility. *Journal of
        Business & Economic Statistics*, 40(1), 328-341.

    Example:
        Three shocks. The first two share one volatility path, so their
        ratio is constant; the third has constant variance, so its ratio
        to either of the others moves:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> path = np.exp(0.5 * np.cumsum(0.15 * rng.standard_normal(600)))
        >>> shocks = rng.standard_normal((600, 3))
        >>> shocks[:, :2] *= path[:, None]
        >>> statistics, p_values = _variance_ratio_test(shocks)
        >>> statistics.shape, p_values.diagonal().tolist()
        ((3, 3), [1.0, 1.0, 1.0])
        >>> bool(p_values[0, 1] > 0.01), bool(p_values[0, 2] < 0.01), bool(p_values[1, 2] < 0.01)
        (True, True, True)
        >>> _variance_ratio_test(shocks[:40])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: 40 observations cannot support 10 ...
    """
    eps = np.asarray(shocks, dtype=np.float64)
    if eps.ndim != 2:
        raise SpecificationError(f"shocks must be (T, k); got shape {eps.shape}.")
    nobs, k = eps.shape
    if n_blocks < 3:
        raise SpecificationError(f"n_blocks must be at least 3; got {n_blocks}.")
    if window < 1 or window % 2 == 0:
        raise SpecificationError(f"window must be odd and at least 1; got {window}.")
    if nobs < 5 * n_blocks:
        raise SpecificationError(
            f"{nobs} observations cannot support {n_blocks} blocks; use fewer blocks."
        )
    edges = np.linspace(0, nobs, n_blocks + 1).astype(int)
    kernel = np.ones(window) / window
    statistics = np.zeros((k, k))
    p_values = np.ones((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            common = np.convolve(eps[:, i] ** 2 + eps[:, j] ** 2, kernel, mode="same")
            ratios = np.empty(n_blocks)
            precisions = np.empty(n_blocks)
            for b in range(n_blocks):
                block = slice(edges[b], edges[b + 1])
                weight = common[block]
                ratios[b] = np.log(
                    float(np.mean(eps[block, i] ** 2)) / float(np.mean(eps[block, j] ** 2))
                )
                precisions[b] = float(weight.sum()) ** 2 / float((weight**2).sum()) / 4.0
            center = float((precisions * ratios).sum() / precisions.sum())
            stat = float((precisions * (ratios - center) ** 2).sum())
            statistics[i, j] = statistics[j, i] = stat
            p_values[i, j] = p_values[j, i] = float(chi2.sf(stat, n_blocks - 1))
    return statistics, p_values


def _gaussian_envelope(
    theta: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    r"""Mean, Cholesky factor of the covariance, and its log determinant.

    The Gaussian fitted to a set of posterior draws,
    :math:`\mathcal{N}(\bar\theta, \hat\Sigma)`, in the form the evidence
    estimators need: the factor :math:`L` with
    :math:`L L^\top = \hat\Sigma` to whiten draws and to generate
    proposals, and :math:`\log|\hat\Sigma|` for the density.

    Args:
        theta: ``(S, d)`` posterior draws.

    Returns:
        ``(mean, chol, log_det)``: the ``(d,)`` mean, the ``(d, d)`` lower
        Cholesky factor of the sample covariance and the log determinant
        of that covariance.

    Raises:
        NumericalError: If the covariance is not positive definite.

    Note:
        A ridge of ``1e-12`` times the larger of the trace and one is
        added to the diagonal first. With it, draws that are constant or
        exactly collinear factor without an error, and the envelope is
        then a needle whose evidence estimate is meaningless; the
        exception is in practice reached only by non-finite draws.

    See Also:
        * :func:`_modified_harmonic_mean` and :func:`_bridge_sampling` --
          the two estimators that fit the envelope.
        * :func:`~cultivars_engine._core._validators._validate_posterior_draws`
          -- which ensures there are enough draws for the fit.

    Example:
        >>> import numpy as np
        >>> draws = np.random.default_rng(0).standard_normal((5000, 2)) * np.array([1.0, 2.0])
        >>> mean, chol, log_det = _gaussian_envelope(draws)
        >>> chol.shape, bool(np.allclose(chol, np.tril(chol)))
        ((2, 2), True)
        >>> bool(abs(log_det - np.log(4.0)) < 0.1)
        True
    """
    mean = theta.mean(axis=0)
    cov = np.atleast_2d(np.cov(theta, rowvar=False))
    cov[np.diag_indices_from(cov)] += 1e-12 * max(float(np.trace(cov)), 1.0)
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise NumericalError("The posterior draws have a singular covariance.") from error
    log_det = 2.0 * float(np.log(np.diag(chol)).sum())
    return mean, chol, log_det


def _modified_harmonic_mean(
    draws: npt.ArrayLike, log_kernel: npt.ArrayLike, *, tau: float = _MHM_TAU
) -> tuple[float, float, float]:
    r"""Geweke's truncated-Gaussian harmonic-mean estimate of the log evidence.

    For any density :math:`f` whose support lies inside the posterior's,

    .. math::

       \frac{1}{p(y)} = \mathbb{E}_{\theta \mid y}\Bigl[
       \frac{f(\theta)}{p(y \mid \theta)\, p(\theta)} \Bigr],

    so the evidence is estimated by the reciprocal of the average of
    :math:`f / k` over the draws, with :math:`k` the posterior kernel. The
    plain harmonic mean takes :math:`f` to be the prior and has infinite
    variance; Geweke takes :math:`f` to be the Gaussian fitted to the
    draws, truncated to its :math:`\tau` ellipsoid,

    .. math::

       f(\theta) = \tau^{-1}\, \mathcal{N}(\theta; \bar\theta, \hat\Sigma)\;
       \mathbf{1}\bigl\{(\theta - \bar\theta)^\top \hat\Sigma^{-1}
       (\theta - \bar\theta) \le \chi^2_{d,\tau}\bigr\},

    which has thinner tails than the posterior and keeps the ratio
    bounded.

    Args:
        draws: ``(S, d)`` posterior draws.
        log_kernel: ``(S,)`` unnormalized log posterior at each draw.
        tau: Probability mass of the Gaussian envelope retained; draws
            outside the :math:`\tau` ellipsoid receive zero weight.

    Returns:
        ``(log_evidence, mcse, coverage)`` where ``coverage`` is the share
        of draws inside the truncation region -- a value far from ``tau``
        says the posterior is not the Gaussian the envelope assumes.

    Raises:
        DimensionError: If the draws and kernel values do not match.
        SpecificationError: If ``tau`` is not in :math:`(0, 1)`, there are
            too few draws, or no draw falls inside the region.
        NumericalError: If a draw or kernel value is not finite.

    Note:
        The standard error is on the log scale, by the delta method, and
        uses the effective sample size of the ratio sequence, so serial
        correlation in the chain is accounted for. It measures simulation
        noise, not the bias of a poor envelope: for a multimodal or
        strongly skewed posterior the estimate can be wrong with a small
        reported error, and ``coverage`` is the only warning. The kernel
        must include every normalizing constant of the prior and the
        likelihood, or the result is off by the constants left out.

    See Also:
        * :func:`_bridge_sampling` -- the estimator that also evaluates
          the kernel at fresh points, with a lower variance.
        * :func:`_gaussian_envelope` -- the fitted Gaussian.
        * :func:`~cultivars.bayes.evidence.modified_harmonic_mean` -- the
          public function.

    References:
        Geweke, J. (1999). Using simulation methods for Bayesian
        econometric models: Inference, development, and communication.
        *Econometric Reviews*, 18(1), 1-73.

    Example:
        A kernel :math:`e^{-\theta^\top \theta / 2}` in two dimensions
        integrates to :math:`2\pi`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> z = rng.standard_normal((4000, 2))
        >>> kernel = -0.5 * (z**2).sum(axis=1)
        >>> value, error, coverage = _modified_harmonic_mean(z, kernel)
        >>> round(value, 1), bool(abs(value - np.log(2.0 * np.pi)) < 4.0 * error)
        (1.8, True)
        >>> bool(abs(coverage - 0.9) < 0.02)
        True
        >>> _modified_harmonic_mean(z, kernel, tau=1.0)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: tau must lie in (0, 1); got 1.0.
    """
    if not 0.0 < tau < 1.0:
        raise SpecificationError(f"tau must lie in (0, 1); got {tau}.")
    theta, values = _validate_posterior_draws(draws, log_kernel)
    d = theta.shape[1]
    mean, chol, log_det = _gaussian_envelope(theta)
    whitened = np.linalg.solve(chol, (theta - mean).T).T
    mahalanobis = (whitened**2).sum(axis=1)
    inside = mahalanobis <= chi2.ppf(tau, d)
    coverage = float(inside.mean())
    if not inside.any():
        raise SpecificationError("No draw falls inside the truncation ellipsoid.")
    log_weight = -0.5 * (d * _LOG_2PI + log_det + mahalanobis[inside]) - np.log(tau)
    log_terms = np.full(theta.shape[0], -np.inf)
    log_terms[inside] = log_weight - values[inside]
    shift = float(log_terms[inside].max())
    ratios = np.exp(log_terms - shift)
    mean_ratio = float(ratios.mean())
    log_inverse = shift + float(np.log(mean_ratio))
    ess = _ess_mean(ratios) if ratios.shape[0] >= 8 else float("nan")
    error = (
        float("nan")
        if np.isnan(ess) or not ess > 0.0
        else float(ratios.std(ddof=1) / (mean_ratio * np.sqrt(ess)))
    )
    return -log_inverse, error, coverage


def _bridge_sampling(
    draws: npt.ArrayLike,
    log_kernel: npt.ArrayLike,
    kernel: Callable[[npt.NDArray[np.float64]], float],
    *,
    rng: np.random.Generator,
    n_proposal: int | None = None,
    max_iter: int = _BRIDGE_MAX_ITER,
    tol: float = _BRIDGE_TOL,
) -> tuple[float, float, int]:
    r"""Meng-Wong bridge-sampling estimate of the log evidence.

    With :math:`k` the posterior kernel, :math:`q` a normalized proposal,
    :math:`N_1` proposal draws :math:`\tilde\theta_i` and :math:`N_2`
    posterior draws :math:`\theta_j`, the evidence satisfies a fixed-point
    equation in which draws from both distributions take part,

    .. math::

       \hat p(y) = \frac{\frac{1}{N_1} \sum_i
       \dfrac{l(\tilde\theta_i)}{s_1 l(\tilde\theta_i) + s_2 \hat p(y)}}
       {\frac{1}{N_2} \sum_j
       \dfrac{1}{s_1 l(\theta_j) + s_2 \hat p(y)}},
       \qquad l = \frac{k}{q}, \quad s_i = \frac{N_i}{N_1 + N_2},

    which is iterated from the median of :math:`l` over the posterior
    draws. The bridge is optimal in the sense that it minimizes the
    relative mean-squared error among such estimators, and unlike a
    harmonic-mean estimate it stays well behaved when the proposal's tails
    are thinner or thicker than the posterior's. The draws are split in
    half: the first half fits the Gaussian proposal, the second half
    enters the bridge, so the proposal is not tuned to the same draws it
    is bridged against (Gronau et al., 2017).

    Args:
        draws: ``(S, d)`` posterior draws.
        log_kernel: ``(S,)`` unnormalized log posterior at each draw.
        kernel: The same unnormalized log posterior as a function of one
            ``(d,)`` point, evaluated at fresh proposal draws.
        rng: Generator for the proposal draws.
        n_proposal: Proposal draws; defaults to the number of posterior
            draws entering the bridge.
        max_iter: Iterations of the fixed-point recursion.
        tol: Relative change in the estimate at which to stop.

    Returns:
        ``(log_evidence, mcse, n_iter)``. The error is the
        Frühwirth-Schnatter (2004) approximation, which treats the
        posterior half as independent draws scaled by their effective
        sample size.

    Raises:
        DimensionError: If the draws and kernel values do not match.
        SpecificationError: If there are too few draws or fewer than
            eight proposal draws.
        NumericalError: If the recursion fails to converge or the kernel
            returns non-finite values at the proposal points.

    Note:
        The kernel is called once per proposal draw, in a Python loop, so
        the cost is that many likelihood evaluations. A kernel that
        returns ``-inf`` where the prior has no support is refused, which
        rules out a Gaussian proposal for a posterior that sits against a
        boundary; such a parameter has to be transformed to the real line
        first. The two arguments must describe one kernel: ``log_kernel``
        and ``kernel`` are not compared.

    See Also:
        * :func:`_modified_harmonic_mean` -- the estimator that needs no
          new kernel evaluations.
        * :func:`_gaussian_envelope` -- the proposal.
        * :func:`_ess_mean` -- the effective size behind the error.
        * :func:`~cultivars.bayes.evidence.bridge_sampling` -- the public
          function.

    References:
        Meng, X.-L., & Wong, W. H. (1996). Simulating ratios of normalizing
        constants via a simple identity: A theoretical exploration.
        *Statistica Sinica*, 6(4), 831-860.

        Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U.,
        Marsman, M., Leslie, D. S., Forster, J. J., Wagenmakers, E.-J., &
        Steingroever, H. (2017). A tutorial on bridge sampling. *Journal of
        Mathematical Psychology*, 81, 80-97.

        Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for
        mixture and Markov switching models using bridge sampling
        techniques. *Econometrics Journal*, 7(1), 143-167.

    Example:
        The same kernel as for the harmonic mean, with a standard error an
        order of magnitude smaller:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> z = rng.standard_normal((4000, 2))
        >>> logk = lambda x: -0.5 * float(x @ x)
        >>> value, error, n_iter = _bridge_sampling(
        ...     z, -0.5 * (z**2).sum(axis=1), logk, rng=rng
        ... )
        >>> round(value, 1), bool(abs(value - np.log(2.0 * np.pi)) < 0.01)
        (1.8, True)
        >>> bool(error < 0.002), bool(n_iter < 20)
        (True, True)
    """
    theta, values = _validate_posterior_draws(draws, log_kernel)
    half = theta.shape[0] // 2
    fit_half, bridge_half, bridge_values = theta[:half], theta[half:], values[half:]
    d = theta.shape[1]
    mean, chol, log_det = _gaussian_envelope(fit_half)
    n_prop = bridge_half.shape[0] if n_proposal is None else int(n_proposal)
    if n_prop < 8:
        raise SpecificationError(f"n_proposal must be at least 8; got {n_prop}.")
    proposal = mean + (chol @ rng.standard_normal((d, n_prop))).T

    def log_proposal(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Log density of the fitted Gaussian proposal at each row of ``points``."""
        whitened = np.linalg.solve(chol, (points - mean).T).T
        return -0.5 * (d * _LOG_2PI + log_det + (whitened**2).sum(axis=1))

    log_q_post = log_proposal(bridge_half)
    log_q_prop = log_proposal(proposal)
    log_p_prop = np.array([float(kernel(point)) for point in proposal])
    if not np.all(np.isfinite(log_p_prop)):
        raise NumericalError("The kernel returned non-finite values at proposal points.")
    n2, n1 = bridge_half.shape[0], n_prop
    s1, s2 = n1 / (n1 + n2), n2 / (n1 + n2)
    # Work with l = log p - log q throughout; r = log evidence estimate.
    l_post = bridge_values - log_q_post
    l_prop = log_p_prop - log_q_prop
    log_r = float(np.median(l_post))
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        numerator = logsumexp(l_prop - np.logaddexp(np.log(s1) + l_prop, np.log(s2) + log_r))
        denominator = logsumexp(-np.logaddexp(np.log(s1) + l_post, np.log(s2) + log_r))
        new = float(numerator - np.log(n1) - denominator + np.log(n2))
        if abs(new - log_r) <= tol * max(1.0, abs(new)):
            log_r = new
            break
        log_r = new
    else:
        raise NumericalError(f"Bridge sampling did not converge in {max_iter} iterations.")
    # Frühwirth-Schnatter (2004) relative variance approximation.
    f1 = np.exp(l_prop - np.logaddexp(np.log(s1) + l_prop, np.log(s2) + log_r))
    f2 = np.exp(-np.logaddexp(np.log(s1) + l_post, np.log(s2) + log_r) + log_r)
    ess2 = _ess_mean(f2) if f2.shape[0] >= 8 else float(f2.shape[0])
    ess2 = float(f2.shape[0]) if np.isnan(ess2) or not ess2 > 0.0 else ess2
    rel_var = float(
        f1.var(ddof=1) / (n1 * f1.mean() ** 2) + f2.var(ddof=1) / (ess2 * f2.mean() ** 2)
    )
    return log_r, float(np.sqrt(max(rel_var, 0.0))), n_iter


def _chib_independent_normal_wishart(
    target: npt.NDArray[np.float64],
    design: npt.NDArray[np.float64],
    beta_draws: npt.NDArray[np.float64],
    sigma_draws: npt.NDArray[np.float64],
    *,
    prior_mean: npt.NDArray[np.float64],
    prior_variance: npt.NDArray[np.float64],
    prior_scale: npt.NDArray[np.float64],
    prior_df: float,
) -> tuple[float, float]:
    r"""Chib's log marginal likelihood for the independent Normal-Wishart VAR.

    Bayes' rule rearranged holds at any point
    :math:`(\beta^*, \Sigma^*)`:

    .. math::

       \log p(y) = \log p(y \mid \beta^*, \Sigma^*)
       + \log p(\beta^*) + \log p(\Sigma^*)
       - \log \pi(\Sigma^* \mid y)
       - \log \pi(\beta^* \mid \Sigma^*, y) .

    The first three terms are closed forms; the last two are posterior
    ordinates. Two blocks, no reduced runs:
    :math:`\pi(\Sigma^* \mid y)` is the average over the main run's
    coefficient draws of the inverse-Wishart conditional, and
    :math:`\pi(\beta^* \mid \Sigma^*, y)` is a Gaussian density evaluated
    exactly, both at the posterior mean. The only Monte Carlo error is in
    the first average.

    Args:
        target: ``(n, k)`` sample rows of the response.
        design: ``(n, w)`` regressor rows.
        beta_draws: ``(S, w, k)`` kept coefficient draws.
        sigma_draws: ``(S, k, k)`` kept covariance draws.
        prior_mean: ``(w, k)`` prior coefficient means.
        prior_variance: ``(w, k)`` prior coefficient variances, one per
            coefficient; the prior is independent across coefficients.
        prior_scale: ``(k, k)`` inverse-Wishart scale.
        prior_df: Inverse-Wishart degrees of freedom.

    Returns:
        ``(log_marginal_likelihood, mcse)``.

    Raises:
        NumericalError: If a conditional loses positive definiteness at
            the evaluation point.

    Note:
        The identity is exact at any point; the posterior mean is chosen
        because the ordinates are estimated best where the posterior is
        dense. The result is the marginal likelihood of the sample rows
        given the pre-sample values the design was built from. The
        coefficient conditional is a system of :math:`wk` equations
        solved densely, which is cubic in :math:`wk`. The prior must be
        proper: the method has no meaning under a flat prior.

    See Also:
        * :func:`_log_mean_mcse` -- the average of the conditional
          ordinates and its error.
        * :func:`_bridge_sampling` -- the estimator for posteriors without
          conditional densities in closed form.
        * :class:`~cultivars.bayes.priors.IndependentNormalWishartPrior`
          -- the prior.
        * :class:`~cultivars.multivariate.large_dim.gibbs.GibbsBVAR` --
          the model that reports the estimate.

    References:
        Chib, S. (1995). Marginal likelihood from the Gibbs output.
        *Journal of the American Statistical Association*, 90(432),
        1313-1321.

    Example:
        A regression with one coefficient and one variance, sampled by a
        two-block Gibbs sampler; the estimate is finite and its simulation
        error small:

        >>> import numpy as np
        >>> from cultivars_engine._core._samplers import _draw_inverse_wishart
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((30, 1))
        >>> y = 0.7 * x + 0.5 * rng.standard_normal((30, 1))
        >>> scale, df, beta, sigma2, kept_beta, kept_sigma = np.eye(1), 3.0, 0.0, 1.0, [], []
        >>> for sweep in range(1500):
        ...     precision = float(np.sum(x * x)) / sigma2 + 0.25
        ...     center = float(np.sum(x * y)) / sigma2 / precision
        ...     beta = center + rng.standard_normal() / np.sqrt(precision)
        ...     resid = y - x * beta
        ...     sigma2 = float(_draw_inverse_wishart(scale + resid.T @ resid, df + 30, rng)[0, 0])
        ...     if sweep >= 500:
        ...         kept_beta.append([[beta]])
        ...         kept_sigma.append([[sigma2]])
        >>> value, error = _chib_independent_normal_wishart(
        ...     y, x, np.array(kept_beta), np.array(kept_sigma),
        ...     prior_mean=np.zeros((1, 1)), prior_variance=np.full((1, 1), 4.0),
        ...     prior_scale=scale, prior_df=df,
        ... )
        >>> bool(np.isfinite(value)), bool(error < 0.01)
        (True, True)
    """
    n, k = target.shape
    width = design.shape[1]
    beta_star = beta_draws.mean(axis=0)
    sigma_star = sigma_draws.mean(axis=0)
    sigma_star = 0.5 * (sigma_star + sigma_star.T)
    try:
        chol_star = np.linalg.cholesky(sigma_star)
    except np.linalg.LinAlgError as error:
        raise NumericalError("The posterior mean covariance is not positive definite.") from error
    log_det_star = 2.0 * float(np.log(np.diag(chol_star)).sum())
    sigma_star_inv = np.linalg.inv(sigma_star)
    # Likelihood at the point.
    resid = target - design @ beta_star
    loglik = -0.5 * n * (k * _LOG_2PI + log_det_star) - 0.5 * float(
        np.trace(sigma_star_inv @ (resid.T @ resid))
    )
    # Prior ordinates.
    log_prior_beta = float(
        np.sum(norm.logpdf(beta_star, loc=prior_mean, scale=np.sqrt(prior_variance)))
    )
    log_prior_sigma = float(invwishart.logpdf(sigma_star, df=prior_df, scale=prior_scale))
    # pi(Sigma* | y): average of the inverse-Wishart conditional over beta draws.
    log_terms = np.empty(beta_draws.shape[0])
    for s, beta in enumerate(beta_draws):
        resid_s = target - design @ beta
        log_terms[s] = invwishart.logpdf(
            sigma_star, df=prior_df + n, scale=prior_scale + resid_s.T @ resid_s
        )
    log_sigma_ordinate, mcse = _log_mean_mcse(log_terms)
    # pi(beta* | Sigma*, y): exact Gaussian conditional.
    gram = design.T @ design
    moment = design.T @ target
    precision_vector = (1.0 / prior_variance).T.ravel()
    big = np.kron(sigma_star_inv, gram)
    big[np.diag_indices_from(big)] += precision_vector
    rhs = (sigma_star_inv @ moment.T).ravel() + precision_vector * prior_mean.T.ravel()
    try:
        chol_big = np.linalg.cholesky(big)
    except np.linalg.LinAlgError as error:
        raise NumericalError("The coefficient conditional is not positive definite.") from error
    conditional_mean = np.linalg.solve(big, rhs)
    deviation = beta_star.T.ravel() - conditional_mean
    quad = float(deviation @ (big @ deviation))
    log_det_big = 2.0 * float(np.log(np.diag(chol_big)).sum())
    log_beta_ordinate = 0.5 * log_det_big - 0.5 * k * width * _LOG_2PI - 0.5 * quad
    log_ml = loglik + log_prior_beta + log_prior_sigma - log_sigma_ordinate - log_beta_ordinate
    return float(log_ml), float(mcse)


def _autocovariance(chains: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Biased sample autocovariance of every chain, all lags, via the FFT.

    .. math::

       \hat\gamma_c(k) = \frac{1}{N} \sum_{t=1}^{N-k}
       (x_{c,t} - \bar x_c)(x_{c,t+k} - \bar x_c),
       \qquad k = 0, \dots, N - 1 .

    The divisor is :math:`N` at every lag, not :math:`N - k`: the biased
    estimate is the one whose sequence is positive semi-definite, which
    the truncation rules of the effective sample size rely on. The
    transform is zero-padded to a power of two at least twice the chain
    length, so the circular convolution does not wrap.

    Args:
        chains: ``(M, N)`` draws, one chain per row.

    Returns:
        ``(M, N)`` autocovariances, lag zero first. Lag zero is the
        variance with divisor :math:`N`.

    See Also:
        * :func:`_effective_sample_size` -- the only caller.

    Example:
        >>> import numpy as np
        >>> acov = _autocovariance(np.array([[1.0, -1.0, 1.0, -1.0]]))
        >>> [round(float(v), 2) for v in acov[0]]
        [1.0, -0.75, 0.5, -0.25]
    """
    n_draws = chains.shape[1]
    n_fft = 1 << int(2 * n_draws - 1).bit_length()
    centered = chains - chains.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(spectrum * np.conj(spectrum), n=n_fft, axis=1)[:, :n_draws]
    return np.asarray(acov / n_draws, dtype=np.float64)


def _potential_scale_reduction(chains: npt.NDArray[np.float64]) -> float:
    r"""Classical R-hat over already split (and possibly transformed) chains.

    .. math::

       \hat R = \sqrt{\frac{\widehat{\operatorname{var}}^{+}}{W}},
       \qquad
       \widehat{\operatorname{var}}^{+} = \frac{N - 1}{N}\, W
       + \frac{B}{N},

    with :math:`W` the average within-chain variance and :math:`B/N` the
    variance of the chain means. If the chains have reached one
    distribution the two estimates of its variance agree and the ratio is
    near one; if they sit in different places the between-chain term
    inflates it.

    Args:
        chains: ``(M, N)`` draws, one chain per row.

    Returns:
        The ratio. ``nan`` when the chains carry no within-chain variance.

    Note:
        This is the building block, not the diagnostic to report: it
        neither splits the chains nor rank-normalizes them, so it misses a
        trend within a chain and chains that differ in scale, and it is
        undefined in effect for heavy tails. :func:`_rhat` applies both.
        With a single chain the between term is zero and the result is
        slightly below one.

    See Also:
        * :func:`_rhat` -- the rank-normalized split version with folding.

    References:
        Gelman, A., & Rubin, D. B. (1992). Inference from iterative
        simulation using multiple sequences. *Statistical Science*, 7(4),
        457-472.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> chains = rng.standard_normal((4, 500))
        >>> round(_potential_scale_reduction(chains), 1)
        1.0
        >>> bool(_potential_scale_reduction(chains + np.arange(4.0)[:, None]) > 1.5)
        True
        >>> bool(np.isnan(_potential_scale_reduction(np.ones((2, 10)))))
        True
    """
    n_chains, n_draws = chains.shape
    within = float(chains.var(axis=1, ddof=1).mean())
    if not within > 0.0:
        return float("nan")
    between = float(n_draws * chains.mean(axis=1).var(ddof=1)) if n_chains > 1 else 0.0
    var_hat = (n_draws - 1) / n_draws * within + between / n_draws
    return float(np.sqrt(var_hat / within))


def _effective_sample_size(chains: npt.NDArray[np.float64]) -> float:
    r"""Geyer initial-monotone-sequence effective sample size of ``(M, N)`` chains.

    Correlated draws carry less information than independent ones. The
    number of independent draws with the same variance for the mean is

    .. math::

       \mathrm{ESS} = \frac{M N}{\hat\tau},
       \qquad
       \hat\tau = -1 + 2 \sum_{k=0}^{K} \hat P_k,
       \qquad
       \hat P_k = \hat\rho_{2k} + \hat\rho_{2k+1},

    with :math:`\hat\tau` the integrated autocorrelation time. The pooled
    autocorrelation at each lag is

    .. math::

       \hat\rho_t = 1 - \frac{W - \overline{\hat\gamma(t)}}
       {\widehat{\operatorname{var}}^{+}},

    which uses the between-chain variance as well, so chains that
    disagree lower the estimate. Consecutive lags are summed in pairs, the
    sequence is truncated at the first non-positive pair (initial positive
    sequence) and then forced non-increasing (initial monotone sequence).
    The estimate is capped at :math:`M N \log_{10}(M N)`, since an
    antithetic chain can otherwise report more effective draws than a
    bound the estimator's precision supports.

    Args:
        chains: ``(M, N)`` draws, one chain per row, already split and
            transformed as the caller wants.

    Returns:
        The effective number of draws. ``nan`` for chains without
        variance.

    Note:
        For negatively correlated draws the size exceeds the number of
        draws, which is correct: their mean is more precise than an
        independent sample's. When the estimated autocorrelation time is
        not positive, which happens for strongly antithetic chains, the
        total number of draws is returned in its place.

    See Also:
        * :func:`_autocovariance` -- the autocovariances.
        * :func:`_ess_bulk`, :func:`_ess_tail` and :func:`_ess_mean` --
          the three sizes computed with it.
        * :func:`_geweke` -- which uses it for a long-run variance.

    References:
        Geyer, C. J. (1992). Practical Markov chain Monte Carlo.
        *Statistical Science*, 7(4), 473-483.

        Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner,
        P.-C. (2021). Rank-normalization, folding, and localization: An
        improved :math:`\widehat{R}` for assessing convergence of MCMC.
        *Bayesian Analysis*, 16(2), 667-718.

    Example:
        Independent draws are worth about one each; an AR(1) chain with
        coefficient 0.9 is worth about :math:`(1 - 0.9)/(1 + 0.9)` each:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> ess = _effective_sample_size(rng.standard_normal((2, 1000)))
        >>> 1400 < ess < 2600
        True
        >>> shocks = rng.standard_normal((2, 20000))
        >>> chain = np.empty_like(shocks)
        >>> chain[:, 0] = shocks[:, 0]
        >>> for t in range(1, 20000):
        ...     chain[:, t] = 0.9 * chain[:, t - 1] + shocks[:, t]
        >>> bool(abs(_effective_sample_size(chain) / 40000 - 0.1 / 1.9) < 0.02)
        True
    """
    n_chains, n_draws = chains.shape
    acov = _autocovariance(chains)
    chain_var = acov[:, 0] * n_draws / (n_draws - 1)
    within = float(chain_var.mean())
    var_hat = within * (n_draws - 1) / n_draws
    if n_chains > 1:
        var_hat += float(chains.mean(axis=1).var(ddof=1))
    if not var_hat > 0.0:
        return float("nan")
    rho = 1.0 - (within - acov.mean(axis=0)) / var_hat
    n_pairs = n_draws // 2
    pairs = rho[: 2 * n_pairs].reshape(n_pairs, 2).sum(axis=1)
    negative = np.flatnonzero(pairs <= 0.0)
    cutoff = int(negative[0]) if negative.size else n_pairs
    tau = 1.0 if cutoff == 0 else -1.0 + 2.0 * float(np.minimum.accumulate(pairs[:cutoff]).sum())
    total = n_chains * n_draws
    ess = total / tau if tau > 0.0 else float(total)
    return float(min(ess, total * np.log10(total)))


def _rhat(draws: npt.ArrayLike) -> float:
    r"""Rank-normalized split-R-hat with folding.

    Each chain is split in half, so a chain that is still moving is caught
    by its own two halves; the draws are replaced by the normal scores of
    their pooled ranks, so the statistic exists for any posterior, heavy
    tails included; and the computation is repeated on the folded draws
    :math:`|\theta - \operatorname{med}(\theta)|`, which turns a
    difference in scale between chains into a difference in location that
    the statistic can see. The result is the larger of the two.

    Args:
        draws: ``(N,)`` or ``(C, N)`` kept draws of one quantity.

    Returns:
        The larger of the rank-normalized R-hat and the folded
        rank-normalized R-hat; ``nan`` for a constant chain.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If a chain has fewer draws than the minimum.
        NumericalError: If a draw is not finite.

    Note:
        Values above about 1.01 are the usual sign that the chains have
        not mixed. A single chain is still informative, through the
        comparison of its halves, but cannot reveal a mode it never
        visited.

    See Also:
        * :func:`_potential_scale_reduction` -- the statistic applied to
          the transformed chains.
        * :func:`~cultivars_engine._core._transforms._split_chains` and
          :func:`~cultivars_engine._core._transforms._rank_normalize` --
          the two transforms.
        * :func:`_ess_bulk` and :func:`_ess_tail` -- the companion sizes.
        * :func:`~cultivars.bayes.chains.rhat` -- the public function.

    References:
        Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner,
        P.-C. (2021). Rank-normalization, folding, and localization: An
        improved :math:`\widehat{R}` for assessing convergence of MCMC.
        *Bayesian Analysis*, 16(2), 667-718.

    Example:
        Two chains from one distribution, two that differ in location,
        and two that differ only in scale, which the folded statistic
        catches:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> mixed = rng.standard_normal((2, 400))
        >>> _rhat(mixed) < 1.02
        True
        >>> apart = np.stack([mixed[0], mixed[1] + 5.0])
        >>> _rhat(apart) > 1.5
        True
        >>> spread = np.stack([mixed[0], 5.0 * mixed[1]])
        >>> _rhat(spread) > 1.1
        True
    """
    chains = _as_chains(draws)
    split = _split_chains(chains)
    plain = _potential_scale_reduction(_rank_normalize(split))
    folded = _potential_scale_reduction(_rank_normalize(np.abs(split - np.median(chains))))
    if np.isnan(plain) or np.isnan(folded):
        return float("nan")
    return max(plain, folded)


def _ess_bulk(draws: npt.ArrayLike) -> float:
    r"""Bulk effective sample size on the rank-normalized split chains.

    The effective sample size of the normal scores of the draws' ranks.
    It measures how well the centre of the posterior, its mean and
    median, is determined, and because ranks are used it is defined for
    posteriors without a finite variance and unchanged by a monotone
    transformation of the parameter.

    Args:
        draws: ``(N,)`` or ``(C, N)`` kept draws of one quantity.

    Returns:
        Effective draws for estimating central posterior quantities;
        ``nan`` for a constant chain.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If a chain has fewer draws than the minimum.
        NumericalError: If a draw is not finite.

    Note:
        A common working rule is at least 100 effective draws per chain
        before R-hat and the posterior summaries are trusted.

    See Also:
        * :func:`_ess_tail` -- the size for interval end points.
        * :func:`_ess_mean` -- the size on the raw draws, for the standard
          error of the mean.
        * :func:`_effective_sample_size` -- the estimator.
        * :func:`~cultivars.bayes.chains.ess_bulk` -- the public function.

    References:
        Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner,
        P.-C. (2021). Rank-normalization, folding, and localization: An
        improved :math:`\widehat{R}` for assessing convergence of MCMC.
        *Bayesian Analysis*, 16(2), 667-718.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(1)
        >>> x = rng.standard_normal(2000)
        >>> 1400 < _ess_bulk(x) < 2600
        True
        >>> sticky = np.repeat(x[:200], 10)
        >>> _ess_bulk(sticky) < 400
        True
    """
    return _effective_sample_size(_rank_normalize(_split_chains(_as_chains(draws))))


def _ess_tail(draws: npt.ArrayLike) -> float:
    r"""Tail effective sample size: the lesser of the 5% and 95% quantile sizes.

    Each is the effective sample size of the indicator that a draw lies
    below the corresponding pooled quantile,
    :math:`\mathbf{1}\{\theta \le \hat q_{0.05}\}` and
    :math:`\mathbf{1}\{\theta \le \hat q_{0.95}\}`, which is the quantity
    whose Monte Carlo error governs a credible-interval endpoint. A chain
    can explore the centre of a posterior well and visit its tails
    rarely, so this size is often the smaller one and the one that limits
    how far out an interval can be read.

    Args:
        draws: ``(N,)`` or ``(C, N)`` kept draws of one quantity.

    Returns:
        Effective draws for the interval endpoints; ``nan`` for a constant
        chain.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If a chain has fewer draws than the minimum.
        NumericalError: If a draw is not finite.

    Note:
        The two levels are fixed at 5% and 95%. An interval read further
        out, at 0.5% say, has a smaller effective size than this number
        reports.

    See Also:
        * :func:`_ess_bulk` -- the size for central quantities.
        * :func:`_effective_sample_size` -- the estimator.
        * :func:`~cultivars.bayes.chains.ess_tail` -- the public function.

    References:
        Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner,
        P.-C. (2021). Rank-normalization, folding, and localization: An
        improved :math:`\widehat{R}` for assessing convergence of MCMC.
        *Bayesian Analysis*, 16(2), 667-718.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(2)
        >>> 900 < _ess_tail(rng.standard_normal(2000)) < 2600
        True
    """
    chains = _as_chains(draws)
    lower, upper = np.quantile(chains, [0.05, 0.95])
    sizes = [
        _effective_sample_size(_split_chains((chains <= q).astype(np.float64)))
        for q in (lower, upper)
    ]
    if any(np.isnan(s) for s in sizes):
        return float("nan")
    return float(min(sizes))


def _ess_mean(draws: npt.ArrayLike) -> float:
    r"""Effective sample size for the posterior mean, on the raw split chains.

    This is the untransformed size that enters the Monte Carlo standard
    error of the mean, :math:`\operatorname{sd}/\sqrt{\mathrm{ESS}}`; the
    rank-normalized bulk size is the one to read for a convergence
    verdict. The two agree for a posterior that is close to Gaussian and
    part company for heavy tails, where the raw size is itself poorly
    estimated.

    Args:
        draws: ``(N,)`` or ``(C, N)`` draws of one quantity. Besides
            posterior draws, the evidence estimators pass sequences of
            importance ratios.

    Returns:
        Effective draws for the mean; ``nan`` for a constant sequence.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If a chain has fewer draws than the minimum.
        NumericalError: If a draw is not finite.

    See Also:
        * :func:`_mcse_mean` -- the standard error built on it.
        * :func:`_ess_bulk` -- the rank-normalized size.
        * :func:`_log_mean_mcse`, :func:`_bridge_sampling` and
          :func:`_modified_harmonic_mean` -- which use it for the error of
          an average of ratios.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(3)
        >>> 1400 < _ess_mean(rng.standard_normal(2000)) < 2600
        True
    """
    return _effective_sample_size(_split_chains(_as_chains(draws)))


def _mcse_mean(draws: npt.ArrayLike) -> float:
    r"""Monte Carlo standard error of the posterior mean.

    .. math::

       \mathrm{MCSE} = \frac{s}{\sqrt{\mathrm{ESS}_{\text{mean}}}},

    with the standard deviation :math:`s` pooled across chains. It is the
    simulation error of the reported posterior mean: how much the number
    would move if the sampler were run again. It says nothing about
    posterior uncertainty, which is :math:`s` itself.

    Args:
        draws: ``(N,)`` or ``(C, N)`` kept draws of one quantity.

    Returns:
        The standard error; ``nan`` for a constant chain.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If a chain has fewer draws than the minimum.
        NumericalError: If a draw is not finite.

    Note:
        A posterior mean is worth reporting to the digit at which this
        error starts to matter and no further.

    See Also:
        * :func:`_ess_mean` -- the effective size.
        * :func:`~cultivars.bayes.chains.mcse` -- the public function.

    Example:
        Ten thousand independent standard normal draws determine their
        mean to about 0.01:

        >>> import numpy as np
        >>> rng = np.random.default_rng(4)
        >>> error = _mcse_mean(rng.standard_normal(10_000))
        >>> round(error, 1), bool(abs(error - 0.01) < 0.002)
        (0.0, True)
    """
    chains = _as_chains(draws)
    ess = _ess_mean(chains)
    if np.isnan(ess):
        return float("nan")
    return float(chains.std(ddof=1) / np.sqrt(ess))


def _geweke(
    draws: npt.ArrayLike, *, first: float = 0.1, last: float = 0.5
) -> npt.NDArray[np.float64]:
    r"""Geweke's early-versus-late mean-difference score, one per chain.

    .. math::

       z = \frac{\bar\theta_A - \bar\theta_B}
       {\sqrt{\hat S_A / n_A + \hat S_B / n_B}},

    with :math:`A` the first and :math:`B` the last part of a chain. If
    the chain was stationary throughout, the two means estimate the same
    quantity and :math:`z` is approximately standard normal; a large value
    says the chain was still drifting when the early part was drawn. The
    long-run variance of each segment, :math:`\hat S / n`, is its sample
    variance divided by its effective sample size, so no spectral window
    is tuned separately.

    Args:
        draws: ``(N,)`` or ``(C, N)`` kept draws of one quantity.
        first: Fraction of each chain forming the early segment.
        last: Fraction of each chain forming the late segment.

    Returns:
        ``(C,)`` z-scores, ``nan`` where a segment is constant.

    Raises:
        DimensionError: If ``draws`` is not one- or two-dimensional.
        SpecificationError: If the fractions are not positive, overlap, or
            leave a segment too short to estimate an autocorrelation, or a
            chain has too few draws.
        NumericalError: If a draw is not finite.

    Note:
        The score is computed chain by chain and uses no between-chain
        information, so it complements R-hat and does not replace it. With
        many parameters some scores exceed two by chance; the pattern
        across parameters matters more than any one value.

    See Also:
        * :func:`_effective_sample_size` -- the long-run variance of each
          segment.
        * :func:`_rhat` -- the between-chain diagnostic.
        * :func:`~cultivars.bayes.chains.geweke` -- the public function.

    References:
        Geweke, J. (1992). Evaluating the accuracy of sampling-based
        approaches to the calculation of posterior moments. In J. M.
        Bernardo, J. O. Berger, A. P. Dawid, & A. F. M. Smith (Eds.),
        *Bayesian Statistics 4* (pp. 169-193). Oxford University Press.

    Example:
        Stationary chains score like standard normals; a chain with a
        trend does not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(5)
        >>> z = _geweke(rng.standard_normal((3, 1000)))
        >>> z.shape
        (3,)
        >>> bool(np.all(np.abs(z) < 4.0))
        True
        >>> drifting = np.linspace(0.0, 3.0, 1000) + rng.standard_normal(1000)
        >>> bool(abs(_geweke(drifting)[0]) > 4.0)
        True
        >>> _geweke(rng.standard_normal(1000), first=0.6, last=0.5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: first and last must be positive ...
    """
    if not (first > 0.0 and last > 0.0 and first + last <= 1.0):
        raise SpecificationError(
            f"first and last must be positive fractions summing to at most 1; got {first}, {last}."
        )
    chains = _as_chains(draws)
    n_draws = chains.shape[1]
    n_first = int(first * n_draws)
    n_last = int(last * n_draws)
    if min(n_first, n_last) < _MIN_CHAIN_DRAWS:
        raise SpecificationError(
            f"Geweke segments need at least {_MIN_CHAIN_DRAWS} draws each; got {n_first} "
            f"and {n_last} from {n_draws} draws."
        )
    scores = np.empty(chains.shape[0], dtype=np.float64)
    for c in range(chains.shape[0]):
        early = chains[c, :n_first]
        late = chains[c, n_draws - n_last :]
        variances = []
        for segment in (early, late):
            ess = _effective_sample_size(segment[None, :])
            variances.append(float("nan") if np.isnan(ess) else segment.var(ddof=1) / ess)
        denominator = float(np.sqrt(variances[0] + variances[1]))
        scores[c] = (
            float("nan") if not denominator > 0.0 else (early.mean() - late.mean()) / denominator
        )
    return scores


def _log_mean_mcse(log_terms: npt.NDArray[np.float64]) -> tuple[float, float]:
    r"""Log of the mean of ``exp(log_terms)`` and its Monte Carlo standard error.

    A posterior ordinate is estimated as an average of conditional
    densities, :math:`\hat\pi = S^{-1} \sum_s \pi_s`, whose terms are
    available in logs and can differ by hundreds of units. The mean is
    formed after subtracting the largest term, so nothing underflows, and
    the standard error of its log follows by the delta method,

    .. math::

       \operatorname{se}(\log \hat\pi) \approx
       \frac{\operatorname{sd}(\pi_s)}{\hat\pi\, \sqrt{\mathrm{ESS}}} .

    The error uses the effective sample size of the term sequence, so a
    correlated chain of terms is not reported as if independent.

    Args:
        log_terms: ``(S,)`` logs of the terms being averaged.

    Returns:
        ``(log_mean, mcse)``.

    Note:
        With fewer than eight terms the error is ``nan``, since no
        effective sample size can be estimated. With constant terms it is
        reported as zero. When a few terms dominate the average, the error
        is itself unreliable and understates the uncertainty.

    See Also:
        * :func:`_chib_independent_normal_wishart` -- which averages a
          conditional ordinate with it.
        * :func:`_ess_mean` -- the effective size.

    Example:
        >>> import numpy as np
        >>> value, error = _log_mean_mcse(np.log(np.full(1000, 2.0)))
        >>> round(value, 6), error
        (0.693147, 0.0)

        For standard normal log terms the mean of the exponentials is
        :math:`e^{1/2}`:

        >>> value, error = _log_mean_mcse(np.random.default_rng(0).standard_normal(4000))
        >>> bool(abs(value - 0.5) < 4.0 * error), bool(error < 0.05)
        (True, True)
    """
    n = log_terms.shape[0]
    shift = float(log_terms.max())
    ratios = np.exp(log_terms - shift)
    mean = float(ratios.mean())
    log_mean = shift + float(np.log(mean))
    if n < 8:
        return log_mean, float("nan")
    ess = _ess_mean(ratios)
    if np.isnan(ess) or not ess > 0.0:
        return log_mean, 0.0
    error = float(ratios.std(ddof=1) / (mean * np.sqrt(ess)))
    return log_mean, error


def _stacking_weights(
    log_density: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], float]:
    r"""Log-score-optimal simplex weights over models' held-out predictive densities.

    .. math::

       \hat w = \arg\max_{w \in \Delta^{M-1}}\;
       \sum_{t=1}^{T} \log \sum_{m=1}^{M} w_m\, e^{l_{tm}},

    with :math:`l_{tm}` the log predictive density of model :math:`m` at
    origin :math:`t` (Yao, Vehtari, Simpson, and Gelman, 2018): the
    weights of the mixture of predictive densities that would have scored
    best on the evaluation origins. Unlike posterior model probabilities,
    the weights do not assume that one of the models is true, and they do
    not collapse onto a single model as the sample grows unless that model
    predicts best everywhere. The objective is concave in :math:`w`; it is
    optimized through the softmax map from :math:`M - 1` free coordinates,
    whose stationary point is the simplex optimum.

    Args:
        log_density: ``(T, M)`` log predictive densities, one row per
            origin and one column per model.

    Returns:
        ``(weights, score)``: the ``(M,)`` weights and the maximized mean
        log score per origin.

    Raises:
        NumericalError: If the optimizer fails.

    Note:
        A weight of exactly zero is a point at infinity of the softmax, so
        a model that should be excluded comes back with a very small
        positive weight. Models with identical columns share their weight
        equally, which is one of a continuum of optima. Failure is
        reported only when the optimizer both signals it and returns a
        non-finite objective; a run that stops early with a finite value
        is returned as it stands. The score is in-sample for the weights
        and therefore optimistic.

    See Also:
        * :func:`~cultivars_engine._core._validators._validate_log_density_matrix`
          -- the check on the input.
        * :func:`~cultivars_engine._core._samplers._mix_predictive_paths`
          -- which draws from the mixture the weights define.
        * :func:`~cultivars.bayes.combination.stacking` -- the public
          function.

    References:
        Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). Using
        stacking to average Bayesian predictive distributions. *Bayesian
        Analysis*, 13(3), 917-1007.

        Geweke, J., & Amisano, G. (2011). Optimal prediction pools. *Journal
        of Econometrics*, 164(1), 130-141.

    Example:
        A model that is worse at every origin gets no weight; two models
        that are each right for part of the sample share it in proportion:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> better = -0.5 * rng.standard_normal(200) ** 2
        >>> worse = better - 2.0
        >>> weights, score = _stacking_weights(np.column_stack([better, worse]))
        >>> round(float(weights[0]), 2)
        1.0
        >>> y = np.r_[rng.standard_normal(300), 4.0 + rng.standard_normal(200)]
        >>> densities = np.column_stack([-0.5 * y**2, -0.5 * (y - 4.0) ** 2])
        >>> densities -= 0.5 * np.log(2.0 * np.pi)
        >>> weights, score = _stacking_weights(densities)
        >>> bool(abs(weights[0] - 0.6) < 0.05), round(float(weights.sum()), 10)
        (True, 1.0)
        >>> bool(np.isclose(score, np.log(np.exp(densities) @ weights).mean()))
        True
    """
    n_origins, n_models = log_density.shape
    shift = log_density.max(axis=1, keepdims=True)
    scaled = np.exp(log_density - shift)

    def objective(free: npt.NDArray[np.float64]) -> float:
        """Negative log score of the mixture whose weights are the softmax of ``free``."""
        z = np.concatenate([free, [0.0]])
        weights = np.exp(z - z.max())
        weights /= weights.sum()
        mixture = scaled @ weights
        return -float(np.sum(np.log(np.maximum(mixture, 1e-300))))

    solution = minimize(objective, np.zeros(n_models - 1), method="L-BFGS-B")
    if not solution.success and not np.isfinite(solution.fun):
        raise NumericalError(f"Stacking weight optimization failed: {solution.message}")
    z = np.concatenate([solution.x, [0.0]])
    weights = np.exp(z - z.max())
    weights /= weights.sum()
    score = float(-(solution.fun) / n_origins + shift.mean())
    return np.asarray(weights, dtype=np.float64), score


def _standardized(panel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Each column centered and scaled to unit variance.

    .. math::

       z_{tj} = \frac{x_{tj} - \bar x_j}{s_j},
       \qquad s_j^2 = \frac{1}{n} \sum_t (x_{tj} - \bar x_j)^2 .

    A constant column becomes ``nan``. Every shape statistic is computed
    on this scale so that a prior replication wandering to ``1e80`` does
    not overflow its fourth power.

    Args:
        panel: ``(n, k)`` data, one column per variable.

    Returns:
        The ``(n, k)`` standardized panel.

    Note:
        The scale has divisor :math:`n`, so the standardized columns have
        mean square exactly one. This is the helper of the discrepancy
        statistics; the transform that keeps the location and scale for
        inversion is
        :func:`~cultivars_engine._core._transforms._standardize`.

    See Also:
        * :func:`_skewness`, :func:`_excess_kurtosis` and
          :func:`_lag_one_autocorrelation` -- the statistics computed on
          it.

    Example:
        >>> import numpy as np
        >>> panel = np.column_stack([np.arange(6.0), np.ones(6)])
        >>> z = _standardized(panel)
        >>> bool(np.isclose((z[:, 0] ** 2).mean(), 1.0)), bool(np.isnan(z[:, 1]).all())
        (True, True)
    """
    centered = panel - panel.mean(axis=0)
    scale = np.sqrt((centered**2).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(scale > 0.0, centered / scale, np.nan), dtype=np.float64)


def _lag_one_autocorrelation(panel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Lag-one autocorrelation of each column of an ``(n, k)`` panel.

    .. math::

       \hat\rho_1 = \frac{1}{n} \sum_{t=2}^{n} z_t z_{t-1},

    on the standardized columns. As a discrepancy statistic it asks
    whether a model reproduces the persistence of the data; applied to
    squared standardized values it asks the same of volatility clustering.

    Args:
        panel: ``(n, k)`` data, one column per variable.

    Returns:
        ``(k,)`` autocorrelations; ``nan`` for a constant column.

    See Also:
        * :func:`_standardized` -- the scale it is computed on.
        * :data:`_DISCREPANCIES` -- where it is registered as ``acf1``
          and, on squares, as ``arch1``.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = np.zeros(5000)
        >>> for t in range(1, 5000):
        ...     x[t] = 0.6 * x[t - 1] + rng.standard_normal()
        >>> bool(abs(_lag_one_autocorrelation(x[:, None])[0] - 0.6) < 0.05)
        True
    """
    z = _standardized(panel)
    return np.asarray((z[1:] * z[:-1]).sum(axis=0) / z.shape[0])


def _excess_kurtosis(panel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Excess kurtosis of each column of an ``(n, k)`` panel.

    .. math::

       \hat\kappa = \frac{1}{n} \sum_t z_t^4 - 3,

    on the standardized columns: zero for a normal distribution, positive
    for tails heavier than normal. As a discrepancy statistic it asks
    whether a model generates outliers as often as the data contain them.

    Args:
        panel: ``(n, k)`` data, one column per variable.

    Returns:
        ``(k,)`` excess kurtoses; ``nan`` for a constant column.

    Note:
        The moment estimator, with no small-sample correction, and a
        fourth moment: one extreme observation moves it a long way.

    See Also:
        * :func:`_skewness` -- the third-moment counterpart.
        * :data:`_DISCREPANCIES` -- where it is registered as
          ``kurtosis``.

    Example:
        A Student-t with eight degrees of freedom has excess kurtosis
        :math:`6/(8 - 4)`:

        >>> import numpy as np
        >>> draws = np.random.default_rng(0).standard_t(8, (200000, 1))
        >>> bool(abs(_excess_kurtosis(draws)[0] - 1.5) < 0.2)
        True
    """
    return np.asarray((_standardized(panel) ** 4).mean(axis=0) - 3.0)


def _skewness(panel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Skewness of each column of an ``(n, k)`` panel.

    .. math::

       \hat\gamma = \frac{1}{n} \sum_t z_t^3,

    on the standardized columns: zero for a symmetric distribution,
    positive for a long right tail.

    Args:
        panel: ``(n, k)`` data, one column per variable.

    Returns:
        ``(k,)`` skewnesses; ``nan`` for a constant column.

    See Also:
        * :func:`_excess_kurtosis` -- the fourth-moment counterpart.
        * :data:`_DISCREPANCIES` -- where it is registered as
          ``skewness``.

    Example:
        An exponential distribution has skewness two:

        >>> import numpy as np
        >>> draws = np.random.default_rng(0).exponential(1.0, (200000, 1))
        >>> bool(abs(_skewness(draws)[0] - 2.0) < 0.1)
        True
    """
    return np.asarray((_standardized(panel) ** 3).mean(axis=0))


# ----------------misplaced but avoids import cycle----------------------------------------

_DISCREPANCIES: dict[str, Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]] = {
    "mean": lambda panel: np.asarray(panel.mean(axis=0)),
    "sd": lambda panel: np.asarray(panel.std(axis=0, ddof=1)),
    "min": lambda panel: np.asarray(panel.min(axis=0)),
    "max": lambda panel: np.asarray(panel.max(axis=0)),
    "skewness": _skewness,
    "kurtosis": _excess_kurtosis,
    "acf1": _lag_one_autocorrelation,
    "arch1": lambda panel: _lag_one_autocorrelation(_standardized(panel) ** 2),
}
"""Discrepancy statistics of a predictive check, by name.

Each value maps an ``(n, k)`` panel to the ``(k,)`` statistics of its
columns. ``mean``, ``sd`` (with divisor :math:`n - 1`), ``min`` and
``max`` are the sample quantities. ``skewness`` and ``kurtosis`` are
the third and the excess fourth standardized moments, from
:func:`_skewness` and :func:`_excess_kurtosis`. ``acf1`` is the
lag-one autocorrelation of :func:`_lag_one_autocorrelation`, and
``arch1`` the same autocorrelation of the squared standardized
series, the statistic that detects volatility clustering.

Note:
    The registry sits here and not with the other tables in
    :mod:`cultivars_engine._core._mappings` because its values are
    functions of this module, which that module could not import
    without a cycle.

See Also:
    * :func:`_discrepancy_statistics` -- which evaluates a selection.
    * :data:`~cultivars_engine._core._defaults._DISCREPANCY_STATISTICS`
      -- the five computed by default.
"""

_DISCREPANCY_NAMES: tuple[str, ...] = tuple(_DISCREPANCIES)
"""Every discrepancy statistic a check can compute, by name.

The keys of :data:`_DISCREPANCIES` in their order of definition:
``mean``, ``sd``, ``min``, ``max``, ``skewness``, ``kurtosis``
(excess), ``acf1`` (lag-one autocorrelation) and ``arch1`` (lag-one
autocorrelation of the squared standardized series). The public
check validates a requested name against this tuple.
"""
# ----------------------------------------------------------------------------------------


def _discrepancy_statistics(
    panel: npt.NDArray[np.float64], statistics: Sequence[str]
) -> npt.NDArray[np.float64]:
    r"""Evaluate named discrepancy statistics on one ``(n, k)`` panel.

    A predictive check compares :math:`T(y)` with :math:`T(y^{\text{rep}})`
    for statistics :math:`T` chosen to probe what a model may get wrong:
    location, spread, extremes, asymmetry, tails, persistence and
    volatility clustering. The same function is applied to the data and
    to every replication.

    Args:
        panel: The data set, one column per variable.
        statistics: Names from :data:`_DISCREPANCIES`.

    Returns:
        An ``(m, k)`` array, one row per statistic, in the order asked
        for.

    Raises:
        SpecificationError: If a name is unknown.

    Note:
        A statistic is informative only about features the model was not
        fitted to match: a model with a free mean reproduces the mean of
        the data by construction, and its p-value for ``mean`` sits near
        one half whatever else is wrong. The shape statistics are ``nan``
        for a constant column.

    See Also:
        * :data:`_DISCREPANCY_NAMES` -- the names on offer.
        * :func:`_predictive_pvalues` -- which compares the two sets of
          statistics.
        * :func:`~cultivars.bayes.checks.replication_check` -- the public
          function.

    References:
        Gelman, A., Meng, X.-L., & Stern, H. (1996). Posterior predictive
        assessment of model fitness via realized discrepancies. *Statistica
        Sinica*, 6(4), 733-760.

    Example:
        >>> import numpy as np
        >>> panel = np.column_stack([np.arange(6.0), np.ones(6)])
        >>> _discrepancy_statistics(panel, ["mean", "sd"])
        array([[2.5       , 1.        ],
               [1.87082869, 0.        ]])
        >>> _discrepancy_statistics(panel, _DISCREPANCY_NAMES).shape
        (8, 2)
        >>> _discrepancy_statistics(panel, ["mode"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: unknown discrepancy statistic(s) ...
    """
    unknown = [name for name in statistics if name not in _DISCREPANCIES]
    if unknown:
        raise SpecificationError(
            f"unknown discrepancy statistic(s) {unknown}; known: {', '.join(_DISCREPANCIES)}."
        )
    data = np.asarray(panel, dtype=np.float64)
    return np.stack([_DISCREPANCIES[name](data) for name in statistics])


def _predictive_pvalues(
    observed: npt.NDArray[np.float64], replicated: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Posterior predictive p-values with a tie correction.

    .. math::

       p = \Pr\bigl(T(y^{\text{rep}}) > T(y)\bigr)
       + \tfrac12 \Pr\bigl(T(y^{\text{rep}}) = T(y)\bigr),

    estimated by the share of replications on each side. A value near
    zero or one says the data are in a tail of what the model generates
    for that statistic; a value near one half says the model reproduces
    it.

    Args:
        observed: ``(m, k)`` statistics of the data.
        replicated: ``(R, m, k)`` statistics of the replications.

    Returns:
        ``(m, k)`` tail probabilities, ties counted as one half so that a
        statistic the model reproduces exactly reads ``0.5`` rather than
        ``1.0``. A statistic undefined on some replication is ``nan``.

    Note:
        These are not classical p-values: because the same data inform
        the posterior and the comparison, they are not uniform under a
        correct model and concentrate around one half. They are read as a
        measure of surprise, both tails matter, and no threshold has a
        frequency interpretation. The resolution is :math:`1/R`.

    See Also:
        * :func:`_discrepancy_statistics` -- which computes both inputs.
        * :class:`~cultivars.bayes.checks.PredictiveCheckTest` -- the
          record that reports them.

    References:
        Rubin, D. B. (1984). Bayesianly justifiable and relevant frequency
        calculations for the applied statistician. *Annals of Statistics*,
        12(4), 1151-1172.

        Meng, X.-L. (1994). Posterior predictive p-values. *Annals of
        Statistics*, 22(3), 1142-1160.

    Example:
        Ten replications taking the values zero to nine: two lie above
        seven and one ties with it.

        >>> import numpy as np
        >>> rep = np.arange(10.0).reshape(10, 1, 1)
        >>> float(_predictive_pvalues(np.array([[7.0]]), rep)[0, 0])
        0.25
        >>> float(_predictive_pvalues(np.array([[1.0]]), np.ones((10, 1, 1)))[0, 0])
        0.5
    """
    above = (replicated > observed[None]).mean(axis=0)
    ties = (replicated == observed[None]).mean(axis=0)
    out = np.asarray(above + 0.5 * ties, dtype=np.float64)
    undefined = ~np.all(np.isfinite(replicated), axis=0) | ~np.isfinite(observed)
    out[undefined] = np.nan
    return out


def _berkowitz_likelihood_ratio(transformed: npt.NDArray[np.float64]) -> tuple[float, int, float]:
    r"""Berkowitz's (2001) likelihood ratio on the normal-quantile transforms of PITs.

    If density forecasts are correct, their probability integral
    transforms are independent uniforms, and the normal quantiles
    :math:`z_t = \Phi^{-1}(u_t)` are independent standard normals. The
    test embeds that null in a Gaussian AR(1),

    .. math::

       z_t = \mu + \rho\, z_{t-1} + \varepsilon_t,
       \quad \varepsilon_t \sim \mathcal{N}(0, \sigma^2),
       \qquad
       H_0:\ \mu = 0,\ \rho = 0,\ \sigma^2 = 1,

    so the unrestricted model is a Gaussian AR(1) with free mean, slope,
    and variance, estimated by conditional maximum likelihood; the null
    restricts to zero mean, zero slope, unit variance -- what a
    calibrated, independent PIT series must look like on this scale. The
    statistic is :math:`2(\ell_1 - \ell_0)`, chi-squared with three
    degrees of freedom. Working on the normal scale lets a likelihood
    ratio do the work of a nonparametric uniformity test, with far more
    power in the small samples forecast evaluation has.

    Args:
        transformed: ``(T,)`` normal quantiles of the PITs.

    Returns:
        ``(statistic, df, pvalue)`` with ``df = 3``.

    Note:
        The test has power against a wrong mean, a wrong variance and
        first-order dependence, and none against departures that leave
        those three alone, a wrong shape with the right first two moments
        for one. Both likelihoods condition on the first observation, so
        :math:`T - 1` terms enter. The series must hold at least three
        values for the regression to leave a residual; a series of one
        divides by zero.

    See Also:
        * :func:`~cultivars_engine._core._scores._pit_from_draws` -- the
          transforms, clipped so that their normal quantiles are finite.
        * :class:`~cultivars.forecast.calibration.Calibration` -- which
          reports the test.

    References:
        Berkowitz, J. (2001). Testing density forecasts, with applications
        to risk management. *Journal of Business & Economic Statistics*,
        19(4), 465-474.

        Diebold, F. X., Gunther, T. A., & Tay, A. S. (1998). Evaluating
        density forecasts with applications to financial risk management.
        *International Economic Review*, 39(4), 863-883.

    Example:
        Standard normal transforms pass; a forecast that is biased by half
        a standard deviation does not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> stat, df, p = _berkowitz_likelihood_ratio(rng.standard_normal(500))
        >>> df, bool(p > 0.01)
        (3, True)
        >>> _, _, p = _berkowitz_likelihood_ratio(0.5 + rng.standard_normal(500))
        >>> bool(p < 1e-6)
        True
    """
    lagged = transformed[:-1]
    current = transformed[1:]
    count = current.shape[0]
    design = np.column_stack([np.ones(count), lagged])
    coefficients, *_ = np.linalg.lstsq(design, current, rcond=None)
    residual = current - design @ coefficients
    variance = max(float(residual @ residual) / count, 1e-12)
    llf_free = -0.5 * count * (np.log(2.0 * np.pi * variance) + 1.0)
    llf_null = -0.5 * count * np.log(2.0 * np.pi) - 0.5 * float(current @ current)
    statistic = max(2.0 * (llf_free - llf_null), 0.0)
    return float(statistic), 3, float(chi2.sf(statistic, 3))


def _bartlett_long_run_variance(centered: npt.NDArray[np.float64], horizon: int) -> float:
    r"""Long-run variance of a demeaned series, Bartlett weights to lag ``h - 1``.

    .. math::

       \hat\omega^2 = \hat\gamma_0 + 2 \sum_{j=1}^{h-1}
       \Bigl(1 - \frac{j}{h}\Bigr) \hat\gamma_j,
       \qquad
       \hat\gamma_j = \frac{1}{T} \sum_{t=j+1}^{T} z_t z_{t-j} .

    The variance an :math:`h`-step forecast-error functional needs:
    mechanically an MA(:math:`h - 1`), so autocovariances through lag
    :math:`h - 1` enter, and the Bartlett taper keeps the estimate
    positive. The variance of the sample mean is then
    :math:`\hat\omega^2 / T`.

    Args:
        centered: ``(T,)`` series with its mean removed.
        horizon: The forecast horizon :math:`h` behind the series, at
            least one.

    Returns:
        The long-run variance, floored at a tiny positive number.

    Note:
        The truncation lag is tied to the horizon and is not chosen from
        the data. That is right under the null of an optimal forecast,
        whose errors are uncorrelated beyond lag :math:`h - 1`, but the
        taper down-weights the autocovariances that are there, so the
        estimate is biased toward zero at multi-step horizons and tests
        built on it over-reject in short samples. The series is taken as
        centered and is not centered again. A horizon of one, or below,
        returns the variance alone.

    See Also:
        * :func:`_clark_west` and :func:`_forecast_encompassing` -- which
          studentize a mean with it.
        * :func:`_long_run_variance` -- the estimator with a data-driven
          bandwidth, used by the unit-root tests.
        * :class:`~cultivars.forecast.comparison.ForecastComparison` --
          which uses it for the Diebold-Mariano statistic.

    References:
        Newey, W. K., & West, K. D. (1987). A simple, positive
        semi-definite, heteroskedasticity and autocorrelation consistent
        covariance matrix. *Econometrica*, 55(3), 703-708.

        Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive
        accuracy. *Journal of Business & Economic Statistics*, 13(3),
        253-263.

    Example:
        An alternating series has variance one and a lag-one
        autocovariance of :math:`-3/4`, which at horizon two enters with
        weight one half:

        >>> import numpy as np
        >>> z = np.array([1.0, -1.0, 1.0, -1.0])
        >>> _bartlett_long_run_variance(z, 1)
        1.0
        >>> _bartlett_long_run_variance(z, 2)
        0.25
    """
    count = centered.shape[0]
    variance = float(centered @ centered) / count
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        variance += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / count
    return max(variance, 1e-300)


def _clark_west(
    realized: npt.NDArray[np.float64],
    restricted: npt.NDArray[np.float64],
    unrestricted: npt.NDArray[np.float64],
    *,
    horizon: int,
) -> tuple[float, float, float]:
    r"""Clark and West's (2007) adjusted MSPE test of a nested forecast.

    When one model nests another, the larger one estimates parameters
    that are zero under the null. Under the null that the restricted model
    is true, the unrestricted model's forecast carries estimation noise
    the restricted one does not, so its MSPE is *expected* to be larger;
    the adjustment removes that noise term, :math:`(f_r - f_u)^2`, and
    tests whether what remains,

    .. math::

       \hat d_t = e_{r,t}^2 - e_{u,t}^2 + (f_{r,t} - f_{u,t})^2,
       \qquad
       t = \frac{\bar d}{\sqrt{\hat\omega^2 / T}},

    has a positive mean, with the Bartlett long-run variance through
    ``horizon - 1`` lags and a one-sided standard normal reference.

    Args:
        realized: ``(T,)`` outcomes.
        restricted: ``(T,)`` forecasts of the nested (smaller) model.
        unrestricted: ``(T,)`` forecasts of the nesting (larger) model.
        horizon: The forecast horizon behind the series.

    Returns:
        ``(statistic, pvalue, adjusted_differential)``: the t-type
        statistic, its upper-tail p-value, and the mean of the adjusted
        loss differential.

    Note:
        The test is one-sided: the alternative is that the larger model
        predicts better, and a negative statistic is not evidence for the
        smaller one. The normal reference is an approximation that Clark
        and West show to be slightly conservative. The test is for nested
        models estimated on a rolling or recursive window; for non-nested
        forecasts the unadjusted Diebold-Mariano comparison applies.
        Identical forecasts give a statistic of zero and a p-value of one
        half.

    See Also:
        * :func:`_bartlett_long_run_variance` -- the variance.
        * :func:`_forecast_encompassing` -- the related test on the
          forecast errors.
        * :func:`~cultivars.forecast.comparison.clark_west` -- the public
          function.

    References:
        Clark, T. E., & West, K. D. (2007). Approximately normal tests for
        equal predictive accuracy in nested models. *Journal of
        Econometrics*, 138(1), 291-311.

        Clark, T. E., & McCracken, M. W. (2001). Tests of equal forecast
        accuracy and encompassing for nested models. *Journal of
        Econometrics*, 105(1), 85-110.

    Example:
        The outcome is noise. A larger model that only adds noise to a
        forecast of zero does not pass; one that carries a real signal
        does:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = rng.standard_normal(200)
        >>> stat, p, _ = _clark_west(y, np.zeros(200), 0.05 * rng.standard_normal(200), horizon=1)
        >>> bool(p > 0.05)
        True
        >>> signal = rng.standard_normal(200)
        >>> stat, p, gain = _clark_west(signal + y, np.zeros(200), signal, horizon=1)
        >>> bool(p < 0.001), bool(gain > 0.0)
        (True, True)
    """
    adjusted = (
        (realized - restricted) ** 2
        - (realized - unrestricted) ** 2
        + (restricted - unrestricted) ** 2
    )
    count = adjusted.shape[0]
    mean = float(adjusted.mean())
    variance = _bartlett_long_run_variance(adjusted - mean, horizon)
    statistic = mean / float(np.sqrt(variance / count))
    return statistic, float(norm.sf(statistic)), mean


def _stationary_bootstrap_indices(
    count: int, *, expected_block: float, rng: np.random.Generator
) -> npt.NDArray[np.intp]:
    """Politis and Romano's (1994) stationary bootstrap resampling indices.

    A resample is built from blocks of consecutive observations. Blocks
    start at uniform positions and continue with probability
    :math:`1 - 1/b`, wrapping circularly, so the block lengths are
    geometric with mean :math:`b` and the resample keeps the dependence of
    a serially correlated series up to lags of that order. Because the
    block lengths are random, the resampled series is itself stationary,
    which a bootstrap with fixed blocks is not.

    Args:
        count: Length of the series and of the resample.
        expected_block: Mean block length :math:`b`, at least one.
        rng: Random generator.

    Returns:
        ``(count,)`` indices into the series.

    Raises:
        SpecificationError: If the expected block length is below one.

    Note:
        An expected length of one is the ordinary bootstrap of independent
        observations. The right length grows with the persistence of the
        series and is the caller's choice; too short a block understates
        the variance of a persistent series. The same indices are applied
        to every column of a panel, which preserves the dependence across
        models at each origin. A count of zero raises NumPy's
        ``ValueError``.

    See Also:
        * :func:`_model_confidence_set` -- which resamples a loss panel
          with it.

    References:
        Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap.
        *Journal of the American Statistical Association*, 89(428),
        1303-1313.

    Example:
        The mean length of the runs of consecutive indices is the expected
        block length:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> idx = _stationary_bootstrap_indices(10, expected_block=3.0, rng=rng)
        >>> idx.shape, bool(idx.min() >= 0 and idx.max() < 10)
        ((10,), True)
        >>> long = _stationary_bootstrap_indices(100000, expected_block=5.0, rng=rng)
        >>> breaks = np.flatnonzero(np.diff(long) % 100000 != 1).size + 1
        >>> bool(abs(100000 / breaks - 5.0) < 0.2)
        True
        >>> _stationary_bootstrap_indices(10, expected_block=0.5, rng=rng)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: expected_block must be at least 1; got 0.5.
    """
    if expected_block < 1.0:
        raise SpecificationError(f"expected_block must be at least 1; got {expected_block}.")
    continue_probability = 1.0 - 1.0 / expected_block
    out = np.empty(count, dtype=np.intp)
    out[0] = rng.integers(count)
    continued = rng.random(count - 1) < continue_probability
    fresh = rng.integers(count, size=count - 1)
    for t in range(1, count):
        out[t] = (out[t - 1] + 1) % count if continued[t - 1] else fresh[t - 1]
    return out


def _model_confidence_set(
    losses: npt.NDArray[np.float64],
    *,
    alpha: float,
    n_bootstrap: int,
    block_length: float,
    statistic: str,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    r"""Hansen, Lunde and Nason's (2011) model confidence set, by elimination.

    The set is to models what a confidence interval is to a parameter:
    the collection that contains the best model with a stated
    probability, without assuming that any model is true. With
    :math:`d_{ij,t}` the loss differential of models :math:`i` and
    :math:`j`, the two statistics are

    .. math::

       T_R = \max_{i,j} \frac{|\bar d_{ij}|}
       {\sqrt{\widehat{\operatorname{var}}(\bar d_{ij})}},
       \qquad
       T_{\max} = \max_i \frac{\bar d_{i\cdot}}
       {\sqrt{\widehat{\operatorname{var}}(\bar d_{i\cdot})}},

    with :math:`\bar d_{i\cdot}` the mean loss of model :math:`i` less the
    average over the set. Starting from every model, the equivalence
    hypothesis :math:`\mathbb{E}[d_{ij}] = 0` for all pairs in the current
    set is tested with the range statistic (largest studentized pairwise
    differential) or the max statistic (largest studentized deviation
    from the set average), its null distribution taken from a stationary
    bootstrap of the loss panel; the worst model is eliminated and the
    test repeated until one model is left. Each model's MCS p-value is the
    running maximum of the elimination p-values up to its own, which makes
    the set at level :math:`\alpha` exactly the models with p-value at
    least :math:`\alpha`.

    Args:
        losses: ``(T, M)`` losses, one column per model, negatively
            oriented.
        alpha: Level of the set. Not used in the computation; see the
            note.
        n_bootstrap: Bootstrap replications.
        block_length: Expected block length of the stationary bootstrap.
        statistic: ``"range"`` for :math:`T_R` or ``"max"`` for
            :math:`T_{\max}`.
        rng: Random generator.

    Returns:
        ``(order, pvalues)``: the models in elimination order (the last is
        the best), and each model's MCS p-value indexed by model.

    Raises:
        SpecificationError: If the statistic is unknown or the panel is
            too small.

    Note:
        The elimination always runs to the last model and the p-values do
        not depend on ``alpha``: the argument is accepted and ignored, and
        the caller forms the set by comparing the p-values with its level.
        The model removed at each step is the one with the largest
        studentized deviation from the set average under either
        statistic. One set of bootstrap indices is drawn up front and
        reused at every step. The p-values have a resolution of
        ``1 / n_bootstrap``, and the set is only as sharp as the data: with
        few origins it keeps almost everything. Zero replications raise
        NumPy's ``ValueError``.

    See Also:
        * :func:`_stationary_bootstrap_indices` -- the resampling scheme.
        * :func:`~cultivars_engine._core._validators._validate_names` --
          the model labels.
        * :func:`~cultivars.forecast.confidence_set.model_confidence_set`
          -- the public function.

    References:
        Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model
        confidence set. *Econometrica*, 79(2), 453-497.

    Example:
        Three models, the third with a loss higher by one on average. It
        is eliminated first with a p-value near zero, and the surviving
        model has a p-value of one:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> base = rng.standard_normal((150, 3)) ** 2
        >>> base[:, 2] += 1.0
        >>> order, p = _model_confidence_set(
        ...     base, alpha=0.1, n_bootstrap=200, block_length=2.0, statistic="range", rng=rng
        ... )
        >>> int(order[0]), bool(p[2] < 0.1)
        (2, True)
        >>> float(p[order[-1]]), bool(np.all(np.diff(p[order]) >= 0.0))
        (1.0, True)
        >>> _model_confidence_set(  # doctest: +ELLIPSIS
        ...     base, alpha=0.1, n_bootstrap=200, block_length=2.0, statistic="t", rng=rng
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: statistic must be 'range' or 'max'; ...
    """
    if statistic not in ("range", "max"):
        raise SpecificationError(f"statistic must be 'range' or 'max'; got {statistic!r}.")
    count, n_models = losses.shape
    if n_models < 2:
        raise SpecificationError("a model confidence set needs at least two models.")
    if count < 2:
        raise SpecificationError("a model confidence set needs at least two evaluation origins.")
    indices = np.stack(
        [
            _stationary_bootstrap_indices(count, expected_block=block_length, rng=rng)
            for _ in range(n_bootstrap)
        ]
    )
    boot_means = losses[indices].mean(axis=1)  # (B, M)
    sample_mean = losses.mean(axis=0)  # (M,)
    remaining = list(range(n_models))
    order: list[int] = []
    elimination_p: list[float] = []
    while len(remaining) > 1:
        keep = np.array(remaining)
        mean = sample_mean[keep]
        boot = boot_means[:, keep]
        if statistic == "range":
            pair_mean = mean[:, None] - mean[None, :]
            pair_boot = boot[:, :, None] - boot[:, None, :]
            pair_var = ((pair_boot - pair_mean[None]) ** 2).mean(axis=0)
            pair_var[np.arange(len(keep)), np.arange(len(keep))] = 1.0
            scale = np.sqrt(np.maximum(pair_var, 1e-300))
            observed = float(np.abs(pair_mean / scale).max())
            simulated = np.abs((pair_boot - pair_mean[None]) / scale[None]).max(axis=(1, 2))
            deviation = (mean[:, None] - mean[None, :]).mean(axis=1)
            dev_var = ((boot - boot.mean(axis=1, keepdims=True) - deviation[None]) ** 2).mean(
                axis=0
            )
        else:
            deviation = mean - mean.mean()
            boot_dev = boot - boot.mean(axis=1, keepdims=True)
            dev_var = ((boot_dev - deviation[None]) ** 2).mean(axis=0)
            scale_dev = np.sqrt(np.maximum(dev_var, 1e-300))
            observed = float((deviation / scale_dev).max())
            simulated = ((boot_dev - deviation[None]) / scale_dev[None]).max(axis=1)
        pvalue = float((simulated >= observed).mean())
        worst = int(np.argmax(deviation / np.sqrt(np.maximum(dev_var, 1e-300))))
        order.append(int(keep[worst]))
        elimination_p.append(pvalue)
        remaining.remove(int(keep[worst]))
    order.append(remaining[0])
    elimination_p.append(1.0)
    pvalues = np.empty(n_models)
    running = 0.0
    for model, p in zip(order, elimination_p, strict=True):
        running = max(running, p)
        pvalues[model] = running
    return np.asarray(order, dtype=np.intp), pvalues


def _mincer_zarnowitz(
    realized: npt.NDArray[np.float64], forecast: npt.NDArray[np.float64], *, horizon: int
) -> tuple[float, float, float, float, float]:
    r"""Mincer and Zarnowitz's (1969) efficiency regression with a HAC Wald test.

    .. math::

       y_t = a + b f_t + u_t, \qquad H_0:\ (a, b) = (0, 1) .

    An unbiased and efficient forecast has :math:`(a, b) = (0, 1)`: the
    forecast error cannot be predicted from the forecast itself. The joint
    restriction is tested with a Wald statistic whose covariance is the
    Bartlett long-run covariance of the regressor-scaled residuals through
    ``horizon - 1`` lags with the :math:`T/(T - 2)` degrees-of-freedom
    scaling, referred to :math:`F(2, T - 2)` as :math:`W/2`. At one step
    the size is close to nominal from 100 origins on; at multi-step
    horizons the truncated kernel understates the long-run variance and
    the test over-rejects (about 13% at nominal 5% for a four-step horizon
    on 100 origins), which the caller is told.

    Args:
        realized: ``(T,)`` outcomes.
        forecast: ``(T,)`` point forecasts.
        horizon: The forecast horizon behind the series.

    Returns:
        ``(intercept, slope, statistic, pvalue, r_squared)``, the
        statistic on the chi-squared scale and the p-value from the
        :math:`F` reference.

    Raises:
        NumericalError: If the forecasts are constant or the covariance
            degenerates.

    Note:
        The :math:`R^2` is that of the regression and measures how much
        of the outcome the forecast explains; it plays no part in the
        test. Rejection says the forecast can be improved by a linear
        correction; it does not say by which model. Two origins divide by
        zero in the degrees-of-freedom scaling.

    See Also:
        * :func:`_forecast_encompassing` -- efficiency relative to a
          second forecast.
        * :func:`~cultivars_engine._core._validators._validate_aligned_series`
          -- the check on the inputs.
        * :func:`~cultivars.forecast.comparison.mincer_zarnowitz` -- the
          public function.

    References:
        Mincer, J. A., & Zarnowitz, V. (1969). The evaluation of economic
        forecasts. In J. A. Mincer (Ed.), *Economic Forecasts and
        Expectations* (pp. 3-46). NBER.

        Newey, W. K., & West, K. D. (1987). A simple, positive
        semi-definite, heteroskedasticity and autocorrelation consistent
        covariance matrix. *Econometrica*, 55(3), 703-708.

    Example:
        An efficient forecast passes; the same forecast doubled has a
        slope of one half and does not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> f = rng.standard_normal(200)
        >>> y = f + 0.5 * rng.standard_normal(200)
        >>> a, b, stat, p, r2 = _mincer_zarnowitz(y, f, horizon=1)
        >>> bool(abs(b - 1.0) < 0.15 and p > 0.05)
        True
        >>> a, b, stat, p, r2 = _mincer_zarnowitz(y, 2.0 * f, horizon=1)
        >>> bool(abs(b - 0.5) < 0.1), bool(p < 0.001)
        (True, True)
        >>> _mincer_zarnowitz(y, np.ones(200), horizon=1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the forecasts are constant; the efficiency ...
    """
    count = realized.shape[0]
    design = np.column_stack([np.ones(count), forecast])
    gram = design.T @ design
    if float(forecast.std()) <= 1e-12 * max(float(np.abs(forecast).max()), 1.0):
        raise NumericalError("the forecasts are constant; the efficiency regression is singular.")
    coefficients = np.linalg.solve(gram, design.T @ realized)
    residual = realized - design @ coefficients
    scores = design * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    inverse = np.linalg.inv(gram)
    covariance = inverse @ meat @ inverse * (count / (count - 2))
    deviation = coefficients - np.array([0.0, 1.0])
    try:
        statistic = float(deviation @ np.linalg.solve(covariance, deviation))
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the HAC covariance of the efficiency regression is singular."
        ) from error
    total = float(((realized - realized.mean()) ** 2).sum())
    r_squared = 1.0 - float(residual @ residual) / total if total > 0.0 else 0.0
    return (
        float(coefficients[0]),
        float(coefficients[1]),
        statistic,
        float(f_dist.sf(0.5 * statistic, 2, count - 2)),
        r_squared,
    )


def _forecast_encompassing(
    errors_a: npt.NDArray[np.float64], errors_b: npt.NDArray[np.float64], *, horizon: int
) -> tuple[float, float, float]:
    r"""Harvey, Leybourne and Newbold's (1998) test that forecast A encompasses B.

    Forecast A encompasses B when the optimal combination
    :math:`(1 - \lambda) f_A + \lambda f_B` puts zero weight on B, which
    is :math:`\mathbb{E}[e_A (e_A - e_B)] = 0`. The statistic is the
    Diebold-Mariano machinery on

    .. math::

       d_t = e_{A,t}\,(e_{A,t} - e_{B,t}),
       \qquad
       t = \frac{\bar d}{\sqrt{\hat\omega^2 / T}}\;
       \sqrt{\frac{T + 1 - 2h + h(h - 1)/T}{T}},

    with the Bartlett long-run variance through ``horizon - 1`` lags and
    the HLN small-sample correction, referred to a :math:`t` distribution
    with :math:`T - 1` degrees of freedom one-sided: a positive mean says
    B carries information A lacks.

    Args:
        errors_a: ``(T,)`` errors of the forecast claimed to encompass.
        errors_b: ``(T,)`` errors of the forecast claimed to be
            encompassed.
        horizon: The forecast horizon behind the series.

    Returns:
        ``(statistic, pvalue, weight)``: the corrected statistic, its
        upper-tail p-value, and the least-squares combination weight on B,

        .. math::

           \hat\lambda = \frac{\overline{e_A (e_A - e_B)}}
           {\overline{(e_A - e_B)^2}} .

    Raises:
        SpecificationError: If the two forecasts are numerically
            identical.

    Note:
        The test is not symmetric: that A encompasses B says nothing about
        whether B encompasses A, and both directions have to be run. Both
        can be rejected, in which case each forecast adds to the other and
        a combination beats either. The weight is an estimate with no
        constraint to :math:`[0, 1]`.

    See Also:
        * :func:`_bartlett_long_run_variance` -- the variance.
        * :func:`_clark_west` -- the test for nested models.
        * :func:`~cultivars.forecast.comparison.encompassing` -- the
          public function.

    References:
        Harvey, D. I., Leybourne, S. J., & Newbold, P. (1998). Tests for
        forecast encompassing. *Journal of Business & Economic
        Statistics*, 16(2), 254-259.

        Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the
        equality of prediction mean squared errors. *International Journal
        of Forecasting*, 13(2), 281-291.

    Example:
        B is A plus noise, so A encompasses B and B does not encompass A:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e_a = rng.standard_normal(200)
        >>> e_b = e_a + 0.5 * rng.standard_normal(200)
        >>> stat, p, w = _forecast_encompassing(e_a, e_b, horizon=1)
        >>> bool(p > 0.05 and abs(w) < 0.2)
        True
        >>> stat, p, w = _forecast_encompassing(e_b, e_a, horizon=1)
        >>> bool(p < 0.001 and w > 0.8)
        True
        >>> _forecast_encompassing(e_a, e_a, horizon=1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the two forecasts are numerically ...
    """
    gap = errors_a - errors_b
    if float(np.abs(gap).max()) <= 1e-14 * max(float(np.abs(errors_a).max()), 1.0):
        raise SpecificationError(
            "the two forecasts are numerically identical; encompassing is not defined."
        )
    differential = errors_a * gap
    count = differential.shape[0]
    mean = float(differential.mean())
    variance = _bartlett_long_run_variance(differential - mean, horizon)
    statistic = mean / float(np.sqrt(variance / count))
    adjust = float(np.sqrt((count + 1 - 2 * horizon + horizon * (horizon - 1) / count) / count))
    corrected = statistic * adjust
    weight = mean / float((gap**2).mean())
    return corrected, float(t_dist.sf(corrected, count - 1)), weight


def _giacomini_white(
    differential: npt.NDArray[np.float64],
    instruments: npt.NDArray[np.float64],
    *,
    horizon: int,
) -> tuple[float, float, npt.NDArray[np.float64]]:
    r"""Giacomini and White's (2006) conditional predictive ability Wald statistic.

    With :math:`d_t` the loss differential of a forecast made at origin
    :math:`t` and :math:`h_t` the :math:`q` instruments known at that
    origin, the null of equal conditional predictive ability is
    :math:`\mathbb{E}[d_t \mid \mathcal{F}_t] = 0`, which implies
    :math:`\mathbb{E}[h_t d_t] = 0`. The statistic is

    .. math::

       W = T\, \bar z^\top \hat\Omega^{-1} \bar z,
       \qquad z_t = h_t d_t,

    chi-squared with :math:`q` degrees of freedom, where
    :math:`\hat\Omega` is the uncentered sample covariance of :math:`z_t`
    at one step -- the paper's :math:`T R^2` form -- and its HAC version
    with Bartlett weights through ``horizon - 1`` lags beyond, since an
    :math:`h`-step differential is mechanically an MA(:math:`h - 1`).
    Where a Diebold-Mariano test asks which forecast was better on
    average, this one asks whether the difference can be predicted, so it
    can reject when two forecasts are equally good on average and each is
    better in identifiable circumstances.

    The OLS coefficients of :math:`d_t` on :math:`h_t` come back
    alongside: they are the paper's decision rule, whose fitted sign at a
    fresh :math:`h_t` says which forecaster to use next.

    Args:
        differential: ``(T,)`` loss differential, first minus second.
        instruments: ``(T, q)`` instruments aligned with it, each row
            known at that origin; a constant column makes the
            unconditional test a special case.
        horizon: The forecast horizon behind the differential.

    Returns:
        ``(statistic, pvalue, coefficients)``.

    Raises:
        NumericalError: If the instruments are collinear, the moment
            covariance is singular, or it is not positive definite at
            this horizon.

    Note:
        The Bartlett-weighted covariance is positive semi-definite by
        construction but can be nearly singular when the window is short
        relative to the horizon, which is what the last error reports.
        The theory covers forecasts from a rolling window of fixed length;
        with an expanding window the null is a different one. Timing is
        the caller's: row :math:`t` of the instruments must have been
        known when forecast :math:`t` was made. The instruments must be
        two-dimensional; a bare vector fails on unpacking.

    See Also:
        * :func:`_clark_west` and :func:`_forecast_encompassing` -- the
          unconditional tests.
        * :func:`~cultivars.forecast.comparison.giacomini_white` -- the
          public function.
        * :class:`~cultivars.forecast.comparison.ForecastComparison` --
          which runs it with a constant and the lagged differential.

    References:
        Giacomini, R., & White, H. (2006). Tests of conditional predictive
        ability. *Econometrica*, 74(6), 1545-1578.

    Example:
        A differential that is noise passes. One whose sign follows an
        instrument has a zero mean, so it passes the unconditional test
        with a constant alone, and fails once the instrument is included:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> d = rng.standard_normal(200)
        >>> h = np.column_stack([np.ones(199), d[:-1]])
        >>> stat, p, beta = _giacomini_white(d[1:], h, horizon=1)
        >>> bool(p > 0.05), beta.shape
        (True, (2,))
        >>> state = rng.standard_normal(200)
        >>> switching = 0.5 * state + rng.standard_normal(200)
        >>> _, p_mean, _ = _giacomini_white(switching, np.ones((200, 1)), horizon=1)
        >>> both = np.column_stack([np.ones(200), state])
        >>> _, p_conditional, rule = _giacomini_white(switching, both, horizon=1)
        >>> bool(p_mean > 0.05), bool(p_conditional < 0.001), bool(rule[1] > 0.3)
        (True, True, True)
    """
    count, q = instruments.shape
    if np.linalg.matrix_rank(instruments) < q:
        raise NumericalError(
            "the Giacomini-White instruments are collinear; drop the redundant column."
        )
    scores = instruments * differential[:, None]
    mean = scores.mean(axis=0)
    meat = scores.T @ scores / count
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        cross = scores[lag:].T @ scores[:-lag] / count
        meat += weight * (cross + cross.T)
    try:
        solved = np.linalg.solve(meat, mean)
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the conditional moment covariance is singular; the losses carry no usable "
            "variation for the Giacomini-White test."
        ) from error
    statistic = float(count * mean @ solved)
    if not np.isfinite(statistic) or statistic < 0.0:
        raise NumericalError(
            "the Giacomini-White covariance is not positive definite at this horizon; "
            "the evaluation window is too short for the Bartlett window."
        )
    coefficients = np.linalg.lstsq(instruments, differential, rcond=None)[0]
    return statistic, float(chi2.sf(statistic, q)), np.asarray(coefficients, dtype=np.float64)


def _newey_west_bandwidth(nobs: int) -> int:
    r"""Newey and West's (1994) rule-of-thumb Bartlett truncation lag.

    .. math::

       \ell = \bigl\lfloor 4\, (T / 100)^{2/9} \bigr\rfloor .

    The rate :math:`T^{2/9}` is slower than the :math:`T^{1/3}` that
    minimizes the mean squared error of a Bartlett estimate, and the rule
    looks at nothing but the sample size. It is the default of every
    Bartlett long-run variance in the module because it is reproducible
    and is what other software reports.

    Args:
        nobs: Sample size :math:`T`.

    Returns:
        The truncation lag: the highest autocovariance that receives a
        positive weight.

    Note:
        The argument is not validated. Zero gives zero and a negative
        count raises a raw ``TypeError`` from the fractional power.

    See Also:
        * :func:`_long_run_variance` -- which uses the rule when no
          bandwidth is given.
        * :func:`_andrews_bandwidth` -- the data-driven alternative.
        * :func:`~cultivars.diagnostics.unit_roots.kpss`,
          :func:`~cultivars.diagnostics.unit_roots.phillips_perron` and
          :func:`~cultivars.diagnostics.seasonality.canova_hansen` -- which
          report it as the lag count.

    References:
        Newey, W. K., & West, K. D. (1994). Automatic lag selection in
        covariance matrix estimation. *Review of Economic Studies*, 61(4),
        631-653.

    Example:
        The lag grows slowly: ten times the sample adds two lags.

        >>> _newey_west_bandwidth(100), _newey_west_bandwidth(1000)
        (4, 6)
        >>> _newey_west_bandwidth(24)
        2
    """
    return int(np.floor(4.0 * (nobs / 100.0) ** (2.0 / 9.0)))


def _schwert_max_lags(nobs: int) -> int:
    r"""Schwert's (1989) ceiling on the Dickey-Fuller augmentation.

    .. math::

       k_{\max} = \bigl\lfloor 12\, (T / 100)^{1/4} \bigr\rfloor .

    The largest augmentation a lag search starts from. It grows with the
    sample so that the autoregressive approximation to a moving-average
    error improves, and slowly enough that the regression keeps its
    degrees of freedom.

    Args:
        nobs: Sample size :math:`T`.

    Returns:
        The ceiling :math:`k_{\max}`.

    Note:
        The argument is not validated; see :func:`_newey_west_bandwidth`
        for what a non-positive count does. In a short sample the ceiling
        can exceed what the regression supports: at :math:`T = 20` it is
        eight, and a search with a constant then fails in
        :func:`_dickey_fuller_design` with a message that names seven
        lags, not the ceiling.

    See Also:
        * :func:`_resolve_dickey_fuller_lags` -- which applies it when no
          ceiling is given.
        * :func:`~cultivars.diagnostics.unit_roots.zivot_andrews` and
          :func:`~cultivars.diagnostics.seasonality.hegy` -- which apply
          it themselves.

    References:
        Schwert, G. W. (1989). Tests for unit roots: A Monte Carlo
        investigation. *Journal of Business & Economic Statistics*, 7(2),
        147-159.

    Example:
        >>> _schwert_max_lags(100), _schwert_max_lags(400)
        (12, 16)
    """
    return int(np.floor(12.0 * (nobs / 100.0) ** 0.25))


def _andrews_bandwidth(x: npt.NDArray[np.float64], kernel: str) -> float:
    r"""Andrews' (1991) automatic bandwidth from an AR(1) plug-in.

    With :math:`\hat\rho` the first-order autoregressive coefficient of
    the series, fitted without an intercept,

    .. math::

       S_T^{\mathrm{B}} = 1.1447\, \bigl(\alpha(1)\, T\bigr)^{1/3},
       \qquad
       \alpha(1) = \frac{4 \hat\rho^2}{(1 - \hat\rho)^2 (1 + \hat\rho)^2},

    for the Bartlett kernel and

    .. math::

       S_T^{\mathrm{QS}} = 1.3221\, \bigl(\alpha(2)\, T\bigr)^{1/5},
       \qquad
       \alpha(2) = \frac{4 \hat\rho^2}{(1 - \hat\rho)^4},

    for the quadratic spectral kernel. These are the bandwidths that
    minimize the asymptotic mean squared error of the long-run variance
    estimate when the series is an AR(1), with the unknown coefficient
    replaced by its estimate.

    Args:
        x: ``(T,)`` series, already demeaned.
        kernel: ``"bartlett"`` for the first formula; any other value
            takes the second.

    Returns:
        The bandwidth :math:`S_T`, a real number. It is zero for a series
        with no first-order autocorrelation.

    Note:
        :math:`\hat\rho` is clipped to :math:`[-0.97, 0.97]`, so the
        bandwidth is finite for a near-unit-root series and no longer
        informative there. The kernel name is not validated: only
        ``"bartlett"`` is compared, and :func:`_long_run_variance`, the
        one caller, asks for the quadratic spectral bandwidth alone, so
        the Bartlett formula is not used anywhere in either distribution.
        A series of zeros returns zero.

    See Also:
        * :func:`_long_run_variance` -- which calls it for the quadratic
          spectral kernel.
        * :func:`_newey_west_bandwidth` -- the rule used for the Bartlett
          kernel.

    References:
        Andrews, D. W. K. (1991). Heteroskedasticity and autocorrelation
        consistent covariance matrix estimation. *Econometrica*, 59(3),
        817-858.

    Example:
        A geometric series has :math:`\hat\rho = 1/2` exactly, hence
        :math:`\alpha(2) = 16`; a series with no autocorrelation needs no
        lags:

        >>> import numpy as np
        >>> x = 0.5 ** np.arange(10.0)
        >>> s = _andrews_bandwidth(x, "quadratic-spectral")
        >>> bool(np.isclose(s, 1.3221 * (16.0 * 10) ** 0.2))
        True
        >>> _andrews_bandwidth(np.array([1.0, 0.0, -1.0, 0.0, 1.0]), "bartlett")
        0.0
    """
    nobs = x.shape[0]
    denominator = float(x[:-1] @ x[:-1])
    rho = float(x[1:] @ x[:-1]) / denominator if denominator > 0.0 else 0.0
    rho = float(np.clip(rho, -0.97, 0.97))
    if kernel == "bartlett":
        alpha = 4.0 * rho**2 / ((1.0 - rho) ** 2 * (1.0 + rho) ** 2)
        return float(1.1447 * (alpha * nobs) ** (1.0 / 3.0))
    alpha = 4.0 * rho**2 / (1.0 - rho) ** 4
    return float(1.3221 * (alpha * nobs) ** (1.0 / 5.0))


def _long_run_variance(
    x: npt.NDArray[np.float64], *, kernel: str = "bartlett", bandwidth: float | None = None
) -> float:
    r"""Kernel estimate of the long-run variance of a demeaned series.

    .. math::

       \hat\lambda^2 = \hat\gamma_0 + 2 \sum_{j \ge 1} w_j\, \hat\gamma_j,
       \qquad
       \hat\gamma_j = \frac{1}{T} \sum_{t=j+1}^{T} x_t x_{t-j},

    which estimates :math:`\sum_{j=-\infty}^{\infty} \gamma_j`, that is
    :math:`2\pi` times the spectral density at frequency zero. The weights
    are

    .. math::

       w_j = 1 - \frac{j}{\ell + 1}, \quad j \le \lfloor \ell \rfloor
       \qquad \text{(Bartlett)},

    .. math::

       w_j = \frac{3}{z_j^2}
       \Bigl(\frac{\sin z_j}{z_j} - \cos z_j\Bigr),
       \quad z_j = \frac{6 \pi j}{5 S}
       \qquad \text{(quadratic spectral)},

    with :math:`\ell` or :math:`S` the bandwidth. The Bartlett kernel is
    Newey and West's estimator; the quadratic spectral kernel uses every
    lag, with weights that die out, and has the smaller asymptotic mean
    squared error.

    Args:
        x: ``(T,)`` series with its mean already removed.
        kernel: ``"bartlett"`` or ``"quadratic-spectral"``.
        bandwidth: Kernel bandwidth. ``None`` selects
            :func:`_newey_west_bandwidth` for the Bartlett kernel and
            :func:`_andrews_bandwidth` for the quadratic spectral.

    Returns:
        The long-run variance, floored at ``1e-300``.

    Raises:
        SpecificationError: If the kernel is unknown or the bandwidth is
            negative.

    Note:
        The series is taken as demeaned and is not centered here; a mean
        left in it enters every autocovariance and inflates the result. A
        bandwidth of zero returns the variance :math:`\hat\gamma_0` under
        either kernel. A fractional Bartlett bandwidth is used as given in
        the weights and truncated in the lag count. The quadratic spectral
        sum stops at lag :math:`20 S`, where the weights are below
        :math:`10^{-3}` in absolute value. The floor means a constant
        series returns ``1e-300`` and not zero, so a ratio built on it is
        finite and meaningless. A ``nan`` bandwidth raises a raw
        ``ValueError`` under the Bartlett kernel and an empty series a
        ``ZeroDivisionError``.

        In a persistent series both defaults understate: for an AR(1)
        with coefficient one half, whose long-run variance is four times
        the innovation variance, 20,000 observations gave 3.36 with the
        Bartlett default and 3.59 with the quadratic spectral one.

    See Also:
        * :func:`_kpss_statistic` and :func:`_phillips_perron` -- which
          scale by it.
        * :func:`_bartlett_long_run_variance` -- the horizon-tied variant
          of the forecast tests.
        * :func:`~cultivars.diagnostics.unit_roots.long_run_variance` --
          the public function, which demeans first.

    References:
        Newey, W. K., & West, K. D. (1987). A simple, positive
        semi-definite, heteroskedasticity and autocorrelation consistent
        covariance matrix. *Econometrica*, 55(3), 703-708.

        Andrews, D. W. K. (1991). Heteroskedasticity and autocorrelation
        consistent covariance matrix estimation. *Econometrica*, 59(3),
        817-858.

    Example:
        White noise has a long-run variance equal to its variance. An
        alternating series has autocovariances of alternating sign, which
        the taper turns into a value below the variance:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(4000)
        >>> bool(abs(_long_run_variance(e - e.mean()) - 1.0) < 0.15)
        True
        >>> x = np.array([1.0, -1.0, 1.0, -1.0])
        >>> _long_run_variance(x, bandwidth=0), _long_run_variance(x, bandwidth=1)
        (1.0, 0.25)
        >>> _long_run_variance(x, kernel="parzen")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: kernel must be 'bartlett' or ...
    """
    if kernel not in ("bartlett", "quadratic-spectral"):
        raise SpecificationError(
            f"kernel must be 'bartlett' or 'quadratic-spectral'; got {kernel!r}."
        )
    nobs = x.shape[0]
    if bandwidth is None:
        width = (
            float(_newey_west_bandwidth(nobs))
            if kernel == "bartlett"
            else _andrews_bandwidth(x, kernel)
        )
    else:
        width = float(bandwidth)
    if width < 0.0:
        raise SpecificationError(f"bandwidth must be non-negative; got {bandwidth}.")
    gamma0 = float(x @ x) / nobs
    total = gamma0
    max_lag = nobs - 1 if kernel == "quadratic-spectral" else int(np.floor(width))
    for lag in range(1, max_lag + 1):
        if kernel == "bartlett":
            weight = 1.0 - lag / (width + 1.0)
        else:
            if width <= 0.0:
                break
            z = 6.0 * np.pi * (lag / width) / 5.0
            weight = 3.0 / z**2 * (np.sin(z) / z - np.cos(z))
            if lag > 20 * width:
                break
        gamma = float(x[lag:] @ x[:-lag]) / nobs
        total += 2.0 * weight * gamma
    return max(total, 1e-300)


def _dickey_fuller_design(
    y: npt.NDArray[np.float64], lags: int, trend: str, *, drop: int = 0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Target and design of the augmented Dickey-Fuller regression.

    .. math::

       \Delta y_t = d_t^\top \gamma + \rho\, y_{t-1}
       + \sum_{j=1}^{k} b_j\, \Delta y_{t-j} + e_t ,

    with :math:`d_t` empty, a constant, or a constant and a linear trend.
    The columns of the design are the deterministic terms, then the
    lagged level, then the :math:`k` lagged differences in order of lag.
    The time index of the trend counts from the start of the series, so
    the first usable row carries :math:`t = \max(k, \text{drop}) + 2`.

    Args:
        y: ``(T,)`` series.
        lags: Augmentation lags :math:`k`.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        drop: Leading differences to discard when that exceeds ``lags``,
            so that fits with different ``lags`` share one sample.

    Returns:
        ``(target, design)``: the differences
        :math:`\Delta y_t`, of length :math:`T - 1 - \max(k, \text{drop})`,
        and the matching design with the lagged level in column ``0``,
        ``1`` or ``2`` for the three trends.

    Raises:
        SpecificationError: If fewer than three degrees of freedom would
            remain, or the trend code is unknown.

    Note:
        The error message for a short sample names ``lags`` even when it
        is ``drop`` that exhausts the sample. A negative ``lags`` is not
        refused and builds the regression without augmentation.

    See Also:
        * :func:`_dickey_fuller_regression` -- which fits it.
        * :func:`_select_dickey_fuller_lags` -- which uses ``drop`` to
          compare lag lengths on one sample.
        * :func:`~cultivars_engine._core._matrices._deterministic_columns`
          -- the deterministic block.

    Example:
        Nine observations leave seven rows at one lag; the first column
        is the lagged level and the second the lagged difference:

        >>> import numpy as np
        >>> y = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 29.0, 37.0])
        >>> target, design = _dickey_fuller_design(y, 1, "n")
        >>> target
        array([2., 3., 4., 5., 6., 7., 8.])
        >>> design[:3]
        array([[2., 1.],
               [4., 2.],
               [7., 3.]])
        >>> _dickey_fuller_design(y[:6], 1, "c")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the sample of 6 observations is too ...
    """
    dy = np.diff(y)
    start = max(lags, drop)
    n_eff = dy.shape[0] - start
    width = lags + 1 + (2 if trend == "ct" else 1 if trend == "c" else 0)
    if n_eff < width + 3:
        raise SpecificationError(
            f"the sample of {y.shape[0]} observations is too short for {lags} lags."
        )
    target = dy[start:]
    columns = [_deterministic_columns(trend, n_eff, start=start + 2), y[start:-1, None]]
    for j in range(1, lags + 1):
        columns.append(dy[start - j : dy.shape[0] - j, None])
    return target, np.hstack(columns)


def _dickey_fuller_regression(
    y: npt.NDArray[np.float64], lags: int, trend: str, *, drop: int = 0
) -> tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    r"""Fit the Dickey-Fuller regression and return the statistic on the level.

    .. math::

       \tau = \frac{\hat\rho}{\operatorname{se}(\hat\rho)},
       \qquad
       \operatorname{se}(\hat\rho)^2 = \hat\sigma^2
       \bigl[(X^\top X)^{-1}\bigr]_{\rho\rho},
       \qquad
       \hat\sigma^2 = \frac{\hat e^\top \hat e}{n - K},

    from the regression of :func:`_dickey_fuller_design`, with :math:`n`
    rows and :math:`K` columns. Under a unit root :math:`\rho = 0` and
    :math:`\tau` has the Dickey-Fuller law of the trend specification,
    not a Student-t law, which is why its p-value comes from
    :func:`_mackinnon_pvalue`.

    Args:
        y: ``(T,)`` series.
        lags: Augmentation lags.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        drop: Leading differences to discard; see
            :func:`_dickey_fuller_design`.

    Returns:
        ``(tau, rho, coefficients, residuals, n_eff)``: the statistic, the
        coefficient on :math:`y_{t-1}`, the full coefficient vector in the
        column order of the design, the residuals, and the number of rows.

    Raises:
        SpecificationError: If the sample is too short.
        NumericalError: If the design is rank deficient, as for a constant
            series or an exact linear trend.

    Note:
        Rejection lies in the lower tail. The augmentation is the
        caller's; too few lags leave autocorrelation that distorts the
        size, too many cost power.

    See Also:
        * :func:`_resolve_dickey_fuller_lags` -- which chooses ``lags``.
        * :func:`_mackinnon_pvalue` and :func:`_mackinnon_critical_values`
          -- the reference law.
        * :func:`_phillips_perron` -- the same regression without
          augmentation, corrected nonparametrically.
        * :func:`~cultivars.diagnostics.unit_roots.adf` and
          :func:`~cultivars.diagnostics.unit_roots.dfgls` -- the public
          tests.

    References:
        Dickey, D. A., & Fuller, W. A. (1979). Distribution of the
        estimators for autoregressive time series with a unit root.
        *Journal of the American Statistical Association*, 74(366),
        427-431.

        Said, S. E., & Dickey, D. A. (1984). Testing for unit roots in
        autoregressive-moving average models of unknown order.
        *Biometrika*, 71(3), 599-607.

    Example:
        A random walk is not rejected at the 5% point of :math:`-2.86`;
        white noise is, by a wide margin:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(400)
        >>> tau, rho, coef, resid, n_eff = _dickey_fuller_regression(np.cumsum(e), 0, "c")
        >>> bool(tau > -2.86), coef.shape, n_eff
        (True, (2,), 399)
        >>> bool(_dickey_fuller_regression(e, 0, "c")[0] < -10.0)
        True
        >>> _dickey_fuller_regression(np.ones(50), 0, "c")
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the Dickey-Fuller design is singular.
    """
    target, design = _dickey_fuller_design(y, lags, trend, drop=drop)
    n_eff, k = design.shape
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < k:
        raise NumericalError("the Dickey-Fuller design is singular.")
    resid = target - design @ coef
    sigma2 = float(resid @ resid) / (n_eff - k)
    index = 2 if trend == "ct" else 1 if trend == "c" else 0
    try:
        inverse = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError as error:
        raise NumericalError("the Dickey-Fuller design is singular.") from error
    se = float(np.sqrt(sigma2 * inverse[index, index]))
    return float(coef[index] / se), float(coef[index]), coef, resid, n_eff


def _select_dickey_fuller_lags(
    y: npt.NDArray[np.float64], max_lags: int, trend: str, method: str
) -> int:
    r"""Choose the Dickey-Fuller augmentation on a common sample.

    Every candidate :math:`k = 0, \dots, k_{\max}` is fitted on the rows
    that :math:`k_{\max}` leaves, so the criteria compare like with like.
    With :math:`\hat\sigma_k^2` the residual variance on :math:`n` rows
    and :math:`K` regressors,

    .. math::

       \mathrm{AIC}(k) = \log \hat\sigma_k^2 + \frac{2K}{n}, \qquad
       \mathrm{BIC}(k) = \log \hat\sigma_k^2 + \frac{K \log n}{n},

    .. math::

       \mathrm{MAIC}(k) = \log \hat\sigma_k^2
       + \frac{2\,(\tau_k + k)}{n},
       \qquad
       \tau_k = \frac{\hat\rho_k^2 \sum_t y_{t-1}^2}{\hat\sigma_k^2} .

    The modified criterion of Ng and Perron adds :math:`\tau_k`, which is
    large when the estimated root is far from one, and so guards against
    the short lags that the standard criteria pick when the errors have a
    negative moving-average root. ``"t-stat"`` is the general-to-specific
    rule: start at :math:`k_{\max}` and drop the last lag until its
    t-ratio exceeds 1.6449 in absolute value, the two-sided 10% point.

    Args:
        y: ``(T,)`` series.
        max_lags: Largest augmentation considered, :math:`k_{\max}`.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        method: ``"aic"``, ``"bic"``, ``"t-stat"`` or ``"maic"``.

    Returns:
        The chosen number of lags.

    Raises:
        SpecificationError: If the method is unknown, or the sample is
            too short for some candidate.

    Warning:
        Under ``"maic"`` the choice depends on the level of the series.
        :math:`\tau_k` is built from the raw lagged level, and Ng and
        Perron define it on the detrended series. With a deterministic
        term in the regression, adding a constant to ``y`` leaves every
        :math:`\hat\rho_k` and :math:`\hat\sigma_k^2` unchanged and
        multiplies :math:`\sum_t y_{t-1}^2`, so the penalty swamps the fit
        and the lag is picked by the smallest
        :math:`\hat\rho_k^2 / \hat\sigma_k^2` alone. On random walks of
        200 observations with a ceiling of twelve, adding 100 changed the
        choice in 137 samples of 200. The public DF-GLS and Ng-Perron
        tests use this method by default and call it on the raw series
        with its deterministic term. With ``trend="n"`` and a series the
        caller has detrended, the criterion is the published one.

    Note:
        In the information criteria the residual variance divides by
        :math:`n`; in the t-ratio it divides by :math:`n - K`. The
        t-ratio is compared with a normal point whatever the sample size.
        Ties keep the shorter lag.

    See Also:
        * :func:`_resolve_dickey_fuller_lags` -- the caller that supplies
          the ceiling.
        * :func:`_zivot_andrews` -- which selects once with ``"t-stat"``.
        * :func:`_select_hegy_lags` -- the seasonal counterpart.

    References:
        Ng, S., & Perron, P. (1995). Unit root tests in ARMA models with
        data-dependent methods for the selection of the truncation lag.
        *Journal of the American Statistical Association*, 90(429),
        268-281.

        Ng, S., & Perron, P. (2001). Lag length selection and the
        construction of unit root tests with good size and power.
        *Econometrica*, 69(6), 1519-1554.

    Example:
        The difference of this series is an AR(2), which the Schwarz
        criterion finds. The modified criterion gives a different answer
        for the same series moved up by 1,000:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(600)
        >>> dy = np.zeros(600)
        >>> for t in range(2, 600):
        ...     dy[t] = 0.3 * dy[t - 1] + 0.4 * dy[t - 2] + e[t]
        >>> y = np.cumsum(dy)
        >>> _select_dickey_fuller_lags(y, 8, "c", "bic")
        2
        >>> a = _select_dickey_fuller_lags(y, 8, "c", "maic")
        >>> b = _select_dickey_fuller_lags(y + 1000.0, 8, "c", "maic")
        >>> a == b
        False
        >>> _select_dickey_fuller_lags(y, 8, "c", "hq")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: method must be 'aic', 'bic', 't-stat' ...
    """
    if method not in ("aic", "bic", "t-stat", "maic"):
        raise SpecificationError(
            f"method must be 'aic', 'bic', 't-stat' or 'maic'; got {method!r}."
        )
    if method == "t-stat":
        for lags in range(max_lags, 0, -1):
            target, design = _dickey_fuller_design(y, lags, trend, drop=max_lags)
            coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
            resid = target - design @ coef
            n_eff, k = design.shape
            sigma2 = float(resid @ resid) / (n_eff - k)
            inverse = np.linalg.pinv(design.T @ design)
            t_last = abs(coef[-1]) / float(np.sqrt(sigma2 * inverse[-1, -1]))
            if t_last > 1.6449:
                return lags
        return 0
    best_lags, best_value = 0, np.inf
    for lags in range(max_lags + 1):
        target, design = _dickey_fuller_design(y, lags, trend, drop=max_lags)
        coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        n_eff, k = design.shape
        sigma2 = float(resid @ resid) / n_eff
        if method == "maic":
            index = 2 if trend == "ct" else 1 if trend == "c" else 0
            level = design[:, index]
            tau_k = float(coef[index] ** 2 * (level @ level)) / sigma2
            value = np.log(sigma2) + 2.0 * (tau_k + lags) / n_eff
        elif method == "aic":
            value = np.log(sigma2) + 2.0 * k / n_eff
        else:
            value = np.log(sigma2) + k * np.log(n_eff) / n_eff
        if value < best_value:
            best_lags, best_value = lags, value
    return best_lags


def _resolve_dickey_fuller_lags(
    y: npt.NDArray[np.float64],
    lags: int | None,
    max_lags: int | None,
    trend: str,
    method: str,
) -> tuple[int, str]:
    """The Dickey-Fuller augmentation to use, and a label saying how it was chosen.

    A fixed count is passed through. Otherwise the ceiling is the one
    given or :func:`_schwert_max_lags`, and
    :func:`_select_dickey_fuller_lags` searches below it.

    Args:
        y: ``(T,)`` series the selection runs on.
        lags: A fixed augmentation, or ``None`` to select.
        max_lags: Largest augmentation under selection; ``None`` for
            Schwert's rule.
        trend: Deterministic specification of the selection regression.
        method: Selection rule, as :func:`_select_dickey_fuller_lags`.

    Returns:
        ``(lags, label)``, the label ``"fixed"`` or
        ``"<method> (max <ceiling>)"``.

    Raises:
        SpecificationError: If a count is negative, or, under selection,
            the method is unknown or the sample too short.

    Note:
        With a fixed count neither ``method`` nor ``max_lags`` is looked
        at, so a misspelled method passes. A fractional count is truncated
        toward zero without complaint.

    See Also:
        * :func:`~cultivars.diagnostics.unit_roots.adf`,
          :func:`~cultivars.diagnostics.unit_roots.dfgls` and
          :func:`~cultivars.diagnostics.unit_roots.ng_perron` -- which
          report the label as the test's method.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = np.cumsum(rng.standard_normal(200))
        >>> _resolve_dickey_fuller_lags(y, 3, None, "c", "aic")
        (3, 'fixed')
        >>> _resolve_dickey_fuller_lags(y, None, None, "c", "bic")
        (0, 'bic (max 14)')
        >>> _resolve_dickey_fuller_lags(y, -1, None, "c", "aic")
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: lags must be non-negative; got -1.
    """
    if lags is not None:
        if lags < 0:
            raise SpecificationError(f"lags must be non-negative; got {lags}.")
        return int(lags), "fixed"
    ceiling = _schwert_max_lags(y.shape[0]) if max_lags is None else int(max_lags)
    if ceiling < 0:
        raise SpecificationError(f"max_lags must be non-negative; got {max_lags}.")
    return _select_dickey_fuller_lags(y, ceiling, trend, method), f"{method} (max {ceiling})"


def _mackinnon_pvalue(tau: float, trend: str) -> float:
    r"""MacKinnon's (1994) response-surface p-value of a Dickey-Fuller statistic.

    .. math::

       p(\tau) = \Phi\Bigl(\sum_{i} c_i\, \tau^i\Bigr),

    a polynomial in the statistic passed through the standard normal
    distribution function. Two polynomials are fitted to the simulated
    asymptotic law of each trend specification: a quadratic for the lower
    tail, where the test rejects, and a cubic for the rest. The switch
    point and the coefficients are in
    :data:`~cultivars_engine._core._mappings._MACKINNON_TAU_STAR`,
    :data:`~cultivars_engine._core._mappings._MACKINNON_TAU_SMALL` and
    :data:`~cultivars_engine._core._mappings._MACKINNON_TAU_LARGE`.

    Args:
        tau: The statistic.
        trend: ``"n"``, ``"c"`` or ``"ct"``.

    Returns:
        The lower-tail probability, ``0.0`` below the fitted range and
        ``1.0`` above it.

    Note:
        The p-value is asymptotic: it takes no sample size, while
        :func:`_mackinnon_critical_values` does, so in a short sample the
        two can disagree at the margin. The two polynomials do not meet
        exactly at the switch point; the jump is 0.004 at most, at a
        p-value far from any rejection region. An unknown trend raises a
        raw ``KeyError`` and a ``nan`` statistic returns ``nan``.

    See Also:
        * :func:`_dickey_fuller_regression` and :func:`_phillips_perron`
          -- the statistics it is applied to.
        * :func:`~cultivars.diagnostics.unit_roots.adf` and
          :func:`~cultivars.diagnostics.unit_roots.phillips_perron` -- the
          public tests that report it.

    References:
        MacKinnon, J. G. (1994). Approximate asymptotic distribution
        functions for unit-root and cointegration tests. *Journal of
        Business & Economic Statistics*, 12(2), 167-176.

    Example:
        The asymptotic 5% points of the three specifications:

        >>> [round(_mackinnon_pvalue(tau, trend), 3)
        ...  for tau, trend in ((-1.941, "n"), (-2.8615, "c"), (-3.4105, "ct"))]
        [0.05, 0.05, 0.05]
        >>> _mackinnon_pvalue(-25.0, "c"), _mackinnon_pvalue(5.0, "c")
        (0.0, 1.0)
    """
    if tau < _MACKINNON_TAU_MIN[trend]:
        return 0.0
    if tau > _MACKINNON_TAU_MAX[trend]:
        return 1.0
    coefficients = (
        _MACKINNON_TAU_SMALL[trend]
        if tau <= _MACKINNON_TAU_STAR[trend]
        else _MACKINNON_TAU_LARGE[trend]
    )
    value = sum(c * tau**i for i, c in enumerate(coefficients))
    return float(norm.cdf(value))


def _mackinnon_critical_values(trend: str, nobs: int) -> dict[str, float]:
    r"""MacKinnon's (2010) finite-sample critical values of the Dickey-Fuller law.

    .. math::

       c_\alpha(T) = \beta_\infty + \frac{\beta_1}{T}
       + \frac{\beta_2}{T^2} + \frac{\beta_3}{T^3},

    a response surface in the sample size for each of the 1%, 5% and 10%
    levels, with coefficients from
    :data:`~cultivars_engine._core._mappings._MACKINNON_CRITICAL_2010`.
    The leading term is the asymptotic critical value.

    Args:
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        nobs: Sample size :math:`T` of the regression.

    Returns:
        The critical values keyed ``"1%"``, ``"5%"`` and ``"10%"``; the
        test rejects below them.

    Note:
        The surfaces are for the regression without augmentation; with
        lags they are an approximation. An unknown trend raises a raw
        ``KeyError`` and a sample size of zero a ``ZeroDivisionError``.

    See Also:
        * :func:`_mackinnon_pvalue` -- the asymptotic p-value.
        * :data:`~cultivars_engine._core._defaults._CRITICAL_LEVELS` --
          the keys.

    References:
        MacKinnon, J. G. (2010). Critical values for cointegration tests.
        Queen's Economics Department Working Paper No. 1227.

    Example:
        The 5% value moves toward its limit of :math:`-2.8615` as the
        sample grows:

        >>> cv = _mackinnon_critical_values("c", 100)
        >>> list(cv), round(cv["5%"], 3)
        (['1%', '5%', '10%'], -2.891)
        >>> round(_mackinnon_critical_values("c", 10**6)["5%"], 4)
        -2.8615
    """
    out: dict[str, float] = {}
    for label, (b0, b1, b2, b3) in zip(
        _CRITICAL_LEVELS, _MACKINNON_CRITICAL_2010[trend], strict=True
    ):
        out[label] = float(b0 + b1 / nobs + b2 / nobs**2 + b3 / nobs**3)
    return out


def _kpss_statistic(
    y: npt.NDArray[np.float64], trend: str, *, kernel: str, bandwidth: float | None
) -> tuple[float, float]:
    r"""Kwiatkowski-Phillips-Schmidt-Shin statistic and its long-run variance.

    .. math::

       \hat\eta = \frac{1}{T^2\, \hat\lambda^2} \sum_{t=1}^{T} S_t^2,
       \qquad
       S_t = \sum_{i=1}^{t} \hat e_i ,

    with :math:`\hat e` the residuals of the series on a constant
    (``"c"``) or a constant and trend (``"ct"``) and
    :math:`\hat\lambda^2` their long-run variance. The null is
    stationarity around the deterministic term: the partial sums of
    stationary residuals stay bounded in probability after scaling, those
    of an integrated series do not, and the test rejects for large values.

    Args:
        y: ``(T,)`` series.
        trend: ``"c"`` or ``"ct"``.
        kernel: Kernel of the long-run variance, as
            :func:`_long_run_variance`.
        bandwidth: Its bandwidth, or ``None`` for the kernel's default.

    Returns:
        ``(statistic, long_run_variance)``.

    Raises:
        SpecificationError: If the trend, the kernel or the bandwidth is
            refused downstream.

    Note:
        The size depends on the bandwidth: a short one over-rejects for a
        persistent stationary series, a long one loses power. ``"n"`` is
        accepted and leaves the mean in the residuals, which the
        statistic then reads as nonstationarity; the public test offers
        only the two specifications with a table. A constant series
        returns a statistic of zero over the floored variance.

    See Also:
        * :func:`_kpss_pvalue` -- the table lookup.
        * :func:`_von_mises_draws` -- the limit law under ``"c"``.
        * :func:`~cultivars.diagnostics.unit_roots.kpss` -- the public
          test.

    References:
        Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y.
        (1992). Testing the null hypothesis of stationarity against the
        alternative of a unit root. *Journal of Econometrics*, 54(1-3),
        159-178.

    Example:
        White noise stays below the 5% point of 0.463 and a random walk
        built from it does not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(500)
        >>> stat, lrv = _kpss_statistic(e, "c", kernel="bartlett", bandwidth=None)
        >>> bool(stat < 0.463), bool(abs(lrv - 1.0) < 0.3)
        (True, True)
        >>> walk = np.cumsum(e)
        >>> bool(_kpss_statistic(walk, "c", kernel="bartlett", bandwidth=None)[0] > 0.739)
        True
    """
    nobs = y.shape[0]
    design = _deterministic_columns(trend, nobs)
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    partial = np.cumsum(resid)
    lrv = _long_run_variance(resid, kernel=kernel, bandwidth=bandwidth)
    return float(partial @ partial) / (nobs**2 * lrv), lrv


def _kpss_pvalue(statistic: float, trend: str) -> float:
    """P-value of a KPSS statistic by interpolation in the published table.

    The table of
    :data:`~cultivars_engine._core._mappings._KPSS_CRITICAL` has four
    points, at 10%, 5%, 2.5% and 1%. Between them the p-value is linear
    in the statistic; outside them it is the nearest tabulated level.

    Args:
        statistic: The statistic.
        trend: ``"c"`` or ``"ct"``.

    Returns:
        A p-value in :math:`[0.01, 0.10]`.

    Note:
        The ends are bounds, not values: ``0.10`` means "at least 10%"
        and ``0.01`` "at most 1%". Any other trend raises a raw
        ``KeyError`` and a ``nan`` statistic returns ``nan``.

    See Also:
        * :func:`_kpss_statistic` -- the statistic.
        * :func:`~cultivars.diagnostics.unit_roots.kpss` -- the public
          test.

    Example:
        >>> round(_kpss_pvalue(0.463, "c"), 2), round(_kpss_pvalue(0.146, "ct"), 2)
        (0.05, 0.05)
        >>> _kpss_pvalue(0.01, "c"), _kpss_pvalue(5.0, "c")
        (0.1, 0.01)
    """
    table = _KPSS_CRITICAL[trend]
    levels = np.array([p for p, _ in table])
    values = np.array([cv for _, cv in table])
    if statistic <= values[0]:
        return float(levels[0])
    if statistic >= values[-1]:
        return float(levels[-1])
    return float(np.interp(statistic, values, levels))


def _phillips_perron(
    y: npt.NDArray[np.float64], trend: str, *, kernel: str, bandwidth: float | None
) -> tuple[float, float, int]:
    r"""Phillips and Perron's (1988) statistic from the plain Dickey-Fuller regression.

    .. math::

       Z_t = \sqrt{\frac{\hat\gamma_0}{\hat\lambda^2}}\; \tau
       - \frac{\hat\lambda^2 - \hat\gamma_0}{2\, \hat\lambda}\,
       \frac{n \operatorname{se}(\hat\rho)}{s},

    with :math:`\tau` and :math:`\operatorname{se}(\hat\rho)` from the
    regression with no lagged differences, :math:`s^2` its residual
    variance with the degrees-of-freedom divisor,
    :math:`\hat\gamma_0` the residual variance with divisor :math:`n`,
    and :math:`\hat\lambda^2` the long-run variance of the residuals.
    The correction removes the effect of serial correlation on the law of
    :math:`\tau` without modelling it, so :math:`Z_t` has the same
    Dickey-Fuller law as an augmented statistic. With serially
    uncorrelated errors :math:`\hat\lambda^2 \approx \hat\gamma_0` and
    :math:`Z_t \approx \tau`.

    Args:
        y: ``(T,)`` series.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        kernel: Kernel of the long-run variance, as
            :func:`_long_run_variance`.
        bandwidth: Its bandwidth, or ``None`` for the kernel's default.

    Returns:
        ``(Z_t, long_run_variance, n_eff)``.

    Raises:
        SpecificationError: If the sample is too short or an argument is
            refused downstream.
        NumericalError: If the regression is rank deficient.

    Note:
        The test is known to over-reject badly when the errors have a
        negative moving-average component; the Ng-Perron statistics were
        built for that case. The regression is fitted and its design
        built twice.

    See Also:
        * :func:`_dickey_fuller_regression` -- the regression.
        * :func:`_long_run_variance` -- the correction's input.
        * :func:`_ng_perron_statistics` -- the modified statistics.
        * :func:`~cultivars.diagnostics.unit_roots.phillips_perron` -- the
          public test.

    References:
        Phillips, P. C. B., & Perron, P. (1988). Testing for a unit root
        in time series regression. *Biometrika*, 75(2), 335-346.

    Example:
        A random walk is not rejected, and a bandwidth of zero, which
        makes the two variances equal, returns the Dickey-Fuller
        statistic:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> walk = np.cumsum(rng.standard_normal(400))
        >>> z, lrv, n_eff = _phillips_perron(walk, "c", kernel="bartlett", bandwidth=None)
        >>> bool(z > -2.86), n_eff
        (True, 399)
        >>> z0, _, _ = _phillips_perron(walk, "c", kernel="bartlett", bandwidth=0)
        >>> tau = _dickey_fuller_regression(walk, 0, "c")[0]
        >>> bool(np.isclose(z0, tau))
        True
    """
    tau, _, _, resid, n_eff = _dickey_fuller_regression(y, 0, trend)
    _, design = _dickey_fuller_design(y, 0, trend)
    k = design.shape[1]
    sigma2 = float(resid @ resid) / (n_eff - k)
    lrv = _long_run_variance(resid, kernel=kernel, bandwidth=bandwidth)
    index = 2 if trend == "ct" else 1 if trend == "c" else 0
    inverse = np.linalg.inv(design.T @ design)
    se = float(np.sqrt(sigma2 * inverse[index, index]))
    gamma0 = float(resid @ resid) / n_eff
    z_t = np.sqrt(gamma0 / lrv) * tau - 0.5 * (lrv - gamma0) * n_eff * se / np.sqrt(lrv * sigma2)
    return float(z_t), lrv, n_eff


def _ng_perron_statistics(
    detrended: npt.NDArray[np.float64], lags: int, trend: str
) -> dict[str, float]:
    r"""Ng and Perron's (2001) four statistics on a GLS-detrended series.

    With :math:`\tilde y` the detrended series of length :math:`T`,
    :math:`\kappa = T^{-2} \sum_{t} \tilde y_{t-1}^2` and :math:`s^2_{AR}`
    the autoregressive estimate of the long-run variance,

    .. math::

       MZ_\alpha = \frac{T^{-1} \tilde y_T^2 - s^2_{AR}}{2 \kappa},
       \qquad
       MSB = \sqrt{\kappa / s^2_{AR}},
       \qquad
       MZ_t = MZ_\alpha \cdot MSB,

    .. math::

       MP_T = \frac{\bar c^2 \kappa - \bar c\, T^{-1} \tilde y_T^2}
       {s^2_{AR}} \quad (\text{constant}),
       \qquad
       MP_T = \frac{\bar c^2 \kappa + (1 - \bar c)\, T^{-1} \tilde y_T^2}
       {s^2_{AR}} \quad (\text{trend}),

    where

    .. math::

       s^2_{AR} = \frac{\hat\sigma_k^2}{\bigl(1 - \sum_j \hat b_j\bigr)^2}

    comes from the Dickey-Fuller regression of :math:`\tilde y` with
    :math:`k` lags and no deterministic term, and :math:`\bar c` is the
    local-to-unity constant of
    :data:`~cultivars_engine._core._mappings._GLS_DETREND_C`. The
    statistics are the Phillips-Perron ones modified so that their size
    holds up under a negative moving-average error.

    Args:
        detrended: ``(T,)`` GLS-detrended series.
        lags: Augmentation lags :math:`k` behind :math:`s^2_{AR}`.
        trend: ``"c"`` or ``"ct"``, the specification that was removed.

    Returns:
        The statistics keyed ``"MZa"``, ``"MZt"``, ``"MSB"`` and
        ``"MPT"``. The first two reject for large negative values, the
        last two for small positive ones.

    Raises:
        SpecificationError: If the sample is too short for the lags.

    Note:
        The detrending is the caller's: nothing here checks that the
        series was detrended, or with which constant. Any other trend
        raises a raw ``KeyError``. Lag coefficients that sum to one
        divide by zero in :math:`s^2_{AR}`.

        On random walks of 500 observations detrended with a constant and
        no lags, the simulated 5% points were :math:`-8.3`, :math:`-1.96`,
        0.234 and 3.24, in the order of the keys.

    See Also:
        * :func:`_dickey_fuller_design` -- the regression behind
          :math:`s^2_{AR}`.
        * :func:`_resolve_dickey_fuller_lags` -- the lag choice.
        * :func:`~cultivars.diagnostics.unit_roots.ng_perron` -- the
          public test, which detrends and holds the table.

    References:
        Ng, S., & Perron, P. (2001). Lag length selection and the
        construction of unit root tests with good size and power.
        *Econometrica*, 69(6), 1519-1554.

        Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). Efficient
        tests for an autoregressive unit root. *Econometrica*, 64(4),
        813-836.

    Example:
        The identity between the three ``MZ`` statistics, on a random
        walk taken from its first value:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> walk = np.cumsum(rng.standard_normal(300))
        >>> stats = _ng_perron_statistics(walk - walk[0], 0, "c")
        >>> list(stats)
        ['MZa', 'MZt', 'MSB', 'MPT']
        >>> bool(np.isclose(stats["MZt"], stats["MZa"] * stats["MSB"]))
        True
        >>> bool(stats["MSB"] > 0.0)
        True
    """
    nobs = detrended.shape[0]
    target, design = _dickey_fuller_design(detrended, lags, "n")
    coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    s2_e = float(resid @ resid) / (design.shape[0] - design.shape[1])
    s2_ar = s2_e / (1.0 - float(np.sum(coef[1:]))) ** 2
    lagged = detrended[:-1]
    sum_sq = float(lagged @ lagged) / nobs**2
    mza = (detrended[-1] ** 2 / nobs - s2_ar) / (2.0 * sum_sq)
    msb = float(np.sqrt(sum_sq / s2_ar))
    mzt = mza * msb
    c_bar = _GLS_DETREND_C[trend]
    if trend == "c":
        mpt = (c_bar**2 * sum_sq - c_bar * detrended[-1] ** 2 / nobs) / s2_ar
    else:
        mpt = (c_bar**2 * sum_sq + (1.0 - c_bar) * detrended[-1] ** 2 / nobs) / s2_ar
    return {"MZa": float(mza), "MZt": float(mzt), "MSB": msb, "MPT": float(mpt)}


def _zivot_andrews(
    y: npt.NDArray[np.float64],
    *,
    model: str,
    lags: int | None,
    max_lags: int,
    trimming: float,
) -> tuple[float, int, int]:
    r"""Minimum Dickey-Fuller statistic over candidate one-time breaks.

    For each candidate break date :math:`T_B` the regression

    .. math::

       \Delta y_t = \mu + \beta t + \theta\, DU_t(T_B)
       + \gamma\, DT_t(T_B) + \rho\, y_{t-1}
       + \sum_{j=1}^{k} b_j\, \Delta y_{t-j} + e_t

    is fitted, with :math:`DU_t = 1\{t > T_B\}` the shift in the
    intercept and :math:`DT_t = (t - T_B)\, 1\{t > T_B\}` the shift in
    the slope, and the statistic is the smallest t-ratio on :math:`\rho`
    over the dates. Choosing the date that is least favourable to the
    unit root, and using critical values that account for the search,
    removes the objection that a break date chosen by eye biases the test
    toward rejection.

    Args:
        y: ``(T,)`` series.
        model: ``"c"`` (the intercept shifts), ``"t"`` (the slope shifts)
            or ``"ct"`` (both).
        lags: Fixed augmentation, or ``None`` to select it.
        max_lags: Largest augmentation under selection.
        trimming: Fraction of the sample excluded at each end.

    Returns:
        ``(statistic, break_index, lags_used)``, where ``break_index`` is
        the zero-based position of the first observation of the new
        regime.

    Raises:
        NumericalError: If no candidate date gives a regression of full
            rank.
        SpecificationError: If the sample is too short for the lag
            selection.

    Note:
        The augmentation is chosen once, by the ``"t-stat"`` rule on the
        regression with a trend and no break, and held fixed across the
        dates; Zivot and Andrews select it again at every date. The
        constant and the trend are in every model. The critical values
        are the caller's.

        Nothing is validated here. An unknown ``model`` adds no break
        term and returns the smallest of identical statistics, a negative
        ``lags`` raises a raw ``ValueError``, and a trimming of one half
        or more leaves no date and is reported as a singular design. On
        random walks of 200 observations with no lags, the simulated 5%
        point for ``"c"`` was :math:`-4.86`.

    See Also:
        * :func:`_select_dickey_fuller_lags` -- the lag rule.
        * :func:`~cultivars.diagnostics.unit_roots.zivot_andrews` -- the
          public test, which validates and holds the table.
        * :func:`~cultivars.diagnostics.breaks.sup_wald` -- a break test
          for a stationary regression.

    References:
        Zivot, E., & Andrews, D. W. K. (1992). Further evidence on the
        great crash, the oil-price shock, and the unit-root hypothesis.
        *Journal of Business & Economic Statistics*, 10(3), 251-270.

    Example:
        White noise whose mean shifts at observation 100: the date is
        found and the unit root rejected far beyond :math:`-4.80`.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = np.concatenate([rng.standard_normal(100), 5.0 + rng.standard_normal(100)])
        >>> stat, index, used = _zivot_andrews(y, model="c", lags=0, max_lags=0, trimming=0.15)
        >>> bool(stat < -4.80), index, used
        (True, 100, 0)
        >>> _zivot_andrews(
        ...     y, model="c", lags=0, max_lags=0, trimming=0.6
        ... )  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: every candidate break produced a ...
    """
    nobs = y.shape[0]
    first = max(int(np.floor(trimming * nobs)), 2)
    last = nobs - first
    best = (np.inf, -1, 0)
    dy = np.diff(y)
    k = _select_dickey_fuller_lags(y, max_lags, "ct", "t-stat") if lags is None else lags
    for tb in range(first, last):
        n_eff = dy.shape[0] - k
        time = np.arange(k + 2, nobs + 1, dtype=np.float64)
        columns = [np.ones((n_eff, 1)), time[:, None]]
        if model in ("c", "ct"):
            columns.append((time > tb + 1).astype(np.float64)[:, None])
        if model in ("t", "ct"):
            columns.append(np.where(time > tb + 1, time - tb - 1, 0.0)[:, None])
        columns.append(y[k:-1, None])
        for j in range(1, k + 1):
            columns.append(dy[k - j : dy.shape[0] - j, None])
        design = np.hstack(columns)
        target = dy[k:]
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < design.shape[1]:
            continue
        resid = target - design @ coef
        sigma2 = float(resid @ resid) / (n_eff - design.shape[1])
        index = design.shape[1] - k - 1
        inverse = np.linalg.pinv(design.T @ design)
        t_stat = float(coef[index] / np.sqrt(sigma2 * inverse[index, index]))
        if t_stat < best[0]:
            best = (t_stat, tb + 1, k)
    if best[1] < 0:
        raise NumericalError("every candidate break produced a singular design.")
    return best


def _segment_ssr(
    y: npt.NDArray[np.float64], x: npt.NDArray[np.float64], min_size: int
) -> npt.NDArray[np.float64]:
    r"""Sum of squared residuals of every admissible segment of a regression.

    .. math::

       \mathrm{SSR}(i, j) = \min_{\beta} \sum_{t=i}^{j-1}
       \bigl(y_t - x_t^\top \beta\bigr)^2 ,
       \qquad j - i \ge h ,

    for every pair of zero-based bounds, with :math:`h` the minimum
    segment length. This triangular table is all that the search for
    multiple breaks needs: any partition's fit is a sum of its entries.
    For each start :math:`i` the cross-products are accumulated one row at
    a time, so the table costs :math:`O(T^2)` small solves and no
    regression is refitted from scratch.

    Args:
        y: ``(T,)`` target.
        x: ``(T, q)`` design.
        min_size: Smallest admissible segment length :math:`h`.

    Returns:
        A ``(T + 1, T + 1)`` array holding :math:`\mathrm{SSR}(i, j)` at
        ``[i, j]`` and ``inf`` where the segment is shorter than
        ``min_size`` or its cross-product matrix is singular.

    Note:
        The fit is computed from the normal equations as
        :math:`y^\top y - \hat\beta^\top X^\top y`, floored at zero, which
        loses accuracy when the regressors are badly scaled or nearly
        collinear. Only an exactly singular segment is marked ``inf``.
        The loop is in Python: 500 observations take 125,000 solves.

    See Also:
        * :func:`_bai_perron_partition` -- the search over the table.
        * :func:`~cultivars.diagnostics.breaks.bai_perron` -- the public
          test.
        * :func:`~cultivars_engine._core._validators._validate_regression`
          -- which assembles ``y`` and ``x`` for it.

    References:
        Bai, J., & Perron, P. (2003). Computation and analysis of multiple
        structural change models. *Journal of Applied Econometrics*,
        18(1), 1-22.

    Example:
        With a constant as the only regressor an entry is the sum of
        squares about the segment's mean:

        >>> import numpy as np
        >>> y = np.array([1.0, 3.0, 2.0, 6.0, 8.0, 7.0])
        >>> table = _segment_ssr(y, np.ones((6, 1)), 2)
        >>> table.shape, float(table[0, 3]), float(table[3, 6])
        ((7, 7), 2.0, 2.0)
        >>> bool(np.isinf(table[0, 1])), bool(np.isinf(table[4, 2]))
        (True, True)
    """
    nobs, q = x.shape
    out = np.full((nobs + 1, nobs + 1), np.inf)
    for i in range(nobs - min_size + 1):
        xtx = np.zeros((q, q))
        xty = np.zeros(q)
        yty = 0.0
        for j in range(i, nobs):
            row = x[j]
            xtx += np.outer(row, row)
            xty += row * y[j]
            yty += y[j] * y[j]
            if j + 1 - i >= min_size:
                try:
                    beta = np.linalg.solve(xtx, xty)
                except np.linalg.LinAlgError:
                    continue
                out[i, j + 1] = max(yty - float(beta @ xty), 0.0)
    return out


def _bai_perron_partition(
    ssr: npt.NDArray[np.float64], n_breaks: int, min_size: int
) -> tuple[float, tuple[int, ...]]:
    r"""Global minimizer of the segmented sum of squares for a given number of breaks.

    .. math::

       \min_{0 < T_1 < \dots < T_m < T}\;
       \sum_{i=0}^{m} \mathrm{SSR}(T_i, T_{i+1}),
       \qquad T_0 = 0,\; T_{m+1} = T ,

    subject to every segment holding at least :math:`h` observations.
    The minimum over all partitions is found by dynamic programming on
    the table of :func:`_segment_ssr`: with :math:`V_r(j)` the best fit of
    the first :math:`j` observations using :math:`r` breaks,

    .. math::

       V_r(j) = \min_{b}\; \bigl[ V_{r-1}(b) + \mathrm{SSR}(b, j) \bigr],
       \qquad V_0(j) = \mathrm{SSR}(0, j) ,

    which examines :math:`O(m T^2)` candidates and not the
    :math:`O(T^m)` partitions.

    Args:
        ssr: ``(T + 1, T + 1)`` table from :func:`_segment_ssr`.
        n_breaks: Number of breaks :math:`m`.
        min_size: Minimum segment length :math:`h`.

    Returns:
        ``(ssr, break_indices)``: the minimized sum of squares and the
        breaks in increasing order, each the zero-based position of the
        first observation of a new regime.

    Raises:
        SpecificationError: If no partition with that many breaks and
            that segment length exists, or every one of them contains a
            singular segment.

    Note:
        The table already encodes a minimum length; passing a larger one
        here restricts the search further and a smaller one has no effect.
        With no break the result is the full-sample entry, which is
        ``inf`` and not an error when the full regression is singular.
        The partition is optimal for the given count; choosing the count
        is the caller's.

    See Also:
        * :func:`~cultivars.diagnostics.breaks.bai_perron` -- which
          chooses the number of breaks by a criterion or sequentially.
        * :func:`_bridge_functionals` -- the null law of the sequential
          test.

    References:
        Bai, J., & Perron, P. (1998). Estimating and testing linear models
        with multiple structural changes. *Econometrica*, 66(1), 47-78.

        Bai, J., & Perron, P. (2003). Computation and analysis of multiple
        structural change models. *Journal of Applied Econometrics*,
        18(1), 1-22.

    Example:
        A mean that steps twice is fitted exactly by its two breaks, and
        one break cannot do as well:

        >>> import numpy as np
        >>> y = np.repeat([0.0, 5.0, 1.0], 10)
        >>> table = _segment_ssr(y, np.ones((30, 1)), 5)
        >>> _bai_perron_partition(table, 2, 5)
        (0.0, (10, 20))
        >>> value, breaks = _bai_perron_partition(table, 1, 5)
        >>> bool(value > 0.0), breaks
        (True, (10,))
        >>> _bai_perron_partition(table, 6, 5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: 6 breaks with segments of at least 5 ...
    """
    nobs = ssr.shape[0] - 1
    if n_breaks == 0:
        return float(ssr[0, nobs]), ()
    best = np.full((n_breaks + 1, nobs + 1), np.inf)
    argmin = np.zeros((n_breaks + 1, nobs + 1), dtype=np.int64)
    best[0] = ssr[0]
    for m in range(1, n_breaks + 1):
        for j in range((m + 1) * min_size, nobs + 1):
            candidates = (
                best[m - 1, m * min_size : j - min_size + 1]
                + ssr[m * min_size : j - min_size + 1, j]
            )
            if candidates.size == 0:
                continue
            pick = int(np.argmin(candidates))
            best[m, j] = candidates[pick]
            argmin[m, j] = pick + m * min_size
    if not np.isfinite(best[n_breaks, nobs]):
        raise SpecificationError(
            f"{n_breaks} breaks with segments of at least {min_size} do not fit {nobs} "
            "observations."
        )
    breaks = []
    j = nobs
    for m in range(n_breaks, 0, -1):
        j = int(argmin[m, j])
        breaks.append(j)
    return float(best[n_breaks, nobs]), tuple(sorted(breaks))


def _bridge_functionals(
    q: int, trimming: float, *, n_draws: int, grid: int, rng: np.random.Generator
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Draws of the sup, exp and ave functionals of the break-test limit process.

    .. math::

       F(s) = \frac{\lVert B_q(s) \rVert^2}{s\,(1 - s)},
       \qquad s \in [\pi_0,\, 1 - \pi_0] ,

    with :math:`B_q` a :math:`q`-dimensional Brownian bridge and
    :math:`\pi_0` the trimming. This is the limit of the Wald statistic
    for a break in :math:`q` coefficients at the sample fraction
    :math:`s`, as a process in :math:`s`. The three functionals are

    .. math::

       \sup_s F(s), \qquad
       \log \int \exp\bigl(\tfrac{1}{2} F(s)\bigr)\, ds, \qquad
       \int F(s)\, ds ,

    with the integrals taken as averages over the grid points inside the
    window. The supremum is Andrews' test; the other two are the Andrews
    and Ploberger statistics that are optimal against distant and local
    alternatives.

    Args:
        q: Number of coefficients allowed to break.
        trimming: Fraction :math:`\pi_0` excluded at each end.
        n_draws: Number of draws.
        grid: Steps of the random walk that approximates the Brownian
            motion.
        rng: Random generator.

    Returns:
        ``(sup, exp, ave)``, each ``(n_draws,)``.

    Note:
        A supremum over a grid is below the supremum of the process, so
        the simulated critical values of the first functional are biased
        down and the test built on them rejects a little too often. For
        one coefficient and 15% trimming the 5% point was 8.63 on a grid
        of 1,000 and 8.23 on a grid of 100, from 20,000 draws each;
        Andrews tabulates 8.85. The averages are much less affected.

        The draws are generated in batches of about two million normal
        variates. Nothing is validated: a trimming of one half or more
        leaves an empty window and raises a raw ``ValueError``, and
        ``q = 0`` a ``ZeroDivisionError``.

    See Also:
        * :func:`_simulated_critical_values` -- which turns the draws into
          a p-value.
        * :func:`_von_mises_draws` -- the integral of the same bridge
          without the weight.
        * :func:`~cultivars.diagnostics.breaks.sup_wald` and
          :func:`~cultivars.diagnostics.breaks.bai_perron` -- the public
          tests.

    References:
        Andrews, D. W. K. (1993). Tests for parameter instability and
        structural change with unknown change point. *Econometrica*,
        61(4), 821-856.

        Andrews, D. W. K., & Ploberger, W. (1994). Optimal tests when a
        nuisance parameter is present only under the alternative.
        *Econometrica*, 62(6), 1383-1414.

    Example:
        The three functionals of one path are ordered: an average cannot
        exceed the maximum, and the exponential average cannot exceed
        half of it.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> sup, exp, ave = _bridge_functionals(1, 0.15, n_draws=200, grid=200, rng=rng)
        >>> sup.shape, bool(np.all(ave <= sup)), bool(np.all(exp <= 0.5 * sup))
        ((200,), True, True)
        >>> bool(6.0 < np.quantile(sup, 0.95) < 11.0)
        True
    """
    s = np.arange(1, grid) / grid
    keep = (s >= trimming) & (s <= 1.0 - trimming)
    sup = np.empty(n_draws)
    exp = np.empty(n_draws)
    ave = np.empty(n_draws)
    batch = max(1, int(2e6 // (grid * q)))
    for start in range(0, n_draws, batch):
        size = min(batch, n_draws - start)
        increments = rng.standard_normal((size, grid, q)) / np.sqrt(grid)
        motion = np.cumsum(increments, axis=1)
        bridge = motion[:, :-1, :] - s[None, :, None] * motion[:, -1:, :]
        f = np.sum(bridge**2, axis=2) / (s * (1.0 - s))[None, :]
        window = f[:, keep]
        sup[start : start + size] = window.max(axis=1)
        exp[start : start + size] = logsumexp(0.5 * window, axis=1) - np.log(window.shape[1])
        ave[start : start + size] = window.mean(axis=1)
    return sup, exp, ave


def _simulated_critical_values(
    draws: npt.NDArray[np.float64], statistic: float, *, lower_tail: bool = False
) -> tuple[float, dict[str, float]]:
    r"""P-value and critical values of a statistic against simulated null draws.

    .. math::

       \hat p = \frac{1}{R} \sum_{r=1}^{R} 1\{\xi_r \ge \xi\}

    for a test that rejects in the upper tail, with the inequality
    reversed for the lower tail, and the critical values are the
    empirical quantiles of the draws at the 1%, 5% and 10% levels of that
    tail.

    Args:
        draws: ``(R,)`` draws from the null law.
        statistic: The observed statistic :math:`\xi`.
        lower_tail: Whether rejection lies in the lower tail.

    Returns:
        ``(pvalue, critical_values)``, the second keyed ``"1%"``, ``"5%"``
        and ``"10%"``.

    Note:
        The p-value is a proportion of the draws: it moves in steps of
        :math:`1/R` and is exactly zero when the statistic lies beyond
        every draw. A ``nan`` statistic compares false with every draw and
        returns zero, which reads as the strongest possible rejection. An
        empty array of draws raises a raw ``IndexError``.

    See Also:
        * :func:`_bridge_functionals`, :func:`_hegy_null_draws`,
          :func:`_von_mises_draws` and :func:`_hansen_threshold` -- which
          produce the draws.
        * :data:`~cultivars_engine._core._defaults._CRITICAL_LEVELS` --
          the keys.

    Example:
        >>> import numpy as np
        >>> p, cv = _simulated_critical_values(np.arange(1000.0), 950.0)
        >>> round(p, 2), round(cv["5%"])
        (0.05, 949)
        >>> p, cv = _simulated_critical_values(np.arange(1000.0), 50.0, lower_tail=True)
        >>> round(p, 2), round(cv["5%"])
        (0.05, 50)
        >>> _simulated_critical_values(np.arange(1000.0), 5000.0)[0]
        0.0
    """
    if lower_tail:
        pvalue = float(np.mean(draws <= statistic))
        values = np.quantile(draws, [0.01, 0.05, 0.10])
    else:
        pvalue = float(np.mean(draws >= statistic))
        values = np.quantile(draws, [0.99, 0.95, 0.90])
    return pvalue, {label: float(v) for label, v in zip(_CRITICAL_LEVELS, values, strict=True)}


def _recursive_residuals(
    y: npt.NDArray[np.float64], x: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Recursive residuals of Brown, Durbin and Evans (1975).

    .. math::

       w_t = \frac{y_t - x_t^\top \hat\beta_{t-1}}
       {\sqrt{1 + x_t^\top (X_{t-1}^\top X_{t-1})^{-1} x_t}},
       \qquad t = q + 1, \dots, T ,

    where :math:`\hat\beta_{t-1}` is the least-squares estimate from the
    first :math:`t - 1` observations and :math:`X_{t-1}` their design.
    Each is a one-step forecast error scaled by its leverage. Under
    constant coefficients and Gaussian errors the :math:`w_t` are
    independent :math:`\mathcal{N}(0, \sigma^2)`, which ordinary residuals
    are not, and a change in the coefficients shows as a drift in their
    partial sums. The estimate and the inverse are updated one
    observation at a time, so nothing is refitted.

    Args:
        y: ``(T,)`` target.
        x: ``(T, q)`` design.

    Returns:
        ``(T - q,)`` residuals, the first for observation :math:`q + 1`.

    Raises:
        NumericalError: If the first :math:`q` rows of the design are
            singular, so the recursion cannot start.

    Note:
        The residuals are scaled to a common variance :math:`\sigma^2`,
        not to one; the caller divides by an estimate of :math:`\sigma`
        where it needs to. The recursion starts from exactly :math:`q`
        rows, so a regressor that does not vary over them, such as a
        dummy that switches on later, is refused even though the full
        regression is identified.

    See Also:
        * :func:`_cusum_squares_quantiles` -- the null law of the
          squared path.
        * :func:`~cultivars.diagnostics.breaks.cusum` -- the public test.

    References:
        Brown, R. L., Durbin, J., & Evans, J. M. (1975). Techniques for
        testing the constancy of regression relationships over time.
        *Journal of the Royal Statistical Society: Series B*, 37(2),
        149-163.

    Example:
        The squared recursive residuals add up to the residual sum of
        squares of the full regression:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = np.column_stack([np.ones(60), rng.standard_normal(60)])
        >>> y = x @ np.array([1.0, 2.0]) + rng.standard_normal(60)
        >>> w = _recursive_residuals(y, x)
        >>> w.shape, bool(np.isclose(w @ w, _ols(x, y)[1]))
        ((58,), True)
        >>> late = np.column_stack([np.ones(60), np.arange(60) > 30])
        >>> _recursive_residuals(y, late.astype(float))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the first q observations do not identify ...
    """
    nobs, q = x.shape
    xtx = x[:q].T @ x[:q]
    try:
        inverse = np.linalg.inv(xtx)
    except np.linalg.LinAlgError as error:
        raise NumericalError("the first q observations do not identify the regression.") from error
    beta = inverse @ x[:q].T @ y[:q]
    out = np.empty(nobs - q)
    for t in range(q, nobs):
        row = x[t]
        f = 1.0 + float(row @ inverse @ row)
        out[t - q] = (y[t] - float(row @ beta)) / np.sqrt(f)
        gain = inverse @ row / f
        beta = beta + gain * (y[t] - float(row @ beta))
        inverse = inverse - np.outer(gain, row @ inverse)
    return out


def _cusum_squares_quantiles(
    count: int, levels: tuple[float, ...], *, n_draws: int, rng: np.random.Generator
) -> tuple[dict[float, float], npt.NDArray[np.float64]]:
    r"""Null quantiles of the CUSUM-of-squares statistic, by simulation.

    .. math::

       \xi = \max_{1 \le t \le n} \Bigl| S_t - \frac{t}{n} \Bigr|,
       \qquad
       S_t = \frac{\sum_{i \le t} w_i^2}{\sum_{i \le n} w_i^2} ,

    for :math:`n` recursive residuals. Under the null they are
    independent Gaussian with one variance, which cancels in the ratio,
    so the law of :math:`\xi` depends on :math:`n` alone and is drawn
    exactly by replacing the residuals with standard normal variates.

    Args:
        count: Number of recursive residuals :math:`n`.
        levels: Sizes at which quantiles are wanted.
        n_draws: Number of simulated paths.
        rng: Random generator.

    Returns:
        ``(quantiles, draws)``: the upper quantile at each level, keyed
        by the level, and the ``(n_draws,)`` simulated statistics.

    Note:
        An ``n_draws`` by ``count`` array is held in memory. A count of
        zero raises a raw ``ValueError``.

    See Also:
        * :func:`_recursive_residuals` -- the residuals the statistic is
          built from.
        * :func:`~cultivars.diagnostics.breaks.cusum` -- the public test.

    References:
        Brown, R. L., Durbin, J., & Evans, J. M. (1975). Techniques for
        testing the constancy of regression relationships over time.
        *Journal of the Royal Statistical Society: Series B*, 37(2),
        149-163.

    Example:
        A stricter level has a wider band:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> q, draws = _cusum_squares_quantiles(50, (0.01, 0.05), n_draws=2000, rng=rng)
        >>> draws.shape, bool(q[0.01] > q[0.05]), bool(0.15 < q[0.05] < 0.35)
        ((2000,), True, True)
    """
    z = rng.standard_normal((n_draws, count)) ** 2
    path = np.cumsum(z, axis=1) / z.sum(axis=1, keepdims=True)
    expected = np.arange(1, count + 1) / count
    draws = np.abs(path - expected[None, :]).max(axis=1)
    return {level: float(np.quantile(draws, 1.0 - level)) for level in levels}, draws


def _nested_f_test(
    ssr_restricted: float, ssr_unrestricted: float, df_num: int, df_den: int
) -> tuple[float, float]:
    r"""F statistic and p-value for two nested least-squares fits.

    .. math::

       F = \frac{(\mathrm{SSR}_0 - \mathrm{SSR}_1) / r}
       {\mathrm{SSR}_1 / \nu}
       \;\sim\; F(r, \nu) ,

    with :math:`\mathrm{SSR}_0` from the restricted fit,
    :math:`\mathrm{SSR}_1` from the unrestricted one, :math:`r`
    restrictions and :math:`\nu` residual degrees of freedom of the
    unrestricted fit.

    Args:
        ssr_restricted: Residual sum of squares under the null.
        ssr_unrestricted: Residual sum of squares under the alternative.
        df_num: Number of restrictions :math:`r`.
        df_den: Degrees of freedom :math:`\nu`.

    Returns:
        ``(statistic, pvalue)``.

    Raises:
        NumericalError: If either degrees-of-freedom count is below one,
            or the unrestricted fit is exact.

    Note:
        A numerator that rounding has made negative is taken as zero.
        The two sums are not checked to be nested or finite; ``nan``
        passes through to both results.

    See Also:
        * :func:`_terasvirta_lm`, :func:`_tsay_arranged` and
          :func:`_reset_test` -- the tests built on it.
        * :func:`_ols` -- which returns the sums of squares.

    Example:
        >>> stat, p = _nested_f_test(10.0, 5.0, 2, 20)
        >>> round(stat, 2), bool(p < 0.01)
        (10.0, True)
        >>> _nested_f_test(10.0, 5.0, 2, 0)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the F test has no degrees of freedom left ...
    """
    if df_den < 1 or df_num < 1:
        raise NumericalError(
            f"the F test has no degrees of freedom left ({df_num}, {df_den}); shorten the order."
        )
    if ssr_unrestricted <= 1e-300:
        raise NumericalError("the unrestricted regression fits exactly; the series is degenerate.")
    statistic = max((ssr_restricted - ssr_unrestricted) / df_num, 0.0) / (ssr_unrestricted / df_den)
    return float(statistic), float(f_dist.sf(statistic, df_num, df_den))


def _autoregressive_design(
    y: npt.NDArray[np.float64], order: int, delay: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Target, design and transition variable of an autoregressive nonlinearity test.

    .. math::

       y_t = \beta_0 + \sum_{i=1}^{p} \beta_i\, y_{t-i} + u_t,
       \qquad z_t = y_{t-d} ,

    on the rows :math:`t \ge \max(p, d)`, so that every row has its full
    lag history and its transition variable.

    Args:
        y: ``(T,)`` series.
        order: Autoregressive order :math:`p`.
        delay: Delay :math:`d` of the transition variable.

    Returns:
        ``(target, design, transition)``: the :math:`T - \max(p, d)`
        values of :math:`y_t`, the design with a constant followed by the
        :math:`p` lags, and :math:`z_t`.

    Note:
        The counts are not validated. An order of zero leaves the
        constant alone and a delay of zero makes the transition variable
        the target itself.

    See Also:
        * :func:`_terasvirta_lm`, :func:`_tsay_arranged` and
          :func:`_reset_test` -- which build on it.
        * :func:`~cultivars_engine._core._matrices._lag_matrix` -- the
          lag block.
        * :func:`~cultivars_engine._core._validators._validate_specification`
          -- the length check the public tests run first.

    Example:
        >>> import numpy as np
        >>> target, design, z = _autoregressive_design(np.arange(6.0), 2, 1)
        >>> target, z
        (array([2., 3., 4., 5.]), array([1., 2., 3., 4.]))
        >>> design[0]
        array([1., 1., 0.])
    """
    n = y.shape[0]
    start = max(order, delay)
    design = np.column_stack([np.ones(n - start), _lag_matrix(y, order, start=start)])
    return y[start:], design, y[start - delay : n - delay]


def _terasvirta_lm(
    y: npt.NDArray[np.float64], order: int, delay: int
) -> tuple[FTest, tuple[FTest, FTest, FTest]]:
    r"""Teräsvirta's (1994) linearity tests against a smooth transition.

    A third-order expansion of the transition function around linearity
    turns the smooth-transition model into the auxiliary regression

    .. math::

       y_t = w_t^\top \beta_0
       + \sum_{j=1}^{3} \bigl(\tilde w_t\, z_t^{\,j}\bigr)^\top \beta_j
       + u_t ,

    with :math:`w_t = (1, y_{t-1}, \dots, y_{t-p})`, :math:`\tilde w_t`
    the lags alone and :math:`z_t = y_{t-d}`. Linearity is
    :math:`\beta_1 = \beta_2 = \beta_3 = 0`, tested with an
    :math:`F(3p,\, n - 4p - 1)` statistic; the F form is used throughout
    because the chi-squared form over-rejects in the sample sizes the
    test meets. The nested sequence

    .. math::

       H_{04}:\ \beta_3 = 0, \qquad
       H_{03}:\ \beta_2 = 0 \mid \beta_3 = 0, \qquad
       H_{02}:\ \beta_1 = 0 \mid \beta_2 = \beta_3 = 0

    is Teräsvirta's model-selection device: when the rejection of
    :math:`H_{03}` is the strongest of the three, the quadratic term
    dominates and the transition is exponential; otherwise it is
    logistic.

    Args:
        y: ``(T,)`` series.
        order: Autoregressive order :math:`p`.
        delay: Delay :math:`d` of the transition variable.

    Returns:
        ``(overall, (h04, h03, h02))``, each a tuple
        ``(F, pvalue, df1, df2)``.

    Raises:
        NumericalError: If an auxiliary regression fits exactly or has no
            degrees of freedom left.

    Note:
        When ``delay`` exceeds ``order`` the transition variable is not
        one of the lags, and the regression still holds only products of
        the lags with its powers: the powers themselves are not added, so
        a nonlinearity in the intercept alone is not picked up. The
        powers of :math:`z_t` are not rescaled, which is harmless for a
        series of unit scale and costs accuracy for a large one. On 1,000
        linear AR(1) series of 300 observations the overall test rejected
        in 4.0% at the nominal 5%.

    See Also:
        * :func:`_autoregressive_design` and :func:`_nested_f_test` --
          the parts.
        * :func:`_tsay_arranged` and :func:`_hansen_threshold` -- tests
          against an abrupt threshold.
        * :func:`~cultivars.diagnostics.nonlinearity.terasvirta` -- the
          public test.

    References:
        Luukkonen, R., Saikkonen, P., & Teräsvirta, T. (1988). Testing
        linearity against smooth transition autoregressive models.
        *Biometrika*, 75(3), 491-499.

        Teräsvirta, T. (1994). Specification, estimation, and evaluation
        of smooth transition autoregressive models. *Journal of the
        American Statistical Association*, 89(425), 208-218.

    Example:
        A linear autoregression passes; one whose coefficient depends on
        the sign of the last value does not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(300)
        >>> y, x = np.zeros(300), np.zeros(300)
        >>> for t in range(1, 300):
        ...     y[t] = 0.5 * y[t - 1] + e[t]
        ...     x[t] = (0.8 if x[t - 1] <= 0.0 else -0.5) * x[t - 1] + e[t]
        >>> (stat, p, df1, df2), steps = _terasvirta_lm(y, 1, 1)
        >>> (df1, df2), len(steps), bool(p > 0.01)
        ((3, 294), 3, True)
        >>> bool(_terasvirta_lm(x, 1, 1)[0][1] < 0.001)
        True
        >>> _terasvirta_lm(y[:8], 2, 1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the F test has no degrees of freedom left ...
    """
    target, design, z = _autoregressive_design(y, order, delay)
    lags = design[:, 1:]
    count = target.shape[0]
    _beta, ssr0 = _ols(design, target)
    blocks = [lags * (z[:, None] ** j) for j in (1, 2, 3)]
    _b, ssr3 = _ols(np.column_stack([design, *blocks]), target)
    _b, ssr2 = _ols(np.column_stack([design, *blocks[:2]]), target)
    _b, ssr1 = _ols(np.column_stack([design, blocks[0]]), target)
    df4, df3, df2 = (count - (1 + k * order) for k in (4, 3, 2))
    overall = (*_nested_f_test(ssr0, ssr3, 3 * order, df4), 3 * order, df4)
    h04 = (*_nested_f_test(ssr2, ssr3, order, df4), order, df4)
    h03 = (*_nested_f_test(ssr1, ssr2, order, df3), order, df3)
    h02 = (*_nested_f_test(ssr0, ssr1, order, df2), order, df2)
    return overall, (h04, h03, h02)


def _tsay_arranged(
    y: npt.NDArray[np.float64], order: int, delay: int
) -> tuple[float, float, int, int]:
    r"""Tsay's (1989) arranged-autoregression test for a threshold.

    The rows of the AR(:math:`p`) regression are sorted by the threshold
    variable :math:`z_t = y_{t-d}` and least squares is run recursively
    down the sorted sample. From row
    :math:`m = \lceil 3 \sqrt{n} \rceil + p` on, with :math:`n` the
    number of rows, each new row gives a predictive residual

    .. math::

       \hat e_{(i)} = \frac{y_{(i)} - w_{(i)}^\top \hat\beta_{i-1}}
       {\sqrt{1 + w_{(i)}^\top (W_{i-1}^\top W_{i-1})^{-1} w_{(i)}}} .

    Under linearity these are orthogonal to the regressors; under a
    threshold the coefficients change as the recursion crosses it and the
    residuals become predictable. The regression of :math:`\hat e` on
    :math:`w = (1, \text{lags})` gives

    .. math::

       F = \frac{\bigl(\sum \hat e^2 - \sum \hat\varepsilon^2\bigr)
       / (p + 1)}{\sum \hat\varepsilon^2 / (n' - p - 1)}
       \;\sim\; F(p + 1,\, n' - p - 1) ,

    with :math:`\hat\varepsilon` its residuals and :math:`n' = n - m` the
    number of predictive residuals.

    Args:
        y: ``(T,)`` series.
        order: Autoregressive order :math:`p`.
        delay: Delay :math:`d` of the threshold variable.

    Returns:
        ``(statistic, pvalue, df1, df2)``.

    Raises:
        NumericalError: If too few rows remain after the start of the
            recursion, or the final regression is degenerate.

    Note:
        The test needs no threshold value and no grid, which is its
        appeal over :func:`_hansen_threshold`; it has little to say about
        where the threshold is. Equal values of the threshold variable
        keep their time order. The starting fit uses a pseudo-inverse, so
        a rank-deficient start is not reported. On 1,000 linear AR(1)
        series of 300 observations the test rejected in 4.0% at the
        nominal 5%.

    See Also:
        * :func:`_recursive_residuals` -- the same recursion in time
          order.
        * :func:`_hansen_threshold` -- the likelihood-ratio alternative.
        * :func:`~cultivars.diagnostics.nonlinearity.tsay` -- the public
          test.

    References:
        Tsay, R. S. (1989). Testing and modeling threshold autoregressive
        processes. *Journal of the American Statistical Association*,
        84(405), 231-240.

    Example:
        The linear and the two-regime series of
        :func:`_terasvirta_lm`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(300)
        >>> y, x = np.zeros(300), np.zeros(300)
        >>> for t in range(1, 300):
        ...     y[t] = 0.5 * y[t - 1] + e[t]
        ...     x[t] = (0.8 if x[t - 1] <= 0.0 else -0.5) * x[t - 1] + e[t]
        >>> stat, p, df1, df2 = _tsay_arranged(y, 1, 1)
        >>> (df1, df2), bool(p > 0.01)
        ((2, 244), True)
        >>> bool(_tsay_arranged(x, 1, 1)[1] < 0.001)
        True
        >>> _tsay_arranged(y[:12], 1, 1)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the arranged autoregression needs more than ...
    """
    target, design, z = _autoregressive_design(y, order, delay)
    count, width = design.shape
    start = int(np.ceil(3.0 * np.sqrt(count))) + order
    if start >= count - width - 1:
        raise NumericalError(
            f"the arranged autoregression needs more than {start + width + 1} rows to start its "
            f"recursion; got {count}."
        )
    order_index = np.argsort(z, kind="stable")
    x_sorted = design[order_index]
    y_sorted = target[order_index]
    gram_inverse = np.linalg.pinv(x_sorted[:start].T @ x_sorted[:start])
    beta = gram_inverse @ x_sorted[:start].T @ y_sorted[:start]
    predictive = np.empty(count - start)
    for i in range(start, count):
        x = x_sorted[i]
        gain = gram_inverse @ x
        leverage = float(x @ gain)
        error = float(y_sorted[i] - x @ beta)
        predictive[i - start] = error / np.sqrt(1.0 + leverage)
        beta = beta + gain * error / (1.0 + leverage)
        gram_inverse = gram_inverse - np.outer(gain, gain) / (1.0 + leverage)
    regressors = x_sorted[start:]
    _b, ssr = _ols(regressors, predictive)
    total = float(predictive @ predictive)
    df2 = predictive.shape[0] - width
    return (*_nested_f_test(total, ssr, width, df2), width, df2)


def _reset_test(
    y: npt.NDArray[np.float64], order: int, powers: int
) -> tuple[float, float, int, int]:
    r"""Ramsey's (1969) RESET on an autoregression.

    .. math::

       y_t = w_t^\top \beta + \sum_{k=2}^{K} \delta_k\, \hat y_t^{\,k}
       + u_t ,
       \qquad H_0:\ \delta_2 = \dots = \delta_K = 0 ,

    with :math:`w_t = (1, y_{t-1}, \dots, y_{t-p})` and :math:`\hat y_t`
    the fitted values of the linear autoregression. Powers of the fitted
    value stand in for the squares and cross-products of the lags that a
    neglected nonlinearity would bring in, at a cost of :math:`K - 1`
    degrees of freedom whatever the order. The statistic is
    :math:`F(K - 1,\, n - p - K)`.

    Args:
        y: ``(T,)`` series.
        order: Autoregressive order :math:`p`.
        powers: Highest power :math:`K` of the fitted value; ``2`` adds
            the square alone.

    Returns:
        ``(statistic, pvalue, df1, df2)`` with ``df1 = powers - 1``.

    Raises:
        NumericalError: If the fitted values are all zero, the augmented
            regression fits exactly, or no degrees of freedom remain.

    Note:
        The fitted values are divided by their largest absolute value
        before they are raised to a power; that conditions the regression
        and leaves the statistic unchanged. The test has power against a
        nonlinear mean in general and names no alternative. ``powers``
        below two raises a raw ``ValueError``. On 1,000 linear AR(1)
        series of 300 observations the test rejected in 4.2% at the
        nominal 5%.

    See Also:
        * :func:`_terasvirta_lm` -- a test with a stated alternative.
        * :func:`~cultivars.diagnostics.nonlinearity.ramsey_reset` -- the
          public test.

    References:
        Ramsey, J. B. (1969). Tests for specification errors in classical
        linear least-squares regression analysis. *Journal of the Royal
        Statistical Society: Series B*, 31(2), 350-371.

    Example:
        The linear and the two-regime series of
        :func:`_terasvirta_lm`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(300)
        >>> y, x = np.zeros(300), np.zeros(300)
        >>> for t in range(1, 300):
        ...     y[t] = 0.5 * y[t - 1] + e[t]
        ...     x[t] = (0.8 if x[t - 1] <= 0.0 else -0.5) * x[t - 1] + e[t]
        >>> stat, p, df1, df2 = _reset_test(y, 1, 3)
        >>> (df1, df2), bool(p > 0.01)
        ((2, 295), True)
        >>> bool(_reset_test(x, 1, 3)[1] < 0.001)
        True
        >>> _reset_test(np.zeros(50), 1, 3)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the fitted values are zero; RESET has ...
    """
    target, design, _z = _autoregressive_design(y, order, 1)
    beta, ssr0 = _ols(design, target)
    fitted = design @ beta
    scale = float(np.abs(fitted).max())
    if scale <= 1e-12:
        raise NumericalError("the fitted values are zero; RESET has nothing to raise to a power.")
    extra = np.column_stack([(fitted / scale) ** k for k in range(2, powers + 1)])
    _b, ssr1 = _ols(np.column_stack([design, extra]), target)
    df1 = powers - 1
    df2 = target.shape[0] - design.shape[1] - df1
    return (*_nested_f_test(ssr0, ssr1, df1, df2), df1, df2)


def _bds(
    y: npt.NDArray[np.float64], dimension: int, epsilon: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Brock, Dechert, Scheinkman and LeBaron's (1996) test of independence.

    The correlation integral at embedding dimension :math:`m` is the
    share of pairs of :math:`m`-histories that stay within a radius
    :math:`\varepsilon` of each other in every coordinate,

    .. math::

       C_m = \frac{2}{n_m (n_m - 1)} \sum_{i < j}\;
       \prod_{k=0}^{m-1} 1\{\lvert y_{i+k} - y_{j+k} \rvert \le
       \varepsilon\},
       \qquad n_m = T - m + 1 .

    For an independent and identically distributed series
    :math:`C_m = C_1^m`, and

    .. math::

       W_m = \sqrt{n_m}\; \frac{C_m - C_1^m}{\sigma_m}
       \;\to\; \mathcal{N}(0, 1),

    .. math::

       \sigma_m^2 = 4 \Bigl[ K^m + 2 \sum_{j=1}^{m-1} K^{m-j} C^{2j}
       + (m - 1)^2 C^{2m} - m^2 K C^{2m-2} \Bigr] ,

    with :math:`C` the full-sample :math:`C_1` and :math:`K` the
    probability that two points both lie within :math:`\varepsilon` of a
    third. :math:`C_1` in the numerator is recomputed on the first
    :math:`n_m` points so that it is comparable with :math:`C_m`. The
    test has power against any departure from independence, linear or
    not, which is why it is run on the residuals of a fitted model.

    Args:
        y: ``(T,)`` series, typically residuals.
        dimension: Largest embedding dimension.
        epsilon: Radius :math:`\varepsilon`, in the units of ``y``.

    Returns:
        ``(statistics, pvalues)`` for :math:`m = 2, \dots,`
        ``dimension``, with two-sided standard normal p-values.

    Raises:
        NumericalError: If the radius leaves no pair close or every pair
            close, or the variance is not positive.

    Note:
        The pairwise indicator matrix is formed once and the
        :math:`m`-history matrices follow by shifting and multiplying, so
        the cost is :math:`O(m T^2)` time and three :math:`T \times T`
        float arrays of memory: 600 MB at 5,000 observations.

        The normal approximation is poor in short samples. On independent
        Gaussian series with a radius of 1.5 standard deviations the test
        at :math:`m = 2` rejected in 8.8% of samples of 200 and 5.3% of
        samples of 500 at the nominal 5%. A ``nan`` is close to nothing
        and passes through without an error. A dimension of one returns
        empty arrays and a negative radius is reported as an integral of
        zero.

    See Also:
        * :data:`~cultivars_engine._core._defaults._BDS_RADIUS` -- the
          default radius in standard deviations.
        * :func:`~cultivars.diagnostics.nonlinearity.bds` -- the public
          test.

    References:
        Brock, W. A., Dechert, W. D., Scheinkman, J. A., & LeBaron, B.
        (1996). A test for independence based on the correlation
        dimension. *Econometric Reviews*, 15(3), 197-235.

    Example:
        Independent draws pass. The logistic map is uncorrelated and
        fully determined by its last value, and fails by a wide margin:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> w, p = _bds(rng.standard_normal(500), 3, 1.0)
        >>> w.shape, bool(np.all(p > 0.001))
        ((2,), True)
        >>> x = np.empty(500)
        >>> x[0] = 0.3
        >>> for t in range(1, 500):
        ...     x[t] = 4.0 * x[t - 1] * (1.0 - x[t - 1])
        >>> bool(abs(np.corrcoef(x[1:], x[:-1])[0, 1]) < 0.15)
        True
        >>> bool(np.all(_bds(x, 3, x.std())[0] > 10.0))
        True
        >>> _bds(x, 2, 1e-12)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: a radius of 1e-12 leaves the correlation ...
    """
    count = y.shape[0]
    close = (np.abs(y[:, None] - y[None, :]) <= epsilon).astype(np.float64)
    np.fill_diagonal(close, 0.0)
    pairs = count * (count - 1)
    c_full = float(close.sum()) / pairs
    if c_full <= 0.0 or c_full >= 1.0:
        raise NumericalError(
            f"a radius of {epsilon:g} leaves the correlation integral at {c_full:g}; choose "
            "epsilon between half and twice the standard deviation."
        )
    rows = close.sum(axis=1)
    k_full = float((rows**2 - rows).sum()) / (count * (count - 1) * (count - 2))
    statistics = np.empty(dimension - 1)
    pvalues = np.empty(dimension - 1)
    history = close.copy()
    for m in range(2, dimension + 1):
        history = history[:-1, :-1] * close[m - 1 :, m - 1 :]
        n_m = count - m + 1
        c_m = float(history.sum()) / (n_m * (n_m - 1))
        one = close[:n_m, :n_m]
        c_1 = float(one.sum()) / (n_m * (n_m - 1))
        variance = k_full**m + 2.0 * sum(k_full ** (m - j) * c_full ** (2 * j) for j in range(1, m))
        variance += (m - 1) ** 2 * c_full ** (2 * m) - m**2 * k_full * c_full ** (2 * m - 2)
        variance *= 4.0
        if variance <= 0.0:
            raise NumericalError(
                f"the BDS variance is not positive at dimension {m}; the radius is too extreme."
            )
        statistics[m - 2] = np.sqrt(n_m) * (c_m - c_1**m) / np.sqrt(variance)
        pvalues[m - 2] = 2.0 * norm.sf(abs(statistics[m - 2]))
    return statistics, pvalues


def _hansen_threshold(
    y: npt.NDArray[np.float64],
    order: int,
    delays: tuple[int, ...],
    *,
    trim: float,
    n_grid: int,
    replications: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, int, npt.NDArray[np.float64]]:
    r"""Hansen's (1996) sup-F test of a threshold autoregression, simulated p-value.

    For a threshold :math:`\gamma` on :math:`z_t = y_{t-d}` the
    two-regime autoregression lets every coefficient differ between
    :math:`z_t \le \gamma` and :math:`z_t > \gamma`, and

    .. math::

       F_n = \sup_{d,\, \gamma}\;
       n\, \frac{S_0 - S_1(d, \gamma)}{S_1(d, \gamma)} ,

    with :math:`S_0` the residual sum of squares of the linear
    autoregression and :math:`S_1` that of the two-regime one, the
    supremum over a quantile grid of thresholds and the candidate delays.
    Under linearity the threshold is not identified, so the supremum has
    no chi-squared law. Hansen replaces the response by standard normal
    draws with the regressors and candidate splits held fixed and reads
    the p-value off the simulated supremum. Only the numerator changes
    across draws, so each candidate split is reduced once to orthonormal
    bases of its two regime blocks and every draw is projected on all of
    them at once. When several delays are passed the simulated supremum
    ranges over the same delays, which is the size-correct treatment of a
    searched delay.

    Args:
        y: ``(T,)`` series.
        order: Autoregressive order :math:`p`.
        delays: Candidate delays of the threshold variable.
        trim: Fraction of the sorted threshold variable excluded at each
            end of the grid.
        n_grid: Candidate thresholds per delay, on the quantile grid.
        replications: Simulated statistics behind the p-value.
        rng: Random generator.

    Returns:
        ``(statistic, pvalue, threshold, delay, simulated)``: the
        supremum, the share of simulated suprema at or above it, the
        maximizing threshold and delay, and the ``(replications,)``
        simulated statistics.

    Raises:
        NumericalError: If no split leaves more than :math:`p + 1`
            observations in each regime, or the linear fit is exact.

    Note:
        The simulation assumes homoskedastic errors; Hansen's
        heteroskedasticity-robust variant is not implemented. A split is
        admitted on its regime sizes alone: a regime whose design is rank
        deficient is not detected and overstates the fit. The bases take
        ``G * n * 2 (p + 1)`` floats for ``G`` admitted splits. ``trim``
        is not validated here, and an empty ``delays`` raises a raw
        ``ValueError``.

        On 600 linear AR(1) series of 200 observations, with 50 grid
        points and 400 replications, the test rejected in 4.7% at the
        nominal 5% and 10.0% at 10%.

    See Also:
        * :func:`_simulated_critical_values` -- critical values from the
          simulated statistics.
        * :func:`_tsay_arranged` -- a test that needs no grid.
        * :func:`~cultivars.diagnostics.nonlinearity.hansen_threshold` --
          the public test.

    References:
        Hansen, B. E. (1996). Inference when a nuisance parameter is not
        identified under the null hypothesis. *Econometrica*, 64(2),
        413-430.

    Example:
        A linear autoregression passes. A series whose coefficient
        switches at zero is rejected, with the threshold found near zero.
        A constant series has no threshold variable to split on:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(300)
        >>> y, x = np.zeros(300), np.zeros(300)
        >>> for t in range(1, 300):
        ...     y[t] = 0.5 * y[t - 1] + e[t]
        ...     x[t] = (0.8 if x[t - 1] <= 0.0 else -0.5) * x[t - 1] + e[t]
        >>> stat, p, r, d, sims = _hansen_threshold(
        ...     y, 1, (1,), trim=0.15, n_grid=50, replications=200, rng=rng
        ... )
        >>> d, sims.shape, bool(p > 0.01)
        (1, (200,), True)
        >>> stat, p, r, d, sims = _hansen_threshold(
        ...     x, 1, (1,), trim=0.15, n_grid=50, replications=200, rng=rng
        ... )
        >>> p, bool(abs(r) < 0.5)
        (0.0, True)
        >>> _hansen_threshold(
        ...     np.ones(60), 1, (1,), trim=0.15, n_grid=10, replications=10, rng=rng
        ... )  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: threshold grid search found no admissible ...
    """
    n = y.shape[0]
    start = max(order, max(delays))
    target = y[start:]
    count = target.shape[0]
    design = np.column_stack([np.ones(count), _lag_matrix(y, order, start=start)])
    width = design.shape[1]
    min_regime = width + 1
    q_full, _r = np.linalg.qr(design)
    ssr0 = float(target @ target) - float((q_full.T @ target) @ (q_full.T @ target))
    if ssr0 <= 1e-300:
        raise NumericalError("the linear autoregression fits exactly; the series is degenerate.")
    bases: list[npt.NDArray[np.float64]] = []
    labels: list[tuple[int, float]] = []
    for d in delays:
        z = y[start - d : n - d]
        for r in np.unique(np.quantile(z, np.linspace(trim, 1.0 - trim, n_grid))):
            lower = z <= r
            n_lo = int(lower.sum())
            if n_lo < min_regime or count - n_lo < min_regime:
                continue
            q_lo, _ = np.linalg.qr(design * lower[:, None])
            q_hi, _ = np.linalg.qr(design * (~lower)[:, None])
            bases.append(np.column_stack([q_lo, q_hi]))
            labels.append((d, float(r)))
    if not bases:
        raise NumericalError(
            "threshold grid search found no admissible split; relax trim or shorten order."
        )
    stack = np.stack(bases)  # (G, count, 2 width)
    fitted = np.einsum("gnk,n->gk", stack, target)
    ssr1 = float(target @ target) - np.einsum("gk,gk->g", fitted, fitted)
    ssr1 = np.maximum(ssr1, 1e-300)
    path = count * (ssr0 - ssr1) / ssr1
    best = int(np.argmax(path))
    statistic = float(path[best])
    draws = rng.standard_normal((count, replications))
    total = np.einsum("nr,nr->r", draws, draws)
    linear = q_full.T @ draws
    ssr0_sim = total - np.einsum("kr,kr->r", linear, linear)
    projected = np.einsum("gnk,nr->gkr", stack, draws)
    ssr1_sim = total[None, :] - np.einsum("gkr,gkr->gr", projected, projected)
    ssr1_sim = np.maximum(ssr1_sim, 1e-300)
    simulated = (count * (ssr0_sim[None, :] - ssr1_sim) / ssr1_sim).max(axis=0)
    pvalue = float((simulated >= statistic).mean())
    return statistic, pvalue, labels[best][1], labels[best][0], simulated


def _gph(y: npt.NDArray[np.float64], m: int) -> tuple[float, float]:
    r"""Geweke and Porter-Hudak's (1983) log-periodogram estimate of ``d``.

    Near frequency zero the spectral density of a fractionally integrated
    series behaves like :math:`\lvert 1 - e^{i\lambda} \rvert^{-2d}`, so
    over the first :math:`m` Fourier frequencies

    .. math::

       \log I(\lambda_j) = c - d\, \log\bigl(4 \sin^2(\lambda_j / 2)\bigr)
       + u_j, \qquad j = 1, \dots, m ,

    and :math:`\hat d` is minus the least-squares slope. The error is
    asymptotically the log of a :math:`\chi^2_2 / 2` variate, with
    variance :math:`\pi^2 / 6`, which gives

    .. math::

       \operatorname{se}(\hat d) =
       \sqrt{\frac{\pi^2}{6 \sum_j (x_j - \bar x)^2}}
       \;\approx\; \frac{\pi}{\sqrt{24 m}} ,

    with :math:`x_j` the regressor. Only the lowest frequencies enter, so
    the short-run dynamics need not be modelled; the price is a rate of
    :math:`\sqrt{m}` and not :math:`\sqrt{T}`.

    Args:
        y: ``(T,)`` series.
        m: Number of Fourier frequencies used.

    Returns:
        ``(d, se)``.

    Raises:
        NumericalError: If a periodogram ordinate is zero, so its log is
            undefined.

    Note:
        The bandwidth is the caller's and trades bias from the short-run
        dynamics, which grows with ``m``, against variance. No frequency
        is trimmed and no taper is applied. If ``m`` exceeds the
        :math:`\lfloor T/2 \rfloor` frequencies that exist, the
        regression runs on those and the standard error is theirs, while
        the caller still records ``m``. ``m`` of one or zero raises a raw
        ``ZeroDivisionError``.

        On 200 series of 1,000 observations with :math:`d = 0.3` and
        ``m = 31`` the estimates averaged 0.306 with a standard deviation
        of 0.138, against a reported standard error of 0.137.

    See Also:
        * :func:`_periodogram` -- the ordinates.
        * :func:`_local_whittle_d` and :func:`_exact_local_whittle` -- the
          likelihood-based estimators, with half the variance.
        * :func:`~cultivars_engine._core._validators._validate_semiparametric`
          -- which sets ``m`` for the public estimators.
        * :func:`~cultivars.diagnostics.long_memory.gph` -- the public
          estimator.

    References:
        Geweke, J., & Porter-Hudak, S. (1983). The estimation and
        application of long memory time series models. *Journal of Time
        Series Analysis*, 4(4), 221-238.

    Example:
        White noise has :math:`d = 0`, and the estimate is within three
        standard errors of it:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> d, se = _gph(rng.standard_normal(1000), 31)
        >>> bool(abs(d) < 3 * se), round(se, 3)
        (True, 0.137)
        >>> _gph(np.ones(100), 10)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: a periodogram ordinate is zero; the ...
    """
    freqs, ordinates = _periodogram(y)
    lam = freqs[:m]
    power = ordinates[:m]
    if np.any(power <= 0.0):
        raise NumericalError("a periodogram ordinate is zero; the series is degenerate.")
    regressor = np.log(4.0 * np.sin(lam / 2.0) ** 2)
    centered = regressor - regressor.mean()
    spread = float(centered @ centered)
    slope = float(centered @ (np.log(power) - np.log(power).mean())) / spread
    return -slope, float(np.sqrt(np.pi**2 / (6.0 * spread)))


def _exact_local_whittle(
    y: npt.NDArray[np.float64], m: int, *, bounds: tuple[float, float]
) -> tuple[float, float]:
    r"""Shimotsu and Phillips' (2005) exact local Whittle estimate, unknown mean.

    .. math::

       \hat d = \arg\min_{d}\;
       \Bigl[ \log \hat G(d) - \frac{2d}{m} \sum_{j=1}^{m} \log \lambda_j
       \Bigr],
       \qquad
       \hat G(d) = \frac{1}{m} \sum_{j=1}^{m}
       I_{\Delta^d (y - \hat\mu(d))}(\lambda_j) ,

    where the periodogram is that of the fractionally differenced,
    mean-adjusted series. Differencing the data, instead of multiplying
    the periodogram of the levels by :math:`\lambda_j^{2d}` as the local
    Whittle estimator does, keeps the estimator consistent with
    :math:`\sqrt{m}\,(\hat d - d) \to \mathcal{N}(0, 1/4)` for every
    :math:`d`, stationary or not. The mean is Shimotsu's (2010) weighted
    estimate

    .. math::

       \hat\mu(d) = w(d)\, \bar y + \bigl(1 - w(d)\bigr)\, y_1 ,

    with :math:`w = 1` for :math:`d \le 1/2`,
    :math:`w = \tfrac{1}{2}(1 + \cos 4\pi d)` between, and :math:`w = 0`
    for :math:`d \ge 3/4`, so that a stationary series is centered at its
    mean and a unit-root series at its first value.

    Args:
        y: ``(T,)`` series.
        m: Number of Fourier frequencies used.
        bounds: Search interval for :math:`d`.

    Returns:
        ``(d, se)`` with ``se = 1 / (2 sqrt(m))``.

    Note:
        The objective is minimized once over the interval by a bounded
        scalar search. Shimotsu's two-step estimator, which starts from a
        tapered estimate, is not implemented, and the search finds a
        local minimum. An estimate at a bound is returned like any other:
        a constant series and a series integrated beyond the upper bound
        both return the upper bound. Each evaluation is a convolution of
        cost :math:`O(T^2)`. ``m = 0`` returns an infinite standard
        error.

        On 200 series of 1,000 observations with ``m = 56``, the
        estimates averaged 0.291 at :math:`d = 0.3`, 0.996 at
        :math:`d = 1` and 1.404 at :math:`d = 1.4`, with standard
        deviations of 0.07 to 0.08 against the reported 0.067.

    See Also:
        * :func:`_local_whittle_d` -- the estimator for the stationary
          range.
        * :func:`~cultivars_engine._core._transforms._fractional_difference_weights`
          -- the filter :math:`\Delta^d`.
        * :func:`~cultivars.diagnostics.long_memory.exact_local_whittle`
          -- the public estimator.

    References:
        Shimotsu, K., & Phillips, P. C. B. (2005). Exact local Whittle
        estimation of fractional integration. *Annals of Statistics*,
        33(4), 1890-1933.

        Shimotsu, K. (2010). Exact local Whittle estimation of fractional
        integration with unknown mean and time trend. *Econometric
        Theory*, 26(2), 501-540.

    Example:
        A random walk is estimated near one, and the estimate does not
        depend on the level of the series:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> walk = np.cumsum(rng.standard_normal(500))
        >>> d, se = _exact_local_whittle(walk, 56, bounds=(-0.5, 2.0))
        >>> bool(abs(d - 1.0) < 3 * se), round(se, 4)
        (True, 0.0668)
        >>> shifted, _ = _exact_local_whittle(walk + 100.0, 56, bounds=(-0.5, 2.0))
        >>> bool(np.isclose(shifted, d, atol=1e-6))
        True
    """
    n = y.shape[0]
    lam = 2.0 * np.pi * np.arange(1, m + 1) / n
    log_lam_mean = float(np.log(lam).mean())
    first = float(y[0])
    mean = float(y.mean())

    def weight(d: float) -> float:
        """Weight of the sample mean in Shimotsu's (2010) mean estimate at ``d``."""
        if d <= 0.5:
            return 1.0
        if d >= 0.75:
            return 0.0
        return 0.5 * (1.0 + np.cos(4.0 * np.pi * d))

    def objective(d: float) -> float:
        """Exact local Whittle objective at ``d``; a large constant where it is undefined."""
        w = weight(d)
        centered = y - (w * mean + (1.0 - w) * first)
        differenced = np.convolve(centered, _fractional_difference_weights(d, n))[:n]
        transform = np.fft.rfft(differenced)[1 : m + 1]
        power = (np.abs(transform) ** 2) / n
        g = float(power.mean())
        if not np.isfinite(g) or g <= 0.0:
            return 1e10
        return float(np.log(g) - 2.0 * d * log_lam_mean)

    result = minimize_scalar(objective, bounds=bounds, method="bounded")
    return float(result.x), float(1.0 / (2.0 * np.sqrt(m)))


def _hegy_regressors(y: npt.NDArray[np.float64], period: int) -> npt.NDArray[np.float64]:
    r"""The HEGY level regressors, one block per unit root of ``1 - L^s``.

    The seasonal difference factors over the :math:`s` roots on the unit
    circle. For each root the series is filtered by :math:`1 - L^s` with
    that root's factor removed:

    .. math::

       x_{0,t} = \sum_{j=0}^{s-1} y_{t-j}, \qquad
       x_{1,t} = \sum_{j=0}^{s-1} \cos\bigl((j + 1)\pi\bigr)\, y_{t-j},

    .. math::

       x_{2k,t} = \sum_{j=0}^{s-1} \cos\bigl((j + 1)\theta_k\bigr)\,
       y_{t-j}, \qquad
       x_{2k+1,t} = -\sum_{j=0}^{s-1} \sin\bigl((j + 1)\theta_k\bigr)\,
       y_{t-j},

    for the harmonics :math:`\theta_k = 2\pi k / s`,
    :math:`k = 1, \dots, s/2 - 1`. The first keeps only the root at
    frequency zero, the second only the root at the Nyquist frequency,
    and each pair only the complex roots at :math:`\pm\theta_k`, so in
    the HEGY regression the coefficient on a column tests that root
    alone. At :math:`s = 4` the columns are Hylleberg et al.'s
    :math:`y_1`, :math:`y_2`, :math:`y_{3,t-1}` and :math:`y_{3,t}`, with
    the published signs.

    Args:
        y: ``(T,)`` series.
        period: Seasonal period :math:`s`, even and at least two.

    Returns:
        ``(T - s + 1, s)`` array whose row ``i`` holds the regressors at
        :math:`t = i + s - 1`, zero-based. The regression uses them
        lagged once.

    Note:
        The period is not validated. An odd period fails an ``assert``
        on the number of columns, and so returns an array of the wrong
        width when assertions are disabled.

    See Also:
        * :func:`_hegy_design` -- which lags and stacks them.
        * :func:`~cultivars_engine._core._spectra._seasonal_frequencies`
          -- the harmonics.
        * :func:`~cultivars_engine._core._validators._validate_seasonal`
          -- which refuses an odd period for the public tests.

    References:
        Hylleberg, S., Engle, R. F., Granger, C. W. J., & Yoo, B. S.
        (1990). Seasonal integration and cointegration. *Journal of
        Econometrics*, 44(1-2), 215-238.

        Beaulieu, J. J., & Miron, J. A. (1993). Seasonal unit roots in
        aggregate U.S. data. *Journal of Econometrics*, 55(1-2), 305-328.

    Example:
        The first row sums the first four values and alternates their
        signs:

        >>> import numpy as np
        >>> r = _hegy_regressors(np.arange(1.0, 9.0), 4)
        >>> r.shape, float(r[0, 0]), float(r[0, 1])
        ((5, 4), 10.0, -2.0)
        >>> bool(np.allclose(r[0, 2:], [-(3.0 - 1.0), -(4.0 - 2.0)]))
        True
    """
    n = y.shape[0]
    rows = n - period + 1
    lags = np.column_stack([y[period - 1 - j : n - j] for j in range(period)])  # (rows, s)
    j = np.arange(1, period + 1)
    columns = [lags.sum(axis=1), lags @ np.cos(np.pi * j)]
    for theta in _seasonal_frequencies(period):
        columns.append(lags @ np.cos(theta * j))
        columns.append(-(lags @ np.sin(theta * j)))
    out = np.column_stack(columns)
    assert out.shape == (rows, period)
    return out


def _seasonal_trig_columns(period: int, nobs: int, *, start: int = 1) -> npt.NDArray[np.float64]:
    r"""Trigonometric seasonal regressors, ordered by frequency.

    .. math::

       \cos(\theta_k t),\ \sin(\theta_k t), \quad
       k = 1, \dots, s/2 - 1, \qquad \text{then} \quad (-1)^t ,

    with :math:`\theta_k = 2\pi k / s`. Together with a constant the
    :math:`s - 1` columns span the same space as :math:`s` seasonal
    dummies, so the fit of a regression is the same under either
    parameterization; what the trigonometric form adds is that a test of
    one seasonal frequency selects a contiguous block, two columns for a
    harmonic and one for the Nyquist frequency.

    Args:
        period: Seasonal period :math:`s`, even.
        nobs: Number of rows.
        start: Time index :math:`t` of the first row.

    Returns:
        ``(nobs, s - 1)`` array.

    Note:
        The period is not validated. For an odd period the columns do not
        span the seasonal dummies: the top harmonic is missing and the
        last column is not a harmonic of the period.

    See Also:
        * :func:`_seasonal_deterministics` and :func:`_canova_hansen` --
          the callers.
        * :func:`~cultivars_engine._core._spectra._seasonal_frequencies`
          -- the harmonics.

    Example:
        With a constant the three quarterly columns have full rank over
        one year:

        >>> import numpy as np
        >>> columns = _seasonal_trig_columns(4, 4)
        >>> columns.round(6)
        array([[ 0.,  1., -1.],
               [-1.,  0.,  1.],
               [-0., -1., -1.],
               [ 1., -0.,  1.]])
        >>> int(np.linalg.matrix_rank(np.column_stack([np.ones(4), columns])))
        4
    """
    t = np.arange(start, start + nobs, dtype=np.float64)
    columns = []
    for theta in _seasonal_frequencies(period):
        columns.append(np.cos(theta * t))
        columns.append(np.sin(theta * t))
    columns.append(np.cos(np.pi * t))
    return np.column_stack(columns)


def _seasonal_deterministics(
    period: int, nobs: int, trend: str, *, seasonal: bool, start: int
) -> npt.NDArray[np.float64]:
    """Deterministic block of a seasonal regression: trend terms, then seasonal terms.

    Args:
        period: Seasonal period :math:`s`.
        nobs: Number of rows.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        seasonal: Whether the :math:`s - 1` trigonometric seasonal
            columns follow the trend terms.
        start: Time index of the first row.

    Returns:
        ``(nobs, d)`` array with :math:`d` zero, one or two trend columns
        plus :math:`s - 1` when ``seasonal`` is set.

    Raises:
        SpecificationError: If the trend code is unknown.

    Note:
        Seasonal columns without a constant (``trend="n"`` with
        ``seasonal=True``) give seasonal means that are restricted to sum
        to zero.

    See Also:
        * :func:`~cultivars_engine._core._matrices._deterministic_columns`
          -- the trend block.
        * :func:`_seasonal_trig_columns` -- the seasonal block.
        * :func:`_hegy_design` -- the caller.

    Example:
        >>> _seasonal_deterministics(4, 3, "c", seasonal=True, start=1).shape
        (3, 4)
        >>> _seasonal_deterministics(4, 3, "ct", seasonal=False, start=5)
        array([[1., 5.],
               [1., 6.],
               [1., 7.]])
    """
    blocks = [_deterministic_columns(trend, nobs, start=start)]
    if seasonal:
        blocks.append(_seasonal_trig_columns(period, nobs, start=start))
    return np.column_stack(blocks)


def _hegy_design(
    y: npt.NDArray[np.float64], period: int, trend: str, lags: int, *, seasonal: bool, drop: int = 0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    r"""Target, design and the offset of the level block in the HEGY regression.

    .. math::

       \Delta_s y_t = d_t^\top \gamma
       + \sum_{i=0}^{s-1} \pi_i\, x_{i,t-1}
       + \sum_{j=1}^{k} \phi_j\, \Delta_s y_{t-j} + e_t ,

    with :math:`\Delta_s = 1 - L^s`, :math:`x_i` the regressors of
    :func:`_hegy_regressors` and :math:`d_t` the block of
    :func:`_seasonal_deterministics`. The columns are the deterministic
    terms, the :math:`s` levels, then the :math:`k` lagged seasonal
    differences. The first usable row is
    :math:`t = s + \max(k, \text{drop})`, zero-based.

    Args:
        y: ``(T,)`` series.
        period: Seasonal period :math:`s`.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        lags: Augmentation lags :math:`k` of the seasonal difference.
        seasonal: Whether seasonal terms enter the deterministic block.
        drop: Leading observations to discard when that exceeds ``lags``,
            so that fits with different ``lags`` share one sample.

    Returns:
        ``(target, design, offset)`` with the level regressors at
        ``design[:, offset:offset + s]``.

    Raises:
        SpecificationError: If the trend code is unknown.

    Note:
        Nothing checks that rows remain; a series shorter than
        :math:`s + \max(k, \text{drop})` gives empty arrays or a raw
        error downstream.

    See Also:
        * :func:`_hegy_statistics` and :func:`_select_hegy_lags` -- which
          fit it.
        * :func:`_dickey_fuller_design` -- the non-seasonal counterpart.

    Example:
        >>> import numpy as np
        >>> y = np.arange(20.0) ** 2
        >>> target, design, offset = _hegy_design(y, 4, "c", 1, seasonal=False)
        >>> target.shape, design.shape, offset
        ((15,), (15, 6), 1)
        >>> bool(np.allclose(target, y[5:] - y[1:-4]))
        True
    """
    n = y.shape[0]
    start = period + max(lags, drop)
    target = y[start:] - y[start - period : n - period]
    count = target.shape[0]
    levels = _hegy_regressors(y, period)[start - period : start - period + count]
    seasonal_difference = y[period:] - y[:-period]
    augmentation = (
        _lag_matrix(seasonal_difference, lags, start=start - period)
        if lags
        else np.zeros((count, 0))
    )
    deterministic = _seasonal_deterministics(
        period, count, trend, seasonal=seasonal, start=start + 1
    )
    return target, np.column_stack([deterministic, levels, augmentation]), deterministic.shape[1]


def _hegy_statistics(
    y: npt.NDArray[np.float64], period: int, trend: str, lags: int, *, seasonal: bool
) -> tuple[npt.NDArray[np.float64], int]:
    r"""HEGY statistics: t at the two real roots, F at each harmonic, two joint F.

    From the regression of :func:`_hegy_design`,

    .. math::

       \bigl[\, t(\pi_0),\; t(\pi_{s/2}),\; F_1, \dots, F_{s/2-1},\;
       F_{\text{seasonal}},\; F_{\text{all}} \,\bigr] ,

    where :math:`t(\pi_0)` tests the root at frequency zero,
    :math:`t(\pi_{s/2})` the root at the Nyquist frequency, :math:`F_k`
    the pair of coefficients at the :math:`k`-th harmonic,
    :math:`F_{\text{seasonal}}` every coefficient except :math:`\pi_0`
    and :math:`F_{\text{all}}` all :math:`s` of them. Each null is a unit
    root at the frequencies concerned, so a coefficient of zero; the
    t-statistics reject for large negative values and the F statistics
    for large positive ones. None has a standard law under the null, so
    the p-values come from :func:`_hegy_null_draws`.

    Args:
        y: ``(T,)`` series.
        period: Seasonal period :math:`s`.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        lags: Augmentation lags of the seasonal difference.
        seasonal: Whether seasonal terms enter the deterministic block.

    Returns:
        ``(statistics, nobs)``: the :math:`s/2 + 3` statistics in the
        order above and the number of rows of the regression.

    Raises:
        NumericalError: If the regression has no degrees of freedom, fits
            exactly, or is singular.
        SpecificationError: If the trend code is unknown.

    Note:
        The F statistics are Wald statistics divided by the number of
        restrictions, with the residual variance on its degrees of
        freedom. At :math:`s = 2` there is no harmonic and
        :math:`F_{\text{seasonal}}` is the square of the Nyquist
        t-statistic.

    See Also:
        * :func:`_select_hegy_lags` -- the lag choice.
        * :func:`_hegy_null_draws` -- the null law.
        * :func:`_canova_hansen` -- the test with the opposite null.
        * :func:`~cultivars.diagnostics.seasonality.hegy` -- the public
          test.

    References:
        Hylleberg, S., Engle, R. F., Granger, C. W. J., & Yoo, B. S.
        (1990). Seasonal integration and cointegration. *Journal of
        Econometrics*, 44(1-2), 215-238.

        Ghysels, E., Lee, H. S., & Noh, J. (1994). Testing for unit roots
        in seasonal time series. *Journal of Econometrics*, 62(2),
        415-442.

    Example:
        A random walk has a unit root at frequency zero and none at the
        seasonal frequencies: the first statistic is small and the
        seasonal F is large.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = np.cumsum(rng.standard_normal(200))
        >>> stats, nobs = _hegy_statistics(y, 4, "c", 0, seasonal=True)
        >>> stats.shape, nobs
        ((5,), 196)
        >>> bool(stats[0] > -2.9), bool(stats[3] > 20.0)
        (True, True)
        >>> _hegy_statistics(y[:10], 4, "c", 3, seasonal=True)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the HEGY regression has 11 regressors on 3 ...
    """
    target, design, offset = _hegy_design(y, period, trend, lags, seasonal=seasonal)
    count, width = design.shape
    if count <= width:
        raise NumericalError(
            f"the HEGY regression has {width} regressors on {count} observations; shorten the lags."
        )
    beta, ssr = _ols(design, target)
    df = count - width
    if ssr <= 1e-300:
        raise NumericalError("the HEGY regression fits exactly; the series is degenerate.")
    sigma2 = ssr / df
    try:
        inverse = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the HEGY regression is singular; the series may be constant."
        ) from error
    pi = beta[offset : offset + period]
    covariance = sigma2 * inverse[offset : offset + period, offset : offset + period]

    def wald(indices: list[int]) -> float:
        """Wald statistic for the coefficients at ``indices``, per restriction."""
        block = covariance[np.ix_(indices, indices)]
        vector = pi[indices]
        return float(vector @ np.linalg.solve(block, vector)) / len(indices)

    statistics = [pi[0] / np.sqrt(covariance[0, 0]), pi[1] / np.sqrt(covariance[1, 1])]
    for k in range(period // 2 - 1):
        statistics.append(wald([2 + 2 * k, 3 + 2 * k]))
    statistics.append(wald(list(range(1, period))))
    statistics.append(wald(list(range(period))))
    return np.asarray(statistics, dtype=np.float64), count


def _select_hegy_lags(
    y: npt.NDArray[np.float64],
    period: int,
    trend: str,
    max_lags: int,
    method: str,
    *,
    seasonal: bool,
) -> int:
    r"""Choose the HEGY augmentation on a common sample.

    Every candidate :math:`k = 0, \dots, k_{\max}` is fitted on the rows
    that :math:`k_{\max}` leaves. ``"aic"`` and ``"bic"`` minimize

    .. math::

       \log \hat\sigma_k^2 + \frac{2K}{n}
       \qquad \text{and} \qquad
       \log \hat\sigma_k^2 + \frac{K \log n}{n} ,

    with :math:`K` regressors on :math:`n` rows; ``"t-stat"`` starts at
    :math:`k_{\max}` and drops the last lag until its t-ratio exceeds
    1.6449 in absolute value.

    Args:
        y: ``(T,)`` series.
        period: Seasonal period.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        max_lags: Largest augmentation considered, :math:`k_{\max}`.
        method: ``"aic"``, ``"bic"`` or ``"t-stat"``.
        seasonal: Whether seasonal terms enter the deterministic block.

    Returns:
        The chosen number of lags.

    Note:
        The method is not validated: any value other than ``"aic"`` and
        ``"t-stat"`` is treated as ``"bic"``, including ``"maic"``, which
        the Dickey-Fuller selection accepts. Ties keep the shorter lag.

    See Also:
        * :func:`_select_dickey_fuller_lags` -- the non-seasonal
          counterpart.
        * :func:`_hegy_design` -- the regression.
        * :func:`~cultivars.diagnostics.seasonality.hegy` -- which
          validates the method.

    Example:
        The seasonal difference of this series is an AR(1), which both
        criteria find:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(404)
        >>> d = np.zeros(404)
        >>> for t in range(1, 404):
        ...     d[t] = 0.6 * d[t - 1] + e[t]
        >>> y = np.zeros(404)
        >>> for t in range(4, 404):
        ...     y[t] = y[t - 4] + d[t]
        >>> _select_hegy_lags(y, 4, "c", 4, "bic", seasonal=True)
        1
        >>> _select_hegy_lags(y, 4, "c", 4, "no such rule", seasonal=True)
        1
    """
    if method == "t-stat":
        for lags in range(max_lags, 0, -1):
            target, design, _ = _hegy_design(
                y, period, trend, lags, seasonal=seasonal, drop=max_lags
            )
            beta, ssr = _ols(design, target)
            n_eff, k = design.shape
            sigma2 = ssr / (n_eff - k)
            inverse = np.linalg.pinv(design.T @ design)
            if abs(beta[-1]) / float(np.sqrt(sigma2 * inverse[-1, -1])) > 1.6449:
                return lags
        return 0
    best_lags, best_value = 0, np.inf
    for lags in range(max_lags + 1):
        target, design, _ = _hegy_design(y, period, trend, lags, seasonal=seasonal, drop=max_lags)
        _beta, ssr = _ols(design, target)
        n_eff, k = design.shape
        penalty = 2.0 * k / n_eff if method == "aic" else k * np.log(n_eff) / n_eff
        value = np.log(max(ssr / n_eff, 1e-300)) + penalty
        if value < best_value:
            best_lags, best_value = lags, value
    return best_lags


def _hegy_null_draws(
    period: int,
    nobs: int,
    trend: str,
    *,
    seasonal: bool,
    replications: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Draws of the HEGY statistics under a seasonal random walk.

    .. math::

       y_t = y_{t-s} + \varepsilon_t,
       \qquad \varepsilon_t \sim \mathcal{N}(0, 1) ,

    which has a unit root at every seasonal frequency and at zero. Each
    draw is a series of the length in hand, put through
    :func:`_hegy_statistics` with the same deterministic terms and no
    augmentation. Simulating the null at the sample size, instead of
    interpolating the published quarterly and monthly tables, gives every
    statistic its finite-sample law at once and works for any even
    period.

    Args:
        period: Seasonal period.
        nobs: Length of the series the test was run on.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        seasonal: Whether seasonal terms enter the deterministic block.
        replications: Number of draws.
        rng: Random generator.

    Returns:
        ``(replications, s / 2 + 3)`` draws in the order of
        :func:`_hegy_statistics`.

    Raises:
        NumericalError: If the sample is too short for the regression.

    Note:
        The augmentation of the test is not reproduced: the draws use the
        full length and no lags, where the test regression has lost
        ``lags`` rows and degrees of freedom. The limit law is the same;
        in a short sample with many lags the draws are for a slightly
        larger regression. The innovations are Gaussian. Each draw is one
        regression in a Python loop.

        For a quarterly series of 200 observations with a constant and
        seasonal terms, 3,000 draws gave 5% points of :math:`-2.80` and
        :math:`-2.85` for the two t-statistics and 6.53 for the harmonic
        F.

    See Also:
        * :func:`_simulated_critical_values` -- which turns the draws
          into p-values, with the lower tail for the first two columns.
        * :func:`~cultivars.diagnostics.seasonality.hegy` -- the public
          test.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> draws = _hegy_null_draws(4, 100, "c", seasonal=True, replications=50, rng=rng)
        >>> draws.shape, bool(np.quantile(draws[:, 0], 0.05) < -2.0)
        ((50, 5), True)
        >>> bool(np.all(draws[:, 2:] >= 0.0))
        True
    """
    draws = np.empty((replications, period // 2 + 3))
    for r in range(replications):
        y = rng.standard_normal(nobs)
        for phase in range(period):
            y[phase::period] = np.cumsum(y[phase::period])
        draws[r], _ = _hegy_statistics(y, period, trend, 0, seasonal=seasonal)
    return draws


def _von_mises_draws(
    q: int, *, n_draws: int, grid: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    r"""Draws of the generalized von Mises law of dimension ``q``.

    .. math::

       \mathrm{VM}(q) = \int_0^1 \lVert B_q(r) \rVert^2\, dr ,

    with :math:`B_q` a :math:`q`-dimensional Brownian bridge: the limit
    of the Canova-Hansen statistic for :math:`q` seasonal columns and, at
    :math:`q = 1`, of the KPSS statistic with a constant. The bridge is
    built from a random walk of ``grid`` steps and the integral taken as
    the average over the steps.

    Args:
        q: Dimension of the bridge.
        n_draws: Number of draws.
        grid: Steps of the random walk.
        rng: Random generator.

    Returns:
        ``(n_draws,)`` draws.

    Note:
        On a grid of 1,000 steps, 20,000 draws gave 5% points of 0.457,
        0.741 and 0.991 for :math:`q = 1, 2, 3`, where the tables give
        0.461, 0.749 and 1.01. The draws are generated in batches of
        about two million normal variates. ``q = 0`` raises a raw
        ``ZeroDivisionError``.

    See Also:
        * :func:`_canova_hansen` -- the statistic.
        * :func:`_bridge_functionals` -- the weighted functionals of the
          same bridge.
        * :func:`~cultivars.diagnostics.seasonality.canova_hansen` -- the
          public test.

    References:
        Canova, F., & Hansen, B. E. (1995). Are seasonal patterns constant
        over time? A test for seasonal stability. *Journal of Business &
        Economic Statistics*, 13(3), 237-252.

        Nyblom, J. (1989). Testing for the constancy of parameters over
        time. *Journal of the American Statistical Association*, 84(405),
        223-230.

    Example:
        The mean of the law is :math:`q / 6`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> draws = _von_mises_draws(1, n_draws=2000, grid=500, rng=rng)
        >>> bool(0.40 < np.quantile(draws, 0.95) < 0.53)
        True
        >>> pair = _von_mises_draws(2, n_draws=2000, grid=500, rng=rng)
        >>> bool(abs(draws.mean() - 1 / 6) < 0.02), bool(abs(pair.mean() - 2 / 6) < 0.03)
        (True, True)
    """
    s = np.arange(1, grid + 1) / grid
    out = np.empty(n_draws)
    batch = max(1, int(2e6 // (grid * q)))
    for start in range(0, n_draws, batch):
        size = min(batch, n_draws - start)
        increments = rng.standard_normal((size, grid, q)) / np.sqrt(grid)
        motion = np.cumsum(increments, axis=1)
        bridge = motion - s[None, :, None] * motion[:, -1:, :]
        out[start : start + size] = np.sum(bridge**2, axis=(1, 2)) / grid
    return out


def _canova_hansen(
    y: npt.NDArray[np.float64],
    period: int,
    trend: str,
    lags: int,
    *,
    bandwidth: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], int]:
    r"""Canova and Hansen's (1995) statistics for stable against unit-root seasonality.

    The series is regressed on the trend terms, the :math:`s - 1`
    trigonometric seasonal columns and ``lags`` of its own lags. With
    :math:`z_t` the seasonal columns of the frequency under test,
    :math:`\hat e_t` the residuals and
    :math:`F_t = \sum_{i \le t} z_i \hat e_i` the partial sums of the
    scores,

    .. math::

       L = \frac{1}{T^2} \sum_{t=1}^{T} F_t^\top\, \hat\Omega^{-1} F_t ,

    where :math:`\hat\Omega` is the Bartlett long-run covariance of
    :math:`z_t \hat e_t` through ``bandwidth`` lags. The null is that the
    seasonal pattern is deterministic, so its coefficients are constant;
    under the alternative they follow a random walk, a seasonal unit
    root, and the partial sums grow. :math:`L` converges to the
    generalized von Mises law of dimension :math:`q`, the number of
    columns tested: one at the Nyquist frequency, two at each harmonic
    and :math:`s - 1` jointly.

    Args:
        y: ``(T,)`` series.
        period: Seasonal period :math:`s`.
        trend: ``"n"``, ``"c"`` or ``"ct"``.
        lags: Lags of ``y`` among the regressors.
        bandwidth: Bartlett lags of the long-run covariance.

    Returns:
        ``(statistics, degrees, nobs)``: the statistics in the order
        Nyquist, each harmonic, joint; their dimensions :math:`q`; and
        the number of rows of the regression.

    Raises:
        NumericalError: If a long-run covariance block is exactly
            singular.
        SpecificationError: If the trend code is unknown.

    Note:
        The lags of ``y`` are there to absorb short-run autocorrelation;
        lags at the seasonal distance would absorb the seasonal unit
        root the test is looking for, so the count is kept well below the
        period. At :math:`s = 2` the Nyquist and the
        joint statistic are the same. Nothing is validated: a negative
        bandwidth acts as zero, and a constant series returns statistics
        computed from rounding error with no complaint.

        On 1,000 series of 200 observations with a deterministic
        quarterly pattern and four Bartlett lags, the joint test rejected
        in 4.3% and the Nyquist test in 5.1% at the nominal 5%. A
        seasonal random walk of the same length gave 3.1, 3.1 and 3.7
        against 5% points of 0.46, 0.75 and 1.01.

    See Also:
        * :func:`_von_mises_draws` -- the null law.
        * :func:`_seasonal_trig_columns` -- the columns under test.
        * :func:`_hegy_statistics` -- the test with the opposite null.
        * :func:`~cultivars.diagnostics.seasonality.canova_hansen` -- the
          public test.

    References:
        Canova, F., & Hansen, B. E. (1995). Are seasonal patterns constant
        over time? A test for seasonal stability. *Journal of Business &
        Economic Statistics*, 13(3), 237-252.

    Example:
        A fixed seasonal cycle in noise stays below the joint 5% point
        of 1.01; a seasonal random walk does not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> t = np.arange(400)
        >>> stable = np.cos(np.pi * t / 2) + rng.standard_normal(400)
        >>> stats, q, nobs = _canova_hansen(stable, 4, "c", 0, bandwidth=4)
        >>> q.tolist(), nobs, bool(stats[2] < 1.01)
        ([1, 2, 3], 400, True)
        >>> walk = rng.standard_normal(400)
        >>> for phase in range(4):
        ...     walk[phase::4] = np.cumsum(walk[phase::4])
        >>> bool(_canova_hansen(walk, 4, "c", 0, bandwidth=4)[0][2] > 1.01)
        True
    """
    target = y[lags:]
    count = target.shape[0]
    deterministic = _deterministic_columns(trend, count, start=lags + 1)
    seasonal = _seasonal_trig_columns(period, count, start=lags + 1)
    augmentation = _lag_matrix(y, lags, start=lags) if lags else np.zeros((count, 0))
    design = np.column_stack([deterministic, seasonal, augmentation])
    beta, _ssr = _ols(design, target)
    residual = target - design @ beta
    scores = seasonal * residual[:, None]
    meat = scores.T @ scores / count
    for lag in range(1, bandwidth + 1):
        weight = 1.0 - lag / (bandwidth + 1)
        cross = scores[lag:].T @ scores[:-lag] / count
        meat += weight * (cross + cross.T)
    partial = np.cumsum(scores, axis=0)
    harmonics = period // 2 - 1
    blocks = (
        [[period - 2]] + [[2 * k, 2 * k + 1] for k in range(harmonics)] + [list(range(period - 1))]
    )
    statistics = np.empty(len(blocks))
    degrees = np.empty(len(blocks), dtype=np.int64)
    for i, indices in enumerate(blocks):
        omega = meat[np.ix_(indices, indices)]
        f = partial[:, indices]
        try:
            solved = np.linalg.solve(omega, f.T)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "the long-run covariance of the seasonal scores is singular; the series may "
                "carry no variation at that frequency."
            ) from error
        statistics[i] = float(np.sum(f.T * solved)) / count**2
        degrees[i] = len(indices)
    return statistics, degrees, count


def _hamilton_regression(
    y: npt.NDArray[np.float64], horizon: int, lags: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Hamilton's (2018) regression filter.

    .. math::

       y_{t+h} = \beta_0 + \sum_{j=0}^{p-1} \beta_{j+1}\, y_{t-j}
       + v_{t+h} ,

    fitted by least squares. The fitted value is the trend at
    :math:`t + h`, what could be predicted :math:`h` steps ahead from the
    level's own recent history, and the residual :math:`\hat v_{t+h}` is
    the cycle. Unlike the Hodrick-Prescott filter the cycle at a date
    uses no observation after it, apart from the estimation of the
    coefficients, and it is stationary for a series integrated up to
    order :math:`p`.

    Args:
        y: ``(T,)`` series.
        horizon: Steps ahead :math:`h`; Hamilton uses two years, 8 for
            quarterly and 24 for monthly data.
        lags: Number of regressors :math:`p`; one year, 4 quarterly and
            12 monthly.

    Returns:
        ``(trend, cycle)``, each of length :math:`T - h - p + 1`; the
        first value is for observation :math:`h + p - 1`, zero-based.

    Raises:
        NumericalError: If no more than :math:`p + 1` rows remain.

    Note:
        The trend and the cycle add up to the series over the returned
        range, and the cycle is orthogonal to the regressors in sample.
        For a random walk the population coefficients are
        :math:`(0, 1, 0, \dots)` and the cycle is close to the
        :math:`h`-period difference. The counts are not validated: a
        horizon of zero regresses the series on itself and returns a
        cycle of zeros, and no lags return the deviation from the mean.

    See Also:
        * :func:`_ols` -- the fit.
        * :func:`_beveridge_nelson` -- a model-based trend.
        * :class:`~cultivars.spectral.filters.HamiltonFilter` -- the
          public filter.

    References:
        Hamilton, J. D. (2018). Why you should never use the
        Hodrick-Prescott filter. *Review of Economics and Statistics*,
        100(5), 831-843.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = np.cumsum(rng.standard_normal(200))
        >>> trend, cycle = _hamilton_regression(y, 8, 4)
        >>> trend.shape, bool(np.allclose(trend + cycle, y[11:]))
        ((189,), True)
        >>> bool(abs(cycle.mean()) < 1e-8), bool(abs(cycle @ y[3:192]) < 1e-6)
        (True, True)
        >>> _hamilton_regression(y[:14], 8, 4)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the Hamilton regression needs more than ...
    """
    offset = horizon + lags - 1
    count = y.shape[0] - offset
    if count <= lags + 1:
        raise NumericalError(
            f"the Hamilton regression needs more than {offset + lags + 1} observations; got "
            f"{y.shape[0]}."
        )
    target = y[offset:]
    design = np.column_stack(
        [np.ones(count), *(y[lags - 1 - j : lags - 1 - j + count] for j in range(lags))]
    )
    beta, _ssr = _ols(design, target)
    trend = design @ beta
    return trend, target - trend


def _beveridge_nelson(
    z: npt.NDArray[np.float64],
    resid: npt.NDArray[np.float64],
    ar: npt.NDArray[np.float64],
    ma: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    r"""Sum of all future forecasts of a demeaned ARMA series, in companion form.

    For the differences :math:`z_t = \phi(L)^{-1} \theta(L)\, e_t` write
    the state

    .. math::

       x_t = (z_t, \dots, z_{t-p+1},\; e_t, \dots, e_{t-q+1})^\top ,

    with :math:`z_t` always present, and let :math:`F` be the matrix that
    maps it to its one-step forecast, whose first row is
    :math:`(\phi_1, \dots, \phi_p, \theta_1, \dots, \theta_q)`. Then

    .. math::

       \sum_{k=1}^{\infty} \mathbb{E}_t\, z_{t+k}
       = e_1^\top F\, (I - F)^{-1} x_t .

    Added to the level, that sum is the Beveridge-Nelson trend, the
    long-horizon forecast of the level less its deterministic drift; its
    negative is the cycle.

    Args:
        z: ``(n,)`` demeaned first differences.
        resid: ``(n,)`` innovations aligned with ``z``.
        ar: ``(p,)`` autoregressive coefficients :math:`\phi`.
        ma: ``(q,)`` moving-average coefficients :math:`\theta`.

    Returns:
        ``(n,)`` forecast sums, zeros when :math:`p = q = 0`.

    Raises:
        NumericalError: If :math:`I - F` is singular, which is a unit
            root in the differences.

    Note:
        Stationarity is not checked beyond that: an explosive
        autoregression returns numbers that are not forecast sums. Lags
        before the sample are taken as zero, so the first
        :math:`\max(p, q) - 1` values are approximate. A residual array
        of another length raises a raw ``ValueError``.

    See Also:
        * :func:`_hamilton_regression` -- a regression-based
          alternative.
        * :class:`~cultivars.spectral.filters.BeveridgeNelsonDecomposition`
          -- the public decomposition, which fits the ARMA model.

    References:
        Beveridge, S., & Nelson, C. R. (1981). A new approach to
        decomposition of economic time series into permanent and
        transitory components with particular attention to measurement of
        the business cycle. *Journal of Monetary Economics*, 7(2),
        151-174.

        Morley, J. C. (2002). A state-space approach to calculating the
        Beveridge-Nelson decomposition. *Economics Letters*, 75(1),
        123-127.

    Example:
        For an AR(1) the sum is :math:`\phi / (1 - \phi)` times the
        current value, which is the value itself at :math:`\phi = 1/2`;
        for an MA(1) it is :math:`\theta` times the current innovation:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> e = rng.standard_normal(300)
        >>> z = np.zeros(300)
        >>> for t in range(1, 300):
        ...     z[t] = 0.5 * z[t - 1] + e[t]
        >>> s = _beveridge_nelson(z, e, np.array([0.5]), np.zeros(0))
        >>> bool(np.allclose(s, z))
        True
        >>> ma = e.copy()
        >>> ma[1:] += 0.4 * e[:-1]
        >>> s = _beveridge_nelson(ma, e, np.zeros(0), np.array([0.4]))
        >>> bool(np.allclose(s, 0.4 * e))
        True
        >>> _beveridge_nelson(z, e, np.array([1.0]), np.zeros(0))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the differenced series has a unit root; ...
    """
    p, q = ar.shape[0], ma.shape[0]
    if p + q == 0:
        return np.zeros_like(z)
    width = max(p, 1)
    size = width + q
    companion = np.zeros((size, size))
    companion[0, :p] = ar
    companion[0, width:] = ma
    for i in range(1, p):
        companion[i, i - 1] = 1.0
    for i in range(width + 1, size):
        companion[i, i - 1] = 1.0
    try:
        weights = np.linalg.solve((np.eye(size) - companion).T, companion[0])
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the differenced series has a unit root; the Beveridge-Nelson trend is undefined."
        ) from error
    n = z.shape[0]
    state = np.zeros((n, size))
    for j in range(width):
        state[j:, j] = z[: n - j]
    for j in range(q):
        state[j:, width + j] = resid[: n - j]
    return state @ weights


def _candidate_turns(
    y: npt.NDArray[np.float64], window: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    r"""Local maxima and minima over a two-sided window.

    .. math::

       t \text{ is a peak if } y_t > y_{t \pm k}
       \text{ for } k = 1, \dots, K,

    and a trough with the inequality reversed. This is the first step of
    the Bry-Boschan procedure in Harding and Pagan's quarterly form: a
    turning point is a point higher, or lower, than everything within
    :math:`K` observations on either side.

    Args:
        y: ``(T,)`` series, usually in logs.
        window: Half-width :math:`K`; 2 for quarterly and 5 for monthly
            data.

    Returns:
        ``(peaks, troughs)`` as increasing zero-based index arrays.

    Note:
        The first and the last :math:`K` observations cannot qualify.
        The inequalities are strict, so a flat top or bottom of two equal
        values yields no turn. A ``nan`` is never a turn and prevents the
        points within :math:`K` of it from being one, without an error.
        A window of zero marks every observation as a peak.

    See Also:
        * :func:`_alternate_turns` and :func:`_enforce_durations` -- the
          steps that follow.
        * :class:`~cultivars.spectral.cycles.TurningPoints` -- the public
          dating rule.

    References:
        Bry, G., & Boschan, C. (1971). *Cyclical Analysis of Time Series:
        Selected Procedures and Computer Programs*. NBER.

        Harding, D., & Pagan, A. (2002). Dissecting the cycle: A
        methodological investigation. *Journal of Monetary Economics*,
        49(2), 365-381.

    Example:
        >>> import numpy as np
        >>> y = np.array([0.0, 1.0, 3.0, 1.0, 0.0, 2.0, 4.0, 2.0, 1.0])
        >>> peaks, troughs = _candidate_turns(y, 2)
        >>> peaks.tolist(), troughs.tolist()
        ([2, 6], [4])
        >>> flat = np.array([0.0, 1.0, 3.0, 3.0, 1.0, 0.0])
        >>> [turns.tolist() for turns in _candidate_turns(flat, 2)]
        [[], []]
    """
    n = y.shape[0]
    peaks, troughs = [], []
    for t in range(window, n - window):
        neighbours = np.concatenate([y[t - window : t], y[t + 1 : t + window + 1]])
        if np.all(y[t] > neighbours):
            peaks.append(t)
        elif np.all(y[t] < neighbours):
            troughs.append(t)
    return np.asarray(peaks, dtype=np.int64), np.asarray(troughs, dtype=np.int64)


def _alternate_turns(
    y: npt.NDArray[np.float64], peaks: npt.NDArray[np.int64], troughs: npt.NDArray[np.int64]
) -> list[tuple[int, bool]]:
    """Merge candidate peaks and troughs into a strictly alternating sequence.

    Of a run of peaks with no trough between them the highest survives,
    and of a run of troughs the lowest, so that the sequence reads peak,
    trough, peak and so on.

    Args:
        y: ``(T,)`` series the turns were found in.
        peaks: Candidate peak indices.
        troughs: Candidate trough indices.

    Returns:
        ``[(index, is_peak), ...]`` in time order.

    Note:
        Of two equal extremes the earlier is kept.

    See Also:
        * :func:`_candidate_turns` -- which supplies the candidates.
        * :func:`_enforce_durations` -- the censoring step.

    Example:
        Two peaks without a trough between them leave the higher:

        >>> import numpy as np
        >>> y = np.array([0.0, 3.0, 2.0, 4.0, 0.0, 1.0])
        >>> _alternate_turns(y, np.array([1, 3]), np.array([4]))
        [(3, True), (4, False)]
        >>> _alternate_turns(y, np.array([], dtype=int), np.array([], dtype=int))
        []
    """
    turns = sorted([(int(i), True) for i in peaks] + [(int(i), False) for i in troughs])
    merged: list[tuple[int, bool]] = []
    for index, is_peak in turns:
        if merged and merged[-1][1] == is_peak:
            previous = merged[-1][0]
            better = y[index] > y[previous] if is_peak else y[index] < y[previous]
            if better:
                merged[-1] = (index, is_peak)
        else:
            merged.append((index, is_peak))
    return merged


def _enforce_durations(
    y: npt.NDArray[np.float64], turns: list[tuple[int, bool]], min_phase: int, min_cycle: int
) -> list[tuple[int, bool]]:
    """Drop turns until every phase and every cycle meets its minimum length.

    A phase is the stretch between consecutive turns and a cycle the
    stretch between turns of the same kind, peak to peak or trough to
    trough. The rule is applied in passes until nothing changes:

    * a phase shorter than ``min_phase`` loses both its ends;
    * otherwise a cycle shorter than ``min_cycle`` loses the two ends of
      its smaller-amplitude phase.

    Turns go in adjacent pairs, which keeps the sequence alternating.

    Args:
        y: ``(T,)`` series the turns were found in.
        turns: Alternating ``(index, is_peak)`` pairs in time order.
        min_phase: Minimum phase length in observations; 2 quarterly.
        min_cycle: Minimum cycle length in observations; 5 quarterly.

    Returns:
        The surviving turns, in time order.

    Warning:
        After a pair is removed the surviving turns are not compared
        again, so a dated peak need not be the highest point of its
        expansion, nor a dated trough the lowest of its contraction. If a
        short phase runs from a trough to a peak that is higher than the
        preceding peak, both go and the lower, earlier peak stays as the
        date of the expansion's end. The example pins this.

    Note:
        The distance from the first and the last turn to the ends of the
        sample is not examined. The input is assumed to alternate and is
        not checked.

    See Also:
        * :func:`_alternate_turns` -- which produces the input.
        * :class:`~cultivars.spectral.cycles.TurningPoints` -- the public
          dating rule, which holds the minimum lengths.

    References:
        Harding, D., & Pagan, A. (2002). Dissecting the cycle: A
        methodological investigation. *Journal of Monetary Economics*,
        49(2), 365-381.

    Example:
        A cycle of two observations between the first and the second
        peak is too short; its first phase is the smaller and goes:

        >>> import numpy as np
        >>> y = np.array([0.0, 3.0, 2.9, 3.1, 0.0, 1.0, 5.0, 1.0])
        >>> turns = [(1, True), (2, False), (3, True), (4, False), (6, True)]
        >>> _enforce_durations(y, turns, 1, 3)
        [(3, True), (4, False), (6, True)]

        Here the trough at 8 and the peak at 9 are one observation apart
        and are removed together, which leaves the peak at 4, of height
        3, although the series reaches 6 before the trough at 15:

        >>> y = np.array([0, 1, 2, 2.5, 3, 2.8, 2.5, 2, 1, 6, 4, 3, 2.5, 2, 1, 0, 1, 2, 3, 4])
        >>> turns = [(4, True), (8, False), (9, True), (15, False)]
        >>> _enforce_durations(y, turns, 2, 5)
        [(4, True), (15, False)]
        >>> float(y[4]), float(y[4:15].max())
        (3.0, 6.0)
    """
    current = list(turns)
    while len(current) >= 2:
        short = next(
            (i for i in range(len(current) - 1) if current[i + 1][0] - current[i][0] < min_phase),
            None,
        )
        if short is not None:
            del current[short : short + 2]
            continue
        brief = next(
            (i for i in range(len(current) - 2) if current[i + 2][0] - current[i][0] < min_cycle),
            None,
        )
        if brief is None:
            break
        first = abs(y[current[brief + 1][0]] - y[current[brief][0]])
        second = abs(y[current[brief + 2][0]] - y[current[brief + 1][0]])
        start = brief if first <= second else brief + 1
        del current[start : start + 2]
    return current
