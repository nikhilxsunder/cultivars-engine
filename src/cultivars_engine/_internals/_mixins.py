# filepath: /src/cultivars_engine/_internals/_mixins.py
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

r"""Behavior mixins: optional capabilities a public result opts into.

A result declares what it can do by what it inherits. Three of the
capabilities here are one test under three names. A lag polynomial
:math:`c(z) = 1 - c_1 z - \cdots - c_p z^p`, scalar or matrix, defines a
stable recursion exactly when

.. math::

   \det c(z) \neq 0 \quad \text{for } |z| \le 1
   \qquad \Longleftrightarrow \qquad
   \rho(C) < 1 ,

with :math:`C` the companion matrix of the coefficients and :math:`\rho`
its spectral radius. Applied to an autoregressive polynomial this is
stationarity, to a moving-average polynomial with its sign flipped it is
invertibility, and to the coefficient matrices of a vector autoregression
it is the stability that every impulse response presumes. The comparison
mixin reads the three criteria

.. math::

   \mathrm{AIC} = -2\ell + 2k, \qquad
   \mathrm{BIC} = -2\ell + k \log n, \qquad
   \mathrm{HQIC} = -2\ell + 2k \log\log n ,

from the maximized log likelihood :math:`\ell`, the parameter count
:math:`k` and the number of observations :math:`n` of the host.

Two commitments shape the module. First, a mixin holds no data. Every
class declares ``__slots__ = ()`` and no fields of its own: it annotates
the attributes it reads and the concrete result declares them, which is
what lets several mixins compose onto one frozen slotted dataclass
without the ``multiple bases have instance lay-out conflict`` that
field-carrying bases would cause. Second, the split is by capability and
not by family, so the same rendering, comparison and frame conversion
serve a univariate fit, a vector system and a set of posterior draws.

Layout. The mixins, by what the host must supply:

* :class:`_StationarityMixin`, :class:`_InvertibilityMixin` and
  :class:`_ConditionalVarianceMixin` read one array of a univariate
  result: ``ar_params``, ``ma_params``, ``conditional_variance``.
* :class:`_SummaryMixin`, :class:`_SeriesMixin` and
  :class:`_ComparisonMixin` give any result its rendering, its
  per-observation frame and its criterion-named ranking.
* :class:`_VectorInferenceMixin` is what a vector model's estimated
  coefficients support: labelled estimates, standard errors, Granger
  causality and the residual tests.
* :class:`_VectorPropagationMixin` is what a closed vector system
  supports: the companion matrix, the moving-average representation,
  impulse responses, variance decompositions, forecasts and simulation.
  :class:`_ConditionalSystemMixin` is its refusing counterpart for a
  family with no closed system.
* :class:`_ConvergenceMixin` and :class:`_ReplicationMixin` read the
  retained draws of a sampled result.

Note:
    The order of the bases matters only for ``__repr__``. A result that
    mixes in :class:`_SummaryMixin` is declared with ``repr=False``,
    because a dataclass otherwise writes its own ``__repr__`` onto the
    class and the summary is never reached.

References:
    Engle, R. F. (1982). Autoregressive conditional heteroscedasticity
    with estimates of the variance of United Kingdom inflation.
    *Econometrica*, 50(4), 987-1007.

    Hosking, J. R. M. (1980). The multivariate portmanteau statistic.
    *Journal of the American Statistical Association*, 75(371), 602-608.

    Jarque, C. M., & Bera, A. K. (1987). A test for normality of
    observations and regression residuals. *International Statistical
    Review*, 55(2), 163-172.

    Lutkepohl, H. (2005). *New Introduction to Multiple Time Series
    Analysis*. Springer.

    Pesaran, H. H., & Shin, Y. (1998). Generalized impulse response
    analysis in linear multivariate models. *Economics Letters*, 58(1),
    17-29.

Example:
    Two mixins composed onto one frozen, slotted record. The record
    declares the arrays; the mixins supply the readings:

    >>> import numpy as np
    >>> from dataclasses import dataclass
    >>> from cultivars_engine._internals._mixins import (
    ...     _InvertibilityMixin,
    ...     _StationarityMixin,
    ... )
    >>> @dataclass(frozen=True, slots=True)
    ... class Fit(_StationarityMixin, _InvertibilityMixin):
    ...     ar_params: np.ndarray
    ...     ma_params: np.ndarray
    >>> fit = Fit(ar_params=np.array([0.5, 0.3]), ma_params=np.array([0.5]))
    >>> fit.is_stationary, fit.is_invertible
    (True, True)
    >>> round(fit.stability.max_modulus, 4), round(fit.invertibility.max_modulus, 4)
    (0.8521, 0.5)
    >>> Fit(ar_params=np.array([1.0]), ma_params=np.array([1.5])).is_stationary
    False
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import Field, fields
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2

from .._core._containers import (
    _InformationCriteria,
    _SummaryTable,
)
from .._core._converters import (
    _to_pandas_frame,
    _to_polars_frame,
)
from .._core._defaults import (
    _MIN_ESS_PER_CHAIN,
    _RHAT_TOL,
    _SIMULATION_BURN,
)
from .._core._matrices import (
    _companion_matrix,
    _deterministic_columns,
)
from .._core._notes import _NO_CLOSED_SYSTEM
from .._core._protocols import Identification
from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._assessments import _StabilityAssessment
from ._covariances import _CoefficientCovariance
from ._inferences import _CoefficientInference
from ._simulators import _simulate_vector_autoregression
from ._tests import _ConvergenceTest, _LikelihoodRatioTest, _WaldTest

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

__all__ = [
    "_ComparisonMixin",
    "_ConditionalSystemMixin",
    "_ConditionalVarianceMixin",
    "_ConvergenceMixin",
    "_InvertibilityMixin",
    "_ReplicationMixin",
    "_SeriesMixin",
    "_StationarityMixin",
    "_SummaryMixin",
    "_VectorInferenceMixin",
    "_VectorPropagationMixin",
]


class _StationarityMixin:
    """Stationarity assessment over an autoregressive polynomial.

    The concrete result declares ``ar_params``. Results whose stationarity is
    governed by a *composed* polynomial -- seasonal times non-seasonal AR in
    SARIMA -- override :meth:`_stationarity_ar` to return that expansion;
    assessing the raw non-seasonal block alone would silently pass a model with
    an explosive seasonal root.

    Not applied to Markov-switching results: their ``ar_params`` is ``(K, p)``
    and no single companion polynomial describes the process.

    See Also:
        * :meth:`._StabilityAssessment.assess_stability` -- the companion
          eigenvalue test behind both properties.
        * :class:`~cultivars_engine._internals._mixins._InvertibilityMixin` --
          the same test on a moving-average polynomial.
        * :attr:`~cultivars.univariate.autoregression.ARResult.is_stationary` --
          the property on a public result.

    Example:
        A host that composes two polynomials overrides the hook, and the
        verdict follows the product: a seasonal factor on the unit circle
        fails a model whose non-seasonal block alone would pass.

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import _StationarityMixin
        >>> @dataclass(frozen=True, slots=True)
        ... class Fit(_StationarityMixin):
        ...     ar_params: np.ndarray
        >>> Fit(np.array([0.5])).is_stationary
        True
        >>> class Seasonal(Fit):
        ...     __slots__ = ()
        ...
        ...     def _stationarity_ar(self):
        ...         seasonal = np.array([1.0, 0.0, 0.0, 0.0, -1.0])
        ...         product = np.convolve(np.r_[1.0, -self.ar_params], seasonal)
        ...         return -product[1:]
        >>> fit = Seasonal(np.array([0.5]))
        >>> fit.is_stationary, fit.stability.n_unit_roots
        (False, 4)
    """

    __slots__ = ()

    ar_params: npt.NDArray[np.float64]
    r"""Autoregressive coefficients of the host record.

    Read by the stationarity check, in the convention
    :math:`y_t = \phi_1 y_{t-1} + \cdots + \phi_p y_{t-p} + \varepsilon_t`.
    """

    def _stationarity_ar(self) -> npt.NDArray[np.float64]:
        r"""The polynomial whose roots determine stationarity.

        Returns:
            The coefficients :math:`c_1, \ldots, c_p` of
            :math:`1 - c_1 z - \cdots - c_p z^p`. The default is ``ar_params``;
            a host whose dynamics are a product of polynomials returns the
            expanded product.
        """
        return self.ar_params

    @property
    def stability(self) -> _StabilityAssessment:
        """Full eigenvalue verdict for the autoregressive polynomial.

        The :class:`._StabilityAssessment` of the polynomial returned by
        ``_stationarity_ar``, with the eigenvalues, the largest modulus and
        the counts of unit and explosive roots.
        """
        return _StabilityAssessment.assess_stability(self._stationarity_ar())

    @property
    def is_stationary(self) -> bool:
        """Whether every companion eigenvalue lies inside the unit circle.

        The ``is_stable`` field of ``stability``. A root on the unit circle,
        to the tolerance of the assessment, reads as not stationary.
        """
        return self.stability.is_stable


class _ConditionalVarianceMixin:
    """Volatility surface for results carrying a conditional-variance path.

    Reads ``conditional_variance``, which is deliberately a different name from
    the scalar ``sigma2`` on homoskedastic mean models: one is a path of shape
    ``(nobs,)``, the other a single float, and overloading one name across both
    shapes invites silent shape bugs downstream.

    See Also:
        * :attr:`~cultivars.univariate.conditional_variance.GARCHResult.conditional_volatility`
          -- the property on a public result.

    Example:
        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import _ConditionalVarianceMixin
        >>> @dataclass(frozen=True, slots=True)
        ... class Fit(_ConditionalVarianceMixin):
        ...     conditional_variance: np.ndarray
        >>> Fit(np.array([1.0, 4.0, 0.25])).conditional_volatility
        array([1. , 2. , 0.5])
    """

    __slots__ = ()

    conditional_variance: npt.NDArray[np.float64]
    """Fitted conditional variance path of the host record."""

    @property
    def conditional_volatility(self) -> npt.NDArray[np.float64]:
        """Conditional standard deviation, ``sqrt(conditional_variance)``.

        Shape ``(nobs,)``, in the units of the series, which is the scale a
        plot beside the data or a value-at-risk calculation wants.
        """
        return np.sqrt(self.conditional_variance)


class _SummaryMixin:
    """Text, notebook, and dataframe rendering for a fitted result.

    The concrete result supplies ``_summary_table``; everything a user
    touches -- ``print(res)``, a bare ``res`` in a notebook cell,
    ``res.summary().to_pandas()`` -- is derived from that one method, so a
    family adds display by describing its own summary rather than by writing
    four renderers.

    Results that mix this in must be declared ``@dataclass(..., repr=False)``.
    A dataclass writes ``__repr__`` onto the class itself, and a method defined
    on the class always wins over one inherited from a base, so the generated
    field dump would silently shadow the summary.

    See Also:
        * :class:`~cultivars_engine._core._containers._SummaryTable` -- the
          table every renderer draws from.
        * :meth:`~cultivars.univariate.autoregression.ARResult.summary` -- the
          method on a public result.

    Example:
        One method on the host gives it a repr, a string form, an HTML form
        and a table object:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._mixins import (
        ...     _ComparisonMixin,
        ...     _SeriesMixin,
        ...     _SummaryMixin,
        ... )
        >>> @dataclass(frozen=True, slots=True, repr=False)
        ... class Fit(_SummaryMixin, _SeriesMixin, _ComparisonMixin):
        ...     endog: np.ndarray
        ...     fittedvalues: np.ndarray
        ...     resid: np.ndarray
        ...     llf: float
        ...     nobs: int
        ...     n_params: float
        ...     label: str
        ...
        ...     def _comparison_label(self):
        ...         return self.label
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(
        ...             title=f"{self.label} Results",
        ...             metadata=(("Log-likelihood", f"{self.llf:.2f}"),),
        ...             columns=("", "value"),
        ...             rows=(("n_params", f"{self.n_params:g}"),),
        ...         )
        >>> y = np.array([1.0, 2.0, 3.0])
        >>> small = Fit(y, y - 0.1, np.full(3, 0.1), -120.0, 100, 3.0, "AR(1)")
        >>> large = Fit(y, y - 0.05, np.full(3, 0.05), -116.0, 100, 5.0, "AR(3)")

        >>> small
                                         AR(1) Results
        ================================================================================
        Log-likelihood:                -120.00
        --------------------------------------------------------------------------------
                     value
        n_params         3
        ================================================================================
        >>> str(small) == repr(small), small.summary().title
        (True, 'AR(1) Results')
        >>> small._repr_html_().startswith("<div")
        True
    """

    __slots__ = ()

    def _summary_table(self) -> _SummaryTable:
        """Build the structured summary for this result.

        Returns:
            The :class:`~cultivars_engine._core._containers._SummaryTable`
            every renderer draws from.

        Note:
            Raises :class:`NotImplementedError` when the concrete result does
            not supply one.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _summary_table() to be displayable."
        )

    def summary(self) -> _SummaryTable:
        """The estimation summary, renderable as text, HTML, or a dataframe.

        Returns:
            The :class:`~cultivars_engine._core._containers._SummaryTable`
            built by ``_summary_table``, unchanged.
        """
        return self._summary_table()

    def __repr__(self) -> str:
        """Render the summary, so a bare result in a REPL is readable.

        Returns:
            The text form of the summary table.
        """
        return self._summary_table().to_text()

    def __str__(self) -> str:
        """Render the summary.

        Returns:
            The text form of the summary table.
        """
        return self._summary_table().to_text()

    def _repr_html_(self) -> str:
        """Render the summary as HTML for Jupyter.

        Returns:
            The HTML form of the summary table.
        """
        return self._summary_table()._repr_html_()


class _SeriesMixin:
    """Dataframe interop for the per-observation outputs of a fit.

    Exposes the aligned series a user actually wants to plot or join --
    observed, fitted, residual -- as a dict of arrays, and converts that same
    mapping to pandas or polars on demand. Families with extra aligned series,
    such as a conditional-variance path, extend ``_series`` rather than
    reimplementing the converters.

    See Also:
        * :meth:`~cultivars.univariate.autoregression.ARResult.to_pandas` -- the
          conversion on a public result.
        * :func:`~cultivars_engine._core._converters._to_pandas_frame` -- builds
          the frame, and imports pandas only then.

    Example:
        The observed series is trimmed to the effective sample, so a fit
        that conditions on one presample observation aligns three columns
        of the same length:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._mixins import (
        ...     _ComparisonMixin,
        ...     _SeriesMixin,
        ...     _SummaryMixin,
        ... )
        >>> @dataclass(frozen=True, slots=True, repr=False)
        ... class Fit(_SummaryMixin, _SeriesMixin, _ComparisonMixin):
        ...     endog: np.ndarray
        ...     fittedvalues: np.ndarray
        ...     resid: np.ndarray
        ...     llf: float
        ...     nobs: int
        ...     n_params: float
        ...     label: str
        ...
        ...     def _comparison_label(self):
        ...         return self.label
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(
        ...             title=f"{self.label} Results",
        ...             metadata=(("Log-likelihood", f"{self.llf:.2f}"),),
        ...             columns=("", "value"),
        ...             rows=(("n_params", f"{self.n_params:g}"),),
        ...         )
        >>> y = np.array([1.0, 2.0, 3.0])
        >>> small = Fit(y, y - 0.1, np.full(3, 0.1), -120.0, 100, 3.0, "AR(1)")
        >>> large = Fit(y, y - 0.05, np.full(3, 0.05), -116.0, 100, 5.0, "AR(3)")

        >>> levels = np.array([0.0, 1.0, 2.0, 3.0])
        >>> fit = Fit(levels, y - 0.1, np.full(3, 0.1), -120.0, 3, 3.0, "AR(1)")
        >>> {name: column.tolist() for name, column in fit.to_dict().items()}
        {'observed': [1.0, 2.0, 3.0], 'fitted': [0.9, 1.9, 2.9], 'resid': [0.1, 0.1, 0.1]}
        >>> fit.to_pandas(index=["a", "b", "c"]).shape
        (3, 3)
    """

    __slots__ = ()

    endog: npt.NDArray[np.float64]
    """The observed series of the host record."""
    fittedvalues: npt.NDArray[np.float64]
    """Fitted values of the host record."""
    resid: npt.NDArray[np.float64]
    """Residuals of the host record."""

    def _series(self) -> dict[str, npt.NDArray[np.float64]]:
        """The aligned per-observation outputs, keyed by column name.

        Returns:
            A mapping whose values all share a length. The observed series is
            trimmed to the effective sample so every column aligns.
        """
        fitted = self.fittedvalues
        return {
            "observed": self.endog[self.endog.shape[0] - fitted.shape[0] :],
            "fitted": fitted,
            "resid": self.resid,
        }

    def to_dict(self) -> dict[str, npt.NDArray[np.float64]]:
        """The aligned per-observation outputs as plain numpy arrays.

        Returns:
            The mapping built by ``_series``: ``observed``, ``fitted`` and
            ``resid`` by default, each of the effective sample's length.
        """
        return self._series()

    def to_pandas(self, *, index: npt.ArrayLike | None = None) -> pd.DataFrame:
        """The aligned per-observation outputs as a pandas frame.

        Args:
            index: Optional row index, typically the observation dates for the
                effective sample.

        Returns:
            A :class:`pandas.DataFrame` with one column per aligned series.

        Note:
            Raises :class:`ImportError` if pandas is not installed, and the
            :class:`ValueError` pandas raises if ``index`` is not of the
            effective sample's length.
        """
        return _to_pandas_frame(self._series(), index=index, index_name="obs")

    def to_polars(self) -> pl.DataFrame:
        """The aligned per-observation outputs as a polars frame.

        Returns:
            A :class:`polars.DataFrame` with one column per aligned series.

        Note:
            Raises :class:`ImportError` if polars is not installed.
        """
        return _to_polars_frame(self._series())


class _ComparisonMixin:
    """Explicit, criterion-named comparison between fitted results.

    Deliberately not ordering dunders. ``a < b`` would have to silently pick a
    criterion, and AIC and BIC routinely disagree on the same pair of models,
    so an ordering operator would encode an arbitrary choice in syntax that
    reads like a fact. Comparison here always names its criterion.

    See Also:
        * :class:`~cultivars_engine._core._containers._InformationCriteria` --
          the three criteria and their formulas.
        * :class:`~cultivars_engine._internals._tests._LikelihoodRatioTest` --
          the verdict of the nested comparison.
        * :meth:`~cultivars.univariate.autoregression.ARResult.compare` -- the
          method on a public result.

    Example:
        The two criteria rank the same pair differently, which is why the
        criterion is always named:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._core._containers import _SummaryTable
        >>> from cultivars_engine._internals._mixins import (
        ...     _ComparisonMixin,
        ...     _SeriesMixin,
        ...     _SummaryMixin,
        ... )
        >>> @dataclass(frozen=True, slots=True, repr=False)
        ... class Fit(_SummaryMixin, _SeriesMixin, _ComparisonMixin):
        ...     endog: np.ndarray
        ...     fittedvalues: np.ndarray
        ...     resid: np.ndarray
        ...     llf: float
        ...     nobs: int
        ...     n_params: float
        ...     label: str
        ...
        ...     def _comparison_label(self):
        ...         return self.label
        ...
        ...     def _summary_table(self):
        ...         return _SummaryTable(
        ...             title=f"{self.label} Results",
        ...             metadata=(("Log-likelihood", f"{self.llf:.2f}"),),
        ...             columns=("", "value"),
        ...             rows=(("n_params", f"{self.n_params:g}"),),
        ...         )
        >>> y = np.array([1.0, 2.0, 3.0])
        >>> small = Fit(y, y - 0.1, np.full(3, 0.1), -120.0, 100, 3.0, "AR(1)")
        >>> large = Fit(y, y - 0.05, np.full(3, 0.05), -116.0, 100, 5.0, "AR(3)")

        >>> small.information_criteria.aic, round(small.information_criteria.bic, 3)
        (246.0, 253.816)
        >>> for row in small.compare(large).rows:
        ...     print(row)
        ('AR(3)', '-116.000', '5', '242.000', '0.000')
        ('AR(1)', '-120.000', '3', '246.000', '4.000')
        >>> [row[0] for row in small.compare(large, criterion="bic").rows]
        ['AR(1)', 'AR(3)']
        >>> small.likelihood_ratio_test(large)
        LikelihoodRatioTest(statistic=8.0000, df=2, pvalue=0.01832)
        >>> large.likelihood_ratio_test(small)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: the unrestricted model must have more ...
    """

    __slots__ = ()

    llf: float
    """Maximized log likelihood of the host record."""
    nobs: int
    """Observations the likelihood was evaluated on."""
    n_params: float
    """Free parameters charged by the information criteria."""

    def _comparison_label(self) -> str:
        """Short specification label for this result in a comparison table.

        Defaults to the class name, which is only distinguishing when the
        models being compared are of different families. Any result whose
        family spans several specifications -- an order, a lag count -- should
        override this so a ranking table is readable.
        """
        return type(self).__name__

    @property
    def information_criteria(self) -> _InformationCriteria:
        """AIC, BIC, and HQIC derived from the likelihood and parameter count.

        The :class:`~cultivars_engine._core._containers._InformationCriteria`
        of ``llf``, ``nobs`` and ``n_params``. Smaller is better for all three.
        """
        return _InformationCriteria.from_likelihood(self.llf, self.nobs, self.n_params)

    def compare(self, *others: _ComparisonMixin, criterion: str = "aic") -> _SummaryTable:
        """Rank this result against others by an information criterion.

        Args:
            others: Further fitted results, estimated on the same sample.
            criterion: ``"aic"``, ``"bic"``, or ``"hqic"``.

        Returns:
            A :class:`~cultivars_engine._core._containers._SummaryTable`
            ordered best-first, with the gap to the
            best model in the final column.

        Raises:
            SpecificationError: If ``criterion`` is not recognized.
            DimensionError: If the results were not fitted to the same number
                of observations, which would make the criteria incomparable.

        Note:
            Rows are results, not models, and nothing here checks that two
            rows are different estimators. Two fronts that reach the same
            model -- a GARCH given ``ar_lags=2`` and an AR(2)-GARCH, say --
            print as two rows with different labels, the same likelihood and
            a gap of zero. That is one model listed twice, not a tie.

            The sample check is on the effective sample, and models that
            condition on different presamples fail it. A threshold network
            drops ``max(order, delay)`` leading observations and a plain one
            drops ``order``, so the two cannot be compared when the delay
            exceeds the order; an ARMA mean and a pure AR mean of the same AR
            order differ in the same way when the moving-average order is
            the larger. Refit the shorter-presample model on the series with
            its first observations removed to put both on one sample.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._ComparisonMixin.likelihood_ratio_test`
              -- a test, where this is a ranking, for a nested pair.
        """
        if criterion not in ("aic", "bic", "hqic"):
            raise SpecificationError(
                f"criterion must be one of 'aic', 'bic', 'hqic'; got {criterion!r}."
            )
        models = (self, *others)
        sizes = {model.nobs for model in models}
        if len(sizes) > 1:
            raise DimensionError(
                f"information criteria are only comparable across a common sample; "
                f"got differing observation counts {sorted(sizes)}."
            )
        scored = sorted(
            ((getattr(model.information_criteria, criterion), model) for model in models),
            key=lambda pair: pair[0],
        )
        best = scored[0][0]
        return _SummaryTable(
            title=f"Model comparison by {criterion.upper()}",
            metadata=(("Observations", f"{self.nobs}"), ("Models", f"{len(models)}")),
            columns=("model", "llf", "k", criterion.upper(), f"d{criterion.upper()}"),
            rows=tuple(
                (
                    model._comparison_label(),
                    f"{model.llf:.3f}",
                    f"{model.n_params:g}",
                    f"{value:.3f}",
                    f"{value - best:.3f}",
                )
                for value, model in scored
            ),
            notes=("Ranked best-first; the final column is the gap to the best model.",),
        )

    def likelihood_ratio_test(self, unrestricted: _ComparisonMixin) -> _LikelihoodRatioTest:
        r"""Test this result as the restricted model against a nesting one.

        The statistic is :math:`2 (\ell_u - \ell_r)`, referred to a chi-squared
        law with as many degrees of freedom as the unrestricted model has
        additional parameters.

        Args:
            unrestricted: The nesting model, with strictly more parameters.

        Returns:
            The :class:`~cultivars_engine._internals._tests._LikelihoodRatioTest` verdict.

        Raises:
            SpecificationError: If either result refuses the pairing, if
                ``unrestricted`` does not have strictly more parameters, or if
                its likelihood is lower -- the last two indicate that the models
                are not nested the way the call assumes.
            DimensionError: If the two were fitted to different samples.

        Note:
            Nesting is the caller's claim. What is checked is a common sample, a
            positive difference in the parameter counts and the order of the
            likelihoods, so two unrelated models that satisfy all three produce a
            statistic with no chi-squared reading. Either result can refuse the
            pairing outright by defining ``_likelihood_ratio_obstacle``, which
            returns the reason or ``None``; the learned-mean and regime results
            use it where the chi-squared law does not hold.

            A positive difference that is not a whole number, as between two
            shrunk fits, is not refused: the p-value is computed at the
            fractional degrees of freedom and the record stores their integer
            part.
        """
        for owner, other in ((self, unrestricted), (unrestricted, self)):
            obstacle = getattr(owner, "_likelihood_ratio_obstacle", None)
            if obstacle is not None and (message := obstacle(other)) is not None:
                raise SpecificationError(message)
        if self.nobs != unrestricted.nobs:
            raise DimensionError(
                f"a likelihood-ratio test requires a common sample; got {self.nobs} "
                f"and {unrestricted.nobs} observations."
            )
        df = unrestricted.n_params - self.n_params
        if df <= 0:
            if df != int(df):
                raise SpecificationError(
                    f"the parameter-count difference is fractional ({df:g}): a shrunk "
                    "model spends effective rather than whole parameters, and a "
                    "chi-squared likelihood-ratio test is not defined between such "
                    "a pair."
                )
            raise SpecificationError(
                f"the unrestricted model must have more parameters; got {unrestricted.n_params} "
                f"against {self.n_params}."
            )
        statistic = 2.0 * (unrestricted.llf - self.llf)
        if statistic < 0.0:
            raise SpecificationError(
                "the restricted model attained a higher likelihood than the unrestricted "
                "one; the models are probably not nested, or one has not converged."
            )
        return _LikelihoodRatioTest(
            statistic=statistic,
            df=int(df),
            pvalue=float(chi2.sf(statistic, df)),
        )


class _InvertibilityMixin:
    r"""Invertibility assessment over a moving-average polynomial.

    The concrete result declares ``ma_params`` in the observation-equation sign
    convention, so the same companion-eigenvalue test that decides
    stationarity for an autoregressive polynomial decides invertibility here.
    Results whose invertibility is governed by a *composed* polynomial --
    seasonal times non-seasonal MA in SARIMA -- override
    :meth:`_invertibility_ma` to return that expansion.

    Note the sign. The fits store ``ma_params`` as the coefficients of
    :math:`\theta(L) = 1 + \theta_1 L + \cdots`, while
    :meth:`._StabilityAssessment.assess_stability` tests
    :math:`1 - c_1 z - c_2 z^2 - \cdots`. The argument is therefore negated.
    Getting that wrong is not a cosmetic error: across 500 random draws from
    the reparameterized region, passing ``ma_params`` unnegated reports only
    181 as invertible, so two thirds of correctly-invertible fits would be
    flagged.

    For any estimator that reparameterizes the MA block through the partial
    autocorrelations, invertibility then holds by construction -- 500 of 500 in
    the same check -- so this property verifies the transform rather than
    describing the data. It is still worth exposing: a ``False`` here means the
    reparameterization is broken.

    See Also:
        * :meth:`._StabilityAssessment.assess_stability` -- the test, in the
          autoregressive sign convention.
        * :class:`~cultivars_engine._internals._mixins._StationarityMixin` --
          the autoregressive counterpart.
        * :attr:`~cultivars.univariate.conditional_variance.ARMAGARCHResult.is_invertible`
          -- the property on a public result.

    Example:
        The moving-average coefficient is stored as it appears in
        :math:`1 + \theta_1 L`, and the root of that polynomial is at
        :math:`-1/\theta_1`:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import _InvertibilityMixin
        >>> @dataclass(frozen=True, slots=True)
        ... class Fit(_InvertibilityMixin):
        ...     ma_params: np.ndarray
        >>> Fit(np.array([0.5])).is_invertible
        True
        >>> fit = Fit(np.array([1.5]))
        >>> fit.is_invertible, round(fit.invertibility.max_modulus, 4)
        (False, 1.5)
        >>> fit._invertibility_ma()
        array([-1.5])
    """

    __slots__ = ()

    ma_params: npt.NDArray[np.float64]
    r"""Moving-average coefficients of the host record.

    In the convention :math:`\theta(L) = 1 + \theta_1 L + \cdots + \theta_q L^q`.
    """

    def _invertibility_ma(self) -> npt.NDArray[np.float64]:
        r"""The MA block in the sign convention the companion test expects.

        Returns:
            The negated ``ma_params``: the coefficients :math:`c_i = -\theta_i`
            of :math:`1 - c_1 z - \cdots - c_q z^q`. A host whose
            moving-average part is a product of polynomials returns the
            expanded product in the same convention.
        """
        return -self.ma_params

    @property
    def invertibility(self) -> _StabilityAssessment:
        """Full eigenvalue verdict for the moving-average polynomial.

        The :class:`._StabilityAssessment` of the polynomial returned by
        ``_invertibility_ma``.
        """
        return _StabilityAssessment.assess_stability(self._invertibility_ma())

    @property
    def is_invertible(self) -> bool:
        """Whether every moving-average companion eigenvalue is inside the unit circle.

        The ``is_stable`` field of ``invertibility``.
        """
        return self.invertibility.is_stable


class _VectorInferenceMixin:
    r"""Post-estimation inference shared by every reduced-form vector model.

    Everything a usable VAR must report about its own coefficients and
    residuals -- labelled estimates, standard errors, bounds, Granger
    causality and the residual diagnostics -- is a function of the fitted
    coefficient stack, the innovation covariance, the design and the
    residuals. Not one of them asks how those were produced. A VARX
    differs from a VAR only in its regressor block, a VECM only in how the
    coefficients are restricted, a panel VAR only in how observations are
    pooled; all three land on the same arrays and want the same answers.
    Writing them here once is what keeps the rest of the family from being
    so many reimplementations of Lutkepohl chapter 3. The quantities that
    also need a law of motion for every variable are in
    :class:`_VectorPropagationMixin`.

    With :math:`B` the ``(d + kp, k)`` coefficient stack, one column per
    equation, and :math:`X` the design, the sampling covariance is

    .. math::

       \operatorname{Var}\bigl(\operatorname{vec} \hat B\bigr)
       = \Sigma_u \otimes (X^\top X)^{-1},

    and every standard error, bound and Wald statistic here is read from
    it, or from the posterior covariance that replaces it under a prior.

    Concrete results declare the attributes below. ``deterministic`` and
    ``design`` are needed because the labels and the Wald tests reach past
    the lag matrices: a coefficient table names the deterministic columns,
    and a Wald test needs the regressor cross-product.

    Attributes:
        endog: The full observed panel, shape ``(n, k)``.
        names: Variable names in column order; every method that reports per
            variable takes and returns these rather than integer positions.
        order: Autoregressive order ``p``.
        trend: Deterministic specification, ``"n"``, ``"c"`` or ``"ct"``.
        coefficients: Autoregressive matrices ``A_1, ..., A_p``, shape
            ``(p, k, k)``.
        deterministic: Coefficients on the deterministic block, shape
            ``(d, k)``; zero rows when ``trend == "n"``.
        sigma_u: Degrees-of-freedom-adjusted innovation covariance. Used for
            every *inferential* quantity -- Wald tests, the impact matrix --
            because the maximum-likelihood estimator is biased downward by the
            estimated coefficients.
        sigma_ml: The :math:`1/T` estimator. Used for the likelihood and the
            information criteria, where the adjustment does not belong.
            Both are stored deliberately: substituting one for the other
            biases either the criteria or the standard errors, and nothing
            raises when it happens.
        resid: Residuals over the effective sample, shape ``(nobs, k)``.
        design: The regressor matrix the fit solved against, shape
            ``(nobs, d + k * p)``.
        nobs: Effective sample size.

    Warning:
        ``portmanteau_test`` charges the deterministic columns against its
        degrees of freedom, so with the default constant it rejects a
        correctly specified model about twice as often as its level says.
        ``_sample_blocks`` is read by no method of the engine: on a stacked
        panel the residual autocovariances and the ARCH regression run
        across unit boundaries.

    See Also:
        * :class:`~cultivars_engine._internals._mixins._VectorPropagationMixin`
          -- the half of the surface that needs a closed system.
        * :class:`~cultivars_engine._internals._covariances._CoefficientCovariance`
          -- the sampling covariance and its Wald test.
        * :class:`~cultivars_engine._internals._results._VectorResult` -- the
          record that declares the attributes.
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.VARResult`
          -- a public result with both halves.

    Example:
        The engine model is abstract in its public ``fit``, so a subclass
        that supplies one stands in for the public model here. Coefficients
        are keyed by equation and regressor, and the Granger test on one lag
        is the square of that coefficient's ratio:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import (
        ...     _VectorInferenceMixin,
        ...     _VectorPropagationMixin,
        ... )
        >>> from cultivars_engine._internals._models import _VectorAutoRegressionModel
        >>> from cultivars_engine._internals._results import _VectorResult
        >>> @dataclass(frozen=True, kw_only=True, slots=True, repr=False)
        ... class Result(_VectorResult, _VectorInferenceMixin, _VectorPropagationMixin):
        ...     coefficients: np.ndarray
        ...     deterministic: np.ndarray
        >>> class Model(_VectorAutoRegressionModel[Result]):
        ...     def fit(self):
        ...         fit = self._fit_family()
        ...         names = Result.__dataclass_fields__
        ...         values = {n: getattr(fit if hasattr(fit, n) else self, n) for n in names}
        ...         return Result(**values)
        >>> rng = np.random.default_rng(0)
        >>> data = np.zeros((300, 2))
        >>> for t in range(1, 300):
        ...     data[t, 0] = 0.5 * data[t - 1, 0] + rng.standard_normal()
        ...     data[t, 1] = 0.4 * data[t - 1, 0] + 0.3 * data[t - 1, 1] + rng.standard_normal()
        >>> res = Model(data, order=1, names=("x", "y")).fit()

        >>> list(res.params)[:3]
        ['x: const', 'x: x.L1', 'x: y.L1']
        >>> {name: round(value, 3) for name, value in res.equation("y").items()}
        {'const': 0.042, 'x.L1': 0.418, 'y.L1': 0.29}
        >>> round(res.bse["y: x.L1"], 3), round(res.tvalues["y: x.L1"], 3)
        (0.05, 8.301)
        >>> test = res.granger_causality("x", "y")
        >>> test.df, round(test.statistic, 3), test.reject()
        (1, 68.898, True)
        >>> res.granger_causality("y", "x").reject()
        False
        >>> [row[0] for row in res.residual_diagnostics().rows]
        ['portmanteau(10)', 'jarque-bera[x]', 'jarque-bera[y]', 'arch-lm(5)[x]', 'arch-lm(5)[y]']
    """

    __slots__ = ()

    endog: npt.NDArray[np.float64]
    """The full observed panel, shape ``(n, k)``."""
    names: tuple[str, ...]
    """Variable names in column order.

    Every method that reports per variable takes and returns these and
    not integer positions.
    """
    order: int
    """Autoregressive order ``p``."""
    trend: str
    """Deterministic specification, ``"n"``, ``"c"`` or ``"ct"``."""
    coefficients: npt.NDArray[np.float64]
    """Autoregressive matrices ``A_1, ..., A_p``, shape ``(p, k, k)``."""
    deterministic: npt.NDArray[np.float64]
    """Coefficients on the deterministic block, shape ``(d, k)``.

    Zero rows when ``trend == "n"``.
    """
    sigma_u: npt.NDArray[np.float64]
    """Degrees-of-freedom-adjusted innovation covariance.

    Used for every *inferential* quantity -- Wald tests, the impact matrix --
    because the maximum-likelihood estimator is biased downward by the estimated
    coefficients.
    """
    sigma_ml: npt.NDArray[np.float64]
    """The :math:`1/T` estimator.

    Used for the likelihood and the information criteria, where the adjustment does
    not belong. Both are stored deliberately: substituting one for the other biases
    either the criteria or the standard errors, and nothing raises when it happens.
    """
    resid: npt.NDArray[np.float64]
    """Residuals over the effective sample, shape ``(nobs, k)``."""
    design: npt.NDArray[np.float64]
    """The regressor matrix the fit solved against, shape ``(nobs, d + k * p)``."""
    nobs: int
    """Effective sample size."""
    posterior: _CoefficientInference | None
    """Coefficient uncertainty under a prior when one was applied, else ``None``."""

    # -- structure ---------------------------------------------------------

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables.

        The length of ``names``.
        """
        return len(self.names)

    @property
    def _lag_offset(self) -> int:
        """Design columns that sit ahead of the endogenous lag block.

        The lag block always begins immediately after the deterministic block,
        so the deterministic coefficient matrix already knows this number and
        nothing needs to recount it. Any regressor a family appends -- an
        exogenous distributed lag, an instrument set -- goes behind the lags
        precisely so that this stays true and the unpacking offsets in
        ``_fit_family`` keep working unchanged.
        """
        return int(self.deterministic.shape[0])

    def _trailing_blocks(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Coefficient blocks a family appends after the endogenous lags.

        Returned in design order and shaped ``(rows, k_endog)``, matching the
        layout of ``deterministic``. The default is empty, which is the
        statement that this family's design is deterministic terms and lags and
        nothing else.
        """
        return ()

    @property
    def _sample_blocks(self) -> tuple[tuple[int, int], ...]:
        """Half-open row spans of the residual matrix, one per independent series.

        A single vector autoregression has one span covering the whole residual
        matrix. A panel has one span per unit, and the distinction is not
        cosmetic: a lagged cross-product taken across a unit boundary multiplies
        one country's last observation by another country's first, which is not
        an autocovariance of anything.

        Warning:
            No method of the engine reads this property. ``portmanteau_test`` and
            ``arch_test`` take their lagged products over the whole residual
            matrix, and ``historical_decomposition`` accumulates shocks over all
            of it, so on a
            :class:`~cultivars.multivariate.reduced_form.panel.PanelVARResult`
            each of them crosses the unit boundaries this property marks.
        """
        return ((0, self.nobs),)

    def _impact(self) -> npt.NDArray[np.float64]:
        r"""Lower-triangular Cholesky factor of the innovation covariance.

        Returns:
            The matrix :math:`P` with :math:`P P^\top = \Sigma_u`, which is the *recursive*
            structural impact matrix. Overridden by a structural result that
            identifies the impact some other way.

        Raises:
            NumericalError: If the innovation covariance is not positive
                definite, which happens when the system is singular -- a
                variable that is an exact linear combination of the others.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.irf`
              -- post-multiplies the moving-average matrices by this factor.
        """
        try:
            return np.linalg.cholesky(self.sigma_u)
        except np.linalg.LinAlgError as exc:
            raise NumericalError(
                "the innovation covariance is not positive definite, so no impact "
                "matrix exists; one endogenous variable is likely collinear with "
                "the others."
            ) from exc

    # -- dynamics ----------------------------------------------------------

    # -- shock accounting --------------------------------------------------

    def structural_shocks(self) -> npt.NDArray[np.float64]:
        """Orthogonalized innovations :math:`P^{-1} u_t`, shape ``(nobs, k)``.

        Unit variance and mutually uncorrelated by construction, under the same
        recursive ordering that the orthogonalized impulse responses carry: the
        factor :math:`P` is the lower Cholesky factor of ``sigma_u``.

        Returns:
            One row per effective observation. Its sample second moment is
            the identity up to the degrees-of-freedom adjustment of
            ``sigma_u``.

        Raises:
            NumericalError: If the innovation covariance is not positive
                definite.
        """
        return np.linalg.solve(self._impact(), self.resid.T).T

    # -- tests -------------------------------------------------------------

    def _coefficient_stack(self) -> npt.NDArray[np.float64]:
        """Coefficients laid out as the fit solved them: ``(d + kp, k)``.

        Returns:
            The deterministic rows, then the transposed lag matrices in lag
            order, then the trailing blocks, with one column per equation.
        """
        blocks: list[npt.NDArray[np.float64]] = []
        if self.deterministic.shape[0]:
            blocks.append(self.deterministic)
        blocks.extend(self.coefficients[i].T for i in range(self.order))
        blocks.extend(self._trailing_blocks())
        return np.vstack(blocks) if blocks else np.zeros((0, self.k_endog), dtype=np.float64)

    def _deterministic_labels(self) -> tuple[str, ...]:
        """Names of the leading deterministic design columns, in design order.

        Returns:
            ``()``, ``("const",)`` or ``("const", "trend")`` according to
            ``trend``; a family with other leading columns overrides this.
        """
        return (("const",) if self.trend in ("c", "ct") else ()) + (
            ("trend",) if self.trend == "ct" else ()
        )

    def _lag_labels(self) -> tuple[str, ...]:
        """Names of the endogenous lag columns, in design order.

        Returns:
            ``"{name}.L{lag}"`` for every variable within every lag, lag-major.
        """
        return tuple(f"{source}.L{lag + 1}" for lag in range(self.order) for source in self.names)

    def _trailing_labels(self) -> tuple[str, ...]:
        """Names of the columns a family appends after the endogenous lags.

        Returns:
            An empty tuple by default, matching ``_trailing_blocks``.
        """
        return ()

    def _regressor_labels(self) -> tuple[str, ...]:
        """Every design column name, in design order.

        The label counterpart of ``_coefficient_stack``, and the reason the
        two must be built from the same three pieces: every coefficient the user
        can name -- an estimate, a standard error, a p-value, a bound -- is
        produced by zipping these labels against that stack. Deriving them
        separately is how a table ends up with the right numbers under the wrong
        headings, which is worse than having no table.
        """
        return self._deterministic_labels() + self._lag_labels() + self._trailing_labels()

    @property
    def coefficient_covariance(self) -> _CoefficientInference:
        r"""Covariance of the coefficient matrix, sampling or posterior.

        Returns whichever object describes how the numbers were produced. A
        shrunk fit carries its posterior covariance from estimation, because it
        cannot be reconstructed here: under a prior the joint covariance stops
        factoring as :math:`\Sigma_u \otimes (X^\top X)^{-1}` and there is nothing to
        rebuild it from. Both objects answer the same questions, which is why
        everything downstream -- ``bse``, ``tvalues``, ``conf_int``, the
        coefficient table -- reads one interface and never asks which it has.

        See Also:
            * :class:`~cultivars_engine._internals._covariances._CoefficientCovariance`
              -- the sampling covariance built here when no prior was applied.
            * :class:`~cultivars_engine._internals._inferences._CoefficientInference`
              -- the interface both objects satisfy.
        """
        if self.posterior is not None:
            return self.posterior
        return _CoefficientCovariance(
            coefficients=self._coefficient_stack(),
            sigma_u=self.sigma_u,
            xtx_inv=np.linalg.inv(self.design.T @ self.design),
        )

    def _labelled(self, values: npt.NDArray[np.float64]) -> dict[str, float]:
        """Key a ``(width, k)`` array by ``"{equation}: {regressor}"``.

        Args:
            values: An array laid out like ``_coefficient_stack``.

        Returns:
            One entry per coefficient, in equation-major order.

        Raises:
            DimensionError: If the array does not match the design.
        """
        labels = self._regressor_labels()
        if values.shape != (len(labels), self.k_endog):
            raise DimensionError(
                f"expected an array of shape {(len(labels), self.k_endog)} to label; "
                f"got {values.shape}."
            )
        return {
            f"{equation}: {label}": float(values[j, i])
            for i, equation in enumerate(self.names)
            for j, label in enumerate(labels)
        }

    def equation(self, name: str) -> dict[str, float]:
        """The coefficients of one equation, keyed by regressor.

        Args:
            name: One of ``names``.

        Returns:
            Coefficients in design order: deterministic terms, then endogenous
            lags, then whatever the family appends.

        Raises:
            SpecificationError: If the variable is unknown.
        """
        if name not in self.names:
            raise SpecificationError(f"unknown variable {name!r}; expected one of {self.names}.")
        column = self.names.index(name)
        stack = self._coefficient_stack()
        return {label: float(stack[j, column]) for j, label in enumerate(self._regressor_labels())}

    @property
    def params(self) -> dict[str, float]:
        """Every coefficient, keyed ``"{equation}: {regressor}"``.

        Equation-major, and within an equation in design order.
        """
        return self._labelled(self._coefficient_stack())

    @property
    def bse(self) -> dict[str, float]:
        r"""Standard errors, keyed identically to ``params``.

        The square roots of the diagonal of :math:`\Sigma_u \otimes (X^\top X)^{-1}`,
        or posterior standard deviations when a prior was applied.
        """
        return self._labelled(self.coefficient_covariance.stderr)

    @property
    def tvalues(self) -> dict[str, float]:
        """Normal test statistics against zero, keyed identically to ``params``.

        Each estimate over its standard error. Under a prior this is a plain
        ratio, not a test statistic.
        """
        return self._labelled(self.coefficient_covariance.tstat)

    @property
    def pvalues(self) -> dict[str, float]:
        """Two-sided p-values against zero, keyed identically to ``params``.

        Normal tail areas of ``tvalues``. Under a prior they are the same
        arithmetic on a posterior mean and have no frequentist reading.
        """
        return self._labelled(self.coefficient_covariance.pvalue)

    def conf_int(self, *, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
        """Confidence bounds for every coefficient.

        The bounds are the estimate plus and minus the normal quantile times
        the standard error, or a credible interval when a prior was applied.

        Args:
            alpha: Two-sided level; ``0.05`` gives a 95 percent interval.

        Returns:
            One ``(lower, upper)`` pair per coefficient, keyed identically to
            ``params``.
        """
        lower, upper = self.coefficient_covariance.conf_int(alpha=alpha)
        low, high = self._labelled(lower), self._labelled(upper)
        return {name: (value, high[name]) for name, value in low.items()}

    def _coefficient_rows(self, *, alpha: float = 0.05) -> tuple[tuple[str, ...], ...]:
        """Rows of the coefficient table, shaped by what produced the numbers.

        A shrunk fit drops the p-value column rather than renaming it. There is
        no honest name for a normal tail area centred on a posterior mean: it
        answers how far zero sits from that mean in posterior standard
        deviations, which the ratio column already says, and restating it in
        probability units invites the frequentist reading that shrinkage makes
        wrong.

        Args:
            alpha: Two-sided level of the interval columns.

        Returns:
            One tuple of cells per coefficient, in equation order and then
            regressor order.
        """
        inference = self.coefficient_covariance
        stack = self._coefficient_stack()
        stderr, tstat = inference.stderr, inference.tstat
        lower, upper = inference.conf_int(alpha=alpha)
        labels = self._regressor_labels()
        shrunk = inference._IS_POSTERIOR
        pvalue = None if shrunk else inference.pvalue
        return tuple(
            (
                f"{equation}: {label}",
                f"{stack[j, i]:.4f}",
                f"{stderr[j, i]:.4f}",
                f"{tstat[j, i]:.3f}",
                *(() if pvalue is None else (f"{pvalue[j, i]:.3f}",)),
                f"{lower[j, i]:.4f}",
                f"{upper[j, i]:.4f}",
            )
            for i, equation in enumerate(self.names)
            for j, label in enumerate(labels)
        )

    def _coefficient_columns(self, *, alpha: float = 0.05) -> tuple[str, ...]:
        """Headings for the coefficient table, with the bounds named honestly.

        The interval headings are derived from the same ``alpha`` that produced
        the bounds rather than written down beside them. A heading that says
        ``0.025`` above a 90 percent bound is not a cosmetic problem: it is the
        table asserting something false about its own contents.

        Under a prior the headings change with them. ``std err`` becomes a
        posterior standard deviation, ``z`` becomes a plain ratio because it is
        no longer a test statistic, the p-value column is absent, and the
        bounds are a credible interval rather than a confidence interval. A
        table that kept the frequentist headings would be asserting something
        false about its own contents, which is the same defect as printing
        ``0.025`` above a ninety percent bound.

        Args:
            alpha: Two-sided level used for the interval.

        Returns:
            One heading per column of ``_coefficient_rows``.
        """
        edge = (f"[{alpha / 2:g}", f"{1 - alpha / 2:g}]")
        if self.coefficient_covariance._IS_POSTERIOR:
            return ("", "coef", "post. sd", "m/sd", *edge)
        return ("", "coef", "std err", "z", "P>|z|", *edge)

    def granger_causality(self, cause: str, effect: str) -> _WaldTest:
        """Wald test that one variable's lags are jointly zero in another equation.

        The restricted cells are the ``order`` coefficients on the lags of
        ``cause`` in the equation of ``effect``. With one lag the statistic is
        the square of that coefficient's ratio to its standard error.

        Args:
            cause: The variable whose lags are restricted.
            effect: The equation the restriction is applied to.

        Returns:
            A :class:`~cultivars_engine._internals._tests._WaldTest`
            naming the non-causality null, with ``order`` degrees of freedom.

        Raises:
            SpecificationError: If either name is unknown, they are the same
                variable, or the model has no lags to restrict.

        Note:
            The test is of predictive content given the other variables in the
            system and at one step. In a system of three or more variables a
            variable can fail it and still help at longer horizons through a third.

        See Also:
            * :meth:`._CoefficientCovariance.wald` -- the statistic, from the
              Kronecker covariance.
            * :meth:`~cultivars.multivariate.reduced_form.panel.PanelVARResult.granger_causality`
              -- the method on a public result.
        """
        names = self.names
        for label, value in (("cause", cause), ("effect", effect)):
            if value not in names:
                raise SpecificationError(f"{label} {value!r} is not one of {names}.")
        if cause == effect:
            raise SpecificationError("a variable cannot Granger-cause itself.")
        if self.order == 0:
            raise SpecificationError("a VAR(0) has no lags to test.")
        source, target = names.index(cause), names.index(effect)
        k, offset = self.k_endog, self._lag_offset
        cells = [(target, offset + lag * k + source) for lag in range(self.order)]
        return self.coefficient_covariance.wald(
            cells, null=f"{cause} does not Granger-cause {effect}"
        )

    @property
    def _portmanteau_regressors(self) -> int:
        """Fitted regressors per equation charged against the portmanteau test.

        The full design width by default, so a deterministic term costs the
        same as a lag. A result whose design carries columns that are not part
        of the dynamics -- the unit dummies of a panel, which grow with the
        cross-section and would otherwise consume every degree of freedom --
        overrides this with the count of its dynamic regressors.

        Warning:
            The default is the defect in ``portmanteau_test``. The reference law
            of the statistic has :math:`k^2 (h - p)` degrees of freedom, which
            charges the :math:`kp` lag columns and nothing else; a constant or a
            trend does not enter.
        """
        return int(self.design.shape[1])

    def portmanteau_test(self, lags: int = 10) -> _WaldTest:
        r"""Multivariate Ljung-Box test for residual autocorrelation.

        With :math:`C_i = n^{-1} \sum_t \hat u_t \hat u_{t-i}^\top` the residual
        autocovariance at lag :math:`i` and :math:`h` the number of lags, the
        statistic is

        .. math::

           Q_h = n^2 \sum_{i=1}^{h} \frac{1}{n - i}
           \operatorname{tr}\bigl( C_i^\top C_0^{-1} C_i C_0^{-1} \bigr),

        referred to a chi-squared law.

        Args:
            lags: Number of residual autocovariances to include. Must exceed
                the fitted order comfortably, or the fitted parameters consume
                every degree of freedom.

        Returns:
            The :class:`~cultivars_engine._internals._tests._WaldTest`.
            Rejection means the lag order is too short, so every other quantity
            here -- impulse responses included -- is computed from a
            misspecified system.

        Raises:
            SpecificationError: If ``lags`` is outside ``1..nobs-1``, or leaves
                no degrees of freedom after the fitted parameters.

        Warning:
            The degrees of freedom are :math:`k^2 h - k w` with :math:`w` the
            full design width, deterministic columns included. The limit law
            has :math:`k^2 (h - p)`, so with a constant the reference law has
            :math:`k` too few degrees of freedom and with a trend
            :math:`2k` too few, and the test rejects too often. On 5,000
            simulated bivariate VAR(1) samples of 200 observations at five
            lags, the rejection rate at the five percent level was 0.043
            without deterministic terms, 0.100 with a constant and 0.190 with
            a constant and trend; referred to :math:`k^2 (h - p)` the same
            statistics rejected at 0.043, 0.045 and 0.047.

        See Also:
            * :meth:`._VectorInferenceMixin.residual_diagnostics` -- runs this
              beside the per-equation tests.
            * :meth:`~cultivars.multivariate.reduced_form.panel.PanelVARResult.portmanteau_test`
              -- the method on a public result, with its own count of regressors.

        References:
            Hosking, J. R. M. (1980). The multivariate portmanteau statistic.
            *Journal of the American Statistical Association*, 75(371), 602-608.

            Lutkepohl, H. (2005). *New Introduction to Multiple Time Series
            Analysis*. Springer. Section 4.4.3.
        """
        residuals = self.resid
        n, k = residuals.shape
        if not 1 <= lags < n:
            raise SpecificationError(f"lags must be in 1..{n - 1}; got {lags}.")
        gamma0 = residuals.T @ residuals / n
        inverse = np.linalg.inv(gamma0)
        statistic = 0.0
        for i in range(1, lags + 1):
            gamma = residuals[i:].T @ residuals[:-i] / n
            statistic += float(np.trace(gamma.T @ inverse @ gamma @ inverse)) / (n - i)
        statistic *= n * n
        charged = self._portmanteau_regressors
        df = k * k * lags - k * charged
        if df <= 0:
            raise SpecificationError(
                f"{lags} lags leaves {df} degrees of freedom against "
                f"{charged} fitted parameters per equation; use more lags."
            )
        return _WaldTest(
            statistic=statistic,
            df=df,
            pvalue=float(chi2.sf(statistic, df)),
            null=f"residual autocorrelation is zero through lag {lags}",
        )

    def normality_test(self, variable: str) -> _WaldTest:
        r"""Jarque-Bera test on one equation's residuals.

        With :math:`S` and :math:`K` the sample skewness and kurtosis of the
        residual, the statistic is :math:`n \bigl( S^2 / 6 + (K - 3)^2 / 24 \bigr)`.

        Args:
            variable: Name of the equation to test.

        Returns:
            The :class:`~cultivars_engine._internals._tests._WaldTest`
            with two degrees of freedom.

        Raises:
            SpecificationError: If ``variable`` is not in ``names``.

        Note:
            The test is per equation, on the raw residual and not on the
            orthogonalized shock, so it is not a test of joint normality.

            Non-normality does not invalidate the coefficient estimates, which
            are consistent regardless. It bites on anything that reads the
            Gaussian likelihood at face value -- the information criteria, and
            any bootstrap that resamples as though the innovations were
            symmetric.
        """
        if variable not in self.names:
            raise SpecificationError(
                f"unknown variable {variable!r}; expected one of {self.names}."
            )
        column = self.resid[:, self.names.index(variable)]
        n = column.shape[0]
        standardized = (column - column.mean()) / column.std()
        skew = float((standardized**3).mean())
        kurtosis = float((standardized**4).mean())
        statistic = n * (skew**2 / 6.0 + (kurtosis - 3.0) ** 2 / 24.0)
        return _WaldTest(
            statistic=float(statistic),
            df=2,
            pvalue=float(chi2.sf(statistic, 2)),
            null=f"{variable} residuals are Gaussian",
        )

    def arch_test(self, variable: str, lags: int = 5) -> _WaldTest:
        r"""Engle's LM test for conditional heteroskedasticity in one equation.

        The squared residual is regressed on a constant and ``lags`` of itself,
        and the statistic is :math:`(n - \mathrm{lags}) R^2` of that regression.

        Args:
            variable: Name of the equation to test.
            lags: Number of squared-residual lags in the auxiliary regression.

        Returns:
            The :class:`~cultivars_engine._internals._tests._WaldTest` with
            ``lags`` degrees of freedom.

        Raises:
            SpecificationError: If ``variable`` is unknown or ``lags`` is
                outside ``1..nobs-1``.

        Note:
            Rejection leaves the coefficients consistent but the reported
            covariance wrong, so Granger tests become unreliable while impulse
            responses stay interpretable as conditional means.
        """
        if variable not in self.names:
            raise SpecificationError(
                f"unknown variable {variable!r}; expected one of {self.names}."
            )
        squared = self.resid[:, self.names.index(variable)] ** 2
        n = squared.shape[0]
        if not 1 <= lags < n:
            raise SpecificationError(f"lags must be in 1..{n - 1}; got {lags}.")
        design = np.column_stack(
            [np.ones(n - lags), *(squared[lags - i : n - i] for i in range(1, lags + 1))]
        )
        target = squared[lags:]
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        residual = target - design @ coefficients
        centred = target - target.mean()
        total = float(centred @ centred)
        r_squared = 0.0 if total <= 0.0 else 1.0 - float(residual @ residual) / total
        statistic = (n - lags) * r_squared
        return _WaldTest(
            statistic=float(statistic),
            df=lags,
            pvalue=float(chi2.sf(statistic, lags)),
            null=f"no ARCH effect in {variable} residuals through lag {lags}",
        )

    def residual_diagnostics(
        self, *, portmanteau_lags: int = 10, arch_lags: int = 5
    ) -> _SummaryTable:
        """Run every residual test and collect them into one table.

        Args:
            portmanteau_lags: Lags for the multivariate autocorrelation test.
            arch_lags: Lags for the per-equation ARCH test.

        Returns:
            A :class:`~cultivars_engine._core._containers._SummaryTable`
            with one row per test: the portmanteau test, then the Jarque-Bera
            test of every equation, then the ARCH test of every equation.

        Raises:
            SpecificationError: If either lag count is refused by its test.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorInferenceMixin.portmanteau_test`
              -- the first row, and its degrees-of-freedom defect.
            * :meth:`~cultivars.multivariate.reduced_form.panel.PanelVARResult.residual_diagnostics`
              -- the method on a public result.
        """
        tests: list[tuple[str, _WaldTest]] = [
            (f"portmanteau({portmanteau_lags})", self.portmanteau_test(portmanteau_lags)),
            *((f"jarque-bera[{n}]", self.normality_test(n)) for n in self.names),
            *((f"arch-lm({arch_lags})[{n}]", self.arch_test(n, arch_lags)) for n in self.names),
        ]
        return _SummaryTable(
            title="Residual diagnostics",
            metadata=(("Observations", f"{self.nobs}"), ("Equations", f"{self.k_endog}")),
            columns=("test", "statistic", "df", "p-value"),
            rows=tuple(
                (label, f"{t.statistic:.3f}", f"{t.df}", f"{t.pvalue:.4f}") for label, t in tests
            ),
            notes=(
                "Small p-values reject the null named by each test. A rejected "
                "portmanteau means the lag order is too short, which invalidates "
                "every other quantity the result reports.",
            ),
        )


class _VectorPropagationMixin:
    r"""How a shock travels through a closed vector system.

    The half of the reduced-form surface that needs a law of motion for every
    variable in the model: the companion matrix and its roots, the
    moving-average representation, the two impulse responses, the variance
    decomposition, the historical decomposition, and the forecast. All of them
    read ``coefficients``, and all of them are meaningless without it.

    Split from :class:`_VectorInferenceMixin` because that line is real rather
    than tidy. A conditional model -- a VECMX, a single unit of a global
    autoregression before the units are linked -- estimates its coefficients
    honestly and can report every standard error, p-value and residual
    diagnostic the inference mixin offers, while having no closed system at all.
    A family that inherits these methods has to override them one by one with
    refusals, which is a list that drifts the moment another is added. The
    intended alternative is not to mix this in, and
    :class:`_ConditionalSystemMixin` keeps the error messages good without
    claiming the type.

    In symbols, a stable system has the moving-average representation

    .. math::

       y_t = \mu + \sum_{h \ge 0} \Psi_h u_{t-h}, \qquad
       \Psi_0 = I, \quad
       \Psi_h = \sum_{i=1}^{\min(h, p)} A_i \Psi_{h-i},

    equivalently :math:`\Psi_h = J C^h J^\top` with :math:`C` the companion matrix
    and :math:`J = (I, 0, \ldots, 0)`. With :math:`P` the lower Cholesky factor of
    the innovation covariance, :math:`P P^\top = \Sigma_u`, the orthogonalized
    responses are :math:`\Theta_h = \Psi_h P`, the :math:`h`-step forecast-error
    covariance is

    .. math::

       \Sigma_y(h) = \sum_{s=0}^{h-1} \Psi_s \Sigma_u \Psi_s^\top,

    and the share of variable :math:`i`'s :math:`h`-step forecast-error variance
    attributed to shock :math:`j` is

    .. math::

       \omega_{ij}(h) = \frac{\sum_{s=0}^{h-1} \bigl( e_i^\top \Theta_s e_j \bigr)^2}
       {\sum_{s=0}^{h-1} e_i^\top \Psi_s \Sigma_u \Psi_s^\top e_i},

    where :math:`e_i` is the :math:`i`-th unit vector. :math:`\Psi_h` does not
    depend on the ordering of the variables; :math:`\Theta_h` and
    :math:`\omega_{ij}(h)` do, through :math:`P`.

    Attributes:
        coefficients: ``(p, k, k)`` autoregressive matrices of the closed
            system. A family that reparameterizes -- an error-correction model
            -- supplies the levels representation here, which is why its
            impulse responses need no separate implementation.

    Warning:
        The one conditional family shipped,
        :class:`~cultivars.multivariate.reduced_form.error_correction.VECMXResult`,
        does inherit this mixin and overrides its members by hand. ``simulate``
        is not among the overrides and is not in ``_PROPAGATION_MEMBERS``, so
        on that result it fails with an :class:`IndexError`.

    See Also:
        * :class:`~cultivars_engine._internals._mixins._VectorInferenceMixin` --
          the half of the surface that needs no closed system.
        * :class:`~cultivars_engine._internals._mixins._ConditionalSystemMixin`
          -- the refusals for a family that has none.
        * :class:`~cultivars_engine._internals._assessments._StabilityAssessment`
          -- the verdict of ``stability_check``.
        * :class:`~cultivars_engine._core._protocols.Identification` -- what
          ``identify`` accepts.
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.VARResult`
          -- a public result with both halves.

    Example:
        A system stated by hand: one lag matrix and an innovation covariance
        are all the propagation needs. The second moving-average matrix is
        the square of the lag matrix, the impact response is the Cholesky
        factor, and the decomposition is triangular on impact:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import _VectorPropagationMixin
        >>> @dataclass(frozen=True)
        ... class System(_VectorPropagationMixin):
        ...     coefficients: np.ndarray
        ...     sigma_u: np.ndarray
        ...     names: tuple
        ...     order: int = 1
        >>> lag = np.array([[0.5, 0.0], [0.4, 0.3]])
        >>> sigma = np.array([[1.0, 0.5], [0.5, 2.0]])
        >>> system = System(lag[None], sigma, ("x", "y"))

        >>> system.is_stable, round(system.stability_check().max_modulus, 3)
        (True, 0.5)
        >>> bool(np.allclose(system.ma_representation(2)[2], lag @ lag))
        True
        >>> system.irf(2)[0].round(4)
        array([[1.    , 0.    ],
               [0.5   , 1.3229]])
        >>> shares = system.fevd(8)
        >>> shares[0]
        array([[1.   , 0.   ],
               [0.125, 0.875]])
        >>> shares[8].round(3)
        array([[1.  , 0.  ],
               [0.28, 0.72]])

        Ordering the variables the other way changes the orthogonalized
        answer and leaves the generalized one alone:

        >>> swapped = System(lag[::-1, ::-1][None], sigma[::-1, ::-1], ("y", "x"))
        >>> bool(np.allclose(swapped.irf(2)[:, ::-1, ::-1], system.irf(2)))
        False
        >>> generalized = system.generalized_irf(2)
        >>> bool(np.allclose(swapped.generalized_irf(2)[:, ::-1, ::-1], generalized))
        True
    """

    __slots__ = ()

    coefficients: npt.NDArray[np.float64]
    """``(p, k, k)`` autoregressive matrices of the closed system.

    A family that reparameterizes -- an error-correction model -- supplies the
    levels representation here, which is why its impulse responses need no separate
    implementation.
    """
    deterministic: npt.NDArray[np.float64]
    """Deterministic coefficients of the host record, one row per term."""
    endog: npt.NDArray[np.float64]
    """The observed sample of the host record, ``(T, k)``."""
    names: tuple[str, ...]
    """Variable labels, length :math:`k`."""
    order: int
    """Autoregressive order ``p``."""
    trend: str
    """Deterministic specification of the host record."""
    sigma_u: npt.NDArray[np.float64]
    """Residual covariance, ``(k, k)``."""
    resid: npt.NDArray[np.float64]
    """Residuals of the host record, one row per effective observation."""
    nobs: int
    """Effective sample size."""

    _PROPAGATION_MEMBERS: ClassVar[frozenset[str]] = frozenset(
        {
            "companion",
            "fevd",
            "generalized_fevd",
            "forecast",
            "generalized_irf",
            "historical_decomposition",
            "identify",
            "irf",
            "is_stable",
            "ma_representation",
            "stability_check",
        }
    )
    """Names of the members that need a closed system.

    The set :class:`_ConditionalSystemMixin` checks its subclasses
    against. ``simulate``, ``structural_shocks`` and ``k_endog`` are not in
    it.
    """

    @property
    def k_endog(self) -> int:
        """Number of endogenous variables.

        The length of ``names``.
        """
        return len(self.names)

    def _impact(self) -> npt.NDArray[np.float64]:
        r"""The Cholesky impact matrix.

        Returns:
            The lower-triangular :math:`P` with :math:`P P^\top = \Sigma_u`.

        Note:
            Raises :class:`numpy.linalg.LinAlgError` when ``sigma_u`` is not
            positive definite. On a result with both mixins the method of the
            same name on :class:`_VectorInferenceMixin` comes first in the
            resolution order and translates that error; a result with this
            mixin alone gets the raw one unless it overrides the method.
        """
        return np.linalg.cholesky(self.sigma_u)

    def identify[R](self, strategy: Identification[R]) -> R:
        """Declare an identification scheme and return the structural view.

        The reduced form ends where this method begins: everything above it is
        estimable from second moments alone, and everything a strategy returns
        rests on restrictions the caller has now stated rather than assumed.
        The strategy object carries the declaration; this method only hands it
        the fitted system, which is what lets one scheme serve every closed
        family -- a VAR, a VARMA, a panel, an error-correction model -- without
        knowing which it was given.

        Args:
            strategy: The identification scheme: any object whose
                ``identify(result)`` accepts this result.

        Returns:
            Whatever the scheme constructs: a point-identified structural
            result, or the accepted set of a set-identified one.

        Warning:
            No scheme in :mod:`cultivars.multivariate.structural` can be passed
            here. Those schemes take the result in their constructor and expose
            ``identify()`` with no argument, so this method raises a
            :class:`TypeError` for each of them; construct the scheme from the
            result and call its own ``identify`` instead.

        See Also:
            * :class:`~cultivars_engine._core._protocols.Identification` -- the
              protocol this method is written against.

        Example:
            A scheme written to the protocol:

            >>> import numpy as np
            >>> from dataclasses import dataclass
            >>> from cultivars_engine._internals._mixins import _VectorPropagationMixin
            >>> @dataclass(frozen=True)
            ... class System(_VectorPropagationMixin):
            ...     coefficients: np.ndarray
            ...     sigma_u: np.ndarray
            ...     names: tuple
            ...     order: int = 1
            >>> lag = np.array([[0.5, 0.0], [0.4, 0.3]])
            >>> sigma = np.array([[1.0, 0.5], [0.5, 2.0]])
            >>> system = System(lag[None], sigma, ("x", "y"))

            >>> class Recursive:
            ...     def identify(self, result):
            ...         return np.linalg.cholesky(result.sigma_u)
            >>> system.identify(Recursive()).round(4)
            array([[1.    , 0.    ],
                   [0.5   , 1.3229]])
        """
        return strategy.identify(self)

    def structural_shocks(self) -> npt.NDArray[np.float64]:
        """Residuals rotated by the inverse Cholesky impact matrix.

        Returns:
            The orthogonalized innovations :math:`P^{-1} u_t`, shape
            ``(nobs, k)``.
        """
        return np.linalg.solve(self._impact(), self.resid.T).T

    @property
    def _sample_blocks(self) -> tuple[tuple[int, int], ...]:
        """Half-open residual row spans, one per independent series.

        One span over the whole residual matrix, for a result that has this
        mixin without the inference mixin. Read by no method of the engine.
        """
        return ((0, self.nobs),)

    @property
    def companion(self) -> npt.NDArray[np.float64]:
        """The ``(kp, kp)`` companion matrix of the autoregressive block.

        The lag matrices side by side in the first :math:`k` rows and an
        identity below them that shifts the stacked state by one period.
        """
        return _companion_matrix(self.coefficients)

    def stability_check(self) -> _StabilityAssessment:
        """Eigenvalue verdict for the companion matrix.

        Returns:
            The
            :class:`~cultivars_engine._internals._assessments._StabilityAssessment`;
            the process is stable, and so has a convergent moving-average
            representation, exactly when every companion eigenvalue lies inside
            the unit circle. Every other method here presumes that: an impulse
            response computed from an explosive companion diverges rather than
            decays, and a forecast from one is meaningless at any horizon.

        See Also:
            * :meth:`._StabilityAssessment.assess_stability` -- the assessment, from
              the coefficient stack.
            * :meth:`~cultivars.multivariate.reduced_form.panel.PanelVARResult.stability_check`
              -- the method on a public result.
        """
        return _StabilityAssessment.assess_stability(self.coefficients)

    @property
    def is_stable(self) -> bool:
        """Whether every companion eigenvalue lies inside the unit circle.

        The ``is_stable`` field of ``stability_check()``.
        """
        return self.stability_check().is_stable

    def ma_representation(self, horizon: int = 20) -> npt.NDArray[np.float64]:
        r"""Moving-average matrices :math:`\Psi_0, \ldots, \Psi_{\mathrm{horizon}}`.

        Computed as :math:`J C^h J^\top` from the companion rather than by the
        recursion :math:`\Psi_h = \sum_i A_i \Psi_{h-i}`. The two agree to machine
        precision, and the companion form generalizes without change to any
        member of the family that can produce a companion matrix.

        Args:
            horizon: Largest lead to return.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` with :math:`\Psi_0 = I`.

        Raises:
            SpecificationError: If ``horizon`` is negative.

        Note:
            Nothing here checks stability. For an unstable system the matrices
            are still the coefficients of the formal expansion, and they grow
            with the horizon instead of decaying.
        """
        if horizon < 0:
            raise SpecificationError(f"horizon must be non-negative; got {horizon}.")
        k, p = self.k_endog, self.order
        out = np.empty((horizon + 1, k, k), dtype=np.float64)
        if p == 0:
            out[:] = 0.0
            out[0] = np.eye(k)
            return out
        selector = np.zeros((k, k * p), dtype=np.float64)
        selector[:, :k] = np.eye(k)
        power = np.eye(k * p, dtype=np.float64)
        companion = self.companion
        for h in range(horizon + 1):
            out[h] = selector @ power @ selector.T
            power = power @ companion
        return out

    def irf(
        self, horizon: int = 20, *, orthogonalized: bool = True, cumulative: bool = False
    ) -> npt.NDArray[np.float64]:
        r"""Impulse responses to a one-standard-deviation shock.

        Args:
            horizon: Largest lead to return.
            orthogonalized: When ``True``, post-multiply by the Cholesky factor
                of ``sigma_u`` so the shocks are mutually uncorrelated. **This
                is a structural assumption, not a reduced-form fact.** The
                Cholesky factor is lower-triangular, so it imposes a recursive
                ordering: the first variable in ``names`` responds to no shock
                but its own on impact, the second to the first and its own, and
                so on. Permuting ``names`` changes the answer. An orthogonalized
                impulse response reported from a reduced-form VAR is a recursive
                SVAR whose identifying restriction happens to be undeclared;
                :mod:`cultivars.multivariate.structural` is where that restriction gets
                stated rather than assumed. With ``False`` you get the raw
                :math:`\Psi_h`, whose columns are responses to correlated
                innovations and are therefore not interpretable one at a time.
            cumulative: Return running sums, which is what you want when the
                data are differences and the question is about levels.

        Returns:
            An array of shape ``(horizon + 1, k, k)``; entry ``[h, i, j]`` is
            the response of variable :math:`i` at lead :math:`h` to shock :math:`j`.

        Raises:
            SpecificationError: If ``horizon`` is negative.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.generalized_irf`
              -- the responses that need no ordering.
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.fevd`
              -- the variance shares of these responses.
            * :meth:`~cultivars.multivariate.reduced_form.vector_autoregression.VARResult.irf`
              -- the method on a public result.
        """
        psi = self.ma_representation(horizon)
        out = psi @ self._impact() if orthogonalized else psi
        return np.cumsum(out, axis=0) if cumulative else out

    def generalized_irf(
        self, horizon: int = 20, *, cumulative: bool = False
    ) -> npt.NDArray[np.float64]:
        r"""Pesaran-Shin impulse responses, which do not depend on variable order.

        The orthogonalized response asks what happens if shock :math:`j` moves
        and the shocks ordered after it are held at zero. That question needs an
        order, and the orthogonalized response takes it from ``names``. The
        generalized response asks a different question -- what happens if shock
        :math:`j` moves and the others take their conditional expectations given
        that move -- which needs no order at all, only the covariance.

        The two agree exactly for whichever variable is placed first, and
        disagree for every other. Neither is more correct in general: the
        orthogonalized one answers a structural question and requires a
        defensible recursive ordering, the generalized one answers a predictive
        question and requires none. Reach for this when no ordering is
        defensible, which is the usual situation once a system spans more
        variables than anyone has a theory about.

        In symbols the response to shock :math:`j` is
        :math:`\Psi_h \Sigma_u e_j / \sqrt{\sigma_{jj}}`.

        Args:
            horizon: Periods to propagate.
            cumulative: Accumulate the responses over the horizon.

        Returns:
            An ``(horizon + 1, k, k)`` array whose ``[h, i, j]`` entry is the
            response of variable :math:`i` at horizon :math:`h` to a one-standard-
            deviation shock to variable :math:`j`.

        Raises:
            SpecificationError: If ``horizon`` is negative.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.irf`
              -- the orthogonalized responses.
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.generalized_fevd`
              -- the normalized shares of these responses.

        References:
            Pesaran, H. H., & Shin, Y. (1998). Generalized impulse response
            analysis in linear multivariate models. *Economics Letters*, 58(1),
            17-29.
        """
        psi = self.ma_representation(horizon)
        sigma = self.sigma_u
        scale = np.sqrt(np.diag(sigma))
        out = np.stack([psi @ sigma[:, j] / scale[j] for j in range(self.k_endog)], axis=-1)
        return np.cumsum(out, axis=0) if cumulative else out

    def fevd(self, horizon: int = 20) -> npt.NDArray[np.float64]:
        """Forecast-error variance decomposition.

        Args:
            horizon: Largest lead to return.

        Returns:
            An array of shape ``(horizon + 1, k, k)`` whose entry ``[h, i, j]``
            is the share of variable :math:`i`'s :math:`h + 1`-step forecast-error
            variance attributable to shock :math:`j`. Rows sum to one by
            construction, so a row that does not is a bug rather than a finding.

        Raises:
            SpecificationError: If ``horizon`` is negative.

        Note:
            Inherits the ordering dependence of the orthogonalized responses
            in full, and more visibly: at :math:`h = 0` the decomposition is
            exactly triangular, so the first variable is always attributed 100%
            of its own impact variance purely because of where it sits in
            ``names``.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.generalized_fevd`
              -- shares that do not depend on the ordering.
            * :meth:`~cultivars.multivariate.reduced_form.vector_autoregression.VARResult.fevd`
              -- the method on a public result.
        """
        theta = self.irf(horizon, orthogonalized=True)
        contribution = np.cumsum(theta**2, axis=0)
        return contribution / contribution.sum(axis=2, keepdims=True)

    def generalized_fevd(self, horizon: int = 20) -> npt.NDArray[np.float64]:
        """Variance shares from the generalized responses, normalized to sum to one.

        The counterpart of the orthogonalized decomposition for systems with no
        defensible recursive ordering. It carries one caveat that the
        orthogonalized version does not, and the caveat is structural rather
        than cosmetic: generalized shocks are not orthogonal to each other, so
        the raw contributions do not add up to the forecast error variance.
        Dividing by their sum forces rows to one, which makes the table readable
        and makes the numbers a relative ranking rather than a decomposition.

        Read a cell as "how much of this variable's forecast error is associated
        with that shock, relative to the others", not as "how much is caused by
        it". When the shocks are close to orthogonal the two readings coincide;
        when they are strongly correlated the normalization is doing real work
        and the shares should be treated as indicative.

        Args:
            horizon: Periods to accumulate over.

        Returns:
            An ``(horizon + 1, k, k)`` array whose rows sum to one.

        Raises:
            SpecificationError: If ``horizon`` is negative.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.generalized_irf`
              -- the responses whose squares are accumulated.
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.fevd`
              -- the decomposition under a recursive ordering.
        """
        theta = self.generalized_irf(horizon)
        contrib = np.cumsum(theta**2, axis=0)
        return contrib / contrib.sum(axis=2, keepdims=True)

    def forecast(self, steps: int = 1) -> npt.NDArray[np.float64]:
        """Deterministic multi-step forecasts from the end of the sample.

        Iterates the estimated system forward with future innovations set to
        their zero mean, which is the conditional expectation. No interval is
        returned: a band computed from the innovation covariance alone, as
        though the coefficients were known, would be too narrow in a way nobody
        could see.

        Args:
            steps: Forecast horizon, at least one.

        Returns:
            An array of shape ``(steps, k)``.

        Raises:
            SpecificationError: If ``steps`` is less than one.

        Note:
            The deterministic terms are extrapolated with the time index
            continuing from the end of ``endog``, and the lag history is the last
            ``order`` rows of it.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.simulate`
              -- paths with the innovations drawn instead of set to zero.
            * :meth:`~cultivars.multivariate.reduced_form.vector_autoregression.VARResult.forecast`
              -- the method on a public result.
        """
        if steps < 1:
            raise SpecificationError(f"steps must be at least 1; got {steps}.")
        k, p, n = self.k_endog, self.order, self.endog.shape[0]
        future = _deterministic_columns(self.trend, steps, start=n + 1)
        history = [self.endog[n - i - 1] for i in range(p)]
        out = np.empty((steps, k), dtype=np.float64)
        for h in range(steps):
            point = (
                future[h] @ self.deterministic
                if self.deterministic.shape[0]
                else np.zeros(k, dtype=np.float64)
            )
            for i in range(p):
                point = point + self.coefficients[i] @ history[i]
            out[h] = point
            history = [point, *history[: p - 1]] if p else []
        return out

    def simulate(
        self,
        n: int = 200,
        *,
        seed: int | np.random.Generator | None = None,
        burn: int = _SIMULATION_BURN,
    ) -> npt.NDArray[np.float64]:
        """A fresh sample path from the fitted system.

        The estimated coefficients, deterministic terms, and innovation
        covariance generate ``burn + n`` periods from a zero start with
        Gaussian innovations; the first ``burn`` are discarded so the kept
        part is a draw from the stationary law when the system is stable.
        The deterministic time index runs ``1 .. n`` over the kept part,
        so a trend model produces a sample a fit with the same ``trend``
        would read as its own.

        Args:
            n: Observations kept.
            seed: Seed or generator.
            burn: Periods discarded from the start.

        Returns:
            An array of shape ``(n, k)``.

        Raises:
            SpecificationError: If ``n`` is less than one or ``burn`` is negative.

        Note:
            Nothing here checks stability, and a path from an explosive system
            overflows without an error. The same seed gives the same path.

        See Also:
            * :func:`~cultivars_engine._internals._simulators._simulate_vector_autoregression`
              -- the recursion.
            * :meth:`~cultivars_engine._internals._mixins._ReplicationMixin.simulate`
              -- the counterpart for a result with retained draws.
        """
        if n < 1:
            raise SpecificationError(f"n must be at least 1; got {n}.")
        if burn < 0:
            raise SpecificationError(f"burn must be non-negative; got {burn}.")
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        k, p = self.k_endog, self.order
        beta = np.vstack([self.deterministic, *[self.coefficients[lag].T for lag in range(p)]])
        chol = np.linalg.cholesky(0.5 * (self.sigma_u + self.sigma_u.T))
        noise = rng.standard_normal((burn + n, k)) @ chol.T
        path = _simulate_vector_autoregression(
            beta, noise, order=p, trend=self.trend, presample=np.zeros((p, k)), start=1 - burn
        )
        return np.asarray(path[burn:], dtype=np.float64)

    def historical_decomposition(self) -> npt.NDArray[np.float64]:
        r"""Attribute each observation to the shocks that produced it.

        Returns:
            An array of shape ``(nobs, k, k)`` whose entry ``[t, i, j]`` is
            shock :math:`j`'s cumulative contribution to variable :math:`i` at time
            :math:`t`. Summing over :math:`j` recovers the *stochastic* component of
            the path, not the observed series: the deterministic terms and the
            influence of pre-sample initial conditions are excluded by
            construction, since neither is attributable to any shock. Add the
            deterministic path back before comparing against ``endog``.

        Warning:
            The shocks are accumulated over the whole residual matrix. On a
            stacked panel that carries one unit's shocks into the next unit's
            rows, so only the first unit's block is a decomposition of
            anything.

        Note:
            Costs :math:`O(\mathrm{nobs}^2)` moving-average terms, because the contribution
            at :math:`t` sums over every shock up to :math:`t`. Fine for macro samples;
            noticeable past a few thousand observations.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._VectorInferenceMixin.structural_shocks`
              -- the shocks that are weighted.
            * :meth:`~cultivars_engine._internals._mixins._VectorPropagationMixin.irf`
              -- the weights.
        """
        weights = self.structural_shocks()
        theta = self.irf(self.nobs - 1, orthogonalized=True)
        out = np.zeros((self.nobs, self.k_endog, self.k_endog), dtype=np.float64)
        for t in range(self.nobs):
            out[t] = np.einsum("lij,lj->ij", theta[: t + 1], weights[t::-1])
        return out


class _ConditionalSystemMixin:
    """Good errors for the propagation surface a conditional family does not have.

    Deliberately *not* a subclass or sibling of :class:`_VectorPropagationMixin`.
    A conditional result is not substitutable for a closed one, and inheriting
    the propagation type only to raise from every method would assert a
    subtyping relationship that does not hold -- ``isinstance(result,
    _VectorPropagationMixin)`` is ``False`` here, which is the honest answer.
    What this mixin supplies is the courtesy of a message: without it the caller
    gets ``AttributeError: no attribute 'irf'``, which is correct and tells them
    nothing about why.

    ``__init_subclass__`` checks the coverage when a class that mixes this
    in is created: every name in ``_PROPAGATION_MEMBERS`` must be defined
    somewhere in the new class's bases, or the class statement raises.

    Warning:
        Nothing mixes this in, and as it stands nothing can without extra
        work. ``_PROPAGATION_MEMBERS`` lists ``generalized_fevd`` and there is
        no refusal for it here, so the coverage check fails for any subclass
        that does not define that method itself. Because the check runs only
        when a subclass is created, the omission raises nowhere today.
        ``simulate`` needs the closed system as well and is in neither list.

    See Also:
        * :class:`~cultivars_engine._internals._mixins._VectorPropagationMixin`
          -- the surface these refusals mirror.
        * :data:`~cultivars_engine._core._notes._NO_CLOSED_SYSTEM` -- the shared
          explanation.
        * :class:`~cultivars.multivariate.reduced_form.error_correction.VECMXResult`
          -- the conditional family, which overrides the propagation members by
          hand instead.

    Example:
        The coverage check, and a refusal once it is satisfied:

        >>> from cultivars_engine._internals._mixins import (
        ...     _ConditionalSystemMixin,
        ...     _VectorPropagationMixin,
        ... )
        >>> class Conditional(_ConditionalSystemMixin):  # doctest: +ELLIPSIS
        ...     names = ("x",)
        Traceback (most recent call last):
        TypeError: Conditional mixes in _ConditionalSystemMixin but does not ...
        >>> class Conditional(_ConditionalSystemMixin):
        ...     names = ("x",)
        ...
        ...     def generalized_fevd(self, horizon=20):
        ...         self._no_closed_system("a variance decomposition")
        >>> result = Conditional()
        >>> isinstance(result, _VectorPropagationMixin)
        False
        >>> result.irf()  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: ...
    """

    __slots__ = ()

    names: tuple[str, ...]
    """Variable labels of the host record."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Verify this family accounts for every propagation member.

        Args:
            **kwargs: Passed on to the next ``__init_subclass__``.

        Note:
            Raises :class:`TypeError` if a name in ``_PROPAGATION_MEMBERS`` is
            defined by no class in the new class's resolution order.
        """
        super().__init_subclass__(**kwargs)
        missing = sorted(
            name
            for name in _VectorPropagationMixin._PROPAGATION_MEMBERS
            if not any(name in vars(base) for base in cls.__mro__)
        )
        if missing:
            raise TypeError(
                f"{cls.__name__} mixes in _ConditionalSystemMixin but does not account "
                f"for {missing}; every member of _VectorPropagationMixin needs either an "
                "implementation or a refusal here."
            )

    def _no_closed_system(self, what: str) -> None:
        """Raise the shared explanation, naming the quantity that was asked for.

        Args:
            what: The quantity, phrased to read after "needs a law of motion".

        Raises:
            SpecificationError: Always.
        """
        raise SpecificationError(_NO_CLOSED_SYSTEM.format(model=type(self).__name__, what=what))

    @property
    def companion(self) -> npt.NDArray[np.float64]:
        """Unavailable, because there is no closed system to take a companion of.

        Reading the property raises ``SpecificationError`` with the shared
        explanation.
        """
        self._no_closed_system("a companion matrix")
        raise AssertionError  # pragma: no cover

    def stability_check(self) -> _StabilityAssessment:
        """Unavailable: stability is a property of the closed system.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("a stability check")
        raise AssertionError  # pragma: no cover

    @property
    def is_stable(self) -> bool:
        """Unavailable, because stability is a property of the closed system.

        Reading the property raises ``SpecificationError`` with the shared
        explanation.
        """
        self._no_closed_system("a stability verdict")
        raise AssertionError  # pragma: no cover

    def ma_representation(self, horizon: int) -> npt.NDArray[np.float64]:
        """Unavailable: propagation needs the exogenous block's law of motion.

        Args:
            horizon: Ignored.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("a moving-average representation")
        raise AssertionError  # pragma: no cover

    def irf(
        self, horizon: int = 20, *, orthogonalized: bool = True, cumulative: bool = False
    ) -> npt.NDArray[np.float64]:
        """Unavailable: propagation needs the exogenous block's law of motion.

        Args:
            horizon: Ignored.
            orthogonalized: Ignored.
            cumulative: Ignored.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("an impulse response")
        raise AssertionError  # pragma: no cover

    def generalized_irf(
        self, horizon: int = 20, *, cumulative: bool = False
    ) -> npt.NDArray[np.float64]:
        """Unavailable: propagation needs the exogenous block's law of motion.

        Args:
            horizon: Ignored.
            cumulative: Ignored.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("a generalized impulse response")
        raise AssertionError  # pragma: no cover

    def fevd(self, horizon: int = 20) -> npt.NDArray[np.float64]:
        """Unavailable: propagation needs the exogenous block's law of motion.

        Args:
            horizon: Ignored.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("a variance decomposition")
        raise AssertionError  # pragma: no cover

    def identify(self, strategy: object) -> None:
        """Unavailable: propagation needs the exogenous block's law of motion.

        Args:
            strategy: Ignored.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("a structural identification")
        raise AssertionError  # pragma: no cover

    def historical_decomposition(self) -> npt.NDArray[np.float64]:
        """Unavailable: propagation needs the exogenous block's law of motion.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("a historical decomposition")
        raise AssertionError  # pragma: no cover

    def forecast(self, steps: int = 1) -> npt.NDArray[np.float64]:
        """Conditional families override this with one that takes a path.

        Present so the coverage check passes, and so a family that has no
        conditional forecast either still fails with an explanation rather than
        an attribute error.

        Args:
            steps: Ignored.

        Raises:
            SpecificationError: Always, with the reason.
        """
        self._no_closed_system("an unconditional forecast")
        raise AssertionError  # pragma: no cover


class _ConvergenceMixin:
    """Sampler convergence diagnostics over every retained draw array.

    The concrete result is a dataclass whose ``*_draws`` fields share a
    leading kept-draw axis. The mixin discovers those fields by name, drops
    any that is empty or whose leading axis is not the kept-draw count (a
    particle-smoothed path stored once, say), flattens every trailing axis
    into labelled scalar quantities, and hands the ``(chains, draws, d)``
    stack to
    :class:`~cultivars_engine._internals._tests._ConvergenceTest`.

    A result may override ``_draw_labels`` to name the elements of a
    draw array -- structural parameter names for a ``theta`` matrix rather
    than ``theta[3]`` -- and ``_convergence_label`` to title the report.

    Passing further results of the same class from independent runs gives
    the between-chain reading; a single result gives the split-chain one,
    and the report says which it is.

    See Also:
        * :class:`~cultivars_engine._internals._tests._ConvergenceTest` -- the
          report, and the statistics it holds.
        * :meth:`~cultivars.multivariate.large_dim.bayesian.BVARResult.convergence`
          -- the method on a public result.

    Example:
        A vector of draws and a matrix of draws become three labelled
        quantities; the array without the kept-draw axis is left out:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import _ConvergenceMixin
        >>> @dataclass(frozen=True)
        ... class Draws(_ConvergenceMixin):
        ...     phi_draws: np.ndarray
        ...     beta_draws: np.ndarray
        ...     path_draws: np.ndarray
        >>> def run(seed):
        ...     rng = np.random.default_rng(seed)
        ...     phi, beta = rng.standard_normal(400), rng.standard_normal((400, 2))
        ...     return Draws(phi, beta, np.zeros((1, 10)))
        >>> report = run(0).convergence()
        >>> report.names, report.n_chains, report.converged
        (('phi', 'beta[0]', 'beta[1]'), 1, True)
        >>> run(0).convergence(run(1)).n_chains
        2
        >>> run(0).convergence(include=["phi"]).names
        ('phi',)
        >>> run(0).convergence(include=["sigma"])
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: No draw array 'sigma'; available: phi, beta.
    """

    __slots__ = ()

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    """Supplied by the host, which is a dataclass.

    Declared so that ``dataclasses.fields`` type-checks on the mixin.
    """

    def _draw_labels(self) -> dict[str, tuple[str, ...]]:
        """Element labels for draw arrays whose trailing axes have names.

        Returns:
            A mapping from an array's key, without the ``_draws`` suffix, to one
            label per flattened element. Empty by default, which leaves every
            array with its positional labels.
        """
        return {}

    def _convergence_label(self) -> str:
        """Title of the convergence report.

        Returns:
            The class name by default.
        """
        return type(self).__name__.removeprefix("_")

    def _draw_arrays(self) -> dict[str, npt.NDArray[np.float64]]:
        """Every ``*_draws`` field sharing the kept-draw axis, without the suffix.

        Returns:
            The non-empty array fields whose name ends in ``_draws`` and whose
            leading axis has the largest length among them, in field order.

        Raises:
            SpecificationError: If the result has no such field.
        """
        found: dict[str, npt.NDArray[np.float64]] = {}
        for spec in fields(self):
            if not spec.name.endswith("_draws"):
                continue
            value = getattr(self, spec.name)
            if not isinstance(value, np.ndarray) or value.size == 0:
                continue
            found[spec.name.removesuffix("_draws")] = np.asarray(value, dtype=np.float64)
        if not found:
            raise SpecificationError(f"{type(self).__name__} retains no draw arrays to assess.")
        n_kept = max(value.shape[0] for value in found.values())
        return {key: value for key, value in found.items() if value.shape[0] == n_kept}

    def _labelled_columns(
        self, key: str, value: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], tuple[str, ...]]:
        """Flatten trailing axes of a ``(S, ...)`` array into ``(S, m)`` with labels.

        Args:
            key: Name of the draw array, without the ``_draws`` suffix.
            value: The draw array, kept draws on the leading axis.

        Returns:
            The array flattened to ``(S, m)`` and :math:`m` labels: those from
            ``_draw_labels`` when the result names them, otherwise the key
            itself for a vector and ``key[i,j,...]`` for anything wider.

        Raises:
            DimensionError: If the result supplies labels whose count does not
                match the flattened width.
        """
        flat = value.reshape(value.shape[0], -1)
        labels = self._draw_labels().get(key)
        if labels is not None:
            if len(labels) != flat.shape[1]:
                raise DimensionError(f"{key}: {len(labels)} labels for {flat.shape[1]} elements.")
            return flat, tuple(labels)
        if value.ndim == 1:
            return flat, (key,)
        names = tuple(
            f"{key}[{','.join(str(i) for i in index)}]" for index in np.ndindex(*value.shape[1:])
        )
        return flat, names

    def convergence(
        self,
        *chains: Self,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] = (),
        rhat_tol: float = _RHAT_TOL,
        min_ess: float = _MIN_ESS_PER_CHAIN,
    ) -> _ConvergenceTest:
        """Assess the sampler's convergence over the retained draws.

        Args:
            *chains: Further results of this class from independent runs
                (different seeds), pooled as additional chains.
            include: Draw arrays to assess, by field name with or without
                the ``_draws`` suffix; ``None`` assesses all of them.
            exclude: Draw arrays to leave out, same naming.
            rhat_tol: R-hat above which a quantity is flagged.
            min_ess: Effective draws per chain below which a quantity is
                flagged.

        Returns:
            The per-quantity
            :class:`~cultivars_engine._internals._tests._ConvergenceTest`.

        Raises:
            SpecificationError: If another chain is not the same class, if
                a requested array does not exist, or if nothing is left to
                assess.
            DimensionError: If the chains' draw arrays differ in shape.

        Note:
            The kept-draw count is taken to be the longest leading axis among the
            draw arrays, so an array stored at another length is dropped without
            a message and cannot be named in ``include``.

        See Also:
            * :meth:`~cultivars_engine._internals._tests._ConvergenceTest._assess`
              -- the statistics and the thresholds.
        """
        runs: tuple[Self, ...] = (self, *chains)
        for other in chains:
            if type(other) is not type(self):
                raise SpecificationError(
                    f"Chains must be {type(self).__name__} results; got {type(other).__name__}."
                )
        arrays = [run._draw_arrays() for run in runs]
        available = tuple(arrays[0])
        wanted = list(available) if include is None else [n.removesuffix("_draws") for n in include]
        dropped = {n.removesuffix("_draws") for n in exclude}
        for name in (*wanted, *dropped):
            if name not in available:
                raise SpecificationError(
                    f"No draw array {name!r}; available: {', '.join(available)}."
                )
        keys = [name for name in wanted if name not in dropped]
        if not keys:
            raise SpecificationError("Nothing left to assess after include/exclude.")
        blocks: list[npt.NDArray[np.float64]] = []
        names: list[str] = []
        for key in keys:
            shapes = {a[key].shape for a in arrays}
            if len(shapes) != 1:
                raise DimensionError(f"{key}_draws differs in shape across chains: {shapes}.")
            columns = [self._labelled_columns(key, a[key]) for a in arrays]
            blocks.append(np.stack([flat for flat, _ in columns]))
            names.extend(columns[0][1])
        draws = np.concatenate(blocks, axis=2)
        return _ConvergenceTest._assess(
            draws,
            names=tuple(names),
            rhat_tol=rhat_tol,
            min_ess=min_ess,
            source=self._convergence_label(),
        )


class _ReplicationMixin:
    """Posterior replications of the sample for a VAR with retained draws.

    The draws are of the coefficient matrix and the innovation covariance.

    A replication is the effective sample simulated afresh from one kept
    draw: the draw's coefficients, its innovation law, and the same
    presample the fit conditioned on, so that each replicated panel is
    shaped exactly like ``observed``. The concrete result declares
    ``endog``, ``order``, ``trend``, ``beta_draws``, ``sigma_draws``,
    ``n_kept`` and ``k_endog``; a heteroskedastic or heavy-tailed member
    overrides ``_replication_noise`` with its own innovation law, the
    same way it overrides the predictive's.

    See Also:
        * :func:`~cultivars_engine._internals._simulators._simulate_vector_autoregression`
          -- the recursion every path is built by.
        * :meth:`~cultivars.multivariate.large_dim.bayesian.BVARResult.posterior_replications`
          -- the method on a public result.

    Example:
        Three kept draws that differ in the innovation variance. A
        replication has the shape of the effective sample, and a path
        simulated at a draw carries that draw's variance:

        >>> import numpy as np
        >>> from dataclasses import dataclass
        >>> from cultivars_engine._internals._mixins import _ReplicationMixin
        >>> @dataclass(frozen=True)
        ... class Draws(_ReplicationMixin):
        ...     endog: np.ndarray
        ...     order: int
        ...     trend: str
        ...     beta_draws: np.ndarray
        ...     sigma_draws: np.ndarray
        ...     n_kept = property(lambda self: self.beta_draws.shape[0])
        ...     k_endog = property(lambda self: self.endog.shape[1])
        ...     beta_mean = property(lambda self: self.beta_draws.mean(axis=0))
        ...     sigma_u = property(lambda self: self.sigma_draws.mean(axis=0))
        >>> endog = np.random.default_rng(0).standard_normal((40, 2))
        >>> sigma = np.stack([np.eye(2) * scale for scale in (1.0, 2.0, 3.0)])
        >>> draws = Draws(endog, 1, "c", np.zeros((3, 3, 2)), sigma)
        >>> draws.observed.shape, draws.posterior_replications(5, seed=0).shape
        ((39, 2), (5, 39, 2))
        >>> [round(float(draws.simulate(4000, seed=0, draw=d).var()), 1) for d in (0, 2)]
        [1.0, 3.0]
        >>> draws.simulate(4, draw=3)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: draw must lie in 0 .. 2; got 3.
    """

    __slots__ = ()

    endog: npt.NDArray[np.float64]
    """The observed sample of the host record, ``(T, k)``."""
    order: int
    """Autoregressive order ``p``."""
    trend: str
    """Deterministic specification of the host record."""
    beta_mean: npt.NDArray[np.float64]
    """Posterior mean coefficient matrix, design columns by equations."""
    sigma_u: npt.NDArray[np.float64]
    """Posterior mean of the innovation covariance, ``(k, k)``."""
    beta_draws: npt.NDArray[np.float64]
    """Kept coefficient draws, draws on the leading axis."""
    sigma_draws: npt.NDArray[np.float64]
    """Kept innovation-covariance draws, draws on the leading axis."""

    @property
    def n_kept(self) -> int:  # pragma: no cover - declared by the concrete result
        """Posterior draws retained; supplied by the concrete result.

        The base raises :class:`NotImplementedError`.
        """
        raise NotImplementedError

    @property
    def k_endog(self) -> int:  # pragma: no cover - declared by the concrete result
        """Number of modelled variables; supplied by the concrete result.

        The base raises :class:`NotImplementedError`.
        """
        raise NotImplementedError

    @property
    def observed(self) -> npt.NDArray[np.float64]:
        """The effective sample the replications are shaped like, ``(nobs, k)``.

        The rows of ``endog`` after the first ``order``, which the fit
        conditioned on.
        """
        return np.asarray(self.endog[self.order :], dtype=np.float64)

    def _replication_noise(self, draw: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """One draw's in-sample innovations, ``(nobs, k)``.

        The base law is i.i.d. Gaussian from the draw's covariance, exact
        for every homoskedastic member of the family.

        Args:
            draw: Index of the kept draw whose covariance is used.
            rng: Random generator.

        Returns:
            The innovations, one row per effective observation.
        """
        chol = np.linalg.cholesky(self.sigma_draws[draw])
        n = self.endog.shape[0] - self.order
        return np.asarray(rng.standard_normal((n, self.k_endog)) @ chol.T, dtype=np.float64)

    def _replication_notes(self) -> tuple[str, ...]:
        """Remarks a predictive check carries about how this result replicates.

        Returns:
            An empty tuple by default; a member whose replications are
            approximate says so here.
        """
        return ()

    def _simulation_noise(
        self, draw: int | None, n: int, rng: np.random.Generator
    ) -> npt.NDArray[np.float64]:
        """Fresh ``(n, k)`` innovations at one draw or at the posterior mean.

        The base law is i.i.d. Gaussian from the draw's covariance (or the
        posterior-mean covariance); a heavy-tailed member overrides it.

        Args:
            draw: Index of a kept draw, or ``None`` for the posterior mean.
            n: Number of periods.
            rng: Random generator.

        Returns:
            The innovations, ``(n, k)``.
        """
        sigma = self.sigma_u if draw is None else self.sigma_draws[draw]
        chol = np.linalg.cholesky(0.5 * (sigma + sigma.T))
        return np.asarray(rng.standard_normal((n, self.k_endog)) @ chol.T, dtype=np.float64)

    def simulate(
        self,
        n: int = 200,
        *,
        seed: int | np.random.Generator | None = None,
        burn: int = _SIMULATION_BURN,
        draw: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """A fresh sample path at the posterior mean or at one retained draw.

        ``burn + n`` periods are generated from a zero start and the first
        ``burn`` discarded; the deterministic time index runs ``1 .. n``
        over the kept part. At the posterior mean the path is a draw from
        the model's law at a point estimate; at a retained draw it is a
        draw from the posterior predictive of a fresh sample, and looping
        over draws gives that predictive in full.

        Args:
            n: Observations kept.
            seed: Seed or generator.
            burn: Periods discarded from the start.
            draw: Index of a retained draw, or ``None`` for the posterior
                mean.

        Returns:
            An array of shape ``(n, k)``.

        Raises:
            SpecificationError: If ``n`` is less than one, ``burn`` is
                negative, or the draw index is out of range.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._ReplicationMixin.posterior_replications`
              -- paths that start from the observed presample instead.
            * :meth:`~cultivars.multivariate.large_dim.bayesian.BVARResult.simulate`
              -- the method on a public result.
        """
        if n < 1:
            raise SpecificationError(f"n must be at least 1; got {n}.")
        if burn < 0:
            raise SpecificationError(f"burn must be non-negative; got {burn}.")
        if draw is not None and not 0 <= draw < self.n_kept:
            raise SpecificationError(f"draw must lie in 0 .. {self.n_kept - 1}; got {draw}.")
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        k, p = self.k_endog, self.order
        beta = self.beta_mean if draw is None else self.beta_draws[draw]
        path = _simulate_vector_autoregression(
            beta,
            self._simulation_noise(draw, burn + n, rng),
            order=p,
            trend=self.trend,
            presample=np.zeros((p, k)),
            start=1 - burn,
        )
        return np.asarray(path[burn:], dtype=np.float64)

    def posterior_replications(
        self,
        n_replications: int = 200,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """Replicated effective samples, one per posterior draw used.

        Draws are taken evenly across the kept sequence when fewer
        replications than draws are asked for, so that the replications
        span the posterior rather than its first stretch; asking for more
        replications than draws cycles through the draws with fresh
        innovations.

        Args:
            n_replications: Replicated data sets.
            seed: Seed or generator for the innovations.

        Returns:
            An array of shape ``(n_replications, nobs, k)`` aligned with
            ``observed``.

        Raises:
            SpecificationError: If the count is not positive.

        See Also:
            * :meth:`~cultivars_engine._internals._mixins._ReplicationMixin.simulate`
              -- a path of any length from a zero start.
            * :meth:`~cultivars.multivariate.large_dim.bayesian.BVARResult.posterior_replications`
              -- the method on a public result.
        """
        if n_replications < 1:
            raise SpecificationError(f"n_replications must be positive; got {n_replications}.")
        rng = np.random.default_rng(seed)
        n_eff, k = self.endog.shape[0] - self.order, self.k_endog
        presample = self.endog[: self.order]
        indices = np.linspace(0, self.n_kept - 1, n_replications).round().astype(int)
        out = np.empty((n_replications, n_eff, k))
        for r, draw in enumerate(indices):
            out[r] = _simulate_vector_autoregression(
                self.beta_draws[draw],
                self._replication_noise(int(draw), rng),
                order=self.order,
                trend=self.trend,
                presample=presample,
                start=self.order + 1,
            )
        return out
