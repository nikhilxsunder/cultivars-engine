# filepath: /src/cultivars_engine/_internals/_selections.py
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
r"""Selection records: the verdicts that choose among models, with evidence.

Four records, each the outcome of asking which of several candidates
the data prefer and each carrying the evidence along with the
answer:

* :class:`_LagOrderSelection`: information-criterion curves over lag
  orders, all scored on one common sample.
* :class:`_MarginalLikelihoodSelection`: one model's log marginal
  likelihood with how it was computed, comparable against others as
  Bayes factors and posterior model probabilities.
* :class:`_ModelCombinationSelection`: weights over models, from
  marginal likelihoods or from held-out predictive scores, and the
  mixture predictive those weights imply.
* :class:`_ModelConfidenceSetSelection`: the set of forecasters that
  a sequence of equal-accuracy tests could not eliminate.

The Bayesian comparison rests on one identity. With log marginal
likelihoods :math:`\log m_j(y)` and prior model probabilities
:math:`\pi_j`,

.. math::

   \log B_{jk} = \log m_j(y) - \log m_k(y), \qquad
   \Pr(M_j \mid y) = \frac{\pi_j\, m_j(y)}{\sum_k \pi_k\, m_k(y)} ,

and a combination that uses those probabilities as weights is
Bayesian model averaging.

Two commitments shape the module. First, none of the records
estimates anything. The procedures that fill them are on the model
and result classes and in :mod:`cultivars.forecast` and
:mod:`cultivars.bayes`; these records hold the numbers, render them,
and answer questions about them. Second, a verdict is never stored
without what it was computed from: the criterion curves beside the
chosen orders, the Monte Carlo error beside the marginal likelihood,
the scores beside the weights, the p-values and the elimination
order beside the set.

Layout. The four records in the order above, each frozen and
keyword-only. They are re-exported by ``cultivars`` under public
names without the leading underscore.

Note:
    Three of the four ``__repr__`` methods print the public name.
    ``_MarginalLikelihoodSelection`` prints ``MarginalLikelihood``,
    which is not the name it is exported under.

References:
    Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence
    set. *Econometrica*, 79(2), 453-497.

    Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of the
    American Statistical Association*, 90(430), 773-795.

Example:
    Two marginal likelihoods compared. The posterior probability of
    the better model under equal prior odds is the logistic function
    of the log Bayes factor:

    >>> import numpy as np
    >>> from cultivars_engine._internals._selections import _MarginalLikelihoodSelection
    >>> settings = dict(method="chib", n_draws=2000, nobs=118)
    >>> first = _MarginalLikelihoodSelection(
    ...     log_value=-210.4, mcse=0.05, source="VAR(1)", **settings
    ... )
    >>> second = _MarginalLikelihoodSelection(
    ...     log_value=-214.9, mcse=0.08, source="VAR(2)", **settings
    ... )
    >>> log_factor = first.log_bayes_factor(second)
    >>> round(log_factor, 6), first.bayes_factor_strength(second)
    (4.5, 'strong')
    >>> table = first.compare(second)
    >>> table.rows[0][0], table.rows[0][5], round(float(1.0 / (1.0 + np.exp(-log_factor))), 3)
    ('VAR(1)', '0.989', 0.989)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from .._core._containers import _SummaryTable
from .._core._converters import _evidence_label
from .._core._protocols import PredictiveResult
from .._core._samplers import _mix_predictive_paths
from ..exceptions import DimensionError, SpecificationError

__all__ = [
    "_LagOrderSelection",
    "_MarginalLikelihoodSelection",
    "_ModelCombinationSelection",
    "_ModelConfidenceSetSelection",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _LagOrderSelection:
    r"""Lag-order criteria evaluated over a common sample.

    Carries the whole curve for each criterion, not just the winner. The four
    routinely disagree -- Bayesian and Hannan-Quinn penalize harder than Akaike
    and final prediction error, so they pick shorter -- and a caller shown only
    four integers cannot tell a decisive choice from a coin flip between two
    orders whose criteria differ in the fourth decimal.

    Every order was scored on the same ``nobs`` observations, trimmed at
    ``max_lags``. That is what makes the entries of a curve comparable to each
    other; scoring each order on its own natural sample would bias the choice
    toward short lags, because a longer sample lowers the log-determinant for
    reasons that have nothing to do with fit.

    Attributes:
        max_lags: Longest order scored; the curves have ``max_lags + 1``
            entries, indexed by order from zero.
        nobs: The common effective sample every order was scored on.
        aic: Akaike criterion, :math:`\log \det \Sigma + 2 m / T`.
        bic: Schwarz criterion, :math:`\log \det \Sigma + m \log(T) / T`.
        hqic: Hannan-Quinn criterion, :math:`\log \det \Sigma + 2 m \log \log(T) / T`.
        fpe: Final prediction error. On a *determinant* scale rather than a
            log-determinant one, so its values are not comparable with the
            other three -- only its own minimum is meaningful.

    Note:
        The parameter count :math:`m` here excludes the innovation covariance,
        following Lutkepohl: those terms are common across orders and cancel.
        A fitted result's ``information_criteria`` counts them, so the same
        model scores differently in the two places. Both are right in context;
        do not reconcile them.

    See Also:
        * :class:`~cultivars.diagnostics.stability.LagOrderSelection` -- the
          public name of this class.
        * :meth:`._VectorAutoRegressionModel.lag_order_selection` -- returns an
          instance, for every model of the vector family.
        * :meth:`~cultivars.multivariate.reduced_form.vector_autoregression.VAR.lag_order_selection`
          -- the same method on the public model.

    Example:
        Four curves over orders zero to three, all with their minimum at
        one:

        >>> import numpy as np
        >>> selection = _LagOrderSelection(
        ...     max_lags=3,
        ...     nobs=120,
        ...     aic=np.array([2.1, 1.4, 1.5, 1.6]),
        ...     bic=np.array([2.2, 1.5, 1.7, 1.9]),
        ...     hqic=np.array([2.15, 1.45, 1.6, 1.7]),
        ...     fpe=np.array([8.2, 4.1, 4.3, 4.9]),
        ... )

        >>> selection
        LagOrderSelection(max_lags=3, nobs=120, AIC=1, BIC=1, HQIC=1, FPE=1)
        >>> selection.orders, selection.best("bic"), selection.consensus
        ((0, 1, 2, 3), 1, 1)
        >>> selection.to_table().rows[1]
        ('1', '1.4000*', '1.5000*', '1.4500*', '4.1000*')

        A name that is not one of the four criteria is refused:

        >>> selection.curve("llf")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: criterion must be one of ...
    """

    max_lags: int
    """Longest order scored.

    Every curve has ``max_lags + 1`` entries, indexed by order.
    """
    nobs: int
    """The common effective sample every order was scored on."""
    aic: npt.NDArray[np.float64]
    r"""Akaike criterion by order, :math:`\log \det \Sigma + 2 m / T`."""
    bic: npt.NDArray[np.float64]
    r"""Schwarz criterion by order, :math:`\log \det \Sigma + m \log(T) / T`."""
    hqic: npt.NDArray[np.float64]
    r"""Hannan-Quinn criterion by order.

    :math:`\log \det \Sigma + 2 m \log \log(T) / T`.
    """
    fpe: npt.NDArray[np.float64]
    """Final prediction error by order.

    On a determinant scale, not a log-determinant one, so it is comparable
    only with itself.
    """

    _CRITERIA: ClassVar[tuple[str, ...]] = ("aic", "bic", "hqic", "fpe")
    """The criteria scored, in display order."""

    @property
    def orders(self) -> tuple[int, ...]:
        """The orders scored, ``0`` through ``max_lags``.

        Returns:
            A tuple of ``max_lags + 1`` integers.
        """
        return tuple(range(self.max_lags + 1))

    def curve(self, criterion: str) -> npt.NDArray[np.float64]:
        """The full criterion curve, indexed by order.

        Args:
            criterion: One of ``"aic"``, ``"bic"``, ``"hqic"``, ``"fpe"``.

        Returns:
            An array of length ``max_lags + 1``.

        Raises:
            SpecificationError: If the criterion is not recognized.
        """
        if criterion not in self._CRITERIA:
            raise SpecificationError(
                f"criterion must be one of {self._CRITERIA}; got {criterion!r}."
            )
        curve: npt.NDArray[np.float64] = getattr(self, criterion)
        return curve

    def best(self, criterion: str) -> int:
        """The order minimizing one criterion.

        Args:
            criterion: One of ``"aic"``, ``"bic"``, ``"hqic"``, ``"fpe"``.

        Returns:
            The selected order. Ties break toward the shorter order, which is
            the conservative direction.

        Raises:
            SpecificationError: If the criterion is not recognized.
        """
        return int(np.argmin(self.curve(criterion)))

    @property
    def selected(self) -> dict[str, int]:
        """Each criterion's chosen order, keyed by criterion name.

        Returns:
            A mapping with the keys ``"aic"``, ``"bic"``, ``"hqic"``, and
            ``"fpe"``, in that order.
        """
        return {criterion: self.best(criterion) for criterion in self._CRITERIA}

    @property
    def consensus(self) -> int | None:
        """The order all four criteria agree on, or ``None`` when they differ.

        Deliberately refuses to arbitrate. Disagreement is the normal case and
        it is information: it says the evidence does not pin the order down,
        and the choice belongs to whoever knows what the model is for. A
        property that voted, or that quietly preferred one criterion, would
        hide exactly that.

        Returns:
            The common order, or ``None`` when the four picks are not all
            equal.

        Example:
            When the criteria differ there is no consensus:

            >>> import numpy as np
            >>> selection = _LagOrderSelection(
            ...     max_lags=3,
            ...     nobs=120,
            ...     aic=np.array([2.1, 1.4, 1.5, 1.6]),
            ...     bic=np.array([1.2, 1.5, 1.7, 1.9]),
            ...     hqic=np.array([2.15, 1.45, 1.6, 1.7]),
            ...     fpe=np.array([8.2, 4.1, 4.3, 4.9]),
            ... )

            >>> selection.selected["aic"], selection.selected["bic"], selection.consensus
            (1, 0, None)
        """
        picks = set(self.selected.values())
        return picks.pop() if len(picks) == 1 else None

    def to_table(self) -> _SummaryTable:
        """The criterion curves as one table, minima marked.

        Returns:
            A
            :class:`~cultivars_engine._core._containers._SummaryTable`
            with one row per order and one column per
            criterion; each column's minimum carries a trailing asterisk.
        """
        chosen = self.selected
        return _SummaryTable(
            title="Lag order selection",
            metadata=(
                ("Observations", f"{self.nobs}"),
                ("Maximum lags", f"{self.max_lags}"),
                ("Consensus", "none" if self.consensus is None else f"{self.consensus}"),
            ),
            columns=("p", *(criterion.upper() for criterion in self._CRITERIA)),
            rows=tuple(
                (
                    f"{order}",
                    *(
                        f"{self.curve(criterion)[order]:.4f}"
                        + ("*" if chosen[criterion] == order else "")
                        for criterion in self._CRITERIA
                    ),
                )
                for order in self.orders
            ),
            notes=(
                "An asterisk marks each criterion's minimum. Every order was scored "
                "on the same sample, so entries within a column are comparable; FPE "
                "is on a determinant scale, so entries across columns are not.",
            ),
        )

    def __repr__(self) -> str:
        """One-line summary naming each criterion's pick.

        Returns:
            A string of the form
            ``LagOrderSelection(max_lags=..., nobs=..., AIC=..., ...)``.
        """
        picks = ", ".join(f"{c.upper()}={order}" for c, order in self.selected.items())
        return f"LagOrderSelection(max_lags={self.max_lags}, nobs={self.nobs}, {picks})"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _MarginalLikelihoodSelection:
    """A log marginal likelihood with its provenance.

    Attributes:
        log_value: The log marginal likelihood of the sample.
        mcse: Monte Carlo standard error of ``log_value``; ``0.0`` for an
            analytic value, ``nan`` when the estimator could not assess it.
        method: How it was obtained -- ``"analytic"``, ``"chib"``,
            ``"modified harmonic mean"``, or ``"bridge sampling"``.
        n_draws: Posterior draws the estimate used; ``0`` for analytic.
        source: The model, for tables.
        nobs: Observations the likelihood scored; ``0`` when unknown. Two
            records are comparable only when this agrees, and ``compare``
            says so when it does not -- a VAR with more lags conditions on
            more presample rows and scores fewer, which alone shifts its
            log marginal likelihood by roughly the per-observation log
            density times the difference.
        notes: Caveats that qualify the number.

    See Also:
        * :class:`~cultivars.bayes.combination.MarginalLikelihoodSelection` --
          the public name of this class.
        * :class:`~cultivars.bayes.evidence.MarginalLikelihoodSelection` -- the
          public name of this class.
        * :func:`~cultivars.bayes.evidence.bridge_sampling` -- returns an
          instance.
        * :func:`~cultivars.bayes.evidence.marginal_likelihood` -- returns an
          instance.
        * :func:`~cultivars.bayes.evidence.modified_harmonic_mean` -- returns
          an instance.
        * :meth:`~cultivars.multivariate.large_dim.bayesian.BVARResult.marginal_likelihood`
          -- returns an instance.

    Example:
        >>> record = _MarginalLikelihoodSelection(
        ...     log_value=-210.4, mcse=0.05, method="chib", n_draws=2000, source="VAR(1)", nobs=118
        ... )
        >>> record
        MarginalLikelihood(VAR(1): log ML=-210.400 (mcse 0.050), chib)
        >>> rival = _MarginalLikelihoodSelection(
        ...     log_value=-214.9, mcse=0.08, method="chib", n_draws=2000, source="VAR(2)", nobs=118
        ... )
        >>> round(record.log_bayes_factor(rival), 6), record.bayes_factor_strength(rival)
        (4.5, 'strong')
    """

    log_value: float
    """The log marginal likelihood of the sample."""
    mcse: float
    """Monte Carlo standard error of ``log_value``.

    ``0.0`` for an analytic value and ``nan`` when the estimator could not
    assess it.
    """
    method: str
    """How the value was obtained, for example ``"analytic"`` or ``"chib"``."""
    n_draws: int
    """Posterior draws the estimate used; ``0`` for an analytic value."""
    source: str
    """The model the value belongs to, used as its row label."""
    nobs: int = 0
    """Observations the likelihood scored; ``0`` when unknown.

    Two records are comparable only when this agrees.
    """
    notes: tuple[str, ...] = ()
    """Caveats that qualify the number; ``compare`` carries them into its table."""

    def log_bayes_factor(self, other: _MarginalLikelihoodSelection) -> float:
        r"""Log Bayes factor of this record against another.

        :math:`\log m_{\text{self}}(y) - \log m_{\text{other}}(y)`, positive
        when the evidence favours ``self``.

        Meaningful only when both were computed on the same sample; the
        record cannot check that, and the caller must.

        Args:
            other: The record to compare against.

        Returns:
            The log Bayes factor of ``self`` against ``other``.
        """
        return self.log_value - other.log_value

    def bayes_factor_strength(self, other: _MarginalLikelihoodSelection) -> str:
        """Verbal strength of the evidence for ``self`` over ``other``.

        Args:
            other: The record to compare against.

        Returns:
            A string describing the strength of the evidence for ``self`` over ``other``.
        """
        return _evidence_label(2.0 * self.log_bayes_factor(other))

    def compare(
        self,
        *others: _MarginalLikelihoodSelection,
        names: Sequence[str] | None = None,
        prior_probabilities: Sequence[float] | None = None,
    ) -> _SummaryTable:
        """Rank models by evidence with posterior model probabilities.

        Args:
            *others: Further records on the same sample.
            names: Row labels; default each record's ``source``.
            prior_probabilities: Prior model probabilities, one per record;
                default equal.

        Returns:
            One row per model, best first: log marginal likelihood, its
            Monte Carlo error, the log Bayes factor against the best, the
            Kass-Raftery strength of that evidence, and the posterior model
            probability.

        Raises:
            DimensionError: If ``names`` or ``prior_probabilities`` do not
                match the number of records.
            SpecificationError: If a prior probability is negative or all
                are zero.

        Example:
            Models are ranked by evidence, and a prior that favours the weaker
            model moves its posterior probability:

            >>> settings = dict(mcse=0.05, method="chib", n_draws=2000, nobs=118)
            >>> first = _MarginalLikelihoodSelection(log_value=-210.4, source="VAR(1)", **settings)
            >>> second = _MarginalLikelihoodSelection(log_value=-214.9, source="VAR(2)", **settings)
            >>> table = second.compare(first)
            >>> [(row[0], row[4], row[5]) for row in table.rows]
            [('VAR(1)', 'best', '0.989'), ('VAR(2)', 'strong', '0.011')]
            >>> tilted = second.compare(first, prior_probabilities=[0.99, 0.01])
            >>> [(row[0], row[5]) for row in tilted.rows]
            [('VAR(1)', '0.476'), ('VAR(2)', '0.524')]
            >>> second.compare(first, names=["only one"])
            Traceback (most recent call last):
            cultivars_engine.exceptions.DimensionError: Got 1 names for 2 records.
        """
        records = (self, *others)
        labels = tuple(r.source for r in records) if names is None else tuple(names)
        if len(labels) != len(records):
            raise DimensionError(f"Got {len(labels)} names for {len(records)} records.")
        if prior_probabilities is None:
            prior = np.full(len(records), 1.0 / len(records))
        else:
            prior = np.asarray(prior_probabilities, dtype=np.float64)
            if prior.shape != (len(records),):
                raise DimensionError(
                    f"Got {prior.shape[0] if prior.ndim == 1 else prior.shape} prior "
                    f"probabilities for {len(records)} records."
                )
            if np.any(prior < 0.0) or not prior.sum() > 0.0:
                raise SpecificationError(
                    "Prior model probabilities must be non-negative, not all zero."
                )
            prior = prior / prior.sum()
        values = np.array([r.log_value for r in records])
        with np.errstate(divide="ignore"):
            log_post = values + np.log(prior)
        post = np.exp(log_post - logsumexp(log_post))
        order = np.argsort(values)[::-1]
        best = values[order[0]]
        rows = []
        for i in order:
            record = records[i]
            delta = values[i] - best
            rows.append(
                (
                    labels[i],
                    f"{values[i]:.3f}",
                    f"{record.mcse:.3f}" if np.isfinite(record.mcse) else "nan",
                    f"{delta:.3f}",
                    "best" if i == order[0] else _evidence_label(-2.0 * delta),
                    f"{post[i]:.3f}",
                    record.method,
                )
            )
        notes = [
            "Differences of log ML are log Bayes factors; the strength column is Kass and "
            "Raftery's reading of 2 log BF against the best model.",
        ]
        counts = {r.nobs for r in records if r.nobs > 0}
        if len(counts) > 1:
            notes.append(
                "The records score different numbers of observations "
                f"({', '.join(str(c) for c in sorted(counts))}), so their differences are not "
                "Bayes factors: fit every model on the same effective sample (drop the "
                "leading rows so each conditions on the same presample) and recompute."
            )
        errors = np.array([r.mcse for r in records])
        if np.any(np.isfinite(errors) & (errors > 0.0)):
            close = [
                labels[i]
                for i in order[1:]
                if abs(values[i] - best)
                <= 2.0
                * np.sqrt(np.nan_to_num(errors[i]) ** 2 + np.nan_to_num(errors[order[0]]) ** 2)
            ]
            if close:
                notes.append(
                    "Within two Monte Carlo standard errors of the best, so not separated by "
                    f"this run: {', '.join(close)}."
                )
        for record, label in zip(records, labels, strict=True):
            notes.extend(f"{label}: {note}" for note in record.notes)
        return _SummaryTable(
            title="Marginal likelihood comparison",
            metadata=(
                ("Models", str(len(records))),
                ("Prior", "equal" if prior_probabilities is None else "as given"),
            ),
            columns=(
                "model",
                "log ML",
                "mcse",
                "log BF vs best",
                "evidence",
                "post. prob.",
                "method",
            ),
            rows=tuple(rows),
            notes=tuple(notes),
        )

    def __repr__(self) -> str:
        """One-line summary: the model, its log marginal likelihood, and the method.

        Returns:
            A string of the form ``MarginalLikelihood(source: log ML=...)``,
            with the Monte Carlo error when it is positive and finite.
        """
        error = f" (mcse {self.mcse:.3f})" if np.isfinite(self.mcse) and self.mcse > 0.0 else ""
        return (
            f"MarginalLikelihood({self.source}: log ML={self.log_value:.3f}{error}, {self.method})"
        )


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _ModelCombinationSelection:
    """Weights over models and the mixture predictive they imply.

    The record behind both routes to a combination: posterior model
    probabilities from marginal likelihoods (Bayesian model averaging) and
    log-score-optimal weights from held-out predictive densities (stacking).
    Whatever produced the weights, prediction is the same act -- draw a
    model in proportion to its weight, then one of its predictive paths --
    so the two share this object and differ only in :attr:`method` and in
    what :attr:`scores` holds.

    Attributes:
        names: Model labels, in weight order.
        weights: ``(M,)`` non-negative weights summing to one.
        method: ``"bayesian model average"`` or ``"stacking"``.
        scores: ``(M,)`` the per-model number the weights came from -- log
            marginal likelihoods for averaging, mean held-out log
            predictive densities for stacking.
        results: The fitted results, each exposing ``forecast_paths``.
        n_origins: Evaluation origins behind stacking weights; ``0`` for
            averaging.
        notes: Caveats that qualify the weights.

    See Also:
        * :class:`~cultivars.bayes.combination.ModelCombinationSelection` --
          the public name of this class.
        * :func:`~cultivars.bayes.combination.bayesian_model_average` --
          returns an instance.
        * :func:`~cultivars.bayes.combination.stacking` -- returns an instance.

    Example:
        Two models whose predictives are centered at zero and at four, with
        weights of a quarter and three quarters. The mixture predictive is
        centered at three:

        >>> import numpy as np
        >>> class Paths:
        ...     def __init__(self, location):
        ...         self.location = location
        ...
        ...     def forecast_paths(self, steps, *, seed=None):
        ...         rng = np.random.default_rng(seed)
        ...         return self.location + rng.standard_normal((500, steps, 1))
        >>> combination = _ModelCombinationSelection(
        ...     names=("low", "high"),
        ...     weights=np.array([0.25, 0.75]),
        ...     method="bayesian model average",
        ...     scores=np.array([-214.9, -213.8]),
        ...     results=(Paths(0.0), Paths(4.0)),
        ... )

        >>> combination
        ModelCombinationSelection(2 models, bayesian model average, heaviest 'high' at 0.750)
        >>> paths = combination.forecast_paths(2, seed=0)
        >>> paths.shape, bool(abs(paths.mean() - 3.0) < 0.2)
        ((500, 2, 1), True)
        >>> combination.summary().rows
        (('high', '0.750', '-213.800'), ('low', '0.250', '-214.900'))
    """

    names: tuple[str, ...]
    """Model labels, aligned with ``weights``, ``scores``, and ``results``."""
    weights: npt.NDArray[np.float64] = field(repr=False)
    """Non-negative model weights summing to one, ``(M,)``."""
    method: str
    """How the weights were formed, ``"bayesian model average"`` or ``"stacking"``."""
    scores: npt.NDArray[np.float64] = field(repr=False)
    """The per-model number the weights came from, ``(M,)``.

    Log marginal likelihoods for averaging, and mean held-out log
    predictive densities for stacking.
    """
    results: tuple[PredictiveResult, ...] = field(repr=False)
    """The fitted results, each exposing ``forecast_paths``."""
    n_origins: int = 0
    """Evaluation origins behind stacking weights; ``0`` for averaging."""
    notes: tuple[str, ...] = ()
    """Caveats that qualify the weights, shown under the summary table."""

    @property
    def n_models(self) -> int:
        """Models combined.

        Returns:
            The number :math:`M` of models.
        """
        return len(self.names)

    def forecast_paths(
        self,
        steps: int = 8,
        *,
        n_draws: int | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """Draws from the mixture predictive, one model per draw.

        Args:
            steps: Horizons ahead.
            n_draws: Mixed paths to return; default the largest number of
                paths any one model supplies.
            seed: Seed or generator, used both for the models' own
                predictive shocks and for the model selection.

        Returns:
            ``(n_draws, steps, k)``.

        Raises:
            DimensionError: If the models' predictive paths disagree in
                horizon or dimension.
            SpecificationError: If ``steps`` or ``n_draws`` is not positive.
        """
        if steps < 1:
            raise SpecificationError(f"steps must be positive; got {steps}.")
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        blocks = [
            np.asarray(result.forecast_paths(steps, seed=rng), dtype=np.float64)
            for result in self.results
        ]
        shapes = {block.shape[1:] for block in blocks}
        if len(shapes) != 1 or any(block.ndim != 3 for block in blocks):
            raise DimensionError(
                f"the models' predictive paths must share (steps, k); got {sorted(shapes)}."
            )
        count = max(block.shape[0] for block in blocks) if n_draws is None else int(n_draws)
        if count < 1:
            raise SpecificationError(f"n_draws must be positive; got {count}.")
        return _mix_predictive_paths(blocks, self.weights, n_draws=count, rng=rng)

    def forecast(
        self,
        steps: int = 8,
        *,
        n_draws: int | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        """The mixture predictive's ``(16th percentile, mean, 84th percentile)``.

        Args:
            steps: Horizons ahead.
            n_draws: Mixed paths to summarize; default the largest number
                of paths any one model supplies.
            seed: Seed or generator.

        Returns:
            ``(steps, k, 3)``, the family convention.

        Raises:
            DimensionError: If the models' predictive paths disagree in
                horizon or dimension.
            SpecificationError: If ``steps`` or ``n_draws`` is not positive.

        Example:
            The last axis holds the lower band, the mean and the upper band:

            >>> import numpy as np
            >>> class Paths:
            ...     def __init__(self, location):
            ...         self.location = location
            ...
            ...     def forecast_paths(self, steps, *, seed=None):
            ...         rng = np.random.default_rng(seed)
            ...         return self.location + rng.standard_normal((500, steps, 1))
            >>> combination = _ModelCombinationSelection(
            ...     names=("low", "high"),
            ...     weights=np.array([0.25, 0.75]),
            ...     method="bayesian model average",
            ...     scores=np.array([-214.9, -213.8]),
            ...     results=(Paths(0.0), Paths(4.0)),
            ... )

            >>> bands = combination.forecast(2, seed=0)
            >>> bands.shape, bool(bands[0, 0, 0] < bands[0, 0, 1] < bands[0, 0, 2])
            ((2, 1, 3), True)
            >>> combination.forecast(0)
            Traceback (most recent call last):
            cultivars_engine.exceptions.SpecificationError: steps must be positive; got 0.
        """
        paths = self.forecast_paths(steps, n_draws=n_draws, seed=seed)
        return np.stack(
            [
                np.quantile(paths, 0.16, axis=0),
                paths.mean(axis=0),
                np.quantile(paths, 0.84, axis=0),
            ],
            axis=-1,
        )

    def summary(self) -> _SummaryTable:
        """Weights and the number each came from, heaviest first.

        Returns:
            A
            :class:`~cultivars_engine._core._containers._SummaryTable`
            with one row per model: its weight and
            its log marginal likelihood or mean log score.
        """
        order = np.argsort(self.weights)[::-1]
        score_label = "log ML" if self.method == "bayesian model average" else "mean log score"
        rows = tuple(
            (self.names[i], f"{self.weights[i]:.3f}", f"{self.scores[i]:.3f}") for i in order
        )
        metadata = [("Models", str(self.n_models)), ("Method", self.method)]
        if self.n_origins:
            metadata.append(("Evaluation origins", str(self.n_origins)))
        return _SummaryTable(
            title="Model combination",
            metadata=tuple(metadata),
            columns=("model", "weight", score_label),
            rows=rows,
            notes=self.notes,
        )

    def __repr__(self) -> str:
        """One-line summary: the number of models, the method, and the heaviest model.

        Returns:
            A string of the form ``ModelCombinationSelection(...)``.
        """
        top = int(np.argmax(self.weights))
        return (
            f"ModelCombinationSelection({self.n_models} models, {self.method}, "
            f"heaviest {self.names[top]!r} at {self.weights[top]:.3f})"
        )


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class _ModelConfidenceSetSelection:
    r"""The model confidence set: the forecasters not shown to be worse than the best.

    Hansen, Lunde and Nason (2011): a set that contains the best model
    with probability at least :math:`1 - \alpha`, reached by eliminating the
    worst model while the equivalence of the remaining ones is rejected.
    Like a confidence interval it is honest about what the data can and
    cannot separate: a short or noisy evaluation window keeps many models,
    and that is the finding, not a failure.

    Attributes:
        names: Model labels, in the order the losses were given.
        pvalues: ``(M,)`` MCS p-values; a model is in the set at level
            ``alpha`` exactly when its p-value is at least ``alpha``.
        mean_losses: ``(M,)`` mean loss of each model.
        elimination_order: Model indices from first eliminated to the
            survivor.
        alpha: Level of the set.
        statistic: ``"range"`` or ``"max"``.
        n_bootstrap: Bootstrap replications.
        block_length: Expected block length of the stationary bootstrap.
        nobs: Evaluation origins.

    See Also:
        * :class:`~cultivars.forecast.confidence_set.ModelConfidenceSetSelection`
          -- the public name of this class.
        * :func:`~cultivars.forecast.confidence_set.model_confidence_set` --
          returns an instance.

    Example:
        Three forecasters, of which the random walk is eliminated at the
        ten percent level:

        >>> import numpy as np
        >>> result = _ModelConfidenceSetSelection(
        ...     names=("ar", "var", "rw"),
        ...     pvalues=np.array([1.0, 0.42, 0.03]),
        ...     mean_losses=np.array([1.10, 1.18, 1.65]),
        ...     elimination_order=(2, 1, 0),
        ...     alpha=0.10,
        ...     statistic="range",
        ...     n_bootstrap=1000,
        ...     block_length=4.0,
        ...     nobs=80,
        ... )
        >>> result
        ModelConfidenceSetSelection(2 of 3 models at 90%, best='ar')
        >>> result.included, result.excluded, result.pvalue("var")
        (('ar', 'var'), ('rw',), 0.42)
        >>> result.pvalue("arma")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: unknown model 'arma'; expected one of ...
    """

    names: tuple[str, ...]
    """Model labels, in the order the losses were given."""
    pvalues: npt.NDArray[np.float64] = field(repr=False)
    """MCS p-values, ``(M,)``.

    A model is in the set when its p-value is at least ``alpha``.
    """
    mean_losses: npt.NDArray[np.float64] = field(repr=False)
    """Mean loss of each model over the evaluation origins, ``(M,)``."""
    elimination_order: tuple[int, ...]
    """Model indices from the first eliminated to the survivor."""
    alpha: float
    r"""Level of the set.

    The set contains the best model with probability at least :math:`1 - \alpha`.
    """
    statistic: str
    """Equivalence statistic used, ``"range"`` or ``"max"``."""
    n_bootstrap: int
    """Bootstrap replications behind the p-values."""
    block_length: float
    """Expected block length of the stationary bootstrap."""
    nobs: int
    """Number of evaluation origins."""

    @property
    def included(self) -> tuple[str, ...]:
        """The models in the set, best mean loss first.

        Returns:
            The labels of the models whose p-value is at least ``alpha``.
        """
        kept = [i for i in range(len(self.names)) if self.pvalues[i] >= self.alpha]
        kept.sort(key=lambda i: float(self.mean_losses[i]))
        return tuple(self.names[i] for i in kept)

    @property
    def excluded(self) -> tuple[str, ...]:
        """The models eliminated, in elimination order.

        Returns:
            The labels of the models whose p-value is below ``alpha``.
        """
        return tuple(self.names[i] for i in self.elimination_order if self.pvalues[i] < self.alpha)

    @property
    def best(self) -> str:
        """The survivor of the elimination sequence.

        Returns:
            The label of the last model left, which is always in the set.
        """
        return self.names[self.elimination_order[-1]]

    def pvalue(self, name: str) -> float:
        """One model's MCS p-value.

        Args:
            name: A label from ``names``.

        Returns:
            That model's p-value.

        Raises:
            SpecificationError: If the name is unknown.
        """
        if name not in self.names:
            raise SpecificationError(f"unknown model {name!r}; expected one of {self.names}.")
        return float(self.pvalues[self.names.index(name)])

    def summary(self) -> _SummaryTable:
        """Render as a table in elimination order, survivor last.

        Returns:
            A
            :class:`~cultivars_engine._core._containers._SummaryTable`
            with one row per model: its mean loss,
            its p-value, and whether it is in the set.
        """
        rows = tuple(
            (
                self.names[i],
                f"{self.mean_losses[i]:.5f}",
                f"{self.pvalues[i]:.3f}",
                "in" if self.pvalues[i] >= self.alpha else "out",
            )
            for i in self.elimination_order
        )
        notes = [
            f"{len(self.included)} of {len(self.names)} models in the {1 - self.alpha:.0%} "
            f"set: {', '.join(self.included)}.",
            f"Sequential elimination with the {self.statistic} statistic; null distribution "
            f"from {self.n_bootstrap} stationary-bootstrap resamples with expected block "
            f"length {self.block_length:g}. A model's p-value is the running maximum of the "
            "elimination p-values up to its own (Hansen, Lunde & Nason, 2011).",
            "The set contains the best model with probability at least the confidence "
            "level; a set that keeps many models reports what the window can separate.",
        ]
        return _SummaryTable(
            title="Model Confidence Set",
            metadata=(
                ("Models", str(len(self.names))),
                ("Origins", str(self.nobs)),
                ("Level", f"{1 - self.alpha:.0%}"),
                ("In set", str(len(self.included))),
            ),
            columns=("model", "mean loss", "MCS p", ""),
            rows=rows,
            notes=tuple(notes),
        )

    def __repr__(self) -> str:
        """One-line summary.

        Returns:
            How many models are in the set, at what level, and the survivor.
        """
        return (
            f"ModelConfidenceSetSelection({len(self.included)} of {len(self.names)} models at "
            f"{1 - self.alpha:.0%}, best={self.best!r})"
        )
