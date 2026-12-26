# filepath: /src/cultivars_engine/_core/_notes.py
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
"""Shared wording of summary notes and refusals.

The sentences that more than one result prints under its summary
table, and the messages with which a model declines an operation it
cannot define. They are kept as constants so that the caveat a reader
meets is the same sentence wherever it applies.

Two commitments shape the module. First, a note states what was
assumed or left out, in the terms of the method: that a Cholesky
factor imposes an ordering, that standard errors condition on a first
stage, that a band over accepted rotations is not the response of any
one model. A summary that prints an estimate prints its conditions
with it. Second, the texts are output. A change of wording changes
what users read and what ``tests/_core/test_notes.py`` checks, so a
note is edited as deliberately as a number in
:mod:`cultivars_engine._core._defaults`.

Layout. Reduced forms: :data:`_CHOLESKY_NOTE` and
:data:`_UNSTABLE_NOTE`, with the two refusals of an open system,
:data:`_CONDITIONAL_REFUSAL` and :data:`_NO_CLOSED_SYSTEM`. Estimator
conditioning: :data:`_AGGREGATION_NOTE`,
:data:`_MIDAS_CONDITIONAL_NOTE`, :data:`_HR_CONDITIONAL_NOTE` and
:data:`_VARMA_IDENTIFICATION_NOTE`. Structural identification:
:data:`_PARTIAL_IDENTIFICATION_NOTE`, :data:`_SIGN_QUANTILE_NOTE`,
:data:`_UNIT_SHOCK_NOTE`, :data:`_NARRATIVE_NOTE`,
:data:`_SET_BOUNDS_NOTE`, :data:`_SCALE_NOTE` and :data:`_LABEL_NOTE`.
Tests: :data:`_NULL`.

Note:
    Three texts are templates and are completed with ``str.format``:
    :data:`_CONDITIONAL_REFUSAL` takes ``what`` and ``names``,
    :data:`_NO_CLOSED_SYSTEM` takes ``model`` and ``what``, and
    :data:`_NULL` takes ``order``. The rest are printed as they are.
    Every text is read in ``cultivars``, where the summaries are
    assembled, except :data:`_NO_CLOSED_SYSTEM`, which the engine's
    own mixin raises.

Example:
    A template is completed where it is used:

    >>> from cultivars_engine._core import _notes
    >>> _notes._NULL.format(order=2)
    'linear AR(2) is correctly specified'
    >>> message = _notes._NO_CLOSED_SYSTEM.format(
    ...     model="VARXResult", what="an impulse response"
    ... )
    >>> message[:54]
    'VARXResult is a conditional model: an impulse response'
    >>> [name for name in _notes.__all__ if "{" in getattr(_notes, name)]
    ['_CONDITIONAL_REFUSAL', '_NO_CLOSED_SYSTEM', '_NULL']
"""

from __future__ import annotations

__all__ = [
    "_AGGREGATION_NOTE",
    "_CHOLESKY_NOTE",
    "_CONDITIONAL_REFUSAL",
    "_HR_CONDITIONAL_NOTE",
    "_LABEL_NOTE",
    "_MIDAS_CONDITIONAL_NOTE",
    "_NARRATIVE_NOTE",
    "_NO_CLOSED_SYSTEM",
    "_NULL",
    "_PARTIAL_IDENTIFICATION_NOTE",
    "_SCALE_NOTE",
    "_SET_BOUNDS_NOTE",
    "_SIGN_QUANTILE_NOTE",
    "_UNIT_SHOCK_NOTE",
    "_UNSTABLE_NOTE",
    "_VARMA_IDENTIFICATION_NOTE",
]

_CHOLESKY_NOTE: str = (
    "Orthogonalized impulse responses and the variance decomposition use a Cholesky "
    "factor, which imposes the recursive ordering of `names`; that is a structural "
    "assumption, not a reduced-form result."
)
"""Note that orthogonalized responses rest on the ordering of the variables.

Printed under every summary of ``cultivars.multivariate.reduced_form``
that offers orthogonalized impulse responses and a variance
decomposition. A Cholesky factor of
the innovation covariance is one identification among many, the
recursive one in the order of ``names``, and reordering the variables
changes the responses.
"""

_UNSTABLE_NOTE: str = "NOT STABLE: impulse responses diverge and forecasts are meaningless."
"""Warning placed first in the notes of a system that is not stable.

Inserted ahead of every other note when a fitted system has a root on
or outside the unit circle, where the moving-average representation
does not converge.
"""


_CONDITIONAL_REFUSAL: str = (
    "a conditional vector error-correction model has no closed system, so {what} is not "
    "defined for it. The weakly exogenous block {names} is carried without equations, "
    "which means there is no law of motion to propagate a shock through and no companion "
    "matrix to take roots of. Closing the system is what a global vector autoregression "
    "does, by stacking units and solving the links; forecast(), which only needs a path "
    "for x rather than a model of it, is available here, and so is to_varx(), the levels "
    "form a global vector autoregression takes as a unit."
)
"""Message of a conditional error-correction model that is asked for propagation.

A template with two fields: ``what``, the member that was called, and
``names``, the weakly exogenous variables. Raised as a
:class:`~cultivars_engine.exceptions.SpecificationError` by every
member that needs a law of motion for the whole system. It names the
two members that remain available, ``forecast()`` and ``to_varx()``,
and a test pins that it does.
"""

_NO_CLOSED_SYSTEM: str = (
    "{model} is a conditional model: {what} needs a law of motion for every variable in "
    "the system, and this specification deliberately provides none for its exogenous "
    "block. That omission is the model, not a gap in it. Everything estimated -- "
    "coefficients, standard errors, p-values, residual diagnostics -- is available; "
    "closing the system is what a global vector autoregression does by linking units."
)
"""Message of a conditional model that is asked for propagation.

A template with two fields: ``model``, the name of the result class,
and ``what``, the member that was called. Raised as a
:class:`~cultivars_engine.exceptions.SpecificationError` by the
members of
:class:`~cultivars_engine._internals._mixins._ConditionalSystemMixin`
that need a closed system: stability, impulse responses, variance
and historical decompositions, identification and unconditional
forecasts.
"""

_AGGREGATION_NOTE: str = (
    "One or more series is temporally aggregated. Coefficients and the "
    "innovation covariance are taken as given: see MFVAR for why they are not "
    "estimated from the mixed-frequency sample."
)
"""Note that a mixed-frequency model takes its parameters as given.

Printed under the summary of a mixed-frequency vector autoregression
run through the Kalman filter. With a temporally aggregated series
the coefficients and the innovation covariance are supplied, not
estimated from the mixed-frequency sample, and the note sends the
reader to the model's documentation for the reason.
"""

_MIDAS_CONDITIONAL_NOTE: str = (
    "Coefficient standard errors condition on the estimated lag polynomial. "
    "Call joint_stderr() for errors that also account for estimating it."
)
"""Note that MIDAS standard errors condition on the lag polynomial.

Printed under the summary of a MIDAS vector autoregression. It
points to ``joint_stderr()`` for errors that account for estimating
the polynomial.
"""

_HR_CONDITIONAL_NOTE: str = (
    "Standard errors treat the lagged innovations in the design as observed "
    "regressors rather than as the estimates they are; they are conditional in "
    "the Hannan-Rissanen sense and modestly understate uncertainty."
)
"""Note that Hannan-Rissanen standard errors treat innovations as observed.

Printed under the summary of a VARMA fitted by the Hannan-Rissanen
regressions. The lagged innovations in the second-stage design are
first-stage estimates, so the reported errors understate the
uncertainty.
"""

_VARMA_IDENTIFICATION_NOTE: str = (
    "An unrestricted VARMA(p, q) is not globally identified: distinct (A, M) "
    "pairs can generate identical second moments, and echelon-form restrictions "
    "-- the standard resolution -- are not imposed here. For a stable, "
    "invertible representation the moving-average matrices, forecasts, impulse "
    "responses, and variance decompositions are invariant across "
    "observationally equivalent parameterizations; the individual coefficients "
    "are not."
)
"""Note that the coefficients of an unrestricted VARMA are not identified.

Printed under the same summary as :data:`_HR_CONDITIONAL_NOTE`. It
says which quantities are invariant across observationally
equivalent parameterizations, the moving-average matrices and
everything built on them, and which are not, the individual
coefficients.
"""

_PARTIAL_IDENTIFICATION_NOTE: str = (
    "Only the listed shock columns are identified; the remaining structural "
    "shocks exist but are not pinned down by these restrictions. Variance "
    "shares therefore need not sum to one across the identified shocks, and "
    "the unidentified remainder is exactly the variation the scheme is silent "
    "about."
)
"""Note that only some structural shocks are identified.

Printed under a structural summary whose restrictions pin down fewer
shocks than there are variables, to explain why the variance shares
of the identified shocks need not sum to one.
"""

_SIGN_QUANTILE_NOTE: str = (
    "Bands are pointwise quantiles across the accepted rotations. No single "
    "structural model traces the median band: at each horizon the quantile may "
    "come from a different rotation, which is the Fry-Pagan critique, and the "
    "honest reading is as a summary of the identified set rather than as the "
    "impulse response of a representative model."
)
"""Note that bands over accepted rotations are pointwise quantiles.

Printed under a sign-restricted summary. The median band is not the
response of any single accepted model, the point of Fry and Pagan,
and is to be read as a summary of the identified set.
"""

_UNIT_SHOCK_NOTE: str = (
    "Shocks are normalized to unit variance, so impact-column entries are "
    "responses to a one-standard-deviation structural shock."
)
"""Note that structural shocks are normalized to unit variance.

Printed under the structural summaries whose impact matrix has
responses to a one-standard-deviation shock in its columns.
"""

_NARRATIVE_NOTE: str = (
    "Narrative events were checked against the point-estimate residuals: the "
    "set is the rotations consistent with the declared signs and the declared "
    "history at this reduced form. The Antolin-Diaz and Rubio-Ramirez "
    "importance weighting, which propagates narrative information into the "
    "reduced-form posterior, belongs to the posterior-draw version that "
    "arrives with the sampling backend."
)
"""Note on what a narrative restriction was checked against.

Appended to the restriction text of a narrative sign-restricted
result. The events are checked at the point estimate of the reduced
form; the importance weighting of Antolín-Díaz and Rubio-Ramírez,
which carries the narrative information into the posterior of the
reduced form, is not applied.

See Also:
    * :func:`~cultivars_engine._core._rotations._narrative_rotations`
      -- the search the note describes.
"""

_SET_BOUNDS_NOTE: str = (
    "Bounds are the exact endpoints of the identified set, computed pointwise "
    "per response and horizon: they depend on no prior over rotations, which "
    "is what separates them from the quantile bands of a sign-restricted set "
    "-- those inherit the uniform prior over the admissible rotations, the "
    "Baumeister-Hamilton critique. Read the bounds pointwise: the set of "
    "admissible impulse-response paths is not the box they outline. Computed "
    "at the reduced-form point estimate; the robust Bayesian treatment, "
    "which repeats these bounds across posterior draws, arrives with the "
    "sampling backend."
)
"""Note on how to read the bounds of an identified set.

Printed under a set-identified summary. The bounds are exact
endpoints, response by response and horizon by horizon, with no prior
over rotations, which is the difference from the quantile bands of
:data:`_SIGN_QUANTILE_NOTE`; they are computed at the point estimate
of the reduced form, and the set of admissible paths is smaller than
the box they outline.
"""

_SCALE_NOTE: str = (
    "Each impact column is the response to its shock at the shock's in-sample "
    "average variance: log-variance paths have zero sample mean and their "
    "level sits in B. Shocks are not unit-variance; volatility_path() has "
    "the time variation."
)
"""Note on the scale of shocks identified through stochastic volatility.

Printed under the summary of a structural model identified by
heteroskedasticity. The shocks are not normalized to unit variance:
each impact column is the response at the shock's average variance
over the sample.
"""

_LABEL_NOTE: str = (
    "Shock j is the one loading most on variable j, signed so the diagonal "
    "is positive: a convention, not an economic identification. An economic "
    "name for any shock is a claim to be argued from outside the model."
)
"""Note that shock labels are a convention and not an identification.

Printed with :data:`_SCALE_NOTE`. Statistical identification orders
the shocks only up to permutation and sign; the labelling rule, shock
``j`` loads most on variable ``j`` with a positive diagonal, makes
the output reproducible and gives no shock an economic meaning.
"""

_NULL: str = "linear AR({order}) is correctly specified"
"""Null hypothesis of the nonlinearity tests, with the order to fill in.

A template with one field, ``order``, the autoregressive order of the
linear model under test.
"""
