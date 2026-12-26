# filepath: /src/cultivars_engine/_internals/_filters.py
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
r"""The Hamilton filter: forward regime probabilities of a Markov chain.

One function, :func:`_hamilton_filter`. It takes the per-regime log
conditional densities of the observations as a ``(T, K)`` array, with
the transition matrix, and returns the filtered and
one-step-predicted regime probabilities and the log likelihood. In
symbols, with :math:`P_{ij} = \Pr(S_t = j \mid S_{t-1} = i)`, the
vector :math:`f(y_t)` of regime-conditional densities and
:math:`\odot` the elementwise product, one step of the recursion and
the likelihood it accumulates are

.. math::

   \xi_{t \mid t-1} = P^\top \xi_{t-1 \mid t-1}, \qquad
   \xi_{t \mid t} = \frac{\xi_{t \mid t-1} \odot f(y_t)}
   {\mathbf{1}^\top \bigl( \xi_{t \mid t-1} \odot f(y_t) \bigr)},

.. math::

   \log L = \sum_{t} \log \mathbf{1}^\top
   \bigl( \xi_{t \mid t-1} \odot f(y_t) \bigr) .

Two commitments shape the module. First, the filter knows nothing
about what produced the densities. A switching autoregression, a
switching VAR and a switching state space all reduce to that array,
which is why the filter is written once here and not inside any of
them. Second, it works in logarithms: the densities arrive as logs
and are combined by a log-sum-exp, so a period whose densities are
all far in a tail contributes a finite, correct term and does not
underflow to zero.

The backward pass is
:func:`~cultivars_engine._internals._smoothers._kim_smoother`, and
the two probability paths are returned as a
:class:`~cultivars_engine._internals._results._HamiltonFilterResult`.

References:
    Hamilton, J. D. (1989). A new approach to the economic analysis
    of nonstationary time series and the business cycle.
    *Econometrica*, 57(2), 357-384.

Example:
    The per-period contributions sum to the log likelihood, and the
    first predicted vector is the ergodic distribution of the chain:

    >>> import numpy as np
    >>> from cultivars_engine._internals._filters import _hamilton_filter
    >>> transition = np.array([[0.95, 0.05], [0.10, 0.90]])
    >>> density = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
    >>> result = _hamilton_filter(np.log(density), transition)
    >>> total = float(result.loglikelihood_contributions.sum())
    >>> bool(np.isclose(total, result.loglikelihood))
    True
    >>> result.predicted_prob[0].round(4)
    array([0.6667, 0.3333])
"""

import numpy as np
import numpy.typing as npt

from .._core._defaults import (
    _ROW_SUM_ATOL,
    _TINY,
)
from .._core._estimators import (
    _ergodic_distribution,
)
from .._core._validators import (
    _validate_transition,
)
from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._results import _HamiltonFilterResult

__all__ = [
    "_hamilton_filter",
]


def _hamilton_filter(
    log_conditional_density: npt.ArrayLike,
    transition: npt.ArrayLike,
    *,
    initial_prob: npt.ArrayLike | None = None,
) -> _HamiltonFilterResult:
    r"""Run the Hamilton forward filter over a discrete regime chain.

    At each period the filter predicts the regime distribution one step
    forward through ``transition``, weights it by the per-regime
    conditional densities, and renormalizes; the normalizing constant is
    the period's likelihood contribution:

    .. math::

       \xi_{t \mid t-1} = P^\top \xi_{t-1 \mid t-1}, \qquad
       \xi_{t \mid t}(j) = \frac{\xi_{t \mid t-1}(j)\, f_j(y_t)}
       {\sum_{k} \xi_{t \mid t-1}(k)\, f_k(y_t)}, \qquad
       \log L = \sum_t \log \sum_{k} \xi_{t \mid t-1}(k)\, f_k(y_t) .

    Densities are supplied in logarithms and combined with a log-sum-exp
    for numerical stability. The first prediction is ``initial_prob``
    itself, so that vector is the distribution of the regime at the
    first period and not at the period before it.

    Args:
        log_conditional_density: Log conditional densities
            :math:`\log f_j(y_t)`, shape ``(T, K)``. ``-inf`` entries
            (a regime that assigns zero density) are permitted as long as
            some regime is finite at every period. ``+inf`` is not: it is
            reported with the same error as a period in which every
            density vanished.
        transition: Row-stochastic ``(K, K)`` transition matrix, entry
            ``[i, j]`` the probability of moving from regime ``i`` to
            regime ``j``.
        initial_prob: Optional initial regime distribution
            :math:`\Pr(S_1 = j)`, length :math:`K`. Defaults to the
            ergodic distribution of ``transition``.

    Returns:
        A :class:`~cultivars_engine._internals._results._HamiltonFilterResult`
        holding the filtered and the predicted probabilities, each
        ``(T, K)``, the log likelihood, and its ``T`` per-period
        contributions.

    Raises:
        DimensionError: If ``log_conditional_density`` is not
            two-dimensional or ``transition`` is not ``(K, K)``.
        SpecificationError: If ``initial_prob`` is not a length-:math:`K`
            probability vector, or ``transition`` is not row-stochastic.
        NumericalError: If a density is NaN, or if at some period no
            regime has a finite log density.

    Warning:
        A regime whose predicted probability is exactly zero is not
        excluded. The predicted vector is floored at
        :data:`~cultivars_engine._core._defaults._TINY` before its
        logarithm is taken, so when every regime the chain can be in
        assigns zero density to an observation, the filter moves all the
        mass to a regime the chain cannot reach and charges about
        :math:`\log 10^{-300} \approx -691` to the log likelihood, where
        the model in fact cannot explain the observation. The last
        example pins this.

    Note:
        An empty ``(0, K)`` array is accepted and returns empty paths and
        a log likelihood of zero. The loop is over periods in Python, at
        a cost of :math:`O(T K^2)`.

    See Also:
        * :func:`~cultivars_engine._internals._smoothers._kim_smoother` --
          the backward pass over the result.
        * :func:`~cultivars_engine._core._estimators._ergodic_distribution`
          -- the default initial distribution.
        * :func:`~cultivars_engine._core._validators._validate_transition`
          -- the check applied to ``transition``.
        * :meth:`._MarkovSwitchingStateSpace.filter_densities`
          -- the substrate method that calls this.

    References:
        Hamilton, J. D. (1989). A new approach to the economic analysis
        of nonstationary time series and the business cycle.
        *Econometrica*, 57(2), 357-384.

    Example:
        Each filtered vector is the predicted one reweighted by the
        densities:

        >>> import numpy as np
        >>> transition = np.array([[0.95, 0.05], [0.10, 0.90]])
        >>> density = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
        >>> result = _hamilton_filter(np.log(density), transition)
        >>> weighted = result.predicted_prob * density
        >>> updated = weighted / weighted.sum(axis=1, keepdims=True)
        >>> bool(np.allclose(result.filtered_prob, updated))
        True
        >>> contributions = np.log(weighted.sum(axis=1))
        >>> bool(np.allclose(result.loglikelihood_contributions, contributions))
        True

        Each predicted vector after the first is the last filtered one
        passed through the chain:

        >>> stepped = result.filtered_prob[:-1] @ transition
        >>> bool(np.allclose(result.predicted_prob[1:], stepped))
        True

        A period that no regime can explain is refused:

        >>> impossible = np.array([[-np.inf, -np.inf]])
        >>> _hamilton_filter(impossible, transition)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: all regime densities vanished at period 0; ...

        The defect stated above. The chain starts in regime 0 and cannot
        leave it, regime 0 gives the second observation zero density, and
        the filter reports regime 1 with certainty:

        >>> half = np.log(0.5)
        >>> stuck = _hamilton_filter(
        ...     np.array([[half, half], [-np.inf, half]]),
        ...     np.eye(2),
        ...     initial_prob=np.array([1.0, 0.0]),
        ... )
        >>> stuck.filtered_prob[1]
        array([0., 1.])
        >>> round(stuck.loglikelihood, 2)
        -692.16
    """
    logd = np.asarray(log_conditional_density, dtype=np.float64)
    if logd.ndim != 2:
        raise DimensionError(f"log_conditional_density must be 2-D (T, K); got shape {logd.shape}.")
    if np.isnan(logd).any():
        raise NumericalError("log_conditional_density contains NaN values.")
    n, k = logd.shape
    p = _validate_transition(transition, k)

    if initial_prob is None:
        xi0 = _ergodic_distribution(p)
    else:
        xi0 = np.asarray(initial_prob, dtype=np.float64)
        if xi0.shape != (k,):
            raise SpecificationError(f"initial_prob must have length K={k}; got shape {xi0.shape}.")
        if np.any(xi0 < 0.0) or not np.isclose(xi0.sum(), 1.0, atol=_ROW_SUM_ATOL):
            raise SpecificationError("initial_prob must be a probability vector.")

    filtered = np.empty((n, k), dtype=np.float64)
    predicted = np.empty((n, k), dtype=np.float64)
    contributions = np.empty(n, dtype=np.float64)

    prev_filtered = xi0
    for t in range(n):
        xi_pred = xi0 if t == 0 else prev_filtered @ p
        predicted[t] = xi_pred
        log_joint = np.log(np.clip(xi_pred, _TINY, None)) + logd[t]
        max_log = float(np.max(log_joint))
        if not np.isfinite(max_log):
            raise NumericalError(
                f"all regime densities vanished at period {t}; the model cannot "
                "explain this observation under any regime."
            )
        weights = np.exp(log_joint - max_log)
        denom = float(weights.sum())
        contributions[t] = max_log + np.log(denom)
        xi_filt = weights / denom
        filtered[t] = xi_filt
        prev_filtered = xi_filt

    return _HamiltonFilterResult(
        filtered_prob=filtered,
        predicted_prob=predicted,
        loglikelihood=float(contributions.sum()),
        loglikelihood_contributions=contributions,
    )
