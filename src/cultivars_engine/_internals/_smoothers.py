# filepath: /src/cultivars_engine/_internals/_smoothers.py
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
r"""The Kim smoother: full-sample regime probabilities of a Markov chain.

One function, :func:`_kim_smoother`, the backward recursion that
turns filtered regime probabilities into smoothed ones. In symbols,
with :math:`\odot` and :math:`\oslash` the elementwise product and
quotient, the backward step is

.. math::

   \xi_{t \mid T} = \xi_{t \mid t} \odot
   \Bigl[ P \bigl( \xi_{t+1 \mid T} \oslash \xi_{t+1 \mid t} \bigr)
   \Bigr], \qquad t = T - 1, \ldots, 1,

started from the last filtered vector :math:`\xi_{T \mid T}`.

Two commitments shape the module. First, like the filter it reads
probabilities and a transition matrix and nothing else, so it serves
every model with a discrete regime chain. Second, it returns the
joint probabilities of consecutive regimes along with the marginals,
because the joint terms are what an EM update of the transition
matrix is computed from, and they fall out of the recursion at no
further cost.

The forward pass is
:func:`~cultivars_engine._internals._filters._hamilton_filter`, and
the marginal and pairwise probabilities are returned as a
:class:`~cultivars_engine._internals._results._KimSmootherResult`.

References:
    Kim, C.-J. (1994). Dynamic linear models with Markov-switching.
    *Journal of Econometrics*, 60(1-2), 1-22.

Example:
    Summing the joint probabilities over the second regime gives the
    smoothed marginal of the first period of each pair, and summing
    over the first gives that of the second:

    >>> import numpy as np
    >>> from cultivars_engine._internals._filters import _hamilton_filter
    >>> from cultivars_engine._internals._smoothers import _kim_smoother
    >>> transition = np.array([[0.95, 0.05], [0.10, 0.90]])
    >>> density = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
    >>> smoothed = _kim_smoother(
    ...     _hamilton_filter(np.log(density), transition), transition
    ... )
    >>> joint = smoothed.smoothed_joint_prob
    >>> bool(np.allclose(joint.sum(axis=2), smoothed.smoothed_prob[:-1]))
    True
    >>> bool(np.allclose(joint.sum(axis=1), smoothed.smoothed_prob[1:]))
    True
"""

import numpy as np
import numpy.typing as npt

from .._core._defaults import (
    _TINY,
)
from .._core._validators import (
    _validate_transition,
)
from ..exceptions import DimensionError
from ._results import _HamiltonFilterResult, _KimSmootherResult

__all__ = [
    "_kim_smoother",
]


def _kim_smoother(
    filter_result: _HamiltonFilterResult, transition: npt.ArrayLike
) -> _KimSmootherResult:
    r"""Run the Kim backward smoother given a Hamilton-filter pass.

    Implements Kim's (1994) smoother for a discrete chain. Working
    backward from the last period, where the smoothed and the filtered
    probabilities coincide,

    .. math::

       \Pr(S_t = i, S_{t+1} = j \mid y_{1:T})
       = \xi_{t \mid t}(i)\, P_{ij}\,
       \frac{\xi_{t+1 \mid T}(j)}{\xi_{t+1 \mid t}(j)}, \qquad
       \xi_{t \mid T}(i) = \sum_{j}
       \Pr(S_t = i, S_{t+1} = j \mid y_{1:T}) .

    For a chain observed only through densities that depend on the
    current regime, the recursion is exact: the marginals it returns are
    the ones full enumeration of the regime paths gives.

    Args:
        filter_result: The output of
            :func:`~cultivars_engine._internals._filters._hamilton_filter`
            on the same data.
        transition: The same row-stochastic ``(K, K)`` transition matrix
            used for filtering.

    Returns:
        A :class:`~cultivars_engine._internals._results._KimSmootherResult`
        with smoothed marginal and consecutive-pair regime probabilities.
        The pair array has ``T - 1`` entries, entry :math:`t` joining
        period :math:`t` with period :math:`t + 1`. The last period's
        smoothed probabilities are its filtered ones.

    Raises:
        DimensionError: If ``transition`` is not ``(K, K)`` for the
            :math:`K` of the filter pass.
        SpecificationError: If ``transition`` is not row-stochastic.

    Warning:
        Nothing checks that ``transition`` is the matrix the filter was
        run with. If it is not, the marginals are still rescaled to sum
        to one and look like probabilities, while the joint array is left
        as computed and no longer sums to one at each period. The last
        example pins this.

    Note:
        A filter pass that covers no periods raises a raw ``IndexError``.
        A predicted probability of zero is floored at
        :data:`~cultivars_engine._core._defaults._TINY` before the
        division.

    See Also:
        * :func:`~cultivars_engine._internals._filters._hamilton_filter` --
          the forward pass this reads.
        * :meth:`._MarkovSwitchingStateSpace.smooth_densities`
          -- the substrate method that calls this.
        * :class:`~cultivars_engine._internals._states._ExpectationMaximizationState`
          -- where an EM run keeps the smoothed probabilities.

    References:
        Kim, C.-J. (1994). Dynamic linear models with Markov-switching.
        *Journal of Econometrics*, 60(1-2), 1-22.

    Example:
        The smoothed probabilities agree with enumeration of the eight
        regime paths of a three-period, two-regime chain:

        >>> import itertools
        >>> import numpy as np
        >>> from cultivars_engine._internals._filters import _hamilton_filter
        >>> transition = np.array([[0.95, 0.05], [0.10, 0.90]])
        >>> density = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
        >>> start = np.array([2.0, 1.0]) / 3.0
        >>> result = _hamilton_filter(np.log(density), transition, initial_prob=start)
        >>> smoothed = _kim_smoother(result, transition)
        >>> exact = np.zeros((3, 2))
        >>> for path in itertools.product(range(2), repeat=3):
        ...     weight = start[path[0]] * density[0, path[0]]
        ...     for t in (1, 2):
        ...         weight *= transition[path[t - 1], path[t]] * density[t, path[t]]
        ...     for t in range(3):
        ...         exact[t, path[t]] += weight
        >>> exact /= exact.sum(axis=1, keepdims=True)
        >>> bool(np.allclose(smoothed.smoothed_prob, exact))
        True
        >>> bool(np.allclose(smoothed.smoothed_prob[-1], result.filtered_prob[-1]))
        True

        The joint probabilities of each pair of periods sum to one:

        >>> smoothed.smoothed_joint_prob.shape
        (2, 2, 2)
        >>> bool(np.allclose(smoothed.smoothed_joint_prob.sum(axis=(1, 2)), 1.0))
        True

        The defect stated above. Smoothing with a matrix other than the
        filter's gives marginals that sum to one and joints that do not:

        >>> other = np.array([[0.5, 0.5], [0.5, 0.5]])
        >>> wrong = _kim_smoother(result, other)
        >>> bool(np.allclose(wrong.smoothed_prob.sum(axis=1), 1.0))
        True
        >>> bool(np.allclose(wrong.smoothed_joint_prob.sum(axis=(1, 2)), 1.0))
        False
    """
    filtered = filter_result.filtered_prob
    predicted = filter_result.predicted_prob
    n, k = filtered.shape
    p = _validate_transition(transition, k)
    if p.shape[0] != k:
        raise DimensionError(f"transition is {p.shape[0]}x{p.shape[0]} but filter implies K={k}.")

    smoothed = np.empty((n, k), dtype=np.float64)
    smoothed[-1] = filtered[-1]
    joint = np.zeros((max(n - 1, 0), k, k), dtype=np.float64)

    for t in range(n - 2, -1, -1):
        pred_next = np.clip(predicted[t + 1], _TINY, None)
        ratio = smoothed[t + 1] / pred_next  # length K over j
        # Pr(S_t=i, S_{t+1}=j | Y_T) = filt[t, i] * P_ij * ratio_j.
        joint_t = filtered[t][:, None] * p * ratio[None, :]
        joint[t] = joint_t
        smoothed[t] = joint_t.sum(axis=1)
        total = smoothed[t].sum()
        if total > 0.0:
            smoothed[t] /= total

    return _KimSmootherResult(smoothed_prob=smoothed, smoothed_joint_prob=joint)
