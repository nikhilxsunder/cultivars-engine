# filepath: /src/cultivars_engine/_internals/_states.py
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
r"""End points of an expectation-maximization run for a switching model.

Two records, one for the switching autoregression and one for the
switching VAR. Each holds the parameters at the last iteration, the
three sets of regime probabilities from the final E-step, the log
likelihood, and whether the run converged. The three probabilities
are, for the regime :math:`S_t` and a sample of :math:`T` periods,

.. math::

   \Pr(S_t \mid y_{1:t-1}), \qquad \Pr(S_t \mid y_{1:t}), \qquad
   \Pr(S_t \mid y_{1:T}) ,

the predicted, the filtered and the smoothed.

Two commitments shape the module. First, a record is the whole
outcome of one start and nothing else: the likelihood of a
Markov-switching model has local maxima, so the models screen
several starts with a short run each, compare these records by
``llf``, and continue the best to convergence; that comparison needs
every start in the same shape. Second, the records
are internal. They are what the EM loop returns to the model, which
packs the winner into a fit record; nothing here is shown to a user.

Layout. :class:`_ExpectationMaximizationState` for the univariate
model, :class:`_VectorExpectationMaximizationState` for the vector
one. The fields that differ are the parameters; the probabilities,
the likelihood and the two bookkeeping fields are the same.

Example:
    Two starts are compared by their likelihood:

    >>> import numpy as np
    >>> from cultivars_engine._internals._states import _ExpectationMaximizationState
    >>> def run(llf, converged):
    ...     half = np.full((3, 2), 0.5)
    ...     return _ExpectationMaximizationState(
    ...         transition=np.full((2, 2), 0.5),
    ...         intercepts=np.zeros(2),
    ...         ar_params=np.zeros((2, 0)),
    ...         sigma2=np.ones(2),
    ...         filtered_prob=half,
    ...         predicted_prob=half,
    ...         smoothed_prob=half,
    ...         llf=llf,
    ...         n_iter=10,
    ...         converged=converged,
    ...     )
    >>> best = max([run(-120.0, True), run(-118.5, True)], key=lambda state: state.llf)
    >>> best.llf, best.converged
    (-118.5, True)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "_ExpectationMaximizationState",
    "_VectorExpectationMaximizationState",
]


@dataclass(frozen=True, slots=True)
class _ExpectationMaximizationState:
    r"""The end point of one EM run for a Markov-switching autoregression.

    For :math:`K` regimes, order :math:`p` and an effective sample of
    :math:`T` periods, the model is

    .. math::

       y_t = c_{S_t} + \sum_{i=1}^{p} \phi_{i, S_t}\, y_{t-i}
       + \sigma_{S_t}\, \varepsilon_t,
       \qquad \Pr(S_t = j \mid S_{t-1} = i) = P_{ij} ,

    and the record holds :math:`P`, the regime parameters and the regime
    probabilities at the last completed iteration. A block that does not
    switch is stored with equal entries across regimes, so the arrays
    have the same shape whatever switches.

    Attributes:
        transition: :math:`P`, shape ``(K, K)``, rows summing to one.
        intercepts: :math:`c`, shape ``(K,)``.
        ar_params: :math:`\phi`, shape ``(K, p)``.
        sigma2: :math:`\sigma^2`, shape ``(K,)``.
        filtered_prob: :math:`\Pr(S_t \mid y_{1:t})`, shape ``(T, K)``.
        predicted_prob: :math:`\Pr(S_t \mid y_{1:t-1})`, shape ``(T, K)``.
        smoothed_prob: :math:`\Pr(S_t \mid y_{1:T})`, shape ``(T, K)``.
        llf: Log likelihood at the last completed iteration.
        n_iter: EM iterations run.
        converged: Whether the tolerance was met before the cap.

    Note:
        The fields are positional and are not validated. The regime
        labels are arbitrary: two records that differ by a permutation of
        the regimes describe the same fit, and the model orders the
        regimes when it packs the winner.

        When ``converged`` is ``True`` the probabilities and ``llf`` are
        those of the stored parameters. When the run stops at the
        iteration cap they are not: the last M-step has already updated
        the parameters, and the probabilities and ``llf`` belong to the
        parameters before that update.

    See Also:
        * :meth:`~cultivars_engine._internals._models._MarkovSwitchingModel._run_em`
          -- which returns one for each start.
        * :class:`_VectorExpectationMaximizationState` -- the record of
          the switching VAR.
        * :func:`~cultivars_engine._internals._filters._hamilton_filter`
          and :func:`~cultivars_engine._internals._smoothers._kim_smoother`
          -- which compute the three probabilities.
        * :data:`~cultivars_engine._core._defaults._DEFAULT_STARTS` -- how
          many starts are compared by default.

    Example:
        Two regimes, one lag and four periods, with a variance that does
        not switch:

        >>> import numpy as np
        >>> half = np.full((4, 2), 0.5)
        >>> state = _ExpectationMaximizationState(
        ...     np.array([[0.9, 0.1], [0.2, 0.8]]),
        ...     np.array([-1.0, 1.0]),
        ...     np.array([[0.3], [0.3]]),
        ...     np.array([0.5, 0.5]),
        ...     half,
        ...     half,
        ...     half,
        ...     -7.25,
        ...     12,
        ...     True,
        ... )
        >>> state.ar_params.shape, state.smoothed_prob.shape, state.llf
        ((2, 1), (4, 2), -7.25)
    """

    transition: npt.NDArray[np.float64]
    """Row-stochastic transition matrix, ``(K, K)``.

    Entry ``[i, j]`` is the probability of moving from regime ``i`` to
    regime ``j``.
    """
    intercepts: npt.NDArray[np.float64]
    """Regime intercepts, ``(K,)``.

    Equal across regimes when the mean does not switch.
    """
    ar_params: npt.NDArray[np.float64]
    """Regime autoregressive coefficients, ``(K, p)``.

    Equal rows when the coefficients do not switch.
    """
    sigma2: npt.NDArray[np.float64]
    """Regime innovation variances, ``(K,)``.

    Equal across regimes when the variance does not switch.
    """
    filtered_prob: npt.NDArray[np.float64]
    r"""Filtered regime probabilities :math:`\Pr(S_t \mid y_{1:t})`, ``(T, K)``."""
    predicted_prob: npt.NDArray[np.float64]
    r"""Predicted regime probabilities :math:`\Pr(S_t \mid y_{1:t-1})`, ``(T, K)``."""
    smoothed_prob: npt.NDArray[np.float64]
    r"""Smoothed regime probabilities :math:`\Pr(S_t \mid y_{1:T})`, ``(T, K)``."""
    llf: float
    """Log likelihood at the last completed iteration.

    The quantity the starts are compared by.
    """
    n_iter: int
    """EM iterations run."""
    converged: bool
    """Whether the run met its convergence tolerance before the iteration cap."""


@dataclass(frozen=True, kw_only=True)
class _VectorExpectationMaximizationState:
    r"""The end point of one EM run for a Markov-switching VAR.

    For :math:`M` regimes and :math:`k` variables, the model is

    .. math::

       y_t = B_{S_t}^\top x_t + u_t, \qquad
       u_t \mid S_t \sim \mathcal{N}(0, \Sigma_{S_t}), \qquad
       \Pr(S_t = j \mid S_{t-1} = i) = P_{ij} ,

    with :math:`x_t` the deterministic terms and the lags, and the record
    holds :math:`P`, the regime coefficient matrices and covariances, and
    the regime probabilities at the last completed iteration.

    Attributes:
        transition: :math:`P`, shape ``(M, M)``, rows summing to one.
        coefficients: Regime coefficient matrices, regimes on the leading
            axis.
        sigmas: :math:`\Sigma`, shape ``(M, k, k)``.
        filtered_prob: :math:`\Pr(S_t \mid y_{1:t})`, shape ``(T, M)``.
        predicted_prob: :math:`\Pr(S_t \mid y_{1:t-1})`, shape ``(T, M)``.
        smoothed_prob: :math:`\Pr(S_t \mid y_{1:T})`, shape ``(T, M)``.
        llf: Log likelihood at the last completed iteration.
        n_iter: EM iterations run.
        converged: Whether the tolerance was met before the cap.

    Note:
        Unlike the univariate record this one is keyword-only. The
        fields are not validated, and the remark on a run that stops at
        the iteration cap in :class:`_ExpectationMaximizationState`
        applies here too.

    See Also:
        * :meth:`._MarkovSwitchingVectorAutoRegressionModel._run_em`
          -- which returns one for each start.
        * :class:`_ExpectationMaximizationState` -- the univariate
          record.

    Example:
        Two regimes and two variables over three periods:

        >>> import numpy as np
        >>> half = np.full((3, 2), 0.5)
        >>> state = _VectorExpectationMaximizationState(
        ...     transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        ...     coefficients=np.zeros((2, 3, 2)),
        ...     sigmas=np.stack([np.eye(2), 2.0 * np.eye(2)]),
        ...     filtered_prob=half,
        ...     predicted_prob=half,
        ...     smoothed_prob=half,
        ...     llf=-10.5,
        ...     n_iter=20,
        ...     converged=False,
        ... )
        >>> state.sigmas.shape, state.converged
        ((2, 2, 2), False)
    """

    transition: npt.NDArray[np.float64]
    """Row-stochastic transition matrix, ``(M, M)``."""
    coefficients: npt.NDArray[np.float64]
    """Regime coefficient matrices, regimes on the leading axis."""
    sigmas: npt.NDArray[np.float64]
    """Regime innovation covariances, ``(M, k, k)``."""
    filtered_prob: npt.NDArray[np.float64]
    r"""Filtered regime probabilities :math:`\Pr(S_t \mid y_{1:t})`, ``(T, M)``."""
    predicted_prob: npt.NDArray[np.float64]
    r"""Predicted regime probabilities :math:`\Pr(S_t \mid y_{1:t-1})`, ``(T, M)``."""
    smoothed_prob: npt.NDArray[np.float64]
    r"""Smoothed regime probabilities :math:`\Pr(S_t \mid y_{1:T})`, ``(T, M)``."""
    llf: float
    """Log likelihood at the last completed iteration."""
    n_iter: int
    """EM iterations run."""
    converged: bool
    """Whether the run met its convergence tolerance before the iteration cap."""
