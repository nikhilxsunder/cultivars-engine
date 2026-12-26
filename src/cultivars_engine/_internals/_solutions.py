# filepath: /src/cultivars_engine/_internals/_solutions.py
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
r"""The perturbation solution of a dynamic equilibrium model.

One record, :class:`_PerturbationSolution`, holding the Taylor
coefficients of the state transition and the control policy around
the deterministic steady state. With :math:`x_t` the predetermined
states and :math:`y_t` the controls, both in deviations from the
steady state, and :math:`\sigma` the perturbation parameter that
scales the shocks,

.. math::

   y_t = g_x x_t + \tfrac{1}{2} g_{xx} (x_t \otimes x_t)
   + \tfrac{1}{2} g_{\sigma\sigma} \sigma^2,

.. math::

   x_{t+1} = h_x x_t + \tfrac{1}{2} h_{xx} (x_t \otimes x_t)
   + \tfrac{1}{2} h_{\sigma\sigma} \sigma^2
   + \sigma\, \eta\, \varepsilon_{t+1} .

The solver in :mod:`~cultivars_engine._internals._solvers` produces
it; the emitters turn it into a state space, the simulators iterate
it, and the posterior record recomputes it draw by draw.

Two commitments shape the module. First, one record serves both
orders: at first order the second-order blocks are present and zero,
so a consumer written for the quadratic form reads a linear solution
without a branch. Second, the record holds coefficients and the point
they were taken at, and nothing about the model that produced them:
it can be simulated, filtered or stored without the equilibrium
conditions.

References:
    Schmitt-Grohe, S., & Uribe, M. (2004). Solving dynamic general
    equilibrium models using a second-order approximation to the
    policy function. *Journal of Economic Dynamics and Control*,
    28(4), 755-775.

Example:
    A first-order solution with one state, one control and one
    shock:

    >>> import numpy as np
    >>> from cultivars_engine._internals._solutions import _PerturbationSolution
    >>> solution = _PerturbationSolution(
    ...     h_x=np.array([[0.9]]),
    ...     g_x=np.array([[0.5]]),
    ...     h_xx=np.zeros((1, 1)),
    ...     g_xx=np.zeros((1, 1)),
    ...     h_ss=np.zeros(1),
    ...     g_ss=np.zeros(1),
    ...     eta=np.array([[0.01]]),
    ...     x_ss=np.zeros(1),
    ...     y_ss=np.ones(1),
    ...     order=1,
    ... )
    >>> solution.n_states, solution.n_controls, solution.n_shocks, solution.is_stable
    (1, 1, 1, True)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "_PerturbationSolution",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _PerturbationSolution:
    r"""A second-order perturbation solution in Schmitt-Grohe-Uribe form.

    With :math:`x` the predetermined states and :math:`y` the controls,
    in deviations from the steady state,

    .. math::

       y_t = g_x x_t + \tfrac{1}{2} g_{xx} (x_t \otimes x_t)
       + \tfrac{1}{2} g_{\sigma\sigma} \sigma^2,

    .. math::

       x_{t+1} = h_x x_t + \tfrac{1}{2} h_{xx} (x_t \otimes x_t)
       + \tfrac{1}{2} h_{\sigma\sigma} \sigma^2
       + \sigma\, \eta\, \varepsilon_{t+1} .

    The first-order blocks are the linear solution. The second-order
    blocks act on the Kronecker square of the state, and the constants
    :math:`h_{\sigma\sigma}` and :math:`g_{\sigma\sigma}` are the risk
    corrections: the shift of the mean of the variables that uncertainty
    causes, which a linear solution sets to zero.

    Attributes:
        h_x: ``(n_x, n_x)`` first-order state transition.
        g_x: ``(n_y, n_x)`` first-order policy.
        h_xx: ``(n_x, n_x * n_x)`` second-order state coefficients, acting
            on ``x kron x``.
        g_xx: ``(n_y, n_x * n_x)`` second-order policy coefficients.
        h_ss: ``(n_x,)`` risk correction of the states.
        g_ss: ``(n_y,)`` risk correction of the controls.
        eta: ``(n_x, n_eps)`` shock loading.
        x_ss: ``(n_x,)`` steady-state states.
        y_ss: ``(n_y,)`` steady-state controls.
        order: ``1`` or ``2``; at order one every second-order block is
            zero.

    Note:
        The record is frozen and keyword-only and validates nothing: the
        shapes are taken on trust from the solver, and ``order`` is not
        checked against the blocks. The public name is
        :class:`~cultivars.multivariate.structural.perturbation.PerturbationDSGESolution`.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._solve_perturbation`
          -- which computes one from the equilibrium conditions.
        * :func:`~cultivars_engine._core._matrices._second_order` -- the
          solve for the second-order blocks.
        * :func:`~cultivars_engine._internals._emitters._linear_state_space`
          and
          :func:`~cultivars_engine._internals._emitters._pruned_state_space`
          -- which turn it into a state space.
        * :func:`~cultivars_engine._internals._simulators._simulate_perturbation`
          and
          :func:`~cultivars_engine._internals._simulators._simulate_pruned`
          -- which iterate it.

    References:
        Schmitt-Grohe, S., & Uribe, M. (2004). Solving dynamic general
        equilibrium models using a second-order approximation to the
        policy function. *Journal of Economic Dynamics and Control*,
        28(4), 755-775.

    Example:
        Two states, one control and one shock, at first order:

        >>> import numpy as np
        >>> solution = _PerturbationSolution(
        ...     h_x=np.array([[0.9, 0.1], [0.0, 0.5]]),
        ...     g_x=np.array([[0.4, 0.2]]),
        ...     h_xx=np.zeros((2, 4)),
        ...     g_xx=np.zeros((1, 4)),
        ...     h_ss=np.zeros(2),
        ...     g_ss=np.zeros(1),
        ...     eta=np.array([[0.0], [0.01]]),
        ...     x_ss=np.zeros(2),
        ...     y_ss=np.ones(1),
        ...     order=1,
        ... )
        >>> solution.n_states, solution.n_controls, solution.n_shocks
        (2, 1, 1)
        >>> solution.is_stable
        True
    """

    h_x: npt.NDArray[np.float64]
    """First-order state transition, ``(n_x, n_x)``.

    Its eigenvalues decide the stability of the solution.
    """
    g_x: npt.NDArray[np.float64]
    """First-order control policy, ``(n_y, n_x)``."""
    h_xx: npt.NDArray[np.float64]
    """Second-order state coefficients, ``(n_x, n_x * n_x)``.

    Acting on ``x kron x``; zero at order one.
    """
    g_xx: npt.NDArray[np.float64]
    """Second-order control coefficients, ``(n_y, n_x * n_x)``.

    Acting on ``x kron x``; zero at order one.
    """
    h_ss: npt.NDArray[np.float64]
    """Risk correction of the states, ``(n_x,)``; zero at order one."""
    g_ss: npt.NDArray[np.float64]
    """Risk correction of the controls, ``(n_y,)``; zero at order one."""
    eta: npt.NDArray[np.float64]
    """Shock loading on the states, ``(n_x, n_eps)``."""
    x_ss: npt.NDArray[np.float64]
    """Steady-state values of the states, ``(n_x,)``.

    The point the state deviations are measured from.
    """
    y_ss: npt.NDArray[np.float64]
    """Steady-state values of the controls, ``(n_y,)``."""
    order: int
    """Approximation order, ``1`` or ``2``.

    At order one every second-order block is zero.
    """

    @property
    def n_states(self) -> int:
        """Predetermined states.

        Returns:
            The number ``n_x`` of states, read from ``h_x``.
        """
        return int(self.h_x.shape[0])

    @property
    def n_controls(self) -> int:
        """Non-predetermined variables.

        Returns:
            The number ``n_y`` of controls, read from ``g_x``.
        """
        return int(self.g_x.shape[0])

    @property
    def n_shocks(self) -> int:
        """Structural shocks.

        Returns:
            The number ``n_eps`` of shocks, read from ``eta``.
        """
        return int(self.eta.shape[1])

    @property
    def is_stable(self) -> bool:
        r"""Whether the first-order state transition is a contraction.

        .. math::

           \max_i \lvert \lambda_i(h_x) \rvert < 1 .

        Returns:
            ``True`` when every eigenvalue of ``h_x`` has modulus strictly
            below one.

        Note:
            No tolerance is applied, so a unit root reads as unstable, unlike
            the stability assessment of the reduced-form models, which takes
            one. A model with no states raises a raw ``ValueError``.

        Example:
            >>> import numpy as np
            >>> blocks = dict(
            ...     g_x=np.zeros((1, 1)), h_xx=np.zeros((1, 1)), g_xx=np.zeros((1, 1)),
            ...     h_ss=np.zeros(1), g_ss=np.zeros(1), eta=np.ones((1, 1)),
            ...     x_ss=np.zeros(1), y_ss=np.zeros(1), order=1,
            ... )
            >>> _PerturbationSolution(h_x=np.array([[0.99]]), **blocks).is_stable
            True
            >>> _PerturbationSolution(h_x=np.array([[1.0]]), **blocks).is_stable
            False
        """
        return bool(np.max(np.abs(np.linalg.eigvals(self.h_x))) < 1.0)
