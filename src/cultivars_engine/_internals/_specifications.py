# filepath: /src/cultivars_engine/_internals/_specifications.py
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

r"""Model specifications: what a user-written model supplies to the engine.

One protocol, :class:`_PerturbationModelSpecification`, the contract
a rational-expectations model satisfies to be solved by perturbation
and estimated. With :math:`x_t` the predetermined states (exogenous
driving processes included), :math:`y_t` the controls and
:math:`z_t` the observables, a model is

.. math::

   \mathbb{E}_t\, f(y_{t+1}, y_t, x_{t+1}, x_t; \theta) = 0, \qquad
   x_{t+1} = h(x_t, \sigma) + \sigma\, \eta(\theta)\, \varepsilon_{t+1},
   \qquad y_t = g(x_t, \sigma),

.. math::

   z_t = D(\theta) \begin{pmatrix} x_t \\ y_t \end{pmatrix}
   + d(\theta) + e_t, \qquad e_t \sim \mathcal{N}(0, R(\theta)) ,

and the specification supplies :math:`f`, the steady state it is
expanded around, :math:`\eta`, the measurement blocks
:math:`(D, d, R)` and a prior on :math:`\theta`. The policy functions
:math:`g` and :math:`h` are what the engine solves for.

Two commitments shape the module. First, the model is written as
plain methods on a class: the user writes the equilibrium
conditions, the steady state, the shock loading, the measurement
equation and the prior; the engine differentiates, solves, filters
and samples. Second, the protocol is structural, so the class
inherits from nothing and a model written without this package
installed still satisfies it.

Layout. The solver that consumes a specification is
:func:`~cultivars_engine._internals._solvers._solve_perturbation`,
the estimation engine is
:class:`~cultivars_engine._internals._models._PerturbationModel`,
and the public front is
:class:`cultivars.multivariate.structural.perturbation.PerturbationDSGE`.

Background: perturbation solution of rational-expectations models,
to second order. Schmitt-Grohe and Uribe (2004) showed that the
Taylor coefficients of the policy functions :math:`g` and :math:`h`
around the deterministic steady state solve a sequence of *linear*
problems once the first-order coefficients are known: the first
order is the Blanchard-Kahn / Klein generalized-Schur problem, the
second order in :math:`x` is one linear system in
:math:`(g_{xx}, h_{xx})`, and the risk correction is one linear
system in :math:`(g_{\sigma\sigma}, h_{\sigma\sigma})` -- with the
cross terms :math:`g_{x\sigma}` and :math:`h_{x\sigma}` identically
zero.

Derivatives of :math:`f` are taken numerically (central
differences), so the model is supplied as a plain callable and no
symbolic layer is needed; the cost is a step-size floor on accuracy
of order ``1e-8`` in the second derivatives, immaterial next to the
perturbation error itself.

The second-order solution is carried as the *pruned* state space of
Kim, Kim, Schaumburg, and Sims (2008) in the form of Andreasen,
Fernandez-Villaverde, and Rubio-Ramirez (2018): a first-order state
and a second-order state evolve side by side, the quadratic term is
fed only by the first-order state, and the system cannot explode.
That is what makes it a well-posed customer of the nonlinear
filters.

References:
    Schmitt-Grohe, S., & Uribe, M. (2004). Solving dynamic general
    equilibrium models using a second-order approximation to the
    policy function. *Journal of Economic Dynamics and Control*,
    28(4), 755-775.

    Klein, P. (2000). Using the generalized Schur form to solve a
    multivariate linear rational expectations model. *Journal of
    Economic Dynamics and Control*, 24(10), 1405-1423.

    Kim, J., Kim, S., Schaumburg, E., & Sims, C. A. (2008). Calculating
    and using second-order accurate solutions of discrete time
    dynamic equilibrium models. *Journal of Economic Dynamics and
    Control*, 32(11), 3397-3414.

    Andreasen, M. M., Fernandez-Villaverde, J., & Rubio-Ramirez, J. F.
    (2018). The pruned state-space system for non-linear DSGE
    models: Theory and empirical applications. *Review of Economic
    Studies*, 85(1), 1-49.

    Fernandez-Villaverde, J., & Rubio-Ramirez, J. F. (2007). Estimating
    macroeconomic models: A likelihood approach. *Review of Economic
    Studies*, 74(4), 1059-1087.

Example:
    A latent AR(1) written as a specification, and its first-order
    solution: the control equals the state, and the state decays at
    ``rho``.

    >>> import numpy as np
    >>> from cultivars_engine._internals._solvers import _solve_perturbation
    >>> class Latent:
    ...     parameter_names = ("rho", "sigma")
    ...     bounds = ((0.0, 0.99), (0.01, 1.0))
    ...     n_states, n_controls = 1, 1
    ...
    ...     def equations(self, theta, y_next, y, x_next, x):
    ...         return np.array([y[0] - x[0], x_next[0] - theta[0] * x[0]])
    ...
    ...     def steady_state(self, theta):
    ...         return np.zeros(1), np.zeros(1)
    ...
    ...     def shock_loading(self, theta):
    ...         return np.array([[theta[1]]])
    ...
    ...     def observation(self, theta):
    ...         return np.array([[0.0, 1.0]]), np.zeros(1), np.array([[1e-4]])
    ...
    ...     def log_prior(self, theta):
    ...         return 0.0
    >>> model, theta = Latent(), np.array([0.8, 0.5])
    >>> x_ss, y_ss = model.steady_state(theta)
    >>> solution = _solve_perturbation(
    ...     lambda y_next, y, x_next, x: model.equations(theta, y_next, y, x_next, x),
    ...     x_ss,
    ...     y_ss,
    ...     model.shock_loading(theta),
    ...     order=1,
    ... )
    >>> solution.h_x.round(6).tolist(), solution.g_x.round(6).tolist()
    ([[0.8]], [[1.0]])
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

__all__ = [
    "_PerturbationModelSpecification",
]


class _PerturbationModelSpecification(Protocol):
    r"""What a perturbation model must supply to be solved and estimated.

    Every method takes the structural parameter vector ``theta`` in its
    natural (constrained) space. The engine differentiates ``equations``
    numerically, so it must be smooth in its arguments near the steady
    state and must be written in the variables the approximation should
    be taken in -- write it in logs for a log-linear approximation.

    The five methods are the five objects of the model

    .. math::

       \mathbb{E}_t\, f(y_{t+1}, y_t, x_{t+1}, x_t; \theta) = 0, \qquad
       x_{t+1} = h(x_t, \sigma) + \sigma\, \eta\, \varepsilon_{t+1},
       \qquad
       z_t = D \begin{pmatrix} x_t \\ y_t \end{pmatrix} + d + e_t ,

    ``equations`` for :math:`f`, ``steady_state`` for the point
    :math:`(\bar x, \bar y)` with :math:`f(\bar y, \bar y, \bar x, \bar x)
    = 0`, ``shock_loading`` for :math:`\eta`, ``observation`` for
    :math:`(D, d, \operatorname{Var} e_t)`, and ``log_prior`` for the
    density of :math:`\theta`.

    Attributes:
        parameter_names: One label per structural parameter.
        bounds: ``(d, 2)`` lower and upper bounds per parameter;
            ``-inf`` / ``inf`` for an unbounded side.
        n_states: Predetermined variables, exogenous processes included.
        n_controls: Non-predetermined variables.

    Note:
        The protocol is not ``runtime_checkable``, and nothing here checks
        an implementation against it. A method with the wrong signature or
        a return of the wrong shape surfaces where the engine first uses
        it, and a missing member as a raw ``AttributeError``. What the
        model does check on construction is that ``bounds`` is ``(d, 2)``
        with each lower bound below its upper one and that there is one
        name per bound; what the solver checks is that ``equations``
        returns ``n_states + n_controls`` residuals and that they vanish
        at the steady state.

        ``n_states`` and ``n_controls`` are declared here and read by
        nothing in the engine: the counts are taken from the lengths of
        the two arrays ``steady_state`` returns. A specification that
        states them wrongly, or omits them, is solved all the same.

    See Also:
        * :class:`~cultivars.multivariate.structural.perturbation.PerturbationModelSpecification`
          -- the public name of this class.
        * :class:`~cultivars_engine._internals._models._PerturbationModel`
          -- the engine that reads a specification.
        * :func:`~cultivars_engine._internals._solvers._solve_perturbation`
          -- the solver the equations, steady state and loading go to.
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- the solved policy functions.

    Example:
        A class with the members is a specification; there is nothing to
        inherit. Its residuals vanish at its steady state:

        >>> import numpy as np
        >>> class Latent:
        ...     parameter_names = ("rho", "sigma")
        ...     bounds = ((0.0, 0.99), (0.01, 1.0))
        ...     n_states, n_controls = 1, 1
        ...
        ...     def equations(self, theta, y_next, y, x_next, x):
        ...         return np.array([y[0] - x[0], x_next[0] - theta[0] * x[0]])
        ...
        ...     def steady_state(self, theta):
        ...         return np.zeros(1), np.zeros(1)
        ...
        ...     def shock_loading(self, theta):
        ...         return np.array([[theta[1]]])
        ...
        ...     def observation(self, theta):
        ...         return np.array([[0.0, 1.0]]), np.zeros(1), np.array([[1e-4]])
        ...
        ...     def log_prior(self, theta):
        ...         return 0.0
        >>> model, theta = Latent(), np.array([0.8, 0.5])
        >>> x_ss, y_ss = model.steady_state(theta)
        >>> model.equations(theta, y_ss, y_ss, x_ss, x_ss).tolist()
        [0.0, 0.0]
        >>> design, intercept, obs_cov = model.observation(theta)
        >>> design.shape == (1, model.n_states + model.n_controls)
        True
    """

    parameter_names: Sequence[str]
    """One label per structural parameter, in the order of ``theta``.

    Used in summaries and in the messages that report a parameter out
    of bounds.
    """
    bounds: Sequence[tuple[float, float]]
    """``(lower, upper)`` per parameter; ``-inf`` or ``inf`` for an open side.

    The engine maps each bounded parameter to an unconstrained coordinate,
    so the bounds define the space the optimizer and the chain move in.
    """
    n_states: int
    """Number of predetermined variables ``n_x``, exogenous processes included.

    Not read by the engine, which takes the count from ``steady_state``.
    """
    n_controls: int
    """Number of non-predetermined variables ``n_y``.

    Not read by the engine, which takes the count from ``steady_state``.
    """

    def equations(
        self,
        theta: npt.NDArray[np.float64],
        y_next: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        x_next: npt.NDArray[np.float64],
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        r"""Residuals of the equilibrium conditions at one point.

        .. math::

           f(y_{t+1}, y_t, x_{t+1}, x_t; \theta) ,

        the function whose conditional expectation the model sets to zero,
        ``n_states + n_controls`` residuals in all. Called many times with
        perturbed arguments to build numerical derivatives, so it must be
        smooth near the steady state and free of side effects.

        Args:
            theta: Structural parameters in the constrained space.
            y_next: Controls next period, ``(n_controls,)``.
            y: Controls this period, ``(n_controls,)``.
            x_next: States next period, ``(n_states,)``.
            x: States this period, ``(n_states,)``.

        Returns:
            The residual vector, ``(n_states + n_controls,)``; zero at the
            steady state.
        """
        ...

    def steady_state(
        self, theta: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        r"""The point the solution is expanded around.

        The pair :math:`(\bar x, \bar y)` solving the equations with
        expectations removed, :math:`f(\bar y, \bar y, \bar x, \bar x) = 0`.
        The solver refuses a point whose largest residual exceeds ``1e-6``.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            The steady-state states, ``(n_states,)``, and controls,
            ``(n_controls,)``. Their lengths are what the engine takes as
            the two counts.
        """
        ...

    def shock_loading(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""Loading of the standard-normal shocks on the states.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            The ``(n_states, n_shocks)`` matrix :math:`\eta`. A row of zeros
            marks a state no shock hits directly.
        """
        ...

    def observation(
        self, theta: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        r"""The measurement equation of the observables.

        .. math::

           z_t = D \begin{pmatrix} x_t \\ y_t \end{pmatrix} + d + e_t,
           \qquad e_t \sim \mathcal{N}(0, R) ,

        with the states and controls in levels, not in deviations from the
        steady state.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            ``(design, intercept, obs_cov)``: the ``(p, n_states +
            n_controls)`` design :math:`D` over the stacked states and
            controls, the ``(p,)`` intercept :math:`d`, and the ``(p, p)``
            covariance :math:`R` of the measurement error.
        """
        ...

    def log_prior(self, theta: npt.NDArray[np.float64]) -> float:
        """Log prior density of the structural parameters.

        Evaluated in the constrained space; ``-inf`` outside the support.

        Args:
            theta: Structural parameters in the constrained space.

        Returns:
            The log density, which need not be normalized. The engine adds
            the log-Jacobian of its own reparameterization.
        """
        ...
