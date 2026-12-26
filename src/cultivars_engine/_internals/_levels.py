# filepath: /src/cultivars_engine/_internals/_levels.py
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
r"""One unit of a global system, written as a conditional model in levels.

One record, :class:`_ConditionalLevels`, the form in which a unit
model is handed to the solve that links units into a global system:

.. math::

   x_t = \sum_{\ell=1}^{p} \Phi_\ell\, x_{t-\ell} + \Lambda_0\, f_t
   + \sum_{\ell=1}^{p} \Lambda_\ell\, f_{t-\ell} + D^\top d_t + u_t ,

with :math:`x_t` the unit's own :math:`k` variables, :math:`f_t` its
:math:`m` foreign aggregates and :math:`d_t` the deterministic terms.
A VARX estimated in levels and a conditional error-correction model
estimated in differences both convert to it, so the linkage reads one
shape whatever estimated the unit.

Two commitments shape the module. First, the record is the
implication of an estimate and not the estimate: it keeps what the
unit says about the response of its variables to their own past and
to the foreign block, and drops the parameters, the standard errors
and the cointegrating structure that produced it. Second, the two
lag blocks are padded to one depth, so the solve stacks own and
foreign lags row by row without asking each unit for its orders.

Example:
    A unit with two variables, one foreign aggregate and one lag:

    >>> import numpy as np
    >>> from cultivars_engine._internals._levels import _ConditionalLevels
    >>> unit = _ConditionalLevels(
    ...     phi=np.array([[[0.5, 0.0], [0.1, 0.4]]]),
    ...     impact=np.array([[0.3], [0.2]]),
    ...     exog_lags=np.zeros((1, 2, 1)),
    ...     deterministic=np.zeros((1, 2)),
    ...     names=("y", "pi"),
    ...     exog_names=("y_star",),
    ... )
    >>> unit.order, unit.k_endog, unit.k_exog
    (1, 2, 1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "_ConditionalLevels",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _ConditionalLevels:
    r"""One unit's equations written in levels, ready to be linked.

    The common currency of a global system. Units may be estimated as a
    VARX in levels or as a conditional error-correction model in
    differences, and those are different objects with different
    parameters -- but both imply the same thing about how the unit's
    variables respond to their own past and to the foreign aggregates,
    and that implication is what the linkage consumes. Converting each
    unit to this record once means the global solve never learns which
    estimator produced which unit.

    Read as an equation, with :math:`x_t` the unit's :math:`k` variables,
    :math:`f_t` its :math:`m` foreign aggregates and :math:`d_t` the
    deterministic terms,

    .. math::

       x_t = \sum_{\ell=1}^{p} \Phi_\ell\, x_{t-\ell} + \Lambda_0\, f_t
       + \sum_{\ell=1}^{p} \Lambda_\ell\, f_{t-\ell} + D^\top d_t + u_t ,

    where :math:`\Phi_\ell` is ``phi[l - 1]``, :math:`\Lambda_0` is
    ``impact``, :math:`\Lambda_\ell` is ``exog_lags[l - 1]`` and
    :math:`D` is ``deterministic``.

    Attributes:
        phi: ``(p, k, k)`` coefficients on the unit's own lagged levels.
        impact: ``(k, m)`` contemporaneous response to the foreign levels.
        exog_lags: ``(p, k, m)`` coefficients on lagged foreign levels,
            padded to the same depth as ``phi`` so the two stack row by
            row.
        deterministic: ``(d, k)`` deterministic coefficients.
        names: The unit's own variable labels.
        exog_names: The unit's foreign-aggregate labels.

    Note:
        The record is frozen and keyword-only and validates nothing: the
        three counts are read from the shapes of ``phi`` and ``impact``,
        and an array of another shape is found out by the solve. The
        public name is
        :class:`~cultivars.multivariate.reduced_form.vector_autoregression.ConditionalLevels`.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._solve_global` --
          which links a sequence of these into one closed system.
        * :meth:`~cultivars.multivariate.reduced_form.vector_autoregression.VARXResult.to_varx`
          and
          :meth:`~cultivars.multivariate.reduced_form.error_correction.VECMXResult.to_varx`
          -- which return one.

    Example:
        >>> import numpy as np
        >>> unit = _ConditionalLevels(
        ...     phi=np.zeros((2, 3, 3)),
        ...     impact=np.zeros((3, 1)),
        ...     exog_lags=np.zeros((2, 3, 1)),
        ...     deterministic=np.zeros((1, 3)),
        ...     names=("y", "pi", "r"),
        ...     exog_names=("y_star",),
        ... )
        >>> unit.order, unit.k_endog, unit.k_exog
        (2, 3, 1)
        >>> unit.phi.shape[0] == unit.exog_lags.shape[0]
        True
    """

    phi: npt.NDArray[np.float64]
    """Coefficients on the unit's own lagged levels, ``(p, k, k)``.

    Lag on the leading axis; entry ``[l, i, j]`` is the response of
    variable ``i`` to variable ``j`` lagged ``l + 1`` periods.
    """
    impact: npt.NDArray[np.float64]
    """Contemporaneous response to the foreign levels, ``(k, m)``."""
    exog_lags: npt.NDArray[np.float64]
    """Coefficients on the lagged foreign levels, ``(p, k, m)``.

    Padded with zeros to the depth of ``phi``, so the two stack lag by lag.
    """
    deterministic: npt.NDArray[np.float64]
    """Deterministic coefficients, ``(d, k)``, one row per deterministic term."""
    names: tuple[str, ...]
    """Labels of the unit's own variables, length :math:`k`."""
    exog_names: tuple[str, ...]
    """Labels of the unit's foreign aggregates, length :math:`m`."""

    @property
    def order(self) -> int:
        """Lags of the unit's own levels.

        Returns:
            The leading dimension :math:`p` of ``phi``.
        """
        return int(self.phi.shape[0])

    @property
    def k_endog(self) -> int:
        """Variables the unit models.

        Returns:
            The dimension :math:`k` of the unit, read from ``phi``.
        """
        return int(self.phi.shape[1])

    @property
    def k_exog(self) -> int:
        """Foreign aggregates the unit reads.

        Returns:
            The number :math:`m` of foreign aggregates, read from ``impact``.
        """
        return int(self.impact.shape[1])
