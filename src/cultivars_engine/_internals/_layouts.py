# filepath: /src/cultivars_engine/_internals/_layouts.py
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
r"""Column layout of the M-step regression of a switching autoregression.

One record, :class:`_ParameterLayout`. The M-step of a
Markov-switching autoregression is a weighted least-squares
regression on a design matrix whose intercept block and
autoregressive block may each be shared across regimes or repeated
once per regime. With :math:`K` regimes and order :math:`p` the
design has

.. math::

   n_c + n_\phi \ \text{columns}, \qquad
   n_c = \begin{cases} K & \text{switching mean} \\ 1 & \text{shared}
   \end{cases}, \qquad
   n_\phi = \begin{cases} K p & \text{switching coefficients} \\ p &
   \text{shared} \end{cases} ,

and the layout says where each block sits, so the code that builds
the design and the code that reads the coefficients back cannot
disagree.

Two commitments shape the module. First, the offsets are computed in
one place: neither the builder of the design nor the reader of the
solution does index arithmetic of its own. Second, a shared block and
a switching block are read through the same two methods, so the
M-step is written once for the four combinations of what switches.

Example:
    The four layouts of two regimes and three lags:

    >>> from cultivars_engine._internals._layouts import _ParameterLayout
    >>> [
    ...     _ParameterLayout(2, 3, mean, ar).width
    ...     for mean in (False, True)
    ...     for ar in (False, True)
    ... ]
    [4, 7, 5, 8]
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "_ParameterLayout",
]


@dataclass(frozen=True, slots=True)
class _ParameterLayout:
    r"""Column bookkeeping for the responsibility-weighted regression.

    Switching and non-switching blocks share one design matrix; this
    object is the single source of truth for which column belongs to
    which regime, so the M-step never has to recompute offsets inline.

    The intercept block comes first and the autoregressive block second.
    A switching block is regime-major: all of regime zero's columns, then
    all of regime one's. Regime :math:`j` therefore reads its intercept
    from column :math:`j` or column 0, and its :math:`p` autoregressive
    coefficients from the columns

    .. math::

       n_c + j p, \ \dots, \ n_c + (j + 1) p - 1
       \qquad \text{or} \qquad n_c, \ \dots, \ n_c + p - 1 ,

    according to whether the block switches.

    Attributes:
        n_regimes: Number of regimes :math:`K`.
        order: Autoregressive order :math:`p`.
        switching_mean: Whether each regime has its own intercept.
        switching_ar: Whether each regime has its own coefficients.

    Note:
        Nothing is validated. A ``regime`` outside ``0 .. n_regimes - 1``
        passed to :meth:`intercept_col` or :meth:`ar_slice` returns an
        index beyond the design. The innovation variances are not in the
        regression and have no columns.

    See Also:
        * :meth:`~cultivars_engine._internals._models._MarkovSwitchingModel._parameter_layout`
          -- which builds the layout of a model.
        * :class:`~cultivars_engine._internals._states._ExpectationMaximizationState`
          -- where the coefficients read back through the layout are
          stored.

    Example:
        Switching intercepts over a shared AR(3) block:

        >>> layout = _ParameterLayout(
        ...     n_regimes=2, order=3, switching_mean=True, switching_ar=False
        ... )
        >>> layout.n_intercept, layout.n_ar, layout.width
        (2, 3, 5)
        >>> layout.intercept_col(1), layout.ar_slice(1)
        (1, slice(2, 5, None))

        When both blocks switch, the slices of the regimes tile the
        design after the intercepts:

        >>> layout = _ParameterLayout(2, 3, True, True)
        >>> layout.ar_slice(0), layout.ar_slice(1), layout.width
        (slice(2, 5, None), slice(5, 8, None), 8)
    """

    n_regimes: int
    """Number of regimes :math:`K`."""
    order: int
    """Autoregressive order :math:`p`."""
    switching_mean: bool
    """Whether each regime has its own intercept column.

    Otherwise one column is shared by all regimes.
    """
    switching_ar: bool
    """Whether each regime has its own block of ``order`` AR columns.

    Otherwise one block is shared by all regimes.
    """

    @property
    def n_intercept(self) -> int:
        """Number of intercept columns.

        Returns:
            ``n_regimes`` when the mean switches, otherwise ``1``.
        """
        return self.n_regimes if self.switching_mean else 1

    @property
    def n_ar(self) -> int:
        """Number of autoregressive columns.

        Returns:
            ``n_regimes * order`` when the AR block switches, otherwise
            ``order``.
        """
        return self.n_regimes * self.order if self.switching_ar else self.order

    @property
    def width(self) -> int:
        """Total design width.

        Returns:
            ``n_intercept + n_ar``.
        """
        return self.n_intercept + self.n_ar

    def intercept_col(self, regime: int) -> int:
        """Index of the intercept column serving ``regime``.

        Args:
            regime: Regime index, counted from zero.

        Returns:
            ``regime`` when the mean switches, otherwise ``0``.

        Example:
            >>> _ParameterLayout(3, 1, True, False).intercept_col(2)
            2
            >>> _ParameterLayout(3, 1, False, False).intercept_col(2)
            0
        """
        return regime if self.switching_mean else 0

    def ar_slice(self, regime: int) -> slice:
        """Column slice of the AR block serving ``regime``.

        Args:
            regime: Regime index, counted from zero.

        Returns:
            A slice of ``order`` columns: the regime's own block when the AR
            coefficients switch, otherwise the shared block.

        Example:
            >>> _ParameterLayout(3, 2, False, True).ar_slice(2)
            slice(5, 7, None)
            >>> _ParameterLayout(3, 2, False, False).ar_slice(2)
            slice(1, 3, None)
        """
        base = self.n_intercept
        if self.switching_ar:
            return slice(base + regime * self.order, base + (regime + 1) * self.order)
        return slice(base, base + self.order)
