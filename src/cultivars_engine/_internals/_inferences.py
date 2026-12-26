# filepath: /src/cultivars_engine/_internals/_inferences.py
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
r"""The inference protocol: what a result asks of its coefficient moments.

One protocol, :class:`_CoefficientInference`. A multivariate result
reports standard errors, intervals and Wald tests without knowing
whether the numbers behind them come from a sampling distribution or
from a posterior. It holds an object that satisfies this protocol and
asks. For an estimate :math:`\hat B` of shape ``(width, k)`` with
covariance :math:`V` over :math:`\operatorname{vec}(\hat B)`, the
questions are

.. math::

   s_{ji} = \sqrt{V_{(ji),(ji)}}, \qquad
   z_{ji} = \frac{\hat B_{ji}}{s_{ji}}, \qquad
   \hat B_{ji} \pm \Phi^{-1}(1 - \alpha / 2)\, s_{ji},

.. math::

   W = (R \operatorname{vec} \hat B)^\top (R V R^\top)^{-1}
   (R \operatorname{vec} \hat B) \sim \chi^2_q ,

for a restriction matrix :math:`R` with :math:`q` rows.

Two commitments shape the module. First, the interface is named and
the union is not: the mixin that builds the coefficient table reads
these members and never tests which implementation it holds. Second,
the one fact a reader of a table must not be misled about, whether
the moments are posterior ones, is a member of the protocol itself
(``_IS_POSTERIOR``), so the headings can be chosen without a type
check.

Layout. The two implementations are in
:mod:`~cultivars_engine._internals._covariances`:
:class:`~cultivars_engine._internals._covariances._CoefficientCovariance`
holds the Kronecker factors of the least-squares covariance, and
:class:`~cultivars_engine._internals._covariances._PosteriorCovariance`
holds one block per equation. The consumer is
:class:`~cultivars_engine._internals._mixins._VectorInferenceMixin`.

Example:
    Both implementations satisfy the protocol and differ in the one
    flag:

    >>> import numpy as np
    >>> from cultivars_engine._internals._covariances import (
    ...     _CoefficientCovariance,
    ...     _PosteriorCovariance,
    ... )
    >>> from cultivars_engine._internals._inferences import _CoefficientInference
    >>> coefficients = np.array([[1.0, 2.0], [0.5, -0.5]])
    >>> sampling = _CoefficientCovariance(
    ...     coefficients=coefficients, sigma_u=np.eye(2), xtx_inv=0.25 * np.eye(2)
    ... )
    >>> shrunk = _PosteriorCovariance(
    ...     coefficients=coefficients,
    ...     blocks=np.stack([0.25 * np.eye(2)] * 2),
    ...     effective_parameters=3.2,
    ... )
    >>> [isinstance(moments, _CoefficientInference) for moments in (sampling, shrunk)]
    [True, True]
    >>> [moments._IS_POSTERIOR for moments in (sampling, shrunk)]
    [False, True]
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ._tests import _WaldTest

__all__ = [
    "_CoefficientInference",
]


@runtime_checkable
class _CoefficientInference(Protocol):
    r"""What every result needs from whatever produced its coefficients.

    Two objects satisfy this and they answer the same questions from
    different theories:
    :class:`~cultivars_engine._internals._covariances._CoefficientCovariance`
    from a sampling distribution,
    :class:`~cultivars_engine._internals._covariances._PosteriorCovariance`
    from a posterior. Naming the interface rather than the union is what
    keeps the mixin from having to know which it has -- and
    ``_IS_POSTERIOR`` is here precisely so the one place that *must*
    know, the coefficient table's headings, can ask.

    Every array member is shaped like ``coefficients``, ``(width, k)``
    with design columns down the rows and equations across the columns.
    The covariance behind them is over :math:`\operatorname{vec}(\hat B)`
    stacked equation by equation, so equation :math:`i` occupies
    positions ``i * width`` to ``(i + 1) * width - 1``.

    Note:
        The protocol is ``runtime_checkable``, so ``isinstance`` asks
        whether an object has the ten member names and nothing about
        their types or signatures. No code in the package makes that
        check: results annotate a field with the protocol and read it.
        The implementations declare ``_IS_POSTERIOR`` as a class
        variable, which satisfies the property written here.

    See Also:
        * :class:`~cultivars.multivariate.reduced_form.vector_autoregression.CoefficientInference`
          -- the public name of this class.
        * :attr:`~cultivars_engine._internals._mixins._VectorInferenceMixin.coefficient_covariance`
          -- the property of a result that returns one.
        * :attr:`~cultivars_engine._internals._fits._VectorAutoRegressionFit.posterior`
          -- holds an instance when the fit was shrunk.
        * :class:`~cultivars_engine._internals._tests._WaldTest` -- what
          the two test methods return.

    Example:
        A least-squares covariance read through the protocol's members:

        >>> import numpy as np
        >>> from cultivars_engine._internals._covariances import _CoefficientCovariance
        >>> moments = _CoefficientCovariance(
        ...     coefficients=np.array([[1.0, 2.0], [0.5, -0.5]]),
        ...     sigma_u=np.eye(2),
        ...     xtx_inv=0.25 * np.eye(2),
        ... )
        >>> isinstance(moments, _CoefficientInference)
        True
        >>> moments.tstat.tolist()
        [[2.0, 4.0], [1.0, -1.0]]
        >>> lower, upper = moments.conf_int(alpha=0.05)
        >>> (upper - lower).round(4).tolist()
        [[1.96, 1.96], [1.96, 1.96]]
        >>> moments.to_matrix().shape, moments.effective_parameters
        ((4, 4), 4.0)

        An object without the members is not one:

        >>> isinstance(np.eye(2), _CoefficientInference)
        False
    """

    @property
    def coefficients(self) -> npt.NDArray[np.float64]:
        """The estimate these moments describe, in design-column order.

        Returns:
            The ``(width, k)`` matrix: one row per design column, one column
            per equation. A least-squares estimate, or a posterior mean.
        """
        ...

    @property
    def _IS_POSTERIOR(self) -> bool:
        """Whether these are posterior moments rather than sampling moments.

        The coefficient table reads this to choose its headings: a posterior
        standard deviation and a plain ratio in place of a standard error
        and a ``z``, a credible interval in place of a confidence interval,
        and no p-value column.

        Returns:
            ``True`` for moments of a posterior, ``False`` for moments of a
            sampling distribution.
        """
        ...

    @property
    def stderr(self) -> npt.NDArray[np.float64]:
        """Standard deviations, shaped like the coefficients.

        Returns:
            The square roots of the diagonal of the covariance, ``(width, k)``:
            standard errors for a sampling covariance, posterior standard
            deviations for a posterior one.
        """
        ...

    @property
    def tstat(self) -> npt.NDArray[np.float64]:
        """Coefficients over their standard deviations.

        Returns:
            The elementwise ratio, ``(width, k)``. Referred to the normal
            under a sampling covariance; under a posterior it is a
            signal-to-noise ratio and not a test statistic.
        """
        ...

    @property
    def pvalue(self) -> npt.NDArray[np.float64]:
        r"""Two-sided normal tail areas.

        .. math::

           p_{ji} = 2 \bigl( 1 - \Phi(\lvert z_{ji} \rvert) \bigr) .

        Returns:
            The tail areas of ``tstat``, ``(width, k)``. A summary omits
            them for posterior moments, where they are not p-values.
        """
        ...

    def conf_int(self, *, alpha: float = 0.05) -> tuple[npt.NDArray[np.float64], ...]:
        r"""Symmetric bounds at the given level.

        .. math::

           \hat B_{ji} \pm \Phi^{-1}(1 - \alpha / 2)\, s_{ji} .

        Args:
            alpha: Two-sided level; ``0.05`` gives 95 percent bounds.

        Returns:
            The lower and upper bound arrays, each shaped like
            ``coefficients``: a confidence interval for sampling moments, a
            credible interval for posterior ones.

        Raises:
            SpecificationError: If ``alpha`` is not strictly inside
                ``(0, 1)``, in both shipped implementations.
        """
        ...

    def to_matrix(self) -> npt.NDArray[np.float64]:
        """The full covariance over ``vec(B)``.

        Returns:
            A ``(k * width, k * width)`` matrix in equation-major order.
            For a sampling covariance it is the Kronecker product of the
            residual covariance and the inverse cross-product of the design;
            for a posterior it is block diagonal, one block per equation.
        """
        ...

    def wald(self, cells: Sequence[tuple[int, int]], *, null: str) -> _WaldTest:
        """Test that a set of coefficients is jointly zero.

        Args:
            cells: ``(equation, regressor)`` index pairs. The pair
                ``(i, j)`` names ``coefficients[j, i]``.
            null: Plain-language statement of the hypothesis, carried onto
                the result.

        Returns:
            The test, chi-squared with one degree of freedom per cell.

        Raises:
            SpecificationError: If no cell is given.
            DimensionError: If an index is out of range.
        """
        ...

    def wald_restriction(self, restriction: npt.NDArray[np.float64], *, null: str) -> _WaldTest:
        r"""Test a general set of linear restrictions.

        .. math::

           W = (R \operatorname{vec} \hat B)^\top (R V R^\top)^{-1}
           (R \operatorname{vec} \hat B) .

        Args:
            restriction: A ``(q, k * width)`` matrix :math:`R` over
                ``vec(B)`` in equation-major order.
            null: Plain-language statement of the hypothesis.

        Returns:
            The test, chi-squared with ``q`` degrees of freedom.

        Raises:
            DimensionError: If the matrix has the wrong width or no rows.
            NumericalError: If the rows are linearly dependent.
        """
        ...

    @property
    def effective_parameters(self) -> float:
        """Parameters the coefficient estimate actually spends.

        Nominal for an unrestricted fit and strictly smaller under shrinkage,
        which is what makes it worth asking for uniformly: an information
        criterion that charges the nominal width penalizes a shrunk model for
        freedom it never used, and a caller comparing a shrunk fit against an
        unshrunk one has no way to notice unless both answer the same
        question.

        Returns:
            ``k * width`` for least squares; under a prior, the trace of the
            smoother matrix summed over equations.
        """
        ...
