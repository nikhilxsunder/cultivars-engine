# filepath: /src/cultivars_engine/_internals/_covariances.py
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
r"""Coefficient covariances: the uncertainty behind a coefficient matrix.

Two records answer the same questions about a ``(width, k)``
coefficient matrix from different theories.
:class:`_CoefficientCovariance` is the sampling covariance of
unrestricted least squares, held as its two Kronecker factors.
:class:`_PosteriorCovariance` is the posterior covariance of an
equation-by-equation fit under a prior, held as one block per
equation.

In symbols, for the multivariate regression :math:`Y = Z B + U` whose
rows have covariance :math:`\Sigma_u`, the sampling record holds the
two factors of

.. math::

   \operatorname{Var}\bigl[ \operatorname{vec}(\hat{B}) \bigr]
   = \Sigma_u \otimes (Z^\top Z)^{-1},

and the posterior record holds the :math:`k` diagonal blocks of a
covariance that no longer factors. A Wald test of :math:`q` linear
restrictions :math:`R \operatorname{vec}(B) = 0` is

.. math::

   W = (R \hat{b})^\top
   \bigl[ R\, \widehat{\operatorname{Var}}(\hat{b})\, R^\top \bigr]^{-1}
   (R \hat{b}) \;\overset{a}{\sim}\; \chi^2_q,
   \qquad \hat{b} = \operatorname{vec}(\hat{B}),

which is the quadratic form both records evaluate, each with its own
covariance.

Two commitments shape the module. First, neither record multiplies
its covariance out unless asked: a standard error needs one diagonal
entry of each factor, and a joint test needs only the block its
restriction touches, while the full matrix is ``k * width`` square.
Second, the two records share every convention, so a result can hold
either: ``coefficients`` is indexed design column by equation; a Wald
cell is an ``(equation, regressor)`` pair; ``vec(B)`` is
equation-major, so equation :math:`i` occupies positions
``i * width`` through ``(i + 1) * width - 1``; and all tail areas
are normal or chi-squared, never :math:`t` or :math:`F`.

Layout. Both records satisfy the protocol in
:mod:`~cultivars_engine._internals._inferences`, which is all a
result ever sees. The sampling record is built by
:attr:`._VectorInferenceMixin.coefficient_covariance` from a result's
own residual covariance and design; the posterior record is built by
:func:`~cultivars_engine._internals._solvers._posterior_coefficients`
at estimation and carried on the fit.

Example:
    When each posterior block is the least-squares one, the two
    records agree on everything inside an equation, and differ on a
    test that spans two equations, where the posterior record sees
    no covariance:

    >>> import numpy as np
    >>> from cultivars_engine._internals._covariances import (
    ...     _CoefficientCovariance,
    ...     _PosteriorCovariance,
    ... )
    >>> coefficients = np.array([[1.0, 2.0], [0.5, -0.5]])
    >>> sigma_u = np.array([[1.0, 0.6], [0.6, 2.0]])
    >>> xtx_inv = np.array([[0.2, 0.05], [0.05, 0.1]])
    >>> sampling = _CoefficientCovariance(
    ...     coefficients=coefficients, sigma_u=sigma_u, xtx_inv=xtx_inv
    ... )
    >>> shrunk = _PosteriorCovariance(
    ...     coefficients=coefficients,
    ...     blocks=np.stack([sigma_u[i, i] * xtx_inv for i in range(2)]),
    ...     effective_parameters=4.0,
    ... )
    >>> bool(np.allclose(sampling.stderr, shrunk.stderr))
    True
    >>> within = [(0, 0), (0, 1)]
    >>> a, b = (m.wald(within, null="equation 0 is empty") for m in (sampling, shrunk))
    >>> bool(np.isclose(a.statistic, b.statistic))
    True
    >>> across = [(0, 0), (1, 0)]
    >>> a, b = (m.wald(across, null="no intercepts") for m in (sampling, shrunk))
    >>> bool(np.isclose(a.statistic, b.statistic))
    False
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2, norm

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._tests import _WaldTest

__all__ = [
    "_CoefficientCovariance",
    "_PosteriorCovariance",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _CoefficientCovariance:
    r"""Asymptotic covariance of a multivariate least-squares coefficient matrix.

    For :math:`Y = Z B + U` with :math:`B` of shape ``(width, k)``, the
    estimator's asymptotic covariance is
    :math:`\Sigma_u \otimes (Z^\top Z)^{-1}` over ``vec(B)`` stacked
    equation by equation. This holds the two Kronecker factors rather
    than their product. The product is ``(k * width)`` square, which for
    a fixed-effects panel with two hundred units is a third of a million
    floats to answer a question about four slopes, and every quantity
    anyone actually asks for -- a standard error, a Wald block over one
    equation's lags -- reads a handful of entries that both factors
    already carry.

    Attributes:
        coefficients: The ``(width, k)`` estimate, in design-column order.
        sigma_u: The ``(k, k)`` residual covariance, degrees-of-freedom
            corrected.
        xtx_inv: The ``(width, width)`` inverse cross-product of the
            design.

    Note:
        The record is frozen and keyword-only and validates nothing: the
        three arrays are not checked against one another, and a zero
        standard error gives an infinite ratio and a p-value of zero.

    See Also:
        * :class:`~cultivars_engine._internals._inferences._CoefficientInference`
          -- the protocol this satisfies.
        * :class:`_PosteriorCovariance` -- the counterpart under a prior.
        * :attr:`._VectorInferenceMixin.coefficient_covariance` -- builds
          one for a result that was not shrunk.
        * :class:`~cultivars_engine._internals._moments._VectorMoments` --
          whose ``sigma_u`` is the first factor.

    Example:
        >>> import numpy as np
        >>> cov = _CoefficientCovariance(
        ...     coefficients=np.array([[1.0, 2.0], [0.5, -0.5]]),
        ...     sigma_u=np.eye(2),
        ...     xtx_inv=0.1 * np.eye(2),
        ... )
        >>> cov.stderr.shape, cov.to_matrix().shape
        ((2, 2), (4, 4))
        >>> test = cov.wald([(0, 1)], null="first equation, second regressor is zero")
        >>> round(test.statistic, 3), test.df
        (2.5, 1)

        The standard errors are the square roots of the diagonal of the
        full matrix, and a test of one coefficient is its squared ratio:

        >>> diagonal = np.sqrt(np.diag(cov.to_matrix()))
        >>> bool(np.allclose(cov.stderr.flatten(order="F"), diagonal))
        True
        >>> bool(np.isclose(test.statistic, cov.tstat[1, 0] ** 2))
        True
    """

    coefficients: npt.NDArray[np.float64]
    """The estimate, ``(width, k)``.

    Design columns down the rows, equations across the columns.
    """
    sigma_u: npt.NDArray[np.float64]
    """Residual covariance, ``(k, k)``, degrees-of-freedom corrected.

    The first Kronecker factor.
    """
    xtx_inv: npt.NDArray[np.float64]
    """Inverse cross-product of the design, ``(width, width)``.

    The second Kronecker factor, shared by every equation.
    """
    _IS_POSTERIOR: ClassVar[bool] = False
    """``False``, since these are sampling moments.

    Summaries head the columns accordingly.
    """

    @property
    def k_endog(self) -> int:
        """Number of equations.

        Returns:
            The dimension :math:`k`, read from ``sigma_u``.
        """
        return int(self.sigma_u.shape[0])

    @property
    def width(self) -> int:
        """Regressors per equation.

        Returns:
            The design width, read from ``xtx_inv``.
        """
        return int(self.xtx_inv.shape[0])

    @property
    def stderr(self) -> npt.NDArray[np.float64]:
        """Standard errors, shaped and ordered like the coefficients.

        The diagonal of the Kronecker product factorizes, so this is an outer
        product of two diagonals rather than a square root of a large matrix.
        """
        return np.sqrt(np.outer(np.diag(self.xtx_inv), np.diag(self.sigma_u)))

    @property
    def tstat(self) -> npt.NDArray[np.float64]:
        """Coefficients divided by their standard errors.

        Referred to the normal rather than a :math:`t`: the asymptotics for a
        vector autoregression are normal, the residual covariance is estimated
        jointly across equations rather than one at a time, and there is no
        exact small-sample distribution here for a :math:`t` to be an
        approximation of.
        """
        return self.coefficients / self.stderr

    @property
    def pvalue(self) -> npt.NDArray[np.float64]:
        """Two-sided normal p-values for the hypothesis that a coefficient is zero.

        Returns:
            An array shaped like :attr:`coefficients`.
        """
        return 2.0 * np.asarray(norm.sf(np.abs(self.tstat)), dtype=np.float64)

    def conf_int(self, *, alpha: float = 0.05) -> tuple[npt.NDArray[np.float64], ...]:
        """Symmetric normal confidence bounds.

        Args:
            alpha: Two-sided level; ``0.05`` gives a 95 percent interval.

        Returns:
            The lower and upper bound arrays, each shaped like
            :attr:`coefficients`.

        Raises:
            SpecificationError: If ``alpha`` is not strictly inside ``(0, 1)``.
        """
        if not 0.0 < alpha < 1.0:
            raise SpecificationError(f"alpha must lie strictly in (0, 1); got {alpha}.")
        half = float(norm.ppf(1.0 - alpha / 2.0)) * self.stderr
        return self.coefficients - half, self.coefficients + half

    def to_matrix(self) -> npt.NDArray[np.float64]:
        """Materialize the full ``(k * width)`` square covariance of ``vec(B)``.

        Provided for the caller who genuinely needs the whole thing -- a
        restriction spanning several equations, a delta-method transform. Every
        method above avoids it deliberately.

        Returns:
            ``kron(sigma_u, xtx_inv)``, in equation-major order.
        """
        return np.asarray(np.kron(self.sigma_u, self.xtx_inv), dtype=np.float64)

    def wald(self, cells: Sequence[tuple[int, int]], *, null: str) -> _WaldTest:
        """Test that a set of coefficients is jointly zero.

        The covariance of the named coefficients is assembled entry by
        entry from the two factors, ``sigma_u[i, j] * xtx_inv[r, s]`` for
        cells ``(i, r)`` and ``(j, s)``, so the full matrix is never formed.

        Args:
            cells: ``(equation, regressor)`` index pairs naming the restricted
                coefficients. Both indices address :attr:`coefficients`, so a
                caller reasons in the same coordinates it reads results in and
                never has to reproduce the column-major flattening.
            null: Plain-language statement of the hypothesis, carried onto the
                result so the test says what it tested.

        Returns:
            A :class:`~cultivars_engine._internals._tests._WaldTest` with
            degrees of freedom equal to the number of restrictions.

        Raises:
            SpecificationError: If no cells are given.
            DimensionError: If any index is out of range.

        Note:
            A singular restricted covariance, for instance when a cell is
            repeated, escapes as a raw ``numpy.linalg.LinAlgError``. Unlike
            :meth:`wald_restriction`, this method does not convert it.

        Example:
            The test agrees with the general form on the same restriction:

            >>> import numpy as np
            >>> cov = _CoefficientCovariance(
            ...     coefficients=np.array([[1.0, 2.0], [0.5, -0.5]]),
            ...     sigma_u=np.array([[1.0, 0.6], [0.6, 2.0]]),
            ...     xtx_inv=np.array([[0.2, 0.05], [0.05, 0.1]]),
            ... )
            >>> cells = cov.wald([(1, 0), (1, 1)], null="equation 1 is empty")
            >>> restriction = np.zeros((2, 4))
            >>> restriction[0, 2] = restriction[1, 3] = 1.0
            >>> general = cov.wald_restriction(restriction, null="equation 1 is empty")
            >>> bool(np.isclose(cells.statistic, general.statistic)), cells.df
            (True, 2)
            >>> cov.wald([], null="nothing")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            cultivars_engine.exceptions.SpecificationError: a Wald test needs at least one ...
        """
        if not cells:
            raise SpecificationError("a Wald test needs at least one restriction.")
        for equation, regressor in cells:
            if not 0 <= equation < self.k_endog:
                raise DimensionError(f"equation index {equation} is outside 0..{self.k_endog - 1}.")
            if not 0 <= regressor < self.width:
                raise DimensionError(f"regressor index {regressor} is outside 0..{self.width - 1}.")
        estimate = np.array([self.coefficients[r, i] for i, r in cells], dtype=np.float64)
        block = np.array(
            [[self.sigma_u[i, j] * self.xtx_inv[r, s] for j, s in cells] for i, r in cells],
            dtype=np.float64,
        )
        statistic = float(estimate @ np.linalg.solve(block, estimate))
        df = len(cells)
        return _WaldTest(
            statistic=statistic, df=df, pvalue=float(chi2.sf(statistic, df)), null=null
        )

    def wald_restriction(self, restriction: npt.NDArray[np.float64], *, null: str) -> _WaldTest:
        r"""Test a general set of linear restrictions on ``vec(B)``.

        The companion to :meth:`wald`, which handles the common case where
        each restriction sets one coefficient to zero. This one takes an
        arbitrary matrix, which is what a restriction spanning several
        coefficients needs -- a long-run non-causality condition that
        weights the adjustment loadings by a cointegrating vector, an
        identifying restriction on a cointegrating space, a linear
        combination anyone wants a p-value for.

        .. math::

           W = (R \hat b)^\top \bigl[ R\, (\Sigma_u \otimes (Z^\top Z)^{-1})\,
           R^\top \bigr]^{-1} (R \hat b) .

        Args:
            restriction: A ``(q, k * width)`` matrix over ``vec(B)`` in
                equation-major order, so equation :math:`i` occupies columns
                ``i * width`` through ``(i + 1) * width - 1``. It must be an
                array; a nested list is not coerced.
            null: Plain-language statement of the hypothesis.

        Returns:
            A :class:`~cultivars_engine._internals._tests._WaldTest` with
            ``q`` degrees of freedom.

        Raises:
            DimensionError: If the matrix has the wrong width or no rows.
            NumericalError: If the restricted covariance is exactly singular,
                which means the rows are linearly dependent and the
                restriction counts something twice.

        Warning:
            Linear dependence is detected only when the linear solve meets
            an exactly zero pivot. Rows that are dependent in exact
            arithmetic can pass after rounding, and the test is then
            returned with a degree of freedom for each row. Whether a given
            matrix passes depends on the rounding, so no example pins it.

        Example:
            One restriction on the second coefficient of the second
            equation is the squared ratio of that coefficient:

            >>> import numpy as np
            >>> rng = np.random.default_rng(0)
            >>> design = np.column_stack([np.ones(120), rng.standard_normal((120, 2))])
            >>> target = rng.standard_normal((120, 2))
            >>> estimate = np.linalg.lstsq(design, target, rcond=None)[0]
            >>> resid = target - design @ estimate
            >>> cov = _CoefficientCovariance(
            ...     coefficients=estimate,
            ...     sigma_u=resid.T @ resid / 117,
            ...     xtx_inv=np.linalg.inv(design.T @ design),
            ... )
            >>> row = np.zeros((1, 6))
            >>> row[0, 4] = 1.0
            >>> once = cov.wald_restriction(row, null="one slope is zero")
            >>> bool(np.isclose(once.statistic, cov.tstat[1, 1] ** 2)), once.df
            (True, 1)
        """
        size = self.k_endog * self.width
        if restriction.ndim != 2 or restriction.shape[1] != size:
            raise DimensionError(f"restriction must be (q, {size}); got shape {restriction.shape}.")
        if not restriction.shape[0]:
            raise DimensionError("a Wald test needs at least one restriction.")
        estimate = restriction @ self.coefficients.flatten(order="F")
        block = restriction @ self.to_matrix() @ restriction.T
        try:
            solved = np.linalg.solve(block, estimate)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "the restricted covariance is singular; the restriction rows are linearly "
                "dependent, so at least one of them is implied by the others."
            ) from error
        statistic = float(estimate @ solved)
        df = int(restriction.shape[0])
        return _WaldTest(
            statistic=statistic, df=df, pvalue=float(chi2.sf(statistic, df)), null=null
        )

    @property
    def effective_parameters(self) -> float:
        """Every coefficient, since nothing was shrunk.

        Unrestricted least squares spends one parameter per design column per
        equation. The property exists so that a caller can ask the same
        question of a shrunk fit and an unshrunk one without first asking which
        it has.

        Returns:
            ``k * width`` as a float.
        """
        return float(self.k_endog * self.width)


@dataclass(frozen=True, kw_only=True, slots=True)
class _PosteriorCovariance:
    r"""Per-equation posterior covariance of a coefficient matrix under a prior.

    The shrunk counterpart of :class:`_CoefficientCovariance`, and it
    holds a stack of blocks rather than two Kronecker factors because
    under a prior there are no such factors. Litterman's cross-equation
    weight makes the prior variance differ from equation to equation, so
    ``X'X`` enters each equation with a different penalty and the joint
    covariance stops being :math:`\Sigma_u \otimes (X^\top X)^{-1}`.
    With :math:`V_i` the block of equation :math:`i`, the covariance
    over ``vec(B)`` is

    .. math::

       \operatorname{Var}\bigl[ \operatorname{vec}(B) \mid Y \bigr]
       = \operatorname{diag}(V_1, \ldots, V_k) .

    A consequence worth stating rather than discovering: with the
    innovation covariance treated as fixed and diagonal -- which is what
    running equation by equation assumes -- the equations are *a
    posteriori independent*, so the joint covariance is block diagonal
    and a Wald test spanning two equations sees no covariance between
    them. That is an approximation, it is Litterman's, and it is the
    price of keeping the cross-equation hyperparameter. A test confined
    to one equation is unaffected.

    Attributes:
        coefficients: The ``(width, k)`` posterior mean, in design-column
            order.
        blocks: ``(k, width, width)`` posterior covariance, one per
            equation.
        effective_parameters: Trace of the smoother matrix summed over
            equations -- the parameter count shrinkage actually spends,
            which is what an information criterion has to charge for
            rather than the nominal width.

    Note:
        The record validates nothing. A negative diagonal entry of a
        block, which rounding can produce, is clipped to zero before the
        square root, so the standard deviation reads as zero.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._posterior_coefficients`
          -- returns an instance.
        * :class:`_CoefficientCovariance` -- the sampling counterpart.
        * :class:`~cultivars_engine._internals._inferences._CoefficientInference`
          -- the protocol this satisfies.
        * :meth:`._VectorAutoRegressionModel._shrunk_moments` -- which
          charges ``effective_parameters`` in the residual covariance.

    Example:
        Two equations with two regressors each. A test across the
        equations is the sum of the two squared ratios, because the
        blocks are independent:

        >>> import numpy as np
        >>> shrunk = _PosteriorCovariance(
        ...     coefficients=np.array([[1.0, 2.0], [0.5, -0.5]]),
        ...     blocks=np.stack([0.25 * np.eye(2), 0.16 * np.eye(2)]),
        ...     effective_parameters=3.2,
        ... )
        >>> shrunk.stderr.tolist()
        [[0.5, 0.4], [0.5, 0.4]]
        >>> shrunk._IS_POSTERIOR, shrunk.effective_parameters
        (True, 3.2)
        >>> test = shrunk.wald([(0, 0), (1, 0)], null="no intercepts")
        >>> expected = shrunk.tstat[0, 0] ** 2 + shrunk.tstat[0, 1] ** 2
        >>> bool(np.isclose(test.statistic, expected)), test.df
        (True, 2)
        >>> matrix = shrunk.to_matrix()
        >>> matrix.shape, bool(np.all(matrix[:2, 2:] == 0.0))
        ((4, 4), True)
    """

    coefficients: npt.NDArray[np.float64]
    """The posterior mean, ``(width, k)``.

    Design columns down the rows, equations across the columns.
    """
    blocks: npt.NDArray[np.float64]
    """Posterior covariance of each equation, ``(k, width, width)``.

    Block ``i`` is the covariance of the coefficients of equation ``i``.
    """
    effective_parameters: float
    """Trace of the smoother matrix summed over equations.

    The parameter count shrinkage spends, at most ``k * width``, and what an
    information criterion should charge in place of the nominal width.
    """
    #: These are posterior moments, not sampling moments.
    _IS_POSTERIOR: ClassVar[bool] = True
    """``True``, since these are posterior moments.

    Summaries head the columns accordingly.
    """

    @property
    def k_endog(self) -> int:
        """Number of equations.

        Returns:
            The dimension :math:`k`, read from ``blocks``.
        """
        return int(self.blocks.shape[0])

    @property
    def width(self) -> int:
        """Regressors per equation.

        Returns:
            The design width, read from ``blocks``.
        """
        return int(self.blocks.shape[1])

    @property
    def stderr(self) -> npt.NDArray[np.float64]:
        """Posterior standard deviations, shaped like the coefficients.

        Returns:
            Square roots of the block diagonals, with a negative diagonal
            entry from rounding clipped to zero first.
        """
        return np.sqrt(np.clip(np.diagonal(self.blocks, axis1=1, axis2=2), 0.0, None)).T

    @property
    def tstat(self) -> npt.NDArray[np.float64]:
        """Posterior mean over posterior standard deviation.

        Not a test statistic in the sampling sense. Under a prior this is a
        posterior signal-to-noise ratio, and reading it as a frequentist ``z``
        overstates the evidence, because the prior contributed some of the
        precision in the denominator. The summary labels the column
        accordingly.
        """
        return self.coefficients / self.stderr

    @property
    def pvalue(self) -> npt.NDArray[np.float64]:
        """Two-sided normal tail area of the ratio.

        Returns:
            An array shaped like :attr:`coefficients`. It inherits the
            caveat on :attr:`tstat`: it is not a sampling p-value.
        """
        return 2.0 * np.asarray(norm.sf(np.abs(self.tstat)), dtype=np.float64)

    def conf_int(self, *, alpha: float = 0.05) -> tuple[npt.NDArray[np.float64], ...]:
        """Symmetric posterior credible bounds.

        Args:
            alpha: Two-sided level; ``0.05`` gives a 95 percent interval.

        Returns:
            The lower and upper bound arrays.

        Raises:
            SpecificationError: If ``alpha`` is not strictly inside ``(0, 1)``.
        """
        if not 0.0 < alpha < 1.0:
            raise SpecificationError(f"alpha must lie strictly in (0, 1); got {alpha}.")
        half = float(norm.ppf(1.0 - alpha / 2.0)) * self.stderr
        return self.coefficients - half, self.coefficients + half

    def to_matrix(self) -> npt.NDArray[np.float64]:
        """The full ``(k * width)`` square covariance, which is block diagonal.

        Returns:
            The blocks laid along the diagonal in equation order, zero
            elsewhere.
        """
        size = self.k_endog * self.width
        out = np.zeros((size, size), dtype=np.float64)
        for index in range(self.k_endog):
            lo = index * self.width
            out[lo : lo + self.width, lo : lo + self.width] = self.blocks[index]
        return out

    def wald_restriction(self, restriction: npt.NDArray[np.float64], *, null: str) -> _WaldTest:
        """Test a general set of linear restrictions on ``vec(B)``.

        The block-diagonal joint covariance carries the same caveat as
        :meth:`wald`: a restriction spanning equations is evaluated as though
        they were independent, which under Litterman's fixed diagonal
        innovation covariance is what they are.

        Args:
            restriction: A ``(q, k * width)`` matrix over ``vec(B)`` in
                equation-major order.
            null: Plain-language statement of the hypothesis.

        Returns:
            A :class:`~cultivars_engine._internals._tests._WaldTest` with ``q`` degrees of freedom.

        Raises:
            DimensionError: If the matrix has the wrong width or no rows.
            NumericalError: If the restricted covariance is singular.
        """
        size = self.k_endog * self.width
        if restriction.ndim != 2 or restriction.shape[1] != size:
            raise DimensionError(f"restriction must be (q, {size}); got shape {restriction.shape}.")
        if not restriction.shape[0]:
            raise DimensionError("a Wald test needs at least one restriction.")
        estimate = restriction @ self.coefficients.flatten(order="F")
        block = restriction @ self.to_matrix() @ restriction.T
        try:
            solved = np.linalg.solve(block, estimate)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "the restricted posterior covariance is singular; the restriction rows "
                "are linearly dependent."
            ) from error
        statistic = float(estimate @ solved)
        df = int(restriction.shape[0])
        return _WaldTest(
            statistic=statistic, df=df, pvalue=float(chi2.sf(statistic, df)), null=null
        )

    def wald(self, cells: Sequence[tuple[int, int]], *, null: str) -> _WaldTest:
        """Test that a set of coefficients is jointly zero.

        Args:
            cells: ``(equation, regressor)`` index pairs.
            null: Plain-language statement of the hypothesis.

        Returns:
            A :class:`~cultivars_engine._internals._tests._WaldTest` with one
            degree of freedom per cell.

        Raises:
            SpecificationError: If no cells are given.
            DimensionError: If any index is out of range.
            NumericalError: If the restricted covariance is singular.
        """
        if not cells:
            raise SpecificationError("a Wald test needs at least one restriction.")
        for equation, regressor in cells:
            if not 0 <= equation < self.k_endog:
                raise DimensionError(f"equation index {equation} is outside 0..{self.k_endog - 1}.")
            if not 0 <= regressor < self.width:
                raise DimensionError(f"regressor index {regressor} is outside 0..{self.width - 1}.")
        estimate = np.array([self.coefficients[r, i] for i, r in cells], dtype=np.float64)
        block = np.array(
            [[self.blocks[i][r, s] if i == j else 0.0 for j, s in cells] for i, r in cells],
            dtype=np.float64,
        )
        try:
            solved = np.linalg.solve(block, estimate)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "the restricted posterior covariance is singular; the restrictions are "
                "linearly dependent."
            ) from error
        statistic = float(estimate @ solved)
        df = len(cells)
        return _WaldTest(
            statistic=statistic, df=df, pvalue=float(chi2.sf(statistic, df)), null=null
        )
