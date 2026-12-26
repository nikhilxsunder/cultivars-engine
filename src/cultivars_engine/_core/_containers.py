# filepath: /src/cultivars_engine/_core/_containers.py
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

"""Value records shared by the engine's mechanisms and its public results.

Five small types that carry numbers between layers and compute almost
nothing: a standardized array with what undoes it, a lag polynomial,
the three information criteria, the output of one Kalman forward
pass, and the structure of an estimation summary.

Two commitments shape the module. First, a record is a value: three
are named tuples, the summary is a frozen dataclass with slots, and
the polynomial keeps its coefficients in a read-only array, so a
record can be shared between a model, its result and a caller without
any of them being able to change what the others see. Second, nothing
is rendered or imported before it is asked for. The summary stores a
title, pairs, rows and notes as strings and formats them only inside
a renderer, and pandas and polars are imported inside the two methods
that return a frame, so the engine works without either.

Two of the records are public. :class:`_InformationCriteria` and
:class:`_SummaryTable` are re-exported by
:mod:`cultivars_engine.summary` as ``InformationCriteria`` and
``SummaryTable``, and that module rebinds their ``__module__`` and
``__name__`` to the public spelling. Their ``repr``, their pickles and
their pages in the reference therefore carry the public name, and
their docstrings are written to be read under it.

Layout. :class:`_Standardized` is what
:func:`~cultivars_engine._core._transforms._standardize` returns.
:class:`_LagPolynomial` is a scalar or matrix polynomial in the lag
operator. :class:`_InformationCriteria` is built by every result that
has a likelihood. :class:`_ForwardPass` is what the linear-Gaussian
state space of :mod:`cultivars_engine._internals._substrates` hands
from its forward recursion to its filter, likelihood and smoother.
:class:`_SummaryTable` is what every ``summary()`` returns.

Note:
    Because of the rebinding, ``pytest --doctest-modules`` collects
    the class docstrings of the two public records under
    :mod:`cultivars_engine.summary` and does not collect the examples
    in their methods at all: the classes no longer belong to this
    module by name, and their methods do not belong to that one by
    their globals. Those examples import the public names, and
    nothing in the test suite runs them.

Example:
    The criteria of a fit, and a summary built around them:

    >>> from cultivars_engine.summary import InformationCriteria, SummaryTable
    >>> ic = InformationCriteria.from_likelihood(-281.4, 200, 3)
    >>> round(ic.aic, 1), bool(ic.aic < ic.hqic < ic.bic)
    (568.8, True)
    >>> table = SummaryTable(
    ...     title="AR(1)",
    ...     metadata=(("No. Observations", "200"), ("AIC", f"{ic.aic:.2f}")),
    ...     columns=("", "coef", "std err"),
    ...     rows=(("const", "0.012", "0.071"), ("ar.L1", "0.512", "0.061")),
    ... )
    >>> text = table.to_text()
    >>> text.splitlines()[0].strip(), text.splitlines()[-2]
    ('AR(1)', 'ar.L1     0.512     0.061')
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
import numpy.typing as npt

from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._loaders import _require_optional

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd
    import polars as pl

__all__ = [
    "_ForwardPass",
    "_InformationCriteria",
    "_LagPolynomial",
    "_Standardized",
    "_SummaryTable",
]


class _Standardized(NamedTuple):
    r"""A standardized array together with the location and scale that undo it.

    .. math::

       z = \frac{y - m}{s}, \qquad y = z\, s + m ,

    column by column. Keeping :math:`m` and :math:`s` with the
    standardized values means the transform can be undone on numbers that
    were not in the original sample, such as a forecast made on the
    standardized scale.

    Attributes:
        values: The standardized data, same shape as the input.
        mean: The location :math:`m` that was subtracted.
        scale: The scale :math:`s` that was divided out.

    Note:
        The record is a tuple and unpacks as ``values, mean, scale``.
        Nothing checks that the three shapes agree or that the scale is
        positive; :func:`~cultivars_engine._core._transforms._standardize`
        guarantees both for the records it builds. Neither that function
        nor this record has a caller in either distribution at present.

    See Also:
        * :func:`~cultivars_engine._core._transforms._standardize` -- the
          function that returns one.

    Example:
        >>> import numpy as np
        >>> z = _Standardized(np.array([-1.0, 1.0]), np.array(3.0), np.array(2.0))
        >>> z.inverse(z.values)
        array([1., 5.])
        >>> values, mean, scale = z
        >>> float(mean), float(scale)
        (3.0, 2.0)
    """

    values: npt.NDArray[np.float64]
    """The standardized data, in the shape of the array that was standardized."""
    mean: npt.NDArray[np.float64]
    """The location that was subtracted, one entry per standardized series.

    For a panel standardized down its rows, shape ``(k,)``.
    """
    scale: npt.NDArray[np.float64]
    """The scale that was divided out, in the shape of ``mean``."""

    def inverse(self, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        r"""Map standardized values back to the original scale.

        .. math::

           y = z\, s + m .

        Args:
            values: Standardized values. They need not be the stored ones; a
                forecast on the standardized scale is the usual argument.

        Returns:
            The values on the original scale, as a float array.

        Note:
            :attr:`scale` and :attr:`mean` are broadcast against the
            argument along its last axis. That is right for a panel with one
            series per column, standardized down the rows, and for a single
            series; a panel standardized across its columns has to be
            transposed first.

        Example:
            Two series with different scales, and one new row of standardized
            values:

            >>> import numpy as np
            >>> z = _Standardized(np.zeros((2, 2)), np.array([1.0, 10.0]), np.array([2.0, 20.0]))
            >>> z.inverse([[1.0, 1.0]])
            array([[ 3., 30.]])
        """
        return np.asarray(values, dtype=np.float64) * self.scale + self.mean


class _LagPolynomial:
    r"""A scalar or matrix polynomial in the lag operator.

    .. math::

       C(L) = c_0 + c_1 L + \dots + c_p L^p,
       \qquad L^j y_t = y_{t-j} ,

    with real coefficients :math:`c_i` for a scalar polynomial and
    :math:`k \times k` matrices for a matrix polynomial over a
    :math:`k`-dimensional system. The coefficients are stored in order of
    lag, in an array of shape ``(p + 1,)`` or ``(p + 1, k, k)``. An
    autoregression :math:`y_t = A_1 y_{t-1} + \dots + A_p y_{t-p} + e_t`
    is :math:`A(L)\, y_t = e_t` with
    :math:`A(L) = I - A_1 L - \dots - A_p L^p`, which is what
    :meth:`from_ar_coeffs` builds and :meth:`ar_coeffs` reads back.

    Args:
        coeffs: Coefficients in order of lag, shape ``(p + 1,)`` or
            ``(p + 1, k, k)``.

    Raises:
        DimensionError: If ``coeffs`` is not of rank 1 or 3, is empty, or
            has rank 3 and is not square in its last two dimensions.
        NumericalError: If a coefficient is not finite.

    Warning:
        A float array passed to the constructor is not copied. It is
        stored as it is and its ``writeable`` flag is cleared, so the
        caller's own array becomes read-only as a side effect, and if
        that array is a view, a write through its base changes the
        polynomial. A list, or an array of another type, is converted and
        is not affected.

    Note:
        Nothing in either distribution uses the class at present; the
        models work with coefficient arrays and the companion matrix
        directly. The degree is the number of stored lags, so a trailing
        zero coefficient counts, and two polynomials that differ by one
        are not equal. Equality is exact. The class defines equality
        without a hash, so instances cannot be set members or dictionary
        keys. ``repr`` prints ``LagPolynomial`` without the underscore.

    See Also:
        * :func:`~cultivars_engine._core._matrices._companion_matrix` --
          the first-order form of the same autoregression, whose
          eigenvalues are the inverses of the roots.
        * :func:`~cultivars_engine._core._polynomials._expand_ar` -- the
          product of a regular and a seasonal polynomial, on coefficient
          arrays.

    Example:
        An AR(2) polynomial, its value at one and its roots, which lie
        outside the unit circle for a stationary process:

        >>> import numpy as np
        >>> phi = _LagPolynomial.from_ar_coeffs([0.5, -0.3])
        >>> phi.degree, phi.dim, phi.is_matrix
        (2, 1, False)
        >>> phi.coefficients
        array([ 1. , -0.5,  0.3])
        >>> phi.ar_coeffs()
        array([ 0.5, -0.3])
        >>> round(phi.evaluate(1.0).real, 4), bool(np.all(np.abs(phi.roots()) > 1.0))
        (0.8, True)
        >>> _LagPolynomial(np.eye(2))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.DimensionError: LagPolynomial coefficients must be rank 1 ...
    """

    __slots__ = ("_c",)

    # Dunder methods
    def __init__(self, coeffs: npt.ArrayLike) -> None:
        """Validate the coefficients and store them read-only."""
        c = np.asarray(coeffs, dtype=np.float64)
        if c.ndim not in (1, 3):
            raise DimensionError(
                f"LagPolynomial coefficients must be rank 1 (scalar) or rank 3 "
                f"(matrix); got rank {c.ndim} with shape {c.shape}."
            )
        if c.shape[0] < 1:
            raise DimensionError("LagPolynomial requires at least one coefficient.")
        if c.ndim == 3 and c.shape[1] != c.shape[2]:
            raise DimensionError(
                f"Matrix lag polynomial coefficients must be square; got trailing "
                f"dimensions {c.shape[1]}x{c.shape[2]}."
            )
        if not np.all(np.isfinite(c)):
            raise NumericalError("LagPolynomial coefficients contain non-finite values.")
        c.setflags(write=False)
        self._c = c

    def __mul__(self, other: _LagPolynomial) -> _LagPolynomial:
        r"""Product of two lag polynomials.

        .. math::

           \bigl(A(L)\, B(L)\bigr)_n = \sum_{i + j = n} a_i\, b_j ,

        a convolution of the coefficient sequences, of degree
        :math:`p_A + p_B`. For matrix polynomials each term is a matrix
        product in the order written, so :math:`A(L) B(L)` and
        :math:`B(L) A(L)` differ in general.

        Args:
            other: The right-hand factor.

        Returns:
            The product, or ``NotImplemented`` when ``other`` is not a lag
            polynomial, which makes a product with a number a ``TypeError``.

        Raises:
            DimensionError: If one factor is scalar and the other a matrix
                polynomial, or the two matrix dimensions differ.

        Example:
            :math:`(1 - 0.5L)(1 - 0.2L) = 1 - 0.7L + 0.1L^2`:

            >>> product = _LagPolynomial([1.0, -0.5]) * _LagPolynomial([1.0, -0.2])
            >>> product.coefficients
            array([ 1. , -0.7,  0.1])
        """
        if not isinstance(other, _LagPolynomial):
            return NotImplemented
        if self.is_matrix != other.is_matrix:
            raise DimensionError("Cannot multiply a scalar and a matrix lag polynomial.")
        if self.is_matrix and self.dim != other.dim:
            raise DimensionError(
                f"Matrix polynomials have incompatible dimensions {self.dim} and {other.dim}."
            )
        if self.is_matrix:
            k = self.dim
            out = np.zeros((self.degree + other.degree + 1, k, k), dtype=np.float64)
            for i in range(self.degree + 1):
                for j in range(other.degree + 1):
                    out[i + j] += self._c[i] @ other._c[j]
            return _LagPolynomial(out)
        return _LagPolynomial(np.convolve(self._c, other._c))

    def __eq__(self, other: object) -> bool:
        """Whether two polynomials have the same shape and the same coefficients.

        Args:
            other: The object compared with.

        Returns:
            ``True`` for a lag polynomial with an identical coefficient
            array, ``False`` for one that differs, a trailing zero included,
            and ``NotImplemented`` for any other type.
        """
        if not isinstance(other, _LagPolynomial):
            return NotImplemented
        return self._c.shape == other._c.shape and bool(np.array_equal(self._c, other._c))

    def __repr__(self) -> str:
        """The degree and the dimension, as ``LagPolynomial(degree=p, dim=k)``."""
        return f"LagPolynomial(degree={self.degree}, dim={self.dim})"

    # Class methods
    @classmethod
    def from_ar_coeffs(cls, ar_coeffs: npt.ArrayLike) -> _LagPolynomial:
        r"""Build an autoregressive polynomial from its coefficients.

        .. math::

           A(L) = I - \sum_{i=1}^{p} A_i L^i ,

        from the coefficients as they appear on the right-hand side of
        :math:`y_t = A_1 y_{t-1} + \dots + A_p y_{t-p} + e_t`.

        Args:
            ar_coeffs: The coefficients :math:`A_1, \dots, A_p`, shape
                ``(p,)`` or ``(p, k, k)``.

        Returns:
            The polynomial, with the identity as its constant term. An empty
            argument gives the polynomial :math:`1`.

        Raises:
            DimensionError: If ``ar_coeffs`` is not of rank 1 or 3, or has
                rank 3 and is not square.
            NumericalError: If a coefficient is not finite.

        Example:
            >>> import numpy as np
            >>> _LagPolynomial.from_ar_coeffs([0.5, -0.3]).coefficients
            array([ 1. , -0.5,  0.3])
            >>> a1 = np.array([[[0.5, 0.1], [0.0, 0.3]]])
            >>> _LagPolynomial.from_ar_coeffs(a1).coefficients.shape
            (2, 2, 2)
        """
        ar = np.asarray(ar_coeffs, dtype=np.float64)
        if ar.ndim == 1:
            c = np.empty(ar.shape[0] + 1, dtype=np.float64)
            c[0] = 1.0
            c[1:] = -ar
        elif ar.ndim == 3:
            if ar.shape[1] != ar.shape[2]:
                raise DimensionError(
                    f"Matrix AR coefficients must be square; got trailing "
                    f"dimensions {ar.shape[1]}x{ar.shape[2]}."
                )
            k = ar.shape[1]
            c = np.zeros((ar.shape[0] + 1, k, k), dtype=np.float64)
            c[0] = np.eye(k)
            c[1:] = -ar
        else:
            raise DimensionError(f"AR coefficients must be rank 1 or rank 3; got rank {ar.ndim}.")
        return cls(c)

    # Properties
    @property
    def degree(self) -> int:
        """The number of stored lags ``p``, trailing zero coefficients included."""
        return int(self._c.shape[0] - 1)

    @property
    def dim(self) -> int:
        """The system dimension ``k``; ``1`` for a scalar polynomial."""
        return 1 if self._c.ndim == 1 else int(self._c.shape[1])

    @property
    def is_matrix(self) -> bool:
        """Whether the coefficients are matrices."""
        return self._c.ndim == 3

    @property
    def coefficients(self) -> npt.NDArray[np.float64]:
        """A writable copy of the coefficients, in order of lag."""
        return self._c.copy()

    # Public methods
    def ar_coeffs(self, *, tol: float = 1e-10) -> npt.NDArray[np.float64]:
        """Recover the autoregressive coefficients of a monic polynomial.

        The inverse of :meth:`from_ar_coeffs`: for a polynomial with the
        identity as its constant term, :math:`A_i = -c_i`.

        Args:
            tol: Absolute tolerance of the check that :math:`c_0` is the
                identity.

        Returns:
            The coefficients, shape ``(p,)`` or ``(p, k, k)``, as a new
            array.

        Raises:
            SpecificationError: If the constant term is not the identity, so
                the polynomial is not in autoregressive form.

        Example:
            >>> _LagPolynomial([1.0, -0.5, 0.3]).ar_coeffs()
            array([ 0.5, -0.3])
            >>> _LagPolynomial([2.0, -0.5]).ar_coeffs()  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            cultivars_engine.exceptions.SpecificationError: ar_coeffs() requires a monic ...
        """
        c0 = self._c[0]
        identity = np.eye(self.dim) if self.is_matrix else np.array(1.0)
        if not np.allclose(c0, identity, atol=tol):
            raise SpecificationError(
                "ar_coeffs() requires a monic polynomial (constant term == I); "
                "this polynomial is not in autoregressive form."
            )
        return -self._c[1:].copy()

    def evaluate(self, z: complex) -> npt.NDArray[np.complex128] | complex:
        r"""Evaluate the polynomial at a point.

        .. math::

           C(z) = \sum_{i=0}^{p} c_i\, z^i .

        At :math:`z = e^{-i\omega}` this is the transfer function of the
        filter at frequency :math:`\omega`; at :math:`z = 1` it is the sum of
        the coefficients, the long-run multiplier of the filter and, for an
        autoregressive polynomial, the quantity that is zero at a unit root.

        Args:
            z: The point, real or complex.

        Returns:
            A complex number for a scalar polynomial and a ``(k, k)`` complex
            array for a matrix polynomial.

        Example:
            >>> import numpy as np
            >>> phi = _LagPolynomial.from_ar_coeffs([0.5, -0.3])
            >>> round(phi.evaluate(1.0).real, 4)
            0.8
            >>> gain = abs(phi.evaluate(np.exp(-1j * np.pi)))
            >>> round(gain, 4)
            1.8
            >>> _LagPolynomial.from_ar_coeffs([1.0]).evaluate(1.0)
            0j
        """
        powers = np.power(complex(z), np.arange(self.degree + 1))
        if self.is_matrix:
            return np.tensordot(powers, self._c.astype(np.complex128), axes=(0, 0))
        return complex(np.dot(powers, self._c))

    def roots(self) -> npt.NDArray[np.complex128]:
        r"""Roots of a scalar polynomial in the lag operator.

        The solutions of :math:`c_0 + c_1 z + \dots + c_p z^p = 0`. For an
        autoregressive polynomial the process is stationary exactly when
        every root lies outside the unit circle; the roots are the inverses
        of the eigenvalues of the companion matrix.

        Returns:
            The complex roots. There are as many as the degree after trailing
            zero coefficients are dropped, so none for a constant.

        Raises:
            DimensionError: If the polynomial is a matrix polynomial, whose
                roots are those of a determinant and are read from the
                companion eigenvalues instead.

        Note:
            The error message, like this docstring before the pass, points to
            ``cultivars.core.stability``, a module that does not exist. The
            companion matrix is
            :func:`~cultivars_engine._core._matrices._companion_matrix` and
            the stability verdict
            :class:`~cultivars_engine._internals._assessments._StabilityAssessment`.

        Example:
            >>> import numpy as np
            >>> np.abs(_LagPolynomial.from_ar_coeffs([0.5]).roots())
            array([2.])
            >>> _LagPolynomial([2.0]).roots().size
            0
        """
        if self.is_matrix:
            raise DimensionError(
                "roots() is defined only for scalar polynomials; for matrix "
                "polynomials use companion eigenvalues (cultivars.core.stability)."
            )
        return np.roots(self._c[::-1]).astype(np.complex128)


class _InformationCriteria(NamedTuple):
    r"""The Akaike, Schwarz and Hannan-Quinn criteria of one fit.

    .. math::

       \mathrm{AIC} = -2\ell + 2k, \qquad
       \mathrm{BIC} = -2\ell + k \log n, \qquad
       \mathrm{HQIC} = -2\ell + 2k \log\log n ,

    with :math:`\ell` the maximized log-likelihood, :math:`k` the number
    of free parameters and :math:`n` the number of observations. Each
    trades fit against size and the smaller value is preferred. The three
    differ only in the price of a parameter: 2 for Akaike, :math:`\log n`
    for Schwarz and :math:`2 \log\log n` for Hannan-Quinn, so that in any
    sample of 16 observations or more the Akaike criterion is the most
    permissive and the Schwarz criterion the strictest. The Schwarz and
    Hannan-Quinn criteria select the true order consistently when it is
    among the candidates; the Akaike criterion does not, and is the one
    aimed at forecast accuracy.

    Attributes:
        aic: Akaike information criterion.
        bic: Schwarz (Bayesian) information criterion.
        hqic: Hannan-Quinn information criterion.

    Note:
        The values are on the scale of :math:`-2\ell` for the whole
        sample, not per observation. They compare fits to the same
        observations of the same variable; a difference between fits on
        different samples or different transformations of the data means
        nothing. The record is a tuple and can be built directly from
        three numbers, which checks nothing.

        The public name is
        :class:`cultivars_engine.summary.InformationCriteria`.

    See Also:
        * :meth:`from_likelihood` -- the constructor the results use.
        * :attr:`~cultivars_engine._internals._mixins._ComparisonMixin.information_criteria`
          -- where a fitted result builds its record.
        * :meth:`~cultivars_engine._internals._mixins._ComparisonMixin.compare`
          -- which ranks results by one of the three.

    References:
        Akaike, H. (1974). A new look at the statistical model
        identification. *IEEE Transactions on Automatic Control*, 19(6),
        716-723.

        Schwarz, G. (1978). Estimating the dimension of a model. *Annals
        of Statistics*, 6(2), 461-464.

        Hannan, E. J., & Quinn, B. G. (1979). The determination of the
        order of an autoregression. *Journal of the Royal Statistical
        Society: Series B*, 41(2), 190-195.

    Example:
        >>> from cultivars_engine.summary import InformationCriteria
        >>> ic = InformationCriteria.from_likelihood(-100.0, 200, 3)
        >>> ic.aic, round(ic.bic, 2), round(ic.hqic, 2)
        (206.0, 215.89, 210.0)
        >>> aic, bic, hqic = ic
        >>> bool(aic < hqic < bic)
        True
    """

    aic: float
    r"""Akaike information criterion, :math:`-2\ell + 2k`."""
    bic: float
    r"""Schwarz (Bayesian) information criterion, :math:`-2\ell + k \log n`."""
    hqic: float
    r"""Hannan-Quinn information criterion, :math:`-2\ell + 2k \log\log n`."""

    @classmethod
    def from_likelihood(cls, llf: float, nobs: int, n_params: float) -> _InformationCriteria:
        r"""Compute the three criteria from a log-likelihood and two counts.

        Args:
            llf: Maximized log-likelihood :math:`\ell`.
            nobs: Number of observations :math:`n` the likelihood was
                evaluated on.
            n_params: Number of free parameters :math:`k`, the innovation
                variance included. It may be fractional: under shrinkage the
                results charge the effective number of parameters, not the
                nominal one.

        Returns:
            The record of the three criteria.

        Raises:
            SpecificationError: If ``nobs`` is below three, where
                :math:`\log\log n` is negative or undefined, or ``n_params``
                is negative.

        Note:
            A ``nan`` log-likelihood is not refused and gives three ``nan``
            values. Below 16 observations the Hannan-Quinn penalty is smaller
            than the Akaike one, and below eight so is the Schwarz penalty.

        Example:
            >>> from cultivars_engine.summary import InformationCriteria
            >>> ic = InformationCriteria.from_likelihood(-100.0, 200, 3)
            >>> round(ic.aic, 2)
            206.0
            >>> InformationCriteria.from_likelihood(-100.0, 200, 2.5).aic
            205.0
            >>> InformationCriteria.from_likelihood(-100.0, 2, 3)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            cultivars_engine.exceptions.SpecificationError: nobs must be >= 3 to form criteria; ...
        """
        if nobs < 3:
            raise SpecificationError(f"nobs must be >= 3 to form criteria; got {nobs}.")
        if n_params < 0:
            raise SpecificationError(f"n_params must be non-negative; got {n_params}.")
        penalty = 2.0 * n_params
        return cls(
            aic=float(-2.0 * llf + penalty),
            bic=float(-2.0 * llf + n_params * np.log(nobs)),
            hqic=float(-2.0 * llf + penalty * np.log(np.log(nobs))),
        )


class _ForwardPass(NamedTuple):
    r"""Everything one Kalman forward pass produces, before a result is assembled.

    For the state space :math:`y_t = Z_t \alpha_t + d_t + \varepsilon_t`,
    :math:`\alpha_{t+1} = T_t \alpha_t + c_t + R_t \eta_t`, one pass over
    :math:`t = 1, \dots, n` gives the predicted and the filtered moments
    of the state,

    .. math::

       a_{t|t-1},\; P_{t|t-1}, \qquad a_{t|t},\; P_{t|t},

    and for the series observed at :math:`t` the innovation, its
    precision and the rows of the design that produced it,

    .. math::

       v_t = y_t - Z_t a_{t|t-1} - d_t, \qquad
       F_t^{-1} = \bigl(Z_t P_{t|t-1} Z_t^\top + H_t\bigr)^{-1},

    together with the contribution to the Gaussian log-likelihood

    .. math::

       \ell_t = -\tfrac{1}{2} \bigl( p_t \log 2\pi + \log\lvert F_t \rvert
       + v_t^\top F_t^{-1} v_t \bigr) ,

    where :math:`p_t` is the number of series observed. The filter reads
    the moments, the likelihood sums :math:`\ell_t`, and the smoother
    runs backward over the innovations, so the pass is computed once and
    shared.

    Attributes:
        predicted_state: :math:`a_{t|t-1}`, shape ``(n, m)``.
        predicted_state_cov: :math:`P_{t|t-1}`, shape ``(n, m, m)``.
        filtered_state: :math:`a_{t|t}`, shape ``(n, m)``.
        filtered_state_cov: :math:`P_{t|t}`, shape ``(n, m, m)``.
        loglik_contrib: :math:`\ell_t`, shape ``(n,)``.
        obs_index: Per period, the indices of the series observed.
        innovation: Per period, :math:`v_t` over the observed series.
        innovation_precision: Per period, :math:`F_t^{-1}`.
        obs_design: Per period, the observed rows of :math:`Z_t`.

    Note:
        The last four fields are lists of arrays and not arrays, because
        missing values make the number of observed series vary by period.
        A period with nothing observed holds empty arrays, contributes
        zero to the likelihood, and has its filtered moments equal to its
        predicted ones. The record is produced and read in
        :mod:`cultivars_engine._internals._substrates` only.

    See Also:
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- whose forward recursion returns the record and whose
          ``filter``, ``loglikelihood`` and ``smooth`` read it.

    Example:
        A local level observed in the first and third of three periods:

        >>> import numpy as np
        >>> from cultivars_engine._internals._substrates import _LinearGaussianStateSpace
        >>> model = _LinearGaussianStateSpace(
        ...     [[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]],
        ...     initial_state=[0.0], initial_state_cov=[[1.0]],
        ... )
        >>> y = np.array([[1.0], [np.nan], [2.0]])
        >>> fwd = model._forward(y)
        >>> isinstance(fwd, _ForwardPass), fwd.predicted_state_cov.shape
        (True, (3, 1, 1))
        >>> [index.tolist() for index in fwd.obs_index]
        [[0], [], [0]]
        >>> [v.tolist() for v in fwd.innovation]
        [[1.0], [], [1.5]]
        >>> fwd.filtered_state.ravel().round(4).tolist()
        [0.5, 0.5, 1.5714]
        >>> bool(np.isclose(fwd.loglik_contrib.sum(), model.loglikelihood(y)))
        True
    """

    predicted_state: npt.NDArray[np.float64]
    """One-step-ahead state mean :math:`a_{t|t-1}`, shape ``(n, m)``.

    Row ``0`` is the initial state mean.
    """
    predicted_state_cov: npt.NDArray[np.float64]
    """One-step-ahead state covariance :math:`P_{t|t-1}`, shape ``(n, m, m)``.

    Row ``0`` is the initial state covariance.
    """
    filtered_state: npt.NDArray[np.float64]
    """Filtered state mean :math:`a_{t|t}`, shape ``(n, m)``.

    Equal to the predicted mean in a period with nothing observed.
    """
    filtered_state_cov: npt.NDArray[np.float64]
    """Filtered state covariance :math:`P_{t|t}`, shape ``(n, m, m)``."""
    loglik_contrib: npt.NDArray[np.float64]
    r"""Log-likelihood contribution :math:`\ell_t` of each period, shape ``(n,)``.

    Zero in a period with nothing observed; the sum is the log-likelihood.
    """
    obs_index: list[npt.NDArray[np.intp]]
    """Per period, the indices of the series with a finite observation."""
    innovation: list[npt.NDArray[np.float64]]
    """Per period, the innovation :math:`v_t` over the observed series.

    An empty array in a period with nothing observed.
    """
    innovation_precision: list[npt.NDArray[np.float64]]
    """Per period, the inverse innovation covariance :math:`F_t^{-1}`.

    Shape ``(p_t, p_t)`` for the :math:`p_t` series observed.
    """
    obs_design: list[npt.NDArray[np.float64]]
    """Per period, the rows of :math:`Z_t` for the observed series.

    Shape ``(p_t, m)``.
    """


@dataclass(frozen=True, slots=True)
class _SummaryTable:
    """An estimation summary, stored as structure and rendered on demand.

    Holds the *structure* of a summary rather than a formatted string, so
    the same object can render as fixed-width text in a terminal, as HTML
    in a notebook, or as a dataframe for further work. Nothing is
    formatted until a renderer is called, and no optional dependency is
    imported unless one of the frame renderers is.

    The shape is deliberately narrow: a title, a block of scalar metadata
    rendered two pairs per line, one coefficient table, and a block of
    closing notes. That is what an estimation summary is; anything richer
    belongs in a purpose-built object rather than a general table.

    Attributes:
        title: Headline, typically the model specification.
        metadata: Label and value pairs describing the fit, such as the
            sample size, the method and the information criteria.
        columns: Column headers of the coefficient table.
        rows: Rows of the coefficient table. The first entry of each row
            is the parameter name; the rest align with ``columns[1:]``.
        notes: Closing lines, typically diagnostics or warnings.

    Note:
        Every cell is a string that the result formatted when it built
        the table, so the frames of :meth:`to_pandas` and
        :meth:`to_polars` hold text. The numbers themselves are on the
        result.

        The fields are not validated when the table is built. A row whose
        length differs from ``columns``, rows without columns, or a cell
        that is not a string raise a raw ``ValueError``, ``IndexError`` or
        ``TypeError`` from the first renderer that is called. The table
        is frozen, and it is hashable when its fields are tuples as
        annotated; lists are accepted and render, and make it unhashable.

        ``str`` and ``repr`` both return :meth:`to_text`, so a bare
        expression at a prompt shows the summary. The public name is
        :class:`cultivars_engine.summary.SummaryTable`.

    See Also:
        * :meth:`~cultivars_engine._internals._mixins._SummaryMixin.summary`
          -- the method of every result that returns one.
        * :meth:`~cultivars_engine._internals._mixins._ComparisonMixin.compare`
          -- which returns a ranking of results in the same form.
        * :class:`cultivars_engine.summary.InformationCriteria` -- whose
          values usually fill part of the metadata.

    Example:
        >>> from cultivars_engine.summary import SummaryTable
        >>> table = SummaryTable(
        ...     title="AR(1)",
        ...     metadata=(
        ...         ("No. Observations", "200"),
        ...         ("Log Likelihood", "-281.40"),
        ...         ("AIC", "568.80"),
        ...     ),
        ...     columns=("", "coef", "std err"),
        ...     rows=(("const", "0.012", "0.071"), ("ar.L1", "0.512", "0.061")),
        ...     notes=("Covariance type: OPG.",),
        ... )
        >>> table
                                             AR(1)
        ================================================================================
        No. Observations:                  200  Log Likelihood:                -281.40
        AIC:                            568.80
        --------------------------------------------------------------------------------
                   coef   std err
        const     0.012     0.071
        ar.L1     0.512     0.061
        ================================================================================
        Covariance type: OPG.
        >>> table.rows[1][1], dict(table.metadata)["AIC"]
        ('0.512', '568.80')
    """

    title: str
    """Headline of the summary, typically the model specification.

    Centered over the table in text and set in bold in HTML.
    """
    metadata: tuple[tuple[str, str], ...] = ()
    """Label and value pairs describing the fit, in display order.

    Rendered two pairs per line in text and one per row in HTML. Carried
    to pandas as a dictionary, where a repeated label keeps its last
    value.
    """
    columns: tuple[str, ...] = ()
    """Column headers of the coefficient table.

    The first heads the column of parameter names and is often empty.
    """
    rows: tuple[tuple[str, ...], ...] = ()
    """Rows of the coefficient table, each as long as ``columns``.

    The first entry of a row is the parameter name.
    """
    notes: tuple[str, ...] = ()
    """Closing lines under the table, one note per entry.

    Wrapped to the width of the table in text; a note never widens it.
    """

    _WIDTH: ClassVar[int] = 80
    """Minimum character width.

    The rules widen to fit the metadata block and the coefficient table, but
    never to fit a note: a long closing remark wraps to the established width
    instead of stretching the whole summary around itself.
    """

    def __str__(self) -> str:
        """Render as fixed-width text, as ``to_text`` does."""
        return self.to_text()

    def __repr__(self) -> str:
        """Render as fixed-width text, so a bare expression shows the summary."""
        return self.to_text()

    def to_text(self) -> str:
        """Render the summary as fixed-width text.

        The lines are, in order: the title, centered; a rule of ``=``; the
        metadata, two pairs per line; a rule of ``-`` and the coefficient
        table when there are rows; a closing rule of ``=``; and the notes.
        The width is 80 characters, or more when a metadata line, the table
        or the title is wider. Notes are wrapped to that width and never
        widen it.

        Returns:
            The summary as one string with embedded newlines and no trailing
            newline.

        Note:
            The parameter names are left-aligned and every other column is
            right-aligned under its header, sized to its widest cell. A table
            of many columns is not wrapped: the whole summary widens.

        Example:
            >>> from cultivars_engine.summary import SummaryTable
            >>> table = SummaryTable(
            ...     title="Model comparison",
            ...     columns=("", "aic", "delta"),
            ...     rows=(("AR(1)", "568.80", "0.00"), ("AR(2)", "570.10", "1.30")),
            ...     notes=("Ranked by aic.",),
            ... )
            >>> lines = table.to_text().splitlines()
            >>> len(lines[1]), lines[1] == "=" * 80
            (80, True)
            >>> lines[2] == "-" * 80
            True
            >>> lines[3:6]
            ['             aic   delta', 'AR(1)     568.80    0.00', 'AR(2)     570.10    1.30']
            >>> lines[-1]
            'Ranked by aic.'
        """
        meta = self._metadata_lines(self._WIDTH)
        table = self._table_lines(self._WIDTH) if self.rows else []
        width = max([len(line) for line in (*meta, *table)] + [len(self.title), self._WIDTH])
        rule = "=" * width
        lines: list[str] = [self.title.center(width).rstrip(), rule, *meta]
        if table:
            lines.extend(["-" * width, *table])
        lines.append(rule)
        for note in self.notes:
            lines.extend(textwrap.wrap(note, width=width) or [""])
        return "\n".join(lines)

    def _metadata_lines(self, width: int) -> list[str]:
        """Lay the metadata pairs out two per line.

        Cell widths come from the content and not from a fixed fraction of
        ``width``, so a long specification label pushes the whole block wider
        instead of overflowing its own cell and shifting the second column.

        Args:
            width: Minimum total line width; each of the two cells is at
                least half of it.

        Returns:
            One string per rendered line, without trailing spaces; an empty
            list when there is no metadata.
        """
        if not self.metadata:
            return []
        label_width = max(len(label) for label, _ in self.metadata) + 2
        value_width = max(len(value) for _, value in self.metadata) + 2
        cell = max(label_width + value_width, width // 2)
        lines: list[str] = []
        for i in range(0, len(self.metadata), 2):
            cells = [
                f"{label + ':':<{cell - value_width}}{value:>{value_width - 2}}  "
                for label, value in self.metadata[i : i + 2]
            ]
            lines.append("".join(cells).rstrip())
        return lines

    def _table_lines(self, width: int) -> list[str]:
        """Lay the coefficient table out with right-aligned value columns.

        Args:
            width: Total line width. Not used: the columns are sized to their
                content alone.

        Returns:
            One string per rendered line, header first.
        """
        name_width = max([len(self.columns[0])] + [len(row[0]) for row in self.rows]) + 2
        widths = [
            max([len(self.columns[j])] + [len(row[j]) for row in self.rows]) + 3
            for j in range(1, len(self.columns))
        ]
        header = self.columns[0].ljust(name_width) + "".join(
            head.rjust(w) for head, w in zip(self.columns[1:], widths, strict=True)
        )
        body = [
            row[0].ljust(name_width)
            + "".join(value.rjust(w) for value, w in zip(row[1:], widths, strict=True))
            for row in self.rows
        ]
        return [header.rstrip(), *(line.rstrip() for line in body)]

    def _repr_html_(self) -> str:
        """Render the summary as HTML for a notebook.

        Jupyter calls this method to display the object. The output is one
        ``<div>`` holding the title, a two-column table of the metadata with
        one pair per row, the coefficient table and the notes, styled inline.

        Returns:
            A self-contained ``<div>``. No stylesheet and no JavaScript are
            emitted, so the output survives nbconvert and static HTML
            documentation unchanged.

        Note:
            Every piece of text is passed through :meth:`_escape`, so a label
            or a parameter name containing ``<`` or ``&`` is shown as written
            and cannot inject markup.

        Example:
            >>> from cultivars_engine.summary import SummaryTable
            >>> table = SummaryTable(title="a < b", columns=("", "coef"), rows=(("x", "1.0"),))
            >>> html = table._repr_html_()
            >>> html.startswith("<div"), "a &lt; b" in html, "<script" in html
            (True, True, False)
        """
        border = "border-bottom:1px solid #999;"
        label_style = "padding:1px 12px 1px 0;color:#555"
        value_style = "padding:1px 24px 1px 0;text-align:right"
        head_style = f"padding:2px 10px;text-align:right;{border}"
        cell_pad = "padding:1px 10px;text-align:"
        parts = [
            '<div style="font-family:ui-monospace,Menlo,monospace;font-size:0.85em">',
            f'<div style="font-weight:600;padding:2px 0;{border}">{self._escape(self.title)}</div>',
        ]
        if self.metadata:
            cells = "".join(
                f'<tr><td style="{label_style}">{self._escape(label)}</td>'
                f'<td style="{value_style}">{self._escape(value)}</td></tr>'
                for label, value in self.metadata
            )
            parts.append(f'<table style="border-collapse:collapse">{cells}</table>')
        if self.rows:
            head = "".join(
                f'<th style="{head_style}">{self._escape(col)}</th>' for col in self.columns
            )
            body = "".join(
                "<tr>"
                + "".join(
                    f'<td style="{cell_pad}{"left" if i == 0 else "right"}">'
                    f"{self._escape(value)}</td>"
                    for i, value in enumerate(row)
                )
                + "</tr>"
                for row in self.rows
            )
            parts.append(
                f'<table style="border-collapse:collapse;margin-top:4px">'
                f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
            )
        for note in self.notes:
            parts.append(f'<div style="color:#555;padding-top:3px">{self._escape(note)}</div>')
        parts.append("</div>")
        return "".join(parts)

    def to_pandas(self) -> pd.DataFrame:
        """Return the coefficient table as a :class:`pandas.DataFrame`.

        The parameter names become the index, named after the first column
        header, and the remaining columns keep their headers. The title, the
        metadata as a dictionary and the notes as a list are attached to
        ``DataFrame.attrs``, so nothing in the summary is lost.

        Returns:
            The coefficient table, with string cells.

        Note:
            pandas is imported here and nowhere else in the class; without it
            an ``ImportError`` names the extra to install. The cells are the
            formatted strings of the summary, so convert a column with
            ``frame["coef"].astype(float)`` before computing with it.

        See Also:
            * :func:`~cultivars_engine._core._loaders._require_optional` --
              the import guard.
            * :meth:`to_polars` -- the same table without an index.

        Example:
            >>> from cultivars_engine.summary import SummaryTable
            >>> table = SummaryTable(
            ...     title="AR(1)",
            ...     metadata=(("AIC", "568.80"),),
            ...     columns=("", "coef", "std err"),
            ...     rows=(("const", "0.012", "0.071"), ("ar.L1", "0.512", "0.061")),
            ... )
            >>> frame = table.to_pandas()
            >>> frame.shape, list(frame.index), list(frame.columns)
            ((2, 2), ['const', 'ar.L1'], ['coef', 'std err'])
            >>> frame.attrs["title"], frame.attrs["metadata"]
            ('AR(1)', {'AIC': '568.80'})
            >>> round(float(frame["coef"].astype(float).sum()), 3)
            0.524
        """
        pd = _require_optional("pandas")
        frame = pd.DataFrame(
            [row[1:] for row in self.rows],
            index=[row[0] for row in self.rows],
            columns=list(self.columns[1:]),
        )
        frame.index.name = self.columns[0] if self.columns else None
        frame.attrs["title"] = self.title
        frame.attrs["metadata"] = dict(self.metadata)
        frame.attrs["notes"] = list(self.notes)
        return frame

    def to_polars(self) -> pl.DataFrame:
        """Return the coefficient table as a :class:`polars.DataFrame`.

        Polars carries no index, so the parameter names are the first column
        of the frame, under the first column header.

        Returns:
            The coefficient table, with string cells.

        Note:
            polars is imported here and nowhere else in the class; without it
            an ``ImportError`` names the extra to install. A polars frame has
            no place for the title, the metadata or the notes, and they are
            not carried over. Two columns with the same header collapse into
            one.

        See Also:
            * :meth:`to_pandas` -- which keeps the metadata.

        Example:
            >>> from cultivars_engine.summary import SummaryTable
            >>> table = SummaryTable(
            ...     title="AR(1)",
            ...     columns=("name", "coef"),
            ...     rows=(("const", "0.012"), ("ar.L1", "0.512")),
            ... )
            >>> frame = table.to_polars()
            >>> frame.shape, frame.columns
            ((2, 2), ['name', 'coef'])
            >>> frame["name"].to_list()
            ['const', 'ar.L1']
        """
        pl = _require_optional("polars")
        columns = {name: [row[i] for row in self.rows] for i, name in enumerate(self.columns)}
        return pl.DataFrame(columns)

    @staticmethod
    def _escape(text: str) -> str:
        """Escape the three characters that can break emitted HTML.

        ``&``, ``<`` and ``>`` become entities, the ampersand first so that
        the entities themselves are not escaped again. Quotes are left alone,
        which is safe because the text is only ever placed between tags and
        never inside an attribute.

        Args:
            text: Raw cell text.

        Returns:
            The escaped text.

        Example:
            >>> from cultivars_engine.summary import SummaryTable
            >>> SummaryTable._escape("a < b & c")
            'a &lt; b &amp; c'
        """
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
