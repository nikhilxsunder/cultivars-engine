# filepath: /src/cultivars_engine/_internals/_means.py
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

r"""Mean layers: how a conditional-variance model turns a draw into residuals.

A conditional-variance likelihood needs exactly three things from the
mean specification -- how many parameters it consumes, what residuals
a given draw implies, and where to start the search. Everything else
about the variance families is indifferent to whether that mean is a
regression on lags or a recursion with a moving-average block. The
two cases are

.. math::

   \varepsilon_t = y_t - x_t^\top b \qquad \text{and} \qquad
   \varepsilon_t = y_t - c - \sum_{i=1}^{p} \phi_i\, y_{t-i}
   - \sum_{j=1}^{q} \theta_j\, \varepsilon_{t-j} ,

a matrix product and a recursion on its own output.

Two commitments shape the module. First, the residual map is a layer
and not a design matrix. Before this split, the objective held a
design matrix and formed residuals as ``target - design @ mean``,
which silently assumed the mean was linear in observables -- true
for a constant and for pure autoregressive lags, false the moment a
moving-average term appears, because a lagged *residual* is not a
column you can build in advance. Adding an MA block by widening the
design was never an option; it needed a different residual map,
which is precisely what a layer is. Second, the layer owns its
target rather than receiving it. An autoregressive-moving-average
residual recursion reads levels from *before* the first modelled
observation, so it needs the untrimmed series; handing it only the
trimmed target and asking for residuals would either lose those lags
or require the caller to know the trim, and the caller is the one
place that should not have to.

Layout. :class:`_MeanLayer` is the abstract contract. Two layers
cover the group:

1. :class:`_LinearMean` is the regression case. Residuals come from
   one matrix product and the coefficients are unconstrained, since a
   mean that is estimated jointly with a variance does not need its
   autoregressive roots pinned inside the unit circle for the
   recursion to be evaluable.
2. :class:`_ARMAMean` is the recursion case. Residuals are produced
   one period at a time, so an explosive draw would feed itself and
   overflow -- which is why this layer reparameterizes both blocks
   through the partial autocorrelations, so that the optimizer
   searches an unconstrained space.

Both report their coefficients as a
:class:`~cultivars_engine._internals._coefficients._MeanCoefficients`.

Example:
    The two layers agree on a pure autoregression: the regression
    layer at its coefficients and the recursion layer at the same
    coefficients, mapped to its search coordinates, give the same
    residuals.

    >>> import numpy as np
    >>> from cultivars_engine._core._reparams import _pack_stationary
    >>> from cultivars_engine._internals._means import _ARMAMean, _LinearMean
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(200)
    >>> for t in range(1, 200):
    ...     y[t] = 0.3 + 0.6 * y[t - 1] + rng.standard_normal()
    >>> design = np.column_stack([np.ones(199), y[:-1]])
    >>> linear = _LinearMean(y[1:], design, True)
    >>> recursion = _ARMAMean(y, 1, 0, True)
    >>> searched = np.concatenate([[0.3], _pack_stationary(np.array([0.6]))])
    >>> left = linear.residuals(np.array([0.3, 0.6]))
    >>> bool(np.allclose(left, recursion.residuals(searched)))
    True
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .._core._estimators import _ols
from .._core._reparams import _pack_stationary, _unpack_stationary
from ._coefficients import _MeanCoefficients

__all__ = [
    "_ARMAMean",
    "_LinearMean",
    "_MeanLayer",
]


class _MeanLayer(ABC):
    r"""The conditional-mean half of a conditional-variance likelihood.

    Concrete layers are frozen and hold whatever data their residual map
    needs, so an objective can ask for residuals with nothing but a
    parameter block. A layer answers five questions about a block
    :math:`\psi` of the parameter vector: how wide it is
    (``n_parameters``), what it is evaluated on (``target``), the
    residuals :math:`\varepsilon(\psi)` and the conditional means
    :math:`y - \varepsilon(\psi)` it implies, where the search starts
    (``start``), and what it means on the natural scale (``unpack``).

    See Also:
        * :class:`_LinearMean` and :class:`_ARMAMean` -- the two layers.
        * :meth:`._ConditionalVarianceModel._mean_layer` -- builds the
          layer of a model, the linear one unless there are
          moving-average lags.
        * :attr:`._VarianceObjective.mean` -- holds an instance.

    Example:
        A layer cannot be built without its five abstract members:

        >>> _MeanLayer()  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        TypeError: Can't instantiate abstract class _MeanLayer ...
    """

    __slots__ = ()

    @property
    @abstractmethod
    def target(self) -> npt.NDArray[np.float64]:
        """The observations the variance recursion is evaluated over.

        Returns:
            The trimmed target, ``(n,)``.
        """

    @property
    @abstractmethod
    def n_parameters(self) -> int:
        """Width of this layer's slice of the parameter vector.

        Returns:
            The number of parameters the layer consumes.
        """

    @abstractmethod
    def residuals(self, params: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Residuals implied by a draw, aligned with the target.

        Args:
            params: This layer's slice of the parameter vector, in whatever
                coordinates the layer searches.

        Returns:
            An array the same length as :attr:`target`.
        """

    @abstractmethod
    def start(self) -> npt.NDArray[np.float64]:
        """A warm start for this layer's block, in search coordinates.

        Returns:
            A vector of length :attr:`n_parameters`.
        """

    @abstractmethod
    def unpack(self, params: npt.NDArray[np.float64]) -> _MeanCoefficients:
        """Interpret a draw as named coefficients for reporting.

        Args:
            params: This layer's slice of the parameter vector.

        Returns:
            The intercept, autoregressive block, and moving-average block in
            their natural coordinates rather than the searched ones.
        """

    def fitted(self, params: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Conditional means implied by a draw, aligned with the target.

        Defaults to the difference against the residuals, which is the only
        thing a recursion can offer. A layer that computes the mean directly
        should override this rather than let the difference round-trip: for a
        matrix product ``t - (t - x)`` is not bit-identical to :math:`x`, and a
        reported fitted value that disagrees with its own definition in the
        last unit in the last place is the kind of drift that makes a
        regression test fail for no reason anyone can find.

        Args:
            params: This layer's slice of the parameter vector.

        Returns:
            An array the same length as :attr:`target`.
        """
        return self.target - self.residuals(params)

    def initial_residuals(self) -> npt.NDArray[np.float64]:
        """Residuals at the warm start, used to seed the variance backcast.

        Returns:
            ``residuals(start())``, aligned with :attr:`target`.
        """
        return self.residuals(self.start())


@dataclass(frozen=True, slots=True)
class _LinearMean(_MeanLayer):
    r"""A mean that is linear in a fixed design: a constant and lagged levels.

    .. math::

       \varepsilon_t(b) = y_t - x_t^\top b ,

    with :math:`x_t` the row of the design and :math:`b` searched on its
    natural scale. The search coordinates are the coefficients.

    Attributes:
        endog_target: The trimmed series the design explains.
        design: Columns of the mean regression, intercept first when
            present. May have zero columns, which is the zero-mean
            specification.
        include_const: Whether the first design column is the intercept.

    Note:
        Nothing is validated: the design is not checked against the
        target's length, and ``include_const`` is taken on trust, so a
        design without a column of ones and ``include_const=True``
        reports its first coefficient as a constant.

    See Also:
        * :class:`_ARMAMean` -- the layer for a mean with moving-average
          lags.
        * :func:`~cultivars_engine._core._estimators._ols` -- the warm
          start.
        * :meth:`._ConditionalVarianceModel._mean_layer` -- builds one
          when ``ma_lags == 0``.

    Example:
        The warm start is least squares, so its residuals are orthogonal
        to the design, and the fitted values are the product itself:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y = rng.standard_normal(100).cumsum() * 0.1 + rng.standard_normal(100)
        >>> design = np.column_stack([np.ones(99), y[:-1]])
        >>> layer = _LinearMean(y[1:], design, True)
        >>> start = layer.start()
        >>> layer.n_parameters, bool(np.allclose(design.T @ layer.residuals(start), 0.0))
        (2, True)
        >>> bool(np.array_equal(layer.fitted(start), design @ start))
        True
        >>> coefficients = layer.unpack(start)
        >>> bool(coefficients.const == start[0]), coefficients.ar.shape, coefficients.ma.shape
        (True, (1,), (0,))

        With no columns the layer is the zero mean:

        >>> zero = _LinearMean(y[1:], np.empty((99, 0)), False)
        >>> zero.n_parameters, bool(np.array_equal(zero.residuals(zero.start()), y[1:]))
        (0, True)
    """

    endog_target: npt.NDArray[np.float64]
    """The trimmed series the design explains, ``(n,)``."""
    design: npt.NDArray[np.float64]
    """Columns of the mean regression, ``(n, m)``, intercept first when present.

    Zero columns is the zero-mean specification.
    """
    include_const: bool
    """Whether the first design column is the intercept.

    Read only by :meth:`unpack`, to decide whether the first coefficient is
    reported as the constant.
    """

    @property
    def target(self) -> npt.NDArray[np.float64]:
        """The observations the variance recursion is evaluated over.

        Returns:
            ``endog_target``, the stored array itself.
        """
        return self.endog_target

    @property
    def n_parameters(self) -> int:
        """Number of design columns.

        Returns:
            The width :math:`m` of this layer's parameter block.
        """
        return int(self.design.shape[1])

    def residuals(self, params: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Residuals from one matrix product; the zero-column case is the series.

        Args:
            params: The ``(m,)`` regression coefficients.

        Returns:
            ``endog_target - design @ params``. With no columns the stored
            series itself is returned, not a copy.
        """
        if not self.n_parameters:
            return self.endog_target
        return self.endog_target - self.design @ params

    def fitted(self, params: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The design times the coefficients, computed rather than differenced.

        Args:
            params: The ``(m,)`` regression coefficients.

        Returns:
            ``design @ params``, or zeros when there are no columns.
        """
        if not self.n_parameters:
            return np.zeros(self.endog_target.shape[0], dtype=np.float64)
        return self.design @ params

    def start(self) -> npt.NDArray[np.float64]:
        """Ordinary least squares on the design, or an empty block.

        Returns:
            The ``(m,)`` least-squares coefficients.
        """
        if not self.n_parameters:
            return np.zeros(0, dtype=np.float64)
        return _ols(self.design, self.endog_target)[0]

    def unpack(self, params: npt.NDArray[np.float64]) -> _MeanCoefficients:
        """Split the coefficient vector into an intercept and lag weights.

        Args:
            params: The ``(m,)`` regression coefficients.

        Returns:
            The constant (``None`` without one), the remaining coefficients
            as the autoregressive block, and an empty moving-average block.
        """
        if self.include_const:
            return _MeanCoefficients(
                const=float(params[0]),
                ar=np.asarray(params[1:], dtype=np.float64),
                ma=np.zeros(0, dtype=np.float64),
            )
        return _MeanCoefficients(
            const=None,
            ar=np.asarray(params, dtype=np.float64),
            ma=np.zeros(0, dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class _ARMAMean(_MeanLayer):
    r"""A mean produced by a conditional-sum-of-squares ARMA recursion.

    .. math::

       \varepsilon_t = y_t - c - \sum_{i=1}^{p} \phi_i\, y_{t-i}
       - \sum_{j=1}^{q} \theta_j\, \varepsilon_{t-j},
       \qquad t > \max(p, q) .

    The recursion conditions on the first ``max(p, q)`` observations:
    lagged levels before that point are taken from the untrimmed series,
    and lagged residuals before it are set to zero, which is the
    standard conditional convention. Exact maximum likelihood through
    the state-space form is not available here -- it assumes a constant
    innovation variance, and the whole point of the surrounding model is
    that the variance is not constant.

    Both blocks are searched through the partial autocorrelations, so
    the autoregressive roots stay inside the unit circle and the
    moving-average roots stay outside it for every draw the optimizer
    can propose. That is not cosmetic: the residual recursion is fed by
    its own past output, so an explosive draw does not merely score
    badly, it overflows.

    Attributes:
        endog: The untrimmed series.
        p: Autoregressive order.
        q: Moving-average order.
        include_const: Whether an intercept is estimated.

    Warning:
        The claim above about the moving-average roots holds only for
        ``q <= 1``. The recursion adds ``ma[j] * eps[t - j - 1]``, so
        the moving-average polynomial is
        :math:`1 + \theta_1 L + \cdots + \theta_q L^q`, while the
        reparameterization returns coefficients for which
        :math:`1 - \theta_1 L - \cdots - \theta_q L^q` has its roots
        outside the unit circle. For ``q >= 2`` those are different
        regions: some searched draws are not invertible and make the
        recursion explode, and some invertible moving averages cannot be
        reached. The last example pins this.

    Note:
        Nothing is validated: a series shorter than ``max(p, q)`` raises
        a raw ``ValueError`` from ``start``, and a parameter block of the
        wrong length a raw ``IndexError`` or a wrong split. The loop over
        periods is in Python.

    See Also:
        * :class:`_LinearMean` -- the layer for a mean without
          moving-average lags.
        * :func:`~cultivars_engine._core._reparams._unpack_stationary` and
          :func:`~cultivars_engine._core._reparams._pack_stationary` --
          the map between search coordinates and coefficients.
        * :meth:`._ConditionalVarianceModel._mean_layer` -- builds one
          when ``ma_lags > 0``.
        * :class:`~cultivars.univariate.conditional_variance.ARMAGARCH` --
          the public model that uses it.

    Example:
        At the coefficients that generated a series, with the innovation
        before the sample equal to zero as the recursion assumes, the
        residuals are the innovations:

        >>> import numpy as np
        >>> from cultivars_engine._core._reparams import _pack_stationary
        >>> rng = np.random.default_rng(0)
        >>> shocks = rng.standard_normal(200)
        >>> shocks[0] = 0.0
        >>> y = np.zeros(200)
        >>> for t in range(1, 200):
        ...     y[t] = 0.3 + 0.6 * y[t - 1] + shocks[t] + 0.4 * shocks[t - 1]
        >>> layer = _ARMAMean(y, 1, 1, True)
        >>> layer.burn, layer.n_parameters, layer.target.shape
        (1, 3, (199,))
        >>> searched = np.concatenate(
        ...     [[0.3], _pack_stationary(np.array([0.6])), _pack_stationary(np.array([0.4]))]
        ... )
        >>> coefficients = layer.unpack(searched)
        >>> coefficients.ar.round(6).tolist(), coefficients.ma.round(6).tolist()
        ([0.6], [0.4])
        >>> bool(np.allclose(layer.residuals(searched), shocks[1:]))
        True

        The defect stated above. A searched draw of an MA(2) whose
        polynomial, as the recursion applies it, has a root inside the
        unit circle, and the residuals it produces:

        >>> two = _ARMAMean(y, 0, 2, False)
        >>> theta = two.unpack(np.array([2.0, -1.0])).ma
        >>> np.abs(np.roots([theta[1], theta[0], 1.0])).round(3).tolist()
        [2.714, 0.484]
        >>> bool(np.abs(two.residuals(np.array([2.0, -1.0]))).max() > 1e50)
        True
    """

    endog: npt.NDArray[np.float64]
    """The untrimmed series, ``(n,)``.

    The recursion reads levels from before the first target observation.
    """
    p: int
    """Autoregressive order."""
    q: int
    """Moving-average order."""
    include_const: bool
    """Whether an intercept is estimated.

    It leads the parameter block when present.
    """

    @property
    def burn(self) -> int:
        """Leading observations the recursion conditions on.

        Returns:
            ``max(p, q)``.
        """
        return max(self.p, self.q)

    @property
    def target(self) -> npt.NDArray[np.float64]:
        """The series past the conditioning block.

        Returns:
            ``endog[burn:]``, a view.
        """
        return self.endog[self.burn :]

    @property
    def n_parameters(self) -> int:
        """Intercept plus both blocks.

        Returns:
            ``include_const + p + q``.
        """
        return int(self.include_const) + self.p + self.q

    def _split(
        self, params: npt.NDArray[np.float64]
    ) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Map search coordinates to an intercept and two natural-scale blocks.

        Args:
            params: ``[const?, psi_ar, psi_ma]`` in unconstrained coordinates.

        Returns:
            The constant (``0.0`` without one), the autoregressive
            coefficients, and the moving-average coefficients, each block
            mapped through the same partial-autocorrelation transform.
        """
        offset = int(self.include_const)
        const = float(params[0]) if self.include_const else 0.0
        ar = _unpack_stationary(np.asarray(params[offset : offset + self.p], dtype=np.float64))
        ma = _unpack_stationary(np.asarray(params[offset + self.p :], dtype=np.float64))
        return const, ar, ma

    def residuals(self, params: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""Run the conditional recursion over the untrimmed series.

        .. math::

           \varepsilon_t = y_t - c - \sum_{i=1}^{p} \phi_i\, y_{t-i}
           - \sum_{j=1}^{q} \theta_j\, \varepsilon_{t-j} ,

        from ``t = burn`` on, with :math:`\varepsilon_t = 0` before it.

        Args:
            params: ``[const?, psi_ar, psi_ma]`` in unconstrained coordinates.

        Returns:
            Residuals for the trimmed sample, length ``len(endog) - burn``.

        Example:
            With no moving-average lags the recursion is a regression on
            lags:

            >>> import numpy as np
            >>> from cultivars_engine._core._reparams import _pack_stationary
            >>> y = np.array([1.0, 2.0, 0.5, 1.5, 1.0])
            >>> layer = _ARMAMean(y, 1, 0, False)
            >>> residuals = layer.residuals(_pack_stationary(np.array([0.5])))
            >>> bool(np.allclose(residuals, y[1:] - 0.5 * y[:-1]))
            True
        """
        const, ar, ma = self._split(params)
        y = self.endog
        n, burn = y.shape[0], self.burn
        eps = np.zeros(n, dtype=np.float64)
        for t in range(burn, n):
            mu = const
            for i in range(self.p):
                mu += ar[i] * y[t - i - 1]
            for j in range(self.q):
                mu += ma[j] * eps[t - j - 1]
            eps[t] = y[t] - mu
        return eps[burn:]

    def start(self) -> npt.NDArray[np.float64]:
        """Least-squares autoregression for the level blocks, zero for the MA.

        A zero moving-average start is deliberate rather than lazy: it places
        the search at an ARMA whose MA polynomial is the identity, which is the
        nested autoregression, so the first optimizer steps improve on a model
        that is already sensible instead of on a random one.

        Returns:
            ``[const?, psi_ar, zeros(q)]`` in search coordinates. Without
            autoregressive lags the constant starts at the mean of the
            target.

        Example:
            The start of an ARMA(1, 1) is the least-squares AR(1), mapped to
            search coordinates, with a moving-average coordinate of zero:

            >>> import numpy as np
            >>> rng = np.random.default_rng(0)
            >>> y = np.zeros(200)
            >>> for t in range(1, 200):
            ...     y[t] = 0.6 * y[t - 1] + rng.standard_normal()
            >>> layer = _ARMAMean(y, 1, 1, True)
            >>> start = layer.start()
            >>> design = np.column_stack([np.ones(199), y[:-1]])
            >>> ols = np.linalg.lstsq(design, y[1:], rcond=None)[0]
            >>> coefficients = layer.unpack(start)
            >>> bool(np.allclose([coefficients.const, coefficients.ar[0]], ols))
            True
            >>> coefficients.ma.tolist()
            [0.0]
        """
        blocks: list[npt.NDArray[np.float64]] = []
        y, burn = self.endog, self.burn
        if self.p:
            design = np.column_stack(
                ([np.ones(y.shape[0] - burn)] if self.include_const else [])
                + [y[burn - i - 1 : y.shape[0] - i - 1] for i in range(self.p)]
            )
            coeffs = _ols(design, y[burn:])[0]
            if self.include_const:
                blocks.append(coeffs[:1])
            blocks.append(_pack_stationary(np.asarray(coeffs[int(self.include_const) :])))
        elif self.include_const:
            blocks.append(np.array([float(np.mean(y[burn:]))]))
        blocks.append(np.zeros(self.q, dtype=np.float64))
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float64)

    def unpack(self, params: npt.NDArray[np.float64]) -> _MeanCoefficients:
        """Report the intercept and both blocks on their natural scale.

        Args:
            params: ``[const?, psi_ar, psi_ma]`` in unconstrained coordinates.

        Returns:
            The constant (``None`` without one) and both coefficient blocks.
        """
        const, ar, ma = self._split(params)
        return _MeanCoefficients(
            const=const if self.include_const else None,
            ar=ar,
            ma=ma,
        )
