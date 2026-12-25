# filepath: /src/cultivars_engine/_core/_reparams.py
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

r"""Unconstrained reparameterizations: stationary lags, positive scales, unit-interval weights.

Optimizers work on the real line; the parameters of a time series model
do not. A variance is positive, a mixing weight lies between zero and
one, and the coefficients of a stationary autoregression lie in a region
with a curved boundary that no box constraint describes. This module
holds the maps that let an unconstrained search cover exactly the
admissible set. For the autoregression the map is Monahan's: any vector
:math:`\psi \in \mathbb{R}^p` is sent through

.. math::

   r_k = \tanh \psi_k, \qquad
   \phi_{k,k} = r_k, \qquad
   \phi_{k,j} = \phi_{k-1,j} - r_k\, \phi_{k-1,k-j}
   \quad (j = 1, \dots, k - 1),

to partial autocorrelations :math:`r_k \in (-1, 1)` and, by the
Durbin-Levinson recursion, to coefficients
:math:`\phi_j = \phi_{p,j}` that are stationary by construction. The
correspondence between stationary coefficient vectors and partial
autocorrelations in the open cube is one-to-one, so nothing admissible
is lost and nothing inadmissible is reachable: the optimizer never
proposes an explosive parameter vector, and no penalty term is needed.
The scalar maps are the softplus, :math:`\ln(1 + e^x)`, onto the
positive half-line and the logistic function onto the unit interval.

Two commitments shape the module. First, every map comes with the
inverse the caller needs: a model starts its search from estimates in
the natural parameters, packs them, optimizes, and unpacks at every
evaluation, so the pair must round-trip. Second, the maps are total.
They accept any real input and return a finite value in range, with the
clipping that makes that true stated where it happens; the price is
that the round trip is exact only away from the boundary, which is
where an estimate should not be anyway.

Layout. :func:`_unpack_stationary` and :func:`_pack_stationary` are the
pair the objectives use, built on :func:`_pacf_to_coeffs` and
:func:`_coeffs_to_pacf`. :func:`_softplus` and :func:`_inv_softplus`
are the positive pair and :func:`_sigmoid` the unit-interval map. The
clip applied before the inverse hyperbolic tangent is
:data:`~cultivars_engine._core._defaults._PACF_CLIP`.

References:
    Monahan, J. F. (1984). A note on enforcing stationarity in ARMA
    models. *Biometrika*, 71(2), 403-404.

    Barndorff-Nielsen, O., & Schou, G. (1973). On the parametrization of
    autoregressive models by partial autocorrelations. *Journal of
    Multivariate Analysis*, 3(4), 408-419.

    Durbin, J. (1960). The fitting of time-series models. *Revue de
    l'Institut International de Statistique*, 28(3), 233-244.

Example:
    Arbitrary real vectors unpack to stationary coefficients, and the
    pair round-trips:

    >>> import numpy as np
    >>> from cultivars_engine._core._matrices import _companion_spectral_radius
    >>> rng = np.random.default_rng(0)
    >>> radii = []
    >>> for _ in range(200):
    ...     phi = _unpack_stationary(rng.standard_normal(4))
    ...     radii.append(_companion_spectral_radius(phi.reshape(-1, 1, 1)))
    >>> bool(max(radii) < 1.0)
    True
    >>> phi = np.array([0.5, -0.3])
    >>> bool(np.allclose(_unpack_stationary(_pack_stationary(phi)), phi))
    True
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._defaults import _PACF_CLIP

__all__ = [
    "_coeffs_to_pacf",
    "_inv_softplus",
    "_pacf_to_coeffs",
    "_pack_stationary",
    "_sigmoid",
    "_softplus",
    "_unpack_stationary",
]


def _pacf_to_coeffs(pacf: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Map partial autocorrelations to AR coefficients by Durbin-Levinson.

    Starting from an empty model, each partial autocorrelation
    :math:`r_k` extends an AR(k - 1) to an AR(k):

    .. math::

       \phi_{k,k} = r_k, \qquad
       \phi_{k,j} = \phi_{k-1,j} - r_k\, \phi_{k-1,k-j},
       \quad j = 1, \dots, k - 1 .

    The coefficients returned are :math:`\phi_{p,1}, \dots, \phi_{p,p}`.
    The polynomial :math:`1 - \sum_j \phi_j z^j` has all its roots outside
    the unit circle if and only if every :math:`\lvert r_k \rvert < 1`,
    which is what makes the partial autocorrelations a constraint-free
    coordinate system for the stationary region.

    Args:
        pacf: ``(p,)`` partial autocorrelations :math:`r_1, \dots, r_p`,
            each in :math:`(-1, 1)`.

    Returns:
        The ``(p,)`` implied AR coefficients :math:`\phi_1, \dots, \phi_p`.
        The last one equals the last partial autocorrelation.

    Note:
        The range is not checked. A value on the boundary gives a
        polynomial with a root on the unit circle and a value outside it a
        non-stationary one. The recursion costs :math:`O(p^2)`.

    See Also:
        * :func:`_coeffs_to_pacf` -- the inverse recursion.
        * :func:`_unpack_stationary` -- this map composed with the
          hyperbolic tangent.

    References:
        Barndorff-Nielsen, O., & Schou, G. (1973). On the parametrization of
        autoregressive models by partial autocorrelations. *Journal of
        Multivariate Analysis*, 3(4), 408-419.

        Durbin, J. (1960). The fitting of time-series models. *Revue de
        l'Institut International de Statistique*, 28(3), 233-244.

    Example:
        For two lags the recursion gives :math:`\phi_1 = r_1 (1 - r_2)` and
        :math:`\phi_2 = r_2`:

        >>> import numpy as np
        >>> _pacf_to_coeffs(np.array([0.5, -0.3])).round(4).tolist()
        [0.65, -0.3]
        >>> bool(np.isclose(0.5 * (1.0 + 0.3), 0.65))
        True
        >>> _pacf_to_coeffs(np.array([0.9])).tolist()
        [0.9]
    """
    p = pacf.shape[0]
    out = np.zeros(p, dtype=np.float64)
    for k in range(p):
        r = pacf[k]
        updated = out.copy()
        updated[k] = r
        for j in range(k):
            updated[j] = out[j] - r * out[k - 1 - j]
        out = updated
    return out


def _coeffs_to_pacf(coeffs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Map AR coefficients back to partial autocorrelations.

    The Durbin-Levinson recursion run backwards. The last coefficient of an
    AR(k) is its :math:`k`-th partial autocorrelation, and the AR(k - 1)
    it was built from is recovered by

    .. math::

       r_k = \phi_{k,k}, \qquad
       \phi_{k-1,j} = \frac{\phi_{k,j} + r_k\, \phi_{k,k-j}}{1 - r_k^2},
       \quad j = 1, \dots, k - 1,

    repeated from :math:`k = p` down to one.

    Args:
        coeffs: ``(p,)`` AR coefficients :math:`\phi_1, \dots, \phi_p`.

    Returns:
        The ``(p,)`` implied partial autocorrelations. For stationary
        coefficients every entry lies in :math:`(-1, 1)`.

    Note:
        The input is not required to be stationary. A partial
        autocorrelation of modulus one makes the denominator zero; it is
        replaced by :math:`10^{-12}`, so the recursion continues with very
        large lower-order values instead of dividing by zero. The output
        then signals non-stationarity by leaving the open interval.

    See Also:
        * :func:`_pacf_to_coeffs` -- the forward recursion.
        * :func:`_pack_stationary` -- this map composed with the inverse
          hyperbolic tangent.

    References:
        Monahan, J. F. (1984). A note on enforcing stationarity in ARMA
        models. *Biometrika*, 71(2), 403-404.

    Example:
        The two recursions are inverses, and a non-stationary AR(1) shows
        as a partial autocorrelation outside the unit interval:

        >>> import numpy as np
        >>> _coeffs_to_pacf(np.array([0.65, -0.3])).round(4).tolist()
        [0.5, -0.3]
        >>> pacf = np.array([0.4, -0.7, 0.2, 0.6])
        >>> bool(np.allclose(_coeffs_to_pacf(_pacf_to_coeffs(pacf)), pacf))
        True
        >>> _coeffs_to_pacf(np.array([1.5])).tolist()
        [1.5]
    """
    p = coeffs.shape[0]
    work = np.asarray(coeffs, dtype=np.float64).copy()
    pacf = np.zeros(p, dtype=np.float64)
    for k in range(p - 1, -1, -1):
        r = work[k]
        pacf[k] = r
        if k > 0:
            denom = 1.0 - r * r
            if abs(denom) < 1e-12:
                denom = 1e-12
            previous = np.empty(k, dtype=np.float64)
            for j in range(k):
                previous[j] = (work[j] + r * work[k - 1 - j]) / denom
            work[:k] = previous
    return pacf


def _pack_stationary(coeffs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Map stationary AR coefficients to unconstrained optimizer coordinates.

    The inverse of :func:`_unpack_stationary`:

    .. math::

       \psi_k = \operatorname{artanh}(r_k),

    with :math:`r_k` the partial autocorrelations of the coefficients. It
    is how a model turns its starting values, estimated in the natural
    parameters, into the point the optimizer starts from.

    Args:
        coeffs: ``(p,)`` stationary AR coefficients; may be empty.

    Returns:
        The ``(p,)`` unconstrained values :math:`\psi`.

    Note:
        The partial autocorrelations are clipped to
        :math:`\pm`:data:`~cultivars_engine._core._defaults._PACF_CLIP`
        before the transform, so the result is always finite. A starting
        value on or beyond the boundary of the stationary region is thereby
        moved inside it, and for such input the round trip through
        :func:`_unpack_stationary` returns the clipped coefficients, not
        the original ones.

    See Also:
        * :func:`_unpack_stationary` -- the forward map.
        * :func:`_coeffs_to_pacf` -- the recursion underneath.
        * :class:`~cultivars_engine._internals._models._AutoRegressionModel`
          and :class:`~cultivars_engine._internals._models._BoxJenkinsModel`
          -- which pack their starting values with it.

    References:
        Monahan, J. F. (1984). A note on enforcing stationarity in ARMA
        models. *Biometrika*, 71(2), 403-404.

    Example:
        A stationary vector round-trips, and one outside the region is
        pulled back to the clip:

        >>> import numpy as np
        >>> phi = np.array([0.65, -0.3])
        >>> psi = _pack_stationary(phi)
        >>> bool(np.allclose(psi, np.arctanh([0.5, -0.3])))
        True
        >>> bool(np.allclose(_unpack_stationary(psi), phi))
        True
        >>> _unpack_stationary(_pack_stationary(np.array([1.5]))).round(6).tolist()
        [0.999]
        >>> _pack_stationary(np.zeros(0)).shape
        (0,)
    """
    if coeffs.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.arctanh(np.clip(_coeffs_to_pacf(coeffs), -_PACF_CLIP, _PACF_CLIP))


def _unpack_stationary(psi: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Map unconstrained optimizer coordinates to stationary AR coefficients.

    The composition

    .. math::

       \psi \;\mapsto\; r = \tanh \psi \;\mapsto\; \phi,

    with the second arrow the Durbin-Levinson recursion of
    :func:`_pacf_to_coeffs`. Every real vector lands in the stationary
    region and every stationary coefficient vector is reached, so an
    optimizer that moves freely in :math:`\psi` searches exactly the
    admissible autoregressions. The same map applied to a moving-average
    block, with the sign convention handled by the caller, enforces
    invertibility.

    Args:
        psi: ``(p,)`` unconstrained values; may be empty.

    Returns:
        The ``(p,)`` AR coefficients, stationary by construction.

    Note:
        In floating point the hyperbolic tangent rounds to exactly one for
        :math:`\lvert \psi_k \rvert` beyond about 19, and the result then
        has a root on the unit circle, not inside it. An optimizer reaches
        such values only when the likelihood keeps improving toward a unit
        root, which is itself the diagnosis.

    See Also:
        * :func:`_pack_stationary` -- the inverse, for starting values.
        * :func:`_pacf_to_coeffs` -- the recursion underneath.
        * :class:`~cultivars_engine._internals._objectives._BoxJenkinsObjective`
          and
          :class:`~cultivars_engine._internals._objectives._AutoRegressionObjective`
          -- which unpack at every likelihood evaluation.

    References:
        Monahan, J. F. (1984). A note on enforcing stationarity in ARMA
        models. *Biometrika*, 71(2), 403-404.

    Example:
        Any real vector gives a stationary polynomial, however large its
        entries:

        >>> import numpy as np
        >>> from cultivars_engine._core._matrices import _companion_spectral_radius
        >>> phi = _unpack_stationary(np.array([3.0, -2.0, 4.0]))
        >>> bool(_companion_spectral_radius(phi.reshape(-1, 1, 1)) < 1.0)
        True
        >>> phi = np.array([0.5, -0.3])
        >>> bool(np.allclose(_unpack_stationary(_pack_stationary(phi)), phi))
        True
        >>> _unpack_stationary(np.zeros(2)).tolist()
        [0.0, 0.0]
    """
    if psi.size == 0:
        return np.zeros(0, dtype=np.float64)
    return _pacf_to_coeffs(np.tanh(psi))


def _softplus(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Map the real line to the positive half-line, overflow-safe.

    The softplus function,

    .. math::

       \operatorname{softplus}(x) = \ln(1 + e^{x}),

    is smooth, strictly increasing and strictly positive. It behaves like
    :math:`e^x` for very negative :math:`x` and like :math:`x` for large
    positive :math:`x`, so unlike the exponential it does not turn a
    moderate step of the optimizer into an enormous variance. It is
    computed as ``logaddexp(0, x)``, which never forms :math:`e^x`.

    Args:
        x: Unconstrained real values, any shape.

    Returns:
        The positive values, same shape.

    Note:
        Below about :math:`-745` the result underflows to exactly zero, so
        strict positivity holds only above that.

    See Also:
        * :func:`_inv_softplus` -- the inverse, for starting values.
        * :class:`~cultivars_engine._internals._objectives._ConditionalVarianceObjective`
          -- which maps its variance coefficients through it.

    Example:
        >>> import numpy as np
        >>> _softplus(np.array([0.0])).round(6).tolist()
        [0.693147]
        >>> values = _softplus(np.array([-30.0, 30.0, 800.0]))
        >>> bool(0.0 < values[0] < 1e-12), values[1:].round(6).tolist()
        (True, [30.0, 800.0])
    """
    return np.logaddexp(0.0, x)


def _inv_softplus(x: float) -> float:
    r"""Inverse of :func:`_softplus`, for constructing starting values.

    .. math::

       \operatorname{softplus}^{-1}(y) = \ln(e^{y} - 1), \qquad y > 0 .

    A model that parameterizes a positive coefficient through the softplus
    needs the unconstrained value at which the search should start; this
    converts a starting coefficient into it.

    Args:
        x: A strictly positive value, the constrained coefficient.

    Returns:
        The real number whose softplus is ``x``.

    Note:
        The domain is not checked and the function is not overflow-safe in
        the way its forward map is. Zero returns minus infinity, a negative
        value returns ``nan``, and a value above about 709 overflows to
        infinity, each with a NumPy warning and no exception. Starting
        values for variance coefficients are far from all three.

    See Also:
        * :func:`_softplus` -- the forward map.
        * :class:`~cultivars_engine._internals._models._ShortMemoryVarianceModel`
          -- which packs its starting coefficients with it.

    Example:
        >>> import numpy as np
        >>> start = _inv_softplus(0.05)
        >>> round(start, 6), bool(np.isclose(_softplus(np.array([start]))[0], 0.05))
        (-2.970628, True)
    """
    return float(np.log(np.expm1(x)))


def _sigmoid(x: float) -> float:
    r"""Map the real line to the unit interval.

    The logistic function,

    .. math::

       \sigma(x) = \frac{1}{1 + e^{-x}},

    is the map used for a parameter that is a share or a probability-like
    weight: a fractional integration order scaled into its admissible
    interval, a damping factor, a bounded structural parameter.

    Args:
        x: An unconstrained real value.

    Returns:
        The value in :math:`(0, 1)`, as a Python float.

    Note:
        The result rounds to exactly one for ``x`` above about 37 and to
        exactly zero below about :math:`-745`; below about :math:`-709` the
        exponential overflows first, with a NumPy warning, and the value
        returned is still the correct limit of zero.

    See Also:
        * :func:`_softplus` -- the map onto the positive half-line.
        * :class:`~cultivars_engine._internals._objectives._FractionalVarianceObjective`
          and
          :class:`~cultivars_engine._internals._objectives._StructuralObjective`
          -- which bound parameters with it.

    Example:
        >>> _sigmoid(0.0)
        0.5
        >>> round(_sigmoid(2.0) + _sigmoid(-2.0), 12)
        1.0
        >>> _sigmoid(40.0)
        1.0
    """
    return float(1.0 / (1.0 + np.exp(-x)))
