# filepath: /src/cultivars_engine/_core/_wavelets.py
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
r"""Wavelet primitives: MODWT pyramid, multiresolution synthesis, Morlet transform.

A spectrum says how much variance sits at each frequency and nothing
about when. A wavelet transform localizes in both: it projects the
series on copies of one short oscillation, stretched to a scale and
shifted to a date. The module holds the two transforms the package
uses. The maximal-overlap discrete wavelet transform filters the
series through a cascade,

.. math::

   \tilde W_{j,t} = \sum_{l=0}^{L-1} \tilde h_l\,
   \tilde V_{j-1,\, t - 2^{j-1} l \bmod T},
   \qquad
   \tilde V_{j,t} = \sum_{l=0}^{L-1} \tilde g_l\,
   \tilde V_{j-1,\, t - 2^{j-1} l \bmod T},

and keeps :math:`T` coefficients at every level (no decimation), which
makes it shift-invariant and lets the details of a multiresolution
analysis line up with the data date by date; its price is redundancy.
Level :math:`j` captures fluctuations with periods of roughly
:math:`2^j` to :math:`2^{j+1}` observations. The continuous Morlet
transform is what cross-wavelet coherence needs: complex, so phase is
available, and smooth in scale.

Two commitments shape the module. First, the boundary is handled by
the simplest rule and then reported rather than hidden. The discrete
transform is periodic, the continuous one pads with zeros, and both
contaminate coefficients near the ends of the sample; the wavelet
variance drops the affected coefficients, and the coherence carries a
cone-of-influence mask and takes its significance levels from dates
outside it. Second, the normalizations are those of the two standard
references, so a number here can be checked against them: filters are
Percival and Walden's tables, rescaled for the maximal-overlap form,
and the Morlet transform uses Torrence and Compo's normalization, in
which squared moduli are comparable across scales.

Layout. :func:`_modwt_filters` supplies the filter pair;
:func:`_modwt` and :func:`_modwt_inverse` are the pyramid and its
inverse; :func:`_modwt_details` is the additive decomposition and
:func:`_modwt_variance` the variance by scale. :func:`_morlet_scales`
and :func:`_morlet_transform` are the continuous transform;
:func:`_wavelet_smooth`, :func:`_wavelet_coherence`,
:func:`_cone_of_influence` and :func:`_coherence_surrogates` build
coherence and its significance from it.

References:
    Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time
    Series Analysis*. Cambridge University Press.

    Torrence, C., & Compo, G. P. (1998). A practical guide to wavelet
    analysis. *Bulletin of the American Meteorological Society*, 79(1),
    61-78.

    Grinsted, A., Moore, J. C., & Jevrejeva, S. (2004). Application of
    the cross wavelet transform and wavelet coherence to geophysical
    time series. *Nonlinear Processes in Geophysics*, 11, 561-566.

Example:
    The three properties the discrete transform is used for: it
    preserves energy, its details and smooth add back to the data, and
    shifting the data shifts the coefficients.

    >>> import numpy as np
    >>> y = np.random.default_rng(0).standard_normal(64)
    >>> W, V = _modwt(y, "la8", 3)
    >>> bool(np.isclose((W**2).sum() + V @ V, y @ y))
    True
    >>> D, S = _modwt_details(W, V, "la8")
    >>> bool(np.allclose(D.sum(axis=0) + S, y))
    True
    >>> shifted, _ = _modwt(np.roll(y, 5), "la8", 3)
    >>> bool(np.allclose(shifted, np.roll(W, 5, axis=1)))
    True
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.signal import lfilter

from ..exceptions import SpecificationError
from ._defaults import _SCALING_FILTERS, _SQRT2

__all__ = [
    "_coherence_surrogates",
    "_cone_of_influence",
    "_modwt",
    "_modwt_details",
    "_modwt_filters",
    "_modwt_inverse",
    "_modwt_variance",
    "_morlet_scales",
    "_morlet_transform",
    "_wavelet_coherence",
    "_wavelet_smooth",
]


def _modwt_filters(wavelet: str) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""MODWT wavelet and scaling filters for a named wavelet.

    The scaling filter :math:`g` is a short low-pass filter taken from
    Percival and Walden's tables, and the wavelet filter is its quadrature
    mirror,

    .. math::

       h_l = (-1)^l\, g_{L-1-l}, \qquad l = 0, \dots, L - 1,

    a high-pass filter of the same width. The maximal-overlap filters are
    both rescaled by :math:`1/\sqrt{2}`,
    :math:`\tilde h = h/\sqrt2` and :math:`\tilde g = g/\sqrt2`, which is
    what makes the undecimated transform preserve energy. They satisfy
    :math:`\sum \tilde h_l = 0`, :math:`\sum \tilde g_l = 1` and
    :math:`\sum \tilde h_l^2 = \sum \tilde g_l^2 = 1/2`.

    Args:
        wavelet: ``"haar"`` (width 2), ``"d4"`` (Daubechies, width 4) or
            ``"la8"`` (least asymmetric, width 8). A wider filter is a
            better band-pass approximation and loses more coefficients to
            the boundary.

    Returns:
        ``(h, g)``: the wavelet filter :math:`\tilde h` and the scaling
        filter :math:`\tilde g`, each ``(L,)``.

    Raises:
        SpecificationError: If the wavelet is unknown.

    See Also:
        * :data:`~cultivars_engine._core._defaults._SCALING_FILTERS` -- the
          table of scaling filters.
        * :func:`_modwt` and :func:`_modwt_inverse` -- which apply them.

    References:
        Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time
        Series Analysis*. Cambridge University Press.

        Daubechies, I. (1992). *Ten Lectures on Wavelets*. SIAM.

    Example:
        The Haar pair is a half-difference and a half-sum; the wider pair
        satisfies the same three identities:

        >>> import numpy as np
        >>> h, g = _modwt_filters("haar")
        >>> h.round(4).tolist(), g.round(4).tolist()
        ([0.5, -0.5], [0.5, 0.5])
        >>> h, g = _modwt_filters("la8")
        >>> [round(float(v), 10) + 0.0 for v in (h.sum(), g.sum(), h @ h, h @ g)]
        [0.0, 1.0, 0.5, 0.0]
        >>> _modwt_filters("db9")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: unknown wavelet 'db9'; choose from ...
    """
    if wavelet not in _SCALING_FILTERS:
        raise SpecificationError(
            f"unknown wavelet {wavelet!r}; choose from {tuple(_SCALING_FILTERS)}."
        )
    g = np.asarray(_SCALING_FILTERS[wavelet], dtype=np.float64)
    length = g.shape[0]
    h = np.array([(-1.0) ** k * g[length - 1 - k] for k in range(length)])
    return h / _SQRT2, g / _SQRT2


def _modwt(
    y: npt.NDArray[np.float64], wavelet: str, levels: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""The MODWT pyramid with periodic boundary treatment.

    Level :math:`j` filters the level :math:`j - 1` scaling coefficients
    with the filters upsampled by :math:`2^{j-1}`, starting from
    :math:`\tilde V_0 = y`:

    .. math::

       \tilde W_{j,t} = \sum_{l=0}^{L-1} \tilde h_l\,
       \tilde V_{j-1,\, t - 2^{j-1} l \bmod T},
       \qquad
       \tilde V_{j,t} = \sum_{l=0}^{L-1} \tilde g_l\,
       \tilde V_{j-1,\, t - 2^{j-1} l \bmod T} .

    The wavelet coefficients at level :math:`j` are changes in averages
    over a scale of :math:`2^{j-1}` observations and respond to periods of
    about :math:`2^j` to :math:`2^{j+1}`; the scaling coefficients left at
    the last level are averages over :math:`2^J` and hold everything
    slower. The transform is an energy decomposition,

    .. math::

       \lVert y \rVert^2 = \sum_{j=1}^{J} \lVert \tilde W_j \rVert^2
       + \lVert \tilde V_J \rVert^2 ,

    and, unlike the decimated transform, it is defined for any sample
    length and commutes with circular shifts of the data.

    Args:
        y: ``(T,)`` series.
        wavelet: ``"haar"``, ``"d4"`` or ``"la8"``.
        levels: Depth :math:`J`.

    Returns:
        ``(W, V)`` with ``W`` of shape ``(J, T)`` -- wavelet coefficients
        by level -- and ``V`` the ``(T,)`` level-:math:`J` scaling
        coefficients.

    Raises:
        SpecificationError: If the wavelet is unknown.

    Note:
        The filters are causal, so a coefficient is dated at the end of
        the window it summarizes and lags the feature that produced it, by
        more at deeper levels; :func:`_modwt_details` removes the lag. The
        series is treated as periodic, so the first
        :math:`(2^j - 1)(L - 1)` coefficients at level :math:`j` mix the
        end of the sample into its start. Nothing limits the depth: past
        :math:`\log_2 T` the filter is longer than the sample and every
        coefficient is boundary-affected.

    See Also:
        * :func:`_modwt_inverse` -- the inverse pyramid.
        * :func:`_modwt_details` -- the additive, date-aligned
          decomposition.
        * :func:`_modwt_variance` -- variance by scale from ``W``.
        * :class:`~cultivars.spectral.wavelets.MODWT` -- the public class.

    References:
        Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time
        Series Analysis*, chapter 5. Cambridge University Press.

    Example:
        For a linear trend the Haar coefficients at the first level are
        half the first difference, except the one that wraps around:

        >>> import numpy as np
        >>> y = np.arange(8.0)
        >>> W, V = _modwt(y, "haar", 1)
        >>> W[0].round(6).tolist()
        [-3.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        >>> W, V = _modwt(y, "haar", 2)
        >>> W.shape, V.shape, bool(np.isclose(V.mean(), y.mean()))
        ((2, 8), (8,), True)
        >>> bool(np.isclose((W**2).sum() + V @ V, y @ y))
        True
    """
    h, g = _modwt_filters(wavelet)
    n = y.shape[0]
    index = np.arange(n)
    details = np.empty((levels, n))
    smooth = y.astype(np.float64)
    for j in range(levels):
        stride = 2**j
        w = np.zeros(n)
        v = np.zeros(n)
        for k, (hk, gk) in enumerate(zip(h, g, strict=True)):
            shifted = smooth[(index - stride * k) % n]
            w += hk * shifted
            v += gk * shifted
        details[j] = w
        smooth = v
    return details, smooth


def _modwt_inverse(
    details: npt.NDArray[np.float64], smooth: npt.NDArray[np.float64], wavelet: str
) -> npt.NDArray[np.float64]:
    r"""Invert the MODWT pyramid.

    Each level is undone by filtering with the same pair run forward in
    time,

    .. math::

       \tilde V_{j-1,t} = \sum_{l=0}^{L-1} \tilde h_l\,
       \tilde W_{j,\, t + 2^{j-1} l \bmod T}
       + \sum_{l=0}^{L-1} \tilde g_l\,
       \tilde V_{j,\, t + 2^{j-1} l \bmod T},

    from the deepest level up to :math:`\tilde V_0 = y`. The
    reconstruction is exact for any sample length, because the squared
    gains of the two filters sum to one at every frequency.

    Args:
        details: ``(J, T)`` wavelet coefficients by level.
        smooth: ``(T,)`` scaling coefficients of the last level.
        wavelet: The wavelet the coefficients were computed with.

    Returns:
        The ``(T,)`` series.

    Raises:
        SpecificationError: If the wavelet is unknown.

    Note:
        Applying the forward filter and then this one is a zero-phase
        operation, which is why a reconstruction from a subset of the
        coefficients is aligned with the data. The wavelet is not recorded
        with the coefficients; inverting with a different one returns a
        series without an error.

    See Also:
        * :func:`_modwt` -- the forward transform.
        * :func:`_modwt_details` -- which inverts one level at a time.

    References:
        Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time
        Series Analysis*, chapter 5. Cambridge University Press.

    Example:
        A sample whose length is not a power of two is recovered exactly:

        >>> import numpy as np
        >>> y = np.sin(np.arange(19.0))
        >>> W, V = _modwt(y, "la8", 2)
        >>> bool(np.allclose(_modwt_inverse(W, V, "la8"), y))
        True
    """
    h, g = _modwt_filters(wavelet)
    n = smooth.shape[0]
    index = np.arange(n)
    current = smooth.astype(np.float64)
    for j in range(details.shape[0] - 1, -1, -1):
        stride = 2**j
        previous = np.zeros(n)
        for k, (hk, gk) in enumerate(zip(h, g, strict=True)):
            positions = (index + stride * k) % n
            previous += hk * details[j][positions] + gk * current[positions]
        current = previous
    return current


def _modwt_details(
    details: npt.NDArray[np.float64], smooth: npt.NDArray[np.float64], wavelet: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Multiresolution analysis: details by level and the final smooth.

    .. math::

       y_t = \sum_{j=1}^{J} D_{j,t} + S_{J,t} .

    Detail :math:`D_j` is the inverse transform with every coefficient but
    :math:`\tilde W_j` set to zero; the smooth :math:`S_J` keeps only
    :math:`\tilde V_J`. Each detail is the part of the series at periods
    of about :math:`2^j` to :math:`2^{j+1}` observations, in the units of
    the data and aligned with it in time, and the smooth is the trend left
    after the last level. This is the additive decomposition a reader
    plots; the coefficients are the one to compute variances from.

    Args:
        details: ``(J, T)`` wavelet coefficients by level.
        smooth: ``(T,)`` scaling coefficients of the last level.
        wavelet: The wavelet the coefficients were computed with.

    Returns:
        ``(D, S)``: the ``(J, T)`` details and the ``(T,)`` smooth, which
        sum to the data.

    Raises:
        SpecificationError: If the wavelet is unknown.

    Note:
        The details add up to the series but their energies do not add up
        to its energy: unlike the coefficients, the components of the
        maximal-overlap analysis are not orthogonal. The details average
        to zero and the smooth carries the sample mean. The cost is
        :math:`J + 1` inverse transforms.

    See Also:
        * :func:`_modwt` -- which supplies the coefficients.
        * :func:`_modwt_inverse` -- applied once per component.
        * :class:`~cultivars.spectral.wavelets.MODWTResult` -- which stores
          both the coefficients and the components.

    References:
        Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time
        Series Analysis*, chapter 5. Cambridge University Press.

    Example:
        The components sum to the data, and an impulse appears in every
        detail at its own date, where its coefficients are delayed:

        >>> import numpy as np
        >>> y = np.sin(np.arange(16.0))
        >>> W, V = _modwt(y, "d4", 3)
        >>> D, S = _modwt_details(W, V, "d4")
        >>> D.shape, bool(np.allclose(D.sum(axis=0) + S, y))
        ((3, 16), True)
        >>> impulse = np.zeros(64)
        >>> impulse[32] = 1.0
        >>> W, V = _modwt(impulse, "la8", 3)
        >>> D, S = _modwt_details(W, V, "la8")
        >>> [int(np.argmax(np.abs(row))) for row in D]
        [32, 32, 32]
        >>> [int(np.argmax(np.abs(row))) for row in W]
        [36, 43, 57]
    """
    levels, n = details.shape
    components = np.empty((levels, n))
    for j in range(levels):
        only = np.zeros_like(details)
        only[j] = details[j]
        components[j] = _modwt_inverse(only, np.zeros(n), wavelet)
    return components, _modwt_inverse(np.zeros_like(details), smooth, wavelet)


def _modwt_variance(
    details: npt.NDArray[np.float64], wavelet: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Unbiased wavelet variance per level, with equivalent degrees of freedom.

    The wavelet variance at level :math:`j` is the variance of the
    coefficients at that level, and the levels decompose the variance of
    the series by scale,
    :math:`\operatorname{var}(y) = \sum_j \nu^2_j`, as a spectrum
    decomposes it by frequency. Coefficients within
    :math:`L_j - 1 = (2^j - 1)(L - 1)` of the start are boundary-affected
    under periodic treatment and are dropped; the variance is the mean
    square of the remainder,

    .. math::

       \hat\nu^2_j = \frac{1}{M_j} \sum_{t = L_j - 1}^{T - 1}
       \tilde W_{j,t}^2,
       \qquad M_j = T - L_j + 1,

    and the equivalent chi-squared degrees of freedom is
    :math:`\eta_3 = \max(M_j / 2^j,\ 1)`, Percival and Walden's
    conservative choice, which assumes only that the spectrum is roughly
    flat within the level's octave.

    Args:
        details: ``(J, T)`` wavelet coefficients by level.
        wavelet: The wavelet they were computed with, which fixes the
            filter width :math:`L`.

    Returns:
        ``(variance, degrees_of_freedom)`` each ``(J,)``; a level with no
        interior coefficient reports ``nan`` and zero degrees of freedom.

    Note:
        Because the wavelet filter differences the data, the estimate is
        well defined for a series with a unit root or a polynomial trend
        of low order, where the sample variance is not. A confidence
        interval follows from
        :math:`\eta\, \hat\nu^2_j / \nu^2_j \sim \chi^2_\eta`.

    See Also:
        * :func:`_modwt` -- which supplies the coefficients.
        * :class:`~cultivars.spectral.wavelets.MODWTResult` -- whose
          ``variance_interval`` reads both outputs.

    References:
        Percival, D. B., & Walden, A. T. (2000). *Wavelet Methods for Time
        Series Analysis*, chapter 8. Cambridge University Press.

        Percival, D. B. (1995). On estimation of the wavelet variance.
        *Biometrika*, 82(3), 619-631.

    Example:
        White noise with unit variance has wavelet variance :math:`2^{-j}`
        at level :math:`j`, so three levels hold seven eighths of it:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> W, _ = _modwt(rng.standard_normal(512), "haar", 3)
        >>> v, nu = _modwt_variance(W, "haar")
        >>> bool(abs(v.sum() - 0.875) < 0.1), nu.round(0).tolist()
        (True, [256.0, 127.0, 63.0])

        With a wide filter and a short sample the deepest level has no
        coefficient clear of the boundary:

        >>> W, _ = _modwt(rng.standard_normal(64), "la8", 4)
        >>> v, nu = _modwt_variance(W, "la8")
        >>> bool(np.isnan(v[3])), float(nu[3])
        (True, 0.0)
    """
    length = len(_SCALING_FILTERS[wavelet])
    levels = details.shape[0]
    variance = np.full(levels, np.nan)
    degrees = np.zeros(levels)
    for j in range(levels):
        boundary = (2 ** (j + 1) - 1) * (length - 1)
        interior = details[j][boundary:]
        count = interior.shape[0]
        if count > 0:
            variance[j] = float(interior @ interior) / count
            degrees[j] = max(count / 2 ** (j + 1), 1.0)
    return variance, degrees


def _morlet_transform(
    y: npt.NDArray[np.float64], scales: npt.NDArray[np.float64], omega0: float
) -> npt.NDArray[np.complex128]:
    r"""Continuous Morlet wavelet transform on given scales, via the FFT.

    The Morlet wavelet is a complex sinusoid under a Gaussian envelope,
    :math:`\psi(\eta) = \pi^{-1/4} e^{i\omega_0 \eta} e^{-\eta^2/2}`. The
    transform is evaluated in the frequency domain,

    .. math::

       W(s, t) = \frac{1}{N} \sum_{k} Y_k\, \hat\psi^{*}(s \omega_k)\,
       e^{i\omega_k t},
       \qquad
       \hat\psi(s\omega) = \pi^{-1/4} \sqrt{2\pi s}\;
       e^{-(s\omega - \omega_0)^2/2} \ \text{ for } \omega > 0,

    with :math:`Y_k` the discrete Fourier transform of the demeaned series
    and :math:`\hat\psi` zero at non-positive frequencies. This is
    Torrence and Compo's normalization, so that :math:`|W|^2` is
    comparable across scales. The modulus at :math:`(s, t)` measures the
    strength of a cycle of scale :math:`s` around date :math:`t`, and the
    argument its phase.

    Args:
        y: ``(T,)`` series, demeaned and zero-padded to the next power of
            two inside.
        scales: ``(S,)`` scales in observations.
        omega0: Morlet centre frequency :math:`\omega_0`; 6 is the standard
            choice, which makes the wavelet approximately admissible.

    Returns:
        ``(S, T)`` complex coefficients.

    Note:
        Scale is not period. A sinusoid of period :math:`P` peaks at the
        scale :math:`s = P (\omega_0 + \sqrt{2 + \omega_0^2}) / (4\pi)`,
        so at :math:`\omega_0 = 6` the Fourier period is about
        :math:`1.033\, s`. Coefficients within :math:`\sqrt2\, s` of either
        end are contaminated by the padding; :func:`_cone_of_influence`
        marks them. Resolution is a fixed trade: fine in time at small
        scales and fine in frequency at large ones.

    See Also:
        * :func:`_morlet_scales` -- the scale grid.
        * :func:`_wavelet_coherence` -- which combines two transforms.
        * :func:`_cone_of_influence` -- the edge mask.

    References:
        Torrence, C., & Compo, G. P. (1998). A practical guide to wavelet
        analysis. *Bulletin of the American Meteorological Society*, 79(1),
        61-78.

    Example:
        A sine of period 16 is strongest at scale 16 of the three offered,
        adding a constant changes nothing, and a cosine leads the sine by a
        quarter cycle:

        >>> import numpy as np
        >>> t = np.arange(256.0)
        >>> scales = np.array([8.0, 16.0, 32.0])
        >>> sine = np.sin(2 * np.pi * t / 16)
        >>> W = _morlet_transform(sine, scales, 6.0)
        >>> W.shape, int(np.argmax(np.abs(W[:, 128])))
        ((3, 256), 1)
        >>> bool(np.allclose(_morlet_transform(sine + 5.0, scales, 6.0), W))
        True
        >>> cosine = _morlet_transform(np.cos(2 * np.pi * t / 16), scales, 6.0)
        >>> round(float(np.angle(cosine[1, 128] / W[1, 128])), 6)
        1.570796
    """
    n = y.shape[0]
    padded = 1 << (n - 1).bit_length()
    transform = np.fft.fft(y - y.mean(), padded)
    omega = 2.0 * np.pi * np.fft.fftfreq(padded)
    out = np.empty((scales.shape[0], n), dtype=np.complex128)
    for i, scale in enumerate(scales):
        daughter = np.where(
            omega > 0.0,
            np.pi**-0.25
            * np.sqrt(2.0 * np.pi * scale)
            * np.exp(-0.5 * (scale * omega - omega0) ** 2),
            0.0,
        )
        out[i] = np.fft.ifft(transform * daughter)[:n]
    return out


def _morlet_scales(nobs: int, *, smallest: float, per_octave: int) -> npt.NDArray[np.float64]:
    r"""Dyadic scale grid up to the sample length.

    .. math::

       s_k = s_0\, 2^{k / n_o}, \qquad
       k = 0, \dots, \bigl\lfloor n_o \log_2(N / s_0) \bigr\rfloor ,

    with :math:`n_o` scales per octave. Scales are spaced evenly in logs
    because the Morlet wavelet has a constant relative bandwidth: a fixed
    number of scales per octave samples every octave equally well.

    Args:
        nobs: The sample length :math:`N`.
        smallest: The smallest scale :math:`s_0` in observations; two is
            the finest a sample can resolve.
        per_octave: Scales per octave :math:`n_o`.

    Returns:
        The scales in increasing order, the last at most ``nobs``.

    Note:
        The largest scales are in the grid for completeness, not because
        the data inform them: a scale above about a third of the sample
        lies entirely inside the cone of influence. A smallest scale above
        the sample length returns an empty grid.

    See Also:
        * :func:`_morlet_transform` -- evaluated on the grid.
        * :data:`~cultivars_engine._core._defaults._SCALES_PER_OCTAVE` --
          the default resolution.

    References:
        Torrence, C., & Compo, G. P. (1998). A practical guide to wavelet
        analysis. *Bulletin of the American Meteorological Society*, 79(1),
        61-78.

    Example:
        >>> _morlet_scales(64, smallest=2.0, per_octave=1).tolist()
        [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
        >>> _morlet_scales(64, smallest=2.0, per_octave=2).round(3)[:4].tolist()
        [2.0, 2.828, 4.0, 5.657]
        >>> _morlet_scales(100, smallest=2.0, per_octave=1).tolist()
        [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    """
    largest = int(np.floor(per_octave * np.log2(nobs / smallest)))
    return smallest * 2.0 ** (np.arange(largest + 1) / per_octave)


def _wavelet_smooth(
    power: npt.NDArray[np.complex128] | npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
    per_octave: int,
) -> npt.NDArray[np.complex128] | npt.NDArray[np.float64]:
    r"""Smooth a wavelet field in time and in scale.

    Coherence computed from unsmoothed transforms is identically one, as
    it is from a raw periodogram, so the cross-wavelet and the two power
    fields are averaged over a neighbourhood first. This is the
    Torrence-Webster smoothing: Gaussian in time per scale, boxcar in
    scale. The time window at scale :math:`s` is
    :math:`\exp(-t^2 / (2 s^2))`, normalized to sum to one, so the
    averaging widens with the scale as the wavelet does; the scale window
    spans :math:`0.6` of an octave, the decorrelation length of the Morlet
    wavelet, both as in Grinsted, Moore and Jevrejeva (2004).

    Args:
        power: ``(S, T)`` field, real or complex.
        scales: ``(S,)`` scales the rows belong to.
        per_octave: Scales per octave of the grid, which converts the
            0.6-octave window into a number of rows.

    Returns:
        The smoothed field, same shape and kind as the input.

    Note:
        The time smoothing is done by FFT on the next power of two, so it
        is circular on the padded length: a sample whose length is a power
        of two wraps end to start, and any other is smoothed against
        zeros. The scale window is ``round(0.6 * per_octave)`` rows, which
        is one row, and so no smoothing across scales, when there are
        fewer than three scales per octave; an even width is centred half
        a row off, and the first and last rows are averaged against zeros.

    See Also:
        * :func:`_wavelet_coherence` -- which smooths numerator and
          denominators with it.

    References:
        Torrence, C., & Webster, P. J. (1999). Interdecadal changes in the
        ENSO-monsoon system. *Journal of Climate*, 12(8), 2679-2690.

        Grinsted, A., Moore, J. C., & Jevrejeva, S. (2004). Application of
        the cross wavelet transform and wavelet coherence to geophysical
        time series. *Nonlinear Processes in Geophysics*, 11, 561-566.

    Example:
        A constant field is unchanged, and an impulse is spread over more
        dates at a larger scale without changing its total:

        >>> import numpy as np
        >>> scales = np.array([2.0, 4.0, 8.0, 16.0])
        >>> smoothed = _wavelet_smooth(np.ones((4, 64)), scales, 1)
        >>> bool(np.allclose(smoothed[:, 32], 1.0, atol=1e-6))
        True
        >>> field = np.zeros((4, 64))
        >>> field[:, 32] = 1.0
        >>> spread = _wavelet_smooth(field, scales, 1)
        >>> bool(np.allclose(spread.sum(axis=1), 1.0))
        True
        >>> bool(np.all(np.diff(spread[:, 32]) < 0))
        True
    """
    n = power.shape[1]
    padded = 1 << (n - 1).bit_length()
    omega = 2.0 * np.pi * np.fft.fftfreq(padded)
    out = np.empty(power.shape, dtype=np.complex128)
    for i, scale in enumerate(scales):
        kernel = np.exp(-0.5 * (scale * omega) ** 2)
        out[i] = np.fft.ifft(np.fft.fft(power[i], padded) * kernel)[:n]
    width = max(1, round(0.6 * per_octave))
    if width > 1:
        kernel_scale = np.ones(width) / width
        for t in range(n):
            out[:, t] = np.convolve(out[:, t], kernel_scale, mode="same")
    if np.isrealobj(power):
        return np.asarray(np.real(out), dtype=np.float64)
    return np.asarray(out, dtype=np.complex128)


def _wavelet_coherence(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
    omega0: float,
    per_octave: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.complex128]]:
    r"""Squared wavelet coherence and phase difference of two series.

    .. math::

       R^2(s, t) = \frac{\bigl|\mathcal{S}\bigl(s^{-1} W_{xy}(s, t)\bigr)
       \bigr|^2}{\mathcal{S}\bigl(s^{-1} |W_x(s, t)|^2\bigr)\;
       \mathcal{S}\bigl(s^{-1} |W_y(s, t)|^2\bigr)},
       \qquad W_{xy} = W_x W_y^{*},

    with :math:`\mathcal{S}` the smoothing of :func:`_wavelet_smooth`; the
    phase difference is the argument of the smoothed cross-wavelet. The
    coherence is a localized squared correlation: how tightly the two
    series move together at scale :math:`s` around date :math:`t`,
    whatever their relative amplitude. It lets a relationship be strong at
    business-cycle scales and absent at short ones, or present in one
    decade and gone in the next.

    Args:
        x: ``(T,)`` first series.
        y: ``(T,)`` second series.
        scales: ``(S,)`` scales in observations.
        omega0: Morlet centre frequency.
        per_octave: Scales per octave of the grid, for the smoothing.

    Returns:
        ``(coherence, phase, cross)`` each ``(S, T)``: the squared
        coherence in :math:`[0, 1]`, the phase in :math:`(-\pi, \pi]` and
        the smoothed complex cross-wavelet.

    Note:
        The phase is that of :math:`W_x W_y^{*}`, so it is positive where
        the first series leads the second and negative where it lags; a
        phase near :math:`\pm\pi` is an anti-phase relation in which lead
        and lag cannot be told apart. Independent series do not have
        coherence near zero: with this much smoothing two white noises
        average about one half, which is why a level is only read against
        :func:`_coherence_surrogates`. The lengths of the two series are
        not compared.

    See Also:
        * :func:`_morlet_transform` and :func:`_wavelet_smooth` -- the two
          steps.
        * :func:`_coherence_surrogates` -- the significance level.
        * :func:`_cone_of_influence` -- the region where the estimate is
          edge-contaminated.
        * :class:`~cultivars.spectral.wavelets.WaveletCoherence` -- the
          public class.

    References:
        Torrence, C., & Compo, G. P. (1998). A practical guide to wavelet
        analysis. *Bulletin of the American Meteorological Society*, 79(1),
        61-78.

        Grinsted, A., Moore, J. C., & Jevrejeva, S. (2004). Application of
        the cross wavelet transform and wavelet coherence to geophysical
        time series. *Nonlinear Processes in Geophysics*, 11, 561-566.

    Example:
        A series is perfectly coherent with a copy of itself advanced by a
        quarter cycle, and the phase reports that the second one leads:

        >>> import numpy as np
        >>> t = np.arange(256.0)
        >>> x = np.sin(2 * np.pi * t / 16)
        >>> ahead = np.sin(2 * np.pi * t / 16 + np.pi / 2)
        >>> scales = np.array([8.0, 16.0, 32.0])
        >>> R2, phase, _ = _wavelet_coherence(x, ahead, scales, 6.0, 1)
        >>> bool(R2[1, 128] > 0.99), round(float(phase[1, 128]), 4)
        (True, -1.5708)

        Two independent noises are far from incoherent by this measure:

        >>> a, b = np.random.default_rng(0).standard_normal((2, 256))
        >>> R2, _, _ = _wavelet_coherence(a, b, scales, 6.0, 1)
        >>> bool(R2[:, 64:192].mean() > 0.3)
        True
    """
    wx = _morlet_transform(x, scales, omega0)
    wy = _morlet_transform(y, scales, omega0)
    inverse = 1.0 / scales[:, None]
    cross = _wavelet_smooth(wx * np.conj(wy) * inverse, scales, per_octave)
    power_x = _wavelet_smooth(np.abs(wx) ** 2 * inverse, scales, per_octave)
    power_y = _wavelet_smooth(np.abs(wy) ** 2 * inverse, scales, per_octave)
    coherence = np.abs(cross) ** 2 / np.maximum(power_x * power_y, 1e-300)
    return (
        np.asarray(np.clip(coherence, 0.0, 1.0), dtype=np.float64),
        np.asarray(np.angle(cross), dtype=np.float64),
        np.asarray(cross, dtype=np.complex128),
    )


def _cone_of_influence(nobs: int, scales: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    r"""Mask of coefficients close enough to an edge to be contaminated.

    A wavelet at scale :math:`s` has an effective half-width of
    :math:`\sqrt{2}\, s`, the e-folding time of the Morlet envelope: the
    distance at which the power of an edge discontinuity has fallen by
    :math:`e^{-2}`. A coefficient nearer than that to either end of the
    sample is computed partly from the zero padding and is biased toward
    zero. The region grows linearly with the scale, which gives the mask
    its cone shape on a scale-by-time plot.

    Args:
        nobs: The sample length :math:`T`.
        scales: ``(S,)`` scales in observations.

    Returns:
        ``(S, T)`` boolean mask, ``True`` where the distance to the nearer
        edge is below :math:`\sqrt{2}\, s`.

    Note:
        A scale above :math:`(T - 1) / (2\sqrt2)` is inside the cone at
        every date.

    See Also:
        * :func:`_morlet_transform` -- whose padding causes the effect.
        * :func:`_coherence_surrogates` -- which pools only dates outside
          the cone.
        * :class:`~cultivars.spectral.wavelets.WaveletCoherenceResult` --
          which carries the mask.

    References:
        Torrence, C., & Compo, G. P. (1998). A practical guide to wavelet
        analysis. *Bulletin of the American Meteorological Society*, 79(1),
        61-78.

    Example:
        >>> import numpy as np
        >>> cone = _cone_of_influence(8, np.array([1.0, 2.0]))
        >>> cone.astype(int).tolist()
        [[1, 1, 0, 0, 0, 0, 1, 1], [1, 1, 1, 0, 0, 1, 1, 1]]
        >>> bool(_cone_of_influence(8, np.array([4.0])).all())
        True
    """
    t = np.arange(nobs, dtype=np.float64)
    distance = np.minimum(t, nobs - 1 - t)
    return np.asarray(distance[None, :] < np.sqrt(2.0) * scales[:, None], dtype=np.bool_)


def _coherence_surrogates(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    scales: npt.NDArray[np.float64],
    omega0: float,
    per_octave: int,
    replications: int,
    alpha: float,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    r"""Significance thresholds for coherence from independent AR(1) surrogates.

    The per-scale :math:`1 - \alpha` quantile of coherence between
    independent AR(1) surrogates. Smoothed coherence between unrelated
    series is far from zero and depends on the scale and on how persistent
    the series are, so there is no useful closed-form null distribution.
    The level is simulated instead. Each series is replaced by a Gaussian
    AR(1) with its own lag-one autocorrelation and variance,

    .. math::

       \tilde x_t = \hat\rho_x\, \tilde x_{t-1} + e_t,
       \qquad e_t \sim \mathcal{N}\bigl(0,\ \hat\sigma_x^2 (1 -
       \hat\rho_x^2)\bigr),

    started from its stationary distribution, as in Grinsted, Moore and
    Jevrejeva (2004); the coherence of the two independent surrogates is
    pooled over dates outside the cone of influence, scale by scale.

    Args:
        x: ``(T,)`` first series.
        y: ``(T,)`` second series.
        scales: ``(S,)`` scales in observations.
        omega0: Morlet centre frequency.
        per_octave: Scales per octave of the grid.
        replications: Surrogate pairs to simulate.
        alpha: The significance level.
        rng: The generator the surrogates are drawn from; it is advanced.

    Returns:
        ``(S,)`` significance thresholds; coherence above the threshold at
        a scale is unlikely under independence. A scale whose cone of
        influence covers every date reports ``nan``.

    Note:
        The test is pointwise. Over a field of many scales and dates a
        share :math:`\alpha` of coefficients exceeds the threshold under
        the null, and in contiguous patches because neighbouring
        coefficients are correlated, so an isolated significant patch is
        weak evidence. The null is an AR(1); a series with long memory or a
        strong seasonal has a different red-noise background and the
        thresholds are then too low at the scales where its spectrum
        exceeds the AR(1) fit. The lag-one autocorrelation is clipped to
        :math:`\pm 0.99`. The cost is ``replications`` coherence
        computations.

    See Also:
        * :func:`_wavelet_coherence` -- the statistic simulated.
        * :func:`_cone_of_influence` -- the dates excluded.
        * :data:`~cultivars_engine._core._defaults._COHERENCE_SURROGATES`
          -- the default number of pairs.
        * :class:`~cultivars.spectral.wavelets.WaveletCoherenceResult` --
          whose ``significant`` compares coherence with the thresholds.

    References:
        Grinsted, A., Moore, J. C., & Jevrejeva, S. (2004). Application of
        the cross wavelet transform and wavelet coherence to geophysical
        time series. *Nonlinear Processes in Geophysics*, 11, 561-566.

    Example:
        The five percent thresholds for two noises are high, and a scale
        with no date outside the cone has none:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x, y = rng.standard_normal((2, 128))
        >>> scales = np.array([4.0, 8.0, 64.0])
        >>> level = _coherence_surrogates(x, y, scales, 6.0, 1, 20, 0.05, rng)
        >>> level.shape, bool(np.all((level[:2] > 0.3) & (level[:2] < 1.0)))
        ((3,), True)
        >>> bool(np.isnan(level[2]))
        True
    """
    n = x.shape[0]
    inside = ~_cone_of_influence(n, scales)
    pooled: list[list[float]] = [[] for _ in scales]

    def surrogate(series: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """A stationary Gaussian AR(1) path with the autocorrelation and variance of a series."""
        centred = series - series.mean()
        rho = float(centred[1:] @ centred[:-1] / (centred @ centred))
        rho = float(np.clip(rho, -0.99, 0.99))
        shocks = rng.standard_normal(n) * np.sqrt(centred.var() * (1.0 - rho**2))
        start = rng.standard_normal() * np.sqrt(centred.var())
        path, _ = lfilter([1.0], [1.0, -rho], shocks, zi=np.array([rho * start]))
        return np.asarray(path, dtype=np.float64)

    for _ in range(replications):
        coherence, _, _ = _wavelet_coherence(surrogate(x), surrogate(y), scales, omega0, per_octave)
        for s in range(scales.shape[0]):
            pooled[s].extend(coherence[s, inside[s]].tolist())
    return np.asarray(
        [float(np.quantile(values, 1.0 - alpha)) if values else np.nan for values in pooled]
    )
