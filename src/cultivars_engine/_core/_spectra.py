# filepath: /src/cultivars_engine/_core/_spectra.py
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

r"""Frequency-domain primitives: grids, transfer functions, spectral estimates.

Stated once so no two frequency-domain consumers can disagree about a
convention. A stationary process with moving-average representation
:math:`y_t = \Psi(L) u_t` has the spectral density matrix

.. math::

   f(\omega) = \frac{1}{2\pi}\, \Psi(e^{-i\omega})\, \Sigma_u\,
   \Psi(e^{-i\omega})^{*},
   \qquad
   \Gamma(0) = \int_{-\pi}^{\pi} f(\omega)\, d\omega ,

and the module computes it two ways: in closed form from a fitted
model's coefficients, and by smoothing the periodogram of the data. It
also holds the frequency grids both read, and the closed-form weights
and penalties of the filters in :mod:`cultivars.spectral`.

Two commitments shape the module. First, the conventions are fixed
here and nowhere else: frequencies live on :math:`[0, \pi]` in radians
per observation (the process is real, so the negative half-circle is
the conjugate mirror and reporting it would be decoration); the
transfer function uses :math:`e^{-i\omega l}` for lag :math:`l`; and
the spectral density carries the :math:`1/(2\pi)` normalization, so
integrating it over :math:`[-\pi, \pi]` -- twice its real part over
:math:`[0, \pi]` -- returns the autocovariance at lag zero. The
parametric and the nonparametric estimates obey the same
normalization, so the two can be drawn on one axis. Second, the two
kinds of function are kept apart and labelled. The parametric ones are
closed-form maps from ``(coefficients, sigma_u)`` and never touch
data, so a number from them is a statement about the fitted model; the
nonparametric ones take data that the caller has already demeaned or
detrended, and return their equivalent degrees of freedom with the
estimate so an interval can be attached.

Layout. :func:`_frequency_grid`, :func:`_fourier_frequencies` and
:func:`_seasonal_frequencies` are the grids. :func:`_transfer_function`,
:func:`_spectral_matrix`, :func:`_pairwise_measure` and
:func:`_fractional_spectrum` are parametric. :func:`_cross_periodogram`
is the raw estimate that :func:`_daniell_density`,
:func:`_multitaper_density` and :func:`_welch_density` smooth.
:func:`_ideal_weights`, :func:`_butterworth_penalty` and
:func:`_penalty_cutoff_period` are filter constants.

References:
    Hamilton, J. D. (1994). *Time Series Analysis*, chapter 6. Princeton
    University Press.

    Percival, D. B., & Walden, A. T. (1993). *Spectral Analysis for
    Physical Applications*. Cambridge University Press.

    Geweke, J. (1982). Measurement of linear dependence and feedback
    between multiple time series. *Journal of the American Statistical
    Association*, 77(378), 304-313.

Example:
    The normalization, checked both ways on an AR(1) with coefficient
    one half: twice the integral of the model's density over
    :math:`[0, \pi]` is the model's variance :math:`4/3`, and twice the
    integral of a periodogram is the sample variance.

    >>> import numpy as np
    >>> grid = _frequency_grid(2001)
    >>> transfer = _transfer_function(np.array([[[0.5]]]), grid)
    >>> density = _spectral_matrix(transfer, np.array([[1.0]]))[:, 0, 0].real
    >>> bool(abs(2.0 * np.trapezoid(density, grid) - 4.0 / 3.0) < 1e-6)
    True
    >>> x = np.random.default_rng(0).standard_normal((400, 1))
    >>> x = x - x.mean()
    >>> raw = _cross_periodogram(x)[:, 0, 0].real
    >>> step = 2.0 * np.pi / 400
    >>> bool(np.isclose(step * (2.0 * raw[1:-1].sum() + raw[0] + raw[-1]), x.var()))
    True
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..exceptions import NumericalError, SpecificationError

__all__ = [
    "_butterworth_penalty",
    "_cross_periodogram",
    "_daniell_density",
    "_fourier_frequencies",
    "_fractional_spectrum",
    "_frequency_grid",
    "_ideal_weights",
    "_multitaper_density",
    "_pairwise_measure",
    "_penalty_cutoff_period",
    "_seasonal_frequencies",
    "_spectral_matrix",
    "_transfer_function",
    "_welch_density",
]


def _seasonal_frequencies(period: int) -> tuple[float, ...]:
    r"""Harmonic seasonal frequencies strictly between zero and Nyquist.

    .. math::

       \theta_k = \frac{2\pi k}{s}, \qquad k = 1, \dots, \frac{s}{2} - 1,

    for a seasonal period :math:`s`. A seasonal pattern of period
    :math:`s` is a sum of cycles at the harmonics of :math:`2\pi/s`; each
    of these frequencies carries a cosine and a sine, that is, a complex
    conjugate pair of roots of :math:`1 - L^s`. The two real roots, at
    frequency zero and at the Nyquist frequency :math:`\pi`, are not
    included, because every consumer treats them separately.

    Args:
        period: The seasonal period :math:`s`, even.

    Returns:
        The frequencies in increasing order, ``s / 2 - 1`` of them: one for
        quarterly data, five for monthly.

    Note:
        The count is right for an even period only. For an odd period the
        highest harmonic, :math:`k = (s - 1)/2`, is omitted, and there is
        no Nyquist root for the callers to add in its place. The seasonal
        tests therefore refuse an odd period before they reach this
        function, in
        :func:`~cultivars_engine._core._validators._validate_seasonal`.

    See Also:
        * :func:`~cultivars_engine._core._estimators._hegy_regressors` and
          :func:`~cultivars_engine._core._estimators._seasonal_trig_columns`
          -- which build a regressor pair per frequency.
        * :func:`~cultivars_engine._core._converters._frequency_labels` --
          the names the results print for them.
        * :func:`_fourier_frequencies` -- the grid of a periodogram.

    Example:
        Quarterly data have one harmonic pair, at a quarter of a cycle per
        observation; monthly data have five:

        >>> import numpy as np
        >>> np.round(_seasonal_frequencies(4), 4)
        array([1.5708])
        >>> len(_seasonal_frequencies(12))
        5
        >>> bool(np.allclose(_seasonal_frequencies(12), np.pi * np.arange(1, 6) / 6))
        True
    """
    return tuple(2.0 * np.pi * k / period for k in range(1, period // 2))


def _frequency_grid(n_frequencies: int) -> npt.NDArray[np.float64]:
    r"""An inclusive uniform grid on :math:`[0, \pi]`.

    The grid a parametric spectrum is evaluated on. Because the density is
    a closed-form function of frequency, the grid is a plotting and
    integration choice, not an estimation one, and it can be as fine as
    the caller likes. Both endpoints are included so that the long-run
    behaviour at zero and the Nyquist behaviour at :math:`\pi` are on it.

    Args:
        n_frequencies: Grid points, at least two; both endpoints included.

    Returns:
        A ``(n_frequencies,)`` array from :math:`0` to :math:`\pi`.

    Raises:
        SpecificationError: If fewer than two points are asked for.

    See Also:
        * :func:`_fourier_frequencies` -- the grid a periodogram lives on,
          fixed by the sample length.
        * :func:`_transfer_function` -- evaluated on this grid.
        * :class:`~cultivars.spectral.density.SpectralDensity` -- the
          public view that asks for it.

    Example:
        >>> import numpy as np
        >>> grid = _frequency_grid(5)
        >>> bool(grid[0] == 0.0 and abs(grid[-1] - np.pi) < 1e-15)
        True
        >>> bool(np.allclose(np.diff(grid), np.pi / 4))
        True
        >>> _frequency_grid(1)
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: n_frequencies must be at least 2; got 1.
    """
    if n_frequencies < 2:
        raise SpecificationError(f"n_frequencies must be at least 2; got {n_frequencies}.")
    return np.linspace(0.0, np.pi, n_frequencies)


def _transfer_function(
    coefficients: npt.NDArray[np.float64], frequencies: npt.NDArray[np.float64]
) -> npt.NDArray[np.complex128]:
    r"""The moving-average transfer function of a lag stack.

    .. math::

       \Psi(\omega) = \Bigl[I - \sum_{l=1}^{p} A_l\, e^{-i\omega l}
       \Bigr]^{-1},

    the frequency response mapping innovations to observables: the
    infinite moving-average polynomial :math:`\Psi(L) = A(L)^{-1}`
    evaluated on the unit circle. At frequency zero it is the long-run
    multiplier :math:`(I - A_1 - \cdots - A_p)^{-1}`. A (near) unit root
    makes the lag polynomial (near) singular at frequency zero, in which
    case the transfer function is legitimately enormous there -- that is
    the model speaking, not an error -- and only an exactly singular solve
    raises.

    Args:
        coefficients: The ``(p, k, k)`` lag stack :math:`A_1, \dots, A_p`.
        frequencies: Radian frequencies, shape ``(n,)``.

    Returns:
        A ``(n, k, k)`` complex array.

    Raises:
        SpecificationError: If ``coefficients`` is not a ``(p, k, k)``
            stack.
        NumericalError: If the lag polynomial is exactly singular at some
            frequency.

    Note:
        Stationarity is not checked. For an explosive system the inverse
        exists on the unit circle and is returned, but it is the response
        of the non-causal stationary solution, not of the process the
        coefficients were estimated on. An empty stack, ``p = 0``, gives
        the identity at every frequency.

    See Also:
        * :func:`_spectral_matrix` -- the density built from it.
        * :func:`_pairwise_measure` -- frequency-domain causality from it.
        * :func:`~cultivars_engine._core._matrices._long_run_matrix` -- the
          value at frequency zero.
        * :class:`~cultivars.spectral.density.SpectralDensity` and
          :class:`~cultivars.spectral.causality.SpectralCausality` -- the
          public views.

    Example:
        An AR(1) with coefficient one half amplifies the lowest frequency
        by two and damps the highest to two thirds:

        >>> import numpy as np
        >>> ends = np.array([0.0, np.pi])
        >>> _transfer_function(np.array([[[0.5]]]), ends)[:, 0, 0].real.round(4).tolist()
        [2.0, 0.6667]

        Near a unit root the response at zero is large and finite; at an
        exact one it is refused:

        >>> near = _transfer_function(np.array([[[0.999]]]), ends)
        >>> round(float(abs(near[0, 0, 0])))
        1000
        >>> _transfer_function(np.array([[[1.0]]]), ends)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the lag polynomial is exactly singular ...
    """
    order = int(coefficients.shape[0])
    k = int(coefficients.shape[-1]) if coefficients.ndim == 3 else 0
    if coefficients.ndim != 3 or coefficients.shape != (order, k, k):
        raise SpecificationError(
            f"coefficients must be a (p, k, k) lag stack; got shape {coefficients.shape}."
        )
    n = int(frequencies.shape[0])
    polynomial = np.tile(np.eye(k, dtype=np.complex128), (n, 1, 1))
    for lag in range(1, order + 1):
        phase = np.exp(-1j * frequencies * lag)
        polynomial -= phase[:, None, None] * coefficients[lag - 1]
    try:
        return np.asarray(np.linalg.inv(polynomial), dtype=np.complex128)
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the lag polynomial is exactly singular at some frequency; the "
            "system has an exact unit root there and no spectral density."
        ) from error


def _spectral_matrix(
    transfer: npt.NDArray[np.complex128], sigma_u: npt.NDArray[np.float64]
) -> npt.NDArray[np.complex128]:
    r"""The spectral density matrix of a fitted linear system.

    .. math::

       f(\omega) = \frac{1}{2\pi}\, \Psi(\omega)\, \Sigma_u\,
       \Psi(\omega)^{*} .

    The diagonal is the power spectrum of each variable: how its variance
    is distributed over frequency. The off-diagonal is the cross-spectrum,
    whose modulus gives the coherence and whose argument gives the phase
    lead of one variable over another. The matrix is Hermitian at every
    frequency by construction, and verified rather than assumed, because a
    broken Hermitian symmetry upstream would silently corrupt every
    coherence and causality number built on top.

    Args:
        transfer: ``(n, k, k)`` transfer function values.
        sigma_u: ``(k, k)`` innovation covariance, symmetric.

    Returns:
        A ``(n, k, k)`` complex Hermitian array.

    Raises:
        NumericalError: If the result loses Hermitian symmetry, by more
            than ``1e-8`` relative to its largest entry. An asymmetric
            ``sigma_u`` is the usual cause.

    Note:
        Positive semi-definiteness of ``sigma_u`` is not checked; a
        covariance that is symmetric and indefinite passes and gives a
        density with a negative diagonal somewhere.

    See Also:
        * :func:`_transfer_function` -- the first argument.
        * :func:`_cross_periodogram` -- the nonparametric counterpart, in
          the same normalization.
        * :class:`~cultivars.spectral.density.SpectralDensityResult` --
          which derives coherence, gain and phase from it.

    References:
        Hamilton, J. D. (1994). *Time Series Analysis*, chapter 10.
        Princeton University Press.

    Example:
        A bivariate VAR(1): twice the integral of the real part over
        :math:`[0, \pi]` is the unconditional covariance, the solution of
        :math:`\Gamma = A \Gamma A^\top + \Sigma_u`.

        >>> import numpy as np
        >>> A = np.array([[0.5, 0.1], [0.0, 0.3]])
        >>> sigma_u = np.array([[1.0, 0.3], [0.3, 2.0]])
        >>> grid = _frequency_grid(2001)
        >>> density = _spectral_matrix(_transfer_function(A[None], grid), sigma_u)
        >>> gamma = 2.0 * np.trapezoid(density.real, grid, axis=0)
        >>> bool(np.allclose(gamma, A @ gamma @ A.T + sigma_u, atol=1e-5))
        True
        >>> skewed = np.array([[1.0, 0.9], [0.0, 2.0]])
        >>> _spectral_matrix(_transfer_function(A[None], grid), skewed)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the spectral density lost Hermitian symmetry...
    """
    density = np.asarray(
        transfer @ sigma_u @ np.conj(np.swapaxes(transfer, -1, -2)) / (2.0 * np.pi),
        dtype=np.complex128,
    )
    drift = float(np.abs(density - np.conj(np.swapaxes(density, -1, -2))).max())
    scale = float(np.abs(density).max())
    if drift > 1e-8 * max(scale, 1.0):
        raise NumericalError(
            "the spectral density lost Hermitian symmetry; the transfer "
            "function or covariance upstream is corrupt."
        )
    return density


def _pairwise_measure(
    transfer: npt.NDArray[np.complex128], sigma: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Geweke's bivariate measure of causality at each frequency.

    Ordering is ``[effect, cause]``. With :math:`y` the effect and
    :math:`x` the cause, the instantaneous correlation is rotated out of
    the cause's innovation (equivalently, shared variance is attributed to
    the effect), which replaces the first row of the transfer function by

    .. math::

       \tilde\Psi_{yy}(\omega) = \Psi_{yy}(\omega)
       + \frac{\sigma_{xy}}{\sigma_{yy}}\, \Psi_{yx}(\omega) .

    The effect's spectrum then splits into an intrinsic and a causal part,

    .. math::

       2\pi f_{yy}(\omega)
       = |\tilde\Psi_{yy}(\omega)|^2\, \sigma_{yy}
       + |\Psi_{yx}(\omega)|^2
         \Bigl(\sigma_{xx} - \frac{\sigma_{xy}^2}{\sigma_{yy}}\Bigr),

    and the measure is the log of total over intrinsic,

    .. math::

       f_{x \to y}(\omega)
       = \log\Bigl(1 + \frac{\text{causal}(\omega)}
       {\text{intrinsic}(\omega)}\Bigr),

    computed in ``log1p`` form so a zero causal part is an exact zero. It
    is non-negative, it is zero at every frequency exactly when :math:`x`
    does not Granger-cause :math:`y`, and its average over frequency is
    Geweke's time-domain measure when the system is invertible in the
    required sense.

    Args:
        transfer: ``(n, 2, 2)`` transfer function of the pair.
        sigma: ``(2, 2)`` innovation covariance of the pair.

    Returns:
        The ``(n,)`` measure of cause -> effect.

    Note:
        The measure is defined for a bivariate system. Taking a pair out of
        a larger fitted system and passing its blocks is not the
        conditional measure; that requires refitting or the spectral
        factorization used by
        :class:`~cultivars.spectral.causality.ConditionalSpectralCausality`.
        A zero innovation variance of the effect divides by zero.

    See Also:
        * :func:`_transfer_function` -- the first argument.
        * :class:`~cultivars.spectral.causality.SpectralCausality` -- the
          public view, which calls this once per ordered pair.

    References:
        Geweke, J. (1982). Measurement of linear dependence and feedback
        between multiple time series. *Journal of the American Statistical
        Association*, 77(378), 304-313.

        Ding, M., Chen, Y., & Bressler, S. L. (2006). Granger causality: Basic
        theory and application to neuroscience. In *Handbook of Time Series
        Analysis* (pp. 437-460). Wiley.

    Example:
        In the first system the second variable enters the first one's
        equation, and the measure is positive and largest at low
        frequencies; in the second it does not, and the measure is exactly
        zero:

        >>> import numpy as np
        >>> grid = _frequency_grid(201)
        >>> sigma = np.array([[1.0, 0.3], [0.3, 2.0]])
        >>> feeds = _transfer_function(np.array([[[0.5, 0.1], [0.0, 0.3]]]), grid)
        >>> measure = _pairwise_measure(feeds, sigma)
        >>> measure[[0, 100, 200]].round(4).tolist()
        [0.0352, 0.0176, 0.0118]
        >>> silent = _transfer_function(np.array([[[0.5, 0.0], [0.4, 0.3]]]), grid)
        >>> float(_pairwise_measure(silent, sigma).max())
        0.0
    """
    s_yy, s_xy, s_xx = float(sigma[0, 0]), float(sigma[0, 1]), float(sigma[1, 1])
    rotated = transfer[:, 0, 0] + (s_xy / s_yy) * transfer[:, 0, 1]
    residual_xx = max(s_xx - s_xy**2 / s_yy, 0.0)
    intrinsic = np.abs(rotated) ** 2 * s_yy
    causal = np.abs(transfer[:, 0, 1]) ** 2 * residual_xx
    return np.asarray(np.log1p(causal / np.maximum(intrinsic, 1e-300)), dtype=np.float64)


def _butterworth_penalty(period: float, order: int) -> float:
    r"""Smoothing penalty of a Butterworth sine filter with a given cutoff.

    Gomez's (2001) sine-form Butterworth low-pass has gain

    .. math::

       G(\omega) = \Bigl[1 + \Bigl(\frac{\sin(\omega/2)}
       {\sin(\omega_c/2)}\Bigr)^{2n}\Bigr]^{-1},

    which is the gain of the penalized smoother
    :math:`\min \sum (y_t - \tau_t)^2 + \lambda \sum (\Delta^n \tau_t)^2`,
    :math:`[1 + \lambda (2 \sin(\omega/2))^{2n}]^{-1}`, at

    .. math::

       \lambda = \bigl(2 \sin(\omega_c/2)\bigr)^{-2n},
       \qquad \omega_c = \frac{2\pi}{P} .

    The Hodrick-Prescott filter is the :math:`n = 2` case, so its familiar
    quarterly penalty of 1600 is a cutoff period of about 39.7 quarters. A
    higher order gives a sharper transition between passed and removed
    frequencies at the same cutoff.

    Args:
        period: The cutoff period :math:`P` in observations, the period at
            which the gain is one half; above two.
        order: Differences penalized :math:`n`.

    Returns:
        The penalty :math:`\lambda`.

    Note:
        Neither argument is checked. A period of two puts the cutoff at
        the Nyquist frequency; a period at or below one is meaningless and
        returns an astronomically large number.

    See Also:
        * :func:`_penalty_cutoff_period` -- the inverse.
        * :func:`~cultivars_engine._core._transforms._penalized_trend` --
          the smoother the penalty goes to.
        * :class:`~cultivars.spectral.filters.ButterworthFilter` -- the
          public filter.

    References:
        Gomez, V. (2001). The use of Butterworth filters for trend and cycle
        estimation in economic time series. *Journal of Business & Economic
        Statistics*, 19(3), 365-373.

    Example:
        The cutoff implied by the quarterly Hodrick-Prescott penalty, and
        the gain of one half at a cutoff of eight years of quarters:

        >>> import numpy as np
        >>> round(_butterworth_penalty(39.7, 2))
        1601
        >>> penalty = _butterworth_penalty(32.0, 3)
        >>> gain = 1.0 / (1.0 + penalty * (2.0 * np.sin(np.pi / 32.0)) ** 6)
        >>> round(float(gain), 12)
        0.5
    """
    return float((2.0 * np.sin(np.pi / period)) ** (-2 * order))


def _penalty_cutoff_period(penalty: float, order: int) -> float:
    r"""Cutoff period at which a penalized smoother's gain is one half.

    The inverse of :func:`_butterworth_penalty`:

    .. math::

       P = \frac{\pi}{\arcsin\bigl(\tfrac12\, \lambda^{-1/(2n)}\bigr)} .

    It turns a penalty chosen by convention into a statement in time
    units: cycles longer than :math:`P` observations go mostly to the
    trend and shorter ones mostly to the cycle.

    Args:
        penalty: The smoothing weight :math:`\lambda`, positive.
        order: Differences penalized :math:`n`.

    Returns:
        The period :math:`P` in observations.

    Note:
        The gain reaches one half somewhere on :math:`[0, \pi]` only when
        :math:`\lambda \ge 2^{-2n}`. Below that the smoother passes more
        than half of every frequency, the arcsine has no real value, and
        the result is ``nan`` with a NumPy warning.

    See Also:
        * :func:`_butterworth_penalty` -- the forward map.
        * :class:`~cultivars.spectral.filters.DecompositionFilterResult` --
          which reports the period beside the penalty.

    References:
        Gomez, V. (2001). The use of Butterworth filters for trend and cycle
        estimation in economic time series. *Journal of Business & Economic
        Statistics*, 19(3), 365-373.

    Example:
        >>> round(_penalty_cutoff_period(1600.0, 2), 1)
        39.7
        >>> round(_penalty_cutoff_period(_butterworth_penalty(32.0, 3), 3), 9)
        32.0
    """
    return float(np.pi / np.arcsin(0.5 * penalty ** (-1.0 / (2 * order))))


def _fourier_frequencies(length: int) -> npt.NDArray[np.float64]:
    r"""The Fourier frequencies of a sample, on :math:`[0, \pi]`.

    .. math::

       \omega_j = \frac{2\pi j}{N}, \qquad j = 0, \dots, \lfloor N/2 \rfloor .

    These are the frequencies at which the discrete Fourier transform of
    :math:`N` observations is defined and at which periodogram ordinates
    are asymptotically independent. The spacing :math:`2\pi/N` is the
    resolution limit of the sample: no estimate can separate two cycles
    closer than that.

    Args:
        length: The sample length :math:`N`.

    Returns:
        A ``(N // 2 + 1,)`` array starting at zero. It ends at :math:`\pi`
        when :math:`N` is even and one half-step short of it when
        :math:`N` is odd.

    See Also:
        * :func:`_cross_periodogram` -- defined on this grid.
        * :func:`_frequency_grid` -- the free grid of a parametric
          spectrum.

    Example:
        >>> _fourier_frequencies(8).round(4)
        array([0.    , 0.7854, 1.5708, 2.3562, 3.1416])
        >>> _fourier_frequencies(7).round(4)
        array([0.    , 0.8976, 1.7952, 2.6928])
    """
    return 2.0 * np.pi * np.arange(length // 2 + 1) / length


def _cross_periodogram(
    block: npt.NDArray[np.float64], taper: npt.NDArray[np.float64] | None = None
) -> npt.NDArray[np.complex128]:
    r"""Tapered cross-periodogram matrix of a block on the Fourier frequencies.

    .. math::

       I(\omega_j) = \frac{X(\omega_j)\, X(\omega_j)^{*}}
       {2\pi \sum_t h_t^2},
       \qquad
       X(\omega_j) = \sum_{t=0}^{N-1} h_t\, x_t\, e^{-i\omega_j t},

    with :math:`X` the discrete Fourier transform of the tapered columns,
    normalized so that twice the integral over :math:`[0, \pi]` of a
    diagonal recovers that column's variance. The raw periodogram is an
    asymptotically unbiased estimate of the spectral density and an
    inconsistent one: each ordinate has two degrees of freedom however
    long the sample, and the matrix at a single frequency has rank one, so
    coherence computed from it is identically one. It is the input to the
    smoothed estimates, not an estimate to read.

    Args:
        block: ``(N, k)`` data, already demeaned or detrended.
        taper: ``(N,)`` window :math:`h_t`, or ``None`` for the rectangular
            one. A taper that falls smoothly to zero at the ends trades a
            wider main lobe for far less leakage from strong peaks.

    Returns:
        ``(N // 2 + 1, k, k)`` complex Hermitian array on
        :func:`_fourier_frequencies`.

    Note:
        The data are used as given. With a mean left in, the ordinate at
        frequency zero is :math:`N \bar{x}^2 / (2\pi)` and leaks into its
        neighbours; with the mean removed it is exactly zero. For the
        rectangular taper the variance identity is exact as a sum over the
        full circle; for any other taper it holds in expectation.

    See Also:
        * :func:`_daniell_density`, :func:`_multitaper_density` and
          :func:`_welch_density` -- the consistent estimates built on it.
        * :func:`_spectral_matrix` -- the parametric counterpart.
        * :func:`~cultivars_engine._core._transforms._ols_detrend` -- the
          detrending applied first.

    Example:
        White noise: the periodogram integrates to the sample variance, and
        at each frequency the matrix is Hermitian with rank one.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((400, 2))
        >>> x = x - x.mean(axis=0)
        >>> I = _cross_periodogram(x)
        >>> freqs = _fourier_frequencies(400)
        >>> bool(abs(2.0 * np.trapezoid(I[:, 0, 0].real, freqs) - x[:, 0].var()) < 0.05)
        True
        >>> bool(np.allclose(I, np.conj(np.swapaxes(I, 1, 2))))
        True
        >>> bool(np.allclose(np.linalg.det(I), 0.0))
        True
    """
    weights = np.ones(block.shape[0]) if taper is None else taper
    transform = np.fft.rfft(block * weights[:, None], axis=0)
    scale = 2.0 * np.pi * float(weights @ weights)
    return np.asarray(
        transform[:, :, None] * np.conj(transform[:, None, :]) / scale, dtype=np.complex128
    )


def _daniell_density(
    panel: npt.NDArray[np.float64], span: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128], float]:
    r"""Periodogram smoothed with a modified Daniell kernel.

    .. math::

       \hat f(\omega_j) = \sum_{l=-m}^{m} w_l\, I(\omega_{j+l}),
       \qquad
       w_l = \begin{cases}
       1/(2m) & |l| < m, \\
       1/(4m) & |l| = m,
       \end{cases}

    a moving average of :math:`2m + 1` periodogram ordinates in which the
    two end ordinates get half weight. The smoothing is applied over the
    full circle so that frequencies near :math:`0` and :math:`\pi` borrow
    from their mirror images rather than from a truncated window.
    Averaging is what makes the estimate consistent: the variance falls
    with the number of ordinates averaged, at the price of a bias wherever
    the spectrum curves within the window. The equivalent degrees of
    freedom are

    .. math::

       \nu = \frac{2}{\sum_l w_l^2} .

    Args:
        panel: ``(N, k)`` demeaned data.
        span: Half-width :math:`m`, at least one; the kernel averages
            :math:`2m + 1` ordinates.

    Returns:
        ``(frequencies, density, degrees_of_freedom)``: the
        ``(N // 2 + 1,)`` Fourier frequencies, the ``(N // 2 + 1, k, k)``
        Hermitian estimate and :math:`\nu`.

    Note:
        The bandwidth of the estimate is about :math:`2\pi (2m)/N` radians,
        so a peak narrower than that is flattened. Because the data are
        demeaned the periodogram at frequency zero is exactly zero, and the
        estimates within :math:`m` ordinates of zero average it in and are
        biased downward. The degrees of freedom are those of an interior
        frequency; at zero and at :math:`\pi` the mirrored ordinates are
        not independent and the true figure is about half. A span of zero
        divides by zero.

    See Also:
        * :func:`_cross_periodogram` -- the raw estimate smoothed.
        * :func:`_multitaper_density` and :func:`_welch_density` -- the
          other two estimators, with the same return.
        * :class:`~cultivars.spectral.periodogram.DaniellSpectrum` -- the
          public class.

    References:
        Bloomfield, P. (2000). *Fourier Analysis of Time Series: An
        Introduction*, 2nd ed. Wiley.

    Example:
        White noise with unit variance has a flat density of
        :math:`1/(2\pi)`; a half-width of four gives nine ordinates and
        about seventeen degrees of freedom.

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((400, 2))
        >>> f, d, nu = _daniell_density(x - x.mean(axis=0), 4)
        >>> f.shape, d.shape, round(nu, 1)
        ((201,), (201, 2, 2), 17.1)
        >>> bool(abs(d[:, 0, 0].real.mean() - 1.0 / (2.0 * np.pi)) < 0.01)
        True
        >>> bool(np.allclose(d, np.conj(np.swapaxes(d, 1, 2))))
        True
    """
    n = panel.shape[0]
    raw = _cross_periodogram(panel)
    half = n // 2
    circle = np.concatenate([raw, np.conj(raw[n - half - 1 : 0 : -1])], axis=0)  # length n
    kernel = np.full(2 * span + 1, 1.0 / (2.0 * span))
    kernel[0] = kernel[-1] = 1.0 / (4.0 * span)
    padded = np.concatenate([circle[-span:], circle, circle[:span]], axis=0)
    smoothed = np.zeros_like(raw)
    for j, weight in enumerate(kernel):
        smoothed += weight * padded[j : j + n][: half + 1]
    return _fourier_frequencies(n), smoothed, float(2.0 / (kernel @ kernel))


def _multitaper_density(
    panel: npt.NDArray[np.float64], bandwidth: float, n_tapers: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128], float]:
    r"""Thomson's multitaper estimate with Slepian sequences.

    .. math::

       \hat f(\omega) = \sum_{k=1}^{K} \frac{\lambda_k}{\sum_j \lambda_j}\,
       I_k(\omega),

    where :math:`I_k` is the periodogram of the data tapered by the
    :math:`k`-th discrete prolate spheroidal sequence of time-bandwidth
    product :math:`NW` and :math:`\lambda_k` is that sequence's
    concentration ratio, the share of its energy inside the band
    :math:`[-W, W]`. Each taper gives a nearly leakage-free periodogram,
    and the tapers are orthogonal, so the periodograms are nearly
    uncorrelated; averaging :math:`K` of them, weighted by their
    concentration ratios, trades resolution of :math:`2 NW / N` cycles per
    observation for :math:`2K` equivalent degrees of freedom without the
    bias of a single smooth window.

    Args:
        panel: ``(N, k)`` demeaned data.
        bandwidth: Time-bandwidth product :math:`NW`; 4 is the usual
            choice.
        n_tapers: Tapers :math:`K`, at most :math:`2 NW - 1` for good
            concentration.

    Returns:
        ``(frequencies, density, degrees_of_freedom)``: the
        ``(N // 2 + 1,)`` Fourier frequencies, the ``(N // 2 + 1, k, k)``
        Hermitian estimate and :math:`2K`.

    Note:
        The reported degrees of freedom are the nominal :math:`2K`. The
        weights are not equal, so the effective figure is slightly lower,
        and it falls further if tapers beyond :math:`2NW - 1` are asked
        for, whose concentration is poor. The weights are fixed, not the
        adaptive ones of Thomson (1982). Neither argument is checked here;
        SciPy raises its own error for an inadmissible pair.

    See Also:
        * :func:`_cross_periodogram` -- applied once per taper.
        * :func:`_daniell_density` and :func:`_welch_density` -- the other
          two estimators.
        * :class:`~cultivars.spectral.periodogram.MultitaperSpectrum` --
          the public class.

    References:
        Thomson, D. J. (1982). Spectrum estimation and harmonic analysis.
        *Proceedings of the IEEE*, 70(9), 1055-1096.

        Percival, D. B., & Walden, A. T. (1993). *Spectral Analysis for
        Physical Applications*. Cambridge University Press.

    Example:
        Seven tapers at a time-bandwidth of four, on white noise with a
        flat density of :math:`1/(2\pi)`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((400, 1))
        >>> f, d, nu = _multitaper_density(x - x.mean(axis=0), 4.0, 7)
        >>> f.shape, d.shape, nu
        ((201,), (201, 1, 1), 14.0)
        >>> bool(abs(d[:, 0, 0].real.mean() - 1.0 / (2.0 * np.pi)) < 0.01)
        True
    """
    from scipy.signal.windows import dpss

    n = panel.shape[0]
    tapers, ratios = dpss(n, bandwidth, n_tapers, return_ratios=True)
    weights = np.asarray(ratios, dtype=np.float64) / float(np.sum(ratios))
    density = np.zeros((n // 2 + 1, panel.shape[1], panel.shape[1]), dtype=np.complex128)
    for taper, weight in zip(np.atleast_2d(tapers), weights, strict=True):
        density += weight * _cross_periodogram(panel, np.asarray(taper, dtype=np.float64))
    return _fourier_frequencies(n), density, float(2 * n_tapers)


def _welch_density(
    panel: npt.NDArray[np.float64], segment: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128], float]:
    r"""Welch's averaged periodogram over Hann-tapered half-overlapped segments.

    The sample is cut into segments of length :math:`L` that start every
    :math:`L/2` observations; each is demeaned, tapered by the Hann window
    :math:`h_t = \tfrac12 - \tfrac12 \cos(2\pi t / L)`, and its periodogram
    taken; the estimate is their average,

    .. math::

       \hat f(\omega_j) = \frac{1}{B} \sum_{b=1}^{B} I_b(\omega_j),
       \qquad \omega_j = \frac{2\pi j}{L} .

    Shorter segments give more of them, hence a lower variance, on a
    coarser frequency grid with more bias. The half overlap recovers most
    of the information the taper discards at the segment ends.

    Args:
        panel: ``(N, k)`` demeaned data.
        segment: Segment length :math:`L`, at most :math:`N`; the grid has
            ``L // 2 + 1`` points.

    Returns:
        ``(frequencies, density, degrees_of_freedom)`` with the
        equivalent degrees of freedom :math:`36 B / 19` for :math:`B`
        half-overlapped Hann segments.

    Note:
        Observations after the last complete segment are not used. The
        degrees of freedom are the large-:math:`B` form of the Percival and
        Walden expression :math:`36 B^2 / (19 B - 1)`, lower than it by
        under one percent at seven segments. A segment longer than the
        sample leaves no segment to average, and the result is ``nan``
        with a NumPy warning.

    See Also:
        * :func:`_cross_periodogram` -- applied once per segment.
        * :func:`_daniell_density` and :func:`_multitaper_density` -- the
          other two estimators.
        * :class:`~cultivars.spectral.periodogram.WelchSpectrum` -- the
          public class.

    References:
        Welch, P. D. (1967). The use of fast Fourier transform for the
        estimation of power spectra: A method based on time averaging over
        short, modified periodograms. *IEEE Transactions on Audio and
        Electroacoustics*, 15(2), 70-73.

        Percival, D. B., & Walden, A. T. (1993). *Spectral Analysis for
        Physical Applications*. Cambridge University Press.

    Example:
        Four hundred observations in segments of one hundred give seven
        half-overlapped segments on a grid of fifty-one frequencies:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((400, 1))
        >>> f, d, nu = _welch_density(x - x.mean(axis=0), 100)
        >>> f.shape, d.shape, round(nu, 1)
        ((51,), (51, 1, 1), 13.3)
        >>> bool(np.isclose(nu, 36.0 * 7 / 19.0))
        True
        >>> bool(abs(d[:, 0, 0].real.mean() - 1.0 / (2.0 * np.pi)) < 0.01)
        True
    """
    n = panel.shape[0]
    step = segment // 2
    starts = range(0, n - segment + 1, step)
    taper = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(segment) / segment)
    density = np.zeros((segment // 2 + 1, panel.shape[1], panel.shape[1]), dtype=np.complex128)
    count = 0
    for start in starts:
        block = panel[start : start + segment]
        density += _cross_periodogram(block - block.mean(axis=0), taper)
        count += 1
    return _fourier_frequencies(segment), density / count, float(36.0 * count / 19.0)


def _ideal_weights(count: int, low: float, high: float) -> npt.NDArray[np.float64]:
    r"""The ideal band-pass filter's weights at lags zero to ``count``.

    The filter that passes cycles with periods between ``low`` and ``high``
    unchanged and removes everything else has gain one on
    :math:`[a, b]` and zero elsewhere, with :math:`a = 2\pi / \text{high}`
    and :math:`b = 2\pi / \text{low}` the band's edge frequencies. Its
    symmetric two-sided weights are the Fourier coefficients of that gain,

    .. math::

       b_0 = \frac{b - a}{\pi},
       \qquad
       b_j = \frac{\sin(j b) - \sin(j a)}{\pi j}, \quad j \ge 1 .

    The filter is infinite, so it cannot be applied to a finite sample;
    the approximations differ in how they truncate it.

    Args:
        count: The highest lag returned.
        low: Shortest period passed, in observations; at least two.
        high: Longest period passed, above ``low``.

    Returns:
        The ``(count + 1,)`` weights :math:`b_0, \dots, b_{\text{count}}`,
        one side of the symmetric filter.

    Note:
        The full set of weights sums to zero, :math:`b_0 + 2 \sum_j b_j =
        0`, which is the zero gain at frequency zero that removes a trend.
        A truncation does not sum to zero and has to be corrected, which is
        the adjustment Baxter and King make and the reason this function
        returns the uncorrected weights. The periods are not checked.

    See Also:
        * :class:`~cultivars.spectral.band_pass.BaxterKingFilter` -- which
          truncates symmetrically and re-centers the weights.
        * :class:`~cultivars.spectral.band_pass.ChristianoFitzgeraldFilter`
          -- which truncates asymmetrically, observation by observation.

    References:
        Baxter, M., & King, R. G. (1999). Measuring business cycles:
        Approximate band-pass filters for economic time series. *Review of
        Economics and Statistics*, 81(4), 575-593.

        Christiano, L. J., & Fitzgerald, T. J. (2003). The band pass filter.
        *International Economic Review*, 44(2), 435-465.

    Example:
        The business-cycle band of 6 to 32 quarters. With many lags the
        gain is near zero at frequency zero and near one in the middle of
        the band, here at a period of twelve:

        >>> import numpy as np
        >>> _ideal_weights(3, 6.0, 32.0).round(4).tolist()
        [0.2708, 0.2136, 0.0769, -0.0589]
        >>> weights = _ideal_weights(20000, 6.0, 32.0)
        >>> lags = np.arange(1, 20001)
        >>> bool(abs(weights[0] + 2.0 * weights[1:].sum()) < 1e-3)
        True
        >>> inside = weights[0] + 2.0 * (weights[1:] * np.cos(lags * 2.0 * np.pi / 12.0)).sum()
        >>> bool(abs(inside - 1.0) < 1e-3)
        True
    """
    a = 2.0 * np.pi / high
    b = 2.0 * np.pi / low
    lags = np.arange(1, count + 1, dtype=np.float64)
    weights = np.empty(count + 1, dtype=np.float64)
    weights[0] = (b - a) / np.pi
    weights[1:] = (np.sin(lags * b) - np.sin(lags * a)) / (np.pi * lags)
    return weights


def _fractional_spectrum(
    freqs: npt.NDArray[np.float64], *, d: float, sigma2: float, phi: float = 0.0
) -> npt.NDArray[np.float64]:
    r"""Spectral density of an ARFIMA(1, d, 0) process at given frequencies.

    .. math::

       f(\lambda) = \frac{\sigma^2}{2\pi}\,
       \bigl|1 - \phi e^{-i\lambda}\bigr|^{-2}\,
       \bigl(2 \sin(\lambda/2)\bigr)^{-2d},

    the long-memory kernel times a first-order short-memory factor. Near
    the origin the density behaves like :math:`\lambda^{-2d}`: for
    :math:`d > 0` it has a pole at zero, the frequency-domain signature of
    autocorrelations that decay hyperbolically and are not summable, and
    for :math:`d < 0` it has a zero there. At :math:`\lambda = 0` with
    :math:`d > 0` the density is infinite; callers that include the zero
    frequency must handle it.

    Args:
        freqs: Frequencies in :math:`[0, \pi]`.
        d: Fractional differencing order, :math:`|d| < 1/2`.
        sigma2: Innovation variance :math:`\sigma^2`.
        phi: Short-memory AR(1) coefficient, :math:`|\phi| < 1`.

    Returns:
        The density at each frequency, same shape.

    Note:
        The parameter ranges are not checked. Outside
        :math:`|d| < 1/2` the formula still evaluates, but for
        :math:`d \ge 1/2` it is not integrable and is the pseudo-spectrum
        of a non-stationary process, not a density.

    See Also:
        * :func:`~cultivars_engine._core._transforms._fractional_difference_weights`
          -- the same operator in the time domain.
        * :class:`~cultivars_engine._internals._objectives._WhittleVolatilityObjective`
          -- which fits it to a periodogram.
        * :class:`~cultivars.multivariate.structural.stochastic_volatility.LongMemorySVResult`
          -- which reads autocorrelations from it.

    References:
        Granger, C. W. J., & Joyeux, R. (1980). An introduction to
        long-memory time series models and fractional differencing. *Journal
        of Time Series Analysis*, 1(1), 15-29.

        Hosking, J. R. M. (1981). Fractional differencing. *Biometrika*,
        68(1), 165-176.

    Example:
        At :math:`d = 0` the density is flat; at :math:`d = 0.3` it has a
        pole at zero and a log-log slope of :math:`-2d` near it:

        >>> import numpy as np
        >>> flat = _fractional_spectrum(np.array([0.5, 2.0]), d=0.0, sigma2=2.0)
        >>> bool(np.allclose(flat, 2.0 / (2.0 * np.pi)))
        True
        >>> _fractional_spectrum(np.array([0.0, np.pi]), d=0.3, sigma2=1.0).round(4).tolist()
        [inf, 0.105]
        >>> near = _fractional_spectrum(np.array([1e-3, 2e-3]), d=0.3, sigma2=1.0)
        >>> round(float(np.log(near[0] / near[1]) / np.log(2.0)), 4)
        0.6
    """
    lam = np.asarray(freqs, dtype=np.float64)
    short = 1.0 / (1.0 - 2.0 * phi * np.cos(lam) + phi**2)
    with np.errstate(divide="ignore"):
        long_memory = (2.0 * np.sin(0.5 * lam)) ** (-2.0 * d)
    return np.asarray(sigma2 / (2.0 * np.pi) * short * long_memory, dtype=np.float64)
