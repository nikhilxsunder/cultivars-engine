# filepath: /src/cultivars_engine/_internals/_systems.py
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

r"""System matrices of Harvey's structural time-series components.

One function, :func:`_structural_matrices`. A structural model
writes a series as a sum of unobserved components,

.. math::

   y_t = \mu_t + \psi_t + \gamma_t + \varepsilon_t, \qquad
   \varepsilon_t \sim \mathcal{N}(0, \sigma^2_\varepsilon) ,

a trend :math:`\mu_t`, a cycle :math:`\psi_t` and a seasonal
:math:`\gamma_t`, each with its own law of motion. The function
assembles those laws into the matrices of the linear-Gaussian form

.. math::

   y_t = Z \alpha_t + \varepsilon_t, \qquad
   \alpha_{t+1} = T \alpha_t + R \eta_t, \qquad
   \eta_t \sim \mathcal{N}(0, Q), \qquad
   \alpha_1 \sim \mathcal{N}(0, P_1) ,

and reports where each component sits in the state vector.

Two commitments shape the module. First, the builder is the only
place that knows the layout of the state: everything that needs a
component back out of a filtered or smoothed state reads the slices
it returns and never recomputes an offset. Second, it reads one
parameter record,
:class:`~cultivars_engine._internals._parameters._StructuralParameters`,
which is the single meeting point between an objective's flat
optimization vector and the system matrices, so the objectives, the
fits and the public results all speak in that record and not in raw
arrays.

Layout. The module imports the parameter record and nothing else of
the package. The linear-Gaussian substrate in
:mod:`~cultivars_engine._internals._substrates` calls the builder
from its ``_from_structural_system`` constructor, and filters and
smooths what it returns. The dynamic Nelson-Siegel counterpart is
built by the substrate's own ``_from_nelson_siegel_system``
constructor.

References:
    Harvey, A. C. (1989). *Forecasting, Structural Time Series Models
    and the Kalman Filter*. Cambridge University Press.

    Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by
    State Space Methods* (2nd ed.). Oxford University Press.

Example:
    A local level is one state observed with noise:

    >>> from cultivars_engine._internals._parameters import _StructuralParameters
    >>> from cultivars_engine._internals._systems import _structural_matrices
    >>> params = _StructuralParameters(
    ...     sigma2_irregular=1.0,
    ...     sigma2_level=0.1,
    ...     sigma2_slope=None,
    ...     cycle_rho=None,
    ...     cycle_freq=None,
    ...     sigma2_cycle=None,
    ...     sigma2_seasonal=None,
    ... )
    >>> Z, T, R, Q, H, P1, slices = _structural_matrices(
    ...     params, trend="level", cycle=False, seasonal=None
    ... )
    >>> Z.tolist(), T.tolist(), Q.tolist(), H.tolist()
    ([[1.0]], [[1.0]], [[0.1]], [[1.0]])
    >>> slices
    {'level': slice(0, 1, None)}
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._parameters import _StructuralParameters

__all__ = [
    "_structural_matrices",
]


def _structural_matrices(
    params: _StructuralParameters, *, trend: str, cycle: bool, seasonal: int | None
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    dict[str, slice],
]:
    r"""System matrices and state layout of a structural time-series model.

    Assembles Harvey's components: a level (with or without its own
    noise, and with or without a stochastic slope), a damped stochastic
    cycle, and a stochastic trigonometric seasonal. The trend is

    .. math::

       \mu_{t+1} = \mu_t + \beta_t + \eta_t, \qquad
       \beta_{t+1} = \beta_t + \zeta_t ,

    with the slope :math:`\beta_t` absent under ``"level"`` and the
    level noise :math:`\eta_t` absent under ``"smooth"``. The cycle, with
    damping :math:`\rho` and frequency :math:`\lambda`, and each seasonal
    harmonic :math:`j`, at frequency :math:`\lambda_j = 2\pi j / s` and
    without damping, are rotations driven by two noises of one variance:

    .. math::

       \begin{pmatrix} \psi_{t+1} \\ \psi^*_{t+1} \end{pmatrix}
       = \rho \begin{pmatrix} \cos\lambda & \sin\lambda \\
       -\sin\lambda & \cos\lambda \end{pmatrix}
       \begin{pmatrix} \psi_t \\ \psi^*_t \end{pmatrix}
       + \begin{pmatrix} \kappa_t \\ \kappa^*_t \end{pmatrix} .

    The trend and seasonal blocks carry unit roots, so their initial
    covariance is a large approximate-diffuse block; the cycle block is
    stationary and initialized at its stationary variance
    :math:`\sigma^2_\kappa / (1 - \rho^2)`.

    The state is ordered level, slope (unless the trend is ``"level"``),
    the two cycle states, then the seasonal harmonics: two states per
    harmonic, and one for the Nyquist harmonic of an even period, which
    is ``seasonal - 1`` states in all. The observation loads on the
    level, on the first cycle state, and on the first state of each
    harmonic.

    Args:
        params: The parameter record; fields must match the
            specification.
        trend: ``"level"`` (local level), ``"lltrend"`` (local linear
            trend), or ``"smooth"`` (integrated random walk).
        cycle: Whether the damped stochastic cycle is present.
        seasonal: Trigonometric seasonal period, or ``None``.

    Returns:
        ``(Z, T, R, Q, H, P1, slices)``. With :math:`m` states and
        :math:`r` state noises, ``Z`` is ``(1, m)``, ``T`` is ``(m, m)``
        and block-diagonal, ``R`` is ``(m, r)`` with a single one in each
        column, ``Q`` is ``(r, r)`` and diagonal, ``H`` is ``(1, 1)`` and
        ``P1`` is ``(m, m)`` and diagonal. ``slices`` maps component
        names (``"level"``, ``"slope"``, ``"cycle"``, ``"seasonal"``) to
        their state index ranges.

    Warning:
        The approximate-diffuse variance is the constant ``1e6`` whatever
        the scale of the data, and the initial state mean used with it is
        zero. For a series whose level is large against ``1e3`` the start
        is therefore informative, not diffuse: the first observation
        alone costs about :math:`y_1^2 / (2 \times 10^6)` in log
        likelihood, and for a large enough level the estimated variances
        are distorted. The last example shows the constant.

    Note:
        Nothing is validated here; the model that calls the builder
        checks ``trend`` and the period. Any ``trend`` other than
        ``"level"`` builds the two-state trend, and of those only
        ``"lltrend"`` gives the level its own noise. A field of
        ``params`` that the requested components need and that is
        ``None`` fails an ``assert``, so the check is absent under
        ``python -O``. A ``seasonal`` of ``0`` or ``1`` adds an empty
        seasonal block. A ``cycle_rho`` of one or more is not refused:
        the denominator of the stationary variance is floored at
        ``1e-10``.

    See Also:
        * :class:`~cultivars_engine._internals._parameters._StructuralParameters`
          -- the record read.
        * :class:`~cultivars_engine._internals._substrates._LinearGaussianStateSpace`
          -- whose ``_from_structural_system`` constructor calls this.
        * :class:`~cultivars_engine._internals._objectives._StructuralObjective`
          -- the likelihood evaluated on the system.
        * :class:`~cultivars.univariate.unobserved_components.UnobservedComponents`
          -- the public model.

    References:
        Harvey, A. C. (1989). *Forecasting, Structural Time Series Models
        and the Kalman Filter*. Cambridge University Press.

        Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by
        State Space Methods* (2nd ed.). Oxford University Press.

    Example:
        A local linear trend, a cycle and a quarterly seasonal make seven
        states, laid out in that order:

        >>> import numpy as np
        >>> from cultivars_engine._internals._parameters import _StructuralParameters
        >>> params = _StructuralParameters(
        ...     sigma2_irregular=1.0,
        ...     sigma2_level=0.1,
        ...     sigma2_slope=0.01,
        ...     cycle_rho=0.9,
        ...     cycle_freq=0.5,
        ...     sigma2_cycle=0.2,
        ...     sigma2_seasonal=0.05,
        ... )
        >>> Z, T, R, Q, H, P1, slices = _structural_matrices(
        ...     params, trend="lltrend", cycle=True, seasonal=4
        ... )
        >>> Z.shape, T.shape, R.shape, Q.shape
        ((1, 7), (7, 7), (7, 7), (7, 7))
        >>> slices["cycle"], slices["seasonal"]
        (slice(2, 4, None), slice(4, 7, None))
        >>> Z[0].tolist()
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]

        The seasonal block returns to itself after one year, the cycle
        block has both eigenvalues of modulus ``cycle_rho``, and the
        cycle starts at its stationary variance:

        >>> block = T[slices["seasonal"], slices["seasonal"]]
        >>> bool(np.allclose(np.linalg.matrix_power(block, 4), np.eye(3)))
        True
        >>> np.abs(np.linalg.eigvals(T[slices["cycle"], slices["cycle"]])).round(6)
        array([0.9, 0.9])
        >>> round(float(P1[2, 2]), 4), round(0.2 / (1 - 0.9**2), 4)
        (1.0526, 1.0526)

        The smooth trend drops the level noise, so there is one noise
        fewer than states:

        >>> smooth = _structural_matrices(params, trend="smooth", cycle=False, seasonal=None)
        >>> smooth[2].tolist(), smooth[3].tolist()
        ([[0.0], [1.0]], [[0.01]])

        The nonstationary states start at the fixed variance of the
        warning above:

        >>> np.diag(P1)[[0, 1, 4]].tolist()
        [1000000.0, 1000000.0, 1000000.0]
    """
    z_parts: list[npt.NDArray[np.float64]] = []
    t_blocks: list[npt.NDArray[np.float64]] = []
    noise_vars: list[float] = []
    noise_rows: list[int] = []
    p1_diag: list[float] = []
    slices: dict[str, slice] = {}
    offset = 0

    if trend == "level":
        z_parts.append(np.array([1.0]))
        t_blocks.append(np.array([[1.0]]))
        assert params.sigma2_level is not None
        noise_vars.append(params.sigma2_level)
        noise_rows.append(offset)
        p1_diag.extend([1e6])
        slices["level"] = slice(offset, offset + 1)
        offset += 1
    else:
        z_parts.append(np.array([1.0, 0.0]))
        t_blocks.append(np.array([[1.0, 1.0], [0.0, 1.0]]))
        if trend == "lltrend":
            assert params.sigma2_level is not None
            noise_vars.append(params.sigma2_level)
            noise_rows.append(offset)
        assert params.sigma2_slope is not None
        noise_vars.append(params.sigma2_slope)
        noise_rows.append(offset + 1)
        p1_diag.extend([1e6, 1e6])
        slices["level"] = slice(offset, offset + 1)
        slices["slope"] = slice(offset + 1, offset + 2)
        offset += 2

    if cycle:
        assert params.cycle_rho is not None
        assert params.cycle_freq is not None
        assert params.sigma2_cycle is not None
        rho, freq = params.cycle_rho, params.cycle_freq
        rotation = rho * np.array(
            [
                [np.cos(freq), np.sin(freq)],
                [-np.sin(freq), np.cos(freq)],
            ]
        )
        z_parts.append(np.array([1.0, 0.0]))
        t_blocks.append(rotation)
        noise_vars.extend([params.sigma2_cycle, params.sigma2_cycle])
        noise_rows.extend([offset, offset + 1])
        stationary = params.sigma2_cycle / max(1.0 - rho**2, 1e-10)
        p1_diag.extend([stationary, stationary])
        slices["cycle"] = slice(offset, offset + 2)
        offset += 2

    if seasonal is not None:
        assert params.sigma2_seasonal is not None
        start = offset
        for harmonic in range(1, seasonal // 2 + 1):
            angle = 2.0 * np.pi * harmonic / seasonal
            if seasonal % 2 == 0 and harmonic == seasonal // 2:
                z_parts.append(np.array([1.0]))
                t_blocks.append(np.array([[-1.0]]))
                noise_vars.append(params.sigma2_seasonal)
                noise_rows.append(offset)
                p1_diag.extend([1e6])
                offset += 1
            else:
                z_parts.append(np.array([1.0, 0.0]))
                t_blocks.append(
                    np.array(
                        [
                            [np.cos(angle), np.sin(angle)],
                            [-np.sin(angle), np.cos(angle)],
                        ]
                    )
                )
                noise_vars.extend([params.sigma2_seasonal, params.sigma2_seasonal])
                noise_rows.extend([offset, offset + 1])
                p1_diag.extend([1e6, 1e6])
                offset += 2
        slices["seasonal"] = slice(start, offset)

    m = offset
    design = np.concatenate(z_parts)[None, :]
    transition = np.zeros((m, m))
    at = 0
    for block in t_blocks:
        width = block.shape[0]
        transition[at : at + width, at : at + width] = block
        at += width
    r = len(noise_vars)
    selection = np.zeros((m, r))
    for column, row in enumerate(noise_rows):
        selection[row, column] = 1.0
    state_cov = np.diag(np.asarray(noise_vars, dtype=np.float64))
    obs_cov = np.array([[params.sigma2_irregular]])
    initial_cov = np.diag(np.asarray(p1_diag, dtype=np.float64))
    return design, transition, selection, state_cov, obs_cov, initial_cov, slices
