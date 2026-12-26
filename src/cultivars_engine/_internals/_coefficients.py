# filepath: /src/cultivars_engine/_internals/_coefficients.py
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
r"""The coefficients of a conditional mean on their natural scale.

One record, :class:`_MeanCoefficients`. For the mean equation

.. math::

   y_t = c + \sum_{i=1}^{p} \phi_i\, y_{t-i} + \varepsilon_t
   + \sum_{j=1}^{q} \theta_j\, \varepsilon_{t-j} ,

it holds :math:`c`, :math:`\phi` and :math:`\theta` as they appear in
the equation. The mean layers in
:mod:`~cultivars_engine._internals._means` optimize in search
coordinates that need not be the coefficients themselves, and they
need one shape in which to hand the implied intercept, autoregressive
and moving-average coefficients to the objectives, the fit records
and the summaries. This is that shape.

Two commitments shape the module. First, the record is on the scale
a reader of a summary expects, never the optimizer's: whatever
reparameterization keeps a draw stationary is undone before a record
is built. Second, a block that a specification lacks is present and
empty, not absent, so a consumer indexes ``ar`` and ``ma`` without
asking which mean produced them; only the intercept, which is a
scalar, uses ``None``.

Example:
    A pure autoregression has an empty moving-average block:

    >>> import numpy as np
    >>> from cultivars_engine._internals._coefficients import _MeanCoefficients
    >>> mean = _MeanCoefficients(const=0.1, ar=np.array([0.5, 0.2]), ma=np.empty(0))
    >>> mean.ar.size, mean.ma.size, mean.const
    (2, 0, 0.1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "_MeanCoefficients",
]


@dataclass(frozen=True, kw_only=True, slots=True)
class _MeanCoefficients:
    r"""A conditional-mean draw, reported on its natural scale.

    What a mean layer hands back for display, as opposed to the search
    coordinates it optimizes in:

    .. math::

       y_t = c + \sum_{i=1}^{p} \phi_i\, y_{t-i} + \varepsilon_t
       + \sum_{j=1}^{q} \theta_j\, \varepsilon_{t-j} .

    The moving-average block is present and empty rather than absent for
    a pure autoregression, so consumers index it without branching.

    Attributes:
        const: Intercept :math:`c`, or ``None`` when no intercept is
            estimated.
        ar: Autoregressive coefficients :math:`\phi`; empty when the
            order is zero.
        ma: Moving-average coefficients :math:`\theta`; empty when the
            order is zero.

    Note:
        The record is frozen and keyword-only, and it validates nothing:
        the arrays are stored as passed, are not copied, and are not
        checked to be one-dimensional. The intercept is :math:`c` of the
        equation above, not the unconditional mean
        :math:`c / (1 - \sum_i \phi_i)`.

    See Also:
        * :meth:`~cultivars_engine._internals._means._MeanLayer.unpack` --
          the method of every mean layer that returns one.
        * :class:`~cultivars_engine._internals._means._LinearMean` -- whose
          records always have an empty ``ma``.
        * :class:`~cultivars_engine._internals._means._ARMAMean` -- whose
          records carry both blocks.

    Example:
        >>> import numpy as np
        >>> mean = _MeanCoefficients(const=0.1, ar=np.array([0.5]), ma=np.empty(0))
        >>> mean.ar.size, mean.ma.size
        (1, 0)
        >>> mean.const = 0.2
        Traceback (most recent call last):
        dataclasses.FrozenInstanceError: cannot assign to field 'const'
    """

    const: float | None
    """Intercept of the mean equation, or ``None`` when none is estimated.

    The constant term of the equation, not the unconditional mean.
    """
    ar: npt.NDArray[np.float64]
    """Autoregressive coefficients, shape ``(p,)``; empty when ``p == 0``.

    In order of lag, as they multiply the lagged values.
    """
    ma: npt.NDArray[np.float64]
    """Moving-average coefficients, shape ``(q,)``; empty when ``q == 0``.

    In order of lag, as they multiply the lagged innovations. Present
    and empty for a pure autoregression, never ``None``.
    """
