# filepath: /src/cultivars_engine/_core/_scales.py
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
r"""Verbal scales: turning a number into the word a summary prints.

A Bayes factor is a ratio of marginal likelihoods, and on the scale
:math:`2 \ln B_{10}`, which is comparable to a likelihood-ratio
statistic, Kass and Raftery proposed four bands of evidence that have
become the convention for reporting one. This module holds that mapping
as a function.

Two commitments shape the module. First, a verbal label never replaces
the number it describes: the function takes the statistic and returns
only the words, and every summary that prints the words prints the
number beside them. Second, the label is about strength and not about
direction. It is computed from the absolute value, so the caller says
which model is favoured.

Layout. :func:`_kass_raftery` is the whole module. The same scale is
stored as a table in
:data:`~cultivars_engine._core._mappings._KASS_RAFTERY_SCALE`, and
:func:`~cultivars_engine._core._converters._evidence_label` reads the
label from that table; the model-comparison records use that function,
and nothing imports this one at present.

References:
    Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of the
    American Statistical Association*, 90(430), 773-795.

Example:
    >>> [_kass_raftery(value) for value in (1.0, 4.0, 8.0, 25.0)]
    ['not worth more than a bare mention', 'positive', 'strong', 'very strong']
"""

from __future__ import annotations

__all__ = ["_kass_raftery"]


def _kass_raftery(two_log_bf: float) -> str:
    r"""Kass and Raftery's verbal scale for a Bayes factor.

    The argument is :math:`2 \ln B_{10}`, twice the difference of two log
    marginal likelihoods. The bands are

    .. math::

       [0, 2):\ \text{not worth more than a bare mention}, \quad
       [2, 6):\ \text{positive}, \quad
       [6, 10):\ \text{strong}, \quad
       [10, \infty):\ \text{very strong},

    which correspond to Bayes factors of roughly 1 to 3, 3 to 20, 20 to
    150, and above 150.

    Args:
        two_log_bf: Twice the log Bayes factor, of either sign.

    Returns:
        The label of the band that contains its absolute value. Each band
        includes its lower bound.

    Note:
        The sign is discarded, so the label describes how strong the
        evidence is and not which model it favours. ``nan`` falls through
        every comparison and is labelled ``"very strong"``; the caller is
        expected to pass a finite difference. The bands duplicate
        :data:`~cultivars_engine._core._mappings._KASS_RAFTERY_SCALE`, and
        a change to one has to be made in the other.

    See Also:
        * :func:`~cultivars_engine._core._converters._evidence_label` --
          the function the model-comparison records call, which reads the
          same bands from the table.
        * :class:`~cultivars_engine._internals._selections._MarginalLikelihoodSelection`
          -- where the label is reported.

    References:
        Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of the
        American Statistical Association*, 90(430), 773-795.

    Example:
        The boundaries belong to the stronger band, and the sign does not
        matter:

        >>> _kass_raftery(1.99), _kass_raftery(2.0)
        ('not worth more than a bare mention', 'positive')
        >>> _kass_raftery(-7.0), _kass_raftery(10.0)
        ('strong', 'very strong')

        It agrees with the table-driven function on both sides of every
        boundary:

        >>> from cultivars_engine._core._converters import _evidence_label
        >>> grid = (0.0, 1.99, 2.0, 5.99, 6.0, 9.99, 10.0, -3.0, -12.0)
        >>> all(_kass_raftery(value) == _evidence_label(value) for value in grid)
        True
    """
    magnitude = abs(two_log_bf)
    if magnitude < 2.0:
        return "not worth more than a bare mention"
    if magnitude < 6.0:
        return "positive"
    if magnitude < 10.0:
        return "strong"
    return "very strong"
