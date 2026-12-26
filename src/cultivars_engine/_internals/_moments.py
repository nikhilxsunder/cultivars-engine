# filepath: /src/cultivars_engine/_internals/_moments.py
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
r"""What a multivariate regression yields before a family names it.

Two records. :class:`_VectorMoments` is the output of a multivariate
least-squares fit of a ``(nobs, k)`` block :math:`Y` on a
``(nobs, width)`` design :math:`X`,

.. math::

   \hat B = (X^\top X)^{-1} X^\top Y, \qquad
   \hat U = Y - X \hat B, \qquad
   \hat\Sigma_{\mathrm{ML}} = \frac{\hat U^\top \hat U}{n}, \qquad
   \log L = -\frac{n}{2} \Bigl( k \log 2\pi
   + \log \lvert \hat\Sigma_{\mathrm{ML}} \rvert + k \Bigr) ,

and every reduced-form vector family passes through it between
building its design and slicing its coefficients apart.
:class:`_CointegrationMoments` is the output of the reduced-rank
eigenvalue problem behind Johansen's procedure, held apart from any
fit because it does not depend on the cointegrating rank.

Two commitments shape the module. First, the quantities that every
family computes the same way are computed once and stored once: a
family that kept its own copy of the likelihood would in time differ
from its siblings by a degrees-of-freedom convention. Second, the
records hold both conventions where two exist, the covariance
divided by the sample size and the one corrected for the regressors,
so no consumer rescales one into the other.

References:
    Johansen, S. (1991). Estimation and hypothesis testing of
    cointegration vectors in Gaussian vector autoregressive models.
    *Econometrica*, 59(6), 1551-1580.

    Lutkepohl, H. (2005). *New Introduction to Multiple Time Series
    Analysis*. Springer.

Example:
    The two covariances of a least-squares fit differ by the
    degrees-of-freedom ratio:

    >>> import numpy as np
    >>> from cultivars_engine._internals._moments import _VectorMoments
    >>> rng = np.random.default_rng(0)
    >>> design = np.column_stack([np.ones(50), rng.standard_normal((50, 2))])
    >>> target = rng.standard_normal((50, 2))
    >>> coef = np.linalg.lstsq(design, target, rcond=None)[0]
    >>> resid = target - design @ coef
    >>> cross = resid.T @ resid
    >>> logdet = float(np.linalg.slogdet(cross / 50)[1])
    >>> moments = _VectorMoments(
    ...     coef=coef,
    ...     resid=resid,
    ...     fittedvalues=design @ coef,
    ...     sigma_u=cross / (50 - 3),
    ...     sigma_ml=cross / 50,
    ...     llf=-25.0 * (2 * np.log(2 * np.pi) + logdet + 2),
    ...     nobs=50,
    ...     width=3,
    ... )
    >>> ratio = moments.nobs / (moments.nobs - moments.width)
    >>> bool(np.allclose(moments.sigma_u, ratio * moments.sigma_ml))
    True
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["_CointegrationMoments", "_VectorMoments"]


@dataclass(frozen=True, kw_only=True, slots=True)
class _VectorMoments:
    r"""Everything a multivariate least-squares fit yields before it is named.

    The families in this group differ in how they build a design matrix
    and in how they slice the coefficients back apart. They do not
    differ in what happens between those two steps, and holding that
    middle as one record is what keeps the concentrated Gaussian
    likelihood written once. A family that reimplemented it would
    eventually disagree with its siblings by a degrees-of-freedom
    convention, which is exactly the kind of divergence that does not
    announce itself.

    For a ``(nobs, k)`` target :math:`Y` and a ``(nobs, width)`` design
    :math:`X`, with :math:`n` rows and :math:`w` columns,

    .. math::

       \hat U = Y - X \hat B, \qquad
       \hat\Sigma_{\mathrm{ML}} = \frac{\hat U^\top \hat U}{n}, \qquad
       \hat\Sigma_u = \frac{\hat U^\top \hat U}{n - w},

    .. math::

       \log L = -\frac{n}{2} \Bigl( k \log 2\pi
       + \log \lvert \hat\Sigma_{\mathrm{ML}} \rvert + k \Bigr) .

    The likelihood is the Gaussian one with the covariance concentrated
    out, which is why it is a function of :math:`\hat\Sigma_{\mathrm{ML}}`
    alone.

    Attributes:
        coef: The ``(width, k)`` coefficient matrix as estimated.
        resid: Residuals aligned with the design rows.
        fittedvalues: ``design @ coef``, computed rather than differenced.
        sigma_u: Residual covariance with the degrees-of-freedom
            correction.
        sigma_ml: Residual covariance divided by the sample size.
        llf: Gaussian log likelihood concentrated over ``sigma_ml``.
        nobs: Design rows.
        width: Design columns, that is regressors per equation.

    Note:
        When the coefficients are a posterior mean under a prior,
        ``coef`` is that mean, the residuals are taken at it, and
        ``sigma_u`` divides by ``nobs`` less the effective number of
        parameters per equation, not by ``nobs - width``; the identity
        between the two covariances shown in the example then does not
        hold. The record itself validates nothing.

    See Also:
        * :meth:`~cultivars_engine._internals._models._VectorAutoRegressionModel._gaussian_moments`
          -- the least-squares producer, inherited by every vector
          family.
        * :meth:`~cultivars_engine._internals._models._VectorAutoRegressionModel._shrunk_moments`
          -- the producer under a prior.
        * :class:`_CointegrationMoments` -- the record of the
          reduced-rank problem.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> design = np.column_stack([np.ones(40), rng.standard_normal(40)])
        >>> target = rng.standard_normal((40, 2))
        >>> coef = np.linalg.lstsq(design, target, rcond=None)[0]
        >>> resid = target - design @ coef
        >>> cross = resid.T @ resid
        >>> logdet = float(np.linalg.slogdet(cross / 40)[1])
        >>> moments = _VectorMoments(
        ...     coef=coef,
        ...     resid=resid,
        ...     fittedvalues=design @ coef,
        ...     sigma_u=cross / 38,
        ...     sigma_ml=cross / 40,
        ...     llf=-20.0 * (2 * np.log(2 * np.pi) + logdet + 2),
        ...     nobs=40,
        ...     width=2,
        ... )
        >>> moments.coef.shape, moments.resid.shape
        ((2, 2), (40, 2))
        >>> bool(np.allclose(design.T @ moments.resid, 0.0))
        True
    """

    coef: npt.NDArray[np.float64]
    """Coefficient matrix as estimated, ``(width, k)``.

    Design columns down the rows, equations across the columns.
    """
    resid: npt.NDArray[np.float64]
    """Residuals, ``(nobs, k)``, aligned with the design rows."""
    fittedvalues: npt.NDArray[np.float64]
    """Fitted values ``design @ coef``, ``(nobs, k)``."""
    sigma_u: npt.NDArray[np.float64]
    """Residual covariance with the degrees-of-freedom correction, ``(k, k)``.

    The cross product of the residuals over ``nobs - width``, or over
    ``nobs`` less the effective parameters per equation under a prior.
    """
    sigma_ml: npt.NDArray[np.float64]
    """Residual covariance divided by the sample size, ``(k, k)``.

    The maximum-likelihood estimate, and the one the likelihood and the
    information criteria are computed from.
    """
    llf: float
    """Gaussian log likelihood, concentrated over ``sigma_ml``."""
    nobs: int
    """Number of design rows.

    The effective sample, after the rows lost to lags.
    """
    width: int
    """Number of design columns, the regressors of each equation."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _CointegrationMoments:
    r"""The reduced-rank problem's solution, before a rank is chosen.

    Holds what the eigenvalue problem produces plus the three blocks the
    short-run regression is built from. Separated from the fit because
    none of it depends on the rank: every candidate rank reads the same
    eigenvectors, which is what makes a rank test cheap once the
    decomposition is done.

    With :math:`R_0` and :math:`R_1` the residuals of the differences
    and of the lagged levels after both are regressed on the short-run
    terms, and :math:`S_{ij} = R_i^\top R_j / T`, the eigenvalues solve

    .. math::

       \bigl\lvert \lambda S_{11} - S_{10} S_{00}^{-1} S_{01} \bigr\rvert
       = 0, \qquad 1 > \lambda_1 \ge \lambda_2 \ge \cdots \ge 0 ,

    and the eigenvectors are scaled so that
    :math:`\beta^\top S_{11} \beta = I`. A cointegrating rank :math:`r`
    takes the first :math:`r` columns, and the trace statistic for that
    rank is :math:`-T \sum_{i > r} \log(1 - \lambda_i)`.

    Attributes:
        eigenvalues: Squared canonical correlations, descending.
        eigenvectors: Candidate cointegrating vectors, normalized so that
            :math:`\beta^\top S_{11} \beta` is the identity. The leading
            columns match :attr:`eigenvalues`.
        levels: The lagged levels block, with any restricted deterministic
            column appended.
        differences: The contemporaneous differences being explained.
        short_run: Unrestricted deterministic terms and lagged
            differences.
        s00: Residual second moment of the differences.
        nobs: Effective sample.

    Note:
        There are :math:`k` eigenvalues, one for each modelled variable,
        but ``eigenvectors`` is square in the width of ``levels``, which
        is wider than :math:`k` when a restricted constant or trend, or
        foreign levels, are in the cointegrating space. The columns past
        the first :math:`k` belong to zero eigenvalues and are not
        candidates. The eigenvalues are clipped into
        :math:`[0, 1 - 10^{-15}]`, so the logarithm in the statistics is
        always finite.

    See Also:
        * :meth:`._VectorErrorCorrectionModel._cointegration_moments`
          -- which computes one.
        * :meth:`~cultivars_engine._internals._models._VectorErrorCorrectionModel.rank_test`
          -- which reads the eigenvalues for every candidate rank.
        * :class:`_VectorMoments` -- the record of the unrestricted
          regression.

    References:
        Johansen, S. (1991). Estimation and hypothesis testing of
        cointegration vectors in Gaussian vector autoregressive models.
        *Econometrica*, 59(6), 1551-1580.

    Example:
        The trace statistics of every rank come from the eigenvalues
        alone:

        >>> import numpy as np
        >>> moments = _CointegrationMoments(
        ...     eigenvalues=np.array([0.30, 0.05]),
        ...     eigenvectors=np.eye(2),
        ...     levels=np.zeros((100, 2)),
        ...     differences=np.zeros((100, 2)),
        ...     short_run=np.zeros((100, 1)),
        ...     s00=np.eye(2),
        ...     nobs=100,
        ... )
        >>> tail = np.log(1.0 - moments.eigenvalues)[::-1].cumsum()[::-1]
        >>> (-moments.nobs * tail).round(2)
        array([40.8 ,  5.13])
    """

    eigenvalues: npt.NDArray[np.float64]
    """Squared canonical correlations, descending, one per modelled variable.

    Between the differences and the lagged levels, after the short-run
    terms are removed from both.
    """
    eigenvectors: npt.NDArray[np.float64]
    r"""Candidate cointegrating vectors, one per column.

    The leading columns are in the order of ``eigenvalues``. Normalized
    so that :math:`\beta^\top S_{11} \beta` is the identity.
    """
    levels: npt.NDArray[np.float64]
    """The lagged-levels block, one row per effective observation.

    Any restricted deterministic column is appended on the right.
    """
    differences: npt.NDArray[np.float64]
    """The contemporaneous differences being explained, ``(nobs, k)``."""
    short_run: npt.NDArray[np.float64]
    """Unrestricted deterministic terms and lagged differences.

    Zero columns wide when the model has neither.
    """
    s00: npt.NDArray[np.float64]
    """Residual second-moment matrix of the differences, ``(k, k)``.

    Taken after the short-run terms are removed and divided by ``nobs``.
    """
    nobs: int
    """Effective sample size, the rows of ``levels``."""
