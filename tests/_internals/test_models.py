# filepath: /tests/_internals/test_models.py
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
r"""Tests for Box-Jenkins and vector error-correction models.

A VECM of rank :math:`r` restricts the :math:`k \times K_c` long-run matrix of
the levels VAR to rank :math:`r`, which removes :math:`(k - r)(K_c - r)` free
parameters. :math:`K_c` counts the rows of ``beta``: the variables plus any
restricted deterministic term. The identity is checked against an
independently fitted VAR rather than against the formula in the estimator.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cultivars_engine._core._types import CointegrationTrend, Trend
from cultivars_engine._internals._fits import (
    _BoxJenkinsFit,
    _FractionalVarianceFit,
    _VectorAutoRegressionFit,
    _VectorErrorCorrectionFit,
)
from cultivars_engine._internals._models import (
    _BoxJenkinsModel,
    _FractionalVarianceModel,
    _VectorAutoRegressionModel,
    _VectorErrorCorrectionModel,
)
from cultivars_engine.exceptions import SpecificationError

_CASES: tuple[CointegrationTrend, ...] = (
    "none",
    "restricted_constant",
    "constant",
    "restricted_trend",
    "trend",
)

# The levels-VAR trend that leaves each case's restricted term unrestricted.
_LEVELS_TREND: dict[CointegrationTrend, Trend] = {
    "none": "n",
    "restricted_constant": "c",
    "constant": "c",
    "restricted_trend": "ct",
    "trend": "ct",
}


class _SARIMAX(_BoxJenkinsModel[_BoxJenkinsFit]):
    """Concrete SARIMAX that returns the engine fit record."""

    def fit(self) -> _BoxJenkinsFit:
        """Return the family fit.

        Returns:
            The maximum-likelihood fit record.
        """
        return self._fit_family()


class _FIGARCH(_FractionalVarianceModel[_FractionalVarianceFit]):
    """Concrete FIGARCH that returns the engine fit record."""

    def fit(self) -> _FractionalVarianceFit:
        """Return the family fit.

        Returns:
            The maximum-likelihood fit record.
        """
        return self._fit_family()


class _VAR(_VectorAutoRegressionModel[_VectorAutoRegressionFit]):
    """Concrete VAR that returns the engine fit record."""

    def fit(self) -> _VectorAutoRegressionFit:
        """Return the family fit.

        Returns:
            The least-squares fit record.
        """
        return self._fit_family()


class _VECM(_VectorErrorCorrectionModel[_VectorErrorCorrectionFit]):
    """Concrete VECM that returns the engine fit record."""

    def fit(self) -> _VectorErrorCorrectionFit:
        """Return the family fit.

        Returns:
            The Johansen fit record.
        """
        return self._fit_family()


def _random_walks(nobs: int, k: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """Simulate independent Gaussian random walks.

    Args:
        nobs: Rows.
        k: Columns.
        seed: Generator seed.

    Returns:
        A ``(nobs, k)`` panel of levels.
    """
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((nobs, k)), axis=0)


def test_box_jenkins_names_malformed_seasonal_order() -> None:
    """Report the seasonal argument when its tuple has the wrong length."""
    with pytest.raises(SpecificationError, match=r"^seasonal_order must have 4 elements"):
        _SARIMAX(
            np.arange(12.0),
            order=(0, 0, 0),
            seasonal_order=(0, 0, 0),  # type: ignore[arg-type]  # Exercise invalid input.
        )


@settings(max_examples=60, deadline=None)
@given(
    k=st.integers(min_value=2, max_value=4),
    order=st.integers(min_value=1, max_value=3),
    case=st.sampled_from(_CASES),
    data=st.data(),
)
def test_vecm_n_params_equals_var_less_rank_restrictions(
    k: int, order: int, case: CointegrationTrend, data: st.DataObject
) -> None:
    """Match the levels VAR less the ``(k - r)(K_c - r)`` rank restrictions."""
    rank = data.draw(st.integers(min_value=0, max_value=k - 1), label="rank")
    y = _random_walks(200, k)
    vecm = _VECM(y, order=order, rank=rank, cointegration_trend=case)
    var = _VAR(y, order=order, trend=_LEVELS_TREND[case])
    k_coint = vecm.k_cointegrating
    expected = var.fit().n_params - (k - rank) * (k_coint - rank)
    assert vecm.fit().n_params == expected


def test_vecm_n_params_counts_beta_in_the_issue_example() -> None:
    """Count 12 for VECM(2, r=1) on two variables, the VAR(2)'s 13 less one."""
    y = _random_walks(200, 2)
    vecm = _VECM(y, order=2, rank=1, cointegration_trend="constant")
    var = _VAR(y, order=2, trend="c")
    assert var.fit().n_params == 13
    assert vecm.fit().n_params == 12


def test_vecmx_n_params_counts_the_exogenous_rows_of_beta() -> None:
    """Count ``r (k_y + k_x - r)`` free entries of beta in the conditional model.

    With ``k_y = 2``, ``k_x = 1``, two levels lags, rank one, a constant and the
    contemporaneous difference, each equation carries a constant, three lagged
    differences, one impact and one loading (12 in all); the normalized beta
    ``(1, b2, b3)`` adds 2 and the covariance 3, for 17.
    """
    y = _random_walks(200, 3)
    vecmx = _VECM(y[:, :2], order=2, rank=1, cointegration_trend="constant", exog=y[:, 2:])
    assert vecmx.fit().n_params == 17


def test_vecmx_n_params_adds_a_restricted_row() -> None:
    """Add ``r`` for a restricted constant on top of the exogenous rows.

    Same system as above with the constant restricted: the short-run constant
    leaves each equation (10 in all), beta gains a fourth row so its free
    entries rise to ``1 * (4 - 1) = 3``, and the covariance adds 3, for 16.
    """
    y = _random_walks(200, 3)
    vecmx = _VECM(
        y[:, :2], order=2, rank=1, cointegration_trend="restricted_constant", exog=y[:, 2:]
    )
    assert vecmx.fit().n_params == 16


@pytest.mark.parametrize(
    ("mean", "ar_lags", "ma_lags", "expected"),
    [("zero", 0, 0, 4), ("constant", 0, 0, 5), ("constant", 1, 1, 7)],
)
def test_figarch_n_params_counts_omega(
    mean: str, ar_lags: int, ma_lags: int, expected: int
) -> None:
    """Count omega, phi, d and beta on top of the mean block.

    The issue's examples: a constant mean reported 4 against five estimated
    coefficients, a zero mean 3 against four, and an ARMA(1, 1) mean 6 against
    seven.
    """
    y = np.random.default_rng(0).standard_normal(600)
    fit = _FIGARCH(y, mean=mean, ar_lags=ar_lags, ma_lags=ma_lags).fit()
    n_mean = int(fit.const is not None) + fit.ar_params.size + fit.ma_params.size
    assert fit.n_params == n_mean + 4 == expected
