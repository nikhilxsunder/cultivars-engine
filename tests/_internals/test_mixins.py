# filepath: /tests/_internals/test_mixins.py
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
"""Tests for the vector inference mixin's portmanteau degrees of freedom.

The Ljung-Box statistic over ``lags`` autocovariances of a ``k``-variable
system has ``k * k * lags`` terms, less ``k`` for every regressor per equation
charged against it. The charge is the design width by default and a result
may state a smaller one.

An incomplete conditional result is also refused at class creation with the
package ``SpecificationError`` rather than a bare ``TypeError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from cultivars_engine._internals._mixins import _ConditionalSystemMixin, _VectorInferenceMixin
from cultivars_engine._internals._results import _VectorResult
from cultivars_engine.exceptions import SpecificationError


@dataclass(frozen=True, kw_only=True, slots=True)
class _Plain(_VectorResult, _VectorInferenceMixin):
    """A vector result that charges its whole design."""


@dataclass(frozen=True, kw_only=True, slots=True)
class _WithDummies(_VectorResult, _VectorInferenceMixin):
    """A vector result whose design leads with columns that are not dynamic."""

    n_dummies: int

    @property
    def _portmanteau_regressors(self) -> int:
        """Design columns less the leading dummies."""
        return int(self.design.shape[1]) - self.n_dummies


def _fields(n_dummies: int) -> dict[str, Any]:
    """Fields of a two-variable, one-lag result with ``n_dummies`` extra design columns.

    Args:
        n_dummies: Leading design columns that are not lags.

    Returns:
        Keyword arguments for a vector result.
    """
    rng = np.random.default_rng(0)
    nobs, k = 200, 2
    resid: npt.NDArray[np.float64] = rng.standard_normal((nobs, k))
    return {
        "endog": rng.standard_normal((nobs + 1, k)),
        "names": ("y1", "y2"),
        "order": 1,
        "trend": "n",
        "sigma_u": np.eye(k),
        "sigma_ml": np.eye(k),
        "resid": resid,
        "fittedvalues": np.zeros((nobs, k)),
        "design": rng.standard_normal((nobs, n_dummies + k)),
        "llf": 0.0,
        "nobs": nobs,
        "n_params": 0.0,
        "posterior": None,
        "prior_label": "none",
    }


def test_portmanteau_charges_the_design_width_by_default() -> None:
    """With no override the degrees of freedom are unchanged: ``k*k*lags - k*width``."""
    result = _Plain(**_fields(n_dummies=0))
    assert result._portmanteau_regressors == 2
    assert result.portmanteau_test(4).df == 2 * 2 * 4 - 2 * 2


def test_portmanteau_refuses_when_dummies_consume_every_degree_of_freedom() -> None:
    """Six dummies and two lags leave nothing at four lags, as the panel result found."""
    result = _Plain(**_fields(n_dummies=6))
    with pytest.raises(SpecificationError, match="8 fitted parameters per equation"):
        result.portmanteau_test(4)


def test_portmanteau_charges_only_what_the_result_states() -> None:
    """A result that states its dynamic regressors is charged for those alone."""
    fields = _fields(n_dummies=6)
    plain = _Plain(**fields)
    stated = _WithDummies(n_dummies=6, **fields)
    test = stated.portmanteau_test(4)
    assert test.df == 2 * 2 * 4 - 2 * 2
    assert test.statistic == pytest.approx(plain.portmanteau_test(10).statistic, rel=10.0)
    assert 0.0 <= test.pvalue <= 1.0


def test_conditional_system_mixin_refuses_an_unaccounted_member() -> None:
    """An incomplete conditional result fails at class creation with SpecificationError."""
    with pytest.raises(SpecificationError, match=r"_Incomplete mixes in _ConditionalSystemMixin"):

        class _Incomplete(_ConditionalSystemMixin):
            """A conditional result that supplies none of the propagation refusals."""
