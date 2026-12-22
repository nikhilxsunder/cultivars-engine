# filepath: /tests/_internals/test_results.py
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
r"""Tests for the result records: read-only arrays and the closed-system surface.

A fitted result is a record of what was estimated, so nothing a caller does
with it afterwards may change it. The posterior family exposes the
moving-average member of the closed-system surface at its posterior-mean
coefficients, which is what lets a shrunk VAR feed the tools that read a
reduced form at a point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest

from cultivars_engine._core._matrices import _moving_average_from_stack
from cultivars_engine._internals._results import _VectorPosteriorDrawsResult, _VectorResult
from cultivars_engine.exceptions import SpecificationError


@dataclass(frozen=True, kw_only=True, slots=True)
class _Draws(_VectorPosteriorDrawsResult):
    """The two fields of a posterior record that the moving-average member reads."""

    names: tuple[str, ...]
    coefficients: npt.NDArray[np.float64]


def _vector_result(seed: int = 0) -> tuple[_VectorResult, dict[str, npt.NDArray[np.float64]]]:
    """Build a small vector result and return it with the arrays it was built from.

    Args:
        seed: Generator seed.

    Returns:
        The result, and the caller-side arrays keyed by field name.
    """
    rng = np.random.default_rng(seed)
    arrays = {
        "endog": rng.standard_normal((30, 2)),
        "sigma_u": np.eye(2),
        "sigma_ml": np.eye(2),
        "resid": rng.standard_normal((29, 2)),
        "fittedvalues": rng.standard_normal((29, 2)),
        "design": rng.standard_normal((29, 3)),
    }
    result = _VectorResult(
        names=("y1", "y2"),
        order=1,
        trend="c",
        llf=0.0,
        nobs=29,
        n_params=9.0,
        posterior=None,
        prior_label="none",
        **arrays,
    )
    return result, arrays


@pytest.mark.parametrize(
    "name", ["endog", "sigma_u", "sigma_ml", "resid", "fittedvalues", "design"]
)
def test_vector_result_arrays_cannot_be_written_through_the_result(name: str) -> None:
    """Assigning into a field, or into a slice of it, raises instead of corrupting the record."""
    result, _ = _vector_result()
    field = getattr(result, name)
    with pytest.raises(ValueError, match="read-only"):
        field[0, 0] = 99.0
    with pytest.raises(ValueError, match="read-only"):
        field[:1][0, 0] = 99.0


def test_vector_result_does_not_copy_or_lock_the_arrays_it_was_given() -> None:
    """The record holds views: no memory is copied and the source stays writable."""
    result, arrays = _vector_result()
    for name, source in arrays.items():
        held = getattr(result, name)
        assert np.shares_memory(held, source)
        assert source.flags.writeable
        np.testing.assert_array_equal(held, source)


def test_vector_result_copy_is_writable() -> None:
    """A copy is the caller's own array."""
    result, _ = _vector_result()
    own = result.resid.copy()
    own[0, 0] = 99.0
    assert result.resid[0, 0] != 99.0


def test_posterior_ma_representation_is_that_of_the_posterior_mean_stack() -> None:
    """The matrices are the moving-average matrices of ``coefficients``."""
    stack = np.array([[[0.5, 0.1], [0.0, 0.3]], [[0.1, 0.0], [0.05, 0.1]]])
    draws = _Draws(names=("y1", "y2"), coefficients=stack)
    psi = draws.ma_representation(6)
    assert psi.shape == (7, 2, 2)
    np.testing.assert_array_equal(psi[0], np.eye(2))
    np.testing.assert_allclose(psi[1], stack[0])
    np.testing.assert_allclose(psi[2], stack[0] @ stack[0] + stack[1])
    np.testing.assert_allclose(psi, _moving_average_from_stack(stack, 7))


def test_posterior_ma_representation_of_a_scalar_autoregression_is_geometric() -> None:
    """With one lag and one variable the matrices are the powers of the coefficient."""
    draws = _Draws(names=("y",), coefficients=np.array([[[0.5]]]))
    np.testing.assert_allclose(draws.ma_representation(4)[:, 0, 0], 0.5 ** np.arange(5))


def test_posterior_ma_representation_at_order_zero_is_the_identity_impulse() -> None:
    """White noise responds at impact and not after."""
    draws = _Draws(names=("y1", "y2"), coefficients=np.zeros((0, 2, 2)))
    psi = draws.ma_representation(3)
    np.testing.assert_array_equal(psi[0], np.eye(2))
    assert not psi[1:].any()


@pytest.mark.parametrize(
    ("horizon", "message"),
    [
        (-1, r"horizon must be >= 0; got -1\."),
        (2.5, r"horizon must be an integer; got 2\.5\."),
        (True, r"horizon must be an integer; got True\."),
    ],
)
def test_posterior_ma_representation_refuses_a_malformed_horizon(
    horizon: int, message: str
) -> None:
    """A negative, fractional or boolean horizon is refused by name."""
    draws = _Draws(names=("y",), coefficients=np.array([[[0.5]]]))
    with pytest.raises(SpecificationError, match=message):
        draws.ma_representation(horizon)


def test_posterior_result_exposes_the_closed_system_members() -> None:
    """The seven members an identification source is read through are all present."""
    for member in (
        "names",
        "nobs",
        "sigma_u",
        "resid",
        "coefficients",
        "k_endog",
        "ma_representation",
    ):
        assert member in _VectorPosteriorDrawsResult.__annotations__ or hasattr(
            _VectorPosteriorDrawsResult, member
        ), member
