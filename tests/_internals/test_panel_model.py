# filepath: /tests/_internals/test_panel_model.py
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
"""Tests for the panel model's effects choice and its type."""

from __future__ import annotations

import inspect
from typing import Any, get_args

import numpy as np
import pytest

from cultivars_engine._core._types import PanelEffects
from cultivars_engine._internals._fits import _VectorAutoRegressionFit
from cultivars_engine._internals._models import _PanelVectorAutoRegressionModel
from cultivars_engine.exceptions import SpecificationError


class _PanelVAR(_PanelVectorAutoRegressionModel[_VectorAutoRegressionFit]):
    """Concrete panel VAR that returns the engine fit record."""

    def fit(self) -> _VectorAutoRegressionFit:
        """Return the family fit.

        Returns:
            The pooled least-squares fit record.
        """
        return self._fit_family()


def _panel(n_units: int = 4, nobs: int = 60, k: int = 2) -> np.ndarray:
    """A balanced panel of white noise."""
    return np.random.default_rng(0).standard_normal((n_units, nobs, k))


def test_effects_property_is_annotated_with_the_literal_alias() -> None:
    """The property returns ``PanelEffects``, so a result can store it under that type."""
    getter = _PanelVectorAutoRegressionModel.effects.fget
    assert getter is not None
    assert inspect.get_annotations(getter, eval_str=True)["return"] is PanelEffects


@pytest.mark.parametrize("effects", get_args(PanelEffects.__value__))
def test_effects_property_returns_the_stated_choice(effects: PanelEffects) -> None:
    """Every member of the alias is accepted and read back unchanged."""
    assert _PanelVAR(_panel(), order=1, effects=effects).effects == effects


def test_a_choice_outside_the_alias_is_refused() -> None:
    """The runtime check and the alias name the same two values."""
    misspelt: Any = "units"
    with pytest.raises(SpecificationError, match=r"effects must be one of \('none', 'unit'\)"):
        _PanelVAR(_panel(), order=1, effects=misspelt)
