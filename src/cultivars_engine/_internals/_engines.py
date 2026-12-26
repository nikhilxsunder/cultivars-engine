# filepath: /src/cultivars_engine/_internals/_engines.py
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
r"""Engines: training backends that turn features and a target into a map.

The neural mean-function models split training from prediction. An
engine owns training: given a design matrix of lagged values and a
target it fits a learner and returns a predictor, which the model
then treats as given
(:mod:`~cultivars_engine._internals._predictors`).
:class:`MeanFunctionEngine` is the contract and
:class:`NumpyMLPEngine` the reference implementation, a
single-hidden-layer perceptron trained by L-BFGS with an analytic
gradient and no dependency beyond NumPy and SciPy. Its objective, on
standardized inputs :math:`\tilde x_i` and target :math:`\tilde y_i`,
is

.. math::

   L(W_1, b_1, w_2, b_2) = \frac{1}{2n} \sum_{i=1}^{n}
   \bigl( \tilde m(\tilde x_i) - \tilde y_i \bigr)^2
   + \frac{\alpha}{2} \bigl( \lVert W_1 \rVert_F^2
   + \lVert w_2 \rVert^2 \bigr), \qquad
   \tilde m(\tilde x) = a(\tilde x^\top W_1 + b_1)\, w_2 + b_2 ,

with :math:`a` the activation and the biases left unpenalized.

Two commitments shape the module. First, the contract is one method
wide, ``fit(features, target)``, so that a learner from another
library is adapted to it in a few lines and the models need no
knowledge of how it was trained. Second, the reference engine is
deterministic by default: its seed is a field with the value ``0``,
so two fits of the same data return the same weights, and a result
built on it can be reproduced.

Layout. :class:`MeanFunctionEngine` first, then
:class:`NumpyMLPEngine`. The models that call an engine are
:class:`~cultivars_engine._internals._models._NeuralAutoRegressionModel`
and
:class:`~cultivars_engine._internals._models._NeuralThresholdModel`,
the second of which trains one predictor on each side of its
threshold.

Example:
    The reference engine recovers a smooth function of two features,
    and fits the same weights twice:

    >>> import numpy as np
    >>> from cultivars_engine._internals._engines import NumpyMLPEngine
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((200, 2))
    >>> y = np.tanh(x[:, 0]) - 0.5 * x[:, 1] + 0.1 * rng.standard_normal(200)
    >>> predictor = NumpyMLPEngine(hidden_units=4).fit(x, y)
    >>> bool(np.var(y - predictor.predict(x)) < 0.05 * np.var(y))
    True
    >>> again = NumpyMLPEngine(hidden_units=4).fit(x, y)
    >>> bool(np.array_equal(predictor.w1, again.w1))
    True
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from .._core._defaults import _DEFAULT_MAX_ITER
from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._predictors import MeanPredictor, _FittedMLP

__all__ = [
    "MeanFunctionEngine",
    "NumpyMLPEngine",
]


@runtime_checkable
class MeanFunctionEngine(Protocol):
    """The plug-in training backend for a nonlinear mean function.

    Any object exposing ``fit(features, target) -> MeanPredictor``
    satisfies the contract, so a torch / jax / sklearn learner drops in
    by adapting to this one method. The model calls ``fit`` once for a
    neural autoregression and once per regime for the threshold variant,
    with the lagged values as features and the current value as target.

    Note:
        The protocol is ``runtime_checkable``, so ``isinstance`` asks
        only whether the object has an attribute named ``fit``. The
        models make that check on the engine they are given and none on
        what ``fit`` returns.

    See Also:
        * :class:`~cultivars.univariate.mean_function.MeanFunctionEngine` --
          the public name of this class.
        * :class:`~cultivars_engine._internals._engines.NumpyMLPEngine` --
          the reference implementation and the default of the models.
        * :class:`~cultivars_engine._internals._predictors.MeanPredictor`
          -- what ``fit`` returns.
        * :class:`~cultivars_engine._internals._models._MeanFunctionModel`
          -- the model base that holds an engine.

    Example:
        A least-squares learner adapted to the contract:

        >>> import numpy as np
        >>> from cultivars_engine._internals._predictors import MeanPredictor
        >>> class Linear:
        ...     def __init__(self, beta):
        ...         self.beta, self.n_parameters = beta, beta.size
        ...
        ...     def predict(self, features):
        ...         return self.beta[0] + np.asarray(features) @ self.beta[1:]
        >>> class LinearEngine:
        ...     def fit(self, features, target):
        ...         design = np.column_stack([np.ones(len(features)), features])
        ...         return Linear(np.linalg.lstsq(design, target, rcond=None)[0])
        >>> isinstance(LinearEngine(), MeanFunctionEngine)
        True
        >>> x = np.arange(10.0).reshape(-1, 1)
        >>> predictor = LinearEngine().fit(x, 1.0 + 2.0 * x[:, 0])
        >>> isinstance(predictor, MeanPredictor), predictor.beta.round(6).tolist()
        (True, [1.0, 2.0])
    """

    def fit(
        self, features: npt.NDArray[np.float64], target: npt.NDArray[np.float64]
    ) -> MeanPredictor:
        """Fit the learner and return a predictor.

        Args:
            features: Design matrix, ``(n, k)``.
            target: Response, ``(n,)``, aligned with the rows of
                ``features``.

        Returns:
            A fitted predictor. The models that call this do not check the
            return against the
            :class:`~cultivars_engine._internals._predictors.MeanPredictor`
            protocol.
        """
        ...


@dataclass(frozen=True)
class NumpyMLPEngine:
    r"""Reference :class:`MeanFunctionEngine`: an L-BFGS-trained MLP.

    One hidden layer, linear output, L2 penalty on weights but not
    biases. Inputs and target are standardized internally for
    conditioning. The objective is non-convex, so training restarts from
    several random initializations and keeps the best; the analytic
    gradient is supplied to the optimizer rather than relying on finite
    differences.

    With :math:`k` features, :math:`h` hidden units, activation
    :math:`a` and standardized data :math:`(\tilde x_i, \tilde y_i)`, the
    objective is

    .. math::

       L = \frac{1}{2n} \sum_{i=1}^{n}
       \bigl( a(\tilde x_i^\top W_1 + b_1)\, w_2 + b_2 - \tilde y_i
       \bigr)^2 + \frac{\alpha}{2} \bigl( \lVert W_1 \rVert_F^2
       + \lVert w_2 \rVert^2 \bigr) ,

    over :math:`k h + 2 h + 1` parameters. Each restart draws
    :math:`W_1` from :math:`\mathcal{N}(0, 1/k)` and :math:`w_2` from
    :math:`\mathcal{N}(0, 0.25)` and starts the biases at zero.

    Args:
        hidden_units: Number of hidden units.
        activation: ``"tanh"`` or ``"relu"``.
        alpha: L2 penalty on the weights.
        max_iter: Maximum L-BFGS iterations per restart.
        n_restarts: Number of random initializations.
        seed: Seed for the initialization RNG.

    Raises:
        SpecificationError: If ``hidden_units < 1``, ``n_restarts < 1``,
            or the activation is unrecognized.

    Note:
        ``alpha`` and ``max_iter`` are not validated, and the optimizer's
        convergence flag is not consulted: a restart that stops at the
        iteration cap is accepted like any other. A negative ``alpha``
        makes the objective unbounded below and the fitted weights
        overflow; a ``max_iter`` of zero or less returns the random
        start. A ``hidden_units`` that is not an integer passes the check
        here and fails in ``fit`` with a raw ``TypeError``.

        Because the penalty is applied on the standardized scale, a fit
        is invariant to an affine rescaling of any feature or of the
        target, up to the optimizer's tolerance.

    See Also:
        * :class:`~cultivars_engine._internals._predictors._FittedMLP` --
          the predictor ``fit`` returns.
        * :class:`~cultivars_engine._internals._models._NeuralAutoRegressionModel`
          and
          :class:`~cultivars_engine._internals._models._NeuralThresholdModel`
          -- the models that train through an engine.
        * :data:`~cultivars_engine._core._defaults._DEFAULT_MAX_ITER` --
          the default iteration cap.
        * :class:`~cultivars.univariate.mean_function.ARNN` -- the public
          model whose default engine this is.

    Example:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((80, 2))
        >>> y = np.tanh(x[:, 0]) + 0.1 * rng.standard_normal(80)
        >>> predictor = NumpyMLPEngine(hidden_units=3).fit(x, y)
        >>> predictor.n_parameters, predictor.predict(x).shape
        (13, (80,))

        An activation outside the two names is refused at construction:

        >>> NumpyMLPEngine(activation="gelu")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: activation must be 'tanh' or 'relu'; ...
    """

    hidden_units: int = 8
    """Number of hidden units :math:`h`; at least 1."""
    activation: str = "tanh"
    """Hidden activation, ``"tanh"`` or ``"relu"``."""
    alpha: float = 1e-4
    """L2 penalty on both weight blocks; the biases are not penalized.

    Applied to the weights of the standardized problem. Not validated.
    """
    max_iter: int = _DEFAULT_MAX_ITER
    """Maximum L-BFGS iterations per restart.

    Reaching it is not reported. Not validated.
    """
    n_restarts: int = 3
    """Number of random initializations; the lowest final loss is kept."""
    seed: int | None = 0
    """Seed of the initialization generator.

    The default of ``0`` makes a fit reproducible; ``None`` draws fresh
    entropy on every call.
    """

    def __post_init__(self) -> None:
        """Validate the engine configuration.

        Raises:
            SpecificationError: If ``hidden_units < 1``, ``n_restarts < 1``,
                or the activation is unrecognized.
        """
        if self.hidden_units < 1:
            raise SpecificationError(f"hidden_units must be >= 1; got {self.hidden_units}.")
        if self.n_restarts < 1:
            raise SpecificationError(f"n_restarts must be >= 1; got {self.n_restarts}.")
        if self.activation not in ("tanh", "relu"):
            raise SpecificationError(
                f"activation must be 'tanh' or 'relu'; got {self.activation!r}."
            )

    def fit(self, features: npt.NDArray[np.float64], target: npt.NDArray[np.float64]) -> _FittedMLP:
        r"""Train the MLP and return a fitted predictor.

        Standardizes the features column by column and the target, with a
        scale of one substituted for a column or target that does not vary,
        then minimizes the penalized squared error from ``n_restarts``
        random starts and keeps the lowest loss. The weights are returned on
        the standardized scale together with the constants, so the predictor
        maps raw features to the scale of the raw target:

        .. math::

           m(x) = \bar y + s_y \Bigl( a\bigl( ((x - \bar x) \oslash s_x)^\top
           W_1 + b_1 \bigr)\, w_2 + b_2 \Bigr) .

        Args:
            features: Design matrix of shape ``(n, k)``.
            target: Response of shape ``(n,)``.

        Returns:
            The fitted
            :class:`~cultivars_engine._internals._predictors._FittedMLP`,
            with a parameter count of ``k * h + 2 * h + 1``.

        Raises:
            DimensionError: If ``features`` is not two-dimensional, or
                ``target`` is not one-dimensional and of the same length.
            NumericalError: If inputs are non-finite, or no restart returns
                a finite loss. Reaching the iteration cap is not an error.

        Note:
            A sample with no rows or no columns raises a raw
            ``ZeroDivisionError``. The generator is rebuilt from ``seed`` on
            every call, so with an integer seed two calls on the same data
            return the same predictor.

        Example:
            A column that does not vary is given a scale of one and does no
            harm:

            >>> import numpy as np
            >>> rng = np.random.default_rng(0)
            >>> x = np.column_stack([rng.standard_normal(60), np.full(60, 3.0)])
            >>> y = 2.0 * x[:, 0] + 0.1 * rng.standard_normal(60)
            >>> predictor = NumpyMLPEngine(hidden_units=2).fit(x, y)
            >>> float(predictor.x_scale[1]), predictor.predict(x).shape
            (1.0, (60,))

            The target must be aligned with the rows:

            >>> NumpyMLPEngine().fit(x, y[:-1])  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            cultivars_engine.exceptions.DimensionError: target must be 1-D and aligned with ...
        """
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        if x.ndim != 2:
            raise DimensionError(f"features must be 2-D (n, k); got shape {x.shape}.")
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise DimensionError(
                f"target must be 1-D and aligned with features; got {y.shape} vs {x.shape}."
            )
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise NumericalError("features/target contain non-finite values.")

        n, k = x.shape
        h = self.hidden_units
        x_mean = x.mean(axis=0)
        x_std = x.std(axis=0)
        x_scale = np.where(x_std > 0.0, x_std, 1.0)
        y_mean = float(y.mean())
        y_scale = float(y.std()) if y.std() > 0.0 else 1.0
        xs = (x - x_mean) / x_scale
        ys = (y - y_mean) / y_scale

        n_w1, n_b1, n_w2 = k * h, h, h
        size = n_w1 + n_b1 + n_w2 + 1

        def unpack(
            theta: npt.NDArray[np.float64],
        ) -> tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            float,
        ]:
            """Split a flat parameter vector into ``(w1, b1, w2, b2)``."""
            return (
                theta[:n_w1].reshape(k, h),
                theta[n_w1 : n_w1 + n_b1],
                theta[n_w1 + n_b1 : n_w1 + n_b1 + n_w2],
                float(theta[-1]),
            )

        def loss_and_grad(
            theta: npt.NDArray[np.float64],
        ) -> tuple[float, npt.NDArray[np.float64]]:
            """Penalized half mean squared error and its gradient at ``theta``."""
            w1, b1, w2, b2 = unpack(theta)
            z1 = xs @ w1 + b1
            a1 = _FittedMLP._activation(z1, self.activation)
            resid = (a1 @ w2 + b2) - ys
            mse = 0.5 * float(resid @ resid) / n
            penalty = 0.5 * self.alpha * (float(w1.ravel() @ w1.ravel()) + float(w2 @ w2))
            d_pred = resid / n
            g_w2 = a1.T @ d_pred + self.alpha * w2
            g_b2 = float(d_pred.sum())
            d_z1 = np.outer(d_pred, w2) * _FittedMLP._activation_grad(z1, self.activation)
            g_w1 = xs.T @ d_z1 + self.alpha * w1
            g_b1 = d_z1.sum(axis=0)
            return mse + penalty, np.concatenate([g_w1.ravel(), g_b1, g_w2, [g_b2]])

        rng = np.random.default_rng(self.seed)
        best_theta: npt.NDArray[np.float64] | None = None
        best_loss = np.inf
        w1_scale = np.sqrt(1.0 / k)
        for _ in range(self.n_restarts):
            theta0 = np.concatenate(
                [
                    rng.normal(0.0, w1_scale, size=n_w1),
                    np.zeros(n_b1),
                    rng.normal(0.0, 0.5, size=n_w2),
                    [0.0],
                ]
            )
            result = minimize(
                loss_and_grad,
                theta0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": self.max_iter},
            )
            if float(result.fun) < best_loss:
                best_loss = float(result.fun)
                best_theta = np.asarray(result.x, dtype=np.float64)
        if best_theta is None:
            raise NumericalError("MLP training produced no finite solution.")

        w1, b1, w2, b2 = unpack(best_theta)
        return _FittedMLP(
            w1=w1.copy(),
            b1=b1.copy(),
            w2=w2.copy(),
            b2=b2,
            x_mean=x_mean,
            x_scale=x_scale,
            y_mean=y_mean,
            y_scale=y_scale,
            activation=self.activation,
            _n_parameters=size,
        )
