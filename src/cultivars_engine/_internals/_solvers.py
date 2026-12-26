# filepath: /src/cultivars_engine/_internals/_solvers.py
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
"""Solvers: the routines that turn a stated problem into its solution.

Eight routines of three kinds, each taking a problem that is already
fully stated -- an objective, a set of fitted unit equations, a
design and a prior, a spectral density, a system of equilibrium
conditions -- and returning the object that solves it.

Two commitments shape the module. First, a solver holds no
model-specific choice. The algorithm and the options of an
optimization belong to the objective; the prior of a posterior
belongs to the prior object; the equations of a model belong to its
specification. Second, the closed forms are computed as closed
forms: the conjugate update returns its exact marginal likelihood,
the global stack is an algebraic rearrangement that reproduces every
unit equation, and nothing here is simulated.

Layout. Optimizers: :func:`_solve` minimizes an objective from every
starting point the objective supplies and keeps the best;
:func:`_maximize_likelihood` is the same call with the sign flipped,
for objectives that are negative log likelihoods. Estimators:
:func:`_solve_global` stacks conditional unit models into one closed
global autoregression; :func:`_posterior_coefficients` computes the
equation-by-equation posterior of a coefficient matrix under a
moment-and-dummy prior; :func:`_conjugate_posterior` is the
Normal-inverse-Wishart update with its exact log marginal
likelihood; :func:`_fista_penalized` solves a penalized
least-squares problem by accelerated proximal gradient.
Factorizations: :func:`_spectral_factor` computes the canonical
factor of a spectral density by Wilson's algorithm, and
:func:`_solve_perturbation` solves a rational-expectations model to
first or second order around its steady state. The background to the
perturbation method is in the module docstring of
:mod:`~cultivars_engine._internals._specifications`.

Note:
    The iterative routines differ in how they report a failure to
    converge. :func:`_spectral_factor` raises. :func:`_solve` and
    :func:`_fista_penalized` return the last iterate without a flag.

References:
    Beck, A., & Teboulle, M. (2009). A fast iterative
    shrinkage-thresholding algorithm for linear inverse problems.
    *SIAM Journal on Imaging Sciences*, 2(1), 183-202.

    Schmitt-Grohe, S., & Uribe, M. (2004). Solving dynamic general
    equilibrium models using a second-order approximation to the
    policy function. *Journal of Economic Dynamics and Control*,
    28(4), 755-775.

    Wilson, G. T. (1972). The factorization of matricial spectral
    densities. *SIAM Journal on Applied Mathematics*, 23(4), 420-426.

Example:
    With an identity Gram matrix the penalized problem has the
    soft-thresholding solution in closed form, and the solver
    returns it:

    >>> import numpy as np
    >>> from cultivars_engine._internals._solvers import _fista_penalized
    >>> moment = np.array([[2.0, -0.3], [0.1, 1.0]])
    >>> solution = _fista_penalized(np.eye(2), moment, lam=0.5, weights=np.ones(2))
    >>> closed = np.sign(moment) * np.maximum(np.abs(moment) - 0.5, 0.0)
    >>> bool(np.allclose(solution, closed))
    True
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import multigammaln

from .._core._matrices import (
    _first_order,
    _link_matrix,
    _numerical_hessian,
    _numerical_jacobian,
    _second_order,
    _stack_point,
)
from .._core._types import Residuals
from ..exceptions import DimensionError, NumericalError, SpecificationError
from ._covariances import _PosteriorCovariance
from ._levels import _ConditionalLevels
from ._objectives import _Objective
from ._posteriors import _ConjugatePosterior
from ._priors import _Prior, _PriorContext
from ._solutions import _PerturbationSolution

__all__ = [
    "_conjugate_posterior",
    "_fista_penalized",
    "_maximize_likelihood",
    "_posterior_coefficients",
    "_solve",
    "_solve_global",
    "_solve_perturbation",
    "_spectral_factor",
]


def _solve[P](objective: _Objective[P]) -> tuple[P, float]:
    r"""Minimize an objective from every starting point and keep the best.

    .. math::

       \hat\theta = \arg\min_{\theta}\, Q(\theta), \qquad
       \text{best over the starts } \theta_0^{(1)}, \theta_0^{(2)}, \ldots

    Each start is handed to ``scipy.optimize.minimize`` with the
    objective's own ``method`` and ``options``, and the start whose final
    value is lowest wins.

    Args:
        objective: The surface to minimize. Its ``method`` and ``options``
            select the algorithm; its ``starts`` supply the initial points.

    Returns:
        A tuple ``(parameters, criterion)`` where ``criterion`` is the minimized
        value of the objective at the winning start.

    Raises:
        NumericalError: If ``starts`` yields no points at all.

    Warning:
        The optimizer's convergence flag is not read. A run that stops at
        its iteration cap is accepted like any other, and the caller is not
        told. A start whose final value is ``nan`` is never the best, so an
        objective that returns ``nan`` everywhere is reported as having
        supplied no starting points.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._maximize_likelihood` --
          the same call for a negative log likelihood.
        * :class:`~cultivars_engine._internals._objectives._Objective` -- the
          surface, its starts, its algorithm and its ``unpack``.

    Example:
        >>> import numpy as np
        >>> class Quadratic:
        ...     method, options = "BFGS", {}
        ...
        ...     def __call__(self, theta):
        ...         return float((theta[0] - 2.0) ** 2 + 3.0)
        ...
        ...     def starts(self):
        ...         return [np.array([0.0]), np.array([10.0])]
        ...
        ...     def unpack(self, theta):
        ...         return round(float(theta[0]), 4)

        >>> _solve(Quadratic())
        (2.0, 3.0)

        An objective without starts is refused:

        >>> class Empty(Quadratic):
        ...     def starts(self):
        ...         return []
        >>> _solve(Empty())
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: objective supplied no starting points.
    """
    best_x: npt.NDArray[np.float64] | None = None
    best_f = np.inf
    for theta0 in objective.starts():
        result = minimize(objective, theta0, method=objective.method, options=objective.options)
        if float(result.fun) < best_f:
            best_f = float(result.fun)
            best_x = np.asarray(result.x, dtype=np.float64)
    if best_x is None:
        raise NumericalError("objective supplied no starting points.")
    return objective.unpack(best_x), best_f


def _maximize_likelihood[P](objective: _Objective[P]) -> tuple[P, float]:
    """Solve a negative-log-likelihood objective, returning the log-likelihood.

    A thin sign-flip over :func:`_solve`, kept as a separate name so that no
    call site has to remember which surfaces are negated and which are not.

    Args:
        objective: A surface whose criterion is a negative log-likelihood.

    Returns:
        A tuple ``(parameters, llf)`` with the maximized log-likelihood.

    Raises:
        NumericalError: If the objective supplies no starting points.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._solve` -- the
          minimization, and its warning on convergence.

    Example:
        >>> import numpy as np
        >>> class Quadratic:
        ...     method, options = "BFGS", {}
        ...
        ...     def __call__(self, theta):
        ...         return float((theta[0] - 2.0) ** 2 + 3.0)
        ...
        ...     def starts(self):
        ...         return [np.array([0.0]), np.array([10.0])]
        ...
        ...     def unpack(self, theta):
        ...         return round(float(theta[0]), 4)

        >>> _maximize_likelihood(Quadratic())
        (2.0, -3.0)
    """
    parameters, criterion = _solve(objective)
    return parameters, -criterion


def _solve_global(
    units: Sequence[_ConditionalLevels],
    *,
    weights: npt.NDArray[np.float64],
    unit_of_column: Sequence[int],
    variable_of_column: Sequence[int],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Stack conditional unit equations into one closed global autoregression.

    Each unit satisfies
    :math:`A_{i0} z_{it} = d_{it} + \sum_{l} A_{il} z_{i,t-l} + u_{it}` with
    :math:`A_{i0} = [I,\; -\Lambda_{i0}]` and
    :math:`A_{il} = [\Phi_{il},\; \Lambda_{il}]`. Substituting
    :math:`z_{it} = W_i x_t` writes every unit against the same global
    vector, and stacking the results gives
    :math:`G_0 x_t = d_t + \sum_{l} G_l x_{t-l} + u_t`, which is square
    because the units' own blocks partition the global vector exactly once.

    The inversion of :math:`G_0` is the moment the system closes. Individually no
    unit has a law of motion for its foreign variables; jointly they do, because
    one unit's foreign aggregate is a weighted sum of other units' domestic
    variables and those units have equations. Nothing is estimated here -- the
    result is an algebraic rearrangement of coefficients that were already
    fitted, and it reproduces every unit equation exactly rather than
    approximately.

    Args:
        units: One record per unit, in global column order.
        weights: A validated cross-unit weight matrix.
        unit_of_column: Owning unit index for each global column.
        variable_of_column: Variable identity for each global column.

    Returns:
        The contemporaneous matrix :math:`G_0`, the ``(p, k, k)`` stack of global
        autoregressive matrices :math:`G_0^{-1} G_l`, and the global deterministic
        coefficients.

    Raises:
        DimensionError: If the units do not partition the global columns.
        NumericalError: If :math:`G_0` is singular, which means the contemporaneous
            linkage has no solution -- typically a weight matrix that makes two
            units' foreign aggregates identical.

    Warning:
        The singularity check reads the sign of the determinant, so it
        catches a :math:`G_0` that is exactly singular. One that is singular
        to rounding is inverted, and the global coefficients are then
        dominated by rounding error.

    See Also:
        * :class:`~cultivars_engine._internals._levels._ConditionalLevels` --
          the unit record.
        * :func:`~cultivars_engine._core._matrices._link_matrix` -- the matrix
          :math:`W_i` that selects a unit's own and foreign variables.

    Example:
        Two units with one variable each, each reading the other as its
        foreign aggregate. The stacked system is the two equations written
        against the global vector:

        >>> import numpy as np
        >>> from cultivars_engine._internals._levels import _ConditionalLevels
        >>> def unit(phi, impact, lagged):
        ...     return _ConditionalLevels(
        ...         phi=np.array([[[phi]]]),
        ...         impact=np.array([[impact]]),
        ...         exog_lags=np.array([[[lagged]]]),
        ...         deterministic=np.zeros((1, 1)),
        ...         names=("x",),
        ...         exog_names=("x_star",),
        ...     )
        >>> g_zero, blocks, drift = _solve_global(
        ...     [unit(0.5, 0.2, 0.1), unit(0.3, -0.4, 0.0)],
        ...     weights=np.array([[0.0, 1.0], [1.0, 0.0]]),
        ...     unit_of_column=[0, 1],
        ...     variable_of_column=[0, 0],
        ... )
        >>> g_zero.tolist()
        [[1.0, -0.2], [0.4, 1.0]]
        >>> lagged = np.array([[0.5, 0.1], [0.0, 0.3]])
        >>> bool(np.allclose(blocks[0], np.linalg.solve(g_zero, lagged)))
        True
    """
    width = len(unit_of_column)
    owners = tuple(int(u) for u in unit_of_column)
    covered = sorted(c for unit in range(len(units)) for c in range(width) if owners[c] == unit)
    if covered != list(range(width)):
        raise DimensionError(
            "the units must partition the global columns exactly once; "
            f"unit_of_column covers {covered} of {list(range(width))}."
        )
    order = max(unit.order for unit in units)
    depth = max(order, max(unit.exog_lags.shape[0] for unit in units))
    contemporaneous: list[npt.NDArray[np.float64]] = []
    lagged: list[list[npt.NDArray[np.float64]]] = [[] for _ in range(depth)]
    drift_rows = max(unit.deterministic.shape[0] for unit in units)
    drift = np.zeros((drift_rows, width), dtype=np.float64)
    cursor = 0
    for index, unit in enumerate(units):
        selector = _link_matrix(
            index,
            weights=weights,
            unit_of_column=unit_of_column,
            variable_of_column=variable_of_column,
        )
        size = unit.k_endog
        contemporaneous.append(np.hstack([np.eye(size, dtype=np.float64), -unit.impact]) @ selector)
        for lag in range(depth):
            own = unit.phi[lag] if lag < unit.order else np.zeros((size, size))
            foreign = (
                unit.exog_lags[lag]
                if lag < unit.exog_lags.shape[0]
                else np.zeros((size, unit.k_exog))
            )
            lagged[lag].append(np.hstack([own, foreign]) @ selector)
        rows = unit.deterministic.shape[0]
        drift[:rows, cursor : cursor + size] = unit.deterministic
        cursor += size
    g_zero = np.vstack(contemporaneous)
    if abs(float(np.linalg.slogdet(g_zero)[0])) < 0.5:
        raise NumericalError(
            "the contemporaneous linkage matrix is singular, so the global system has no "
            "solution. The usual cause is a weight matrix that gives two units identical "
            "foreign aggregates, which leaves their contemporaneous equations linearly "
            "dependent."
        )
    blocks = np.stack([np.linalg.solve(g_zero, np.vstack(lagged[lag])) for lag in range(depth)])
    return g_zero, blocks, np.linalg.solve(g_zero, drift.T).T


def _posterior_coefficients(
    target: npt.NDArray[np.float64],
    design: npt.NDArray[np.float64],
    prior: _Prior,
    context: _PriorContext,
) -> _PosteriorCovariance:
    r"""Posterior mean of the coefficient matrix, equation by equation.

    Each equation solves

    .. math::

       \Bigl( \frac{X^\top X}{s_i^2} + V_i^{-1} \Bigr) b_i
       = \frac{X^\top y_i}{s_i^2} + V_i^{-1} m_i ,

    with :math:`V_i` the diagonal matrix of prior variances for that
    equation, :math:`m_i` its prior mean and :math:`s_i` the scale of the
    equation in the context. The posterior covariance is the inverse of the
    matrix on the left, and the effective parameter count is the sum over
    equations of
    :math:`\operatorname{tr}\bigl[ (X^\top X / s_i^2 + V_i^{-1})^{-1} X^\top X / s_i^2 \bigr]`.
    Running equation by equation is not an approximation and not a shortcut:
    once the cross-equation weight differs from one, the prior variance
    stops factoring as a Kronecker product, the Normal-inverse-Wishart
    conjugacy is gone, and Litterman's original per-equation procedure is
    the correct one.

    Any dummy rows the prior contributes are stacked under the sample first,
    which is how a restriction on a *sum* of coefficients enters a problem
    whose other restrictions are diagonal variances.

    Args:
        target: The ``(nobs, k)`` block being explained.
        design: The ``(nobs, width)`` regressor matrix.
        prior: The prior, possibly a composition.
        context: What the prior needs to know about the sample.

    Returns:
        A
        :class:`~cultivars_engine._internals._covariances._PosteriorCovariance`
        carrying the posterior mean, the per-equation covariance, and the
        effective parameter count. The last is not decoration: shrinkage means
        the model spends fewer parameters than the design has columns, and an
        information criterion that charges for the nominal width penalizes a
        shrunk model for freedom it never used.

    Raises:
        DimensionError: If the design does not match the context's width.

    Note:
        An infinite prior variance is a precision of zero, so a prior that
        is flat on a coefficient leaves it at least squares. A singular
        system escapes as a raw ``numpy.linalg.LinAlgError``.

    See Also:
        * :class:`~cultivars_engine._internals._covariances._PosteriorCovariance`
          -- the record returned.
        * :class:`~cultivars_engine._internals._priors._Prior` -- the mean, the
          variances and the dummy rows.
        * :class:`~cultivars_engine._internals._priors._PriorContext` -- the
          scales and the column layout.
        * :func:`~cultivars_engine._internals._solvers._conjugate_posterior` --
          the joint update under a Kronecker prior.
        * :meth:`._VectorAutoRegressionModel._shrunk_moments` -- the caller.

    Example:
        Without a prior the posterior mean is least squares and every
        parameter is spent; under a common prior variance it is the ridge
        estimate and fewer are:

        >>> import numpy as np
        >>> from cultivars_engine._internals._priors import _NoPrior, _Prior, _PriorContext
        >>> rng = np.random.default_rng(0)
        >>> design = np.column_stack([np.ones(80), rng.standard_normal(80)])
        >>> target = rng.standard_normal((80, 2))
        >>> context = _PriorContext(
        ...     k_endog=2, order=0, scales=np.ones(2), presample_mean=np.zeros(2), k_exog=1
        ... )
        >>> flat = _posterior_coefficients(target, design, _NoPrior(), context)
        >>> least_squares = np.linalg.lstsq(design, target, rcond=None)[0]
        >>> bool(np.allclose(flat.coefficients, least_squares)), round(flat.effective_parameters, 6)
        (True, 4.0)
        >>> class Ridge(_Prior):
        ...     def coefficient_mean(self, context):
        ...         return np.zeros((context.width, context.k_endog))
        ...
        ...     def coefficient_variance(self, context):
        ...         return np.full((context.width, context.k_endog), 0.05)
        ...
        ...     def _label(self):
        ...         return "ridge"
        >>> shrunk = _posterior_coefficients(target, design, Ridge(), context)
        >>> ridge = np.linalg.solve(design.T @ design + np.eye(2) / 0.05, design.T @ target)
        >>> bool(np.allclose(shrunk.coefficients, ridge)), bool(shrunk.effective_parameters < 4.0)
        (True, True)
    """
    if design.shape[1] != context.width:
        raise DimensionError(
            f"design has {design.shape[1]} columns but the prior context describes "
            f"{context.width}. The two must agree on the column order or the prior "
            "lands on the wrong coefficients."
        )
    dummy_target, dummy_design = prior.dummy_observations(context)
    full_target = np.vstack([target, dummy_target]) if dummy_target.shape[0] else target
    full_design = np.vstack([design, dummy_design]) if dummy_design.shape[0] else design
    mean = prior.coefficient_mean(context)
    variance = prior.coefficient_variance(context)
    cross = full_design.T @ full_design
    moment = full_design.T @ full_target
    out = np.empty((context.width, context.k_endog), dtype=np.float64)
    blocks = np.empty((context.k_endog, context.width, context.width), dtype=np.float64)
    effective = 0.0
    for index in range(context.k_endog):
        scale = float(context.scales[index]) ** 2
        column = variance[:, index]
        precision = np.where(np.isfinite(column), 1.0 / np.maximum(column, 1e-300), 0.0)
        left = cross / scale + np.diag(precision)
        right = moment[:, index] / scale + precision * mean[:, index]
        out[:, index] = np.linalg.solve(left, right)
        posterior = np.linalg.inv(left)
        blocks[index] = posterior
        effective += float(np.trace(posterior @ cross)) / scale
    return _PosteriorCovariance(coefficients=out, blocks=blocks, effective_parameters=effective)


def _conjugate_posterior(
    target: npt.NDArray[np.float64],
    design: npt.NDArray[np.float64],
    *,
    omega: npt.NDArray[np.float64],
    mean: npt.NDArray[np.float64],
    scale0: npt.NDArray[np.float64],
    df0: float,
) -> _ConjugatePosterior:
    r"""One exact Normal-inverse-Wishart update, with its marginal likelihood.

    The conjugate counterpart of :func:`_posterior_coefficients`, and the two
    agree exactly at their overlap: with a Kronecker prior the per-equation
    solve and this joint update produce the same posterior mean, and the
    difference is what each can report -- the per-equation path keeps
    Litterman's cross-equation weight, this path keeps the joint posterior
    over ``(B, Sigma)`` and the closed-form marginal likelihood that
    hierarchical shrinkage optimizes.

    The prior is
    :math:`\Sigma \sim \mathcal{IW}(\mathrm{scale0}, \mathrm{df0})` and
    :math:`B \mid \Sigma` matrix normal with mean ``mean`` and covariance
    :math:`\Sigma \otimes \operatorname{diag}(\omega)`; the update is the
    standard one, and the marginal likelihood is the matrix-variate-t
    normalizing-constant ratio, exact rather than simulated.

    With :math:`\Omega = \operatorname{diag}(\omega)`, prior mean
    :math:`M`, prior scale :math:`S_0` and :math:`\nu_0` degrees of
    freedom, the update on :math:`n` rows is

    .. math::

       K = X^\top X + \Omega^{-1}, \qquad
       \bar B = K^{-1} \bigl( \Omega^{-1} M + X^\top Y \bigr), \qquad
       \bar\nu = \nu_0 + n,

    .. math::

       \bar S = S_0 + Y^\top Y + M^\top \Omega^{-1} M
       - \bar B^\top K \bar B ,

    and the log marginal likelihood is

    .. math::

       \log p(Y) = -\frac{n k}{2} \log \pi
       - \frac{k}{2} \bigl( \log \lvert K \rvert + \log \lvert \Omega \rvert
       \bigr) + \frac{\nu_0}{2} \log \lvert S_0 \rvert
       - \frac{\bar\nu}{2} \log \lvert \bar S \rvert
       + \log \frac{\Gamma_k(\bar\nu / 2)}{\Gamma_k(\nu_0 / 2)} .

    Args:
        target: The ``(n, k)`` rows to update on -- possibly zero rows, in
            which case the posterior is the prior and ``log_ml`` is zero.
        design: The ``(n, width)`` regressors for those rows.
        omega: The ``(width,)`` shared prior variance profile, positive and
            finite.
        mean: The ``(width, k)`` prior mean of the coefficient matrix.
        scale0: The ``(k, k)`` inverse-Wishart prior scale.
        df0: Inverse-Wishart prior degrees of freedom, above ``k - 1``.

    Returns:
        The :class:`~cultivars_engine._internals._posteriors._ConjugatePosterior`.

    Raises:
        NumericalError: If a posterior scale matrix is not positive definite,
            which means the prior and the rows jointly degenerate.

    Note:
        ``omega`` is not checked: a zero or negative entry gives ``nan`` or a
        complex-free but meaningless value without an error.

    See Also:
        * :class:`~cultivars_engine._internals._posteriors._ConjugatePosterior`
          -- the record returned.
        * :func:`~cultivars_engine._internals._solvers._posterior_coefficients`
          -- the per-equation solve that keeps a cross-equation weight.

    Example:
        For one equation the marginal likelihood is a multivariate
        Student-t density, with which the closed form agrees; and with no
        rows the posterior is the prior:

        >>> import numpy as np
        >>> from scipy import stats
        >>> rng = np.random.default_rng(0)
        >>> design = np.column_stack([np.ones(10), rng.standard_normal(10)])
        >>> target = rng.standard_normal((10, 1))
        >>> prior = dict(
        ...     omega=np.array([2.0, 0.5]),
        ...     mean=np.array([[0.2], [-0.1]]),
        ...     scale0=np.array([[1.5]]),
        ...     df0=4.0,
        ... )
        >>> posterior = _conjugate_posterior(target, design, **prior)
        >>> shape = (1.5 / 4.0) * (np.eye(10) + design @ np.diag(prior["omega"]) @ design.T)
        >>> location = (design @ prior["mean"]).ravel()
        >>> density = stats.multivariate_t(loc=location, shape=shape, df=4.0)
        >>> bool(np.isclose(posterior.log_ml, density.logpdf(target.ravel()))), posterior.df
        (True, 14.0)
        >>> empty = _conjugate_posterior(np.empty((0, 1)), np.empty((0, 2)), **prior)
        >>> empty.log_ml, bool(np.allclose(empty.coefficients, prior["mean"]))
        (0.0, True)
    """
    n, k = target.shape
    precision = 1.0 / omega
    key = design.T @ design + np.diag(precision)
    key = 0.5 * (key + key.T)
    coefficients = np.linalg.solve(key, precision[:, None] * mean + design.T @ target)
    scale = (
        scale0
        + target.T @ target
        + mean.T @ (precision[:, None] * mean)
        - coefficients.T @ key @ coefficients
    )
    scale = 0.5 * (scale + scale.T)
    df = df0 + float(n)
    sign_key, logdet_key = np.linalg.slogdet(key)
    sign_zero, logdet_zero = np.linalg.slogdet(scale0)
    sign_scale, logdet_scale = np.linalg.slogdet(scale)
    if min(sign_key, sign_zero, sign_scale) <= 0:
        raise NumericalError(
            "a Normal-inverse-Wishart update produced a non-positive-definite "
            "scale; the prior and the sample jointly degenerate."
        )
    log_ml = (
        -0.5 * n * k * np.log(np.pi)
        + 0.5 * k * (-float(logdet_key) - float(np.log(omega).sum()))
        + 0.5 * df0 * float(logdet_zero)
        - 0.5 * df * float(logdet_scale)
        + float(multigammaln(0.5 * df, k))
        - float(multigammaln(0.5 * df0, k))
    )
    return _ConjugatePosterior(
        coefficients=coefficients,
        row_precision=key,
        scale=scale,
        df=df,
        log_ml=float(log_ml),
    )


def _fista_penalized(
    gram: npt.NDArray[np.float64],
    moment: npt.NDArray[np.float64],
    *,
    lam: float,
    weights: npt.NDArray[np.float64],
    groups: tuple[npt.NDArray[np.intp], ...] | None = None,
    start: npt.NDArray[np.float64] | None = None,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> npt.NDArray[np.float64]:
    r"""Penalized multivariate least squares by accelerated proximal gradient.

    Minimizes

    .. math::

       \sum_{i=1}^{k} \Bigl[ \tfrac{1}{2} b_i^\top G\, b_i
       - c_i^\top b_i \Bigr] + \lambda P(B)

    over the ``(w, k)`` coefficient matrix with columns :math:`b_i`,
    where :math:`P` is a weighted elementwise
    L1 penalty -- or, when ``groups`` is given, a group penalty whose blocks
    are rows shared by every equation, shrunk by Frobenius norm. FISTA with
    adaptive restart, fully vectorized across coordinates and equations: one
    iteration is one Gram product, which is what makes a cross-validation
    path over hundreds of refits affordable in NumPy. A weight of zero
    exempts a row from the penalty, which is how deterministic terms stay
    unshrunk.

    Args:
        gram: ``(w, w)`` Gram matrix ``X'X / n`` of the (standardized)
            design.
        moment: ``(w, k)`` cross-moment ``X'Y / n``.
        lam: Penalty level, non-negative.
        weights: ``(w,)`` per-row or ``(w, k)`` per-coefficient penalty
            weights; zeros are free. Per-coefficient weights are what the
            adaptive and local-linear-approximation reweightings produce.
        groups: Row-index blocks for the group penalty; ``None`` for the
            elementwise penalty. Blocks must cover only penalized rows.
            ``weights`` is not read when groups are given: a block of
            :math:`m` rows is shrunk by :math:`\lambda \sqrt{m k}` and a
            row in no block is free.
        start: Warm start, ``(w, k)``; zeros when omitted.
        max_iter: Iteration cap.
        tol: Relative change below which the iteration stops.

    Returns:
        The ``(w, k)`` minimizer.

    Raises:
        NumericalError: If the Gram matrix has no positive curvature.

    Note:
        Reaching ``max_iter`` is not reported: the last iterate is returned.
        ``lam`` is not checked for sign, and a negative value inflates the
        coefficients. The step is the reciprocal of the largest eigenvalue of
        ``gram``.

    See Also:
        * :func:`~cultivars_engine._internals._solvers._posterior_coefficients`
          -- shrinkage by a quadratic penalty, in closed form.

    References:
        Beck, A., & Teboulle, M. (2009). A fast iterative
        shrinkage-thresholding algorithm for linear inverse problems. *SIAM
        Journal on Imaging Sciences*, 2(1), 183-202.

        O'Donoghue, B., & Candes, E. (2015). Adaptive restart for
        accelerated gradient schemes. *Foundations of Computational
        Mathematics*, 15(3), 715-732.

    Example:
        With an identity Gram matrix the minimizer is the soft threshold of
        the moment, a zero weight leaves a row unpenalized, and a group is
        shrunk as a block:

        >>> import numpy as np
        >>> moment = np.array([[2.0, -0.3], [0.1, 1.0], [-1.5, 0.05]])
        >>> lasso = _fista_penalized(np.eye(3), moment, lam=0.5, weights=np.ones(3))
        >>> bool(np.allclose(lasso, np.sign(moment) * np.maximum(np.abs(moment) - 0.5, 0.0)))
        True
        >>> free = _fista_penalized(np.eye(3), moment, lam=0.5, weights=np.array([0.0, 1.0, 1.0]))
        >>> free[0].tolist()
        [2.0, -0.3]
        >>> blocks = (np.array([0, 1]), np.array([2]))
        >>> grouped = _fista_penalized(
        ...     np.eye(3), moment, lam=0.5, weights=np.ones(3), groups=blocks
        ... )
        >>> norm = float(np.sqrt((moment[:2] ** 2).sum()))
        >>> bool(np.allclose(grouped[:2], moment[:2] * (1.0 - 0.5 * 2.0 / norm)))
        True
        >>> _fista_penalized(np.zeros((2, 2)), np.ones((2, 1)), lam=1.0, weights=np.ones(2))
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the Gram matrix has no positive curvature.
    """
    width, k = moment.shape
    lipschitz = float(np.linalg.eigvalsh(gram)[-1])
    if not lipschitz > 0.0:
        raise NumericalError("the Gram matrix has no positive curvature.")
    beta = np.zeros((width, k)) if start is None else start.copy()
    point = beta.copy()
    momentum = 1.0
    step = 1.0 / lipschitz
    for _ in range(max_iter):
        gradient = gram @ point - moment
        candidate = point - step * gradient
        if groups is None:
            threshold = lam * step * (weights if weights.ndim == 2 else weights[:, None])
            updated = np.sign(candidate) * np.maximum(np.abs(candidate) - threshold, 0.0)
        else:
            updated = candidate.copy()
            for block in groups:
                norm = float(np.sqrt(np.sum(candidate[block] ** 2)))
                cut = lam * step * np.sqrt(block.size * k)
                updated[block] = (
                    candidate[block] * max(0.0, 1.0 - cut / norm) if norm > 0.0 else 0.0
                )
        momentum_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum**2))
        accel = updated + ((momentum - 1.0) / momentum_next) * (updated - beta)
        if float(np.sum((updated - beta) * (point - updated))) > 0.0:
            accel = updated
            momentum_next = 1.0
        shift = float(np.abs(updated - beta).max())
        scale_ref = max(float(np.abs(updated).max()), 1.0)
        beta, point, momentum = updated, accel, momentum_next
        if shift <= tol * scale_ref:
            break
    return beta


def _spectral_factor(
    density: npt.NDArray[np.complex128],
    *,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.float64]]:
    r"""Canonical spectral factorization by Wilson's (1972) algorithm.

    Given a Hermitian positive-definite spectral density sampled on the
    *full* circle :math:`\omega_m = 2 \pi m / M`, finds the minimum-phase
    factor :math:`\psi` with
    :math:`2 \pi S(\omega) = \psi(\omega)\, \psi(\omega)^{\ast}` and only
    non-negative-lag Fourier content, and reads off the innovation
    representation: transfer :math:`H = \psi\, \psi_0^{-1}` and covariance
    :math:`\Sigma = \psi_0 \psi_0^{\ast}`. This is what turns a *marginal*
    spectral density -- a sub-block of a larger system's, which is generally
    VARMA and matches no finite lag stack -- back into the (transfer,
    covariance) pair Geweke's causality formulas need, and it is the
    standard route (Dhamala-Rangarajan-Ding 2008). The constant-unitary
    ambiguity of the factorization cancels in :math:`H` and :math:`\Sigma`,
    so no triangularization of :math:`\psi_0` is enforced.

    Args:
        density: ``(M, k, k)`` spectral density on the full circle, with
            the :math:`1 / (2 \pi)` normalization of
            :func:`~cultivars_engine._core._spectra._spectral_matrix`.
        max_iter: Iteration cap.
        tol: Relative factorization error below which iteration stops.

    Returns:
        ``(transfer, sigma)``: the ``(M, k, k)`` causal transfer function
        and the ``(k, k)`` innovation covariance.

    Raises:
        NumericalError: If the mean of the density is not positive
            definite, if the iteration fails to converge, or if it
            converges to something that does not factor the density; for
            a smooth stable-model density each means the input is
            degenerate.

    See Also:
        * :func:`~cultivars_engine._core._spectra._spectral_matrix` -- the
          density of a VAR, in the normalization read here.

    References:
        Wilson, G. T. (1972). The factorization of matricial spectral
        densities. *SIAM Journal on Applied Mathematics*, 23(4), 420-426.

        Dhamala, M., Rangarajan, G., & Ding, M. (2008). Estimating Granger
        causality from Fourier and wavelet transforms of time series data.
        *Physical Review Letters*, 100(1), 018701.

    Example:
        The density of a VAR(1) factors back into its transfer function and
        its innovation covariance:

        >>> import numpy as np
        >>> lag = np.array([[0.5, 0.2], [-0.1, 0.4]])
        >>> sigma = np.array([[1.0, 0.3], [0.3, 0.5]])
        >>> grid = 2.0 * np.pi * np.arange(256) / 256
        >>> transfer = np.array([np.linalg.inv(np.eye(2) - lag * np.exp(-1j * w)) for w in grid])
        >>> density = transfer @ sigma @ np.conj(np.swapaxes(transfer, -1, -2)) / (2.0 * np.pi)
        >>> factor, covariance = _spectral_factor(density)
        >>> bool(np.allclose(covariance, sigma, atol=1e-6))
        True
        >>> bool(np.allclose(factor, transfer, atol=1e-6))
        True
    """
    target = np.asarray(density, dtype=np.complex128) * (2.0 * np.pi)
    m, k = int(target.shape[0]), int(target.shape[-1])
    half = m // 2
    gamma0 = np.real(target.mean(axis=0))
    try:
        psi = np.tile(np.linalg.cholesky(gamma0).astype(np.complex128), (m, 1, 1))
    except np.linalg.LinAlgError as error:
        raise NumericalError(
            "the spectral density's mean is not positive definite; there is nothing to factorize."
        ) from error

    def causal_part(values: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        """Project onto the causal part.

        Halve lag zero and drop the second half of the lags.
        """
        coefficients = np.fft.ifft(values, axis=0)
        coefficients[0] *= 0.5
        coefficients[half:] = 0.0
        return np.asarray(np.fft.fft(coefficients, axis=0), dtype=np.complex128)

    identity = np.eye(k, dtype=np.complex128)
    for _ in range(max_iter):
        inverse = np.linalg.inv(psi)
        inner = inverse @ target @ np.conj(np.swapaxes(inverse, -1, -2)) + identity
        updated = psi @ causal_part(inner)
        gap = float(np.abs(updated - psi).max())
        scale = float(np.abs(updated).max())
        psi = updated
        if gap <= tol * max(scale, 1.0):
            break
    else:
        raise NumericalError(
            "Wilson spectral factorization failed to converge; the density "
            "is degenerate or too close to singular at some frequency."
        )
    residual_gap = float(np.abs(psi @ np.conj(np.swapaxes(psi, -1, -2)) - target).max())
    if residual_gap > 1e-6 * max(float(np.abs(target).max()), 1.0):
        raise NumericalError(
            "Wilson spectral factorization converged to a non-factor; the density is degenerate."
        )
    psi0 = np.asarray(np.fft.ifft(psi, axis=0)[0], dtype=np.complex128)
    transfer = psi @ np.linalg.inv(psi0)
    sigma = np.real(psi0 @ np.conj(psi0.T))
    return transfer, sigma


def _solve_perturbation(
    equations: Residuals,
    x_ss: npt.NDArray[np.float64],
    y_ss: npt.NDArray[np.float64],
    eta: npt.NDArray[np.float64],
    *,
    order: int,
    residual_tolerance: float = 1e-6,
) -> _PerturbationSolution:
    r"""Solve a model to first or second order around its steady state.

    The model is :math:`\mathbb{E}_t f(y_{t+1}, y_t, x_{t+1}, x_t) = 0`
    with :math:`x_{t+1} = h(x_t, \sigma) + \sigma \eta \varepsilon_{t+1}`
    and :math:`y_t = g(x_t, \sigma)`. The Jacobian of :math:`f` at the
    steady state, by central differences, gives the first-order blocks
    :math:`(h_x, g_x)` through the generalized Schur decomposition; at
    second order the Hessian of :math:`f` gives :math:`(h_{xx}, g_{xx})`
    and the risk corrections :math:`(h_{\sigma\sigma}, g_{\sigma\sigma})`
    from two linear systems. At first order those four blocks are
    returned as zeros.

    Args:
        equations: The equilibrium conditions ``(y', y, x', x) ->
            residuals``, ``n_x + n_y`` of them.
        x_ss: Steady-state states ``(n_x,)``.
        y_ss: Steady-state controls ``(n_y,)``.
        eta: Shock loading ``(n_x, n_eps)``.
        order: ``1`` or ``2``.
        residual_tolerance: Largest steady-state residual tolerated.

    Returns:
        The :class:`~cultivars_engine._internals._solutions._PerturbationSolution`.

    Raises:
        SpecificationError: If the order is not 1 or 2, or the equation
            count does not match the variable count.
        DimensionError: If ``eta`` is not ``(n_x, n_eps)``.
        NumericalError: If the steady state does not solve the equations
            or the solution fails.

    See Also:
        * :class:`~cultivars_engine._internals._solutions._PerturbationSolution`
          -- the record returned.
        * :func:`~cultivars_engine._core._matrices._first_order` -- the
          first-order solve and the Blanchard-Kahn count.
        * :func:`~cultivars_engine._core._matrices._second_order` -- the two
          second-order systems.
        * :class:`~cultivars_engine._internals._specifications._PerturbationModelSpecification`
          -- where the equations, the steady state and the loading come from.

    References:
        Schmitt-Grohe, S., & Uribe, M. (2004). Solving dynamic general
        equilibrium models using a second-order approximation to the policy
        function. *Journal of Economic Dynamics and Control*, 28(4), 755-775.

    Example:
        A control equal to the expected square of next period's state,
        :math:`y_t = \mathbb{E}_t x_{t+1}^2` with :math:`x_{t+1} = \rho x_t
        + \sigma \eta \varepsilon_{t+1}`, has the exact policy
        :math:`y_t = \rho^2 x_t^2 + \sigma^2 \eta^2`. The second-order
        solution recovers it: :math:`g_{xx} = 2 \rho^2` and
        :math:`g_{\sigma\sigma} = 2 \eta^2`.

        >>> import numpy as np
        >>> rho, eta = 0.8, 0.5
        >>> def equations(y_next, y, x_next, x):
        ...     return np.array([y[0] - x_next[0] ** 2, x_next[0] - rho * x[0]])
        >>> solution = _solve_perturbation(
        ...     equations, np.zeros(1), np.zeros(1), np.array([[eta]]), order=2
        ... )
        >>> solution.h_x.round(6).tolist(), solution.g_x.round(6).tolist()
        ([[0.8]], [[0.0]])
        >>> solution.g_xx.round(5).tolist(), solution.g_ss.round(5).tolist()
        ([[1.28]], [0.5])

        A point that does not solve the equations is refused:

        >>> _solve_perturbation(  # doctest: +ELLIPSIS
        ...     equations, np.ones(1), np.zeros(1), np.array([[eta]]), order=1
        ... )
        Traceback (most recent call last):
        cultivars_engine.exceptions.NumericalError: the supplied steady state does not solve ...
    """
    if order not in (1, 2):
        raise SpecificationError(f"order must be 1 or 2; got {order}.")
    x_ss = np.asarray(x_ss, dtype=np.float64).ravel()
    y_ss = np.asarray(y_ss, dtype=np.float64).ravel()
    eta = np.asarray(eta, dtype=np.float64)
    n_x, n_y = x_ss.shape[0], y_ss.shape[0]
    if eta.ndim != 2 or eta.shape[0] != n_x:
        raise DimensionError(f"eta must be ({n_x}, n_eps); got shape {eta.shape}.")
    point = _stack_point(y_ss, y_ss, x_ss, x_ss)

    def stacked(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The residuals as a function of one stacked point ``[y', y, x', x]``."""
        return np.asarray(
            equations(v[:n_y], v[n_y : 2 * n_y], v[2 * n_y : 2 * n_y + n_x], v[2 * n_y + n_x :]),
            dtype=np.float64,
        ).ravel()

    residual = stacked(point)
    if residual.shape[0] != n_x + n_y:
        raise SpecificationError(
            f"the model has {n_x} states and {n_y} controls but returns "
            f"{residual.shape[0]} equations; need {n_x + n_y}."
        )
    if not np.all(np.isfinite(residual)) or float(np.abs(residual).max()) > residual_tolerance:
        raise NumericalError(
            "the supplied steady state does not solve the equilibrium conditions "
            f"(largest residual {float(np.abs(residual).max()):.3g})."
        )
    jac = _numerical_jacobian(stacked, point)
    f_yn = jac[:, :n_y]
    f_y = jac[:, n_y : 2 * n_y]
    f_xn = jac[:, 2 * n_y : 2 * n_y + n_x]
    f_x = jac[:, 2 * n_y + n_x :]
    h_x, g_x = _first_order(f_yn, f_y, f_xn, f_x)
    if order == 1:
        return _PerturbationSolution(
            h_x=h_x,
            g_x=g_x,
            h_xx=np.zeros((n_x, n_x * n_x)),
            g_xx=np.zeros((n_y, n_x * n_x)),
            h_ss=np.zeros(n_x),
            g_ss=np.zeros(n_y),
            eta=eta,
            x_ss=x_ss,
            y_ss=y_ss,
            order=1,
        )
    hess = _numerical_hessian(stacked, point)
    h_xx, g_xx, h_ss, g_ss = _second_order(jac, hess, h_x, g_x, eta, n_x=n_x, n_y=n_y)
    return _PerturbationSolution(
        h_x=h_x,
        g_x=g_x,
        h_xx=h_xx,
        g_xx=g_xx,
        h_ss=h_ss,
        g_ss=g_ss,
        eta=eta,
        x_ss=x_ss,
        y_ss=y_ss,
        order=2,
    )
