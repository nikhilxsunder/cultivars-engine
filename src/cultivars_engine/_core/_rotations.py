# filepath: /src/cultivars_engine/_core/_rotations.py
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

r"""Rotation sampling for set-identified structural models.

A reduced-form covariance :math:`\Sigma_u` pins the impact matrix of a
structural VAR down only up to an orthogonal matrix: with :math:`P` its
Cholesky factor, every

.. math::

   B = P Q, \qquad Q^\top Q = I,

satisfies :math:`B B^\top = \Sigma_u`. Sign restrictions do not select
one :math:`Q`; they select a set, and the set is explored by drawing
:math:`Q` from the uniform (Haar) distribution on the orthogonal group
and keeping the draws whose impulse responses
:math:`\Psi_h B` carry the declared signs. Narrative restrictions add
conditions on the shocks :math:`\varepsilon_t = B^{-1} u_t` recovered
at named dates. This module is that draw-and-accept loop. It is the
engine behind sign restrictions, kept below the model layer for the same
reason the Kalman recursions are: the loop is numerical machinery with
no economics in it, and the declaration objects above should read like
declarations.

Two commitments shape the module. First, a shock's identity is its
declared position. A candidate column may be flipped wholesale, because
a shock and its negative are the same rotation up to a normalization,
but columns are never permuted to rescue a draw; which column is "the
monetary shock" is the user's declaration and not something the sampler
may reassign. Second, the loop is honest about its budget. It returns
however many rotations it accepted together with the number it drew, so
the acceptance rate is always recoverable, and it raises only when it
accepted none, with a message that says the restrictions are jointly
unsatisfiable at this reduced form or nearly so.

Layout. :func:`_haar_rotation` is one uniform draw.
:func:`_accepted_rotations` is the loop for traditional sign
restrictions and :func:`_narrative_rotations` the loop that adds shock
signs and historical-contribution conditions at event dates. The
restrictions arrive compiled to index-and-sign pairs by
:func:`~cultivars_engine._core._validators._validate_sign_patterns`,
and the factor comes from
:func:`~cultivars_engine._core._matrices._lower_cholesky`. The exact
bounds of the same identified set, for one restricted shock, are
:func:`~cultivars_engine._core._matrices._sphere_extrema`.

References:
    Uhlig, H. (2005). What are the effects of monetary policy on output?
    Results from an agnostic identification procedure. *Journal of
    Monetary Economics*, 52(2), 381-419.

    Rubio-Ramírez, J. F., Waggoner, D. F., & Zha, T. (2010). Structural
    vector autoregressions: Theory of identification and algorithms for
    inference. *Review of Economic Studies*, 77(2), 665-696.

    Antolín-Díaz, J., & Rubio-Ramírez, J. F. (2018). Narrative sign
    restrictions for SVARs. *American Economic Review*, 108(10),
    2802-2829.

    Baumeister, C., & Hamilton, J. D. (2015). Sign restrictions, structural
    vector autoregressions, and useful prior information. *Econometrica*,
    83(5), 1963-1999.

    Mezzadri, F. (2007). How to generate random matrices from the classical
    compact groups. *Notices of the American Mathematical Society*, 54(5),
    592-604.

Example:
    Two correlated innovations and one declared shock that raises both
    variables on impact. Every accepted impact matrix reproduces the
    covariance and carries the declared signs in its first column, and
    the draw count gives the acceptance rate:

    >>> import numpy as np
    >>> sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
    >>> factor = np.linalg.cholesky(sigma)
    >>> psi = np.eye(2)[None]
    >>> compiled = (((0, 1.0), (1, 1.0)), ())
    >>> rng = np.random.default_rng(0)
    >>> accepted, drawn = _accepted_rotations(
    ...     factor, psi, compiled, draws=50, budget=2000, rng=rng
    ... )
    >>> accepted.shape, bool(drawn >= 50)
    ((50, 2, 2), True)
    >>> bool(np.allclose(accepted @ accepted.transpose(0, 2, 1), sigma))
    True
    >>> bool((accepted[:, :, 0] > 0.0).all())
    True
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..exceptions import SpecificationError

__all__ = [
    "_accepted_rotations",
    "_haar_rotation",
    "_narrative_rotations",
]


def _haar_rotation(rng: np.random.Generator, size: int) -> npt.NDArray[np.float64]:
    r"""One draw from the uniform distribution over orthogonal matrices.

    The Haar measure on the orthogonal group :math:`O(n)` is the unique
    distribution that is unchanged by multiplying the draw by any fixed
    orthogonal matrix, which is the sense in which it is uninformative
    about the rotation. The draw is the :math:`Q` factor of the QR
    decomposition of a matrix of independent standard normals, with the
    rotation's columns sign-fixed by the diagonal of :math:`R`,

    .. math::

       Z = Q R, \qquad Q \leftarrow Q \operatorname{diag}(\operatorname{sign} R_{ii}),

    and without that fix the draw is not Haar, because plain QR resolves
    the sign ambiguity in a data-dependent way.

    Args:
        rng: The generator to draw from; ``size * size`` normals are
            consumed.
        size: Matrix dimension :math:`n`.

    Returns:
        A ``(size, size)`` orthogonal matrix. Its determinant is plus or
        minus one with equal probability: the draw is from the whole
        orthogonal group, reflections included.

    Note:
        Uniform over rotations is not uniform over the quantities computed
        from them. The implied distribution of an impulse response is
        informative, and with weak restrictions it can dominate the
        posterior; that is the point of Baumeister and Hamilton (2015), and
        it is why the notes printed with sign-restricted bands name the
        uniform prior they inherit.

    See Also:
        * :func:`_accepted_rotations` and :func:`_narrative_rotations` --
          the loops that draw from it.
        * :func:`~cultivars_engine._core._matrices._orthogonal_from_angles`
          -- a deterministic parameterization of the rotations, for
          optimization.

    References:
        Mezzadri, F. (2007). How to generate random matrices from the classical
        compact groups. *Notices of the American Mathematical Society*, 54(5),
        592-604.

        Rubio-Ramírez, J. F., Waggoner, D. F., & Zha, T. (2010). Structural
        vector autoregressions: Theory of identification and algorithms for
        inference. *Review of Economic Studies*, 77(2), 665-696.

    Example:
        The draw is orthogonal, and under the uniform distribution each
        squared entry has mean :math:`1/n`:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> Q = _haar_rotation(rng, 3)
        >>> bool(np.allclose(Q @ Q.T, np.eye(3))), bool(np.allclose(Q.T @ Q, np.eye(3)))
        (True, True)
        >>> corner = np.array([_haar_rotation(rng, 3)[0, 0] for _ in range(4000)])
        >>> bool(abs(corner.mean()) < 0.03), bool(abs((corner**2).mean() - 1 / 3) < 0.03)
        (True, True)
    """
    raw = rng.standard_normal((size, size))
    q, r = np.linalg.qr(raw)
    return np.asarray(q * np.sign(np.diagonal(r)), dtype=np.float64)


def _accepted_rotations(
    factor: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    compiled: tuple[tuple[tuple[int, float], ...], ...],
    *,
    draws: int,
    budget: int,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], int]:
    r"""Draw candidate impact matrices and keep those satisfying every sign.

    Each candidate is :math:`B = P Q` with :math:`Q` a Haar draw. Column
    :math:`j` of :math:`B` is the impact of shock :math:`j`, and its
    response at a restricted lead :math:`h` is :math:`\Psi_h B_{\cdot j}`.
    The candidate is kept when, for every restricted column, every declared
    cell :math:`(i, s)` satisfies

    .. math::

       s \cdot (\Psi_h B_{\cdot j})_i > 0 \qquad \text{at every lead } h .

    A restricted column may be flipped wholesale -- a shock and its negative
    are the same rotation -- but columns are never relabeled to rescue a
    draw, so a shock's identity is its declared position.

    Args:
        factor: ``(k, k)`` Cholesky factor :math:`P` of the innovation
            covariance.
        psi: ``(n_horizons, k, k)`` moving-average matrices at the restricted
            leads only.
        compiled: Per-column ``(variable index, +-1.0)`` requirements, from
            :func:`~cultivars_engine._core._validators._validate_sign_patterns`.
            One entry per column in order; an empty entry leaves that column
            unrestricted. Columns beyond its length are unrestricted too.
        draws: Accepted rotations to collect.
        budget: Rotations to attempt before giving up.
        rng: The generator behind the draws.

    Returns:
        The ``(n_accepted, k, k)`` accepted impact matrices and the number of
        rotations drawn. ``n_accepted`` equals ``draws`` unless the budget
        ran out first, in which case it is smaller.

    Raises:
        SpecificationError: If no rotation is accepted within the budget,
            which means the declared signs are jointly unsatisfiable at this
            reduced form, or nearly so.

    Note:
        A short return is not an error: only an empty one is. The caller
        learns of a low acceptance rate from the two numbers returned and
        decides what to say about it. The inequalities are strict, so a
        response of exactly zero satisfies neither sign. The same
        restrictions are imposed at every lead in ``psi``; a restriction
        that should hold at some leads only needs its own call.

    See Also:
        * :func:`_haar_rotation` -- the draw.
        * :func:`_narrative_rotations` -- the same loop with conditions on
          the recovered shocks.
        * :func:`~cultivars_engine._core._matrices._sphere_extrema` -- the
          exact bounds of the set these draws sample, for one shock.
        * :class:`~cultivars.multivariate.structural.sign_restrictions.SignRestrictedSVAR`
          -- the public model.

    References:
        Uhlig, H. (2005). What are the effects of monetary policy on output?
        Results from an agnostic identification procedure. *Journal of
        Monetary Economics*, 52(2), 381-419.

        Rubio-Ramírez, J. F., Waggoner, D. F., & Zha, T. (2010). Structural
        vector autoregressions: Theory of identification and algorithms for
        inference. *Review of Economic Studies*, 77(2), 665-696.

    Example:
        One shock that raises both variables on impact; the second column is
        left free:

        >>> import numpy as np
        >>> sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
        >>> factor, psi = np.linalg.cholesky(sigma), np.eye(2)[None]
        >>> compiled = (((0, 1.0), (1, 1.0)), ())
        >>> accepted, drawn = _accepted_rotations(
        ...     factor, psi, compiled, draws=50, budget=2000, rng=np.random.default_rng(0)
        ... )
        >>> accepted.shape, bool((accepted[:, :, 0] > 0.0).all())
        ((50, 2, 2), True)
        >>> bool(np.allclose(accepted @ accepted.transpose(0, 2, 1), sigma))
        True

        A budget that runs out returns what it found, and a contradiction
        is refused:

        >>> short, tried = _accepted_rotations(
        ...     factor, psi, compiled, draws=50, budget=10, rng=np.random.default_rng(0)
        ... )
        >>> bool(0 < short.shape[0] < 50), tried
        (True, 10)
        >>> impossible = (((0, 1.0), (0, -1.0)), ())
        >>> _accepted_rotations(
        ...     factor, psi, impossible, draws=5, budget=50, rng=np.random.default_rng(0)
        ... )  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        cultivars_engine.exceptions.SpecificationError: no rotation satisfied the declared signs ...
    """
    k = factor.shape[0]
    accepted: list[npt.NDArray[np.float64]] = []
    attempts = 0
    n_leads = psi.shape[0]
    while len(accepted) < draws and attempts < budget:
        attempts += 1
        candidate = factor @ _haar_rotation(rng, k)
        keep = True
        for column, cells in enumerate(compiled):
            responses = np.einsum("hik,k->hi", psi, candidate[:, column])
            direct = all(sign * responses[h, i] > 0.0 for h in range(n_leads) for i, sign in cells)
            if direct:
                continue
            flipped = all(
                -sign * responses[h, i] > 0.0 for h in range(n_leads) for i, sign in cells
            )
            if flipped:
                candidate[:, column] = -candidate[:, column]
                continue
            keep = False
            break
        if keep:
            accepted.append(candidate.copy())
    if not accepted:
        raise SpecificationError(
            f"no rotation satisfied the declared signs in {attempts} draws. "
            "The restrictions are jointly unsatisfiable at this reduced form, "
            "or nearly so; loosen a sign, shorten the horizons, or reconsider "
            "whether the shocks as declared can coexist."
        )
    return np.stack(accepted), attempts


def _narrative_rotations(
    factor: npt.NDArray[np.float64],
    psi: npt.NDArray[np.float64],
    compiled: tuple[tuple[tuple[int, float], ...], ...],
    *,
    shock_events: tuple[tuple[tuple[int, float], ...], ...],
    contribution_events: tuple[tuple[int, int, int, bool], ...],
    residual_events: npt.NDArray[np.float64],
    draws: int,
    budget: int,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], int]:
    r"""Draw impact matrices satisfying declared signs and declared history.

    Narrative restrictions constrain what the model says happened at named
    dates. For a candidate :math:`B` the structural shocks at an event date
    are :math:`\varepsilon_t = B^{-1} u_t`, and two kinds of statement are
    checked: that shock :math:`j` was positive or negative at the date, and
    that it was the most important contributor to the unexpected movement of
    variable :math:`i` there, where the contribution of shock :math:`l` is
    :math:`B_{il}\, \varepsilon_{lt}`.

    The sign logic extends :func:`_accepted_rotations` with one fact that
    decides the algorithm: flipping a column of the impact matrix negates
    that shock's recovered series and nothing else, so a column's
    traditional signs and its narrative shock signs must be checked jointly
    under the flip, while contribution events compare absolute contributions
    and are flip-invariant -- they are checked once, after every column's
    sign is resolved.

    Args:
        factor: ``(k, k)`` Cholesky factor of the innovation covariance.
        psi: ``(n_horizons, k, k)`` moving-average matrices at the restricted
            leads.
        compiled: Per-column traditional sign requirements, length ``k``,
            empty where a column declares none.
        shock_events: Per-column narrative shock-sign requirements as
            ``(event index, +-1.0)`` pairs, length ``k``.
        contribution_events: ``(column, variable index, event index,
            overwhelming?)`` requirements. The shock's absolute contribution
            must exceed the largest of the others, or their sum when the
            last entry is true.
        residual_events: ``(n_events, k)`` reduced-form residual rows at the
            event periods, in event-index order.
        draws: Accepted rotations to collect.
        budget: Rotations to attempt before giving up.
        rng: The generator behind the draws.

    Returns:
        The ``(n_accepted, k, k)`` accepted impact matrices and the number of
        rotations drawn. As in :func:`_accepted_rotations`, fewer than
        ``draws`` are returned when the budget runs out.

    Raises:
        SpecificationError: If no rotation is accepted within the budget --
            the declared signs and the declared history are jointly
            unsatisfiable at this reduced form, or nearly so.

    Note:
        The accepted draws are not weighted. Antolín-Díaz and
        Rubio-Ramírez reweight each draw by the inverse probability that
        the narrative restrictions hold, because conditioning on events
        that depend on the data changes the likelihood; with a few events
        the weights are close to uniform. That correction is not applied
        here, and the note the result prints,
        :data:`~cultivars_engine._core._notes._NARRATIVE_NOTE`, says so. A candidate whose solve
        fails is skipped and still counts against the budget. Unlike the
        traditional loop, ``compiled`` and ``shock_events`` must both have
        one entry per column.

    See Also:
        * :func:`_accepted_rotations` -- the loop without the history.
        * :func:`_haar_rotation` -- the draw.
        * :class:`~cultivars.multivariate.structural.sign_restrictions.NarrativeSignRestrictedSVAR`
          -- the public model.

    References:
        Antolín-Díaz, J., & Rubio-Ramírez, J. F. (2018). Narrative sign
        restrictions for SVARs. *American Economic Review*, 108(10),
        2802-2829.

    Example:
        The sign restrictions of the previous example, with one event at
        which the first shock is declared positive and the main driver of
        the first variable. Every accepted matrix recovers a positive first
        shock at the event, and its contribution dominates:

        >>> import numpy as np
        >>> sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
        >>> factor, psi = np.linalg.cholesky(sigma), np.eye(2)[None]
        >>> compiled = (((0, 1.0), (1, 1.0)), ())
        >>> event = (factor @ np.array([2.0, 0.1]))[None]
        >>> accepted, drawn = _narrative_rotations(
        ...     factor,
        ...     psi,
        ...     compiled,
        ...     shock_events=(((0, 1.0),), ()),
        ...     contribution_events=((0, 0, 0, False),),
        ...     residual_events=event,
        ...     draws=50,
        ...     budget=5000,
        ...     rng=np.random.default_rng(0),
        ... )
        >>> shocks = np.linalg.solve(accepted, event[0])
        >>> accepted.shape, bool((shocks[:, 0] > 0.0).all()), bool(drawn > 50)
        ((50, 2, 2), True, True)
        >>> shares = np.abs(accepted[:, 0, :] * shocks)
        >>> bool((shares[:, 0] > shares[:, 1]).all())
        True
    """
    k = factor.shape[0]
    accepted: list[npt.NDArray[np.float64]] = []
    attempts = 0
    n_leads = psi.shape[0]
    while len(accepted) < draws and attempts < budget:
        attempts += 1
        candidate = factor @ _haar_rotation(rng, k)
        try:
            shocks = np.linalg.solve(candidate, residual_events.T)
        except np.linalg.LinAlgError:
            continue
        keep = True
        for column in range(k):
            cells = compiled[column]
            events = shock_events[column]
            if not cells and not events:
                continue
            responses = np.einsum("hik,k->hi", psi, candidate[:, column])
            direct = all(
                sign * responses[h, i] > 0.0 for h in range(n_leads) for i, sign in cells
            ) and all(sign * shocks[column, e] > 0.0 for e, sign in events)
            if direct:
                continue
            flipped = all(
                -sign * responses[h, i] > 0.0 for h in range(n_leads) for i, sign in cells
            ) and all(-sign * shocks[column, e] > 0.0 for e, sign in events)
            if flipped:
                candidate[:, column] = -candidate[:, column]
                shocks[column] = -shocks[column]
                continue
            keep = False
            break
        if not keep:
            continue
        for column, variable, event, overwhelming in contribution_events:
            contributions = np.abs(candidate[variable, :] * shocks[:, event])
            own = contributions[column]
            others = np.delete(contributions, column)
            bound = others.sum() if overwhelming else others.max()
            if not own > bound:
                keep = False
                break
        if keep:
            accepted.append(candidate.copy())
    if not accepted:
        raise SpecificationError(
            f"no rotation satisfied the declared signs and the declared "
            f"history in {attempts} draws. The narrative events contradict "
            "the traditional signs, or the history at this reduced form; "
            "re-examine the dates, or loosen a restriction."
        )
    return np.stack(accepted), attempts
