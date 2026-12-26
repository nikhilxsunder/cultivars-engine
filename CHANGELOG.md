# Changelog

All notable changes to cultivars-engine will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The engine is in its `0.0.x` series: `_core` and `_internals` are private and
may change in any release, so every entry that renames, moves or removes a
name is listed under Changed or Removed, whether or not the name is public.
Each cultivars release pins one engine release exactly; the pairing is
recorded at the top of each entry.

## [Unreleased]

## [0.0.8] - 2026-12-26

Pinned by cultivars 1.0.0a11.

A documentation release. With docstrings stripped, every module but
`_core._matrices` is identical to 0.0.7, and no name is renamed, moved or
removed.

### Added

- The engine reference site under `docs/`, built by `docs.yml`: every module,
  public and private, in the layout of the cultivars documentation, whose
  header, footer and cross-references it shares.
- An example in every module docstring, on every module-level function and
  on 176 of the 218 classes. `pytest --doctest-modules src/cultivars_engine`
  collects 564 items and all pass without cultivars installed.
- Docstrings on the constants, record fields and protocol members that had
  none: the texts of `_core._notes`, the tables of `_core._mappings`, the
  fields of `_core._containers` and the members of `_core._protocols`.

### Changed

- The docstrings of all 60 modules are brought to one template: the
  mathematics in LaTeX, `Args` on every function and method that takes
  arguments, `See Also` on every class, and a module docstring that states
  what the module holds, the two commitments that shape it and its layout.
  `Raises` lists the package's exceptions only; a builtin that can escape
  is named in a `Note`.
- A known defect is stated in a `Warning` or `Note` on the object it
  belongs to, and where the outcome is deterministic an example pins it, so
  the example fails when the defect is fixed.
- `_core._matrices._first_order` passes its `sort` callable to
  `scipy.linalg.ordqz` without a cast, which is what `scipy-stubs` 1.18.1.3
  types. No runtime change.

### Fixed

- The examples of `cultivars_engine.exceptions` and
  `cultivars_engine.summary` no longer import cultivars. The doctest run of
  the package had six failures in an environment without it.
- Docstrings that described something other than the code, among them: the
  module docstring of `exceptions`, which still described the warning
  categories that live in `warnings`; `summary`, which listed a `to_html`
  renderer that does not exist; `typing`, which called every alias but one
  a closed list where four of the nineteen names are not; the package
  docstring, which counted three public modules where there are four; and
  `_internals._models`, which described fitted results and named three
  classes that do not exist.
- Cross-references that did not resolve in the reference build. With the
  type-annotation targets set aside, the build has no unresolved reference
  to an engine or cultivars name.

## [0.0.7] - 2026-12-22

Pinned by cultivars 1.0.0a10.

### Added

- `switching_mean`, `switching_ar` and `switching_variance` properties on
  `_MarkovSwitchingModel`, so a result builder no longer reads the private
  slots (#25).
- `rows_label` on `_validate_exog_matrix`: what the row count is checked
  against when it is not an endogenous panel, so a future path read
  against a forecast horizon can report `steps` (#57). The default message
  is unchanged.
- Named constants in `_core._defaults` for values that were inline:
  `_STUDENT_DF_START` (#128), `_ADAPTIVE_PILOT_RIDGE` and
  `_ADAPTIVE_WEIGHT_FLOOR` (#125), `_FACTOR_SV_MIN_OBS` (#38),
  `_NS_MIN_MATURITIES` and `_NS_MIN_DATES` (#64). No value changes.

### Changed

- `_ThresholdModel` and `_SmoothTransitionModel` refuse a constant
  threshold or transition variable at construction with a
  `SpecificationError` (#111). A constant series reached the smooth-
  transition fit before and failed there with a `NumericalError`.
- `_PanelVectorAutoRegressionModel.effects` is annotated `PanelEffects`,
  not `str`, so a result that stores it can carry the literal type
  (nikhilxsunder/cultivars#342). The value is unchanged.
- `_CONDITIONAL_REFUSAL` names `to_varx()` beside `forecast()` as what a
  conditional error-correction model does offer (#132).
- The mean-function criteria note says what to compare against a linear
  fit by: squared residuals or out-of-sample error (#96).
- Docstrings now state: the presample rule of the conditional-variance
  mean layer, `max(ar_lags, ma_lags)` under an ARMA mean (#21); the
  `n_kept` rule of the samplers (#39); the degrees-of-freedom correction
  of the sparse VAR's covariance (#41); that the Student-t sampler's kept
  tail index and weights are not one joint draw (#127); and, on `compare`,
  that two fronts of one model print as two rows (#90) and that models
  with different presamples fail the sample check (#98).

## [0.0.6] - 2026-12-22

Pinned by cultivars 1.0.0a9.

### Added

- `_StochasticVolatilityModel._quasi_start`, the quasi-likelihood fit with
  no leverage check, used as the warm start of the particle estimator and
  of both samplers; `_unpack_fit` and `_pack_fit`, the particle fit's
  reparameterization; `_LEVERAGE_START_GRID` in `_core._defaults`.
- `_validate_draw_schedule` in `_core._validators`, the one check of a
  sampler's `n_draws`, `n_burn` and `thin`. It replaces nine copies of the
  same two refusals in `_internals._models` and `_internals._chains`.
- `_MarkovSwitchingModel._validate_em_controls`, shared by the univariate
  and vector Markov-switching fits.
- `_VectorPosteriorDrawsResult.ma_representation`, the moving-average
  matrices at the posterior-mean coefficients (#45, #28). It was the one
  member of the closed-system surface the posterior results lacked, so
  none of them could be the source of a spillover table, a spectral view
  or an identification scheme.
- `_VectorInferenceMixin._portmanteau_regressors`, the regressors per
  equation that `portmanteau_test` charges against its degrees of freedom
  (#62). It is the design width, as before; a result whose design carries
  columns that are not dynamic overrides it.

### Changed

- Static type checking moves from mypy to [ty](https://docs.astral.sh/ty/):
  the `lint` dependency group, the pre-commit hook, the `analyze` workflow
  and the contributor docs now run `ty check`, configured under `[tool.ty]`
  in `pyproject.toml`. The source carries no suppression comments.
- `_UNRESTRICTED_TREND` and `_LEVELS_TREND` are annotated
  `dict[CointegrationTrend, Trend]`; their values were typed `str`.

- `_STUDENT_DF_GRID` starts at 3 instead of 2 (#44). A sampled degrees of
  freedom of exactly 2 made `scale * df / (df - 2)` infinite and that draw's
  predictive a Student-t with no variance. Posteriors over the degrees of
  freedom no longer put mass at 2.
- Every array field of a `_VectorResult` is held as a read-only view (#63).
  The records were frozen but their arrays were writable, so assigning
  into `result.resid`, or into a slice an accessor returned, changed the
  result. Such an assignment now raises NumPy's `ValueError`. Nothing is
  copied, and the arrays the estimator built stay writable.
- The path simulators report a malformed `n` or `burn` in the words of
  `_validate_order` (`n must be >= 1; got 0.`), not in their own
  (`n must be positive and burn non-negative; got 0, 0.`).

### Fixed

- `_ShortMemoryVarianceModel._build_objective` splits the starting
  persistence across the lags of each block (#168). Every lag started at
  the full one-lag value, so any GARCH, GJR or EGARCH with more than one
  `alpha`, `gamma` or `beta` lag started on or beyond a unit persistence,
  where the criterion is the penalty; the fit returned its starting values
  with `llf = -1e10`. One-lag models start where they did.
- `_ConditionalVarianceObjective.is_admissible` refuses a GJR draw whose
  loading on a negative shock, `alpha_i + gamma_i`, is below zero at any
  lag (#88). `gamma` is searched unconstrained, and such a draw lets a run
  of negative shocks carry the conditional variance through zero.
- `_SmoothTransitionObjective` scores the penalty for a threshold outside
  the sample range of the transition variable and for a draw that leaves
  either regime fewer effective observations than coefficients plus one
  (#109). The threshold was unconstrained, and on some samples the search
  walked it past every observation: one regime was fitted to a handful of
  tail points and its coefficients reached `1e12`. Fits whose search stays
  on the data are unchanged.
- Every sampler refuses `thin > n_draws - n_burn` (#119), which kept a
  single draw, and a negative `n_burn`, which indexed past the kept arrays.
- `_MarkovSwitchingModel._fit_family` and
  `_MarkovSwitchingVectorAutoRegressionModel._fit_markov` refuse
  `max_iter`, `n_init` and `screen_iter` below one and a `tol` that is not
  positive and finite (#99). `n_init=0` was read as one start,
  `screen_iter=0` scored every start at its initialization, `max_iter=0`
  returned the screening pass as the final fit, and `tol <= 0` could never
  converge.
- `_NeuralThresholdModel` refuses a `trim` outside `[0, 0.5)` at
  construction (#94). A negative share admitted every split and a share of
  a half or more failed at `fit` with an error that blamed the threshold.
- `_simulate_arma`, `_simulate_conditional_variance`,
  `_simulate_markov_switching`, `_simulate_two_regime` and
  `_simulate_perturbation` refuse a non-integer or boolean `n` or `burn`
  with `SpecificationError` (#84). A fractional length reached the array
  allocation and raised a NumPy `TypeError`.
- The Box-Jenkins specification error for a tuple of the wrong length names
  `seasonal_order` when that is the argument at fault (#103).
- `_VectorErrorCorrectionModel._fit_family` counts the free entries of
  `beta` in `n_params` (#131). It counted `alpha` and the short-run
  regression but not the `rank * (k_cointegrating - rank)` entries the
  normalization of `beta` leaves free, so a VECM(2) of rank one on two
  variables reported 11 parameters instead of 12. The count now equals
  the levels VAR's less the `(k - rank) * (k_cointegrating - rank)` rank
  restrictions, for every Johansen case and for the conditional model.
  Information criteria and likelihood-ratio degrees of freedom on VECM
  and VECMX results change accordingly; they were biased toward the
  error-correction model.
- `_ThresholdModel._fit_family` and `_SmoothTransitionModel._fit_family`
  count the innovation variance in `n_params` (#110). A SETAR(1) with a
  stated delay reported 5 parameters and an LSTAR(1) 6, against 6 and 7
  estimated quantities, while `AR`, `ARMA` and the Markov-switching fits
  counted the variance. Information criteria ranked the observed-regime
  families against the linear ones with a one-parameter bias in their favour.
- `_ThresholdModel._fit_family` and
  `_ThresholdVectorAutoRegressionModel._fit_regimes` count the delay in
  `n_params` when it is searched over more than one candidate (#49). A
  stated delay, and a search with a single candidate (`order=1`), add
  nothing. The speed, location and threshold were already counted in the
  vector fits (#48).
- `_StochasticVolatilityModel._fit_particle` estimates the degrees of
  freedom under `dist="t"` and the leverage correlation under
  `leverage=True` (#112, #113). Its search vector held the three
  log-variance parameters only, so a heavy-tailed particle fit was the
  Gaussian fit and a leveraged one returned `rho = 0.0` with the plain
  model's likelihood. The vector now ends in `log(nu - 2)` or
  `arctanh(rho)`; the leveraged search starts from the best of
  `_LEVERAGE_START_GRID` at the quasi-likelihood estimates.
- `_StochasticVolatilityModel` counts `nu` and `rho` in `n_params` where
  they are estimated: `nu` in the quasi-likelihood and particle fits, `rho`
  in the particle fit (#112).
- `_StochasticVolatilityModel._fit_quasi` raises `SpecificationError` for a
  leveraged model instead of returning the fit of the model without the
  correlation (#113). `_sample_gibbs` and `_sample_chain` raise it as well:
  the Gibbs sampler ignored the specification, and the particle chain ran
  to completion and then failed in `_SVPosterior._from_chain` with an
  `IndexError`.

## [0.0.5] - 2026-11-29

Pinned by cultivars 1.0.0a8.

### Added

- `cultivars_engine.warnings`, the warning hierarchy. `CultivarsWarning`
  is the base class: a `UserWarning` that no site emits directly, so one
  filter on it silences, records or promotes every warning the package
  emits on purpose and leaves those from `numpy` and `scipy` alone.
- `DegenerateCaseWarning`, for an argument inside its permitted range
  that collapses a method to a limiting case, such as a particle filter
  asked for one particle. Nothing in the engine emits it yet.

### Changed

- `StabilityWarning` and `ExperimentalWarning` move from
  `cultivars_engine.exceptions` to `cultivars_engine.warnings`. They are
  no longer importable from `cultivars_engine.exceptions`, which now
  holds the four exception classes only.
- `StabilityWarning` and `ExperimentalWarning` derive from
  `CultivarsWarning`. Both were direct `UserWarning` subclasses and are
  still `UserWarning`s, so filters written against that class keep
  working.
- John Bernardin joins Nikhil Sunder as maintainer and co-author. The
  copyright notice names both in `LICENSE`, in every MIT file header and
  in `__about__.__copyright__`; `__author__` and `__email__` list both;
  `pyproject.toml` gains a `maintainers` field; and `.github/CODEOWNERS`
  assigns every path to both.
- `CITATION.cff` lists John Bernardin as second author, with his ORCID,
  in the engine's own entry and in the preferred citation of cultivars,
  and the BibTeX entry in the README matches it.

### Fixed

- `_NonlinearStateSpace.particle_filter` and `particle_smoother` accept
  `n_particles=1` (#166). Both raised `SpecificationError` below 2. One
  particle is the single-draw case that `DegenerateCaseWarning`
  describes; the engine accepts it without warning.
- The Chung (1999) reference in `_arch_infinity_weights` names its
  venue, a National Taiwan University working paper (#23).

## [0.0.4] - 2026-11-28

Pinned by cultivars 1.0.0a7.

### Added

- `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, `ACCESSIBILITY.md`,
  `ROADMAP.md` and `CITATION.cff` for this repository. Until now they were
  empty placeholders.
- Logo and banner artwork for the engine under `assets/`, with a variant
  for dark backgrounds.
- A pull request template, and an issue chooser that sends reports about
  public models to cultivars.

### Changed

- The package metadata describes the engine: `description` and `keywords`
  in `pyproject.toml`, and `__description__` and `__summary__` in
  `__about__.py`, which were cultivars' text or empty.
- CI: the workflows copied from cultivars are repointed to this package.
  The test workflow runs the docstring examples on Python 3.12 to 3.14,
  the analysis workflow reads `src/cultivars_engine`, and the release
  workflows look for `cultivars_engine-*` artifacts. cultivars' conda and
  feedstock jobs are removed from the release workflow.

### Removed

- The `fedfred` and `matplotlib` requirements. The engine imports
  neither. cultivars received `fedfred` through this package, so a
  cultivars release that pins this engine obtains it elsewhere.

### Fixed

- `_VectorResult.nobs` is annotated `int`. It was annotated `float` and
  has always held an `int` (#142).
- `*.pxd` is marked binary in `.gitattributes` and `assets/` is excluded
  from the pre-commit hooks, so the whitespace hooks no longer rewrite the
  Pixelmator sources as text.
- Docstrings name `cultivars_engine._core` and
  `cultivars_engine._internals` where 173 references across 26 files
  still said `cultivars.engine._core` and `cultivars.engine._internals`,
  and the `# filepath:` header of every source file gives its real path.
- Docstring examples match what the split package prints and imports:
  tracebacks name `cultivars_engine.exceptions`, `SummaryTable.__module__`
  is `cultivars_engine.summary`, and examples import from
  `cultivars_engine`. Seventeen examples that failed now pass.
- The package docstring of `cultivars_engine` describes the engine. It
  was cultivars' own.

## [0.0.3] - 2026-11-23

Pinned by cultivars 1.0.0a6.

### Changed

- `_core` and `_internals` are top-level subpackages. Import
  `cultivars_engine._core` and `cultivars_engine._internals` where 0.0.2
  had `cultivars_engine.engine._core` and
  `cultivars_engine.engine._internals`.
- `cultivars_engine.summary` and `cultivars_engine.typing` import from the
  new locations. Their public names are unchanged.

### Removed

- The `cultivars_engine.engine` subpackage.

### Fixed

- `cultivars_engine.__all__` lists the five modules the distribution
  ships: `_core`, `_internals`, `exceptions`, `summary` and `typing`. In
  0.0.1 and 0.0.2 it also listed `bayes`, `data`, `diagnostics`,
  `experimental`, `forecast`, `multivariate`, `spectral`, `state_space`
  and `univariate`, which belong to cultivars and are not in this package,
  so `from cultivars_engine import *` raised `AttributeError`.

## [0.0.2] - 2026-11-23

Not pinned by any cultivars release.

### Removed

- The `ns-sdn==1.0.0a1` requirement. The engine does not import `ns-sdn`.

## [0.0.1] - 2026-11-23

Not pinned by any cultivars release.

### Added

- First release. The private engine of cultivars, extracted from the
  `cultivars.engine` subpackage as it stood after cultivars 1.0.0a5, as a
  separate distribution with the import name `cultivars_engine`:
  `engine._core` (numerical primitives) and `engine._internals` (model
  machinery).
- `cultivars_engine.exceptions`, `cultivars_engine.summary` and
  `cultivars_engine.typing`, the three public modules that cultivars
  re-exports under `cultivars.exceptions`, `cultivars.summary` and
  `cultivars.typing`.
- `pandas` and `polars` extras for the dataframe conversions.
