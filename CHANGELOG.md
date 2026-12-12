# Changelog

All notable changes to `mixeff-rs` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
once 1.0.0 ships. See [VERSIONING.md](VERSIONING.md) for the authoritative
versioning contract (breaking-change rules across the Rust API, numerical output,
formula DSL, JSON schemas, and Julia parity) and
[docs/semver_policy.md](docs/semver_policy.md) for the module-by-module stable
vs. `unstable-internals` surface inventory.

## [Unreleased]

## [1.0.0-rc.8] - 2026-12-12

- Added `with_dense_threads` behind the native `scoped-parallel` feature.
  Hosts can set a thread budget per fit. Dense kernels use a private Rayon
  pool while progress and interrupt callbacks stay on the calling thread.
- Reduced work in dense crossed-model factorizations, solves and GLMM
  conditional-mode scoring. Floating-point rounding can differ. The optimizer
  defaults and convergence thresholds are unchanged.
- Introduced `mixeff-rs.portable-fitted-state` version `1.0.0`. Compatible
  readers verify and restore saved LMMs and GLMMs without refitting.
  Snapshots written by RC7 and earlier require the original build.
  See VERSIONING.md §2.D.

## [1.0.0-rc.7] - 2026-12-11

This candidate speeds up crossed mixed models and improves joint GLMM
convergence checks. The serialized schema versions are unchanged.

### Changed

- Crossed binomial-logit models, including those with correlated slopes,
  can use the analytic derivative of the full joint Laplace likelihood.
  TrustBQ can start with a single PIRLS solve and reuse its fixed-effect
  curvature to save one initial gradient evaluation per fixed effect.
  Rebuilds still probe every parameter. Fixed-effect covariance uses central
  differences of the full score over the active fixed and covariance
  parameters. The fit retains the objective-based routes for unsupported
  designs and unavailable scores.

- Large crossed LMMs fit several times faster (GH #24). Dense blocks larger
  than 256 columns now use [faer](https://crates.io/crates/faer)'s parallel
  kernels (rank-k downdate, Cholesky, triangular solve and inverse, large
  matmuls); `faer` is a non-optional dependency. The new default `parallel`
  feature runs those kernels in parallel through rayon, and
  `MIXEFF_NUM_THREADS` caps the threads (`1` is sequential). Builds without
  `parallel` (including `default-features = false`) and `wasm32` run them
  sequentially without the rayon dependency stack. Smaller
  blocks keep the existing bit-identical kernels. On a 272 × 500 subjects ×
  items design with 10 variance parameters an objective evaluation went from
  270 ms to 71 ms and the analytic gradient from 1.6 s to about 0.2 s.
- The analytic-gradient LMM optimizer route no longer runs uncounted
  finite-difference KKT probes inside its loop; keeps scalar, zero-correlation
  and last-diagonal variances from landing exactly on zero mid-search (where
  the gradient vanishes and the search could not leave), snapping them onto
  the bound at the end when that is no worse; and stops only at points the
  optimizer certificate accepts. On the design above the fit needs 73
  evaluations instead of 162 plus a full KKT-guided restart.
- The blocked-gradient selected-inverse guard rises from 4M to 2²⁴ dense
  entries, so crossed designs of a few thousand random effects per term keep
  the analytic gradient.

### Fixed (numerical)

- Joint GLMM fits can continue after an objective-tolerance stop when the
  stationarity check fails (GH #24). The automatic joint budget has a
  3,000-evaluation floor and an 8,000-evaluation ceiling. An explicit
  `max_feval` takes precedence. TrustBQ charges finite-difference Newton
  polish probes to that budget and starts a step only when it can afford its
  Hessian. Final convergence checks and fixed-effect inference have separate
  costs. TrustBQ reports progress from the first joint objective evaluation.
  Hosts can track stationarity checks and Hessian progress for polish and inference and use
  `try_compiler_artifact()` to cancel and retry inference.
- Crossed binomial-logit fits reuse a random-effects factor to solve nearby
  conditional-mode equations. Each objective evaluation rebuilds the factor
  at the accepted modes for the Laplace determinant. The same procedure
  reduces the cost of the finite-difference covariance calculation.
- A supplied joint GLMM covariance start skips the profiled optimization and
  obtains the corresponding fixed-effect start in one PIRLS solve.
  `restart_from_optimum` uses the fitted joint parameters and conditional modes.

- Large crossed LMMs whose analytic gradient was declined by the old
  selected-inverse guard, or whose gradient-route fit stopped on an
  accepted-step tolerance short of stationarity, now reach the optimum
  (GH #24). Before/after on the issue's 272 × 500 design,
  `(1 + x1 + … + x5 || sid) + (1 + x1 + x2 + x3 || item)`, REML: objective
  58926.062972 (free gradient 1.60, tolerance 0.024, reported
  `converged_interior`) → 58926.062777 (free gradient 0.005), matching
  MixedModels.jl. Fits that previously converged are unchanged within the
  parity band; every parity fixture and bench-harness objective gate passes.

### Fixed

- A declined gradient oracle is no longer silent: the stop label reads
  `GRADIENT_ORACLE_DECLINED(<reason>): …` and the optimizer certificate
  carries an `optimizer_route_fallback` diagnostic (GH #24).
- LMM certificates decide whether a failed gradient KKT check means "not
  optimized" from the Newton decrement against the objective tolerance
  instead of `|g| / |objective|`, which drifted with the number of
  observations; a failed check that leaves a converged status standing now
  emits a warning with `status_stands: true` (GH #24).

- LMM fits no longer panic on `wasm32-unknown-unknown`. Since the fit-phase
  timing diagnostics landed, every fit called `std::time::Instant::now()`,
  which aborts with "time not implemented on this platform" on that target.
  Timing now goes through an internal stopwatch that is inert on `wasm`
  targets, so `LinearMixedModel::fit_phase_timings()` returns `None` there;
  timing never influenced a fit, so results are unchanged.
- Threaded parametric bootstrap and profiling (`threads > 1`) run serially on
  `wasm` targets instead of panicking on thread spawn; results are
  bit-identical to the serial path, as on native.

### Added

- `wasm32` CI job (`.github/workflows/wasm.yml`) that builds with
  `--no-default-features` and runs a crossed LMM fit, a warm refit, and the
  threaded bootstrap/profile entry points under Node via `wasm-bindgen-test`.
  A wasm32 binary must still select a `getrandom` 0.2 backend itself
  (`getrandom/js`), as rand 0.8 requires.
- `benchmarks/wasm-crossed/`: native vs wasm32 (Node) fit-time benchmark for a
  crossed `(1 + condition || participant) + (1 + condition || item)` REML model.

### Changed

- `Cargo.lock`: `cobyla` 1.0.0 → 1.0.2 (1.0.0 does not compile for wasm32).
- The minimum `serde_json` version is now 1.0.157 so downstream builds
  also pick up the JSON validation fixes when refreshing an older lockfile.

## [1.0.0-rc.6] - 2026-11-13

Sixth 1.0 release candidate. Includes the boundary recovery and conditional
inference changes below, plus the accumulated engine improvements since RC5.
This starts a new RC soak period; it is not the final 1.0 release. The Julia
parity reference remains MixedModels.jl 5.9.0 on Julia 1.12.4. Existing reporting
schema versions and default inference choices are unchanged.

### Fixed (numerical)

- Native LMM optimization no longer collapses a weak variance component to
  zero when another independent component is at its boundary (#19). On the
  supplied 816-row fixture the REML criterion improves from
  `2313.004551863` to `2311.445601582`, matching the lme4 reference. Bounded
  variance-space recovery covers scalar and independent diagonal components;
  an invalid boundary cannot receive a converged certificate.
- Boundary score checks use normalized variance coordinates. Conditional
  inference uses dimensionless stationarity, curvature and snap checks, with
  predictor/response rescaling regressions for Satterthwaite and Kenward-Roger
  degrees of freedom and p-values.

### Added (conditional boundary inference)

- `LinearMixedModel::test_contrast_with_boundary_policy` and
  `BoundaryInferencePolicy::{Default, ActiveSet}` provide an explicit opt-in
  for Satterthwaite or Kenward-Roger inference conditional on certified zero
  variance components (#20). Supported boundary fits are unweighted REML
  models with estimated residual sigma and independent scalar or diagonal
  covariance blocks. Existing numerical and p-value safeguards still apply;
  unsupported explicit requests return a refusal without changing methods.
- Results report the selected components, whether conditioning occurred, and
  `Low` reliability. Selection uncertainty is not accounted for: the guide's
  exploratory calibration includes 6/58 conditional rejections at nominal 5%
  when the true component is nonzero. See the
  [boundary inference guide](docs/guide/boundary_inference.md) for interpretation,
  supported cases, numerical qualification and benchmark details. R-wrapper
  adoption requires a separate engine pin and interface update.

### Changed (boundary certification cost)

- Additional post-fit covariance score evidence follows the existing deferred,
  cached certificate path. Recovery checks still run during optimization.
  Valid zero-variance benchmark fit medians are 0.114 ms (816 rows) and 0.958 ms
  (8,160 rows), versus 0.114/0.936 ms before this change; first inspection adds
  0.014/0.057 ms. These are local native release measurements, not R timings.
- Failed recovery probes are recorded as diagnostics. Redundant restart
  cloning was removed, and conditional KR validates covariance-component
  labels and dimensions before selecting its active subset.

### Fixed (case-weighted LMMs; #15, #16)

- Weighted LMM fits with `sum(log(weights)) > 0` no longer return the
  starting `theta`. The TrustBQ, NLopt, PRIMA and COBYLA drivers evaluated
  trial points on the internal profiled-objective scale, which omits the
  theta-constant observation-weight term, while the best-candidate tracker,
  the invalid-point barrier and `finalize_fit_result` used the user-facing
  `optsum.finitial` / `objective_at` scale. Every trial therefore looked
  worse than the start by `sum(log(weights))` and the default optimizer
  (BOBYQA with NLopt, TrustBQ without) stopped at the initial point with
  `converged() == true`. All drivers now apply the weight term to every
  trial value, so one scale is used throughout. Unweighted fits are
  bit-identical. For weighted fits `optsum.fmin` and `fit_log` objectives
  from these drivers are now the user-facing objective (as pattern search
  already reported), which also makes fitted-state snapshots of weighted
  fits pass their objective check (`tests/weighted_fits.rs`).
- `BoundaryLikelihoodRatioTest::variance_component` no longer reports a
  statistic for a weighted mixed model against an unweighted
  `LinearModelFit`. Likelihood-ratio comparisons (boundary LRT, comparison
  tables, bootstrap LRT) refuse model pairs fitted with different case
  weights.

### Added (case-weighted LMMs; #16)

- `LinearModelFit::fit_weighted` (weighted least squares with the
  log-likelihood on the weighted-LMM scale) and
  `LinearModelFit::fixed_effects_reference(model, formula)`, which builds
  the fixed-effects-only reference of a mixed model with that model's case
  weights. Wrappers testing the only random-effect term should use the
  latter instead of `LinearModelFit::fit(response, model_matrix, ..)`.
- `MixedModelFit::case_weights()` (default `None`), implemented for
  `LinearMixedModel` and `LinearModelFit`.

### Fixed (likelihood-ratio follow-ups to #15/#16)

- `LikelihoodRatioTest::test` / `test_with_formulas` now apply the same
  case-weight guard as the other likelihood-ratio paths. They previously
  returned a statistic for a weighted mixed model against an unweighted
  `LinearModelFit`.
- GLMMs report their prior weights through `MixedModelFit::case_weights()`,
  so LRTs and comparison tables refuse GLMM pairs fitted with different
  prior weights (e.g. different binomial trial counts). Unweighted GLMMs
  still report `None`.
- Fixed-effect likelihood-ratio tests between GLMMs are no longer refused
  as "REML". A GLMM's `opt_summary()` is its working LMM's summary, whose
  `reml` flag keeps its default of `true`; the comparison classifier now
  reads the new `MixedModelFit::is_reml()` (default `opt_summary().reml`),
  which GLMMs override to `false`. GLMM numerics are unchanged.

### Fixed (CI)

- The scheduled Julia parity job failed every week from 2026-10-12: the
  generator still emitted the pre-lme4-2.1 `gamma_glmm_engines.json`
  (`rust_reference`, lme4 row, verdicts and notes), while the checked-in
  fixture had been updated for lme4 2.1. The generator now carries the
  same static values, so the gate compares only the MixedModels.jl row it
  regenerates, and `--accept` no longer reverts the lme4 2.1 update.

### Added (host-bridge performance; pre-CRAN audit §5.2(c), §5.4, §5.9)

- `CompiledModelSpec` (`mixeff_rs::model`): compile and audit a formula
  against its data once (`CompiledModelSpec::compile` /
  `compile_with_policy`), inspect the pre-fit artifact (`artifact()`), keep
  it alive (`into_owned()`), then build the model from it without a second
  compile/audit — `LinearMixedModel::from_compiled(spec, weights)` and
  `GeneralizedLinearMixedModelBuilder::from_compiled(spec, family)`.
  `LinearMixedModel::new` and the GLMM constructors are now implemented as
  "compile, then build from the spec", so both routes produce bit-identical
  models, artifacts and fitted-state snapshots
  (`tests/compiled_spec_equivalence.rs`).
- Deferred-certificate hooks for hosts that keep a fitted model alive:
  `certificate_evidence_pending()`, `complete_certificate_evidence()` (both
  models), and, under `unstable-internals`, `compiler_artifact_deferred()`
  — the stored artifact without forcing the deferred derivative /
  profiled-optimum evidence (only the certificate's evidence, its status
  and the PIRLS provenance diagnostic are provisional in that view).
- `FitSummaryPayload::from_generalized_model` no longer forces a deferred
  PIRLS certificate (it only reads the fit metadata).
- `examples/bench_bridge_path.rs`: bridge cost model (two-call compile+fit
  with and without the duplicate compile/audit, deferred certificate, and
  follow-on inference cold vs on a live model).

### Fixed (lme4 parity; pre-CRAN audit section 2)

- `LinearMixedModel::random_effect_terms()` now reports the random-effect
  structure (diagonal `||` blocks as one scalar entry per column), so model
  comparison detects non-nested and reverse-nested random effects.
- `BoundaryLikelihoodRatioTest`: the 50:50 chi-square mixture is used only
  when exactly one variance is added; comparisons that add only
  correlations (`||` vs `|`) use the ordinary chi-square(df).
- `||` with a factor expands like lme4 (`(1 + x + f || g)` →
  `(1 + x || g) + (0 + f | g)`), and random-effect bases use R's
  `model.matrix()` coding (`(0 + f + h | g)` is full rank).
- Estimated-dispersion GLMMs (Gamma, inverse Gaussian, Gaussian with a
  non-identity link) follow lme4 2.1-0's corrected handling
  (`glmerControl(disp_method = "moment", disp_dof_correction = TRUE)`): φ is
  profiled inside PIRLS with lme4's damped fixed-point iteration, the
  working weights carry 1/φ, θ is the absolute random-effect SD (VarCorr is
  θ), `sigma()` = sqrt(φ) with φ = deviance / (n − rank([X, Z])), and the
  fixed-effect covariance is no longer rescaled by σ². θ, β, σ, logLik
  (no longer offset from glmer's), deviance and AIC match lme4 2.1. The
  working weights and factorization are refreshed at the accepted PIRLS mean
  before the Laplace/AGQ evaluation (lme4 GH #998); for fixed-dispersion
  families this moves estimates by < 1e-7. New
  `GeneralizedLinearMixedModel::set_dispersion_method`
  (`GlmmDispersionMethod::{Moment, Legacy}`),
  `set_dispersion_dof_correction` and `set_max_phi_iter` mirror lme4's
  controls; `Legacy` reproduces the previous (lme4 < 2.1) behaviour, and
  GLMM snapshots written before this change restore as `Legacy`.
- Estimated negative-binomial θ maximizes the GLMM log-likelihood like
  `glmer.nb` instead of a conditional update.
- GLMM `stderror()` / bootstrap replicate SEs never fall back to unscaled
  working-LMM SEs.
- Rank-deficient X keeps the earlier of two collinear columns (R's `qr()`
  rule); dropped coefficients stay 0 in `coef()` (so `L * coef` contrasts and predictions are unaffected) and are listed by
  `MixedModelFit::dropped_coef_names()`.
- Unused grouping-factor levels are dropped; REML treats a non-positive
  `L_XX` pivot as infeasible; `a*b - b:a` removes `a:b`; cluster
  resampling relabels nested grouping factors per draw; the design audit
  codes interactions like the fitted design; bootstrap interval helpers no
  longer panic (`try_shortest_cov_int` added).

### Added

- `stats::profile_sdcor` / `profile_sdcors`: profile-likelihood intervals on
  lme4's `.sig01`/`.sigma` (SD/correlation) scale; included in `profile()`
  and the profile CI payload next to the θ rows.
### Added

- Opt-in, bit-identical parallelism for parametric bootstrap and profile
  likelihood (no new dependencies): `BootstrapExecutionOptions { threads }`
  with `parametricbootstrap_with_options` / `parametricbootstrap_glmm_with_options`,
  `FixedEffectBootstrapOptions::threads`, and `stats::profile::ProfileOptions`
  with `profile_with_options`. Default 1 (serial). Responses are simulated
  serially; workers never invoke host callbacks. Adding
  `FixedEffectBootstrapOptions::threads` breaks exhaustive struct literals.

### Changed

- Faster dense kernels in the blocked factorization: blocked Cholesky, column
  triangular solve and lower-triangle downdate for dense blocks; bit-identical
  up to 256 columns, rounding-level (~1e-13) differences above.
- Kenward-Roger adjusted covariance via the Woodbury identity in O(q² + n·p)
  memory instead of dense `n × n` component matrices (results agree to ~1e-10).
- Satterthwaite uses an analytic `vcov_beta` Jacobian (agrees with the former
  finite-difference one to ~1e-9) and computes its ingredients once per fit.
- GLMM PIRLS rebuilds A blocks in place and drops per-iteration allocations
  (bit-identical results).

## [1.0.0-rc.5] - 2026-10-07

Fifth 1.0 release candidate. Includes fitted-state restoration and numerical
correctness fixes for nested LMM optimization, joint GLMM conditional solves,
refits, and extreme Wald tails. This starts a new RC soak period; it is not
the final 1.0 release.

### Added

- Engine-owned `snapshot_json` / `restore_json` methods for fitted LMMs and
  GLMMs. The opaque `mixeff-rs.fitted-state` schema `1.0.0` retains construction
  inputs, fitted state, working factors' inputs, and fit evidence. Restoration
  checks compatibility and reconstructs at fixed parameters without optimizer
  search or PIRLS. Payload checksums detect corruption; nonfinite fitted state
  is refused, and initial/trial optimizer objectives use lossless encoding. See
  [the snapshot contract](docs/guide/06_fitted_state_snapshots.md) for compatibility and
  downstream adoption requirements. Existing reporting schema versions do not
  change.

### Fixed

- Fitted-state snapshots retain the TrustBQ start ladder, sample reuse,
  gradient oracle, and active-face refit strategies for both standalone LMMs
  and GLMM working LMMs. Restored templates preserve these controls on later
  refits; restoration itself still performs no optimizer search.
- LMM refits retain the template's optimizer controls, explicit optimizer
  selection, audit fields, and progress callback instead of applying default
  fit options.
- Unavailable derivative probes are recorded without nonfinite numeric
  measurements. A finite gradient remains available when only the Hessian
  probe fails; unavailable GLMM gradients cannot silently become certified
  convergence. Deterministic fallback snapshots retain their fitted evidence
  without entering an optimizer during restoration.

### Fixed (numerical)

- Native TrustBQ gradient-oracle steps minimize the original quadratic along
  the feasible shifted-Newton direction when an indefinite Hessian requires
  damping. The default-budget PW2 nested REML fit now converges in 34
  evaluations: objective `444.59054844` -> `439.73151877`, residual SD
  `3.27530882` -> `0.60217188`. Original lme4 parity bounds are retained;
  the analytic gradient oracle remains enabled and interpolation steps are
  unchanged.
- Joint GLMM conditional solves minimize the conditional penalized likelihood,
  require a finite mode score, and refresh working factors at the final modes.
  Optimizer and derivative probes reject unfinished conditional solves. On the
  centered OSF fixture the intercept changes from `-3.21919866` to
  `-3.19828443` and the free-gradient residual from `15.1135` to `0.000219`;
  the original coefficient and log-likelihood parity bounds now pass. The
  fast profiled-PIRLS fitting convention is unchanged.
- Negative-binomial conditional deviance uses stable logarithms near the
  Poisson limit. For shape `25074971.4082`, response `3`, and mean `3.001`,
  the unit deviance is `3.33259238e-7`, preserving small differences needed
  by conditional solves and derivative probes.
- Two-sided normal Wald p-values use the survival function directly in LMM
  inference, joint-GLMM inference, coefficient tables, and summary fallbacks.
  Representable extreme tails no longer round to zero through CDF subtraction:
  `z = 10.72795548907` now gives approximately `7.524247963e-27` instead of
  `0.0`. Genuine floating-point underflow remains possible for larger z-values.
- GLMM `refit`, `refit_with_options`, and `refit_with_start` preserve the
  template's effective estimator, quadrature setting, and caller optimizer
  controls. Joint Laplace/AGQ templates no longer silently switch to profiled
  fast PIRLS. A joint refit that substitutes fast PIRLS returns an error, so
  parametric bootstrap records it as a failed replicate rather than mixing
  estimators. A template that already returned a labelled fast-PIRLS fallback
  is refitted using that effective estimator.

### Known limitations

- Passing GLMM stationarity checks does not imply that a full Hessian
  certificate is available. Unavailable Hessian evidence remains explicit.
- Downstream R/Python engine pins and snapshot adoption require their own
  integration checks; the crate release does not update those wrappers.

## [1.0.0-rc.4] - 2026-09-27

Fourth 1.0 release candidate. Includes native joint-GLMM optimizer corrections,
more explicit numerical-check outcomes, and covariance provenance in inference
outputs. This starts a new RC soak period; it is not the final 1.0 release.

### Changed (diagnostics and wire contracts)

- Optimizer termination, boundary status, derivative checks, and restart
  verification remain separate evidence. Incomplete checks now distinguish
  `skipped`, `unavailable`, `deferred`, `timed_out`, and `not_assessed`; a timeout
  may carry host-recorded elapsed time, budget, and an attempt receipt. A missing
  result does not imply a timeout or a passed check. Computed profiled-GLMM
  checks that reject their predicate are recorded as failed.
- Replacing derivative evidence clears stale passed checks and derivative
  summaries. A passed gradient with an unavailable Hessian no longer certifies
  the combined derivative inspection. The optimizer's original return code is
  preserved. `ConvergenceStatus::Converged` documents optimizer termination,
  rather than claiming independent verification of a local optimum.
- `mixedmodels.fixed_effect_inference_table` schema `1.1.0` -> `1.2.0`:
  every row records the covariance actually used for its SE or statistic.
  Sources include model-based LMM covariance, Kenward-Roger adjusted covariance,
  and the joint-Laplace active Hessian. A rejected Kenward-Roger request that
  retains ordinary SEs is labelled model-based. Withheld inference is labelled
  unavailable. Missing provenance in legacy JSON defaults to `not_recorded`.
- `mixedmodels.fit_summary` schema `1.0.0` -> `1.1.0`: coefficient tables and
  summary rows carry covariance provenance, also displayed in standalone text,
  Markdown, HTML, and LaTeX output. Consumers should accept the new defaulted
  fields; consumers of unstable compiler diagnostics must handle the new
  incomplete-check variant and execution statuses.
- Working-Hessian Wald refusal messages explain this engine's inference-support
  policy. They do not imply that another implementation's RX-based standard
  errors are invalid. Passing numerical checks does not establish scientific
  model adequacy. These diagnostic/provenance changes do not change covariance
  estimators or numerical thresholds.

### Known limitations

- Existing `mixeff` R wrappers with an exact `fit_summary` schema `1.0.0`
  check must accept the additive `1.1.0` format before updating their bundled
  engine to this candidate. Building the bridge alone does not detect this
  runtime parser incompatibility; test both LMM and GLMM fit/summary calls.
- Generic GLMM `refit` still selects the fast estimator. Do not use it to
  bootstrap a joint-Laplace template; explicitly reconstruct/refit the same
  estimator instead. Estimator-preserving generic refits remain tracked for
  follow-up (`bd-01KYZH0X2AKK1QD83YHSW46ZX1`).
- Some two-sided Wald p-values use subtraction from the normal CDF, which can
  round representable extreme tails to zero. A reported zero is not proof of
  an exactly zero probability (`bd-01KYTJHA2CZJ0GCZ31WV5QQX4T`).
- PoTeC cross-engine benchmark results are not part of this release's evidence.

### Fixed (numerical)

- No-`nlopt` builds (`--no-default-features`, the native TrustBQ joint GLMM
  driver) now carry joint Laplace/AGQ fits to the optimum. The certified
  joint fit of contraception `use ~ 1 + age + livch + urban + (1 | dist)`
  stopped 1.05e-4 above it (2413.6165678658): TrustBQ's trust region and
  axis-sampled interpolation model worked in raw coordinates, where a radius
  that is local for the intercept (SE 0.149) spans 2.6 standard errors of
  `age` (SE 0.0079), and the model's truncation error there hid an `age`
  gradient of 2.6 when the FTOL stop fired. The driver now follows the
  NLopt BOBYQA fix (e774238):
  - it optimizes in coordinates `x = x0 + T z`: the β block of `T` is one
    profiled standard error per coefficient (capped at `max(1, |β|)`, as for
    NLopt's steps) times the Cholesky factor of the profiled fixed-effect
    correlation matrix, or the standard errors alone when that factor has a
    diagonal entry below 1e-3 (variance inflation above 1e6: collinear
    covariates, quasi-separation); each θ is scaled by the caller's
    `initial_step` when set (as for NLopt), else by 0.5, NLopt's θ step. The
    initial radius is one unit;
  - MixedModels.jl tolerances (ftol_abs 1e-8, ftol_rel 1e-12) replace the
    1e-7 / 1e-10 floors;
  - every FTOL or stagnation stop is confirmed by restarting from the
    incumbent at a tenth of the initial radius, with four interpolation
    models' worth of evaluations per restart, until a restart gains no more
    than the tolerance (at most 20 restarts within the budget). A stop that
    cannot be confirmed is recorded on the certificate;
  - the full quadratic model (all cross terms), the FTOL-band stall stop and
    the stationarity polish apply to joint spaces of up to 12 parameters
    (previously 5 to 8). Below 5 the diagonal model and 1e-6 stall band
    stopped the three-parameter rare-event Bernoulli AGQ5 fit 5.4e-7 high
    even under the tighter tolerances.

  Perturbation study (β/θ perturbed 1e-8..1e-5 relative, 28 starts per row):
  contraception, cbpp and culcita Laplace and cbpp, culcita and rare-event
  Bernoulli AGQ5 now all land within 1e-9 of the NLopt-path optimum (before:
  contraception 1.07e-4 and rare-event AGQ5 9.0e-7 high on every start) and
  certify `converged_interior`. Contraception reaches 2413.6164606930
  (NLopt path 2413.6164607097, Julia fast = false 2413.6164609); grouseticks
  joint Laplace, which exhausted its budget 5.2e-2 above the optimum, now
  converges to it. The labels follow: the no-`nlopt` contraception
  `(1 | dist)` and rare-event AGQ5 joint fits are certified
  `converged_interior` joint fits instead of the uncertified joint candidate
  or fast-PIRLS fallback that the Newton-decrement certificate (below)
  assigned them. Contraception now takes 825 evaluations (was 360), about
  0.4 s in a release build. In the default build, joint fits with the
  default NLopt BOBYQA optimizer are bit-identical; `nlopt` builds that
  select `Optimizer::TrustBq` explicitly (for example through
  `GlmmFitOptions::with_optimizer`, warm-started refits, custom-θ fits or
  batch fits that go through `fit_joint_glmm_from_start`) change as above. Not yet robust: the nine-parameter contraception
  random-slope joint fit certifies from its default start but stops about
  1.4e-6 above the optimum from perturbed starts (before: up to 3.9e-6), and
  those fits are labelled uncertified candidates.
- Joint GLMM fits (both drivers) no longer swallow a host interrupt raised
  from the inner PIRLS progress report of an objective evaluation. It was
  read as an infinite objective and the fit carried on; it now stops the fit
  with `MixedModelError::Interrupted`, as interrupts elsewhere do.

### Changed (certification labels)

- Joint Laplace/AGQ GLMM stationarity is judged by a Newton-decrement
  estimate of the objective gap (`λ²/2`, deviance units) instead of the raw
  finite-difference gradient norm against 2e-2 whenever the estimate is
  assessed; tolerance 1e-6. The estimate uses the certificate's existing
  probes (central second differences) plus the fixed-effect block of the
  working PLS Hessian, so it costs no extra objective evaluations; a stop it
  would reject first has its single-probe covariance-parameter curvatures
  confirmed at the escalated steps (four evaluations each). The
  pure-diagonal fallback (no usable working block) is recorded but does not
  decide. Gradient
  magnitudes depend on parameter scaling; the gap does not. On a calibration
  set of premature stops (contraception, cbpp, culcita; Laplace and AGQ) the
  estimate tracks the true gap within a factor of 1.5, while the raw
  gradient certified stops up to 1.6e-3 above the optimum and rejected
  stops 5e-7 above it. Fitted values are unchanged; only `fit_status` and
  the labels that follow it can move:
  - `converged_interior` → `not_optimized` for stops whose estimated gap
    exceeds 1e-6 although the raw gradient passed (for example the
    no-`nlopt` TrustBQ joint AGQ fit of the rare-event Bernoulli set, 1e-6
    above the optimum). Such a fit is then returned as the labelled
    uncertified joint candidate, or as the labelled fast-PIRLS fallback when
    the joint fit did not improve on its start.
  - `not_optimized` / `not_assessed` → `converged_interior` for stops whose
    raw gradient exceeded 2e-2 only along stiff directions (grouseticks joint
    Laplace, whose `cHEIGHT` curvature is 1.7e5; the no-`nlopt` contraception
    random-slope fit).
  - `not_assessed` → `not_optimized` when the decrement assesses a gap the
    noise-aware gradient could not (no-`nlopt` contraception joint fits,
    1.05e-4 above the optimum).
  When the decrement cannot be assessed (a coordinate without a determined
  gradient or positive curvature), the previous gradient rule decides.
- `OptimizerCertificate` gains an optional `stationarity_decrement` field
  (`NewtonDecrementEvidence`: gap tolerance, the gradient readings used,
  excluded coordinates with reason codes, the eager estimate and verdict,
  and a `full` estimate from the finite-difference joint Hessian when
  joint-Laplace inference is computed). The field is omitted when absent, so
  existing artifacts serialize unchanged; the certificate lives in the
  `unstable-internals` compiled-artifact schema.

## [1.0.0-rc.3] - 2026-09-23

Documentation-only release: no code, API, or numerical changes from
1.0.0-rc.2. It exists so crates.io and docs.rs carry the corrected README and
crate description. The RC soak clock is not reset.

### Documentation

- README rewritten for clarity. It describes mixeff-rs as a native Rust
  implementation of the penalized-least-squares/PIRLS formulation, tested
  against lme4 and MixedModels.jl. It names GLMM options by the Rust API, says
  precisely what each parity gate checks, and its quick start runs as a
  doctest.
- Crate description (crates.io) updated to match.
- VERSIONING.md §3.1 separates the two guarantees that were conflated: Rust
  output is "within band" when every Rust parity test passes at its committed
  tolerance; the abs 1e-7 / rel 1e-8 drift-gate band applies to the
  MixedModels.jl reference fixtures themselves. §2.E, §3.2 and §3.4 follow.
- Supported-features guide lists `NegativeBinomial` (NB2, `Log` link) and its
  parametric bootstrap support.

## [1.0.0-rc.2] - 2026-09-22

Second 1.0 release candidate. Corrects the Type III term hypothesis, the
profiled-GLMM fixed-effect covariance scale, and R's coding of non-marginal
interactions; adds warm-started refits, host progress/interrupt callbacks, and
GLMM convergence verification; and cuts construction, optimizer, and post-fit
cost substantially. Default-path results stay inside the documented parity band
on the fixture corpus. Because this RC changes the meaning of existing outputs
(see **Fixed (numerical)**), the soak clock restarts (VERSIONING.md §5).

### Upgrading from 1.0.0-rc.1

These would be MAJOR changes after 1.0.0; they land in the RC line as
correctness fixes or deliberate convention changes. Check downstream code
and stored outputs for:

- Type III term tests now test the marginal hypothesis (different F/p for
  models with interactions); the old quantity is `coefficient_block`.
- Type I term tests follow R `terms()` order.
- Profiled (fast-PIRLS) GLMM `vcov` / `stderror` drop a spurious σ² factor.
- Non-marginal interactions use R's full dummy expansion (β and fitted values
  change for such formulas).
- Profiled GLMM covariance payloads report
  `status = "available_noninferential"` instead of `"available"`.
- With `nlopt`, fits with more than six θ parameters default to
  gradient-driven TrustBQ instead of NEWUOA.

### Added

- `RefitStart::{Initial, Fitted, From(theta)}` with
  `LinearMixedModel::refit_with_start` and
  `GeneralizedLinearMixedModel::refit_with_start`. `refit` keeps `Initial`
  (Julia `refit!` semantics); warm starts contract the optimizer's first step
  to `model::linear::WARM_REFIT_INITIAL_STEP` (0.75 / 8). GLMM warm refits also
  reuse the current conditional modes and fixed effects as the first PIRLS
  start.
- `FitProgress`, `FitProgressPhase`, and `FitProgressCallback` (throttled via
  `with_interval`), attached with `FitOptions::with_progress_callback` /
  `GlmmFitOptions::with_progress_callback`. A callback error stops the LMM
  optimizer, joint GLMM optimizer, PIRLS, and bootstrap loops and is returned
  as the new `MixedModelError::Interrupted` (code `"interrupted"`).
- `try_parametricbootstrap`: fallible LMM bootstrap that reports progress and
  propagates interrupts. `parametricbootstrap` is unchanged and ignores
  callbacks.
- `GeneralizedLinearMixedModel::verify_convergence` /
  `verify_convergence_with_options`, mirroring the LMM contract
  (restart-from-optimum and deterministic jitter refits of the estimator that
  produced the fit, attached to `certificate.verification`).
- `TrustBqGradientOracle` and `OptimizerControl::with_trust_bq_gradient_oracle`
  to override the analytic-gradient policy of the native TrustBQ path
  (A/B and diagnostic use; the default `FamilyPolicy` is recommended).
- `LinearMixedModel::fit_phase_timings()` returning
  `model::linear::FitPhaseTimings` (optimizer vs post-fit wall time).
  Diagnostic only; not part of any parity or serialized contract.
- `Formula::materialize_cow`: borrows the input `DataFrame` when the formula
  has no derived columns. `materialize` keeps its owned signature.
- Fixed-effect term tests gain a `coefficient_block` test type: the former
  Type III identity-block hypothesis (simple effects at the other factors'
  reference levels) under an honest name.
- TrustBQ stop code `GTOL_REACHED` (projected gradient below tolerance),
  classified as converged by `OptSummary`.
- Advanced surfaces outside the stable barrel (`model::batch`, documented
  unstable in `docs/semver_policy.md`): `BatchWarmStart::Chained { order }`
  chains per-column θ starts in a caller-given order.
  Behind `unstable-internals`: `EstimatorSubstitution` on the optimizer
  certificate and typed `requested_method` / `effective_method` on GLMM fit
  metadata.

### Changed

- Fixed-effect term Type I tests sequence terms by R `terms()` order
  (interaction order, then formula order), so `y ~ A*B + x` tests
  `A, B, x, A:B` rather than `A, B, A:B, x`. This matches R/lmerTest; results
  for formulas whose terms were already in that order are unchanged.
- `mixedmodels.fixed_effect_inference_table` schema `1.0.0` → `1.1.0`
  (`coefficient_block` value; Type III / Type I semantics as above and under
  **Fixed (numerical)**). Fixed-effect covariance-matrix schema `1.0.0` →
  `1.1.0`: working-Hessian payloads (profiled fast-PIRLS GLMM) now report
  `status = "available_noninferential"` with a reason instead of `"available"`;
  certified joint-Laplace payloads keep `"available"`. Consumers that test for
  `"available"` should also accept the new value.
- Certificate derivative evidence, the fast-PIRLS profiled-optimum
  certificate, and the joint-Laplace fixed-effect Hessian are computed on
  first inspection (artifact, certificate, audit report, `print_summary`,
  `vcov`/`stderror`, `coeftable`, prediction variance, `verify_convergence`)
  instead of eagerly at the end of `fit`. Inspected values are identical to
  the eager path; the cost moves to the first inspection.
- Certificate gradients come from the analytic profiled-deviance gradient
  (reported as `exact`); the Hessian is a central difference of that gradient
  and is reported separately as `finite_difference`, so certification
  quality stays `Approximate`. The objective-difference path remains the
  fallback when the blocked gradient cannot be formed.
- Default optimizer dispatch: with the `nlopt` feature, `n_theta > 6` fits
  now use gradient-driven TrustBQ instead of NEWUOA (a `max_time` budget
  keeps NEWUOA; `n_theta <= 6` keeps BOBYQA). The native (no-`nlopt`) TrustBQ
  path uses the analytic gradient for every family and reuses its quadratic
  model across rejected and well-predicted steps. Native builds also start
  crossed full-covariance vector-term fits with `n_theta >= 7` on the
  diagonal-first ladder with a 2000-evaluation budget.
- TrustBQ in the profiled/joint drivers accepts FTOL and stagnation stops
  only once the trust region has contracted by four halvings, and (on the
  gradient path) only when the projected gradient is within 1e3× of the
  gradient tolerance.
- A GLMM joint fit that falls back to fast PIRLS records the substitution on
  the optimizer certificate and in the audit report; `OptSummary`
  classifies such fits by the returned fast-PIRLS stop code.
- Audit and summary wording: recommendations phrased as options, the
  boundary skip reason stated once, `verify_convergence` pointer made
  host-agnostic, and plain-language random-effect explanations. Render-only;
  stored certificates unchanged.

### Changed (numerical)

All within the documented parity band (VERSIONING.md §3.1) on the fixture
corpus; the Rust parity tests against the Julia fixtures pass unchanged.

- Optimizer trajectories and evaluation counts change with the dispatch and
  TrustBQ changes above (for example, gradient-driven crossed benchmark rows
  52/110 evaluations instead of ~270/410). On flat large-θ objectives outside
  the fixture corpus the new default can stop at a lower objective than
  NEWUOA did (benchmark crossed rows: 1.9e-5 and 5.1e-5 lower).
- Sparse block products in the blocked Cholesky change summation order:
  arabidopsis fevals 122 → 143 and verbagg 41 → 43, objectives within 3.2e-10.
- Kenward-Roger's variance-parameter Hessian is built from the analytic
  gradient; KR denominator df can shift at the finite-difference noise level.

### Fixed (numerical)

- **Type III term tests now test the marginal hypothesis.** Previously each
  term used the identity block on its own coefficients, which under
  treatment coding with an interaction tests the simple effect at the other
  factor's reference level and depends on the reference level. Type III now
  uses SAS/`car`/`lmerTest` containment averaging (coding-independent,
  reference-invariant). Example (unbalanced A(2)×B(3) + covariate LMM): the old
  A-row F was 11.94 against lmerTest's 56.51; on a worked fixture the old F
  moved 18.01 → 14.94 when B's reference level was relabeled, while the new F
  is 9.985 under either.
  The old quantity is available as `coefficient_block`.
- **Profiled (fast-PIRLS) GLMM `vcov` / `stderror`** were on the inner
  working-LMM residual scale (a spurious σ² factor). They are now rescaled to
  the GLMM dispersion scale (exactly 1 for Bernoulli/Poisson; scaled families
  use the ML `sqrt(pwrss / n)` convention).
- **Non-marginal interactions** (e.g. `y ~ temperature + recipe:temperature`,
  no `recipe` main effect) now use R's full dummy expansion for the factor
  without a marginal term. Previously that factor was treatment-coded,
  dropping its reference-level column and constraining the model; fitted
  values and β for such formulas change to match R/lme4.
- TrustBQ no longer accepts FTOL stops at a coarse trust radius: a
  two-variance ML fit had stopped at radius 8.4e-2 with |gradient| 17.7.
- **Certified joint GLMM (NLopt BOBYQA) premature stops.** NLopt's BOBYQA
  reports `FTOL_REACHED` on the first small improving step regardless of the
  trust radius, so the joint (θ, β) fit could stop early at a point decided by
  platform rounding (contraception `(1 | dist)`: 9.2e-5 above the optimum on
  Linux/Windows, at the optimum on macOS). The driver now uses MixedModels.jl's
  tolerances (ftol_rel 1e-12, ftol_abs 1e-8), scales the β initial step by the
  profiled standard errors, confirms every FTOL stop with a restart at 0.1×
  the initial step, and raises the default budget from 200 to 500 + 80·n.
  Across perturbed starts (1e-8 to 1e-5 relative), every cbpp, culcita, and
  contraception Laplace/AGQ fit now lands within 1e-7 of the best objective
  (previously up to 2.5e-4 above). Joint objectives move down by up to
  ~1.7e-6 on macOS (contraception 2413.61646229 → 2413.61646071, MixedModels.jl
  `fast=false` 2413.6164609).

### Fixed

- `verify_convergence` on reduced-rank fits reports each run's effective
  ranks; the spurious "ranks changed" verdict is gone.
- A joint GLMM fit that followed a profiled stage no longer carries a stale
  deferral flag that could overwrite the joint certificate with profiled
  probes on inspection.
- Interaction/cell groupings key on level references rather than joined
  label strings, so two level combinations whose labels contain the
  separator no longer merge.

### Performance

Release profile, same host; objectives, θ, and evaluation counts
bit-identical unless noted above.

- Model construction 1.4–1.9× faster (borrowed data frame, single-pass audit,
  slice-based cross-product kernels, one pivoted QR, column-major Z).
- Nested scalar random effects keep sparse L blocks: grouseticks GLMM
  220 → 28 ms (lme4 246 ms).
- Joint Laplace: contraception `(1 | dist)` 265 → 129 ms (242 evaluations
  after the convergence fix above; 1.4× lme4), cbpp 4.2 → 2.1 ms (deferred
  Hessian, fixed-β PIRLS skips fixed-effect blocks, cached response
  log-constants). Joint AGQ(7): contraception 211 → 82 ms; n = 20k Bernoulli
  4.6 → 0.35 s.
- Profiled GLMM: verbagg 560 → 336 ms from weighted A-block rebuilds; deferred
  certificates add 1.25–1.74× on grouseticks, verbagg, and contraception.
- LMM: deferred certificate evidence 1.4–1.6× on crossed fits; gradient-driven
  TrustBQ cuts native-profile evaluations 81% (vector rows ~150–200 → ~20).
- Warm-started refits: LMM bootstrap 1.45–1.73× per replicate, GLMM
  1.2–2.4×. Batch per-column θ search 2.6× with 10× fewer allocations.

### Parity

- The Julia reference is pinned to **MixedModels.jl 5.9.0** (previously 5.3.0)
  through a committed `scripts/julia` Project/Manifest used by CI and the
  release workflow (Julia 1.12.4). The eight parity fixtures were regenerated
  under the pin: θ/β move by at most ~4e-9 and objectives by ~1e-10 relative,
  inside the abs 1e-7 / rel 1e-8 band; provenance strings record 5.9.0.
- The Julia drift gate now passes on Linux CI (it had never reached most
  fixtures there) and reports every drifting fixture instead of stopping at
  the first. Three references were only as precise as Float64 rounding
  allowed, which let Linux and macOS Julia land at different points:
  `kb07_ranef` and the `easy_full_rank` pathology fixture are now
  Newton-polished in 256-bit arithmetic from the MixedModels optimum (θ
  moves by up to 3.3e-4 / 6e-5), and `gamma_glmm_engines`, a boundary fit,
  is pinned to θ = 0 exactly with β from the Gamma GLM (β moves up to
  1.5e-5, now matching the Rust reference to ~1e-16). Each polish verifies
  that the new point is no worse than MixedModels' own optimum.
- `reduced_rank_unit_correlation` (pathology corpus) has no REML minimum, so
  MixedModels stops at an arbitrary θ. Its Julia fixture is now checked for
  its recorded behaviour rather than its digits (a named exception in
  VERSIONING.md §3.1). Every other fixture stays on the strict band.
- `comparison/lme4_results.json` regenerated at full precision
  (`digits = 17`); every value rounds to the previous record.
- Contraception `(1 | dist)` Binomial/Laplace promoted from
  `documented_divergence` to `release_blocking_parity` on the certified joint
  path: 9.1e-5 below lme4 (MixedModels.jl `fast=false` agrees with the Rust
  side within the parity band, 8e-11 relative); the gap had been an artefact
  of the 4-decimal reference. The random-slope row stays
  `documented_divergence`.

### Internal

- Fit-phase benchmark harness with same-host Julia GLMM references,
  re-pinned speed gates, and a Julia GLMM section in `comparison/REPORT.md`.
- Numerical-loop Clippy exceptions localized; tree rustfmt-clean.
- Cross-platform pinned tests hold objectives to the parity band and
  coordinates/SEs to commented looser tolerances (VERSIONING.md §3.1); the
  gradient finite-difference test uses a Richardson-extrapolated reference.

## [1.0.0-rc.1] - 2026-07-03

Work toward the 1.0.0 release. The numerics (PLS/PIRLS, blocked Cholesky,
profiled (RE)ML) are structurally stable; the remaining churn is in the public
API framing, the inference surface, and release infrastructure.

### Added

- `VERSIONING.md` — authoritative versioning policy covering the five versioned
  surfaces (Rust API, numerical output, formula DSL, JSON schemas, Julia parity),
  SemVer interpretation, numerical-tolerance band, MSRV policy, deprecation
  process, and downstream R/Python compatibility matrix.
- `RELEASE_CHECKLIST.md` — step-by-step release runbook (pre-release gates,
  version/changelog bump, package verification, tag, publish, soak, post-release).
- `LinearMixedModelBuilder` + `GeneralizedLinearMixedModelBuilder` +
  `FitOptions` / `ModelCriterion` — fluent construction that collapses the
  `fit(reml: bool)` boolean and the GLMM `new_with_*` constructor set into one
  chained surface. Additive; the existing constructors still work.
- `mixeff_rs::prelude` — glob-import module bundling `DataFrame`,
  `LinearMixedModel`, `GeneralizedLinearMixedModel`, `MixedModelFit`, `Family`,
  `LinkFunction`, `parse_formula`, `Result`, and `MixedModelError`.
- `pub use nalgebra;` — downstream code can name the exact `nalgebra` this
  crate builds against (it appears in public signatures) without pinning its
  own dependency to our minor version.
- `wald_confint` on `CoefTable` and `MixedModelFit`; `CoefTable` surfaces
  Satterthwaite / Kenward-Roger degrees-of-freedom rows.
- GLMM parametric bootstrap for Bernoulli / Binomial / Poisson families;
  parametric-bootstrap LRT route for one added variance component.
- Inference simulation harness (`examples/inference_route_simulation.rs`) with
  a stable JSON output schema.
- `mixedmodels.fit_summary` `1.0.0` — versioned JSON envelope for downstream
  wrappers that need objective values, optimizer metadata, coefficient tables,
  variance components, and summary-table rows in one stable payload.
- Stable `MixedModelError::code()` and `LinAlgError::code()` machine strings
  for downstream bindings that must branch without parsing display text.
- Default-feature compiler-contract coverage
  (`tests/compiler_contract_structure.rs`) so wire-serialization regressions
  are caught on every CI run, not only the NLopt leg.
- Expanded CI matrix (Linux/macOS/Windows, `--no-default-features`,
  `--features nlopt`, `--features prima`, MSRV-pinned leg), scheduled Julia
  parity gate, and a `cargo deny` / `cargo audit` supply-chain job.

### Changed

- `docs/semver_policy.md` reduced to the module-inventory appendix of
  `VERSIONING.md`; the broader policy prose that duplicated `VERSIONING.md` has
  been removed and replaced with a header note cross-linking to
  `VERSIONING.md` as the authoritative source.
- `#[non_exhaustive]` added to public enums and model/result structs where
  downstream construction should stay builder/accessor based; adding fields or
  variants is no longer a SemVer-major change.
- Solver internals on `LinearMixedModel` and `GeneralizedLinearMixedModel`
  sealed behind accessors / trait methods so 1.0 does not freeze the PLS,
  Cholesky, compiler-artifact, or PIRLS working-state layout.
- Numerical primitives (`linalg`) demoted from `pub` to `pub(crate)` — they are
  internal to the fit path, not part of the stable API.
- `compiler`, `datasets`, and `pathology` are no longer part of the default
  public API. They are `pub` only under the new opt-in `unstable-internals`
  Cargo feature (and `pub(crate)` otherwise), so the in-flux compiler/IR is not
  frozen into the 1.0 SemVer contract. Internal crate code is unaffected;
  downstream code that needs them must enable `unstable-internals`. CI runs an
  `unstable-internals` leg on every push so that surface stays tested.
- MSRV declared honestly as Rust 1.85, matching the current dependency graph's
  Rust 2024 edition requirement.
- Documented Clippy policy: numerical-loop exceptions are locally scoped with
  an explicit algebra or accumulation-order reason, while genuinely
  cross-cutting API and boundary exceptions remain crate-wide (see
  `src/lib.rs`).

### Notes

- This is a 1.0 release candidate. The stable API and wire-contract surface are
  intended to soak before the final 1.0.0 tag; any breaking RC feedback will
  require a new `-rc.N` release and restart the soak clock.
- Multivariate response (`cbind(y1, y2) ~ ...`), Gamma GLMM bootstrap,
  Kenward-Roger beyond the current scalar-test scope, full `I()` /
  formula-level transformations, first-class `polars`/`arrow` ingestion, and
  GLMM profile likelihood are explicitly **out of scope for 1.0** and tracked
  as post-1.0 work.

[Unreleased]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.8...HEAD
[1.0.0-rc.8]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.7...v1.0.0-rc.8
[1.0.0-rc.7]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.6...v1.0.0-rc.7
[1.0.0-rc.6]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.5...v1.0.0-rc.6
[1.0.0-rc.5]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.4...v1.0.0-rc.5
[1.0.0-rc.4]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.3...v1.0.0-rc.4
[1.0.0-rc.3]: https://github.com/bbuchsbaum/mixeff-rs/compare/v1.0.0-rc.2...v1.0.0-rc.3
[1.0.0-rc.2]: https://github.com/bbuchsbaum/mixeff-rs/compare/3332f3e2bd06a21d67bb519860475cdcec0ac9c1...v1.0.0-rc.2
[1.0.0-rc.1]: https://github.com/bbuchsbaum/mixeff-rs/tree/3332f3e2bd06a21d67bb519860475cdcec0ac9c1
