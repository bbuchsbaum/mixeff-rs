//! Joint Laplace/AGQ GLMM optimizer, its certification gradients/Hessians,
//! and joint-mode fixed-effect inference artifacts.
//!
//! Moved verbatim from `generalized/mod.rs` during the module split
//! (bd-01KWHYQSTWK60P6HA4S4B2K99P). No logic changes.

use super::*;
use crate::optimizer::trust_bq::TrustBqResult;

/// The gradient solver can deliberately snap to an equivalent covariance
/// boundary. Keep that point on roundoff ties so the parameter vector and
/// the certificate reflect the active set the solver accepted.
fn prefer_logged_joint_candidate(logged: f64, returned: f64, used_score: bool) -> bool {
    if !logged.is_finite() {
        return false;
    }
    if used_score && returned.is_finite() {
        let roundoff = 64.0 * f64::EPSILON * (1.0 + returned.abs());
        logged < returned - roundoff
    } else {
        logged <= returned
    }
}

fn normal_wald_two_sided_p_value(normal: &Normal, z: f64) -> f64 {
    2.0 * normal.sf(z.abs())
}

enum JointModeStart<'a> {
    Zero,
    Supplied(&'a [DMatrix<f64>]),
    PreviousProbe,
}

impl GeneralizedLinearMixedModel {
    /// Labelled joint GLMM Laplace fit.
    ///
    /// This path optimizes `[β; θ]` against the included-response-constants
    /// Laplace objective. The public `fast = false` path delegates here for
    /// `n_agq <= 1` when NLopt is enabled, while summaries keep it distinct
    /// from the fast-PIRLS profiled path and from labelled fallback results.
    #[cfg(feature = "nlopt")]
    pub fn fit_experimental_joint_laplace_with_response_constants(
        &mut self,
        verbose: bool,
    ) -> Result<&mut Self> {
        self.fit_joint_glmm_with_response_constants(1, verbose)
    }

    /// Labelled joint GLMM fit with response constants retained.
    ///
    /// For `n_agq <= 1` this is joint Laplace; for `n_agq > 1` this is joint
    /// AGQ and is accepted only for the scalar random-effect shapes permitted
    /// by [`validate_agq`](Self::validate_agq).
    pub fn fit_joint_glmm_with_response_constants(
        &mut self,
        n_agq: usize,
        verbose: bool,
    ) -> Result<&mut Self> {
        crate::model::snapshot::record_optimizer_entry();
        if self.lmm.optsum.feval > 0 {
            return Err(MixedModelError::AlreadyFitted);
        }
        self.validate_agq(n_agq)?;
        let joint_optimizer = self
            .lmm
            .optsum
            .caller_selected_optimizer()
            .unwrap_or_else(|| {
                if self.use_logit_score(n_agq) {
                    Optimizer::TrustBq
                } else {
                    default_joint_glmm_optimizer()
                }
            });
        validate_joint_glmm_optimizer(joint_optimizer)?;
        if self.lmm.optsum.caller_set_field("start_theta") {
            return self.fit_joint_glmm_from_start_theta(n_agq, joint_optimizer);
        }
        if joint_optimizer == Optimizer::TrustBq
            && self.use_logit_score(n_agq)
            && self.lmm.optsum.initializer_max_feval.is_none()
            && self.score_budget_sufficient(self.lmm.optsum.max_feval)
        {
            let theta = self.theta.clone();
            let mut seed = self.clone();
            match seed.update_pirls_at_theta(&theta, true) {
                Ok(true) => {
                    let beta = seed.beta.as_slice().to_vec();
                    *self = seed;
                    return self.fit_joint_glmm_from_supplied_start(
                        beta,
                        theta,
                        n_agq,
                        joint_optimizer,
                        JointSuppliedStart::DefaultTheta,
                    );
                }
                Err(error @ MixedModelError::Interrupted(_)) => return Err(error),
                _ => {} // Retain the profiled initializer when one PIRLS solve cannot seed the fit.
            }
        }
        let saved_optimizer_source = self.lmm.optsum.optimizer_source;
        let saved_caller_set_fields = self.lmm.optsum.caller_set_fields.clone();

        // Use the supported fast path as the deterministic start. This keeps
        // the joint optimizer focused on whether [β; θ] can improve the same
        // included-constants objective for the requested approximation.
        // Every conditional fit needs a fast-compatible prefit, including
        // later estimated-NB iterations that still record the auto-selected
        // joint backend from their previous iteration.
        let joint_max_feval = self.lmm.optsum.max_feval;
        let original_callback = self.lmm.progress_callback.clone();
        self.lmm.progress_callback = original_callback.as_ref().map(|callback| {
            callback.map_phase(
                FitProgressPhase::ProfiledGlmmOptimizer,
                FitProgressPhase::GlmmInitializer,
            )
        });
        if let Some(budget) = self.lmm.optsum.initializer_max_feval {
            self.lmm.optsum.max_feval = budget as i64;
        }
        self.lmm.optsum.initializer_feval = None;
        self.lmm.optsum.initializer_return_value = None;
        self.configure_profile_start_optimizer();
        let initialization = self.fit_with_options_impl(n_agq, verbose).map(|_| ());
        // Restore the joint budget and callback even if initialization is interrupted.
        self.lmm.optsum.max_feval = joint_max_feval;
        self.lmm.progress_callback = original_callback;
        initialization?;
        self.lmm.optsum.initializer_feval = Some(self.lmm.optsum.feval.max(0) as usize);
        self.lmm.optsum.initializer_return_value = Some(self.lmm.optsum.return_value.clone());
        let fallback_fast_pirls = self.clone();
        let start_beta = self.beta.as_slice().to_vec();
        let mut start_theta = self.theta.clone();
        let mut start_params = start_beta.clone();
        start_params.extend_from_slice(&start_theta);
        // Compare every joint candidate against the same converged
        // conditional objective, rather than the fast-PIRLS approximation.
        let mut profiled_start_objective =
            self.joint_glmm_deviance_at_params(&start_params, start_beta.len(), n_agq);
        self.take_pending_interrupt()?;
        if !profiled_start_objective.is_finite() {
            // The fast-PIRLS fit ends at (β, θ) with its conditional modes
            // already in hand; a cold (u = 0) conditional solve that stalls
            // there must not turn a valid start into a failed fit. Resume the
            // solve from the prefit's modes; it still has to certify the
            // conditional mode to yield a finite objective.
            profiled_start_objective = self.joint_glmm_deviance_at_params_from(
                &start_params,
                start_beta.len(),
                n_agq,
                JointModeStart::Supplied(&fallback_fast_pirls.u),
            );
            self.take_pending_interrupt()?;
        }
        if let Some((lifted_theta, lifted_objective)) = self.joint_boundary_lifted_start(
            &start_beta,
            &start_theta,
            n_agq,
            profiled_start_objective,
        )? {
            start_theta = lifted_theta;
            profiled_start_objective = lifted_objective;
        }
        let n_joint_params = start_beta.len() + start_theta.len();
        self.lmm.optsum.optimizer = joint_optimizer;
        self.lmm.optsum.backend = joint_optimizer.canonical_backend();
        self.lmm.optsum.optimizer_source = saved_optimizer_source;
        self.lmm.optsum.caller_set_fields = saved_caller_set_fields;
        let maxeval =
            joint_glmm_configured_maxeval_for(&self.lmm.optsum, n_joint_params, joint_optimizer);
        self.fit_joint_glmm_from_start(
            start_beta,
            start_theta,
            profiled_start_objective,
            n_agq,
            maxeval,
            Some(fallback_fast_pirls),
        )
    }

    /// Joint fit from a caller-supplied θ (`start_theta`), without the
    /// profiled fast-PIRLS initializer.
    ///
    /// The profiled initializer exists to find a θ start for the joint stage;
    /// a supplied θ already is one (typically a previous or external fit), so
    /// re-running the full profiled optimization would spend its whole budget
    /// re-deriving what the caller provided. Instead a single profiled PIRLS
    /// solve at the supplied θ (β and conditional modes varying, as in one
    /// initializer evaluation) supplies the matching fixed effects, and the
    /// joint optimizer starts from that `(β̂(θ), θ)`. Refits of a template
    /// fitted this way start the same way from the recorded initial θ.
    ///
    /// No fast-PIRLS profiled optimum is computed, so there is no labelled
    /// fast-PIRLS fallback: a joint stop that fails certification is returned
    /// as the joint candidate with its uncertified status.
    fn fit_joint_glmm_from_start_theta(
        &mut self,
        n_agq: usize,
        joint_optimizer: Optimizer,
    ) -> Result<&mut Self> {
        let start_theta = self.theta.clone();
        self.update_pirls_at_theta(&start_theta, true)?;
        let start_beta = self.beta.as_slice().to_vec();
        self.fit_joint_glmm_from_supplied_start(
            start_beta,
            start_theta,
            n_agq,
            joint_optimizer,
            JointSuppliedStart::StartTheta,
        )
    }

    /// Run the joint stage from a supplied `(β, θ)`, with the current
    /// conditional modes as the fallback start of the first conditional solve.
    ///
    /// Records the replaced initializer on the optimizer summary
    /// (`initializer_feval`, `initializer_return_value`) so the start's
    /// provenance stays visible. A [`JointSuppliedStart::StartTheta`] start on
    /// the covariance boundary is lifted as in the profiled-start route (see
    /// `joint_boundary_lifted_start`); a [`JointSuppliedStart::FittedOptimum`]
    /// start is used exactly as stored.
    pub(super) fn fit_joint_glmm_from_supplied_start(
        &mut self,
        start_beta: Vec<f64>,
        mut start_theta: Vec<f64>,
        n_agq: usize,
        joint_optimizer: Optimizer,
        kind: JointSuppliedStart,
    ) -> Result<&mut Self> {
        let (initializer_feval, initializer_label) = match kind {
            JointSuppliedStart::DefaultTheta => (1, "DEFAULT_THETA_PIRLS_BETA"),
            JointSuppliedStart::StartTheta => (1, "SKIPPED:START_THETA_PIRLS_BETA"),
            JointSuppliedStart::FittedOptimum => (0, "SKIPPED:FITTED_OPTIMUM"),
        };
        self.lmm.optsum.initializer_feval = Some(initializer_feval);
        self.lmm.optsum.initializer_return_value = Some(initializer_label.to_string());
        let n_beta = start_beta.len();
        let warm_modes = self.u.clone();
        let mut start_params = start_beta.clone();
        start_params.extend_from_slice(&start_theta);
        let mut start_objective = self.joint_glmm_deviance_at_params(&start_params, n_beta, n_agq);
        self.take_pending_interrupt()?;
        if !start_objective.is_finite() {
            start_objective = self.joint_glmm_deviance_at_params_from(
                &start_params,
                n_beta,
                n_agq,
                JointModeStart::Supplied(&warm_modes),
            );
            self.take_pending_interrupt()?;
        }
        if kind != JointSuppliedStart::FittedOptimum {
            if let Some((lifted_theta, lifted_objective)) =
                self.joint_boundary_lifted_start(&start_beta, &start_theta, n_agq, start_objective)?
            {
                start_theta = lifted_theta;
                start_objective = lifted_objective;
            }
        }
        self.lmm.optsum.optimizer = joint_optimizer;
        self.lmm.optsum.backend = joint_optimizer.canonical_backend();
        let maxeval = joint_glmm_configured_maxeval_for(
            &self.lmm.optsum,
            n_beta + start_theta.len(),
            joint_optimizer,
        );
        self.fit_joint_glmm_from_start_with_scale(
            start_beta,
            start_theta,
            start_objective,
            n_agq,
            maxeval,
            None,
            match kind {
                JointSuppliedStart::DefaultTheta | JointSuppliedStart::StartTheta => {
                    JointStartScale::Global
                }
                JointSuppliedStart::FittedOptimum => JointStartScale::Local,
            },
        )
    }

    /// A start off the covariance boundary for the joint fit, when the
    /// fast-PIRLS start has a variance-component θ on (or within 1e-3 of) its
    /// lower bound and
    /// moving it off the bound already lowers the joint objective.
    ///
    /// The Laplace/AGQ objective depends on a diagonal θ only through θ², so
    /// a boundary θ = 0 is always a stationary point (zero gradient, possibly
    /// negative curvature). The joint optimizers are gradient-model driven
    /// and cannot leave such a saddle: a Gaussian inverse-link GLMM whose
    /// fast-PIRLS start collapsed to θ = 0 stayed there (reported as
    /// converged) while lme4::glmer, which starts from θ = 1, reached the
    /// interior optimum. Every boundary entry is therefore probed at
    /// `lower + 1` (lme4's default start for a diagonal θ) with β held at the
    /// fast-PIRLS values; the probe is adopted only if it is strictly better
    /// than the boundary start, so a genuine boundary optimum (where the
    /// probe is worse) keeps the original start bit for bit. The probe is
    /// evaluated on a copy, leaving the model state untouched.
    fn joint_boundary_lifted_start(
        &self,
        start_beta: &[f64],
        start_theta: &[f64],
        n_agq: usize,
        start_objective: f64,
    ) -> Result<Option<(Vec<f64>, f64)>> {
        const BOUNDARY_LIFT: f64 = 1.0;
        // θ is on the relative (dimensionless) scale and the gradient
        // vanishes like θ near the bound, so a start within this distance
        // of it is as stuck as one exactly on it.
        const BOUNDARY_TOL: f64 = 1e-3;
        let lower = self.lmm.lower_bounds();
        let on_boundary = |index: usize| {
            lower.get(index).is_some_and(|bound| {
                bound.is_finite() && start_theta[index] <= *bound + BOUNDARY_TOL
            })
        };
        if !(0..start_theta.len()).any(on_boundary) || !start_objective.is_finite() {
            return Ok(None);
        }
        let lifted_theta: Vec<f64> = (0..start_theta.len())
            .map(|index| {
                if on_boundary(index) {
                    lower[index] + BOUNDARY_LIFT
                } else {
                    start_theta[index]
                }
            })
            .collect();
        let mut params = start_beta.to_vec();
        params.extend_from_slice(&lifted_theta);
        let mut probe = self.clone();
        let lifted_objective =
            probe.joint_glmm_deviance_at_params(&params, start_beta.len(), n_agq);
        probe.take_pending_interrupt()?;
        let (ftol_abs, ftol_rel) = self.joint_ftol();
        let tolerance = ftol_abs + ftol_rel * start_objective.abs().max(1.0);
        Ok(
            (lifted_objective.is_finite() && lifted_objective < start_objective - tolerance)
                .then_some((lifted_theta, lifted_objective)),
        )
    }

    pub(super) fn fit_joint_glmm_from_start(
        &mut self,
        start_beta: Vec<f64>,
        start_theta: Vec<f64>,
        profiled_start_objective: f64,
        n_agq: usize,
        maxeval: u32,
        fallback_fast_pirls: Option<Self>,
    ) -> Result<&mut Self> {
        self.fit_joint_glmm_from_start_with_scale(
            start_beta,
            start_theta,
            profiled_start_objective,
            n_agq,
            maxeval,
            fallback_fast_pirls,
            JointStartScale::Global,
        )
    }

    /// [`fit_joint_glmm_from_start`](Self::fit_joint_glmm_from_start) with
    /// the first pass's initial steps (NLopt BOBYQA) or radius (TrustBQ)
    /// chosen by `scale`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_joint_glmm_from_start_with_scale(
        &mut self,
        start_beta: Vec<f64>,
        start_theta: Vec<f64>,
        profiled_start_objective: f64,
        n_agq: usize,
        maxeval: u32,
        fallback_fast_pirls: Option<Self>,
        scale: JointStartScale,
    ) -> Result<&mut Self> {
        if !profiled_start_objective.is_finite() {
            return Err(MixedModelError::Optimization(
                "joint GLMM starting conditional-mode solve did not converge".to_string(),
            ));
        }
        if !self.report_glmm_evaluation(FitProgressPhase::JointGlmmOptimizer, 0, maxeval as usize) {
            self.take_pending_interrupt()?;
        }
        let optimizer = self
            .lmm
            .optsum
            .caller_selected_optimizer()
            .unwrap_or_else(|| match self.lmm.optsum.optimizer {
                Optimizer::TrustBq | Optimizer::NloptBobyqa => self.lmm.optsum.optimizer,
                _ => default_joint_glmm_optimizer(),
            });
        self.lmm.optsum.optimizer = optimizer;
        self.lmm.optsum.backend = optimizer.canonical_backend();
        let fitted = match optimizer {
            Optimizer::TrustBq => self.fit_joint_glmm_from_start_trust_bq(
                start_beta,
                start_theta,
                profiled_start_objective,
                n_agq,
                maxeval,
                fallback_fast_pirls,
                scale,
            ),
            Optimizer::NloptBobyqa => {
                #[cfg(feature = "nlopt")]
                {
                    self.fit_joint_glmm_from_start_nlopt_bobyqa(
                        start_beta,
                        start_theta,
                        profiled_start_objective,
                        n_agq,
                        maxeval,
                        fallback_fast_pirls,
                        scale,
                    )
                }
                #[cfg(not(feature = "nlopt"))]
                {
                    let _ = (
                        start_beta,
                        start_theta,
                        profiled_start_objective,
                        n_agq,
                        maxeval,
                        fallback_fast_pirls,
                        scale,
                    );
                    Err(MixedModelError::Unsupported(
                        "joint GLMM NloptBobyqa requires the `nlopt` feature; rebuild with `--features nlopt` or pick TrustBq"
                            .to_string(),
                    ))
                }
            }
            optimizer => Err(MixedModelError::Unsupported(format!(
                "Optimizer::{optimizer:?} is not wired for joint GLMM fits; pick TrustBq or NloptBobyqa where available"
            ))),
        };
        // Evaluations after the optimizer (polish, certification probes) hold
        // a host interrupt on the model rather than failing; return it.
        let me = fitted?;
        me.take_pending_interrupt()?;
        me.seal_fitted_state();
        Ok(me)
    }

    #[cfg(feature = "nlopt")]
    #[allow(clippy::too_many_arguments)]
    fn fit_joint_glmm_from_start_nlopt_bobyqa(
        &mut self,
        start_beta: Vec<f64>,
        start_theta: Vec<f64>,
        profiled_start_objective: f64,
        n_agq: usize,
        maxeval: u32,
        fallback_fast_pirls: Option<Self>,
        scale: JointStartScale,
    ) -> Result<&mut Self> {
        use nlopt::{Algorithm as NloptAlgorithm, Nlopt, Target as NloptTarget};

        let n_beta = self.beta.len();
        let n_theta = self.theta.len();
        let n_params = n_beta + n_theta;
        let mut initial = start_beta;
        initial.extend(start_theta);
        debug_assert_eq!(initial.len(), n_params);

        let mut lower_bounds = vec![f64::NEG_INFINITY; n_beta];
        lower_bounds.extend(self.lmm.lower_bounds());
        self.pending_progress_error = None;
        self.lmm.optsum.optimizer = Optimizer::NloptBobyqa;
        self.lmm.optsum.backend = Optimizer::NloptBobyqa.canonical_backend();
        self.lmm.optsum.finitial = profiled_start_objective;
        // Stopping tolerances follow MixedModels.jl's `OptSummary` defaults
        // for the fast = false joint fit (ftol_rel 1e-12, ftol_abs 1e-8; no
        // xtol_abs, which Julia only applies when its length matches θ).
        let (ftol_abs, ftol_rel) = self.joint_ftol();
        let xtol_rel = self
            .lmm
            .optsum
            .caller_set_field("xtol_rel")
            .then_some(self.lmm.optsum.xtol_rel);
        // NLopt's BOBYQA rescales the parameters so the initial steps are
        // equal, so the β steps set the conditioning of the β block. One
        // profiled (fast-PIRLS) standard error per coefficient makes that
        // block roughly a correlation matrix; a flat 0.1 step leaves it as
        // ill-conditioned as the covariates' scales (contraception's `age`
        // coefficient has ~1/19 the SE of the intercept).
        let mut initial_step = self.joint_beta_initial_steps();
        if self.lmm.optsum.caller_set_field("initial_step") {
            initial_step.extend(self.lmm.optsum.initial_step.clone());
        } else {
            initial_step.extend(vec![JOINT_THETA_STEP; n_theta]);
        }

        let feval_count = std::cell::Cell::new(0i64);
        let fit_log: Rc<RefCell<Vec<FitLogEntry>>> = Rc::new(RefCell::new(Vec::new()));
        let model = std::cell::RefCell::new(self);
        let previous_solved = Cell::new(false);
        let obj_fn = |params: &[f64], _grad: Option<&mut [f64]>, _data: &mut ()| -> f64 {
            feval_count.set(feval_count.get() + 1);
            let mut model = model.borrow_mut();
            if !model.report_glmm_evaluation(
                FitProgressPhase::JointGlmmOptimizer,
                feval_count.get() as usize,
                maxeval as usize,
            ) {
                return f64::INFINITY;
            }
            let objective = model.joint_optimizer_probe(params, n_beta, n_agq, &previous_solved);
            fit_log.borrow_mut().push(FitLogEntry {
                theta: params.to_vec(),
                objective,
            });
            objective
        };
        let run_bobyqa = |params: &mut Vec<f64>, steps: &[f64], budget: u32| {
            let mut optimizer = Nlopt::new(
                NloptAlgorithm::Bobyqa,
                n_params,
                &obj_fn,
                NloptTarget::Minimize,
                (),
            );
            optimizer.set_lower_bounds(&lower_bounds).ok();
            optimizer.set_ftol_rel(ftol_rel).ok();
            optimizer.set_ftol_abs(ftol_abs).ok();
            if let Some(xtol_rel) = xtol_rel {
                optimizer.set_xtol_rel(xtol_rel).ok();
            }
            optimizer.set_maxeval(budget.max(1)).ok();
            optimizer.set_initial_step(steps).ok();
            optimizer.optimize(params)
        };

        // A host interrupt raised inside an evaluation's PIRLS is held on the
        // model (see `joint_glmm_deviance_at_params`); NLopt cannot be
        // stopped from the objective, so it is returned after each run.
        let take_interrupt = || model.borrow_mut().pending_progress_error.take();
        let mut params = initial;
        let first_steps = match scale {
            JointStartScale::Global => initial_step.clone(),
            JointStartScale::Local => joint_restart_steps(&initial_step, &params, &lower_bounds),
        };
        let mut nlopt_result = run_bobyqa(&mut params, &first_steps, maxeval);
        if let Some(message) = take_interrupt() {
            return Err(MixedModelError::Interrupted(message));
        }
        // NLopt's BOBYQA declares FTOL_REACHED on the first accepted step
        // whose improvement is below the tolerance, whatever the trust-region
        // radius; it is not a contraction test (the analogue of TrustBQ's
        // `ftol_requires_local_radius`). A step that happens to gain little
        // on a still-large radius therefore stops the fit well short of the
        // optimum, and which step does so is decided by last-bit rounding
        // (contraception stopped 9.2e-5 above the optimum on Linux, 1e-6 on
        // macOS). Confirm every FTOL stop by restarting from the incumbent
        // with a fresh, 10x smaller interpolation set: the stop stands only
        // once a restart gains no more than the tolerance.
        //
        // A restart needs 2n + 1 evaluations just to build its interpolation
        // model, and a confirming restart then takes a few trust-region steps
        // at the reduced radius; one launched with less than twice the model
        // size cannot finish either, so it is not started and the stop is
        // recorded as unconfirmed.
        let min_restart_budget = 2 * (2 * n_params as u32 + 1);
        let mut confirmation = JointFtolConfirmation::NotNeeded;
        let mut restarts = 0usize;
        while matches!(nlopt_result, Ok((nlopt::SuccessState::FtolReached, _))) {
            let incumbent = match &nlopt_result {
                Ok((_, fmin)) | Err((_, fmin)) => *fmin,
            };
            if restarts == JOINT_MAX_CONFIRMATION_RESTARTS {
                confirmation = JointFtolConfirmation::Unconfirmed {
                    reason: "restart_cap_reached",
                    restarts,
                    last_gain: None,
                };
                break;
            }
            let used = u32::try_from(feval_count.get()).unwrap_or(u32::MAX);
            let remaining = maxeval.saturating_sub(used);
            if remaining < min_restart_budget {
                confirmation = JointFtolConfirmation::Unconfirmed {
                    reason: "insufficient_evaluation_budget",
                    restarts,
                    last_gain: None,
                };
                break;
            }
            let steps = joint_restart_steps(&initial_step, &params, &lower_bounds);
            let mut candidate = params.clone();
            let result = run_bobyqa(&mut candidate, &steps, remaining);
            if let Some(message) = take_interrupt() {
                return Err(MixedModelError::Interrupted(message));
            }
            restarts += 1;
            let (restart_ok, best) = match &result {
                Ok((_, fmin)) => (true, *fmin),
                Err((_, fmin)) => (false, *fmin),
            };
            // The restart starts at the incumbent (its steps keep NLopt from
            // shifting it off a bound), so a best value above the incumbent
            // means the incumbent was not reproduced.
            if !best.is_finite()
                || best > incumbent
                || !candidate.iter().all(|value| value.is_finite())
            {
                confirmation = JointFtolConfirmation::Unconfirmed {
                    reason: "restart_did_not_reproduce_incumbent",
                    restarts,
                    last_gain: None,
                };
                break;
            }
            let gain = incumbent - best;
            params = candidate;
            if gain <= ftol_abs.max(ftol_rel * incumbent.abs()) {
                // Confirmed: the stop stands with its FTOL label whatever
                // code the confirming restart itself returned (a budget or
                // roundoff stop after gaining nothing does not unconfirm it).
                nlopt_result = Ok((nlopt::SuccessState::FtolReached, best));
                confirmation = JointFtolConfirmation::Confirmed;
                break;
            }
            if !restart_ok {
                // Keep the better point, but a restart that failed after a
                // material gain confirms nothing; the label stays the first
                // pass's FTOL stop and the gap is recorded.
                nlopt_result = Ok((nlopt::SuccessState::FtolReached, best));
                confirmation = JointFtolConfirmation::Unconfirmed {
                    reason: "restart_failed_after_material_gain",
                    restarts,
                    last_gain: Some(gain),
                };
                break;
            }
            // A material gain: the restart's own stop is the new incumbent
            // status (FTOL loops to be confirmed again; XTOL/SUCCESS are
            // BOBYQA's native radius convergence; MAXEVAL is an honest
            // budget stop).
            nlopt_result = result;
            if !matches!(nlopt_result, Ok((nlopt::SuccessState::FtolReached, _))) {
                confirmation = JointFtolConfirmation::NotNeeded;
            }
        }

        // An FTOL stop is a statement about one step's improvement, not
        // about stationarity, and the certificate judges the stop by the
        // latter. While the certificate's own stationarity rule rejects the
        // incumbent and budget remains, continue: a Newton step from the
        // check's gradient/curvature readings, then a fresh BOBYQA model from
        // the (possibly improved) incumbent. One check per stop, not per
        // iteration, keeps the cost at about 2n + 1 evaluations per round.
        let mut continuation = JointStationarityContinuation {
            outcome: "not_run",
            ..JointStationarityContinuation::default()
        };
        let mut last_check: Option<JointStationarityCheck> = None;
        let continuable = matches!(nlopt_result, Ok((nlopt::SuccessState::FtolReached, _)))
            && !matches!(
                confirmation,
                JointFtolConfirmation::Unconfirmed {
                    reason: "restart_did_not_reproduce_incumbent",
                    ..
                }
            );
        if continuable {
            let check_cost = joint_gradient_max_probes(n_params);
            let start_objective = match &nlopt_result {
                Ok((_, fmin)) | Err((_, fmin)) => *fmin,
            };
            let mut incumbent = start_objective;
            let spent = || usize::try_from(feval_count.get()).unwrap_or(usize::MAX);
            loop {
                let remaining = (maxeval as usize).saturating_sub(spent());
                if remaining < check_cost {
                    continuation.outcome = "insufficient_evaluation_budget";
                    break;
                }
                let check = model.borrow_mut().joint_stationarity_check(
                    &params,
                    n_beta,
                    n_agq,
                    &lower_bounds,
                    2.0e-2,
                );
                if let Some(message) = take_interrupt() {
                    return Err(MixedModelError::Interrupted(message));
                }
                feval_count.set(feval_count.get() + check.evaluations as i64);
                continuation.evaluations += check.evaluations;
                if !check.fails {
                    continuation.outcome = "stationary";
                    last_check = Some(check);
                    break;
                }
                if continuation.rounds == JOINT_MAX_STATIONARITY_CONTINUATIONS {
                    continuation.outcome = "round_cap_reached";
                    break;
                }
                continuation.rounds += 1;
                let tolerance = ftol_abs.max(ftol_rel * incumbent.abs());
                let mut improved = false;
                if let Some(step) = check.newton_step(&lower_bounds, n_beta) {
                    for trial in joint_newton_trials(&params, &step, &lower_bounds) {
                        if spent() >= maxeval as usize {
                            break;
                        }
                        let before = spent();
                        let objective = obj_fn(&trial, None, &mut ());
                        continuation.evaluations += spent() - before;
                        if let Some(message) = take_interrupt() {
                            return Err(MixedModelError::Interrupted(message));
                        }
                        if objective.is_finite() && objective < incumbent - tolerance {
                            params = trial;
                            incumbent = objective;
                            improved = true;
                            break;
                        }
                    }
                }
                let remaining = (maxeval as usize).saturating_sub(spent());
                if remaining < min_restart_budget as usize {
                    continuation.outcome = "insufficient_evaluation_budget";
                    break;
                }
                let steps = joint_restart_steps(&initial_step, &params, &lower_bounds);
                let mut candidate = params.clone();
                let before = spent();
                let result = run_bobyqa(&mut candidate, &steps, remaining as u32);
                continuation.evaluations += spent() - before;
                if let Some(message) = take_interrupt() {
                    return Err(MixedModelError::Interrupted(message));
                }
                let best = match &result {
                    Ok((_, fmin)) | Err((_, fmin)) => *fmin,
                };
                if best.is_finite()
                    && best < incumbent
                    && candidate.iter().all(|value| value.is_finite())
                {
                    improved |= best < incumbent - tolerance;
                    params = candidate;
                    incumbent = best;
                }
                if !improved {
                    continuation.outcome = "no_progress";
                    break;
                }
            }
            continuation.gain = start_objective - incumbent;
            // The stop stays an FTOL stop: the continuation extends it toward
            // the certificate's stationarity rule, and whether it got there
            // is recorded on the certificate (and decided by it), not by
            // relabelling the stop as a budget stop.
            nlopt_result = Ok((nlopt::SuccessState::FtolReached, incumbent));
        }

        let me = model.into_inner();
        let final_objective = me.joint_glmm_deviance_at_params(&params, n_beta, n_agq);
        me.refresh_dispersion();
        let status_prefix = joint_glmm_status_prefix(n_agq);
        let status_label = match &nlopt_result {
            Ok((status, _fmin)) => {
                format!(
                    "{status_prefix}:{}",
                    experimental_nlopt_status_label(&format!("{status:?}"))
                )
            }
            Err((status, _fmin)) => {
                format!(
                    "{status_prefix}_FAILED:{}",
                    experimental_nlopt_status_label(&format!("{status:?}"))
                )
            }
        };
        me.lmm.optsum.return_value = status_label;
        me.lmm.optsum.n_agq = n_agq;
        me.lmm.optsum.feval = feval_count.get();
        me.lmm.optsum.max_feval = maxeval as i64;
        me.lmm.optsum.fit_log = rc_refcell_into_inner_or_clone(fit_log);
        me.lmm.optsum.fmin = final_objective;
        me.lmm.optsum.final_params = params;
        let mut lower_bounds = vec![f64::NEG_INFINITY; n_beta];
        lower_bounds.extend(me.lmm.lower_bounds());
        let mut certificate = OptimizerCertificate::from_opt_summary_with_context(
            &me.lmm.optsum,
            &me.lmm.optsum.final_params,
            &lower_bounds,
            Some(me.lmm.dims.n),
        );
        // The continuation's last check, when made at the final point, is
        // exactly this probe (the state is at `final_params` either way).
        let reused_gradient = last_check
            .as_ref()
            .and_then(|check| check.reusable_at(&me.lmm.optsum.final_params));
        let mut certification_gradient = match reused_gradient {
            Some(gradient) => gradient,
            None => me.joint_laplace_certification_gradient(
                &me.lmm.optsum.final_params.clone(),
                n_beta,
                n_agq,
                &lower_bounds,
                2.0e-2,
            ),
        };
        certificate.apply_derivative_evidence(
            OptimizerDerivativeEvidence {
                method: EvidenceMethod::FiniteDifference,
                hessian_method: EvidenceMethod::FiniteDifference,
                gradient: certification_gradient.gradient.clone(),
                hessian: None,
            },
            2.0e-2,
            1.0e-6,
        );
        let beta_hessian = me.joint_working_beta_hessian();
        me.confirm_decrement_curvature(
            &mut certification_gradient,
            &me.lmm.optsum.final_params.clone(),
            n_beta,
            n_agq,
            &lower_bounds,
            beta_hessian.as_ref(),
        );
        annotate_glmm_covariance_status(
            &mut certificate,
            &me.lmm.optsum.final_params,
            n_beta,
            &lower_bounds,
            &certification_gradient,
            2.0e-2,
            beta_hessian.as_ref(),
        );
        mark_joint_optimizer_hessian_not_assessed(&mut certificate);
        record_joint_ftol_confirmation(&mut certificate, &confirmation, "NLopt BOBYQA");
        record_joint_stationarity_continuation(&mut certificate, &continuation, "NLopt BOBYQA");
        me.take_pending_interrupt()?;
        if joint_certificate_requires_fallback(&certificate)
            && joint_candidate_materially_improves_profiled_start(&me.lmm.optsum)
        {
            record_uncertified_joint_candidate_diagnostic(&mut certificate, &me.lmm.optsum);
            me.lmm.compiler_artifact.optimizer_certificate = Some(certificate);
            me.record_glmm_fit_metadata();
            me.refresh_binomial_separation_diagnostics();
            me.refresh_near_unit_random_effect_correlation_diagnostics();
            return Ok(me);
        }
        if let Some(fallback) =
            uncertified_joint_fallback(&certificate, &me.lmm.optsum, fallback_fast_pirls)
        {
            *me = fallback;
            me.refresh_binomial_separation_diagnostics();
            me.refresh_near_unit_random_effect_correlation_diagnostics();
            return Ok(me);
        }
        me.lmm.compiler_artifact.optimizer_certificate = Some(certificate);
        me.record_glmm_fit_metadata();
        me.refresh_binomial_separation_diagnostics();
        me.refresh_near_unit_random_effect_correlation_diagnostics();
        Ok(me)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_joint_glmm_from_start_trust_bq(
        &mut self,
        start_beta: Vec<f64>,
        start_theta: Vec<f64>,
        profiled_start_objective: f64,
        n_agq: usize,
        maxeval: u32,
        fallback_fast_pirls: Option<Self>,
        scale: JointStartScale,
    ) -> Result<&mut Self> {
        let mut fallback_fast_pirls = fallback_fast_pirls;
        let n_beta = self.beta.len();
        let n_theta = self.theta.len();
        let n_params = n_beta + n_theta;
        let mut initial = start_beta;
        initial.extend(start_theta);
        debug_assert_eq!(initial.len(), n_params);

        let mut lower_bounds = vec![f64::NEG_INFINITY; n_beta];
        lower_bounds.extend(self.lmm.lower_bounds());
        let upper_bounds = vec![f64::INFINITY; n_params];
        self.pending_progress_error = None;
        self.lmm.optsum.optimizer = Optimizer::TrustBq;
        self.lmm.optsum.backend = Optimizer::TrustBq.canonical_backend();
        self.lmm.optsum.finitial = profiled_start_objective;
        self.lmm.optsum.max_feval = maxeval as i64;
        // MixedModels.jl's joint-fit tolerances. The former floors (ftol_abs
        // 1e-7, ftol_rel 1e-10: 3.4e-7 per accepted step at contraception's
        // deviance) let the local-radius FTOL stop land several 1e-7 high.
        let (ftol_abs, ftol_rel) = self.joint_ftol();
        // Up to twelve parameters the derivative-free model carries every
        // cross term (at most 66 extra samples, a 90-sample model against
        // a default budget of at least 1460), the stall stop uses the FTOL band with stable
        // parameters, and the stop is polished. These once applied only to
        // five to eight parameters; with a diagonal model and a 1e-6
        // statistical stall band the three-parameter rare-event Bernoulli
        // AGQ5 fit stopped 5.4e-7, and the nine-parameter contraception
        // random-slope fit 1.9e-6, above the optimum.
        let compact_joint_space = n_params <= 12;

        // TrustBQ's trust region is a Euclidean ball and its interpolation
        // stencil samples every axis at the radius, so it works in
        // transformed coordinates `x = x0 + T z` (see
        // `joint_trust_bq_transform`): a unit radius is one profiled standard
        // error along every fixed-effect direction, the scaling NLopt's
        // BOBYQA gets from its initial steps, plus decorrelation. In raw
        // coordinates a radius that is local for the intercept
        // (contraception SE 0.149) is 2.6 standard errors of `age` (SE
        // 0.0079); the axis stencil's truncation error there hid an `age`
        // gradient of 2.6 and the local-radius FTOL stop fired 1.05e-4 above
        // the optimum. The reported final trust radius is in `z` units.
        let transform = self.joint_trust_bq_transform(n_theta);
        let to_x = |z: &[f64]| {
            let offset = &transform * DVector::from_column_slice(z);
            initial
                .iter()
                .zip(offset.iter())
                .map(|(start, delta)| start + delta)
                .collect::<Vec<_>>()
        };
        let initial_z = vec![0.0; n_params];
        // The transform is block diagonal with a diagonal θ block, so each
        // bounded coordinate keeps a per-coordinate bound.
        let lower_bounds_z = (0..n_params)
            .map(|index| (lower_bounds[index] - initial[index]) / transform[(index, index)])
            .collect::<Vec<_>>();

        let invalid_objective = profiled_start_objective.abs().max(1.0)
            + 1.0e6 * (1.0 + profiled_start_objective.abs());
        let best_params = RefCell::new(initial.clone());
        let best_fmin = Cell::new(profiled_start_objective);
        let fit_log: Rc<RefCell<Vec<FitLogEntry>>> = Rc::new(RefCell::new(Vec::new()));

        let progress_callback = self.lmm.progress_callback.clone();
        let try_score =
            self.use_logit_score(n_agq) && self.score_budget_sufficient(i64::from(maxeval));
        let model = std::cell::RefCell::new(self);
        // Objective evaluations across all passes, including a restart that
        // fails part-way (its own count is lost with its error).
        let evaluations = Cell::new(0usize);
        let check_evaluations = Cell::new(0usize);
        let spent = || evaluations.get() + check_evaluations.get();
        let previous_solved = Cell::new(false);
        let mut objective_fn = |z: &[f64]| -> Result<f64> {
            evaluations.set(evaluations.get() + 1);
            if let Some(callback) = &progress_callback {
                callback.report_evaluation(
                    FitProgressPhase::JointGlmmOptimizer,
                    spent(),
                    Some(maxeval as usize),
                )?;
            }
            let params = to_x(z);
            let params = params.as_slice();
            let raw_objective =
                model
                    .borrow_mut()
                    .joint_optimizer_probe(params, n_beta, n_agq, &previous_solved);
            if let Some(message) = model.borrow_mut().pending_progress_error.take() {
                return Err(MixedModelError::Interrupted(message));
            }
            let objective = if raw_objective.is_finite() {
                raw_objective
            } else {
                invalid_objective
            };
            fit_log.borrow_mut().push(FitLogEntry {
                theta: params.to_vec(),
                objective,
            });
            if raw_objective.is_finite() && objective < best_fmin.get() {
                best_fmin.set(objective);
                *best_params.borrow_mut() = params.to_vec();
            }
            Ok(objective)
        };
        let pass_options =
            |initial_radius: f64, final_radius: f64, max_evaluations: usize| TrustBqOptions {
                initial_radius,
                final_radius,
                max_evaluations: max_evaluations.max(1),
                ftol_abs,
                ftol_rel,
                ftol_requires_local_radius: true,
                max_cross_terms: if compact_joint_space { usize::MAX } else { 0 },
                stall_iterations: if compact_joint_space { 4 } else { 3 },
                stall_ftol_abs: if compact_joint_space { -1.0 } else { 1.0e-6 },
                stall_ftol_rel: if compact_joint_space { -1.0 } else { 1.0e-8 },
                stall_requires_stable_x: compact_joint_space,
                reuse_samples: true,
                ..TrustBqOptions::default()
            };

        let radius = match scale {
            JointStartScale::Global => JOINT_TRUST_BQ_INITIAL_RADIUS,
            JointStartScale::Local => JOINT_RESTART_STEP_FACTOR * JOINT_TRUST_BQ_INITIAL_RADIUS,
        };
        let mut used_score = false;
        let mut start = initial_z;
        let scored = if try_score {
            // A bounded diagonal sharing its column with a free loading is
            // not even about zero. Only protect and snap the even coordinates.
            let mut fraction_to_boundary = vec![false; n_beta];
            fraction_to_boundary.extend(model.borrow().lmm.even_variance_coordinates());
            // PIRLS already factored the working fixed-effect information.
            // In z coordinates the deviance curvature is Tᵀ H T. Only use
            // this approximation to start the search, never for inference.
            let initial_hessian_block = model.borrow().joint_working_beta_hessian().and_then(|h| {
                let t = transform.view((0, 0), (n_beta, n_beta));
                let block = t.tr_mul(&(h * t));
                matrix_is_finite_local(&block).then_some(block)
            });
            let options = TrustBqOptions {
                gradient_tolerance_rel: 1e-9,
                initial_hessian_block,
                fraction_to_boundary,
                stationarity_objective_tolerance: Some((ftol_abs, ftol_rel)),
                reseed_at_radius_stop: true,
                ..pass_options(radius, JOINT_TRUST_BQ_FINAL_RADIUS, maxeval as usize)
            };
            let result = crate::optimizer::trust_bq::minimize_with_gradient_and_progress(
                &start,
                &lower_bounds_z,
                &upper_bounds,
                options,
                |z| {
                    let value = objective_fn(z)?;
                    if !previous_solved.get() {
                        return Err(MixedModelError::Optimization(
                            "joint logit score needs a converged conditional mode".into(),
                        ));
                    }
                    let score = model.borrow().joint_logit_laplace_gradient()?;
                    let transformed = transform.tr_mul(&DVector::from_vec(score));
                    Ok((value, transformed.as_slice().to_vec()))
                },
                |_| Ok(false),
            );
            match result {
                Ok(result) => {
                    used_score = true;
                    Some(result)
                }
                Err(error @ MixedModelError::Interrupted(_)) => return Err(error),
                Err(_) => {
                    // A clipped mean or unavailable factor makes the exact score unusable.
                    // Resume derivative-free optimization at the best finite objective.
                    let offset = DVector::from_vec(best_params.borrow().clone())
                        - DVector::from_column_slice(&initial);
                    if let Some(z) = transform.clone().lu().solve(&offset) {
                        start = z.as_slice().to_vec();
                    }
                    None
                }
            }
        } else {
            None
        };
        let result = if let Some(result) = scored {
            result
        } else if evaluations.get() >= maxeval as usize {
            TrustBqResult {
                x: start,
                fmin: best_fmin.get(),
                fevals: evaluations.get(),
                iterations: 0,
                final_radius: radius,
                stop_reason: TrustBqStopReason::MaxEvaluations,
                last_model_sample_count: 0,
            }
        } else {
            minimize_trust_bq(
                &start,
                &lower_bounds_z,
                &upper_bounds,
                pass_options(
                    radius,
                    JOINT_TRUST_BQ_FINAL_RADIUS,
                    maxeval as usize - evaluations.get(),
                ),
                &mut objective_fn,
            )?
        };
        // An objective-tolerance or stagnation stop rests on one small
        // accepted step (or a few stalled iterations) of one interpolation
        // model, which a poorly resolved direction can fake even at a
        // contracted radius. As for NLopt BOBYQA, confirm it by restarting
        // from the incumbent with a fresh model at a tenth of the initial
        // radius (see `confirm_joint_trust_bq_stop`).
        let model_size = 2 * n_params
            + if compact_joint_space {
                n_params * n_params.saturating_sub(1) / 2
            } else {
                0
            };
        let plan =
            JointRestartPlan::for_model_size(model_size, maxeval as usize, ftol_abs, ftol_rel);
        let restart_radius = JOINT_RESTART_STEP_FACTOR * JOINT_TRUST_BQ_INITIAL_RADIUS;
        let (result, fevals, confirmation) = if used_score {
            (result, evaluations.get(), JointFtolConfirmation::NotNeeded)
        } else {
            confirm_joint_trust_bq_stop(result, evaluations.get(), &plan, |start, budget, _| {
                let restart = minimize_trust_bq(
                    start,
                    &lower_bounds_z,
                    &upper_bounds,
                    pass_options(restart_radius, JOINT_TRUST_BQ_FINAL_RADIUS, budget),
                    &mut objective_fn,
                );
                (restart, evaluations.get())
            })?
        };

        // As for NLopt BOBYQA: continue an FTOL/stagnation stop that the
        // certificate's stationarity rule rejects, with a Newton step from
        // the check's readings and a fresh TrustBQ model at the restart
        // radius, while budget remains. Compact spaces (at most twelve
        // parameters) are always finished by the full finite-difference
        // Newton polish below, which is cheaper there (about 2n² evaluations
        // per step) and handles correlated covariance parameters the
        // diagonal step cannot, so they are not continued here.
        let mut result = result;
        let mut continuation = JointStationarityContinuation {
            outcome: "not_run",
            ..JointStationarityContinuation::default()
        };
        let mut last_check: Option<JointStationarityCheck> = None;
        let continuable = !used_score
            && !compact_joint_space
            && matches!(
                result.stop_reason,
                TrustBqStopReason::ObjectiveTolerance | TrustBqStopReason::ObjectiveStagnation
            )
            && !matches!(
                confirmation,
                JointFtolConfirmation::Unconfirmed {
                    reason: "restart_failed",
                    ..
                }
            );
        if continuable {
            let check_cost = joint_gradient_max_probes(n_params);
            let transform_lu = transform.clone().lu();
            let to_z = |x: &[f64]| -> Option<Vec<f64>> {
                let offset = DVector::from_iterator(
                    n_params,
                    x.iter().zip(&initial).map(|(value, start)| value - start),
                );
                transform_lu
                    .solve(&offset)
                    .filter(|z| z.iter().all(|value| value.is_finite()))
                    .map(|z| z.as_slice().to_vec())
            };
            let stop_reason = result.stop_reason;
            let start_objective = best_fmin.get().min(result.fmin);
            loop {
                let incumbent = best_fmin.get().min(result.fmin);
                let params = if best_fmin.get() <= result.fmin {
                    best_params.borrow().clone()
                } else {
                    to_x(&result.x)
                };
                let remaining = (maxeval as usize).saturating_sub(spent());
                if remaining < check_cost {
                    continuation.outcome = "insufficient_evaluation_budget";
                    break;
                }
                let check = model.borrow_mut().joint_stationarity_check(
                    &params,
                    n_beta,
                    n_agq,
                    &lower_bounds,
                    2.0e-2,
                );
                if let Some(message) = model.borrow_mut().pending_progress_error.take() {
                    return Err(MixedModelError::Interrupted(message));
                }
                check_evaluations.set(check_evaluations.get() + check.evaluations);
                continuation.evaluations += check.evaluations;
                if !check.fails {
                    continuation.outcome = "stationary";
                    last_check = Some(check);
                    break;
                }
                if continuation.rounds == JOINT_MAX_STATIONARITY_CONTINUATIONS {
                    continuation.outcome = "round_cap_reached";
                    break;
                }
                continuation.rounds += 1;
                let tolerance = ftol_abs.max(ftol_rel * incumbent.abs());
                let mut improved = false;
                if let Some(step) = check.newton_step(&lower_bounds, n_beta) {
                    for trial in joint_newton_trials(&params, &step, &lower_bounds) {
                        if spent() >= maxeval as usize {
                            break;
                        }
                        let Some(z) = to_z(&trial) else {
                            break;
                        };
                        continuation.evaluations += 1;
                        let objective = objective_fn(&z)?;
                        if objective < incumbent - tolerance {
                            improved = true;
                            break;
                        }
                    }
                }
                let remaining = (maxeval as usize).saturating_sub(spent());
                let Some(start) = to_z(&best_params.borrow().clone()) else {
                    continuation.outcome = "no_progress";
                    break;
                };
                if remaining < plan.min_restart_budget {
                    continuation.outcome = "insufficient_evaluation_budget";
                    break;
                }
                let before_restart = best_fmin.get();
                let before = evaluations.get();
                let restart = minimize_trust_bq(
                    &start,
                    &lower_bounds_z,
                    &upper_bounds,
                    pass_options(
                        restart_radius,
                        JOINT_TRUST_BQ_FINAL_RADIUS,
                        remaining.min(plan.restart_budget),
                    ),
                    &mut objective_fn,
                );
                continuation.evaluations += evaluations.get() - before;
                match restart {
                    Ok(restart) => result = restart,
                    Err(error @ MixedModelError::Interrupted(_)) => return Err(error),
                    Err(_) => {}
                }
                improved |= best_fmin.get() < before_restart - tolerance;
                if !improved {
                    continuation.outcome = "no_progress";
                    break;
                }
            }
            continuation.gain = start_objective - best_fmin.get().min(result.fmin);
            // `result` now holds the last restart; the logged best point
            // (selected below) is the incumbent. The stop keeps its FTOL
            // label, as for NLopt BOBYQA.
            result.stop_reason = stop_reason;
        }
        let fevals = fevals.max(evaluations.get()) + check_evaluations.get();

        let logged_best_params = best_params.into_inner();
        let logged_best_fmin = best_fmin.get();
        let (mut params, candidate_objective) =
            if prefer_logged_joint_candidate(logged_best_fmin, result.fmin, used_score) {
                (logged_best_params, logged_best_fmin)
            } else {
                (to_x(&result.x), result.fmin)
            };
        let me = model.into_inner();
        let status_prefix = joint_glmm_status_prefix(n_agq);
        me.lmm.optsum.return_value = format!(
            "{status_prefix}:{}",
            trust_bq_status_label(result.stop_reason)
        );
        me.lmm.optsum.n_agq = n_agq;
        me.lmm.optsum.feval = fevals as i64;
        me.lmm.optsum.max_feval = maxeval as i64;
        me.lmm.optsum.fit_log = rc_refcell_into_inner_or_clone(fit_log);
        me.lmm.optsum.fmin = candidate_objective;
        me.lmm.optsum.final_trust_radius = Some(result.final_radius);
        me.lmm.optsum.final_params = params.clone();

        let mut lower_bounds = vec![f64::NEG_INFINITY; n_beta];
        lower_bounds.extend(me.lmm.lower_bounds());
        let mut certificate = OptimizerCertificate::from_opt_summary_with_context(
            &me.lmm.optsum,
            &me.lmm.optsum.final_params,
            &lower_bounds,
            Some(me.lmm.dims.n),
        );
        let optimizer_stop_requires_fallback = !certificate.evidence.optimizer_stop.acceptable_stop;
        if optimizer_stop_requires_fallback
            && joint_candidate_materially_improves_profiled_start(&me.lmm.optsum)
        {
            let final_objective = me.joint_glmm_deviance_at_params(&params, n_beta, n_agq);
            me.refresh_dispersion();
            me.lmm.optsum.fmin = final_objective;
            me.lmm.optsum.final_params = std::mem::take(&mut params);
            certificate = OptimizerCertificate::from_opt_summary_with_context(
                &me.lmm.optsum,
                &me.lmm.optsum.final_params,
                &lower_bounds,
                Some(me.lmm.dims.n),
            );
            record_uncertified_joint_candidate_diagnostic(&mut certificate, &me.lmm.optsum);
            me.lmm.compiler_artifact.optimizer_certificate = Some(certificate);
            me.record_glmm_fit_metadata();
            me.refresh_binomial_separation_diagnostics();
            me.refresh_near_unit_random_effect_correlation_diagnostics();
            return Ok(me);
        }
        if fallback_fast_pirls.is_some() && optimizer_stop_requires_fallback {
            if let Some(fallback) =
                uncertified_joint_fallback(&certificate, &me.lmm.optsum, fallback_fast_pirls.take())
            {
                *me = fallback;
                me.refresh_binomial_separation_diagnostics();
                me.refresh_near_unit_random_effect_correlation_diagnostics();
                return Ok(me);
            }
        }

        // Score fits already tested stationarity. Keep the independent
        // certificate and its failure-triggered polish below for all fits.
        if !used_score && compact_joint_space && certificate.evidence.optimizer_stop.acceptable_stop
        {
            if let Some(polished) =
                me.polish_joint_laplace_stationarity(&params, &lower_bounds, 4, 2.0e-2)
            {
                params = polished;
            }
        }

        let final_objective = me.joint_glmm_deviance_at_params(&params, n_beta, n_agq);
        me.refresh_dispersion();
        me.lmm.optsum.fmin = final_objective;
        me.lmm.optsum.final_params = std::mem::take(&mut params);
        certificate = OptimizerCertificate::from_opt_summary_with_context(
            &me.lmm.optsum,
            &me.lmm.optsum.final_params,
            &lower_bounds,
            Some(me.lmm.dims.n),
        );
        let reused_gradient = last_check
            .as_ref()
            .and_then(|check| check.reusable_at(&me.lmm.optsum.final_params));
        let mut certification_gradient = match reused_gradient {
            Some(gradient) => gradient,
            None => me.joint_laplace_certification_gradient(
                &me.lmm.optsum.final_params.clone(),
                n_beta,
                n_agq,
                &lower_bounds,
                2.0e-2,
            ),
        };
        // Read at the certified point: the probes' last evaluation restores
        // it, and a rejected polish below would leave the state elsewhere.
        let mut beta_hessian = me.joint_working_beta_hessian();
        // trust_bq's derivative-free ftol stop can rest a steep, narrow
        // valley's width (~1e-3 deviance) short of the stationary point, where
        // the *assessed* gradient is genuinely above tolerance even though the
        // fit is reference-equivalent to several decimals. That failure is
        // polishable: take damped Newton steps to the stationary point and
        // re-certify, instead of surfacing fit_status=not_optimized on a fit
        // the polish can finish.
        if certificate.evidence.optimizer_stop.acceptable_stop
            && certification_gradient_assessed_free_failure(
                &certification_gradient,
                &me.lmm.optsum.final_params,
                &lower_bounds,
                2.0e-2,
            )
        {
            if let Some(polished) = me.polish_joint_laplace_stationarity(
                &me.lmm.optsum.final_params.clone(),
                &lower_bounds,
                4,
                2.0e-2,
            ) {
                let polished_objective = me.joint_glmm_deviance_at_params(&polished, n_beta, n_agq);
                if polished_objective.is_finite() && polished_objective <= me.lmm.optsum.fmin {
                    me.refresh_dispersion();
                    me.lmm.optsum.fmin = polished_objective;
                    me.lmm.optsum.final_params = polished;
                    certification_gradient = me.joint_laplace_certification_gradient(
                        &me.lmm.optsum.final_params.clone(),
                        n_beta,
                        n_agq,
                        &lower_bounds,
                        2.0e-2,
                    );
                    beta_hessian = me.joint_working_beta_hessian();
                }
            }
            certificate = OptimizerCertificate::from_opt_summary_with_context(
                &me.lmm.optsum,
                &me.lmm.optsum.final_params,
                &lower_bounds,
                Some(me.lmm.dims.n),
            );
        }
        certificate.apply_derivative_evidence(
            OptimizerDerivativeEvidence {
                method: EvidenceMethod::FiniteDifference,
                hessian_method: EvidenceMethod::FiniteDifference,
                gradient: certification_gradient.gradient.clone(),
                hessian: None,
            },
            2.0e-2,
            1.0e-6,
        );
        me.confirm_decrement_curvature(
            &mut certification_gradient,
            &me.lmm.optsum.final_params.clone(),
            n_beta,
            n_agq,
            &lower_bounds,
            beta_hessian.as_ref(),
        );
        annotate_glmm_covariance_status(
            &mut certificate,
            &me.lmm.optsum.final_params,
            n_beta,
            &lower_bounds,
            &certification_gradient,
            2.0e-2,
            beta_hessian.as_ref(),
        );
        mark_joint_optimizer_hessian_not_assessed(&mut certificate);
        if try_score {
            let message = if used_score {
                "TrustBQ used the analytic full joint-Laplace logit score"
            } else {
                "TrustBQ resumed derivative-free optimization after the analytic logit score was unavailable"
            };
            certificate.diagnostics.push(Diagnostic::new(
                DiagnosticCode::OptimizerRecovery,
                DiagnosticSeverity::Info,
                DiagnosticStage::Optimization,
                message,
            ));
        }
        record_joint_ftol_confirmation(&mut certificate, &confirmation, "TrustBQ");
        record_joint_stationarity_continuation(&mut certificate, &continuation, "TrustBQ");
        me.take_pending_interrupt()?;
        if joint_certificate_requires_fallback(&certificate)
            && joint_candidate_materially_improves_profiled_start(&me.lmm.optsum)
        {
            record_uncertified_joint_candidate_diagnostic(&mut certificate, &me.lmm.optsum);
            me.lmm.compiler_artifact.optimizer_certificate = Some(certificate);
            me.record_glmm_fit_metadata();
            me.refresh_binomial_separation_diagnostics();
            me.refresh_near_unit_random_effect_correlation_diagnostics();
            return Ok(me);
        }
        if let Some(fallback) =
            uncertified_joint_fallback(&certificate, &me.lmm.optsum, fallback_fast_pirls)
        {
            *me = fallback;
            me.refresh_binomial_separation_diagnostics();
            me.refresh_near_unit_random_effect_correlation_diagnostics();
            return Ok(me);
        }
        me.lmm.compiler_artifact.optimizer_certificate = Some(certificate);
        me.record_glmm_fit_metadata();
        me.refresh_binomial_separation_diagnostics();
        me.refresh_near_unit_random_effect_correlation_diagnostics();
        Ok(me)
    }

    /// Initial steps (NLopt BOBYQA) and coordinate scales (TrustBQ) for the
    /// joint β block: one profiled (fast-PIRLS) standard error per
    /// coefficient where that covariance is available and finite, else a flat
    /// default step.
    ///
    /// Each step is capped at `max(1, |β_j|)`. An SE above that means the
    /// profiled Hessian is nearly singular in that coordinate (typically
    /// near-separation in a binomial model, SE 1e2–1e4); a step that size
    /// would put BOBYQA's first interpolation points deep in a saturated
    /// logistic tail where the deviance is flat and carries no curvature
    /// information. `|β_j|` is NLopt's own default step (what MixedModels.jl
    /// uses), and the floor of 1 keeps near-zero coefficients movable.
    fn joint_beta_initial_steps(&self) -> Vec<f64> {
        let n_beta = self.beta.len();
        let mut steps = vec![JOINT_DEFAULT_BETA_STEP; n_beta];
        // The profiled covariance is in the unpivoted coefficient order;
        // active coefficient `i` is full coefficient `piv[i]`.
        let piv = &self.lmm.feterm.piv;
        if let Some(covariance) = self.profiled_glmm_fixed_effect_covariance() {
            for (index, (step, &full)) in steps.iter_mut().zip(piv).enumerate() {
                if full < covariance.nrows() && full < covariance.ncols() {
                    let se = covariance[(full, full)].sqrt();
                    if se.is_finite() && se > 0.0 {
                        *step = se.min(self.beta[index].abs().max(1.0));
                    }
                }
            }
        }
        steps
    }

    /// Joint-fit `(ftol_abs, ftol_rel)`: the caller's values where set, else
    /// MixedModels.jl's `OptSummary` defaults.
    fn joint_ftol(&self) -> (f64, f64) {
        let optsum = &self.lmm.optsum;
        let ftol_abs = if optsum.caller_set_field("ftol_abs") {
            optsum.ftol_abs
        } else {
            JOINT_FTOL_ABS
        };
        let ftol_rel = if optsum.caller_set_field("ftol_rel") {
            optsum.ftol_rel
        } else {
            JOINT_FTOL_REL
        };
        (ftol_abs, ftol_rel)
    }

    /// Coordinate transform for the TrustBQ joint driver, `x = x0 + T z`.
    /// The β block is `D L`, for `D` the joint β steps and `L` the Cholesky
    /// factor of the profiled fixed-effect correlation matrix, so that
    /// `T Tᵀ` is the profiled covariance wherever no step is capped: a unit
    /// ball in `z` is the profiled confidence ellipsoid and the working β
    /// Hessian is near `2 I`. Without a usable covariance, or when the
    /// correlation is nearly singular (see
    /// [`well_conditioned_correlation_factor`]), the block is `D`. Each
    /// covariance parameter is scaled by the caller's `initial_step` where
    /// one of the right length is set (as for NLopt), else by
    /// [`JOINT_THETA_STEP`].
    pub(super) fn joint_trust_bq_transform(&self, n_theta: usize) -> DMatrix<f64> {
        let steps = self.joint_beta_initial_steps();
        let n_beta = steps.len();
        let n = n_beta + n_theta;
        let mut transform = DMatrix::zeros(n, n);
        let beta_block = self
            .joint_beta_correlation_factor()
            .and_then(well_conditioned_correlation_factor)
            .unwrap_or_else(|| DMatrix::identity(n_beta, n_beta));
        for i in 0..n_beta {
            for j in 0..=i {
                transform[(i, j)] = steps[i] * beta_block[(i, j)];
            }
        }
        let caller_theta_steps = self
            .lmm
            .optsum
            .caller_set_field("initial_step")
            .then_some(&self.lmm.optsum.initial_step)
            .filter(|steps| {
                steps.len() == n_theta && steps.iter().all(|step| step.is_finite() && *step > 0.0)
            });
        for (offset, index) in (n_beta..n).enumerate() {
            transform[(index, index)] =
                caller_theta_steps.map_or(JOINT_THETA_STEP, |steps| steps[offset]);
        }
        transform
    }

    /// Lower Cholesky factor of the profiled fixed-effect correlation matrix
    /// in the optimizer's β order, or `None` when it is unavailable.
    pub(super) fn joint_beta_correlation_factor(&self) -> Option<DMatrix<f64>> {
        let covariance = self.profiled_glmm_fixed_effect_covariance()?;
        let piv = &self.lmm.feterm.piv;
        let p = self.beta.len();
        if piv.len() < p {
            return None;
        }
        let mut correlation = DMatrix::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                let cij = *covariance.get((piv[i], piv[j]))?;
                let cii = *covariance.get((piv[i], piv[i]))?;
                let cjj = *covariance.get((piv[j], piv[j]))?;
                if !(cii > 0.0 && cjj > 0.0) {
                    return None;
                }
                correlation[(i, j)] = cij / (cii * cjj).sqrt();
            }
        }
        let factor = correlation.cholesky()?.l();
        matrix_is_finite_local(&factor).then_some(factor)
    }

    /// Returns a host interrupt held by `joint_glmm_deviance_at_params`.
    pub(super) fn take_pending_interrupt(&mut self) -> Result<()> {
        match self.pending_progress_error.take() {
            Some(message) => Err(MixedModelError::Interrupted(message)),
            None => Ok(()),
        }
    }

    pub(super) fn joint_glmm_deviance_at_params(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
    ) -> f64 {
        self.joint_glmm_deviance_at_params_from(params, n_beta, n_agq, JointModeStart::Zero)
    }

    /// [`joint_glmm_deviance_at_params`](Self::joint_glmm_deviance_at_params)
    /// with a selected conditional-mode start. Every finite result uses
    /// certified modes and weights factored at the requested parameters.
    fn joint_glmm_deviance_at_params_from(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        start: JointModeStart,
    ) -> f64 {
        if self.pending_progress_error.is_some()
            || params.len() != n_beta + self.theta.len()
            || !params.iter().all(|value| value.is_finite())
            || matches!(start, JointModeStart::Supplied(modes) if {
                modes.len() != self.u.len()
                    || modes
                        .iter()
                        .zip(&self.u)
                        .any(|(mode, u)| mode.shape() != u.shape())
            })
        {
            return f64::INFINITY;
        }
        self.beta = DVector::from_column_slice(&params[..n_beta]);
        let theta = &params[n_beta..];
        let reset_modes = match start {
            JointModeStart::Supplied(modes) => {
                for (u, mode) in self.u.iter_mut().zip(modes) {
                    u.copy_from(mode);
                }
                false
            }
            JointModeStart::PreviousProbe => {
                if self.lmm.set_theta(theta).is_err() {
                    return f64::INFINITY;
                }
                self.theta.clone_from_slice(theta);
                !self.refine_logit_probe_modes()
            }
            JointModeStart::Zero => true,
        };
        let solved = self.update_pirls_at_theta_with_options(
            theta,
            false,
            GLMM_HESSIAN_PIRLS_MAX_ITER,
            reset_modes,
        );
        match solved {
            Ok(true) => {
                let deviance = self.deviance_with_response_constants(n_agq);
                if deviance.is_finite() {
                    deviance
                } else {
                    f64::INFINITY
                }
            }
            // A host interrupt raised by the inner PIRLS progress report is
            // held for the joint driver to return; later evaluations
            // short-circuit.
            Err(MixedModelError::Interrupted(message)) => {
                self.pending_progress_error = Some(message);
                f64::INFINITY
            }
            Ok(false) | Err(_) => f64::INFINITY,
        }
    }

    fn joint_optimizer_probe(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        previous_solved: &Cell<bool>,
    ) -> f64 {
        let start = if previous_solved.get() && self.can_reuse_joint_factor(n_agq) {
            JointModeStart::PreviousProbe
        } else {
            JointModeStart::Zero
        };
        let objective = self.joint_glmm_deviance_at_params_from(params, n_beta, n_agq, start);
        previous_solved.set(objective.is_finite());
        objective
    }

    /// Only the canonical logit conditional objective has the strictly convex,
    /// unit-dispersion score used here. Crossed models pay for a dense factor
    /// at every cold PIRLS step.
    fn can_reuse_joint_factor(&self, n_agq: usize) -> bool {
        n_agq == 1
            && self.lmm.reterms.len() > 1
            && matches!(self.family, Family::Binomial | Family::Bernoulli)
            && self.link == LinkFunction::Logit
    }

    // A full gradient-model rebuild costs one probe per parameter. Preserve
    // short-budget behavior even when the initial working block is available.
    fn score_budget_sufficient(&self, budget: i64) -> bool {
        budget <= 0 || budget > 2 * (self.beta.len() + self.theta.len()) as i64
    }

    pub(super) fn use_logit_score(&self, n_agq: usize) -> bool {
        // Even a compact interpolation model samples every parameter pair
        // at every rebuild. Use the selected-inverse memory estimate for
        // crossed logit models of all dimensions.
        self.can_reuse_joint_factor(n_agq) && self.valid_logit_score_size()
    }

    pub(super) fn joint_glmm_deviance_at_params_for_hessian(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        center_modes: Option<&[DMatrix<f64>]>,
    ) -> std::result::Result<f64, String> {
        if params.len() != n_beta + self.theta.len() {
            return Err(format!(
                "parameter vector has length {}, expected {} fixed effects plus {} covariance parameters",
                params.len(),
                n_beta,
                self.theta.len()
            ));
        }
        if !params.iter().all(|value| value.is_finite()) {
            return Err("parameter vector contains non-finite values".to_string());
        }

        self.beta = DVector::from_column_slice(&params[..n_beta]);
        let theta = &params[n_beta..];
        let refine = self.can_reuse_joint_factor(n_agq);
        let mut seeded = false;
        if let Some(modes) = center_modes {
            self.lmm
                .set_theta(theta)
                .map_err(|error| error.to_string())?;
            self.theta.clone_from_slice(theta);
            self.u.clone_from_slice(modes);
            seeded = self.refine_logit_probe_modes();
        }

        let solve = |model: &mut Self, reset_modes| {
            let result = model.update_pirls_at_theta_with_options(
                theta,
                false,
                GLMM_HESSIAN_PIRLS_MAX_ITER,
                reset_modes,
            );
            match result {
                Ok(true) => Ok(()),
                Ok(false) => Err("conditional-mode PIRLS probe did not converge".to_string()),
                Err(error) => {
                    if let MixedModelError::Interrupted(message) = &error {
                        model.pending_progress_error = Some(message.clone());
                    }
                    Err(format!("conditional-mode PIRLS probe failed: {error}"))
                }
            }
        };
        solve(self, !seeded)?;
        if refine && !seeded {
            // Keep base and fallback objectives at the same precision as their
            // neighbors. A tiny mode error in the base biases every diagonal.
            // If rounding prevents the tighter score, restore the standard
            // cold PIRLS solution instead of accepting an unfinished correction.
            let refined = self.refine_logit_probe_modes();
            solve(self, !refined)?;
        }

        let deviance = self.deviance_with_response_constants(n_agq);
        if deviance.is_finite() {
            Ok(deviance)
        } else {
            Err("probe objective is non-finite after the certification PIRLS probe".to_string())
        }
    }

    /// Default-step central-difference probes of every coordinate, plus the
    /// objective at `params` itself (evaluated last, which also restores the
    /// fitted PIRLS state). The base value is what turns each central pair
    /// into a diagonal curvature reading at no extra cost.
    fn joint_laplace_finite_difference_probes(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        lower_bounds: &[f64],
    ) -> (Vec<JointFdProbe>, f64) {
        let probes = (0..params.len())
            .map(|index| {
                let h = JOINT_LAPLACE_FD_RELATIVE_STEP * params[index].abs().max(1.0);
                self.joint_laplace_fd_probe(params, index, h, n_beta, n_agq, lower_bounds)
            })
            .collect();
        let base = self.joint_glmm_deviance_at_params(params, n_beta, n_agq);
        (probes, base)
    }

    /// One finite-difference probe of coordinate `index` at step `h`:
    /// central when `value - h` stays above the lower bound, forward
    /// otherwise. A forward probe needs the objective at `params` and
    /// evaluates it; a central probe does not.
    fn joint_laplace_fd_probe(
        &mut self,
        params: &[f64],
        index: usize,
        h: f64,
        n_beta: usize,
        n_agq: usize,
        lower_bounds: &[f64],
    ) -> JointFdProbe {
        if !self.report_glmm_evaluation(
            FitProgressPhase::JointGlmmStationarity,
            index + 1,
            params.len(),
        ) {
            return JointFdProbe::central(h, f64::NAN, f64::NAN);
        }
        let value = params[index];
        let lower = lower_bounds
            .get(index)
            .copied()
            .unwrap_or(f64::NEG_INFINITY);
        let reuse = self.use_logit_score(n_agq);
        let previous = Cell::new(reuse);
        let mut probe = |point: &[f64]| {
            if reuse {
                self.joint_optimizer_probe(point, n_beta, n_agq, &previous)
            } else {
                self.joint_glmm_deviance_at_params(point, n_beta, n_agq)
            }
        };
        let mut plus = params.to_vec();
        plus[index] = value + h;
        let f_plus = probe(&plus);
        if value - h > lower {
            let mut minus = params.to_vec();
            minus[index] = value - h;
            let f_minus = probe(&minus);
            JointFdProbe::central(h, f_plus, f_minus)
        } else {
            let base = probe(params);
            JointFdProbe::forward(h, f_plus, base)
        }
    }

    /// Stationarity gradient for the joint-Laplace certificate, robust to the
    /// inner-PIRLS deviance noise floor.
    ///
    /// The deviance returned by a PIRLS solve carries an O(1e-5) absolute
    /// error from its own stopping rule, so a finite difference at the default
    /// step `1e-5 * scale` amplifies that error to an O(0.1-1) gradient
    /// reading in directions where the surface is nearly flat — exactly the
    /// directions a converged fit produces. Components whose default-step
    /// reading exceeds the tolerance are therefore re-probed at two larger
    /// steps where the deviance signal dominates the PIRLS noise. If the two
    /// large-step estimates agree, that estimate is the assessed gradient
    /// (which may still fail the tolerance — a genuine non-stationarity). If
    /// they disagree, the component cannot be assessed at any trusted step and
    /// is reported as such rather than as a failure.
    ///
    /// The central probes also carry diagonal curvature readings, from which
    /// the result's [`JointLaplaceCertificationGradient::newton_decrement`]
    /// estimates the objective gap without further evaluations.
    pub(super) fn joint_laplace_certification_gradient(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        lower_bounds: &[f64],
        gradient_tolerance: f64,
    ) -> JointLaplaceCertificationGradient {
        let (probes, base_objective) =
            self.joint_laplace_finite_difference_probes(params, n_beta, n_agq, lower_bounds);
        let probe_gradient = probes
            .iter()
            .map(|probe| probe.gradient)
            .collect::<Vec<_>>();
        let mut gradient = probe_gradient.clone();
        let mut curvature_probes = probes.iter().map(|probe| vec![*probe]).collect::<Vec<_>>();
        let mut escalated_indices = Vec::new();
        let mut unassessable_indices = Vec::new();
        for (index, &value) in params.iter().enumerate() {
            let raw = probe_gradient[index];
            if raw.is_finite() && raw.abs() <= gradient_tolerance {
                continue;
            }
            let scale = value.abs().max(1.0);
            let estimates = JOINT_LAPLACE_CERT_FD_ESCALATED_RELATIVE_STEPS.map(|step| {
                self.joint_laplace_fd_probe(
                    params,
                    index,
                    step * scale,
                    n_beta,
                    n_agq,
                    lower_bounds,
                )
            });
            curvature_probes[index].extend(estimates);
            let consistent = estimates
                .iter()
                .all(|estimate| estimate.gradient.is_finite())
                && (estimates[0].gradient - estimates[1].gradient).abs() <= gradient_tolerance;
            if consistent {
                gradient[index] = estimates[1].gradient;
                escalated_indices.push(index);
            } else {
                unassessable_indices.push(index);
            }
        }
        if !(escalated_indices.is_empty() && unassessable_indices.is_empty()) {
            let _ = self.joint_glmm_deviance_at_params(params, n_beta, n_agq);
        }
        JointLaplaceCertificationGradient {
            gradient,
            probe_gradient,
            escalated_indices,
            unassessable_indices,
            base_objective,
            curvature_probes,
        }
    }

    /// Certification-aligned stationarity check of a joint optimizer stop.
    ///
    /// Runs the certificate's own noise-aware gradient probe
    /// ([`joint_laplace_certification_gradient`](Self::joint_laplace_certification_gradient))
    /// at `params` and applies the certificate's stationarity rule: the
    /// Newton-decrement objective gap decides when its β-block estimate is
    /// available, otherwise an assessed free gradient component above
    /// `gradient_tolerance`. Components the probe could not assess are not
    /// actionable and do not count as a failure. The probes' last evaluation
    /// restores the model state at `params`.
    pub(super) fn joint_stationarity_check(
        &mut self,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        lower_bounds: &[f64],
        gradient_tolerance: f64,
    ) -> JointStationarityCheck {
        let certification = self.joint_laplace_certification_gradient(
            params,
            n_beta,
            n_agq,
            lower_bounds,
            gradient_tolerance,
        );
        let beta_hessian = self.joint_working_beta_hessian();
        let decrement = joint_newton_decrement(
            &certification,
            params,
            lower_bounds,
            n_beta,
            beta_hessian.as_ref(),
            JOINT_STATIONARITY_GAP_TOLERANCE,
        );
        let fails = match (decrement.eager.variant, decrement.eager.verdict) {
            (
                crate::compiler::NewtonDecrementVariant::BetaBlockThetaDiagonal,
                crate::compiler::NewtonDecrementVerdict::ExceedsTolerance,
            ) => true,
            (
                crate::compiler::NewtonDecrementVariant::BetaBlockThetaDiagonal,
                crate::compiler::NewtonDecrementVerdict::WithinTolerance,
            ) => false,
            _ => certification_gradient_assessed_free_failure(
                &certification,
                params,
                lower_bounds,
                gradient_tolerance,
            ),
        };
        let evaluations = certification.evaluation_count();
        JointStationarityCheck {
            params: params.to_vec(),
            certification,
            beta_hessian,
            fails,
            evaluations,
        }
    }

    /// Before a decrement above tolerance can demote a stop, confirm the
    /// curvature of every interior covariance parameter read from a single
    /// default-step probe: its second difference `(f+ + f- - 2 f0) / h^2`
    /// divides PIRLS stopping noise by `h^2 = 1e-10`, so a spuriously small
    /// positive reading would inflate `g^2 / H`. The escalated probes are
    /// added to `curvature_probes` only (the reported gradient and its
    /// escalation record are untouched), so [`decrement_reading`] then needs
    /// agreeing escalated curvatures and a gap-unit-consistent gradient.
    /// Fixed effects need no confirmation: the β-block estimate takes their
    /// curvature from the working Hessian after checking it against the
    /// probes. Costs four evaluations per such parameter, only on stops the
    /// eager estimate would reject; fitted state is restored.
    fn confirm_decrement_curvature(
        &mut self,
        certification: &mut JointLaplaceCertificationGradient,
        params: &[f64],
        n_beta: usize,
        n_agq: usize,
        lower_bounds: &[f64],
        beta_hessian: Option<&DMatrix<f64>>,
    ) {
        let preliminary = joint_newton_decrement(
            certification,
            params,
            lower_bounds,
            n_beta,
            beta_hessian,
            JOINT_STATIONARITY_GAP_TOLERANCE,
        );
        if preliminary.eager.verdict != crate::compiler::NewtonDecrementVerdict::ExceedsTolerance {
            return;
        }
        let mut probed = false;
        for &index in &preliminary.parameter_indices {
            if index < n_beta || certification.curvature_probes[index].len() != 1 {
                continue;
            }
            let scale = params[index].abs().max(1.0);
            let probes = JOINT_LAPLACE_CERT_FD_ESCALATED_RELATIVE_STEPS.map(|step| {
                self.joint_laplace_fd_probe(
                    params,
                    index,
                    step * scale,
                    n_beta,
                    n_agq,
                    lower_bounds,
                )
            });
            certification.curvature_probes[index].extend(probes);
            probed = true;
        }
        if probed {
            let _ = self.joint_glmm_deviance_at_params(params, n_beta, n_agq);
        }
    }

    /// Record the full Newton decrement `gᵀH⁻¹g` on the optimizer
    /// certificate's stationarity evidence once the joint Hessian exists
    /// (or why it could not be formed). Evidence only: the fit status stays
    /// the one the eager decrement decided at fit time, so it cannot depend
    /// on whether or when inference was inspected.
    fn record_full_newton_decrement(
        &mut self,
        hessian: std::result::Result<&DMatrix<f64>, &String>,
        active_indices: &[usize],
    ) {
        let Some(evidence) = self
            .lmm
            .compiler_artifact
            .optimizer_certificate
            .as_mut()
            .and_then(|certificate| certificate.stationarity_decrement.as_mut())
        else {
            return;
        };
        evidence.full = Some(match hessian {
            Ok(hessian) => full_newton_decrement_estimate(evidence, hessian, active_indices),
            Err(reason) => crate::compiler::NewtonDecrementEstimate {
                variant: crate::compiler::NewtonDecrementVariant::Full,
                verdict: crate::compiler::NewtonDecrementVerdict::NotAssessed,
                objective_gap: None,
                reason: Some(format!("joint Hessian unavailable: {reason}")),
            },
        });
    }

    /// Fixed-effect block of the working penalized-least-squares Hessian of
    /// the deviance at the current PIRLS state, in the optimizer's β order:
    /// `2 Cov⁻¹` for the working fixed-effect covariance (the deviance is
    /// `-2 log L`). It is the β-β curvature of the Laplace deviance up to the
    /// β-dependence of the log-determinant term, and costs no objective
    /// evaluations. PIRLS weights are the expected (Fisher) weights, so for a
    /// non-canonical link this is the expected rather than the observed
    /// curvature, and for `n_agq > 1` it is the Laplace rather than the AGQ
    /// curvature; the decrement uses it only when its diagonal agrees with
    /// the probed curvature within a factor of two. `None` when the
    /// covariance is unavailable or singular.
    pub(super) fn joint_working_beta_hessian(&self) -> Option<DMatrix<f64>> {
        let covariance = self.profiled_glmm_fixed_effect_covariance()?;
        let piv = &self.lmm.feterm.piv;
        let p = self.beta.len();
        if piv.len() < p {
            return None;
        }
        let mut active = DMatrix::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                active[(i, j)] = *covariance.get((piv[i], piv[j]))?;
            }
        }
        let inverse = active.cholesky()?.inverse();
        matrix_is_finite_local(&inverse).then(|| 2.0 * inverse)
    }

    pub(super) fn glmm_joint_laplace_fixed_effect_inference_artifacts(
        &mut self,
    ) -> std::result::Result<GlmmFixedEffectInferenceArtifacts, String> {
        let p = self.beta.len();
        let n_theta = self.theta.len();
        let full_coef_names = self.coef_names();
        if self.lmm.feterm.rank != full_coef_names.len() {
            return Err(
                "joint-laplace GLMM Wald inference is unavailable for rank-deficient fixed effects"
                    .to_string(),
            );
        }

        let params = self.lmm.optsum.final_params.clone();
        if params.len() != p + n_theta {
            return Err(format!(
                "joint-laplace GLMM final parameter vector has length {}, expected {} fixed effects plus {} covariance parameters",
                params.len(),
                p,
                n_theta
            ));
        }

        let mut lower_bounds = vec![f64::NEG_INFINITY; p];
        lower_bounds.extend(self.lmm.lower_bounds());
        let mut active_indices = (0..p).collect::<Vec<_>>();
        let mut omitted_boundary_theta_indices = Vec::new();
        for index in p..params.len() {
            let lower = lower_bounds[index];
            if lower.is_finite() && params[index] <= lower + glmm_hessian_step(params[index]) {
                omitted_boundary_theta_indices.push(index - p + 1);
            } else {
                active_indices.push(index);
            }
        }

        let hessian_covariance = self.joint_laplace_active_hessian_covariance(
            &params,
            &lower_bounds,
            &active_indices,
            &omitted_boundary_theta_indices,
            &full_coef_names,
        );
        let (
            full_covariance,
            covariance_payload,
            inference_notes,
            covariance_method,
            reliability,
            reliability_reason,
        ) = match hessian_covariance {
            Ok((full_covariance, covariance_payload, inference_notes)) => (
                full_covariance,
                covariance_payload,
                inference_notes,
                crate::stats::InferenceCovarianceMethod::JointLaplaceActiveHessian,
                ReliabilityGrade::Moderate,
                FixedEffectReliabilityReason::GlmmJointLaplaceActiveHessianWald,
            ),
            Err(hessian_reason) => {
                // Cancellation must never be converted into conditional-on-theta inference.
                if self.pending_progress_error.is_some() {
                    return Err(hessian_reason);
                }
                let (full_covariance, covariance_payload, inference_notes) = self
                    .laplace_rx_conditional_covariance(&params, &full_coef_names, &hessian_reason)
                    .map_err(|rx_reason| format!("{hessian_reason}; RX fallback: {rx_reason}"))?;
                (
                    full_covariance,
                    covariance_payload,
                    inference_notes,
                    crate::stats::InferenceCovarianceMethod::LaplaceRxConditionalOnTheta,
                    ReliabilityGrade::Low,
                    FixedEffectReliabilityReason::GlmmLaplaceRxConditionalOnThetaWald,
                )
            }
        };
        let std_errors = (0..full_coef_names.len())
            .map(|index| full_covariance[(index, index)].sqrt())
            .collect::<Vec<_>>();

        let normal = Normal::new(0.0, 1.0)
            .map_err(|err| format!("normal reference distribution unavailable: {err}"))?;
        let estimates = self.coef();
        let rows = full_coef_names
            .into_iter()
            .enumerate()
            .map(|(index, label)| {
                let estimate = estimates
                    .get(index)
                    .copied()
                    .filter(|value| value.is_finite());
                let std_error = std_errors
                    .get(index)
                    .copied()
                    .filter(|value| value.is_finite() && *value > 0.0);
                let statistic = estimate.zip(std_error).map(|(estimate, se)| estimate / se);
                let p_value = statistic.map(|z| normal_wald_two_sided_p_value(&normal, z));
                FixedEffectInferenceRow {
                    covariance_method,
                    label: label.clone(),
                    kind: FixedEffectInferenceRowKind::Coefficient,
                    estimate,
                    std_error,
                    numerator_df: None,
                    denominator_df: None,
                    statistic,
                    statistic_name: Some(crate::compiler::FixedEffectStatisticName::Z),
                    p_value,
                    method: FixedEffectInferenceMethod::AsymptoticWaldZ,
                    status: FixedEffectInferenceStatus::Available,
                    reliability,
                    reliability_reason: Some(reliability_reason),
                    estimability: EstimabilityAssessment::FixedContrast(
                        FixedContrastEstimability::estimable(label, 1, 1),
                    ),
                    reason: None,
                    details: None,
                    notes: inference_notes.clone(),
                }
            })
            .collect();

        Ok(GlmmFixedEffectInferenceArtifacts {
            table: FixedEffectInferenceTable::new(rows),
            covariance: Some(covariance_payload),
        })
    }

    /// Fixed-effect covariance from the β block of the inverse active-space
    /// joint-Laplace Hessian (unpivoted, with its payload and notes), or why
    /// it is unusable (Hessian unavailable, not positive definite, or an
    /// invalid variance).
    fn joint_laplace_active_hessian_covariance(
        &mut self,
        params: &[f64],
        lower_bounds: &[f64],
        active_indices: &[usize],
        omitted_boundary_theta_indices: &[usize],
        full_coef_names: &[String],
    ) -> std::result::Result<(DMatrix<f64>, FixedEffectCovarianceMatrix, Vec<String>), String> {
        let p = self.beta.len();
        let mut fallback_reason = None;
        let mut evaluations = 0;
        let score_hessian = if self.use_logit_score(self.lmm.optsum.n_agq) {
            let attempt = self
                .finite_difference_joint_logit_score_hessian_for_indices(
                    params,
                    lower_bounds,
                    active_indices,
                    &mut evaluations,
                )
                .and_then(|h| {
                    let cert = certify_glmm_joint_hessian(&h, "joint-laplace logit score Hessian")?;
                    self.record_full_newton_decrement(Ok(&h), active_indices);
                    Ok(cert)
                });
            match attempt {
                Ok(cert) => Some(cert),
                Err(reason) if self.pending_progress_error.is_some() => return Err(reason),
                Err(reason) => {
                    fallback_reason = Some(reason);
                    None
                }
            }
        } else {
            None
        };
        let score_based = score_hessian.is_some();
        let certification = match score_hessian {
            Some(cert) => cert,
            None => {
                let result = self.finite_difference_joint_laplace_hessian_for_indices(
                    params,
                    lower_bounds,
                    active_indices,
                    true,
                    &mut 0,
                );
                self.record_full_newton_decrement(result.as_ref(), active_indices);
                certify_glmm_joint_hessian(&result?, "joint-laplace GLMM Hessian")?
            }
        };
        let beta_covariance = 2.0 * certification.inverse.view((0, 0), (p, p)).into_owned();
        if !matrix_is_finite_local(&beta_covariance) {
            return Err(
                "joint-laplace GLMM fixed-effect covariance contains non-finite entries"
                    .to_string(),
            );
        }
        let full_covariance = unpivot_glmm_fixed_effect_covariance(
            &beta_covariance,
            &self.lmm.feterm.piv,
            full_coef_names.len(),
        );
        let covariance_payload = glmm_joint_laplace_fixed_effect_covariance_matrix_with_provenance(
            full_coef_names.to_vec(),
            &full_covariance,
            self.lmm.feterm.rank,
            &certification,
            omitted_boundary_theta_indices,
            score_based,
        )?;
        validate_glmm_fixed_effect_variances(&full_covariance, full_coef_names, "joint-laplace")?;
        let mut notes = glmm_joint_laplace_hessian_notes_with_provenance(
            &certification,
            omitted_boundary_theta_indices,
            score_based,
        );
        if let Some(reason) = fallback_reason {
            notes.push(format!(
                "Used the objective Hessian after the analytic score was unavailable: {reason}"
            ));
        }
        Ok((full_covariance, covariance_payload, notes))
    }

    /// lme4's `vcov(fit, use.hessian = FALSE)` fallback for a joint-Laplace
    /// fit whose active Hessian is unusable (typically not positive definite
    /// because a covariance block is at or near its boundary, e.g. a
    /// correlation near ±1): the fixed-effect block RX of the Laplace PLS
    /// factorization at the joint optimum, conditional on θ, on the GLMM
    /// dispersion scale. It ignores θ uncertainty, so rows built from it are
    /// labelled `laplace_rx_conditional_on_theta` with `Low` reliability and
    /// carry `hessian_reason`. Refuses only when RX itself is unusable.
    pub(super) fn laplace_rx_conditional_covariance(
        &mut self,
        params: &[f64],
        full_coef_names: &[String],
        hessian_reason: &str,
    ) -> std::result::Result<(DMatrix<f64>, FixedEffectCovarianceMatrix, Vec<String>), String> {
        let p = self.beta.len();
        // Restore the conditional modes and working weights at the optimum
        // (the Hessian probes moved them).
        let objective = self.joint_glmm_deviance_at_params(params, p, 1);
        self.take_pending_interrupt()
            .map_err(|error| error.to_string())?;
        if !objective.is_finite() {
            return Err("the joint objective is not finite at the final parameters".to_string());
        }
        let covariance = self
            .profiled_glmm_fixed_effect_covariance()
            .ok_or_else(|| {
                "RX covariance could not be rescaled to the GLMM dispersion scale".to_string()
            })?;
        if covariance.nrows() != full_coef_names.len()
            || covariance.ncols() != full_coef_names.len()
        {
            return Err(format!(
                "RX covariance is {} x {}, expected {} coefficients",
                covariance.nrows(),
                covariance.ncols(),
                full_coef_names.len()
            ));
        }
        if matrix_max_asymmetry_local(&covariance) > 1.0e-8 {
            return Err("RX covariance failed symmetry validation".to_string());
        }
        validate_glmm_fixed_effect_variances(&covariance, full_coef_names, "RX")?;
        let notes = vec![
            format!("joint-laplace active Hessian unusable for Wald inference: {hessian_reason}"),
            "fixed-effect covariance falls back to the fixed-effect block (RX) of the Laplace PLS factorization at the joint optimum, conditional on theta (as lme4 vcov(fit, use.hessian = FALSE)); it ignores covariance-parameter uncertainty, so standard errors may be too small"
                .to_string(),
        ];
        let finite = matrix_is_finite_local(&covariance);
        let details = FixedEffectCovarianceDetails {
            rank: Some(self.lmm.feterm.rank),
            expected_rank: Some(full_coef_names.len()),
            aliased: Vec::new(),
            matrix_rows: covariance.nrows(),
            matrix_cols: covariance.ncols(),
            finite: Some(finite),
            symmetric: Some(true),
        };
        let payload = FixedEffectCovarianceMatrix::laplace_rx_conditional_on_theta(
            full_coef_names.to_vec(),
            matrix_rows_local(&covariance),
            details,
            notes.clone(),
        );
        Ok((covariance, payload, notes))
    }

    #[cfg(test)]
    pub(super) fn finite_difference_joint_laplace_hessian(
        &mut self,
        params: &[f64],
        lower_bounds: &[f64],
    ) -> std::result::Result<DMatrix<f64>, String> {
        let active_indices = (0..params.len()).collect::<Vec<_>>();
        self.finite_difference_joint_laplace_hessian_for_indices(
            params,
            lower_bounds,
            &active_indices,
            false,
            &mut 0,
        )
    }

    pub(super) fn finite_difference_joint_laplace_hessian_for_indices(
        &mut self,
        params: &[f64],
        lower_bounds: &[f64],
        active_indices: &[usize],
        use_hessian_certification_probe: bool,
        evaluations: &mut usize,
    ) -> std::result::Result<DMatrix<f64>, String> {
        let n = active_indices.len();
        let p = self.beta.len();
        let n_agq = self.lmm.optsum.n_agq;

        let phase = if use_hessian_certification_probe {
            FitProgressPhase::JointGlmmInference
        } else {
            FitProgressPhase::JointGlmmPolish
        };

        let mut center_modes = None;
        macro_rules! eval_hessian_probe {
            ($probe:expr, $context:expr) => {{
                *evaluations += 1;
                if !self.report_glmm_evaluation(phase, *evaluations, 2 * n * n + 1) {
                    return Err("joint Hessian probe interrupted".to_string());
                }
                if use_hessian_certification_probe {
                    match self.joint_glmm_deviance_at_params_for_hessian(
                        $probe,
                        p,
                        n_agq,
                        center_modes.as_deref(),
                    ) {
                        Ok(value) => value,
                        Err(reason) => {
                            *evaluations += 1;
                            let _ = self.joint_glmm_deviance_at_params(params, p, n_agq);
                            return Err(format!("{}: {}", $context, reason));
                        }
                    }
                } else {
                    let value = self.joint_glmm_deviance_at_params($probe, p, n_agq);
                    if value.is_finite() {
                        value
                    } else {
                        *evaluations += 1;
                        let _ = self.joint_glmm_deviance_at_params(params, p, n_agq);
                        return Err(format!("{} is non-finite", $context));
                    }
                }
            }};
        }

        let base = eval_hessian_probe!(
            params,
            "joint-laplace GLMM Hessian certificate base objective"
        );

        if use_hessian_certification_probe && self.can_reuse_joint_factor(n_agq) {
            center_modes = Some(self.u.clone());
        }
        let mut steps = Vec::with_capacity(n);
        for &index in active_indices {
            let value = *params.get(index).ok_or_else(|| {
                format!(
                    "joint-laplace GLMM Hessian active parameter index {} is out of range",
                    index + 1
                )
            })?;
            let h = glmm_hessian_step(value);
            let lower = lower_bounds
                .get(index)
                .copied()
                .unwrap_or(f64::NEG_INFINITY);
            if lower.is_finite() && value - h <= lower {
                *evaluations += 1;
                let _ = self.joint_glmm_deviance_at_params(params, p, n_agq);
                return Err(format!(
                    "joint-laplace GLMM Hessian central difference step for parameter {} would cross its lower bound",
                    index + 1
                ));
            }
            steps.push(h);
        }

        let mut hessian = DMatrix::zeros(n, n);
        for active_i in 0..n {
            let i = active_indices[active_i];
            let hi = steps[active_i];
            let mut plus = params.to_vec();
            plus[i] += hi;
            let f_plus = eval_hessian_probe!(
                &plus,
                format!(
                    "joint-laplace GLMM Hessian diagonal plus probe for parameter {}",
                    i + 1
                )
            );
            let mut minus = params.to_vec();
            minus[i] -= hi;
            let f_minus = eval_hessian_probe!(
                &minus,
                format!(
                    "joint-laplace GLMM Hessian diagonal minus probe for parameter {}",
                    i + 1
                )
            );
            let diagonal = (f_plus - 2.0 * base + f_minus) / (hi * hi);
            hessian[(active_i, active_i)] = diagonal;
            // A positive-definite matrix has positive diagonal entries. In
            // this case neither covariance nor the full Newton decrement can
            // use the matrix, irrespective of its mixed derivatives.
            if use_hessian_certification_probe && (!diagonal.is_finite() || diagonal <= 0.0) {
                *evaluations += 1;
                let _ = self.joint_glmm_deviance_at_params(params, p, n_agq);
                return Err(format!(
                    "joint-laplace GLMM Hessian cannot be certified: diagonal curvature for parameter {} is {diagonal:.6e}",
                    i + 1
                ));
            }
        }
        for active_i in 0..n {
            let i = active_indices[active_i];
            let hi = steps[active_i];
            for active_j in 0..active_i {
                let j = active_indices[active_j];
                let hj = steps[active_j];
                let mut pp = params.to_vec();
                pp[i] += hi;
                pp[j] += hj;
                let f_pp = eval_hessian_probe!(
                    &pp,
                    format!(
                        "joint-laplace GLMM Hessian off-diagonal ++ probe for parameters {} and {}",
                        i + 1,
                        j + 1
                    )
                );

                let mut pm = params.to_vec();
                pm[i] += hi;
                pm[j] -= hj;
                let f_pm = eval_hessian_probe!(
                    &pm,
                    format!(
                        "joint-laplace GLMM Hessian off-diagonal +- probe for parameters {} and {}",
                        i + 1,
                        j + 1
                    )
                );

                let mut mp = params.to_vec();
                mp[i] -= hi;
                mp[j] += hj;
                let f_mp = eval_hessian_probe!(
                    &mp,
                    format!(
                        "joint-laplace GLMM Hessian off-diagonal -+ probe for parameters {} and {}",
                        i + 1,
                        j + 1
                    )
                );

                let mut mm = params.to_vec();
                mm[i] -= hi;
                mm[j] -= hj;
                let f_mm = eval_hessian_probe!(
                    &mm,
                    format!(
                        "joint-laplace GLMM Hessian off-diagonal -- probe for parameters {} and {}",
                        i + 1,
                        j + 1
                    )
                );
                let value = (f_pp - f_pm - f_mp + f_mm) / (4.0 * hi * hj);
                hessian[(active_i, active_j)] = value;
                hessian[(active_j, active_i)] = value;
            }
        }
        *evaluations += 1;
        let _ = self.joint_glmm_deviance_at_params(params, p, n_agq);

        Ok(hessian)
    }

    pub(super) fn polish_joint_laplace_stationarity(
        &mut self,
        params: &[f64],
        lower_bounds: &[f64],
        max_iterations: usize,
        gradient_tolerance: f64,
    ) -> Option<Vec<f64>> {
        let p = self.beta.len();
        let n_agq = self.lmm.optsum.n_agq;
        let mut current = params.to_vec();
        let active_indices: Vec<_> = (0..params.len()).collect();
        // A full stencil needs its base, two evaluations per diagonal, four
        // per pair, and restoration. Reserve one line-search trial as well.
        let hessian_cost = 2 * params.len().saturating_pow(2) + 2;
        let maximum = self.lmm.optsum.max_feval;
        let starting_count = self.lmm.optsum.feval;
        let (ftol_abs, ftol_rel) = self.joint_ftol();

        for _ in 0..max_iterations {
            let remaining = maximum.saturating_sub(self.lmm.optsum.feval).max(0) as usize;
            if remaining < joint_gradient_max_probes(params.len()) + hessian_cost + 2 {
                break;
            }
            let certification = self.joint_laplace_certification_gradient(
                &current,
                p,
                n_agq,
                lower_bounds,
                gradient_tolerance,
            );
            self.lmm.optsum.feval += certification.evaluation_count() as i64;
            let current_objective = certification.base_objective;
            if !current_objective.is_finite() {
                break;
            }
            // Polish only on assessed gradient signal: components the
            // noise-aware probe could not assess carry no usable descent
            // direction, and Newton steps on probe noise just burn a full
            // finite-difference Hessian before the line search rejects them.
            let objective_tolerance = ftol_abs.max(ftol_rel * current_objective.abs());
            // A small raw gradient can still leave a resolvable objective
            // gap along a flat direction. Use the same scale-aware evidence
            // as certification to decide whether a Newton step is useful,
            // at the optimizer's tighter accuracy target.
            let decrement = joint_newton_decrement(
                &certification,
                &current,
                lower_bounds,
                p,
                self.joint_working_beta_hessian().as_ref(),
                objective_tolerance,
            );
            let gap_exceeds_tolerance = decrement.eager.verdict
                == crate::compiler::NewtonDecrementVerdict::ExceedsTolerance;
            let mut gradient = certification.gradient;
            for &index in &certification.unassessable_indices {
                gradient[index] = 0.0;
            }
            let free_gradient_norm = gradient
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            if !free_gradient_norm.is_finite()
                || (free_gradient_norm <= gradient_tolerance && !gap_exceeds_tolerance)
            {
                break;
            }

            let mut probes = 0;
            let hessian = self.finite_difference_joint_laplace_hessian_for_indices(
                &current,
                lower_bounds,
                &active_indices,
                false,
                &mut probes,
            );
            self.lmm.optsum.feval += probes as i64;
            let Some(cholesky) = hessian.ok().and_then(|matrix| matrix.cholesky()) else {
                break;
            };
            let step = cholesky.solve(&DVector::from_column_slice(&gradient));
            if !step.iter().all(|value| value.is_finite()) {
                break;
            }
            let step_norm = step.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
            if step_norm <= 1.0e-8 {
                break;
            }

            let mut accepted = None;
            for damping in [1.0, 0.5, 0.25, 0.125, 0.0625] {
                if self.lmm.optsum.feval >= maximum - 1 {
                    break;
                }
                let mut trial = current.clone();
                for (index, value) in trial.iter_mut().enumerate() {
                    *value -= damping * step[index];
                    let lower = lower_bounds
                        .get(index)
                        .copied()
                        .unwrap_or(f64::NEG_INFINITY);
                    if lower.is_finite() && *value <= lower {
                        *value = lower + 1.0e-8;
                    }
                }
                if !trial.iter().all(|value| value.is_finite()) {
                    continue;
                }
                self.lmm.optsum.feval += 1;
                let trial_objective = self.joint_glmm_deviance_at_params(&trial, p, n_agq);
                if trial_objective.is_finite()
                    // The former 1e-9 relative floor rejected improvements
                    // of 2.4e-6 on contraception, above both the residual
                    // gap and the joint optimizer's 1e-8 absolute tolerance.
                    && trial_objective < current_objective - objective_tolerance
                {
                    accepted = Some(trial);
                    break;
                }
            }

            let Some(trial) = accepted else {
                break;
            };
            current = trial;
        }

        // A rejected line-search probe can leave the working factors at its trial.
        if self.lmm.optsum.feval > starting_count {
            self.lmm.optsum.feval += 1;
            let _ = self.joint_glmm_deviance_at_params(&current, p, n_agq);
        }
        (current != params).then_some(current)
    }

    pub(super) fn certified_joint_laplace_fixed_covariance(&self) -> Option<DMatrix<f64>> {
        let covariance = self
            .inference_artifact()
            .fixed_effect_covariance_matrix
            .as_ref()?;
        if covariance.status != FixedEffectCovarianceStatus::Available
            || covariance.method != FixedEffectCovarianceMethod::JointLaplaceActiveHessian
        {
            return None;
        }
        let matrix = covariance.matrix.as_ref()?;
        let p = self.lmm.feterm.rank;
        if matrix.len() != p || matrix.iter().any(|row| row.len() != p) {
            return None;
        }
        let values = matrix
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect::<Vec<_>>();
        let dense = DMatrix::from_row_slice(p, p, &values);
        matrix_is_finite_local(&dense).then_some(dense)
    }
}

/// Outcome of [`GeneralizedLinearMixedModel::joint_stationarity_check`].
#[derive(Debug, Clone)]
pub(super) struct JointStationarityCheck {
    /// Point the check was made at.
    pub(super) params: Vec<f64>,
    pub(super) certification: JointLaplaceCertificationGradient,
    pub(super) beta_hessian: Option<DMatrix<f64>>,
    /// Whether the certificate's stationarity rule rejects `params`.
    pub(super) fails: bool,
    /// Objective evaluations the probe spent.
    pub(super) evaluations: usize,
}

impl JointStationarityCheck {
    /// The check's certification gradient when it was made at `params`
    /// exactly, so the final certificate can reuse it instead of probing the
    /// same point again.
    pub(super) fn reusable_at(&self, params: &[f64]) -> Option<JointLaplaceCertificationGradient> {
        (self.params == params).then(|| self.certification.clone())
    }

    /// Newton step from the check's own readings: the decrement's
    /// gradient/curvature pair for each determined free coordinate, with the
    /// fixed-effect block solved against the working Hessian when the
    /// decrement uses it. Coordinates without a determined reading (or at a
    /// bound) do not move. `None` when nothing can move.
    pub(super) fn newton_step(&self, lower_bounds: &[f64], n_beta: usize) -> Option<Vec<f64>> {
        let params = &self.params;
        let mut step = vec![0.0; params.len()];
        let mut readings = vec![None; params.len()];
        for (index, reading) in readings.iter_mut().enumerate() {
            if let DecrementReading::Determined {
                gradient,
                curvature,
            } = decrement_reading(
                &self.certification,
                params,
                lower_bounds,
                index,
                JOINT_STATIONARITY_GAP_TOLERANCE,
            ) {
                *reading = Some((gradient, curvature));
            }
        }
        let beta_block = (n_beta > 0 && readings[..n_beta].iter().all(Option::is_some))
            .then_some(self.beta_hessian.as_ref())
            .flatten()
            .filter(|hessian| hessian.nrows() == n_beta && hessian.ncols() == n_beta)
            .and_then(|hessian| (0.5 * (hessian + hessian.transpose())).cholesky())
            .map(|cholesky| {
                let gradient = DVector::from_iterator(
                    n_beta,
                    readings[..n_beta].iter().map(|reading| reading.unwrap().0),
                );
                cholesky.solve(&gradient)
            })
            .filter(|solved| solved.iter().all(|value| value.is_finite()));
        for (index, reading) in readings.iter().enumerate() {
            let Some((gradient, curvature)) = reading else {
                continue;
            };
            step[index] = match &beta_block {
                Some(solved) if index < n_beta => -solved[index],
                _ => -gradient / curvature,
            };
        }
        let moves = step.iter().any(|value| *value != 0.0);
        (moves && step.iter().all(|value| value.is_finite())).then_some(step)
    }
}

/// Trial points along a Newton step, from the full step down to 1/16 of it,
/// each projected onto the lower bounds (a coordinate that would cross its
/// bound is placed on it).
pub(super) fn joint_newton_trials(
    params: &[f64],
    step: &[f64],
    lower_bounds: &[f64],
) -> Vec<Vec<f64>> {
    [1.0, 0.5, 0.25, 0.125, 0.0625]
        .into_iter()
        .map(|damping| {
            params
                .iter()
                .zip(step)
                .enumerate()
                .map(|(index, (&value, &delta))| {
                    let trial = value + damping * delta;
                    let lower = lower_bounds
                        .get(index)
                        .copied()
                        .unwrap_or(f64::NEG_INFINITY);
                    trial.max(lower)
                })
                .collect()
        })
        .collect()
}

/// Cap on certification-aligned continuation rounds after an FTOL stop
/// (each a stationarity check, a Newton step from its readings and a fresh
/// optimizer restart); each round is also bounded by the remaining budget.
const JOINT_MAX_STATIONARITY_CONTINUATIONS: usize = 4;

/// Outcome of continuing a joint FTOL stop until the certificate's
/// stationarity rule holds.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct JointStationarityContinuation {
    /// Continuation rounds run (checks that failed and were acted on).
    pub(super) rounds: usize,
    /// Objective evaluations spent by the checks, steps and restarts.
    pub(super) evaluations: usize,
    /// Objective decrease achieved by the continuation.
    pub(super) gain: f64,
    /// Why the continuation ended: `stationary` (the last check passed),
    /// `insufficient_evaluation_budget`, `round_cap_reached`,
    /// `no_progress` (neither the step nor the restart lowered the
    /// objective), or `not_run` (the stop needed no continuation).
    pub(super) outcome: &'static str,
}

/// Records a certification-aligned continuation on the certificate, so the
/// evaluations it spent and why it ended are visible.
fn record_joint_stationarity_continuation(
    certificate: &mut OptimizerCertificate,
    continuation: &JointStationarityContinuation,
    optimizer: &str,
) {
    if continuation.rounds == 0 {
        return;
    }
    let resolved = continuation.outcome == "stationary";
    let mut diagnostic = Diagnostic::new(
        DiagnosticCode::OptimizerRecovery,
        if resolved {
            DiagnosticSeverity::Info
        } else {
            DiagnosticSeverity::Warning
        },
        DiagnosticStage::Certification,
        if resolved {
            format!(
                "joint GLMM {optimizer} FTOL stop failed the certificate's stationarity rule; the optimizer was continued from the incumbent until it held"
            )
        } else {
            format!(
                "joint GLMM {optimizer} FTOL stop failed the certificate's stationarity rule and could not be continued to a stationary point ({})",
                continuation.outcome
            )
        },
    );
    if !resolved {
        diagnostic = diagnostic.with_suggested_actions(vec![
            "raise max_feval so the joint optimizer can continue to stationarity".to_string(),
        ]);
    }
    diagnostic
        .payload
        .insert("fit_mode".to_string(), serde_json::json!("joint_glmm"));
    diagnostic.payload.insert(
        "stationarity_continuation".to_string(),
        serde_json::json!(continuation.outcome),
    );
    diagnostic.payload.insert(
        "continuation_rounds".to_string(),
        serde_json::json!(continuation.rounds),
    );
    diagnostic.payload.insert(
        "continuation_evaluations".to_string(),
        serde_json::json!(continuation.evaluations),
    );
    diagnostic.payload.insert(
        "continuation_objective_gain".to_string(),
        serde_json::json!(continuation.gain),
    );
    certificate.diagnostics.push(diagnostic);
}

/// Where a joint fit's start came from when the profiled initializer is
/// replaced (see `fit_joint_glmm_from_supplied_start`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum JointSuppliedStart {
    /// One conditional fit from the model's own initial covariance.
    DefaultTheta,
    /// A caller-supplied θ, with β from one profiled PIRLS solve at it.
    StartTheta,
    /// The stored `(β, θ)` of a fitted joint optimum (convergence
    /// verification's `restart_from_optimum`).
    FittedOptimum,
}

/// Scale of a joint fit's first optimizer pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum JointStartScale {
    /// The default initial steps/radius: one profiled standard error per β,
    /// [`JOINT_THETA_STEP`] per θ.
    Global,
    /// The FTOL-confirmation restart's local scale
    /// ([`JOINT_RESTART_STEP_FACTOR`] times the default, shrunk near a lower
    /// bound so NLopt BOBYQA does not move the start off it), for a start
    /// that is already a fitted optimum.
    Local,
}

/// MixedModels.jl `OptSummary` default `ftol_rel`, used by its joint
/// (`fast = false`) GLMM fit.
const JOINT_FTOL_REL: f64 = 1.0e-12;
/// MixedModels.jl `OptSummary` default `ftol_abs`.
const JOINT_FTOL_ABS: f64 = 1.0e-8;
/// Initial-step (NLopt BOBYQA) or initial-radius (TrustBQ) factor for the
/// restarts that confirm an FTOL stop, relative to the first pass's.
const JOINT_RESTART_STEP_FACTOR: f64 = 0.1;
/// Cap on FTOL-confirmation restarts; each is also bounded by the remaining
/// evaluation budget.
const JOINT_MAX_CONFIRMATION_RESTARTS: usize = 20;
/// Outcome of confirming a joint optimizer's FTOL stop by restarting.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum JointFtolConfirmation {
    /// The final stop was not an FTOL stop (native radius convergence, a
    /// budget stop, or a failure), so there was nothing to confirm.
    NotNeeded,
    /// A restart from the incumbent gained no more than the tolerance.
    Confirmed,
    /// Confirmation could not be completed; the fit keeps its best point and
    /// FTOL label, and this is recorded on the certificate.
    Unconfirmed {
        reason: &'static str,
        restarts: usize,
        last_gain: Option<f64>,
    },
}

/// Budget and tolerance rules for confirming a TrustBQ joint FTOL stop.
#[derive(Debug, Clone, Copy)]
pub(super) struct JointRestartPlan {
    /// The fit's total evaluation budget.
    pub(super) maxeval: usize,
    /// A restart is launched only with at least this many evaluations left.
    pub(super) min_restart_budget: usize,
    /// Evaluation allowance of one restart.
    pub(super) restart_budget: usize,
    pub(super) max_restarts: usize,
    pub(super) ftol_abs: f64,
    pub(super) ftol_rel: f64,
}

impl JointRestartPlan {
    /// A restart needs one model to take a step and a second to stop, so one
    /// that cannot afford two models is not launched. At an optimum no
    /// restart step is accepted, so neither the FTOL nor the stagnation stop
    /// can fire (stagnation needs a descent first) and a restart would
    /// contract to the final radius, a fresh model per halving: four fresh
    /// models (the halvings that make a radius local) settle whether anything
    /// material is left, and a restart that gains is itself confirmed by the
    /// next one.
    pub(super) fn for_model_size(
        model_size: usize,
        maxeval: usize,
        ftol_abs: f64,
        ftol_rel: f64,
    ) -> Self {
        Self {
            maxeval,
            min_restart_budget: 2 * (model_size + 1),
            restart_budget: 4 * (model_size + 1),
            max_restarts: JOINT_MAX_CONFIRMATION_RESTARTS,
            ftol_abs,
            ftol_rel,
        }
    }
}

/// Confirms a TrustBQ joint FTOL or stagnation stop by restarts from the
/// incumbent: the stop stands once a restart gains no more than the
/// tolerance, keeping its label whatever the confirming restart returned.
/// A material gain moves the incumbent, which is then confirmed in turn,
/// unless the fit's budget is spent (then an honest `MaxEvaluations` stop).
/// A restart that exhausted only its own allowance is not a stop. The stop is
/// recorded as unconfirmed when the restart cap is reached, when fewer than
/// `min_restart_budget` evaluations remain, or when a restart fails; a host
/// interrupt is propagated. Radius and step stops are TrustBQ's native
/// convergence and need no confirmation.
///
/// `run_restart(start, budget, spent)` runs one restart from `start` with
/// `budget` evaluations, `spent` having been used so far, and returns its
/// result with the total evaluations spent afterwards (counted even when it
/// fails). Returns the final result, total evaluations and the outcome.
pub(super) fn confirm_joint_trust_bq_stop<R>(
    mut result: TrustBqResult,
    mut fevals: usize,
    plan: &JointRestartPlan,
    mut run_restart: R,
) -> Result<(TrustBqResult, usize, JointFtolConfirmation)>
where
    R: FnMut(&[f64], usize, usize) -> (Result<TrustBqResult>, usize),
{
    let mut confirmation = JointFtolConfirmation::NotNeeded;
    let mut restarts = 0usize;
    let confirmed_stop_reason = result.stop_reason;
    while matches!(
        result.stop_reason,
        TrustBqStopReason::ObjectiveTolerance | TrustBqStopReason::ObjectiveStagnation
    ) {
        let incumbent = result.fmin;
        if restarts == plan.max_restarts {
            confirmation = JointFtolConfirmation::Unconfirmed {
                reason: "restart_cap_reached",
                restarts,
                last_gain: None,
            };
            break;
        }
        let remaining = plan.maxeval.saturating_sub(fevals);
        if remaining < plan.min_restart_budget {
            confirmation = JointFtolConfirmation::Unconfirmed {
                reason: "insufficient_evaluation_budget",
                restarts,
                last_gain: None,
            };
            break;
        }
        let (restart, spent) = run_restart(&result.x, remaining.min(plan.restart_budget), fevals);
        restarts += 1;
        fevals = spent;
        let restart = match restart {
            Ok(restart) => restart,
            // A host interrupt stops the fit, as it does in the first pass;
            // only a genuine optimizer failure leaves the stop unconfirmed.
            Err(error @ MixedModelError::Interrupted(_)) => return Err(error),
            Err(_) => {
                confirmation = JointFtolConfirmation::Unconfirmed {
                    reason: "restart_failed",
                    restarts,
                    last_gain: None,
                };
                break;
            }
        };
        // The restart starts at the incumbent and reports its best point, so
        // it can only match or improve on it.
        let gain = incumbent - restart.fmin;
        result = restart;
        if gain <= plan.ftol_abs.max(plan.ftol_rel * incumbent.abs()) {
            result.stop_reason = confirmed_stop_reason;
            confirmation = JointFtolConfirmation::Confirmed;
            break;
        }
        confirmation = JointFtolConfirmation::NotNeeded;
        if fevals >= plan.maxeval {
            result.stop_reason = TrustBqStopReason::MaxEvaluations;
            break;
        }
        if result.stop_reason == TrustBqStopReason::MaxEvaluations {
            result.stop_reason = confirmed_stop_reason;
        }
    }
    Ok((result, fevals, confirmation))
}

/// Initial steps for a confirming restart: the first pass's steps scaled by
/// [`JOINT_RESTART_STEP_FACTOR`], shrunk for any component that
/// lies strictly inside its lower bound by less than the step. NLopt's
/// BOBYQA moves such a start to `lb + step` (bobyqa.c, "components of X
/// that become within distance RHOBEG from their bounds"), which would start
/// the restart away from the incumbent it is meant to confirm; half the
/// distance to the bound keeps the start in place. A component exactly on
/// its bound is left on it by BOBYQA and keeps the scaled step.
#[cfg(feature = "nlopt")]
fn joint_restart_steps(initial_step: &[f64], params: &[f64], lower_bounds: &[f64]) -> Vec<f64> {
    initial_step
        .iter()
        .zip(params)
        .zip(lower_bounds)
        .map(|((&step, &value), &lower)| {
            let step = step * JOINT_RESTART_STEP_FACTOR;
            let gap = value - lower;
            if lower.is_finite() && gap > 0.0 && gap <= step && 0.5 * gap > 0.0 {
                0.5 * gap
            } else {
                step
            }
        })
        .collect()
}

/// Records an FTOL stop whose confirmation could not be completed, so the
/// certificate never implies a confirmation that did not happen.
fn record_joint_ftol_confirmation(
    certificate: &mut OptimizerCertificate,
    confirmation: &JointFtolConfirmation,
    optimizer: &str,
) {
    let JointFtolConfirmation::Unconfirmed {
        reason,
        restarts,
        last_gain,
    } = confirmation
    else {
        return;
    };
    let mut diagnostic = Diagnostic::new(
        DiagnosticCode::OptimizerRecovery,
        DiagnosticSeverity::Warning,
        DiagnosticStage::Certification,
        format!(
            "joint GLMM {optimizer} FTOL stop could not be confirmed by a restart from the incumbent; the reported optimum may be short of the true optimum"
        ),
    )
    .with_suggested_actions(vec![
        "raise max_feval (or leave it at the default) so the FTOL stop can be confirmed".to_string(),
    ]);
    diagnostic
        .payload
        .insert("fit_mode".to_string(), serde_json::json!("joint_glmm"));
    diagnostic.payload.insert(
        "ftol_confirmation".to_string(),
        serde_json::json!("unconfirmed"),
    );
    diagnostic
        .payload
        .insert("reason".to_string(), serde_json::json!(reason));
    diagnostic
        .payload
        .insert("restarts".to_string(), serde_json::json!(restarts));
    if let Some(gain) = last_gain {
        diagnostic
            .payload
            .insert("last_restart_gain".to_string(), serde_json::json!(gain));
    }
    certificate.diagnostics.push(diagnostic);
}

/// Smallest diagonal entry of the Cholesky factor of the profiled β
/// correlation matrix for which the TrustBQ joint transform decorrelates.
/// `L_kk² = 1 − R²_k`, the unexplained fraction of coefficient `k`'s
/// variance given the coefficients before it, so the bound is a variance
/// inflation factor of 1e6 (R² = 1 − 1e-6). Beyond it the working covariance
/// is near-singular (collinear covariates, or quasi-separation where the SEs
/// are also capped), its thin directions are set by rounding in the working
/// Hessian rather than by the likelihood, and the unit ball in `z` would be a
/// 1e-3-thin sliver along them. The SE scaling alone is kept instead.
const JOINT_MIN_CORRELATION_FACTOR_DIAGONAL: f64 = 1.0e-3;

/// `factor` when its smallest diagonal entry is at least
/// [`JOINT_MIN_CORRELATION_FACTOR_DIAGONAL`], else `None`.
pub(super) fn well_conditioned_correlation_factor(factor: DMatrix<f64>) -> Option<DMatrix<f64>> {
    let min_diagonal = factor
        .diagonal()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    (min_diagonal >= JOINT_MIN_CORRELATION_FACTOR_DIAGONAL).then_some(factor)
}

/// β initial step when no profiled standard error is available.
const JOINT_DEFAULT_BETA_STEP: f64 = 0.1;
/// Initial step (NLopt BOBYQA) and coordinate scale (TrustBQ) for each
/// covariance parameter of the joint fit.
const JOINT_THETA_STEP: f64 = 0.5;
/// TrustBQ joint initial radius in scaled coordinates: one scale unit, i.e.
/// the NLopt BOBYQA initial steps.
const JOINT_TRUST_BQ_INITIAL_RADIUS: f64 = 1.0;
/// TrustBQ joint final radius in scaled coordinates.
const JOINT_TRUST_BQ_FINAL_RADIUS: f64 = 1.0e-5;

pub(crate) fn default_joint_glmm_optimizer() -> Optimizer {
    #[cfg(feature = "nlopt")]
    {
        Optimizer::NloptBobyqa
    }
    #[cfg(not(feature = "nlopt"))]
    {
        Optimizer::TrustBq
    }
}

// A coordinate may need three two-sided probes. Include the base and
// the final restoration after escalation when reserving optimizer budget.
fn joint_gradient_max_probes(n_params: usize) -> usize {
    6 * n_params + 2
}

pub(crate) fn trust_bq_joint_glmm_default_maxeval(n_params: usize) -> u32 {
    // The first acceptable FTOL step can precede stationarity. Two crossed
    // binomial regressions in #24 needed 2,325 and 2,572 evaluations to
    // certify after continuation. Keep the large-design ceiling and leave
    // explicitly configured limits to joint_glmm_configured_maxeval_for.
    500usize
        .saturating_add(80usize.saturating_mul(n_params))
        .clamp(3_000, 8_000) as u32
}

pub(crate) fn joint_glmm_default_maxeval_for(optimizer: Optimizer, n_params: usize) -> u32 {
    match optimizer {
        // MixedModels.jl runs its joint fit without an evaluation cap; NLopt
        // BOBYQA's FTOL-confirmation restarts need the same room as TrustBQ
        // rather than a single-pass budget.
        Optimizer::TrustBq | Optimizer::NloptBobyqa => {
            trust_bq_joint_glmm_default_maxeval(n_params)
        }
        _ => trust_bq_joint_glmm_default_maxeval(n_params),
    }
}

pub(crate) fn joint_glmm_configured_maxeval_for(
    optsum: &OptSummary,
    n_params: usize,
    optimizer: Optimizer,
) -> u32 {
    if optsum.max_feval > 0 {
        optsum.max_feval.min(u32::MAX as i64).max(1) as u32
    } else {
        joint_glmm_default_maxeval_for(optimizer, n_params)
    }
}

pub(crate) fn validate_joint_glmm_optimizer(optimizer: Optimizer) -> Result<()> {
    match optimizer {
        Optimizer::TrustBq => Ok(()),
        Optimizer::NloptBobyqa => {
            #[cfg(feature = "nlopt")]
            {
                Ok(())
            }
            #[cfg(not(feature = "nlopt"))]
            {
                Err(MixedModelError::Unsupported(
                    "joint GLMM NloptBobyqa requires the `nlopt` feature; rebuild with `--features nlopt` or pick TrustBq"
                        .to_string(),
                ))
            }
        }
        other => Err(MixedModelError::Unsupported(format!(
            "Optimizer::{other:?} is not wired for joint GLMM fits; pick TrustBq or NloptBobyqa where available"
        ))),
    }
}

pub(crate) fn trust_bq_status_label(status: TrustBqStopReason) -> &'static str {
    match status {
        TrustBqStopReason::RadiusBelowTolerance => "RADIUS_REACHED",
        TrustBqStopReason::ObjectiveTolerance => "FTOL_REACHED",
        TrustBqStopReason::MaxEvaluations => "MAXEVAL_REACHED",
        TrustBqStopReason::StepBelowTolerance => "XTOL_REACHED",
        TrustBqStopReason::ObjectiveStagnation => "FTOL_REACHED",
        TrustBqStopReason::CertifiedConvergence => "FTOL_REACHED",
        TrustBqStopReason::GradientBelowTolerance => "GTOL_REACHED",
    }
}

pub(crate) fn glmm_block_index(row: usize, col: usize) -> usize {
    debug_assert!(row >= col);
    row * (row + 1) / 2 + col
}

#[cfg(test)]
pub(crate) fn solve_dense_lower_against_rhs(l: &DMatrix<f64>, rhs: &mut [f64]) {
    for i in 0..rhs.len() {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= l[(i, j)] * rhs[j];
        }
        rhs[i] = sum / l[(i, i)];
    }
}

pub(crate) fn solve_dense_upper_from_lower_transpose_against_rhs(
    l: &DMatrix<f64>,
    rhs: &mut [f64],
) {
    for i in (0..rhs.len()).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..rhs.len() {
            sum -= l[(j, i)] * rhs[j];
        }
        rhs[i] = sum / l[(i, i)];
    }
}

#[cfg(test)]
mod centered_adoption_tests {
    use super::*;
    use crate::model::traits::MixedModelFit;

    fn fixture() -> (
        GeneralizedLinearMixedModel,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<usize>,
    ) {
        let json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/adoption/osf_centered.json"
        ))
        .unwrap();
        let mut data = DataFrame::new();
        for name in ["Error", "OpenPractice", "cYear"] {
            data.add_numeric(
                name,
                serde_json::from_value(json["numeric_columns"][name].clone()).unwrap(),
            )
            .unwrap();
        }
        let levels: Vec<String> =
            serde_json::from_value(json["categorical_levels"]["Source"].clone()).unwrap();
        let values: Vec<String> =
            serde_json::from_value(json["categorical_values"]["Source"].clone()).unwrap();
        let group = values
            .iter()
            .map(|v| levels.iter().position(|l| l == v).unwrap())
            .collect();
        data.add_categorical_with_levels("Source", values, levels)
            .unwrap();
        let model = GeneralizedLinearMixedModel::new(
            crate::formula::parse_formula(json["formula"].as_str().unwrap()).unwrap(),
            &data,
            Family::Bernoulli,
            None,
        )
        .unwrap();
        (
            model,
            data.numeric("Error").unwrap().to_vec(),
            data.numeric("OpenPractice").unwrap().to_vec(),
            data.numeric("cYear").unwrap().to_vec(),
            group,
        )
    }

    // Independent scalar-intercept Bernoulli oracle. Monotone score bisection
    // uses the raw model frame, not engine PIRLS, factors, or design matrices.
    fn oracle(
        beta: &[f64],
        theta: f64,
        y: &[f64],
        practice: &[f64],
        year: &[f64],
        group: &[usize],
    ) -> (f64, Vec<f64>) {
        let groups = group.iter().max().unwrap() + 1;
        let mut rows = vec![Vec::new(); groups];
        for (i, &g) in group.iter().enumerate() {
            rows[g].push(i);
        }
        let eta: Vec<_> = (0..y.len())
            .map(|i| {
                beta[0]
                    + beta[1] * practice[i]
                    + beta[2] * year[i]
                    + beta[3] * practice[i] * year[i]
            })
            .collect();
        let mut objective = 0.0;
        let mut modes = Vec::new();
        for indices in rows {
            let mut lower = -theta * indices.len() as f64;
            let mut upper = -lower;
            for _ in 0..100 {
                let u = (lower + upper) / 2.0;
                let score = u + theta
                    * indices
                        .iter()
                        .map(|&i| 1.0 / (1.0 + (-eta[i] - theta * u).exp()) - y[i])
                        .sum::<f64>();
                if score > 0.0 {
                    upper = u;
                } else {
                    lower = u;
                }
            }
            let u = (lower + upper) / 2.0;
            modes.push(u);
            let mut curvature = 1.0;
            objective += u * u;
            for i in indices {
                let e = eta[i] + theta * u;
                let p = 1.0 / (1.0 + (-e).exp());
                objective += 2.0 * (e.max(0.0) + (-e.abs()).exp().ln_1p() - y[i] * e);
                curvature += theta * theta * p * (1.0 - p);
            }
            objective += curvature.ln();
        }
        (objective, modes)
    }

    #[test]
    fn score_solver_keeps_an_equivalent_snapped_boundary() {
        let interior = 40_000.0;
        let boundary = interior + 8.0 * f64::EPSILON * interior;
        assert!(!prefer_logged_joint_candidate(interior, boundary, true));
        assert!(prefer_logged_joint_candidate(
            interior,
            boundary + 1e-6,
            true
        ));
        assert!(prefer_logged_joint_candidate(interior, boundary, false));
    }

    #[test]
    fn centered_adoption_conditional_objective_matches_independent_oracle() {
        let (mut model, y, practice, year, group) = fixture();
        let bad = [
            -3.219198663706437,
            -0.3651700356522332,
            -0.22731916566523758,
            0.8517039930629361,
        ];
        let reference = [-3.1980925, -0.3866951, -0.2306187, 0.8543862];
        for (beta, theta) in [
            (bad, 1.3038785296692017),
            (reference, 1.30157),
            (reference, 0.0),
            (bad, 1.3038785296692017),
        ] {
            let mut params: Vec<_> = model.lmm.feterm.piv.iter().map(|&i| beta[i]).collect();
            params.push(theta);
            let (expected, modes) = oracle(&beta, theta, &y, &practice, &year, &group);
            let actual = model.joint_glmm_deviance_at_params(&params, 4, 1);
            eprintln!("joint objective={actual:.12} independent={expected:.12}");
            assert!((actual - expected).abs() < 1e-7);
            for (actual_u, expected_u) in model.u[0].iter().zip(modes) {
                assert!((actual_u - expected_u).abs() < 1e-8);
            }
            let hessian_probe = model
                .joint_glmm_deviance_at_params_for_hessian(&params, 4, 1, None)
                .unwrap();
            assert!((hessian_probe - actual).abs() < 1e-9);
        }
    }

    #[test]
    fn centered_adoption_joint_fit_preserves_parity_and_stationarity() {
        let references: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/adoption/lme4_reference.json"
        ))
        .unwrap();
        let reference = &references["glmm"];
        let (mut model, y, practice, year, group) = fixture();
        model
            .fit_with_glmm_options(
                GlmmFitOptions::joint_laplace()
                    .with_optimizer_control(OptimizerControl::default().with_max_feval(50000)),
            )
            .unwrap();
        let beta = model.coef();
        eprintln!(
            "centered GLMM beta={beta:?}, theta={:?}, objective={}",
            model.theta,
            model.objective()
        );
        for (actual, expected) in beta.iter().zip(reference["beta"].as_array().unwrap()) {
            assert!(
                (actual - expected.as_f64().unwrap()).abs() < 0.005,
                "beta={beta:?}"
            );
        }
        assert!((model.loglikelihood() - reference["loglik"].as_f64().unwrap()).abs() < 0.05);
        let (expected, _) = oracle(
            beta.as_slice(),
            model.theta[0],
            &y,
            &practice,
            &year,
            &group,
        );
        assert!((model.objective() - expected).abs() < 1e-7);
        let certificate = model
            .compiler_artifact()
            .optimizer_certificate
            .as_ref()
            .unwrap();
        assert!(
            certificate.free_gradient_norm.is_some_and(|g| g < 0.02),
            "{certificate:?}"
        );
        assert_eq!(
            certificate.status,
            crate::compiler::FitStatus::ConvergedInterior
        );
    }
}

#[cfg(test)]
mod wald_tail_tests {
    use super::*;

    #[test]
    fn joint_wald_p_values_preserve_representable_normal_tails() {
        // R oracle: 2 * pnorm(abs(z), lower.tail = FALSE).
        let normal = Normal::new(0.0, 1.0).unwrap();
        let cases = [
            (0.0, 1.0),
            (8.0, 1.244_192_114_854_357e-15),
            (-8.0, 1.244_192_114_854_357e-15),
            (10.727_955_489_07, 7.524_247_963_015_023e-27),
            (-10.727_955_489_07, 7.524_247_963_015_023e-27),
            (16.1155, 1.985_514_938_996_619e-58),
            (-16.1155, 1.985_514_938_996_619e-58),
            (40.0, 0.0),
        ];

        for (z, expected) in cases {
            let actual = normal_wald_two_sided_p_value(&normal, z);
            if expected == 0.0 {
                assert_eq!(actual, 0.0, "z={z}");
            } else {
                assert!(actual > 0.0, "z={z} must not lose a representable tail");
                assert!(
                    (actual - expected).abs() / expected < 1e-9,
                    "z={z}: expected {expected:e}, got {actual:e}"
                );
            }
        }
    }
}

/// Every diagonal entry of a fixed-effect covariance must be a finite
/// positive variance.
fn validate_glmm_fixed_effect_variances(
    covariance: &DMatrix<f64>,
    coef_names: &[String],
    source: &str,
) -> std::result::Result<(), String> {
    for index in 0..coef_names.len() {
        let variance = covariance[(index, index)];
        if !variance.is_finite() || variance <= 0.0 {
            return Err(format!(
                "{source} GLMM fixed-effect covariance has invalid variance for coefficient {}",
                coef_names[index]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod stationarity_continuation_tests {
    use super::*;

    #[test]
    fn crossed_logit_probes_match_dense_conditional_mode_reference() {
        let mut data = DataFrame::new();
        let mut y = Vec::new();
        let mut x = Vec::new();
        let mut g = Vec::new();
        let mut item = Vec::new();
        for group in 0..8 {
            for observation in 0..10 {
                x.push((observation as f64 - 4.5) / 5.0);
                y.push(f64::from((7 * group + 3 * observation) % 11 < 5));
                g.push(group.to_string());
                item.push(observation.to_string());
            }
        }
        data.add_numeric("y", y).unwrap();
        data.add_numeric("x", x).unwrap();
        data.add_categorical("g", g).unwrap();
        data.add_categorical("item", item).unwrap();
        let mut model = GeneralizedLinearMixedModel::new(
            crate::formula::parse_formula("y ~ x + (1 | g) + (1 | item)").unwrap(),
            &data,
            Family::Binomial,
            Some(LinkFunction::Logit),
        )
        .unwrap();
        model.lmm.optsum.n_agq = 1;
        let piv = model.lmm.feterm.piv.clone();
        let params = |b: [f64; 2]| vec![b[piv[0]], b[piv[1]], 0.7, 0.7];
        let center = params([-0.3, 0.4]);
        let previous = Cell::new(false);
        // Independent dense Newton solve: H = I + Z'WZ, score = u + Z'(mu-y),
        // both random-intercept indicators scaled by 0.7. R's solve() takes
        // the score below 1e-13. Include a distant step and return to center.
        for (beta, expected) in [
            ([-0.3, 0.4], 122.0032361094897),
            ([-0.3, 0.4001], 122.0033980516148),
            ([1.2, -3.0], 164.0829884004741),
            ([-0.2999, 0.4001], 122.0033106197399),
            ([-0.3, 0.4], 122.0032361094897),
        ] {
            let value = model.joint_optimizer_probe(&params(beta), 2, 1, &previous);
            assert!((value - expected).abs() < 1e-8, "{beta:?}: {value}");
        }
        let hessian = model
            .finite_difference_joint_laplace_hessian_for_indices(
                &center,
                &[f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 0.0],
                &[0, 1],
                true,
                &mut 0,
            )
            .unwrap();
        // R optimHess of the independent dense objective at the center.
        let reference = [[11.94311103, 0.06574474], [0.06574474, 6.17647444]];
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (hessian[(i, j)] - reference[piv[i]][piv[j]]).abs() < 2e-5,
                    "H[{i},{j}]={}",
                    hessian[(i, j)]
                );
            }
        }
    }

    /// A check on the separable quadratic `f(x) = Σ c_i (x_i - m_i)^2 / 2`,
    /// probed centrally at the default step only, as the certificate does
    /// for coordinates that pass without escalation.
    fn quadratic_check(
        params: &[f64],
        minimum: &[f64],
        curvature: &[f64],
    ) -> JointStationarityCheck {
        let f = |x: &[f64]| -> f64 {
            x.iter()
                .zip(minimum)
                .zip(curvature)
                .map(|((x, m), c)| 0.5 * c * (x - m).powi(2))
                .sum()
        };
        let base = f(params);
        let probes = (0..params.len())
            .map(|index| {
                let h = 1.0e-3;
                let mut plus = params.to_vec();
                plus[index] += h;
                let mut minus = params.to_vec();
                minus[index] -= h;
                vec![JointFdProbe::central(h, f(&plus), f(&minus))]
            })
            .collect::<Vec<_>>();
        let gradient = probes
            .iter()
            .map(|probe| probe[0].gradient)
            .collect::<Vec<_>>();
        JointStationarityCheck {
            params: params.to_vec(),
            certification: JointLaplaceCertificationGradient {
                gradient: gradient.clone(),
                probe_gradient: gradient,
                escalated_indices: Vec::new(),
                unassessable_indices: Vec::new(),
                base_objective: base,
                curvature_probes: probes,
            },
            beta_hessian: None,
            fails: true,
            evaluations: 2 * params.len() + 1,
        }
    }

    #[test]
    fn newton_step_reaches_a_separable_quadratic_minimum() {
        let minimum = [0.3, -1.2, 0.8];
        let curvature = [4.0, 0.5, 2.0];
        let params = [0.1, -1.0, 0.5];
        let lower = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0];
        let check = quadratic_check(&params, &minimum, &curvature);
        let step = check.newton_step(&lower, 2).expect("a determined step");
        for ((x, delta), m) in params.iter().zip(&step).zip(&minimum) {
            assert!((x + delta - m).abs() < 1e-6, "{x} + {delta} != {m}");
        }
        assert_eq!(check.certification.evaluation_count(), 2 * 3 + 1);
    }

    #[test]
    fn newton_step_leaves_bound_coordinates_and_trials_respect_bounds() {
        // θ (index 1) sits on its bound: excluded from the step.
        let check = quadratic_check(&[0.0, 0.0], &[1.0, -0.5], &[1.0, 1.0]);
        let lower = [f64::NEG_INFINITY, 0.0];
        let step = check.newton_step(&lower, 1).expect("β can move");
        assert!((step[0] - 1.0).abs() < 1e-6);
        assert_eq!(step[1], 0.0);

        // A step that would cross a bound is projected onto it.
        let trials = joint_newton_trials(&[0.5, 0.2], &[0.0, -1.0], &[f64::NEG_INFINITY, 0.0]);
        assert_eq!(trials.len(), 5);
        assert_eq!(trials[0], vec![0.5, 0.0]);
        assert!((trials[4][1] - (0.2 - 0.0625)).abs() < 1e-15);
    }

    #[test]
    fn stationary_check_has_no_step_and_reuse_requires_the_same_point() {
        let check = quadratic_check(&[1.0, 2.0], &[1.0, 2.0], &[1.0, 3.0]);
        let lower = [f64::NEG_INFINITY; 2];
        assert!(check
            .newton_step(&lower, 2)
            .is_none_or(|step| step.iter().all(|value| value.abs() < 1e-9)));
        assert!(check.reusable_at(&[1.0, 2.0]).is_some());
        assert!(check.reusable_at(&[1.0, 2.0 + 1e-12]).is_none());
    }

    #[test]
    fn continuation_diagnostic_records_outcome_only_when_it_ran() {
        let mut certificate = OptimizerCertificate::not_assessed();
        record_joint_stationarity_continuation(
            &mut certificate,
            &JointStationarityContinuation {
                outcome: "not_run",
                ..JointStationarityContinuation::default()
            },
            "TrustBQ",
        );
        assert!(certificate.diagnostics.is_empty());
        for (outcome, severity) in [
            ("stationary", DiagnosticSeverity::Info),
            (
                "insufficient_evaluation_budget",
                DiagnosticSeverity::Warning,
            ),
        ] {
            let mut certificate = OptimizerCertificate::not_assessed();
            record_joint_stationarity_continuation(
                &mut certificate,
                &JointStationarityContinuation {
                    rounds: 2,
                    evaluations: 150,
                    gain: 4.0e-6,
                    outcome,
                },
                "TrustBQ",
            );
            let diagnostic = &certificate.diagnostics[0];
            assert_eq!(diagnostic.severity, severity);
            assert_eq!(
                diagnostic.payload["stationarity_continuation"],
                serde_json::json!(outcome)
            );
            assert_eq!(
                diagnostic.payload["continuation_rounds"],
                serde_json::json!(2)
            );
        }
    }
}
