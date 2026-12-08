//! GLMM fit metadata, diagnostic recording, and fallback labelling.
//!
//! Moved verbatim from `generalized/mod.rs` during the module split
//! (bd-01KWHYQSTWK60P6HA4S4B2K99P). No logic changes.

use super::*;
use crate::compiler::{IncompleteCheckEvidence, IncompleteCheckStatus};
use crate::model::linear::WARM_REFIT_INITIAL_STEP;

impl GeneralizedLinearMixedModel {
    /// Fixed-effect covariance from the final PIRLS working Hessian, rescaled
    /// from the inner working-LMM residual convention to the GLMM dispersion
    /// convention. For Bernoulli/Poisson families the target scale is exactly
    /// one; scaled families use the same ML `sqrt(pwrss / n)` convention as
    /// GLMM prediction covariance.
    pub(super) fn profiled_glmm_fixed_effect_covariance(&self) -> Option<DMatrix<f64>> {
        let inner_scale = self.lmm.sigma();
        let glmm_scale = self.glmm_conditional_prediction_covariance_scale()?;
        if !inner_scale.is_finite()
            || inner_scale <= 0.0
            || !glmm_scale.is_finite()
            || glmm_scale <= 0.0
        {
            return None;
        }
        let multiplier = (glmm_scale / inner_scale).powi(2);
        let covariance = self.lmm.vcov() * multiplier;
        covariance
            .iter()
            .all(|value| value.is_finite())
            .then_some(covariance)
    }

    pub(super) fn profiled_glmm_fixed_effect_covariance_matrix(
        &self,
    ) -> FixedEffectCovarianceMatrix {
        let mut payload = self.lmm.glmm_fixed_effect_covariance_matrix();
        let Some(covariance) = self.profiled_glmm_fixed_effect_covariance() else {
            return FixedEffectCovarianceMatrix::unavailable(
                payload.coef_names,
                "glmm_fixed_effect_covariance_scale_unavailable",
                payload.details,
                vec![
                    "PIRLS/Laplace fixed-effect covariance could not be rescaled from the inner working-LMM residual convention to the GLMM dispersion convention"
                        .to_string(),
                ],
            );
        };
        payload.matrix = Some(matrix_rows_local(&covariance));
        let inner_scale = self.lmm.sigma();
        let glmm_scale = self
            .glmm_conditional_prediction_covariance_scale()
            .expect("profiled covariance already validated the GLMM scale");
        payload.notes = vec![format!(
            "PIRLS/Laplace working-Hessian fixed-effect covariance rescaled from inner working-LMM sigma {inner_scale:.9} to GLMM dispersion scale {glmm_scale:.9}; inference claims remain on fixed_effect_inference_table rows"
        )];
        payload
    }

    pub(super) fn recorded_fixed_effect_covariance(&self) -> Option<DMatrix<f64>> {
        let payload = self
            .inference_artifact()
            .fixed_effect_covariance_matrix
            .as_ref()?;
        // Noninferential payloads stay usable as covariance geometry for
        // vcov()/prediction; only Unavailable refuses the matrix outright.
        if !matches!(
            payload.status,
            FixedEffectCovarianceStatus::Available
                | FixedEffectCovarianceStatus::AvailableNoninferential
        ) {
            return None;
        }
        let rows = payload.matrix.as_ref()?;
        let nrows = rows.len();
        let ncols = rows.first().map(Vec::len).unwrap_or(0);
        if nrows == 0 || ncols == 0 || rows.iter().any(|row| row.len() != ncols) || nrows != ncols {
            return None;
        }
        let values = rows.iter().flatten().copied().collect::<Vec<_>>();
        values
            .iter()
            .all(|value| value.is_finite())
            .then(|| DMatrix::from_row_slice(nrows, ncols, &values))
    }

    pub(super) fn record_invalid_agq_diagnostic(&mut self, n_agq: usize, reason: &str) {
        // A cached `&self` view predates this diagnostic.
        self.inspection = std::sync::OnceLock::new();
        self.lmm
            .compiler_artifact
            .diagnostics
            .retain(|diagnostic| diagnostic.code != DiagnosticCode::InvalidAgqRequest);

        let affected_terms = self
            .lmm
            .reterms
            .iter()
            .map(random_effect_term_label)
            .collect::<Vec<_>>();
        let term_summaries = self
            .lmm
            .reterms
            .iter()
            .map(|term| {
                serde_json::json!({
                    "group": &term.grouping_name,
                    "columns": &term.cnames,
                    "basis_dimension": term.vsize,
                })
            })
            .collect::<Vec<_>>();
        let mut diagnostic = Diagnostic::new(
            DiagnosticCode::InvalidAgqRequest,
            DiagnosticSeverity::Error,
            DiagnosticStage::Optimization,
            format!(
                "Invalid adaptive Gauss-Hermite quadrature request: n_agq = {n_agq} requires exactly one scalar random-effects term. Use n_agq = 1 for the Laplace approximation or simplify the random-effects structure."
            ),
        )
        .with_affected_terms(affected_terms)
        .with_suggested_actions(vec![
            "use n_agq = 1 for Laplace approximation on this random-effects structure"
                .to_string(),
            "fit AGQ only for a model with exactly one scalar random-effects term".to_string(),
        ]);
        diagnostic
            .payload
            .insert("n_agq".to_string(), serde_json::json!(n_agq));
        diagnostic
            .payload
            .insert("reason".to_string(), serde_json::json!(reason));
        diagnostic.payload.insert(
            "random_effect_term_count".to_string(),
            serde_json::json!(self.lmm.reterms.len()),
        );
        diagnostic.payload.insert(
            "random_effect_terms".to_string(),
            serde_json::json!(term_summaries),
        );
        self.lmm.compiler_artifact.diagnostics.push(diagnostic);
    }

    pub(super) fn record_pirls_failure_diagnostic(&mut self, theta: &[f64], reason: &str) {
        // A cached `&self` view predates this diagnostic.
        self.inspection = std::sync::OnceLock::new();
        self.lmm
            .compiler_artifact
            .diagnostics
            .retain(|diagnostic| diagnostic.code != DiagnosticCode::PirlsFailure);

        let affected_terms = self
            .lmm
            .reterms
            .iter()
            .map(random_effect_term_label)
            .collect::<Vec<_>>();
        let nonfinite_theta_indices = theta
            .iter()
            .enumerate()
            .filter_map(|(index, value)| (!value.is_finite()).then_some(index))
            .collect::<Vec<_>>();
        let mut diagnostic = Diagnostic::new(
            DiagnosticCode::PirlsFailure,
            DiagnosticSeverity::Error,
            DiagnosticStage::Optimization,
            "PIRLS failed while evaluating the final optimizer parameters for the GLMM; the fit was not completed.",
        )
        .with_affected_terms(affected_terms)
        .with_suggested_actions(vec![
            "inspect the optimizer return code and theta values before using this fit".to_string(),
            "try a different starting value, a simpler random-effects structure, or a lower optimizer step budget to localize the failure".to_string(),
            "check response domain, offsets, weights, and predictor scaling for invalid values".to_string(),
        ]);
        diagnostic
            .payload
            .insert("reason".to_string(), serde_json::json!(reason));
        diagnostic
            .payload
            .insert("theta_len".to_string(), serde_json::json!(theta.len()));
        diagnostic.payload.insert(
            "nonfinite_theta_indices".to_string(),
            serde_json::json!(nonfinite_theta_indices),
        );
        self.lmm.compiler_artifact.diagnostics.push(diagnostic);
    }

    /// Record a Warning when the inner PIRLS at the *final* optimizer θ did
    /// not reach its convergence tolerance within the iteration budget.
    ///
    /// The fit is still returned (mirroring MixedModels.jl, which also
    /// returns a model after a bounded PIRLS), but the non-convergence must
    /// not be *silent* (audit 03·H1): a downstream consumer can see this
    /// diagnostic instead of unknowingly trusting unverified conditional
    /// modes. Distinct from [`Self::record_pirls_failure_diagnostic`], which
    /// flags a hard PIRLS/linear-algebra failure that aborts the fit.
    pub(super) fn record_pirls_nonconvergence_diagnostic(&mut self, theta: &[f64]) {
        // A cached `&self` view predates this diagnostic.
        self.inspection = std::sync::OnceLock::new();
        self.lmm
            .compiler_artifact
            .diagnostics
            .retain(|d| d.code != DiagnosticCode::OptimizerNonconvergence);

        let affected_terms = self
            .lmm
            .reterms
            .iter()
            .map(random_effect_term_label)
            .collect::<Vec<_>>();
        let mut diagnostic = Diagnostic::new(
            DiagnosticCode::OptimizerNonconvergence,
            DiagnosticSeverity::Warning,
            DiagnosticStage::Optimization,
            "the inner PIRLS conditional-mode solve did not reach its \
             convergence tolerance within the iteration budget at the final \
             optimizer parameters; the random-effect modes (and therefore the \
             Laplace/AGQ objective) are the best seen but unverified.",
        )
        .with_affected_terms(affected_terms)
        .with_suggested_actions(vec![
            "treat the conditional modes and objective as provisional and \
             cross-check against an alternate starting value"
                .to_string(),
            "simplify the random-effects structure or rescale predictors if \
             the GLMM surface is ill-conditioned near the optimum"
                .to_string(),
        ]);
        diagnostic
            .payload
            .insert("theta_len".to_string(), serde_json::json!(theta.len()));
        diagnostic
            .payload
            .insert("stage".to_string(), serde_json::json!("final_pirls"));
        self.lmm.compiler_artifact.diagnostics.push(diagnostic);
    }

    pub(super) fn reset_for_refit(&mut self, new_y: Option<&[f64]>) -> Result<()> {
        self.reset_for_refit_with_start(new_y, None)
    }

    /// Reset for a refit; `start_theta` (a warm start) keeps the current
    /// conditional modes and fixed effects as the first PIRLS start and
    /// contracts the optimizer's first step.
    pub(super) fn reset_for_refit_with_start(
        &mut self,
        new_y: Option<&[f64]>,
        start_theta: Option<Vec<f64>>,
    ) -> Result<()> {
        if let Some(new_y) = new_y {
            if new_y.len() != self.y.len() {
                return Err(MixedModelError::InvalidArgument(format!(
                    "Response length {} does not match model ({} observations)",
                    new_y.len(),
                    self.y.len()
                )));
            }
            validate_glmm_response_domain(self.family, self.link, new_y)?;
            let y_max = new_y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let y_min = new_y.iter().copied().fold(f64::INFINITY, f64::min);
            if (y_max - y_min) < f64::EPSILON {
                return Err(MixedModelError::InvalidArgument(
                    "response is constant; GLMM refit requires variation in the response"
                        .to_string(),
                ));
            }

            // The fitted state is overwritten from here on, and the fallible
            // recomputation below must not leave a stale deferral behind.
            self.clear_deferred_inspection();
            let p = self.lmm.feterm.rank;
            for (obs, &new_response) in new_y.iter().enumerate() {
                let sw = if self.lmm.sqrtwts.is_empty() {
                    1.0
                } else {
                    self.lmm.sqrtwts[obs]
                };
                self.y[obs] = new_response;
                self.lmm.y[obs] = new_response;
                self.lmm.xy_mat.xy[(obs, p)] = new_response;
                self.lmm.xy_mat.wtxy[(obs, p)] = sw * new_response;
            }
            self.lmm.recompute_a_blocks()?;
        }

        self.clear_deferred_inspection();
        let warm = start_theta.is_some();
        let initial_theta = match start_theta {
            Some(theta) => theta,
            None => self.lmm.optsum.initial.clone(),
        };
        self.lmm.set_theta(&initial_theta)?;
        self.lmm.update_l()?;
        self.theta = initial_theta.clone();

        if warm {
            // Keep the fitted conditional modes and fixed effects as the
            // first PIRLS start; only the optimizer's start and step change.
            self.lmm.optsum.initial = initial_theta.clone();
            self.warm_refit_step = Some(vec![WARM_REFIT_INITIAL_STEP; initial_theta.len()]);
        } else {
            self.warm_refit_step = None;
            self.beta = DVector::zeros(self.lmm.feterm.rank);
            self.beta0 = self.beta.clone();
            for u in &mut self.u {
                u.fill(0.0);
            }
            for u0 in &mut self.u0 {
                u0.fill(0.0);
            }
            for b in &mut self.b {
                b.fill(0.0);
            }
            self.eta.fill(0.0);
            self.mu.fill(0.0);
            self.dispersion = 1.0;
        }
        self.update_eta();

        self.lmm.optsum.finitial = f64::INFINITY;
        self.lmm.optsum.final_params = initial_theta;
        self.lmm.optsum.fmin = f64::INFINITY;
        self.lmm.optsum.feval = 0;
        self.lmm.optsum.return_value.clear();
        self.lmm.optsum.fit_log.clear();
        self.lmm.compiler_artifact.optimizer_certificate = None;
        self.lmm.compiler_artifact.glmm_fit_metadata = None;
        self.lmm.compiler_artifact.fixed_effect_covariance_matrix = None;
        self.lmm.compiler_artifact.effective_covariance.clear();
        self.pirls_profiled_optimum_certificate = None;
        Ok(())
    }

    /// Drop every deferral and cached view without completing them: for
    /// paths that discard the fitted state.
    fn clear_deferred_inspection(&mut self) {
        self.pirls_certificate_pending = false;
        self.joint_inference_pending = false;
        self.inspection = std::sync::OnceLock::new();
    }

    pub(super) fn record_glmm_fit_metadata(&mut self) {
        let mut metadata = GlmmFitMetadata::from_opt_summary(&self.lmm.optsum);
        if let Some(theta) = self.negative_binomial_theta {
            metadata
                .family_parameters
                .insert("negative_binomial_theta".to_string(), theta);
            metadata
                .family_parameters
                .insert("negative_binomial_variance_power".to_string(), 2.0);
            metadata.family_parameter_sources.insert(
                "negative_binomial_theta".to_string(),
                if self.negative_binomial_estimate_theta {
                    "estimated".to_string()
                } else {
                    "fixed".to_string()
                },
            );
            metadata.family_parameter_sources.insert(
                "negative_binomial_variance_power".to_string(),
                "fixed".to_string(),
            );
        }
        self.record_fast_pirls_parity_scope_diagnostic(&metadata);
        self.record_pirls_profiled_optimum_certificate(&metadata);
        // Every recording is a new final fit (or a relabelling of one): any
        // deferral left by an earlier stage of the same driver is void.
        self.joint_inference_pending = false;
        self.inspection = std::sync::OnceLock::new();
        if self.defers_joint_laplace_inference(&metadata) {
            // Defer the finite-difference joint Hessian until the inference
            // payloads are inspected or a mutating path needs them. The
            // stored payloads are cleared so no reader can see an earlier
            // stage's (profiled) values; readers go through
            // `inference_artifact`/`compiler_artifact`, which produce exactly
            // the eager payloads.
            self.lmm
                .compiler_artifact
                .model_boundary
                .inference_availability = InferenceAvailability::NotAssessed {
                reason: LinearMixedModel::DEFERRED_DERIVATIVE_EVIDENCE_REASON.to_string(),
            };
            self.lmm.compiler_artifact.glmm_fit_metadata = Some(metadata);
            self.lmm.compiler_artifact.fixed_effect_covariance_matrix = None;
            self.lmm.compiler_artifact.fixed_effect_inference_table = None;
            self.joint_inference_pending = true;
            return;
        }
        self.record_glmm_inference_artifacts(&metadata);
        self.lmm.compiler_artifact.glmm_fit_metadata = Some(metadata);
    }

    /// Joint-Laplace fits defer their fixed-effect inference artifacts: the
    /// only estimator whose artifacts cost a finite-difference Hessian.
    fn defers_joint_laplace_inference(&self, metadata: &GlmmFitMetadata) -> bool {
        #[cfg(test)]
        if super::tests::EAGER_JOINT_LAPLACE_INFERENCE.with(std::cell::Cell::get) {
            return false;
        }
        metadata.estimation_method == "joint_laplace" && self.lmm.optsum.n_agq <= 1
    }

    /// Compute and store the fixed-effect inference table, the covariance
    /// payload and the inference-availability boundary for `metadata`'s
    /// estimator. For joint-Laplace fits this runs the finite-difference
    /// joint Hessian, whose PIRLS probes move the conditional modes.
    fn record_glmm_inference_artifacts(&mut self, metadata: &GlmmFitMetadata) {
        let inference_artifacts = self.glmm_fixed_effect_inference_artifacts(metadata);
        let inference_availability =
            glmm_inference_availability_for_table(metadata, &inference_artifacts.table);
        let covariance = inference_artifacts
            .covariance
            .unwrap_or_else(|| self.profiled_glmm_fixed_effect_covariance_matrix());
        self.lmm
            .compiler_artifact
            .model_boundary
            .inference_availability = inference_availability;
        self.lmm.compiler_artifact.fixed_effect_covariance_matrix = Some(covariance);
        self.lmm.compiler_artifact.fixed_effect_inference_table = Some(inference_artifacts.table);
    }

    /// Run the deferred joint-Laplace inference on this model itself. Only
    /// for disposable clones: the Hessian probes perturb the fitted modes.
    pub(super) fn issue_deferred_joint_laplace_inference(&mut self) {
        if !self.joint_inference_pending {
            return;
        }
        self.joint_inference_pending = false;
        let metadata = self
            .lmm
            .compiler_artifact
            .glmm_fit_metadata
            .clone()
            .expect("a deferred joint inference always has recorded fit metadata");
        self.record_glmm_inference_artifacts(&metadata);
    }

    /// Produce the deferred joint-Laplace inference artifacts in place, as
    /// the eager path would have recorded them. The Hessian runs on a clone
    /// (or is taken from an existing `&self` inspection), so the fitted
    /// conditional modes, linear predictor and deviance are left exactly as
    /// they are. No-op when nothing is pending.
    pub(crate) fn complete_joint_laplace_inference(&mut self) {
        if !self.joint_inference_pending {
            return;
        }
        let completed = match self.inspection.take() {
            Some(inspection) => inspection.artifact,
            None => {
                let mut probe = self.clone();
                probe.lmm.progress_callback = None;
                probe.issue_deferred_joint_laplace_inference();
                probe.lmm.compiler_artifact
            }
        };
        self.joint_inference_pending = false;
        // The Hessian also completes the certificate's full Newton
        // decrement; copy that evidence back with the inference fields.
        let full_decrement = completed
            .optimizer_certificate
            .as_ref()
            .and_then(|certificate| certificate.stationarity_decrement.as_ref())
            .and_then(|evidence| evidence.full.clone());
        if let Some(evidence) = self
            .lmm
            .compiler_artifact
            .optimizer_certificate
            .as_mut()
            .and_then(|certificate| certificate.stationarity_decrement.as_mut())
        {
            evidence.full = full_decrement;
        }
        self.lmm
            .compiler_artifact
            .model_boundary
            .inference_availability = completed.model_boundary.inference_availability;
        self.lmm.compiler_artifact.fixed_effect_covariance_matrix =
            completed.fixed_effect_covariance_matrix;
        self.lmm.compiler_artifact.fixed_effect_inference_table =
            completed.fixed_effect_inference_table;
    }

    /// Complete every deferred post-fit computation in place. Mutating
    /// paths that record on, or move away from, the fitted state call this
    /// first.
    pub(crate) fn complete_deferred_inspection(&mut self) {
        self.complete_joint_laplace_inference();
        self.complete_pirls_certificate();
    }

    /// Run the post-fit profiled-optimum certificate for profiled fast-PIRLS
    /// fits, store the outcome for prediction-variance gating, and record a
    /// provenance diagnostic either way.
    fn record_pirls_profiled_optimum_certificate(&mut self, metadata: &GlmmFitMetadata) {
        if !matches!(
            metadata.estimation_method.as_str(),
            "fast_pirls_profiled" | "fallback_fast_pirls"
        ) {
            // A joint (or otherwise non-profiled) final fit owns its own
            // certificate evidence: nothing is deferred, and a deferral left
            // by an earlier profiled stage of the same driver is void.
            self.pirls_profiled_optimum_certificate = None;
            self.pirls_certificate_pending = false;
            self.inspection = std::sync::OnceLock::new();
            return;
        }
        // Fit drivers can record metadata more than once for the same final
        // fit (e.g. a joint fallback re-labelling a profiled fit); the
        // certificate and its diagnostic are per-fit, not per-recording.
        if self.pirls_profiled_optimum_certificate.is_some() || self.pirls_certificate_pending {
            return;
        }
        // Defer the finite-difference PIRLS probes (25-40% of a fit's wall
        // time) until the certificate is inspected or a mutating path needs
        // it; the optimizer certificate carries the same deferred marker
        // the LMM path uses, and `complete_pirls_certificate` produces
        // exactly the eager outcome, diagnostic and evidence.
        if let Some(optimizer_certificate) = &mut self.lmm.compiler_artifact.optimizer_certificate {
            optimizer_certificate.mark_derivative_checks_incomplete(IncompleteCheckEvidence::new(
                "derivative_inspection",
                IncompleteCheckStatus::Deferred,
                LinearMixedModel::DEFERRED_DERIVATIVE_EVIDENCE_REASON,
            ));
        }
        self.pirls_certificate_diagnostic_slot = self.lmm.compiler_artifact.diagnostics.len();
        self.pirls_certificate_pending = true;
        self.inspection = std::sync::OnceLock::new();
    }

    /// Produce the deferred profiled-optimum certificate in place: the
    /// probes, the optimizer certificate's derivative evidence, the
    /// provenance diagnostic (at the slot the eager path used) and the
    /// stored outcome. No-op when nothing is pending.
    pub(crate) fn complete_pirls_certificate(&mut self) {
        if !self.pirls_certificate_pending {
            return;
        }
        self.pirls_certificate_pending = false;
        self.inspection = std::sync::OnceLock::new();
        let estimation_method = self
            .lmm
            .compiler_artifact
            .glmm_fit_metadata
            .as_ref()
            .map(|metadata| metadata.estimation_method.clone())
            .unwrap_or_default();
        let slot = self
            .pirls_certificate_diagnostic_slot
            .min(self.lmm.compiler_artifact.diagnostics.len());
        self.issue_pirls_profiled_optimum_certificate(&estimation_method, slot);
    }

    fn issue_pirls_profiled_optimum_certificate(
        &mut self,
        estimation_method: &str,
        diagnostic_slot: usize,
    ) {
        let outcome = self.certify_pirls_profiled_optimum();

        // Reflect the certificate outcome into the optimizer certificate's
        // first-order evidence: a passing profiled-optimum certificate is the
        // recorded gradient evidence for this estimator's own objective, and a
        // skipped/failed one leaves an explicit not-assessed reason instead of
        // a silently absent free_gradient_norm.
        if let Some(optimizer_certificate) = &mut self.lmm.compiler_artifact.optimizer_certificate {
            match &outcome {
                Ok(certificate) => {
                    let boundary_indices = certificate
                        .boundary_theta_indices
                        .iter()
                        .map(|index| index - 1)
                        .collect::<Vec<_>>();
                    let interior_rank = certificate
                        .gradient
                        .len()
                        .saturating_sub(boundary_indices.len());
                    let applied = optimizer_certificate.apply_pirls_profiled_optimum_evidence(
                        &certificate.gradient,
                        &boundary_indices,
                        certificate.min_eigenvalue,
                        certificate.condition_number,
                        interior_rank,
                        PIRLS_PROFILED_CERTIFICATE_GRADIENT_TOLERANCE,
                    );
                    if !applied {
                        optimizer_certificate.mark_derivative_checks_not_assessed(
                            "profiled-optimum certificate passed its gradient/curvature gates, \
                             but the optimizer stop was not acceptable, so first-order evidence \
                             is not recorded on the certificate",
                        );
                    }
                }
                Err(error) => {
                    let reason = format!("profiled-optimum certificate not issued: {error}");
                    let status = match error {
                        ProfiledCertificateError::Skipped(_) => IncompleteCheckStatus::Skipped,
                        _ => IncompleteCheckStatus::Unavailable,
                    };
                    optimizer_certificate.mark_derivative_checks_incomplete(
                        IncompleteCheckEvidence::new(
                            "derivative_inspection",
                            status,
                            reason.clone(),
                        ),
                    );
                    if matches!(error, ProfiledCertificateError::Failed(_)) {
                        // A computed check rejected its predicate. Preserve the
                        // optimizer stop; do not turn this into a skipped check.
                        optimizer_certificate.checks.retain(|check| {
                            !matches!(check,
                            crate::compiler::CertificateCheck::Incomplete { evidence }
                                if evidence.check_name == "derivative_inspection")
                        });
                        optimizer_certificate.checks.push(
                            crate::compiler::CertificateCheck::Failed {
                                code: "profiled_optimum".to_string(),
                                message: reason.clone(),
                            },
                        );
                        optimizer_certificate.evidence.certification_quality =
                            crate::compiler::EvidenceQuality::Failed { reason };
                    }
                }
            }
        }

        let mut diagnostic = Diagnostic::new(
            DiagnosticCode::SupportNote,
            DiagnosticSeverity::Info,
            DiagnosticStage::Certification,
            match &outcome {
                Ok(_) => "Fast-PIRLS profiled optimum certificate issued",
                Err(_) => "Fast-PIRLS profiled optimum certificate not issued",
            },
        );
        diagnostic.payload.insert(
            "glmm_pirls_profiled_optimum_certificate".to_string(),
            serde_json::json!(if outcome.is_ok() {
                "issued"
            } else {
                "not_issued"
            }),
        );
        diagnostic.payload.insert(
            "estimation_method".to_string(),
            serde_json::json!(estimation_method),
        );
        match &outcome {
            Ok(certificate) => {
                diagnostic.payload.insert(
                    "gradient_max_abs".to_string(),
                    serde_json::json!(certificate.gradient_max_abs),
                );
                diagnostic.payload.insert(
                    "min_eigenvalue".to_string(),
                    serde_json::json!(certificate.min_eigenvalue),
                );
                diagnostic.payload.insert(
                    "condition_number".to_string(),
                    serde_json::json!(certificate.condition_number),
                );
                if !certificate.escalated_theta_indices.is_empty() {
                    diagnostic.payload.insert(
                        "escalated_theta_indices".to_string(),
                        serde_json::json!(certificate.escalated_theta_indices),
                    );
                }
                if !certificate.boundary_theta_indices.is_empty() {
                    diagnostic.payload.insert(
                        "boundary_theta_indices".to_string(),
                        serde_json::json!(certificate.boundary_theta_indices),
                    );
                }
            }
            Err(reason) => {
                diagnostic
                    .payload
                    .insert("reason".to_string(), serde_json::json!(reason.to_string()));
            }
        }
        self.lmm
            .compiler_artifact
            .diagnostics
            .insert(diagnostic_slot, diagnostic);
        self.pirls_profiled_optimum_certificate = Some(outcome.map_err(|error| error.to_string()));
    }

    pub(super) fn record_negative_binomial_theta_estimation_metadata(
        &mut self,
        initial_theta: f64,
        final_theta: f64,
        update_iterations: usize,
        converged: bool,
    ) {
        self.inspection = std::sync::OnceLock::new();
        if let Some(metadata) = &mut self.lmm.compiler_artifact.glmm_fit_metadata {
            metadata
                .family_parameters
                .insert("negative_binomial_theta_initial".to_string(), initial_theta);
            metadata.family_parameters.insert(
                "negative_binomial_theta_outer_iterations".to_string(),
                update_iterations as f64,
            );
            metadata.family_parameters.insert(
                "negative_binomial_theta_outer_converged".to_string(),
                if converged { 1.0 } else { 0.0 },
            );
            metadata
                .family_parameters
                .insert("negative_binomial_theta".to_string(), final_theta);
            metadata.family_parameter_sources.insert(
                "negative_binomial_theta".to_string(),
                "estimated".to_string(),
            );
            metadata.family_parameter_sources.insert(
                "negative_binomial_theta_initial".to_string(),
                "method_of_moments_or_caller_start".to_string(),
            );
            metadata.family_parameter_sources.insert(
                "negative_binomial_theta_outer_iterations".to_string(),
                "estimated".to_string(),
            );
            metadata.family_parameter_sources.insert(
                "negative_binomial_theta_outer_converged".to_string(),
                "estimated".to_string(),
            );
        }
    }

    fn record_fast_pirls_parity_scope_diagnostic(&mut self, metadata: &GlmmFitMetadata) {
        if metadata.estimation_method != "fast_pirls_profiled" {
            return;
        }
        let scope = "fast_pirls_not_lme4_joint_parity";
        if self
            .lmm
            .compiler_artifact
            .diagnostics
            .iter()
            .any(|diagnostic| {
                diagnostic.code == DiagnosticCode::SupportNote
                    && diagnostic
                        .payload
                        .get("glmm_parity_scope")
                        .and_then(serde_json::Value::as_str)
                        == Some(scope)
            })
        {
            return;
        }

        let mut diagnostic = Diagnostic::new(
            DiagnosticCode::SupportNote,
            DiagnosticSeverity::Info,
            DiagnosticStage::Certification,
            "Fast-PIRLS GLMM fit is not certified as lme4 joint-Laplace parity",
        )
        .with_suggested_actions(vec![
            "treat this fit as profiled fast-PIRLS evidence, not an lme4 joint-Laplace parity row"
                .to_string(),
            "consult the parity scorecard or downstream mismatch ledger before applying strict lme4 tolerances"
                .to_string(),
        ]);
        diagnostic
            .payload
            .insert("glmm_parity_scope".to_string(), serde_json::json!(scope));
        diagnostic.payload.insert(
            "scorecard_class".to_string(),
            serde_json::json!("documented_divergence"),
        );
        diagnostic.payload.insert(
            "external_engine_parity".to_string(),
            serde_json::json!("not_certified"),
        );
        diagnostic.payload.insert(
            "reference_gate".to_string(),
            serde_json::json!("lme4_joint_laplace"),
        );
        diagnostic.payload.insert(
            "estimation_method".to_string(),
            serde_json::json!(metadata.estimation_method.as_str()),
        );
        diagnostic.payload.insert(
            "objective_definition".to_string(),
            serde_json::json!(metadata.objective_definition.as_str()),
        );
        diagnostic.payload.insert(
            "response_constants".to_string(),
            serde_json::json!(metadata.response_constants.as_str()),
        );
        self.lmm.compiler_artifact.diagnostics.push(diagnostic);
    }

    pub(super) fn refresh_near_unit_random_effect_correlation_diagnostics(&mut self) {
        const NEAR_UNIT_CORR_THRESHOLD: f64 = 0.99;

        let varcorr = self.varcorr();
        let mut diagnostics = Vec::new();
        for component in &varcorr.components {
            for (offset, &corr) in component.correlations.iter().enumerate() {
                if corr.abs() < NEAR_UNIT_CORR_THRESHOLD {
                    continue;
                }
                let (row, col) = lower_triangle_pair(offset);
                let row_name = component
                    .names
                    .get(row)
                    .cloned()
                    .unwrap_or_else(|| format!("basis[{row}]"));
                let col_name = component
                    .names
                    .get(col)
                    .cloned()
                    .unwrap_or_else(|| format!("basis[{col}]"));
                let mut diagnostic = Diagnostic::new(
                    DiagnosticCode::NearUnitRandomEffectCorrelation,
                    DiagnosticSeverity::Warning,
                    DiagnosticStage::Certification,
                    format!(
                        "random-effect correlation for group {} between {} and {} is {:.3}; the fitted covariance is nearly one-dimensional",
                        component.group, col_name, row_name, corr
                    ),
                )
                .with_affected_terms(vec![component.group.clone()])
                .with_suggested_actions(vec![
                    "consider a zero-correlation (`||`) or reduced-rank random-effect structure".to_string(),
                    "treat correlation estimates and Hessian-based standard errors cautiously".to_string(),
                ]);
                diagnostic
                    .payload
                    .insert("group".to_string(), serde_json::json!(component.group));
                diagnostic
                    .payload
                    .insert("correlation".to_string(), serde_json::json!(corr));
                diagnostic.payload.insert(
                    "threshold".to_string(),
                    serde_json::json!(NEAR_UNIT_CORR_THRESHOLD),
                );
                diagnostics.push(diagnostic);
            }
        }

        if diagnostics.is_empty() {
            return;
        }

        self.inspection = std::sync::OnceLock::new();
        self.lmm
            .compiler_artifact
            .diagnostics
            .extend(diagnostics.clone());
        if let Some(certificate) = &mut self.lmm.compiler_artifact.optimizer_certificate {
            certificate.diagnostics.extend(diagnostics);
        }
    }

    pub(super) fn refresh_binomial_separation_diagnostics(&mut self) {
        self.inspection = std::sync::OnceLock::new();
        self.lmm
            .compiler_artifact
            .diagnostics
            .retain(|diagnostic| diagnostic.code != DiagnosticCode::BinomialSeparation);
        if let Some(certificate) = &mut self.lmm.compiler_artifact.optimizer_certificate {
            certificate
                .diagnostics
                .retain(|diagnostic| diagnostic.code != DiagnosticCode::BinomialSeparation);
        }

        let diagnostics = self.conservative_binomial_separation_diagnostics();
        if diagnostics.is_empty() {
            return;
        }

        self.lmm
            .compiler_artifact
            .diagnostics
            .extend(diagnostics.clone());
        if let Some(certificate) = &mut self.lmm.compiler_artifact.optimizer_certificate {
            certificate.diagnostics.extend(diagnostics);
        }
    }

    pub(super) fn conservative_binomial_separation_diagnostics(&self) -> Vec<Diagnostic> {
        if !matches!(self.family, Family::Bernoulli | Family::Binomial)
            || !self.y.iter().all(|value| is_binary_response(*value))
        {
            return Vec::new();
        }

        let mut diagnostics = Vec::new();
        for column_index in 0..self.lmm.feterm.rank {
            let column_name = self
                .lmm
                .feterm
                .cnames
                .get(column_index)
                .cloned()
                .unwrap_or_else(|| format!("fixed_effect[{column_index}]"));
            if is_intercept_column(&column_name) {
                continue;
            }

            let column_values = self.lmm.feterm.x.column(column_index);
            let Some(split) = binary_column_split(column_values.iter().copied()) else {
                continue;
            };

            let low_counts = outcome_counts_for_value(
                column_values.iter().copied(),
                self.y.iter().copied(),
                split.low,
            );
            let high_counts = outcome_counts_for_value(
                column_values.iter().copied(),
                self.y.iter().copied(),
                split.high,
            );

            if let Some(diagnostic) =
                separation_diagnostic_for_side(&column_name, split.low, low_counts, high_counts)
            {
                diagnostics.push(diagnostic);
            }
            if let Some(diagnostic) =
                separation_diagnostic_for_side(&column_name, split.high, high_counts, low_counts)
            {
                diagnostics.push(diagnostic);
            }
        }

        diagnostics
    }
}
