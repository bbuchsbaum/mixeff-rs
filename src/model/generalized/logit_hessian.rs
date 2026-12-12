//! Active-space joint-Laplace Hessian from the analytic canonical-logit score.
//!
//! The score itself is evaluated only after the conditional mode has been
//! re-solved at each displaced point.  Thus this replaces the O(p^2)
//! objective stencil with 2p score probes without changing the profiled
//! Laplace target or borrowing an unfinished conditional mode.

use super::*;

impl GeneralizedLinearMixedModel {
    /// Central differences of the full analytic logit-Laplace score over the
    /// requested active coordinates.  This is deliberately an inference
    /// helper: callers decide eligibility and retain the objective-stencil
    /// fallback when the analytic score is unavailable.
    pub(super) fn finite_difference_joint_logit_score_hessian_for_indices(
        &mut self,
        params: &[f64],
        lower_bounds: &[f64],
        active_indices: &[usize],
        evaluations: &mut usize,
    ) -> std::result::Result<DMatrix<f64>, String> {
        let n = active_indices.len();
        let p = self.beta.len();
        let n_agq = self.lmm.optsum.n_agq;
        let mut center_modes = None;

        let result = (|| {
            if params.len() != p + self.theta.len() {
                return Err(format!(
                    "joint-laplace logit score Hessian parameter vector has length {}, expected {}",
                    params.len(),
                    p + self.theta.len()
                ));
            }

            // The center solve supplies a warm start for every displaced
            // conditional-mode solve.  It also refuses an analytic score at a
            // state whose fitted arrays are not score-ready.
            *evaluations += 1;
            if !self.report_glmm_evaluation(
                FitProgressPhase::JointGlmmInference,
                *evaluations,
                2 * n + 1,
            ) {
                return Err("joint logit-score Hessian probe interrupted".to_string());
            }
            self.joint_glmm_deviance_at_params_for_hessian(params, p, n_agq, None)
                .map_err(|reason| {
                    format!("joint-laplace logit score Hessian center probe: {reason}")
                })?;
            let center_gradient = self.joint_logit_laplace_gradient().map_err(|error| {
                format!("analytic Laplace score unavailable at center: {error}")
            })?;
            if center_gradient.len() != params.len() {
                return Err(format!(
                    "analytic Laplace score has length {}, expected {}",
                    center_gradient.len(),
                    params.len()
                ));
            }
            center_modes = Some(self.u.clone());

            let mut steps = Vec::with_capacity(n);
            for &index in active_indices {
                let value = *params.get(index).ok_or_else(|| {
                    format!(
                        "joint-laplace logit score Hessian active parameter index {} is out of range",
                        index + 1
                    )
                })?;
                let h = glmm_hessian_step(value);
                let lower = lower_bounds
                    .get(index)
                    .copied()
                    .unwrap_or(f64::NEG_INFINITY);
                if lower.is_finite() && value - h <= lower {
                    return Err(format!(
                        "joint-laplace logit score Hessian central difference step for parameter {} would cross its lower bound",
                        index + 1
                    ));
                }
                steps.push(h);
            }

            let mut hessian = DMatrix::zeros(n, n);
            for (column, (&index, &h)) in active_indices.iter().zip(&steps).enumerate() {
                let probe_score = |model: &mut Self,
                                   probe: &[f64],
                                   direction: &str,
                                   evaluations: &mut usize|
                 -> std::result::Result<Vec<f64>, String> {
                    *evaluations += 1;
                    if !model.report_glmm_evaluation(
                        FitProgressPhase::JointGlmmInference,
                        *evaluations,
                        2 * n + 1,
                    ) {
                        return Err("joint logit-score Hessian probe interrupted".to_string());
                    }
                    model
                        .joint_glmm_deviance_at_params_for_hessian(
                            probe,
                            p,
                            n_agq,
                            center_modes.as_deref(),
                        )
                        .map_err(|reason| format!("joint-laplace logit score Hessian {direction} probe for parameter {}: {reason}", index + 1))?;
                    let gradient = model.joint_logit_laplace_gradient().map_err(|error| {
                        format!("analytic Laplace score unavailable at {direction} probe for parameter {}: {error}", index + 1)
                    })?;
                    if gradient.len() != params.len() {
                        return Err(format!(
                            "analytic Laplace score has length {}, expected {}",
                            gradient.len(),
                            params.len()
                        ));
                    }
                    Ok(gradient)
                };

                let mut plus = params.to_vec();
                plus[index] += h;
                let plus_score = probe_score(self, &plus, "plus", evaluations)?;
                let mut minus = params.to_vec();
                minus[index] -= h;
                let minus_score = probe_score(self, &minus, "minus", evaluations)?;
                for (row, &active_row) in active_indices.iter().enumerate() {
                    let value = (plus_score[active_row] - minus_score[active_row]) / (2.0 * h);
                    if !value.is_finite() {
                        return Err(format!(
                            "joint-laplace logit score Hessian has non-finite derivative at active parameters {} and {}",
                            active_row + 1,
                            index + 1
                        ));
                    }
                    hessian[(row, column)] = value;
                }
            }

            // A scalar objective has a symmetric Hessian.  Test the raw
            // directional-score derivatives before symmetrizing; otherwise a
            // noisy or mismatched score could be made to look certifiable.
            let scale = hessian
                .iter()
                .fold(1.0_f64, |max, value| max.max(value.abs()));
            let asymmetry = matrix_max_asymmetry_local(&hessian);
            let tolerance = 1.0e-4 * scale;
            if !asymmetry.is_finite() || asymmetry > tolerance {
                return Err(format!(
                    "joint-laplace logit score Hessian directional asymmetry {asymmetry:.6e} exceeds noise tolerance {tolerance:.6e}"
                ));
            }
            Ok(0.5 * (&hessian + hessian.transpose()))
        })();

        // Whether a score probe succeeds or fails, later inference and RX
        // fallback must start from the fitted optimum rather than its last
        // displaced conditional mode.  Preserve the primary reason, while a
        // failed restoration is itself material if probing had succeeded.
        *evaluations += 1;
        let restore = self.joint_glmm_deviance_at_params_for_hessian(params, p, n_agq, None);
        match (result, restore) {
            (Ok(hessian), Ok(_)) => Ok(hessian),
            (Err(reason), _) => Err(reason),
            (Ok(_), Err(reason)) => Err(format!(
                "joint-laplace logit score Hessian could not restore fitted conditional modes: {reason}"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::parse_formula;
    use crate::model::data::DataFrame;

    #[test]
    fn crossed_logit_score_hessian_matches_objective_hessian_with_boundary_theta_omitted() {
        // Twelve independent fixed columns plus two crossed intercept terms
        // put the score path above its production shape threshold.  One theta
        // remains active and nonzero, so this checks beta--theta mixed
        // derivatives and inverse/SE propagation; the other is held at its
        // lower bound and omitted from both active Hessians.
        let mut data = DataFrame::new();
        let mut y = Vec::new();
        let mut columns = (0..11).map(|_| Vec::new()).collect::<Vec<Vec<f64>>>();
        let mut subject = Vec::new();
        let mut item = Vec::new();
        for observation in 0..96 {
            for (column, values) in columns.iter_mut().enumerate() {
                values.push(
                    ((observation + 1) as f64 * (column + 1) as f64 * 0.173).sin()
                        + ((observation + 3) as f64 * (2 * column + 1) as f64 * 0.071).cos(),
                );
            }
            let subject_level = observation % 8;
            let item_level = (3 * observation + 1) % 9;
            let eta = [-0.9, -0.55, -0.25, 0.0, 0.25, 0.55, 0.8, 1.0][subject_level]
                + [-0.6, -0.4, -0.25, -0.1, 0.0, 0.15, 0.3, 0.45, 0.6][item_level]
                + 0.25 * columns[0][observation];
            let probability = 1.0 / (1.0 + (-eta).exp());
            let quasi_uniform = ((37 * observation + 11) % 101) as f64 / 101.0;
            y.push(f64::from(quasi_uniform < probability));
            subject.push(format!("s{subject_level}"));
            item.push(format!("i{item_level}"));
        }
        data.add_numeric("y", y).unwrap();
        for (column, values) in columns.into_iter().enumerate() {
            let name = format!("x{column}");
            data.add_numeric(&name, values).unwrap();
        }
        data.add_categorical("subject", subject).unwrap();
        data.add_categorical("item", item).unwrap();
        let fixed = (0..11)
            .map(|column| format!("x{column}"))
            .collect::<Vec<_>>()
            .join(" + ");
        let formula = parse_formula(&format!("y ~ {fixed} + (1 | subject) + (1 | item)")).unwrap();
        let mut score_model = GeneralizedLinearMixedModel::new(
            formula.clone(),
            &data,
            Family::Binomial,
            Some(LinkFunction::Logit),
        )
        .unwrap();
        score_model.lmm.optsum.n_agq = 1;
        score_model.fit().unwrap();
        let mut objective_model = score_model.clone();
        objective_model.lmm.optsum.n_agq = 1;

        let mut params = score_model.beta.as_slice().to_vec();
        params.extend_from_slice(&score_model.theta);
        *params.last_mut().unwrap() = 0.0;
        let mut lower = vec![f64::NEG_INFINITY; score_model.beta.len()];
        lower.extend(vec![0.0; score_model.theta.len()]);
        let active = (0..=score_model.beta.len()).collect::<Vec<_>>();
        assert!(score_model.use_logit_score(1));

        let score_hessian = score_model
            .finite_difference_joint_logit_score_hessian_for_indices(
                &params, &lower, &active, &mut 0,
            )
            .unwrap();
        let objective_hessian = objective_model
            .finite_difference_joint_laplace_hessian_for_indices(
                &params, &lower, &active, true, &mut 0,
            )
            .unwrap();

        for row in 0..active.len() {
            for column in 0..active.len() {
                assert!(
                    (score_hessian[(row, column)] - objective_hessian[(row, column)]).abs()
                        < 3.0e-4,
                    "score H[{row},{column}]={}, objective H={}",
                    score_hessian[(row, column)],
                    objective_hessian[(row, column)]
                );
            }
        }

        let score_inverse = score_hessian.clone().try_inverse().unwrap();
        let objective_inverse = objective_hessian.try_inverse().unwrap();
        for index in 0..score_model.beta.len() {
            let score_se = (2.0 * score_inverse[(index, index)]).sqrt();
            let objective_se = (2.0 * objective_inverse[(index, index)]).sqrt();
            assert!(
                (score_se - objective_se).abs() < 2.0e-5,
                "beta {index}: score SE={score_se}, objective SE={objective_se}"
            );
        }
    }
}
