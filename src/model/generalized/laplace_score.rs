//! Exact first derivative of the full Laplace criterion for canonical logit
//! GLMMs.  All contractions are at observed random-effect levels; no `n × q`
//! design or inverse is formed.

use nalgebra::DVector;

use crate::error::{MixedModelError, Result};
use crate::model::traits::{Family, LinkFunction};

use super::GeneralizedLinearMixedModel;

impl GeneralizedLinearMixedModel {
    /// Whether the bounded selected inverse needed by this score fits.
    pub(super) fn valid_logit_score_size(&self) -> bool {
        self.lmm.selected_inverse_gradient_eligible()
    }

    /// Gradient of the full (conditional deviance plus log determinant)
    /// Laplace criterion at a score-certified conditional mode.
    ///
    /// The result is ordered as pivoted fixed effects followed by the LMM's
    /// covariance-factor slots.  It is deliberately limited to the smooth,
    /// canonical binomial-logit surface: a clipped response/link evaluation
    /// has a different derivative from this analytic expression.
    pub(super) fn joint_logit_laplace_gradient(&self) -> Result<Vec<f64>> {
        if !matches!(self.family, Family::Bernoulli | Family::Binomial)
            || self.link != LinkFunction::Logit
        {
            return Err(MixedModelError::InvalidArgument(
                "analytic Laplace score is only available for canonical binomial logit".into(),
            ));
        }
        let n = self.y.len();
        let terms = &self.lmm.reterms;
        let p = self.lmm.feterm.rank;
        if self.beta.len() != p
            || self.eta.len() != n
            || self.mu.len() != n
            || (!self.wt.is_empty() && self.wt.len() != n)
        {
            return Err(MixedModelError::DimensionMismatch(
                "inconsistent fitted logit state".into(),
            ));
        }
        let selected = self.lmm.selected_inverse_for_gradient()?;
        let k = terms.len();
        let mut b_rows = vec![Vec::<f64>::new(); k];
        let mut b_cache = Vec::with_capacity(k);
        let mut h_b_cache = Vec::with_capacity(k);
        for (j, term) in terms.iter().enumerate() {
            b_rows[j].resize(term.vsize, 0.0);
            b_cache.push(vec![0.0; n * term.vsize]);
            h_b_cache.push(vec![0.0; n * term.vsize]);
        }
        let mut r = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut w = vec![0.0; n];
        let mut rhs: Vec<DVector<f64>> = terms
            .iter()
            .map(|term| DVector::zeros(term.n_ranef()))
            .collect();

        // B_i, diag(B H^-1 B'), r and t.  The eligibility checks reject the
        // clamped tails used by the likelihood/working response.
        for obs in 0..n {
            let eta = self.eta[obs];
            let mu = self.mu[obs];
            let weight = self.case_weight(obs);
            if !eta.is_finite()
                || !mu.is_finite()
                || !weight.is_finite()
                || weight < 0.0
                || !(1.0e-12..(1.0 - 1.0e-12)).contains(&mu)
            {
                return Err(MixedModelError::Optimization(
                    "analytic Laplace score unavailable at clipped/non-smooth logit state".into(),
                ));
            }
            let exp_eta = eta.exp();
            let smooth_mu = exp_eta / (1.0 + exp_eta);
            if !smooth_mu.is_finite()
                || (smooth_mu - mu).abs() > 128.0 * f64::EPSILON * mu.abs().max(1.0)
            {
                return Err(MixedModelError::Optimization(
                    "analytic Laplace score requires unclipped logit means".into(),
                ));
            }
            for (j, term) in terms.iter().enumerate() {
                let level = term.refs[obs] as usize;
                for col in 0..term.vsize {
                    let mut value = 0.0;
                    for row in 0..term.vsize {
                        value += term.z[(row, obs)] * term.lambda[(row, col)];
                    }
                    b_rows[j][col] = value;
                    b_cache[j][obs * term.vsize + col] = value;
                }
                debug_assert!(level < term.n_levels());
            }
            let mut diagonal = 0.0;
            for (j, left) in terms.iter().enumerate() {
                let li = left.refs[obs] as usize * left.vsize;
                for (m, right) in terms.iter().enumerate() {
                    let ri = right.refs[obs] as usize * right.vsize;
                    for (a, &left_value) in b_rows[j].iter().enumerate() {
                        let h_b = &mut h_b_cache[j][obs * left.vsize + a];
                        for (b, &right_value) in b_rows[m].iter().enumerate() {
                            let inverse_entry = selected.observed_entry(j, li + a, m, ri + b);
                            diagonal += left_value * inverse_entry * right_value;
                            *h_b += inverse_entry * right_value;
                        }
                    }
                }
            }
            r[obs] = weight * (self.y[obs] - mu);
            w[obs] = weight * mu * (1.0 - mu);
            let actual_working_weight = self.lmm.sqrtwts.get(obs).copied().unwrap_or(1.0).powi(2);
            if (actual_working_weight - w[obs]).abs() > 256.0 * f64::EPSILON * w[obs].abs().max(1.0)
            {
                return Err(MixedModelError::Optimization(
                    "analytic Laplace score unavailable when working logit weights are clipped or stale".into(),
                ));
            }
            t[obs] = diagonal * w[obs] * (1.0 - 2.0 * mu);
            for (j, term) in terms.iter().enumerate() {
                let base = term.refs[obs] as usize * term.vsize;
                for col in 0..term.vsize {
                    rhs[j][base + col] += b_rows[j][col] * t[obs];
                }
            }
        }
        let a = self.solve_random_effect_system(rhs);
        let mut c = vec![0.0; n];
        for obs in 0..n {
            let mut ba = 0.0;
            for (j, term) in terms.iter().enumerate() {
                let level = term.refs[obs] as usize;
                for col in 0..term.vsize {
                    ba += b_cache[j][obs * term.vsize + col] * a[j][(col, level)];
                }
            }
            c[obs] = -2.0 * r[obs] + t[obs] - w[obs] * ba;
        }
        let x = self.lmm.feterm.full_rank_x();
        let mut gradient = Vec::with_capacity(p + self.theta.len());
        for col in 0..p {
            gradient.push((0..n).map(|obs| x[(obs, col)] * c[obs]).sum());
        }

        for (j, term) in terms.iter().enumerate() {
            for &slot in &term.inds {
                let row = slot % term.vsize;
                let col = slot / term.vsize;
                let mut score = 0.0;
                for obs in 0..n {
                    let level = term.refs[obs] as usize;
                    let db = term.z[(row, obs)];
                    let h_b = h_b_cache[j][obs * term.vsize + col];
                    score += db * a[j][(col, level)] * r[obs]
                        + db * self.u[j][(col, level)] * c[obs]
                        + 2.0 * w[obs] * db * h_b;
                }
                gradient.push(score);
            }
        }
        debug_assert_eq!(gradient.len(), p + self.theta.len());
        Ok(gradient)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::parse_formula;
    use crate::model::data::DataFrame;

    #[test]
    fn score_matches_cold_centered_full_laplace_differences_for_weighted_offset_crossing() {
        let mut y = Vec::new();
        let mut x = Vec::new();
        let mut subject = Vec::new();
        let mut item = Vec::new();
        for s in 0..4 {
            for i in 0..5 {
                x.push((i as f64 - 2.0) / 2.0);
                y.push(if (3 * s + 2 * i) % 5 < 2 { 1.0 } else { 0.0 });
                subject.push(format!("s{s}"));
                item.push(format!("i{i}"));
            }
        }
        let mut data = DataFrame::new();
        data.add_numeric("y", y).unwrap();
        data.add_numeric("x", x).unwrap();
        data.add_categorical("subject", subject).unwrap();
        data.add_categorical("item", item).unwrap();
        let mut template = GeneralizedLinearMixedModel::new(
            // The subject slope makes B vary within a level.  A stale
            // last-observation B scratch would therefore corrupt both the
            // fixed-effect score and every subject covariance slot.
            parse_formula("y ~ 1 + x + (1 + x | subject) + (1 | item)").unwrap(),
            &data,
            Family::Bernoulli,
            None,
        )
        .unwrap();
        template.offset = DVector::from_iterator(
            template.y.len(),
            (0..template.y.len()).map(|i| if i % 2 == 0 { 0.13 } else { -0.08 }),
        );
        template.wt = (0..template.y.len())
            .map(|i| 1.0 + (i % 3) as f64)
            .collect();
        let params = vec![-0.31, 0.27, 0.63, 0.12, 0.51, 0.47];
        let p = template.beta.len();
        let objective = |parameters: &[f64]| {
            let mut probe = template.clone();
            probe
                .joint_glmm_deviance_at_params_for_hessian(parameters, p, 1, None)
                .unwrap()
        };
        let mut scored = template.clone();
        scored
            .joint_glmm_deviance_at_params_for_hessian(&params, p, 1, None)
            .unwrap();
        let gradient = scored.joint_logit_laplace_gradient().unwrap();
        for index in 0..params.len() {
            let h = 1.0e-5;
            let mut plus = params.clone();
            let mut minus = params.clone();
            plus[index] += h;
            minus[index] -= h;
            let numeric = (objective(&plus) - objective(&minus)) / (2.0 * h);
            assert!(
                (gradient[index] - numeric).abs() < 2.0e-4,
                "parameter {index}: analytic={} numeric={numeric}",
                gradient[index]
            );
        }
    }
}
