//! PIRLS working-response and exponential-family numerics helpers.
//!
//! Moved verbatim from the former single-file `generalized.rs` during the
//! module split (bd-01KWG1BKEWB91RXAXC0350SFMK). No logic changes.

use super::*;

#[derive(Debug, Clone, Copy)]
pub(crate) struct BinaryColumnSplit {
    pub(crate) low: f64,
    pub(crate) high: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct OutcomeCounts {
    n: usize,
    successes: usize,
    failures: usize,
}

/// Per-observation response constants for the retained-constant GLMM
/// objective, with the response, prior weights and family they were built
/// from (the cache key; see `GeneralizedLinearMixedModel::response_log_constants`).
#[derive(Debug, Clone)]
pub(super) struct ResponseLogConstants {
    family: Family,
    y: Vec<f64>,
    wt: Vec<f64>,
    values: Vec<f64>,
}

impl ResponseLogConstants {
    /// Bitwise match on the key: any change to a response value or weight
    /// (including a NaN payload or a signed zero) invalidates the cache.
    fn matches(&self, family: Family, y: &[f64], wt: &[f64]) -> bool {
        #[cfg(test)]
        RESPONSE_LOG_CONSTANT_KEY_CHECKS.with(|count| count.set(count.get() + 1));
        fn same_bits(a: &[f64], b: &[f64]) -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        }
        self.family == family && same_bits(&self.y, y) && same_bits(&self.wt, wt)
    }
}

#[cfg(test)]
thread_local! {
    /// Number of O(n) cache-key comparisons (`ResponseLogConstants::matches`)
    /// on this thread; tests use it to pin one check per objective evaluation.
    pub(super) static RESPONSE_LOG_CONSTANT_KEY_CHECKS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Solve `D x = rhs` in place for a diagonal triangular factor `D`: the
/// dense forward/back substitutions reduce to this when every off-diagonal
/// entry is an exact zero.
/// `L[j,j] x = rhs` (or `L[j,j]' x = rhs` when `transpose`) in place, for
/// any diagonal-block storage, without densifying it.
///
/// The accumulation order per element is that of the dense
/// `solve_dense_lower_against_rhs` / `solve_dense_upper_from_lower_transpose_against_rhs`
/// on the densified block (whose off-block entries are exact zeros), so
/// the solution is unchanged; the old route materialized a `q × q` dense
/// copy of the block twice per PIRLS iteration.
fn solve_l_diagonal_block_against_rhs(block: &MatrixBlock, rhs: &mut [f64], transpose: bool) {
    match block {
        MatrixBlock::Diagonal(diag) => solve_diagonal_against_rhs(diag.as_slice(), rhs),
        MatrixBlock::Dense(l) => {
            if transpose {
                solve_dense_upper_from_lower_transpose_against_rhs(l, rhs);
            } else {
                solve_dense_lower_columnwise(l, rhs);
            }
        }
        MatrixBlock::BlockDiagonal(blocks) => {
            let mut offset = 0;
            for l in blocks {
                let s = l.nrows();
                let part = &mut rhs[offset..offset + s];
                if transpose {
                    solve_dense_upper_from_lower_transpose_against_rhs(l, part);
                } else {
                    solve_dense_lower_columnwise(l, part);
                }
                offset += s;
            }
        }
        MatrixBlock::Sparse(_) => {
            let dense = block.as_dense();
            if transpose {
                solve_dense_upper_from_lower_transpose_against_rhs(&dense, rhs);
            } else {
                solve_dense_lower_columnwise(&dense, rhs);
            }
        }
    }
}

/// Column-oriented forward substitution `L x = rhs`. Element `i`
/// accumulates `rhs[i] - l[i,0] x[0] - l[i,1] x[1] - ...` in the same order
/// as the row-oriented `solve_dense_lower_against_rhs`, so the result is
/// bit-identical, but `L` is walked down its (contiguous) columns.
fn solve_dense_lower_columnwise(l: &DMatrix<f64>, rhs: &mut [f64]) {
    let n = rhs.len();
    debug_assert_eq!(l.nrows(), n);
    let data = l.as_slice();
    for j in 0..n {
        let col = &data[j * n..(j + 1) * n];
        let x_j = rhs[j] / col[j];
        rhs[j] = x_j;
        for (value, &l_ij) in rhs[j + 1..].iter_mut().zip(&col[j + 1..]) {
            *value -= l_ij * x_j;
        }
    }
}

fn solve_diagonal_against_rhs(diag: &[f64], rhs: &mut [f64]) {
    debug_assert_eq!(diag.len(), rhs.len());
    for (value, &d) in rhs.iter_mut().zip(diag) {
        *value /= d;
    }
}

pub(crate) fn is_binary_response(value: f64) -> bool {
    (value - 0.0).abs() < 1e-12 || (value - 1.0).abs() < 1e-12
}

pub(crate) fn is_nonnegative_integer_response(value: f64) -> bool {
    value >= 0.0 && (value - value.round()).abs() < 1e-12
}

pub(crate) fn is_intercept_column(name: &str) -> bool {
    matches!(name, "1" | "(Intercept)" | "Intercept" | "intercept")
}

pub(crate) fn random_effect_term_label(reterm: &ReMat) -> String {
    let columns = reterm
        .cnames
        .iter()
        .map(|name| {
            if is_intercept_column(name) {
                "1"
            } else {
                name.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join(" + ");
    format!("({columns} | {})", reterm.grouping_name)
}

pub(crate) fn binary_column_split(values: impl Iterator<Item = f64>) -> Option<BinaryColumnSplit> {
    let mut unique = Vec::new();
    for value in values {
        if !value.is_finite() {
            return None;
        }
        if unique
            .iter()
            .all(|seen: &f64| (value - *seen).abs() > 1e-12)
        {
            unique.push(value);
            if unique.len() > 2 {
                return None;
            }
        }
    }
    if unique.len() != 2 {
        return None;
    }
    unique.sort_by(|a, b| a.total_cmp(b));
    Some(BinaryColumnSplit {
        low: unique[0],
        high: unique[1],
    })
}

pub(crate) fn outcome_counts_for_value(
    values: impl Iterator<Item = f64>,
    y: impl Iterator<Item = f64>,
    target: f64,
) -> OutcomeCounts {
    let mut counts = OutcomeCounts {
        n: 0,
        successes: 0,
        failures: 0,
    };
    for (value, response) in values.zip(y) {
        if (value - target).abs() <= 1e-12 {
            counts.n += 1;
            if response > 0.5 {
                counts.successes += 1;
            } else {
                counts.failures += 1;
            }
        }
    }
    counts
}

pub(crate) fn separation_diagnostic_for_side(
    column_name: &str,
    value: f64,
    side: OutcomeCounts,
    complement: OutcomeCounts,
) -> Option<Diagnostic> {
    if side.n == 0
        || complement.n == 0
        || !side_is_pure(side)
        || !complement_has_opposite(side, complement)
    {
        return None;
    }

    let outcome = if side.successes == side.n { 1 } else { 0 };
    let kind = if side_is_pure(complement) {
        "complete_fixed_effect"
    } else {
        "quasi_complete_fixed_effect"
    };
    let rows = if side.n == 1 { "row" } else { "rows" };
    let value_label = format_column_value(value);
    let mut diagnostic = Diagnostic::new(
        DiagnosticCode::BinomialSeparation,
        DiagnosticSeverity::Warning,
        DiagnosticStage::Certification,
        format!(
            "Possible separation in binomial model: `{column_name} = {value_label}` occurs in {} {rows}, and all such rows have y = {outcome}. The coefficient for `{column_name}` may be unbounded; standard errors, Wald tests, and p-values for this term are unreliable.",
            side.n
        ),
    )
    .with_affected_terms(vec![column_name.to_string()])
    .with_suggested_actions(vec![
        "inspect the corresponding rows or levels for sparse outcome support".to_string(),
        "consider removing or combining rare predictors, or use penalized/Bayesian logistic mixed modeling".to_string(),
        "report inference for this term as unreliable if the model is retained".to_string(),
    ]);
    diagnostic
        .payload
        .insert("term".to_string(), serde_json::json!(column_name));
    diagnostic
        .payload
        .insert("value".to_string(), serde_json::json!(value));
    diagnostic
        .payload
        .insert("n_at_value".to_string(), serde_json::json!(side.n));
    diagnostic.payload.insert(
        "successes_at_value".to_string(),
        serde_json::json!(side.successes),
    );
    diagnostic.payload.insert(
        "failures_at_value".to_string(),
        serde_json::json!(side.failures),
    );
    diagnostic.payload.insert(
        "complement_successes".to_string(),
        serde_json::json!(complement.successes),
    );
    diagnostic.payload.insert(
        "complement_failures".to_string(),
        serde_json::json!(complement.failures),
    );
    diagnostic
        .payload
        .insert("separation_kind".to_string(), serde_json::json!(kind));
    Some(diagnostic)
}

pub(crate) fn side_is_pure(counts: OutcomeCounts) -> bool {
    counts.n > 0 && (counts.successes == counts.n || counts.failures == counts.n)
}

pub(crate) fn complement_has_opposite(side: OutcomeCounts, complement: OutcomeCounts) -> bool {
    if side.successes == side.n {
        complement.failures > 0
    } else {
        complement.successes > 0
    }
}

pub(crate) fn format_column_value(value: f64) -> String {
    if (value.round() - value).abs() < 1e-12 {
        format!("{value:.0}")
    } else {
        format!("{value:.6}")
    }
}

#[cfg(test)]
pub(crate) fn pirls_working_observation(
    family: Family,
    link: LinkFunction,
    y: f64,
    eta: f64,
    mu: f64,
    case_weight: f64,
) -> (f64, f64) {
    pirls_working_observation_with_family_parameters(family, link, None, y, eta, mu, case_weight)
}

pub(crate) fn pirls_working_observation_with_family_parameters(
    family: Family,
    link: LinkFunction,
    negative_binomial_theta: Option<f64>,
    y: f64,
    eta: f64,
    mu: f64,
    case_weight: f64,
) -> (f64, f64) {
    let (working_mu, eta_for_derivative) = bounded_pirls_mean_and_eta(family, link, mu, eta);
    let dmu_deta = link.mu_eta(eta_for_derivative);
    let var_mu = glmm_variance(family, working_mu, negative_binomial_theta);
    let weight = if dmu_deta.is_finite() && var_mu.is_finite() && var_mu > 0.0 {
        case_weight * dmu_deta * dmu_deta / var_mu
    } else {
        0.0
    };
    let resid = if !dmu_deta.is_finite() || dmu_deta.abs() < 1e-15 {
        0.0
    } else {
        (y - working_mu) / dmu_deta
    };
    (weight.max(0.0).sqrt(), eta + resid)
}

#[cfg(test)]
pub(crate) fn pirls_working_observation_with_offset(
    family: Family,
    link: LinkFunction,
    y: f64,
    eta: f64,
    mu: f64,
    case_weight: f64,
    offset: f64,
) -> (f64, f64) {
    let (sqrt_weight, working_response) =
        pirls_working_observation(family, link, y, eta, mu, case_weight);
    (sqrt_weight, working_response - offset)
}

pub(crate) fn pirls_working_observation_with_offset_and_family_parameters(
    family: Family,
    link: LinkFunction,
    negative_binomial_theta: Option<f64>,
    y: f64,
    eta: f64,
    mu: f64,
    case_weight: f64,
    offset: f64,
) -> (f64, f64) {
    let (sqrt_weight, working_response) = pirls_working_observation_with_family_parameters(
        family,
        link,
        negative_binomial_theta,
        y,
        eta,
        mu,
        case_weight,
    );
    (sqrt_weight, working_response - offset)
}

pub(crate) fn bounded_pirls_mean_and_eta(
    family: Family,
    link: LinkFunction,
    mu: f64,
    eta: f64,
) -> (f64, f64) {
    const BOUNDED_MEAN_EPS: f64 = 1e-15;
    const LOG_LINK_ETA_BOUND: f64 = 30.0;
    if matches!(family, Family::Bernoulli | Family::Binomial) {
        let bounded_mu = mu.clamp(BOUNDED_MEAN_EPS, 1.0 - BOUNDED_MEAN_EPS);
        (bounded_mu, link.link(bounded_mu))
    } else if matches!(family, Family::Poisson | Family::NegativeBinomial) {
        match link {
            LinkFunction::Log => {
                let bounded_eta = eta.clamp(-LOG_LINK_ETA_BOUND, LOG_LINK_ETA_BOUND);
                (bounded_eta.exp(), bounded_eta)
            }
            LinkFunction::Sqrt => {
                let bounded_mu = mu.max(BOUNDED_MEAN_EPS);
                let min_eta = bounded_mu.sqrt();
                let bounded_eta = if eta.abs() < min_eta {
                    if eta.is_sign_negative() {
                        -min_eta
                    } else {
                        min_eta
                    }
                } else {
                    eta
                };
                (bounded_eta * bounded_eta, bounded_eta)
            }
            _ => (mu, eta),
        }
    } else {
        (mu, eta)
    }
}

pub(crate) fn glmm_variance(family: Family, mu: f64, negative_binomial_theta: Option<f64>) -> f64 {
    match family {
        Family::NegativeBinomial => {
            let theta = negative_binomial_theta
                .unwrap_or(1.0)
                .max(f64::MIN_POSITIVE);
            mu + mu * mu / theta
        }
        _ => family.variance(mu),
    }
}

pub(crate) const NEGATIVE_BINOMIAL_THETA_MIN: f64 = 1.0e-8;

pub(crate) const NEGATIVE_BINOMIAL_THETA_MAX: f64 = 1.0e8;

pub(crate) const NEGATIVE_BINOMIAL_THETA_MAX_ITERS: usize = 8;

pub(crate) const NEGATIVE_BINOMIAL_THETA_TOL: f64 = 1.0e-5;

pub(crate) fn clamp_negative_binomial_theta(theta: f64) -> f64 {
    theta.clamp(NEGATIVE_BINOMIAL_THETA_MIN, NEGATIVE_BINOMIAL_THETA_MAX)
}

pub(crate) fn negative_binomial_deviance_component(y: f64, mu: f64, theta: f64) -> f64 {
    let mu = mu.max(f64::MIN_POSITIVE);
    let theta = theta.max(f64::MIN_POSITIVE);
    let first = if y == 0.0 { 0.0 } else { y * (y / mu).ln() };
    // At large shape the ratio rounds close to one, and multiplying its
    // logarithm by shape amplifies that rounding into conditional-objective
    // noise. Form the small relative difference before taking log1p.
    let relative_difference = (y - mu) / (mu + theta);
    let log_ratio = if relative_difference.abs() < 0.5 {
        relative_difference.ln_1p()
    } else {
        ((y + theta) / (mu + theta)).ln()
    };
    let second = (y + theta) * log_ratio;
    2.0 * (first - second)
}

pub(crate) fn negative_binomial_loglik_observation(y: f64, mu: f64, theta: f64) -> f64 {
    let mu = mu.max(f64::MIN_POSITIVE);
    let theta = theta.max(f64::MIN_POSITIVE);
    ln_gamma(y + theta) - ln_gamma(theta) - ln_gamma(y + 1.0)
        + theta * (theta / (theta + mu)).ln()
        + if y == 0.0 {
            0.0
        } else {
            y * (mu / (theta + mu)).ln()
        }
}

pub(crate) fn negative_binomial_theta_moment_start(y: &[f64], weights: Option<&[f64]>) -> f64 {
    let (sum_w, mean_num) =
        y.iter()
            .enumerate()
            .fold((0.0, 0.0), |(sum_w, mean_num), (idx, &value)| {
                let weight = weights
                    .and_then(|weights| weights.get(idx).copied())
                    .unwrap_or(1.0);
                (sum_w + weight, mean_num + weight * value)
            });
    if sum_w <= 0.0 {
        return 1.0;
    }
    let mean = mean_num / sum_w;
    let variance = y.iter().enumerate().fold(0.0, |acc, (idx, &value)| {
        let weight = weights
            .and_then(|weights| weights.get(idx).copied())
            .unwrap_or(1.0);
        acc + weight * (value - mean).powi(2)
    }) / sum_w.max(1.0);

    if variance > mean && mean > 0.0 {
        clamp_negative_binomial_theta(mean * mean / (variance - mean))
    } else {
        NEGATIVE_BINOMIAL_THETA_MAX.sqrt()
    }
}

pub(crate) fn estimate_negative_binomial_theta_conditional(
    y: &[f64],
    mu: &[f64],
    weights: Option<&[f64]>,
) -> f64 {
    if y.len() != mu.len() || y.is_empty() {
        return 1.0;
    }
    let log_min = NEGATIVE_BINOMIAL_THETA_MIN.ln();
    let log_max = NEGATIVE_BINOMIAL_THETA_MAX.ln();
    let weighted_loglik = |log_theta: f64| -> f64 {
        let theta = log_theta.exp();
        let mut total = 0.0;
        for (idx, (&y_i, &mu_i)) in y.iter().zip(mu.iter()).enumerate() {
            let weight = weights
                .and_then(|weights| weights.get(idx).copied())
                .unwrap_or(1.0);
            if !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            let contribution = negative_binomial_loglik_observation(y_i, mu_i, theta);
            if !contribution.is_finite() {
                return f64::NEG_INFINITY;
            }
            total += weight * contribution;
        }
        total
    };

    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut a = log_min;
    let mut b = log_max;
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = weighted_loglik(c);
    let mut fd = weighted_loglik(d);

    for _ in 0..96 {
        if (b - a).abs() <= 1.0e-8 {
            break;
        }
        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = weighted_loglik(d);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = weighted_loglik(c);
        }
    }

    let mut candidates = vec![a, b, c, d];
    let moment = negative_binomial_theta_moment_start(y, weights);
    candidates.push(moment.ln());
    candidates
        .into_iter()
        .filter(|value| value.is_finite())
        .max_by(|left, right| weighted_loglik(*left).total_cmp(&weighted_loglik(*right)))
        .map(|log_theta| clamp_negative_binomial_theta(log_theta.exp()))
        .unwrap_or(moment)
}

pub(crate) fn relative_theta_change(old: f64, new: f64) -> f64 {
    if !old.is_finite() || !new.is_finite() {
        return f64::INFINITY;
    }
    (new - old).abs() / old.abs().max(1.0)
}

pub(crate) fn pirls_converged(obj: f64, accepted_obj: f64, tol: f64) -> bool {
    (obj - accepted_obj).abs() < tol
}

pub(crate) fn validate_case_weights(weights: &[f64], n_obs: usize) -> Result<()> {
    if weights.len() != n_obs {
        return Err(MixedModelError::InvalidArgument(format!(
            "case weights length ({}) does not match number of observations ({n_obs})",
            weights.len()
        )));
    }
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w <= 0.0 {
            return Err(MixedModelError::InvalidArgument(format!(
                "case weight at index {i} must be finite and positive (got {w})"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_offset(offset: &[f64], n_obs: usize) -> Result<()> {
    if offset.len() != n_obs {
        return Err(MixedModelError::InvalidArgument(format!(
            "offset length ({}) does not match number of observations ({n_obs})",
            offset.len()
        )));
    }
    for (idx, &value) in offset.iter().enumerate() {
        if !value.is_finite() {
            return Err(MixedModelError::InvalidArgument(format!(
                "offset at index {idx} must be finite (got {value})"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_supported_glmm_family_link(
    family: Family,
    link: LinkFunction,
) -> Result<()> {
    let supported = match family {
        Family::Bernoulli | Family::Binomial => {
            matches!(
                link,
                LinkFunction::Logit | LinkFunction::Probit | LinkFunction::Cloglog
            )
        }
        Family::Poisson => matches!(link, LinkFunction::Log | LinkFunction::Sqrt),
        Family::NegativeBinomial => matches!(link, LinkFunction::Log),
        // Dispersion-family GLMMs predate this explicit binary/Poisson support
        // matrix; keep their existing sensible links while preserving the
        // Normal+Identity LMM redirect above.
        Family::Gamma | Family::InverseGaussian => {
            matches!(link, LinkFunction::Log | LinkFunction::Inverse)
        }
        Family::Normal => matches!(
            link,
            LinkFunction::Log | LinkFunction::Inverse | LinkFunction::Sqrt
        ),
    };
    if supported {
        Ok(())
    } else {
        Err(MixedModelError::UnsupportedFamilyLink {
            family: family_label(family).to_string(),
            link: link_label(link).to_string(),
        })
    }
}

pub(crate) fn validate_negative_binomial_theta_request(
    family: Family,
    theta: Option<f64>,
    estimate_theta: bool,
) -> Result<()> {
    match (family, theta, estimate_theta) {
        (Family::NegativeBinomial, Some(theta), _) if theta.is_finite() && theta > 0.0 => Ok(()),
        (Family::NegativeBinomial, Some(theta), true) => Err(MixedModelError::InvalidArgument(
            format!("negative-binomial theta start must be positive and finite (got {theta})"),
        )),
        (Family::NegativeBinomial, Some(theta), false) => Err(MixedModelError::InvalidArgument(
            format!("negative-binomial fixed theta must be positive and finite (got {theta})"),
        )),
        (Family::NegativeBinomial, None, true) => Ok(()),
        (Family::NegativeBinomial, None, false) => Err(MixedModelError::InvalidArgument(
            "negative-binomial GLMM requires a positive fixed theta, or explicit theta \
             estimation via GeneralizedLinearMixedModel::new_negative_binomial_estimated(...) \
             / GeneralizedLinearMixedModelBuilder::estimate_negative_binomial_theta(...); use \
             GeneralizedLinearMixedModel::new_negative_binomial(...) or \
             GeneralizedLinearMixedModelBuilder::negative_binomial_theta(...) for fixed theta"
                .to_string(),
        )),
        (_, Some(_), _) | (_, None, true) => Err(MixedModelError::InvalidArgument(
            "negative-binomial theta options can only be supplied with Family::NegativeBinomial"
                .to_string(),
        )),
        (_, None, false) => Ok(()),
    }
}

pub(crate) fn initialize_negative_binomial_theta(
    family: Family,
    theta: Option<f64>,
    estimate_theta: bool,
    response: Option<&[f64]>,
) -> Result<Option<f64>> {
    if family != Family::NegativeBinomial {
        return Ok(None);
    }
    if let Some(theta) = theta {
        return Ok(Some(clamp_negative_binomial_theta(theta)));
    }
    if estimate_theta {
        let y = response.ok_or_else(|| {
            MixedModelError::InvalidArgument(
                "negative-binomial theta estimation requires a numeric response".to_string(),
            )
        })?;
        return Ok(Some(negative_binomial_theta_moment_start(y, None)));
    }
    Err(MixedModelError::InvalidArgument(
        "negative-binomial GLMM requires a positive fixed theta".to_string(),
    ))
}

pub(crate) fn validate_glmm_response_domain(
    family: Family,
    link: LinkFunction,
    y: &[f64],
) -> Result<()> {
    for (idx, &value) in y.iter().enumerate() {
        if !value.is_finite() {
            return Err(MixedModelError::InvalidArgument(format!(
                "response at index {idx} must be finite for GLMM construction (got {value})"
            )));
        }
        if family == Family::Bernoulli && !is_binary_response(value) {
            return Err(MixedModelError::InvalidArgument(format!(
                "bernoulli GLMM response must be exactly 0 or 1; index {idx} has {value}"
            )));
        }
        // The binomial deviance, likelihood and simulator all work on the
        // proportion scale (successes / trials, with trials as prior
        // weights); a count above 1 would make log(1 - y) NaN and the fit
        // return non-finite estimates instead of an error.
        if family == Family::Binomial && !(0.0..=1.0).contains(&value) {
            return Err(MixedModelError::InvalidArgument(format!(
                "binomial GLMM response must be a proportion in [0, 1] (successes / trials, with the trial counts passed as weights); index {idx} has {value}"
            )));
        }
        if family == Family::Poisson && value < 0.0 {
            return Err(MixedModelError::InvalidArgument(format!(
                "poisson GLMM response must be non-negative; index {idx} has {value}"
            )));
        }
        if family == Family::NegativeBinomial && !is_nonnegative_integer_response(value) {
            return Err(MixedModelError::InvalidArgument(format!(
                "negative-binomial GLMM response must be a non-negative integer count; index {idx} has {value}"
            )));
        }
        if matches!(family, Family::Gamma | Family::InverseGaussian) && value <= 0.0 {
            return Err(MixedModelError::InvalidArgument(format!(
                "{} GLMM response must be strictly positive; index {idx} has {value}",
                family_label(family)
            )));
        }
        if family == Family::Normal && link == LinkFunction::Sqrt && value < 0.0 {
            return Err(MixedModelError::InvalidArgument(format!(
                "gaussian GLMM with sqrt link requires non-negative responses; index {idx} has {value}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn initial_response_mean(
    family: Family,
    y: &DVector<f64>,
    weights: &[f64],
) -> Option<f64> {
    if y.is_empty() {
        return None;
    }
    let mut weighted_sum = 0.0;
    let mut weight_sum = 0.0;
    for (idx, value) in y.iter().enumerate() {
        let weight = weights.get(idx).copied().unwrap_or(1.0);
        weighted_sum += weight * value;
        weight_sum += weight;
    }
    if weight_sum <= 0.0 {
        return None;
    }
    let mean = weighted_sum / weight_sum;
    Some(match family {
        Family::Bernoulli | Family::Binomial => mean.clamp(1e-6, 1.0 - 1e-6),
        Family::Poisson | Family::NegativeBinomial | Family::Gamma | Family::InverseGaussian => {
            mean.max(1e-6)
        }
        Family::Normal => mean.max(0.0),
    })
}

pub(crate) fn initial_mean_for_link(family: Family, mean: f64) -> f64 {
    match family {
        Family::Bernoulli | Family::Binomial => mean.clamp(1e-6, 1.0 - 1e-6),
        Family::Poisson | Family::NegativeBinomial | Family::Gamma | Family::InverseGaussian => {
            mean.max(1e-6)
        }
        Family::Normal => mean.max(0.0),
    }
}

pub(crate) fn family_label(family: Family) -> &'static str {
    match family {
        Family::Normal => "gaussian",
        Family::Bernoulli => "bernoulli",
        Family::Binomial => "binomial",
        Family::Poisson => "poisson",
        Family::NegativeBinomial => "negative_binomial",
        Family::Gamma => "gamma",
        Family::InverseGaussian => "inverse_gaussian",
    }
}

pub(crate) fn link_label(link: LinkFunction) -> &'static str {
    match link {
        LinkFunction::Identity => "identity",
        LinkFunction::Log => "log",
        LinkFunction::Logit => "logit",
        LinkFunction::Probit => "probit",
        LinkFunction::Cloglog => "cloglog",
        LinkFunction::Inverse => "inverse",
        LinkFunction::Sqrt => "sqrt",
    }
}

impl GeneralizedLinearMixedModel {
    /// PIRLS: Penalized Iteratively Reweighted Least Squares.
    ///
    /// Updates β and u until convergence. The working response and weights
    /// are derived from the current μ = g⁻¹(Xβ + Zb).
    ///
    /// * `vary_beta` – if false, β is held fixed and only u is updated
    ///
    /// Returns `Ok(true)` if PIRLS reached its convergence tolerance within
    /// the iteration budget, `Ok(false)` if it exhausted the budget without
    /// converging (the conditional modes are the best seen but unverified).
    /// The non-converged case is deliberately *not* an `Err`: callers decide
    /// how to surface it (the final fit records a diagnostic; interior
    /// optimizer probes tolerate it). `Err` is reserved for hard linear-
    /// algebra/state failures.
    pub fn pirls(&mut self, vary_beta: bool, verbose: bool) -> Result<bool> {
        // A caller-driven PIRLS moves the fitted modes; deferred post-fit
        // evidence must be produced from the fitted state first.
        self.complete_deferred_inspection();
        let max_iter = if vary_beta {
            GLMM_PIRLS_MAX_ITER
        } else {
            GLMM_HESSIAN_PIRLS_MAX_ITER
        };
        self.pirls_with_options(vary_beta, verbose, max_iter, true)
    }

    fn pirls_with_options(
        &mut self,
        vary_beta: bool,
        verbose: bool,
        max_iter: usize,
        reset_modes: bool,
    ) -> Result<bool> {
        let result = self.pirls_profiling_dispersion(vary_beta, verbose, max_iter, reset_modes);
        // Fixed-β iterations update only the RE rows of the LMM's A/L (they
        // are all the conditional-mode solve and the Laplace log-determinant
        // read). The `[X|y]` rows are brought back in line with the final
        // weights before PIRLS returns — on every exit path — so no reader
        // outside PIRLS (β, vcov, the deferred joint Hessian, refits,
        // prediction) ever sees them stale. The refresh is bit-identical to
        // having rebuilt them on the last iteration.
        // After a failed solve the RE rows of L may be a broken partial
        // factor; extending it would clear the stale flags on garbage, so the
        // flags stay set and the next full `update_l` rebuilds everything.
        let converged = result?;
        self.lmm.refresh_stale_fe_blocks()?;
        Ok(converged)
    }

    pub(super) fn pirls_iterations(
        &mut self,
        vary_beta: bool,
        verbose: bool,
        max_iter: usize,
        reset_modes: bool,
    ) -> Result<bool> {
        // The profiled fast path retains its Laplace-based halving rule.
        // With beta fixed, solve the conditional penalized likelihood only:
        // the Laplace determinant belongs to the outer objective, evaluated
        // after the conditional modes and their weights have converged.
        let tol = self.pirls_tolerance_override.unwrap_or(1.0e-5);
        let max_halvings = 10;

        let n = self.y.len();

        // Reset the conditional modes when callers need deterministic probe
        // values instead of path-dependent warm starts.
        if reset_modes {
            for u in self.u.iter_mut() {
                u.fill(0.0);
            }
        }
        // (`update_eta_given_fixed` recomputes b = Λu in place.)
        // With β held fixed, `offset + Xβ` is the same vector on every
        // η update of this solve; form it once.
        let fixed_eta = (!vary_beta).then(|| self.fixed_linear_predictor());
        self.update_eta_given_fixed(fixed_eta.as_ref());

        // Save the initial accepted state for halving. The 1.0001 slack is
        // only an acceptance bound for the first step-halving loop; convergence
        // is compared with the uninflated accepted objective.
        let mut u_prev: Vec<DMatrix<f64>> = self.u.clone();
        assert_eq!(
            self.u.len(),
            u_prev.len(),
            "PIRLS current and previous random-effect blocks must stay aligned"
        );
        let mut beta_prev = self.beta.clone();
        let mut obj0 = if vary_beta {
            self.laplace_objective()
        } else {
            self.conditional_objective()
        };
        let mut halving_bound = if vary_beta {
            obj0 * 1.0001
        } else {
            obj0 + 64.0 * f64::EPSILON * obj0.abs().max(1.0)
        };

        let mut sqrtwts = vec![0.0f64; n];
        let mut working_y = vec![0.0f64; n];
        let mut score_buf: Vec<DMatrix<f64>> = Vec::new();
        // The data part of the score carries 1/φ; keep the stopping rule on
        // the φ = 1 scale so a small dispersion does not demand a score below
        // rounding error.
        let score_tol = 1e-8 * self.pirls_phi().recip().max(1.0);
        // Near the conditional mode a Newton step lowers the criterion by
        // about score²/2 — far below the rounding error of the criterion, a
        // sum over every observation. There the objective comparison is a
        // coin toss decided by the platform's rounding (FMA contraction,
        // libm `ln`/`exp`), and rejecting the step leaves the solve stalled
        // above `score_tol`. A step whose criterion stays within this
        // rounding band of the accepted one is therefore judged by the
        // score it is driving to zero instead.
        let n_criterion_terms = (n + self.u.iter().map(|u| u.len()).sum::<usize>()) as f64;
        let criterion_rounding = 64.0 * f64::EPSILON * n_criterion_terms.sqrt();

        // Whether PIRLS reached its convergence tolerance within `max_iter`.
        // Returned to the caller so a non-converged conditional-mode solve is
        // *observable* rather than silently accepted (audit 03·H1). We do not
        // hard-error inside the loop: the outer optimizer legitimately probes
        // near the variance-component boundary where an interior step may
        // exhaust halving, and turning that into an error perturbs the
        // soft-barrier search away from valid boundary fits.
        let mut converged = false;
        let progress_callback = self.lmm.progress_callback.clone();
        let total_iterations = max_iter.max(1);
        let mut last_progress = 0usize;
        // A fixed-β score-certified iteration has just rebuilt the working
        // state at the final modes.  Retain that fact so the post-loop
        // finalization does not perform the identical rebuild and score
        // evaluation again.  Every other exit can leave `u` or the working
        // state changed after the last rebuild, and must still finalize.
        let mut fixed_beta_final_working_state = false;

        for iter in 0..total_iterations {
            if let Some(callback) = &progress_callback {
                callback.report_if_due(
                    FitProgressPhase::Pirls,
                    iter + 1,
                    Some(total_iterations),
                    &mut last_progress,
                )?;
            }
            self.update_pirls_working_state(vary_beta, &mut sqrtwts, &mut working_y)?;
            let accepted_score = if vary_beta {
                f64::INFINITY
            } else {
                self.conditional_mode_score_max_abs_with(&mut score_buf)
            };
            if accepted_score <= score_tol {
                converged = true;
                fixed_beta_final_working_state = !vary_beta;
                break;
            }

            // --- Propose new β / u from the LMM solution ---
            let new_u = if vary_beta {
                self.beta = self.lmm.beta();
                self.lmm.ranef_u()
            } else {
                self.ranef_u_given_beta(&self.beta)
            };
            for (u, new_u) in self.u.iter_mut().zip(&new_u) {
                u.copy_from(new_u);
            }
            self.update_eta_given_fixed(fixed_eta.as_ref());
            let mut obj = if vary_beta {
                self.laplace_objective()
            } else {
                self.conditional_objective()
            };

            // --- Step-halving: average toward the previous accepted state
            //     until obj is no worse, up to `max_halvings` averagings. ---
            // A non-finite obj must count as "worse": `NaN > bound` is false,
            // so without the explicit check a NaN/Inf iterate would skip
            // halving and be silently accepted (audit 03·H2 defense-in-depth;
            // the family μ-floors above are the primary fix).
            // A full fixed-β step the criterion cannot resolve (see
            // `criterion_rounding`) is accepted when it lowers the score.
            let accepted_by_score = !vary_beta
                && obj.is_finite()
                && obj > halving_bound
                && obj - obj0 <= criterion_rounding * obj0.abs().max(1.0)
                && self.conditional_mode_score_max_abs_with(&mut score_buf) < accepted_score;
            if accepted_by_score {
                halving_bound = obj;
            }
            let mut nhalf = 0;
            while (!obj.is_finite() || obj > halving_bound) && nhalf < max_halvings {
                nhalf += 1;
                for (u, previous_u) in self.u.iter_mut().zip(&u_prev) {
                    *u = 0.5 * (&*u + previous_u);
                }
                if vary_beta {
                    self.beta = 0.5 * (&self.beta + &beta_prev);
                }
                self.update_eta_given_fixed(fixed_eta.as_ref());
                obj = if vary_beta {
                    self.laplace_objective()
                } else {
                    self.conditional_objective()
                };
            }

            if !vary_beta && (!obj.is_finite() || obj > halving_bound) {
                // A failed line search is not a small successful step.
                self.u.clone_from(&u_prev);
                self.update_eta_given_fixed(fixed_eta.as_ref());
                break;
            }

            if verbose {
                eprintln!("  PIRLS iter {iter}: obj = {obj:.6} (nhalf = {nhalf})");
            }

            if vary_beta && pirls_converged(obj, obj0, tol) {
                converged = true;
                break;
            }

            // Accept iterate as the new previous state.
            for (previous_u, u) in u_prev.iter_mut().zip(&self.u) {
                previous_u.copy_from(u);
            }
            beta_prev = self.beta.clone();
            obj0 = obj;
            halving_bound = if vary_beta {
                obj
            } else {
                obj + 64.0 * f64::EPSILON * obj.abs().max(1.0)
            };
        }

        if !vary_beta {
            // The Laplace determinant and AGQ scale must describe the final
            // modes, including after an exhausted or failed conditional solve.
            // A score-certified loop exit has already established both at the
            // current modes, so this is deliberately skipped only there.
            if !fixed_beta_final_working_state {
                self.update_pirls_working_state(false, &mut sqrtwts, &mut working_y)?;
                converged = self.conditional_mode_score_max_abs_with(&mut score_buf) <= score_tol;
            }
        }
        self.refresh_dispersion();

        Ok(converged)
    }

    pub(super) fn update_pirls_working_state(
        &mut self,
        vary_beta: bool,
        sqrtwts: &mut [f64],
        working_y: &mut [f64],
    ) -> Result<()> {
        // lme4 2.1 `sqrtWrkWt()`: μ'(η) sqrt(w / (φ V(μ))).
        let phi = self.pirls_phi();
        let inv_sqrt_phi = (phi != 1.0).then(|| 1.0 / phi.sqrt());
        for obs in 0..self.y.len() {
            (sqrtwts[obs], working_y[obs]) =
                pirls_working_observation_with_offset_and_family_parameters(
                    self.family,
                    self.link,
                    self.negative_binomial_theta,
                    self.y[obs],
                    self.eta[obs],
                    self.mu[obs],
                    self.case_weight(obs),
                    self.offset[obs],
                );
            if let Some(scale) = inv_sqrt_phi {
                sqrtwts[obs] *= scale;
            }
        }
        if vary_beta {
            self.lmm.update_irls_weights(sqrtwts, working_y)?;
            self.lmm.update_l()
        } else {
            self.lmm.update_irls_weights_re_only(sqrtwts, working_y);
            self.lmm.update_l_re_only()
        }
    }

    /// Score of half the conditional deviance plus the standard-normal
    /// random-effect penalty. Evaluate the actual mean/link, not the bounded
    /// working approximation; invalid derivatives cannot certify convergence.
    #[cfg(test)]
    fn conditional_mode_score_max_abs(&self) -> f64 {
        self.conditional_mode_score_max_abs_with(&mut Vec::new())
    }

    /// [`conditional_mode_score_max_abs`](Self::conditional_mode_score_max_abs)
    /// accumulating into a caller-owned buffer, so PIRLS reuses one
    /// allocation across iterations instead of cloning `u` each time.
    fn conditional_mode_score_max_abs_with(&self, score: &mut Vec<DMatrix<f64>>) -> f64 {
        let reusable = score.len() == self.u.len()
            && score
                .iter()
                .zip(&self.u)
                .all(|(s, u)| s.shape() == u.shape());
        if reusable {
            for (s, u) in score.iter_mut().zip(&self.u) {
                s.copy_from(u);
            }
        } else {
            score.clone_from(&self.u);
        }
        // Independent slopes need only the diagonal of Λ. Check the actual
        // factors once per score, including after a change of theta.
        let diagonal = self.lmm.reterms.iter().all(|term| {
            (0..term.vsize)
                .all(|col| (0..term.vsize).all(|row| row == col || term.lambda[(row, col)] == 0.0))
        });
        let phi = self.pirls_phi();
        for obs in 0..self.y.len() {
            let mu = self.mu[obs];
            if !mu.is_finite() || !self.eta[obs].is_finite() {
                return f64::INFINITY;
            }
            let in_domain = match self.family {
                Family::Bernoulli | Family::Binomial => (0.0..=1.0).contains(&mu),
                Family::Normal => true,
                _ => mu > 0.0,
            };
            if !in_domain {
                return f64::INFINITY;
            }
            let residual = match (self.family, self.link) {
                (Family::Bernoulli | Family::Binomial, LinkFunction::Logit)
                | (Family::Poisson, LinkFunction::Log)
                | (Family::Normal, LinkFunction::Identity) => self.y[obs] - mu,
                _ => {
                    let variance = self.variance(mu);
                    let derivative = self.link.mu_eta(self.eta[obs]);
                    if !variance.is_finite()
                        || variance <= 0.0
                        || !derivative.is_finite()
                        || derivative == 0.0
                    {
                        return f64::INFINITY;
                    }
                    (self.y[obs] - mu) * derivative / variance
                }
            } * self.case_weight(obs)
                / phi;
            if !residual.is_finite() {
                return f64::INFINITY;
            }
            for (term, block) in self.lmm.reterms.iter().zip(score.iter_mut()) {
                let level = term.refs[obs] as usize;
                if diagonal {
                    for col in 0..term.vsize {
                        let z_lambda = term.z[(col, obs)] * term.lambda[(col, col)];
                        block[(col, level)] -= z_lambda * residual;
                    }
                    continue;
                }
                for col in 0..term.vsize {
                    let z_lambda: f64 = (0..term.vsize)
                        .map(|row| term.z[(row, obs)] * term.lambda[(row, col)])
                        .sum();
                    block[(col, level)] -= z_lambda * residual;
                }
            }
        }
        let mut maximum = 0.0_f64;
        for value in score.iter().flat_map(|block| block.iter()) {
            if !value.is_finite() {
                return f64::INFINITY;
            }
            maximum = maximum.max(value.abs());
        }
        maximum
    }

    /// Conditional modes of the random effects with β held fixed.
    ///
    /// `LinearMixedModel::ranef_u()` intentionally profiles β before forming
    /// residuals. The joint GLMM objective needs the lme4-style
    /// `nAGQ > 0` surface where the candidate β is part of the outer parameter
    /// vector, so the inner PIRLS step must solve only for `u` conditional on
    /// that β.
    #[allow(
        clippy::needless_range_loop,
        reason = "the conditional random-effect solve mirrors block forward/back substitution and preserves its accumulation order"
    )]
    fn ranef_u_given_beta(&self, beta: &DVector<f64>) -> Vec<DMatrix<f64>> {
        let k = self.lmm.reterms.len();
        let p = self.lmm.feterm.rank;
        let n = self.lmm.dims.n;
        let wtxy = &self.lmm.xy_mat.wtxy;

        let mut wr = vec![0.0f64; n];
        for obs in 0..n {
            let mut val = wtxy[(obs, p)];
            for q in 0..p {
                val -= wtxy[(obs, q)] * beta[q];
            }
            wr[obs] = val;
        }

        let mut c_vecs = Vec::with_capacity(k);
        for re in &self.lmm.reterms {
            let vs = re.vsize;
            let nranef = re.n_ranef();
            let n_levels = re.n_levels();

            let mut c = vec![0.0; nranef];
            for (obs, &wr_obs) in wr.iter().enumerate() {
                let r = re.refs[obs] as usize;
                for s in 0..vs {
                    c[r * vs + s] += re.wtz[(s, obs)] * wr_obs;
                }
            }

            let lambda = &re.lambda;
            let mut c_scaled = vec![0.0; nranef];
            for lev in 0..n_levels {
                for i in 0..vs {
                    let mut val = 0.0;
                    for row in i..vs {
                        val += lambda[(row, i)] * c[lev * vs + row];
                    }
                    c_scaled[lev * vs + i] = val;
                }
            }
            c_vecs.push(DVector::from_vec(c_scaled));
        }

        self.solve_random_effect_system(c_vecs)
    }

    // Solve (L L') x = rhs using the factored random-effect rows.
    pub(super) fn solve_random_effect_system(
        &self,
        rhs_blocks: Vec<DVector<f64>>,
    ) -> Vec<DMatrix<f64>> {
        let k = self.lmm.reterms.len();
        let mut v_vecs: Vec<DVector<f64>> = Vec::with_capacity(k);
        for (j, mut rhs) in rhs_blocks.into_iter().enumerate() {
            let nranef_j = self.lmm.reterms[j].n_ranef();

            debug_assert_eq!(rhs.len(), nranef_j);
            for (m, v_m) in v_vecs.iter().enumerate().take(j) {
                crate::model::linear::subtract_block_matvec(
                    rhs.as_mut_slice(),
                    &self.lmm.l_blocks[glmm_block_index(j, m)],
                    v_m.as_slice(),
                );
            }

            solve_l_diagonal_block_against_rhs(
                &self.lmm.l_blocks[glmm_block_index(j, j)],
                rhs.as_mut_slice(),
                false,
            );
            v_vecs.push(rhs);
        }

        let mut u_vecs: Vec<DVector<f64>> = vec![DVector::zeros(0); k];
        for j in (0..k).rev() {
            let nranef_j = self.lmm.reterms[j].n_ranef();
            let mut rhs = v_vecs[j].clone();

            debug_assert_eq!(rhs.len(), nranef_j);
            for (m, solved) in u_vecs.iter().enumerate().skip(j + 1) {
                crate::model::linear::subtract_block_transpose_matvec(
                    rhs.as_mut_slice(),
                    &self.lmm.l_blocks[glmm_block_index(m, j)],
                    solved.as_slice(),
                );
            }

            solve_l_diagonal_block_against_rhs(
                &self.lmm.l_blocks[glmm_block_index(j, j)],
                rhs.as_mut_slice(),
                true,
            );
            u_vecs[j] = rhs;
        }

        self.lmm
            .reterms
            .iter()
            .zip(u_vecs)
            .map(|(rt, u)| DMatrix::from_column_slice(rt.vsize, rt.n_levels(), u.as_slice()))
            .collect()
    }

    /// Solve a nearby logit probe's conditional score equations using the last
    /// RE factor for chord iterations. The caller rebuilds the actual factor
    /// at the new modes before reading the Laplace determinant.
    pub(super) fn refine_logit_probe_modes(&mut self) -> bool {
        let fixed = self.fixed_linear_predictor();
        let mut score = Vec::new();
        let mut previous_norm = f64::INFINITY;
        for iteration in 0..=4 {
            self.update_eta_given_fixed(Some(&fixed));
            let norm = self.conditional_mode_score_max_abs_with(&mut score);
            // Hessian differences amplify objective noise. Require a tighter
            // score than the ordinary PIRLS convergence tolerance here.
            if norm <= 1e-11 {
                return true;
            }
            if iteration == 4 || !norm.is_finite() || norm >= previous_norm {
                break;
            }
            previous_norm = norm;
            let rhs = score
                .iter()
                .map(|s| DVector::from_column_slice(s.as_slice()))
                .collect::<Vec<_>>();
            let correction = self.solve_random_effect_system(rhs);
            for (mode, step) in self.u.iter_mut().zip(correction) {
                *mode -= step;
            }
        }
        false
    }

    /// Laplace approximation objective: deviance residuals + u penalty + log|L|.
    pub fn laplace_objective(&self) -> f64 {
        self.conditional_objective() + self.lmm_logdet()
    }

    /// The PIRLS criterion `dev/φ + ‖u‖²` (φ = 1 except for profiled
    /// estimated-dispersion families).
    fn conditional_objective(&self) -> f64 {
        // For binomial-with-trials data the response is a per-trial proportion
        // and `wt[i]` is the trial count; weighting the per-observation
        // deviance contribution by `wt[i]` recovers the binomial deviance.
        let dev: f64 = (0..self.y.len())
            .map(|i| self.case_weight(i) * self.dev_resid_component(self.y[i], self.mu[i]))
            .sum::<f64>()
            / self.pirls_phi();
        let u_penalty: f64 = self
            .u
            .iter()
            .map(|u| u.iter().map(|x| x * x).sum::<f64>())
            .sum();
        dev + u_penalty
    }

    fn u_penalty(&self) -> f64 {
        self.u
            .iter()
            .map(|u| u.iter().map(|x| x * x).sum::<f64>())
            .sum()
    }

    /// The part of observation `index`'s log-likelihood that depends only on
    /// the response and its prior weight (`ln C(n, k)` for binomial,
    /// `ln Γ(y + 1)` for Poisson and negative binomial), or `None` for
    /// families without such a term.
    pub(super) fn response_log_constant_observation(&self, index: usize) -> Option<f64> {
        let y = self.y[index];
        match self.family {
            Family::Bernoulli | Family::Binomial => {
                let trials = self.case_weight(index).max(0.0);
                let successes = (trials * y).clamp(0.0, trials);
                let failures = trials - successes;
                Some(if trials == 0.0 {
                    0.0
                } else {
                    ln_gamma(trials + 1.0) - ln_gamma(successes + 1.0) - ln_gamma(failures + 1.0)
                })
            }
            Family::Poisson | Family::NegativeBinomial => Some(ln_gamma(y + 1.0)),
            Family::Gamma | Family::Normal | Family::InverseGaussian => None,
        }
    }

    /// The cached per-observation response constants, when they were built
    /// for the current family, response and prior weights.
    pub(super) fn current_response_log_constants(&self) -> Option<&[f64]> {
        self.response_log_constants
            .as_ref()
            .filter(|cache| cache.matches(self.family, self.y.as_slice(), &self.wt))
            .map(|cache| cache.values.as_slice())
    }

    /// Build (or rebuild, after `y`/`wt`/family changed) the per-observation
    /// response-constant cache used by the retained-constant objective.
    pub(super) fn ensure_response_log_constants(&mut self) {
        if self.current_response_log_constants().is_some() {
            return;
        }
        let values: Option<Vec<f64>> = (0..self.y.len())
            .map(|index| self.response_log_constant_observation(index))
            .collect();
        self.response_log_constants = values.map(|values| ResponseLogConstants {
            family: self.family,
            y: self.y.as_slice().to_vec(),
            wt: self.wt.clone(),
            values,
        });
    }

    /// `Σ_i -2 log p(y_i | μ_i)` with response constants retained. The
    /// cache key (an O(n) comparison) is checked once per sum, never per
    /// observation; a stale or absent cache falls back to computing each
    /// constant inline.
    fn minus_two_loglik_sum(&self) -> f64 {
        let cached = self.current_response_log_constants();
        let density_phi = self.conditional_density_dispersion();
        (0..self.y.len())
            .map(|i| {
                let constant = match cached {
                    Some(values) => Some(values[i]),
                    None => self.response_log_constant_observation(i),
                };
                self.minus_two_loglik_observation_given_constant(i, constant, density_phi)
            })
            .sum::<f64>()
    }

    /// Dispersion φ plugged into the conditional response density of the
    /// log-likelihood.
    ///
    /// Every estimated-dispersion family uses lme4's convention (the family
    /// `aic()` that `glmer`'s Laplace criterion calls, unchanged in lme4
    /// 2.1): φ = Σ wᵢ dᵢ / Σ wᵢ, the mean unit deviance at the current μ
    /// (Gaussian: over the observation count, as `gaussian()$aic`).
    pub(super) fn conditional_density_dispersion(&self) -> f64 {
        match self.family {
            Family::Normal => {
                let n = self.y.len().max(1) as f64;
                (self.weighted_deviance() / n).max(f64::MIN_POSITIVE)
            }
            Family::Gamma | Family::InverseGaussian => {
                let (mut dev, mut total_weight) = (0.0, 0.0);
                for i in 0..self.y.len() {
                    let weight = self.case_weight(i);
                    dev += weight * self.dev_resid_component(self.y[i], self.mu[i]);
                    total_weight += weight;
                }
                (dev / total_weight.max(f64::MIN_POSITIVE)).max(f64::MIN_POSITIVE)
            }
            _ => self.dispersion(true).max(f64::MIN_POSITIVE),
        }
    }

    /// `-2 log p(y_i | μ_i)` with the response-only constant supplied by the
    /// caller (see [`response_log_constant_observation`](Self::response_log_constant_observation));
    /// the arithmetic is exactly the uncached expression's.
    fn minus_two_loglik_observation_given_constant(
        &self,
        index: usize,
        response_constant: Option<f64>,
        density_phi: f64,
    ) -> f64 {
        let y = self.y[index];
        let mu = self.mu[index].max(f64::MIN_POSITIVE);
        let response_constant =
            || response_constant.expect("families with a response-only constant always supply it");
        match self.family {
            Family::Bernoulli | Family::Binomial => {
                let trials = self.case_weight(index).max(0.0);
                let successes = (trials * y).clamp(0.0, trials);
                let failures = trials - successes;
                let p = mu.clamp(1.0e-15, 1.0 - 1.0e-15);
                let log_choose = response_constant();
                let success_term = if successes == 0.0 {
                    0.0
                } else {
                    successes * p.ln()
                };
                let failure_term = if failures == 0.0 {
                    0.0
                } else {
                    failures * (1.0 - p).ln()
                };
                -2.0 * (log_choose + success_term + failure_term)
            }
            Family::Poisson => {
                let count_term = if y == 0.0 { 0.0 } else { y * mu.ln() };
                -2.0 * (count_term - mu - response_constant())
            }
            Family::NegativeBinomial => {
                let theta = self
                    .negative_binomial_theta
                    .expect("negative-binomial GLMM stores fixed theta");
                let loglik = ln_gamma(y + theta) - ln_gamma(theta) - response_constant()
                    + theta * (theta / (theta + mu)).ln()
                    + if y == 0.0 {
                        0.0
                    } else {
                        y * (mu / (theta + mu)).ln()
                    };
                -2.0 * loglik
            }
            // Prior weights enter as the base R family `aic()`s use them.
            Family::Gamma => {
                let phi = density_phi;
                let shape = 1.0 / phi;
                let scale = mu * phi;
                -2.0 * self.case_weight(index)
                    * ((shape - 1.0) * y.ln() - y / scale - shape * scale.ln() - ln_gamma(shape))
            }
            Family::Normal => {
                let weight = self.case_weight(index);
                if weight <= 0.0 {
                    return 0.0;
                }
                let variance = density_phi / weight;
                let residual = y - mu;
                (2.0 * std::f64::consts::PI * variance).ln() + residual * residual / variance
            }
            Family::InverseGaussian => {
                let phi = density_phi;
                let weight = self.case_weight(index);
                weight * (2.0 * std::f64::consts::PI * phi * y.powi(3)).ln()
                    + weight * (y - mu).powi(2) / (phi * y * mu * mu)
            }
        }
    }

    /// Additive difference between the current dropped-constant Laplace
    /// objective and the same conditional objective with response constants
    /// retained.
    ///
    /// For Poisson, negative-binomial, and binomial-family GLMMs this is an
    /// observation-only constant once family parameters are fixed.
    /// Dispersion families also depend on the current scale
    /// convention, so callers should treat those values as explicit metadata
    /// rather than as a cross-engine parity claim.
    pub fn response_constants_offset(&self) -> f64 {
        let dropped = self.weighted_deviance() / self.pirls_phi();
        let included = self.minus_two_loglik_sum();
        included - dropped
    }

    /// Laplace objective with response normalising constants retained.
    ///
    /// This is the objective convention needed for meaningful comparison to
    /// `lme4`'s `-2 logLik` scale. It deliberately lives alongside
    /// [`laplace_objective`](Self::laplace_objective) so current fast-PIRLS
    /// fitting and comparison artifacts keep their existing dropped-constant
    /// semantics while certified joint GLMM parity is promoted row by row.
    pub fn laplace_objective_with_response_constants(&self) -> f64 {
        self.minus_two_loglik_sum() + self.u_penalty() + self.lmm_logdet()
    }

    /// Deviance of the GLMM.
    ///
    /// For `n_agq <= 1`, returns the Laplace approximation
    /// (`laplace_objective`).
    ///
    /// For `n_agq > 1`, returns the deviance evaluated by `n_agq`-point
    /// adaptive Gauss-Hermite quadrature. AGQ is only defined for models
    /// with a single scalar random-effects term; on multi-term or
    /// vector-valued RE models, calling with `n_agq > 1` is a programmer
    /// error (use [`validate_agq`](Self::validate_agq) up front, or call
    /// via [`fit_with_options`](Self::fit_with_options) which preflights).
    ///
    /// Mutates internal `u`, `eta`, `mu` during the AGQ sweep but restores
    /// observable state before returning.
    pub fn deviance(&mut self, n_agq: usize) -> f64 {
        if n_agq <= 1 {
            return self.laplace_objective();
        }
        // Hard runtime check (not debug_assert!): in release a violated
        // invariant here would otherwise feed a multi-/vector-valued RE model
        // into the single-scalar AGQ math below, silently producing wrong
        // numbers (or an opaque index panic) rather than a clear refusal.
        assert!(
            self.is_single_scalar_re(),
            "AGQ with n_agq > 1 requires exactly one scalar random-effects term; \
             callers must invoke validate_agq() before reaching this path"
        );

        let n_levels = self.u[0].ncols();
        let n_obs = self.y.len();

        // Snapshot u₀ (a flat vector of length n_levels since vsize == 1).
        let u0_flat: Vec<f64> = self.u[0].as_slice().to_vec();
        debug_assert_eq!(u0_flat.len(), n_levels);

        // Per-group sd from the diagonal of the (1,1) Cholesky block:
        // sd[g] = 1 / |L₁₁_diag[g]|.
        let l11_diag = self.l11_diag();
        debug_assert_eq!(l11_diag.len(), n_levels);
        let sd: Vec<f64> = l11_diag.iter().map(|d| 1.0 / d.abs()).collect();

        // Group index per observation. Clone to release the borrow on
        // `self.lmm` so we can call `update_eta(&mut self)` inside the loop.
        let refs: Vec<u32> = self.lmm.reterms[0].refs.clone();

        // devc0[g] = u₀[g]² + Σ_{i in group g} devresid_i  (at the conditional modes)
        let mut devc0 = vec![0.0_f64; n_levels];
        for (g, &uv) in u0_flat.iter().enumerate() {
            devc0[g] = uv * uv;
        }
        // lme4 2.1 `devcCol()`: deviance residuals reweighted by 1/φ.
        let inv_phi = 1.0 / self.pirls_phi();
        for i in 0..n_obs {
            devc0[refs[i] as usize] +=
                self.case_weight(i) * self.dev_resid_component(self.y[i], self.mu[i]) * inv_phi;
        }

        // Sweep over GH nodes.
        let rule = crate::types::gh_norm(n_agq);
        let mut mult = vec![0.0_f64; n_levels];
        let mut devc = vec![0.0_f64; n_levels];

        // From here on `u[0]`/`eta`/`mu` are perturbed at each node. The guard
        // restores them when this scope ends — including if the sweep panics.
        // β is not perturbed by the sweep, so `offset + Xβ` is formed once
        // instead of at every node.
        let fixed = self.fixed_linear_predictor();
        let mut work = AgqRestoreGuard {
            glmm: self,
            u0_flat: u0_flat.clone(),
            fixed: None,
        };

        for (&z, &w) in rule.z.iter().zip(rule.w.iter()) {
            if w == 0.0 {
                continue;
            }
            if z == 0.0 {
                // devc == devc0, exp(0) * w simplifies to w
                for multiplier in &mut mult {
                    *multiplier += w;
                }
                continue;
            }
            // u[g] = u₀[g] + z * sd[g]
            for g in 0..n_levels {
                work.u[0][(0, g)] = u0_flat[g] + z * sd[g];
            }
            work.update_eta_given_fixed(Some(&fixed));
            // devc[g] = u[g]² + Σ devresid_i (per group)
            for (g, devc_g) in devc.iter_mut().enumerate() {
                let uv = work.u[0][(0, g)];
                *devc_g = uv * uv;
            }
            for i in 0..n_obs {
                devc[refs[i] as usize] +=
                    work.case_weight(i) * work.dev_resid_component(work.y[i], work.mu[i]) * inv_phi;
            }
            // mult[g] += exp((z² + devc0[g] - devc[g]) / 2) * w
            let z2 = z * z;
            for g in 0..n_levels {
                mult[g] += ((z2 + devc0[g] - devc[g]) * 0.5).exp() * w;
            }
        }

        // `work` drops here, restoring u and η/μ (also on a panic above).
        work.fixed = Some(fixed);
        drop(work);

        let sum_devc0: f64 = devc0.iter().sum();
        let log_mult: f64 = mult.iter().map(|m| m.ln()).sum();
        let log_sd: f64 = sd.iter().map(|s| s.ln()).sum();
        sum_devc0 - 2.0 * (log_mult + log_sd)
    }

    /// Deviance with response normalising constants retained.
    ///
    /// For `n_agq <= 1`, this is the Laplace objective on the `-2 logLik`
    /// scale. For AGQ, the quadrature objective is shifted by the same
    /// response-constant offset used by the Laplace path.
    pub fn deviance_with_response_constants(&mut self, n_agq: usize) -> f64 {
        // The `ln Γ` response constants depend only on y and the prior
        // weights; computing them per observation on every joint-objective
        // evaluation dominated its non-PIRLS cost.
        self.ensure_response_log_constants();
        if n_agq <= 1 {
            return self.laplace_objective_with_response_constants();
        }
        let offset = self.response_constants_offset();
        self.deviance(n_agq) + offset
    }

    pub(super) fn case_weight(&self, obs: usize) -> f64 {
        if self.wt.is_empty() {
            1.0
        } else {
            self.wt[obs]
        }
    }

    /// True iff the model has exactly one random-effects term and that
    /// term has `vsize == 1` (a scalar random effect).
    pub fn is_single_scalar_re(&self) -> bool {
        self.lmm.reterms.len() == 1 && self.lmm.reterms[0].vsize == 1
    }

    /// Diagonal of the (1,1) block of the lower-Cholesky factor `L`.
    ///
    /// For a single scalar RE term this is a per-level vector of length
    /// `n_levels`. Used by [`deviance`](Self::deviance) to derive AGQ
    /// node spacings.
    fn l11_diag(&self) -> Vec<f64> {
        matrix_block_diag(&self.lmm.l_blocks[0])
    }

    /// Log-determinant from the LMM's Cholesky factor.
    pub(super) fn lmm_logdet(&self) -> f64 {
        // Delegate to the internal LMM's block structure
        let k = self.lmm.dims.nretrms;
        let mut logdet = 0.0;
        for j in 0..k {
            let idx = j * (j + 1) / 2 + j; // block_index(j, j)
            logdet += match &self.lmm.l_blocks[idx] {
                MatrixBlock::Dense(m) => {
                    let n = m.nrows().min(m.ncols());
                    (0..n).map(|i| m[(i, i)].abs().ln()).sum::<f64>()
                }
                MatrixBlock::Diagonal(v) => v.iter().map(|x| x.abs().ln()).sum::<f64>(),
                MatrixBlock::BlockDiagonal(blocks) => blocks
                    .iter()
                    .map(|blk| {
                        let n = blk.nrows();
                        (0..n).map(|i| blk[(i, i)].abs().ln()).sum::<f64>()
                    })
                    .sum::<f64>(),
                MatrixBlock::Sparse(m) => {
                    let dense = MatrixBlock::Sparse(m.clone()).as_dense();
                    let n = dense.nrows().min(dense.ncols());
                    (0..n).map(|i| dense[(i, i)].abs().ln()).sum::<f64>()
                }
            };
        }
        2.0 * logdet
    }

    /// Returns whether the inner PIRLS converged (see [`Self::pirls`]).
    pub(super) fn update_pirls_at_theta(&mut self, theta: &[f64], vary_beta: bool) -> Result<bool> {
        let max_iter = if vary_beta {
            GLMM_PIRLS_MAX_ITER
        } else {
            GLMM_HESSIAN_PIRLS_MAX_ITER
        };
        self.update_pirls_at_theta_with_options(theta, vary_beta, max_iter, true)
    }

    pub(super) fn update_pirls_at_theta_with_options(
        &mut self,
        theta: &[f64],
        vary_beta: bool,
        max_iter: usize,
        reset_modes: bool,
    ) -> Result<bool> {
        if theta.len() != self.theta.len() {
            return Err(MixedModelError::DimensionMismatch(format!(
                "theta vector length {} does not match fitted GLMM theta length {}",
                theta.len(),
                self.theta.len()
            )));
        }
        if !theta.iter().all(|value| value.is_finite()) {
            return Err(MixedModelError::InvalidArgument(
                "theta values must be finite".to_string(),
            ));
        }
        self.lmm.set_theta(theta)?;
        // A fixed-β unit-dispersion solve first computes η and its
        // conditional (no-logdet) objective, then immediately replaces the
        // IRLS state and factors the RE rows.  No reader can observe this
        // pre-PIRLS factorization, so avoid building it only on that path.
        // Varying-β and estimated-dispersion solves retain the eager full
        // factorization because their profiling paths may read it before
        // their first working-state rebuild.
        if vary_beta || self.family.has_dispersion() {
            self.lmm.update_l()?;
        }
        self.theta = theta.to_vec();
        let converged = self.pirls_with_options(vary_beta, false, max_iter, reset_modes)?;
        Ok(converged)
    }

    pub(super) fn penalized_pirls_deviance_at_theta(&mut self, theta: &[f64], n_agq: usize) -> f64 {
        if self.pending_progress_error.is_some() {
            return f64::INFINITY;
        }
        match self.update_pirls_at_theta(theta, true) {
            Ok(_) => {
                let deviance = self.profiled_outer_objective(n_agq);
                if deviance.is_finite() {
                    deviance
                } else {
                    f64::INFINITY
                }
            }
            Err(MixedModelError::Interrupted(message)) => {
                self.pending_progress_error = Some(message);
                f64::INFINITY
            }
            Err(_) => f64::INFINITY,
        }
    }

    /// Objective the profiled (fast-PIRLS) outer θ search minimizes.
    ///
    /// For Gamma and inverse-Gaussian the response-constant offset depends
    /// on θ through the dispersion φ = mean unit deviance, so the outer
    /// criterion is the full Laplace `-2 logLik` (lme4's `nAGQ = 0`
    /// criterion); minimizing the unit-φ deviance alone drives θ to the
    /// boundary. Other families keep the dropped-constant deviance, which
    /// differs from `-2 logLik` by a θ-free constant.
    pub(super) fn profiled_outer_objective(&mut self, n_agq: usize) -> f64 {
        let deviance = self.deviance(n_agq);
        if self.family.has_dispersion() {
            deviance + self.response_constants_offset()
        } else {
            deviance
        }
    }

    pub(super) fn refresh_dispersion(&mut self) {
        self.dispersion = self.estimated_dispersion_scale();
    }

    fn estimated_dispersion_scale(&self) -> f64 {
        if let Some(theta) = self.negative_binomial_theta {
            return theta;
        }
        if !self.family.has_dispersion() {
            return 1.0;
        }

        if self.profiles_dispersion() {
            // lme4 2.1 `sigma()`: sqrt of the profiled (damped) φ.
            return self.pirls_phi.max(f64::MIN_POSITIVE).sqrt();
        }
        let pearson = self.pearson_dispersion_numerator();
        if matches!(self.family, Family::Gamma | Family::InverseGaussian) {
            // lme4's `sigma()` for a glmer fit: sqrt(pwrss / n) with
            // pwrss = Pearson weighted RSS + ||u||². The same scale rescales
            // the fixed-effect covariance and the random-effect SDs, so the
            // residual SD, VarCorr and vcov agree with each other and with
            // lme4.
            let n = self.y.len().max(1) as f64;
            let variance = ((pearson + self.u_penalty()) / n).max(f64::MIN_POSITIVE);
            return variance.sqrt();
        }
        let denom = self.y.len().saturating_sub(self.lmm.feterm.rank).max(1) as f64;
        let variance = (pearson / denom).max(f64::MIN_POSITIVE);
        variance.sqrt()
    }

    pub(super) fn estimate_negative_binomial_theta_given_fit(&self) -> Result<f64> {
        if self.family != Family::NegativeBinomial {
            return Err(MixedModelError::InvalidArgument(
                "negative-binomial theta estimation is only valid for Family::NegativeBinomial"
                    .to_string(),
            ));
        }
        let weights = (!self.wt.is_empty()).then_some(self.wt.as_slice());
        Ok(estimate_negative_binomial_theta_conditional(
            self.y.as_slice(),
            self.mu.as_slice(),
            weights,
        ))
    }

    pub(super) fn pearson_dispersion_numerator(&self) -> f64 {
        let mut total = 0.0;
        for obs in 0..self.y.len() {
            let mu = self.mu[obs];
            let variance = self.variance(mu);
            if !variance.is_finite() || variance <= 0.0 {
                continue;
            }
            let residual = self.y[obs] - mu;
            total += self.case_weight(obs) * residual * residual / variance;
        }
        total
    }
}

#[cfg(test)]
mod nested_sparse_regression {
    use crate::formula::parse_formula;
    use crate::model::generalized::GeneralizedLinearMixedModel;
    use crate::model::traits::{Family, LinkFunction, MixedModelFit};
    use crate::types::MatrixBlock;

    #[test]
    fn large_shape_negative_binomial_deviance_preserves_small_differences() {
        // Independent 65-digit decimal logarithms of the NB unit deviance.
        for (y, mu, expected) in [
            (0.0, 3.2, 6.399999591624694),
            (3.0, 3.001, 3.3325923789244125e-7),
            (6.0, 2.1, 4.797864887403264),
        ] {
            let actual = super::negative_binomial_deviance_component(y, mu, 25074971.408206597);
            assert!(
                (actual - expected).abs() < 1e-13,
                "y={y} mu={mu}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn fixed_beta_pirls_refuses_invalid_gamma_mean_at_zero_theta() {
        let mut data = crate::model::data::DataFrame::new();
        data.add_numeric("y", vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        data.add_categorical("g", vec!["a".into(), "a".into(), "b".into(), "b".into()])
            .unwrap();
        let mut model = GeneralizedLinearMixedModel::new(
            parse_formula("y ~ 1 + (1 | g)").unwrap(),
            &data,
            Family::Gamma,
            Some(LinkFunction::Inverse),
        )
        .unwrap();
        model.beta.fill(-1.0);
        assert!(!model
            .update_pirls_at_theta_with_options(&[0.0], false, 2, true)
            .unwrap());
        assert!(model.mu.iter().all(|mu| *mu < 0.0));
        assert!(model.conditional_mode_score_max_abs().is_infinite());
        let initial = model.joint_glmm_deviance_at_params(&[-1.0, 0.0], 1, 1);
        assert!(initial.is_infinite());
        let error = model
            .fit_joint_glmm_from_start(vec![-1.0], vec![0.0], initial, 1, 100, None)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("starting conditional-mode solve did not converge"));
    }

    /// grouseticks Poisson GLMM (INDEX ⊂ BROOD ⊂ LOCATION): pins the fit
    /// the sparse-aware blocked Cholesky produces and checks that the RE
    /// off-diagonal L blocks keep their sparse storage through the fit
    /// (mote bd-01M1TGFK22VQ8VCASPS83BRSB5).
    #[test]
    fn grouseticks_poisson_fit_keeps_sparse_l_blocks() {
        let (data, _) = crate::datasets::load("grouseticks").unwrap();
        let formula = parse_formula(
            "TICKS ~ 1 + YEAR + cHEIGHT + (1 | BROOD) + (1 | INDEX) + (1 | LOCATION)",
        )
        .unwrap();
        let mut model = GeneralizedLinearMixedModel::new(
            formula,
            &data,
            Family::Poisson,
            Some(LinkFunction::Log),
        )
        .unwrap();
        model.fit_with_options(true, 1, false).unwrap();

        // The exact objective and feval pins belong to the NLopt BOBYQA path;
        // the no-NLopt fallback optimizer stops ~7e-5 higher on this surface.
        let objective = model.objective();
        let expected = 851.404_637_081_444;
        let tolerance = if cfg!(feature = "nlopt") { 1e-8 } else { 1e-6 };
        assert!(
            ((objective - expected) / expected).abs() <= tolerance,
            "objective {objective:.12} drifted from {expected}"
        );
        #[cfg(feature = "nlopt")]
        assert_eq!(model.opt_summary().feval, 48, "feval changed");

        let k = model.lmm.reterms.len();
        assert_eq!(k, 3);
        for i in 1..k {
            for j in 0..i {
                let idx = i * (i + 1) / 2 + j;
                assert!(
                    matches!(model.lmm.l_blocks[idx], MatrixBlock::Sparse(_)),
                    "L[{i},{j}] was densified by the fit"
                );
            }
        }
    }
}

#[cfg(test)]
mod diagonal_block_solve_tests {
    use super::*;
    use crate::types::MatrixBlock;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn random_lower(n: usize, rng: &mut StdRng) -> DMatrix<f64> {
        DMatrix::from_fn(n, n, |i, j| {
            if i == j {
                1.0 + rng.gen::<f64>()
            } else if i > j {
                rng.gen::<f64>() - 0.5
            } else {
                0.0
            }
        })
    }

    #[test]
    fn block_solves_are_bit_identical_to_densified_row_solves() {
        let mut rng = StdRng::seed_from_u64(7);
        let blocks: Vec<DMatrix<f64>> = (0..9).map(|_| random_lower(3, &mut rng)).collect();
        let dense_l = random_lower(27, &mut rng);
        for block in [
            MatrixBlock::BlockDiagonal(blocks),
            MatrixBlock::Dense(dense_l),
            MatrixBlock::Diagonal(DVector::from_fn(27, |i, _| 1.0 + i as f64)),
        ] {
            let rhs: Vec<f64> = (0..27).map(|_| rng.gen::<f64>() - 0.5).collect();
            let dense = block.as_dense();
            for transpose in [false, true] {
                let mut expected = rhs.clone();
                if transpose {
                    solve_dense_upper_from_lower_transpose_against_rhs(&dense, &mut expected);
                } else {
                    solve_dense_lower_against_rhs(&dense, &mut expected);
                }
                let mut got = rhs.clone();
                solve_l_diagonal_block_against_rhs(&block, &mut got, transpose);
                for (g, e) in got.iter().zip(&expected) {
                    assert_eq!(g.to_bits(), e.to_bits(), "transpose={transpose}");
                }
            }
        }
    }
}
