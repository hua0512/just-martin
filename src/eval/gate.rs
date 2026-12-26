//! Measurement of the Stage 1 gate on real traffic.
//!
//! Every classified frame is logged to `gate_decisions`, whether the bot was live or running in
//! observe-only shadow mode. A human then judges a sample (`gate-export` / `gate-import`), and
//! this module turns the log plus those labels into the numbers that say whether the gate is any
//! good: how often the bot would speak, how often a human agrees it should have, and how often it
//! stayed silent when a reply was wanted.

use crate::memory::store::GateDecisionRow;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Below this many labels in a stratum the rate printed for it is noise, and the report says so.
const MIN_LABELS_PER_STRATUM: usize = 30;

#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct GateReport {
    pub total: usize,
    /// Decisions recorded while the bot was not allowed to speak.
    pub shadow: usize,
    pub scopes: usize,
    pub first_ts: Option<i64>,
    pub last_ts: Option<i64>,
    pub by_final_action: BTreeMap<String, usize>,
    /// Frames where the bot responded (or, in shadow, would have): anything but `IGNORE`.
    pub respond: usize,
    /// Frames where System 0 (urgency bypass or a hard gate) changed the classifier's choice.
    pub overridden: usize,
    /// Provider -> (decisions, degraded decisions).
    pub by_provider: BTreeMap<String, (usize, usize)>,
    pub latency_p50_ms: u64,
    pub latency_p95_ms: u64,
    /// Labelled decisions where the bot responded, and how many of those a human endorsed.
    pub labeled_respond: usize,
    pub agreed_respond: usize,
    /// Labelled decisions where the bot stayed silent, and how many a human wanted answered.
    pub labeled_silent: usize,
    pub missed: usize,
}

impl GateReport {
    pub fn from_rows(rows: &[GateDecisionRow]) -> Self {
        let mut report = Self {
            total: rows.len(),
            first_ts: rows.iter().map(|r| r.ts).min(),
            last_ts: rows.iter().map(|r| r.ts).max(),
            ..Self::default()
        };
        let mut scopes = BTreeSet::new();
        let mut latencies: Vec<u64> = Vec::with_capacity(rows.len());

        for row in rows {
            scopes.insert(row.scope_key.as_str());
            latencies.push(row.latency_ms);
            if row.shadow {
                report.shadow += 1;
            }
            *report
                .by_final_action
                .entry(row.final_action.clone())
                .or_default() += 1;
            let responded = row.final_action != "IGNORE";
            if responded {
                report.respond += 1;
            }
            if row.model_action != row.final_action {
                report.overridden += 1;
            }
            let provider = report.by_provider.entry(row.provider.clone()).or_default();
            provider.0 += 1;
            if row.degraded.is_some() {
                provider.1 += 1;
            }
            if let Some(label) = row.label.as_deref() {
                let wanted = label == "respond";
                if responded {
                    report.labeled_respond += 1;
                    if wanted {
                        report.agreed_respond += 1;
                    }
                } else {
                    report.labeled_silent += 1;
                    if wanted {
                        report.missed += 1;
                    }
                }
            }
        }

        report.scopes = scopes.len();
        latencies.sort_unstable();
        report.latency_p50_ms = percentile(&latencies, 50);
        report.latency_p95_ms = percentile(&latencies, 95);
        report
    }

    /// Share of classified frames the bot responded to.
    pub fn respond_rate(&self) -> f64 {
        ratio(self.respond, self.total).unwrap_or(0.0)
    }

    /// Of the frames the bot responded to, the share a human agrees deserved a response.
    pub fn precision(&self) -> Option<f64> {
        ratio(self.agreed_respond, self.labeled_respond)
    }

    /// Of the frames the bot stayed silent on, the share a human wanted answered.
    pub fn miss_rate(&self) -> Option<f64> {
        ratio(self.missed, self.labeled_silent)
    }

    /// Of all frames that deserved a response, the estimated share the bot responded to.
    ///
    /// The two strata are sampled separately, so each rate is scaled back to its stratum's true
    /// size before combining. `None` until both strata have labels.
    pub fn estimated_recall(&self) -> Option<f64> {
        let hits = self.respond as f64 * self.precision()?;
        let misses = (self.total - self.respond) as f64 * self.miss_rate()?;
        (hits + misses > 0.0).then_some(hits / (hits + misses))
    }
}

fn ratio(part: usize, whole: usize) -> Option<f64> {
    (whole > 0).then_some(part as f64 / whole as f64)
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len() * pct).div_ceil(100).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

fn pct(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_string(), |v| format!("{:.1}%", v * 100.0))
}

impl fmt::Display for GateReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.total == 0 {
            return writeln!(
                f,
                "No gate decisions logged yet. Run `serve <platform> --shadow` in a real chat first."
            );
        }
        writeln!(
            f,
            "Gate decisions: {} ({} shadow, {} live) across {} chats",
            self.total,
            self.shadow,
            self.total - self.shadow,
            self.scopes
        )?;
        writeln!(
            f,
            "Respond rate:   {} ({} of {} frames)",
            pct(Some(self.respond_rate())),
            self.respond,
            self.total
        )?;
        for (action, count) in &self.by_final_action {
            writeln!(f, "  {action:<18} {count}")?;
        }
        writeln!(
            f,
            "System 0 overrode the classifier on {} frames (urgency bypass or hard gate)",
            self.overridden
        )?;
        writeln!(f, "Providers:")?;
        for (provider, (count, degraded)) in &self.by_provider {
            writeln!(f, "  {provider:<28} {count} decisions, {degraded} degraded")?;
        }
        writeln!(
            f,
            "Decision latency: p50 {}ms, p95 {}ms",
            self.latency_p50_ms, self.latency_p95_ms
        )?;

        let labeled = self.labeled_respond + self.labeled_silent;
        if labeled == 0 {
            return writeln!(
                f,
                "Labels: none. Run `gate-export <file>`, fill in each `label`, then `gate-import <file>`."
            );
        }
        writeln!(f, "Labels: {labeled}")?;
        writeln!(
            f,
            "  Precision (bot responded, human agrees):       {} ({}/{})",
            pct(self.precision()),
            self.agreed_respond,
            self.labeled_respond
        )?;
        writeln!(
            f,
            "  Miss rate (bot silent, human wanted a reply):  {} ({}/{})",
            pct(self.miss_rate()),
            self.missed,
            self.labeled_silent
        )?;
        writeln!(
            f,
            "  Estimated recall:                              {}",
            pct(self.estimated_recall())
        )?;
        if self.labeled_respond < MIN_LABELS_PER_STRATUM
            || self.labeled_silent < MIN_LABELS_PER_STRATUM
        {
            writeln!(
                f,
                "  Too few labels to trust these rates: aim for at least {MIN_LABELS_PER_STRATUM} in each group."
            )?;
        }
        if self.shadow > 0 {
            writeln!(
                f,
                "  Shadow decisions never saw the bot's own replies, so reply fatigue and loop backoff were not exercised."
            )?;
        }
        Ok(())
    }
}

/// Fitted Stage 1 calibration parameters for one `DecisionSeam` provider.
///
/// Per RFC-0001 §9: on a multi-option `Choice` question, Platt `b` moves all options together
/// before renormalization, whereas a speak-versus-silent shift belongs in `gate_bias` (log-odds
/// applied inversely to `IGNORE`). This fitter therefore keeps `platt_b = 0.0` and fits
/// `(platt_a, gate_bias)` using stratum-weighted L2-regularized logistic regression over logged
/// pre-calibration `raw_probs`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProviderCalibrationFit {
    pub provider: String,
    pub total_rows: usize,
    pub labeled_respond: usize,
    pub labeled_silent: usize,
    pub platt_a: f64,
    pub platt_b: f64,
    pub gate_bias: f64,
    pub brier_before: f64,
    pub brier_after: f64,
    pub logloss_before: f64,
    pub logloss_after: f64,
    pub sufficient_samples: bool,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct GateCalibrationFit {
    pub min_labels_per_stratum: usize,
    pub providers: Vec<ProviderCalibrationFit>,
}

impl GateCalibrationFit {
    pub fn from_rows(rows: &[GateDecisionRow], min_labels_per_stratum: usize) -> Self {
        let min_per = min_labels_per_stratum.max(1);
        let mut by_provider: BTreeMap<&str, Vec<&GateDecisionRow>> = BTreeMap::new();
        for r in rows {
            by_provider.entry(r.provider.as_str()).or_default().push(r);
        }

        let mut providers = Vec::new();
        for (provider, group) in by_provider {
            let total_rows = group.len();
            let mut n_resp_total = 0usize;
            let mut n_sil_total = 0usize;
            let mut n_resp_labeled = 0usize;
            let mut n_sil_labeled = 0usize;

            // (p_ignore, other_option_probs, y_wanted, bot_responded)
            let mut samples: Vec<(Option<f64>, Vec<f64>, f64, bool)> = Vec::new();
            for r in &group {
                let bot_responded = r.final_action != "IGNORE";
                if bot_responded {
                    n_resp_total += 1;
                } else {
                    n_sil_total += 1;
                }
                if r.degraded.is_some() {
                    continue;
                }
                let Some(label) = r.label.as_deref() else {
                    continue;
                };
                let Some((p_ignore, others)) = extract_calibration_probs(r) else {
                    continue;
                };
                let y = if label == "respond" { 1.0 } else { 0.0 };
                if bot_responded {
                    n_resp_labeled += 1;
                } else {
                    n_sil_labeled += 1;
                }
                samples.push((p_ignore, others, y, bot_responded));
            }
            if samples.is_empty() {
                continue;
            }

            // Inverse stratum sampling weights so stratified `gate-export` does not bias `gate_bias`.
            let w_resp_raw = if n_resp_labeled > 0 {
                n_resp_total.max(n_resp_labeled) as f64 / n_resp_labeled as f64
            } else {
                1.0
            };
            let w_sil_raw = if n_sil_labeled > 0 {
                n_sil_total.max(n_sil_labeled) as f64 / n_sil_labeled as f64
            } else {
                1.0
            };
            let raw_w_sum: f64 = samples
                .iter()
                .map(|(_, _, _, resp)| if *resp { w_resp_raw } else { w_sil_raw })
                .sum();
            let norm = if raw_w_sum > 0.0 {
                samples.len() as f64 / raw_w_sum
            } else {
                1.0
            };
            let weighted: Vec<CalibrationSample> = samples
                .into_iter()
                .map(|(p_ignore, others, y, resp)| CalibrationSample {
                    p_ignore,
                    others,
                    y,
                    weight: (if resp { w_resp_raw } else { w_sil_raw }) * norm,
                })
                .collect();

            let (brier_before, logloss_before) = eval_calibration_metrics(&weighted, 1.0, 0.0);
            let (platt_a, gate_bias) = fit_platt_and_bias(&weighted);
            let (brier_after, logloss_after) =
                eval_calibration_metrics(&weighted, platt_a, gate_bias);

            providers.push(ProviderCalibrationFit {
                provider: provider.to_string(),
                total_rows,
                labeled_respond: n_resp_labeled,
                labeled_silent: n_sil_labeled,
                platt_a,
                platt_b: 0.0,
                gate_bias,
                brier_before,
                brier_after,
                logloss_before,
                logloss_after,
                sufficient_samples: n_resp_labeled >= min_per && n_sil_labeled >= min_per,
            });
        }

        Self {
            min_labels_per_stratum: min_per,
            providers,
        }
    }
}

/// Bounds matching `PersonaRegistry` (`masks/<scope>.json` `gateBias` clamp in `src/persona/mod.rs`).
const GATE_BIAS_MIN: f64 = -1.5;
const GATE_BIAS_MAX: f64 = 1.5;
const PLATT_A_MIN: f64 = 0.25;
const PLATT_A_MAX: f64 = 4.0;

#[derive(Debug, Clone)]
struct CalibrationSample {
    p_ignore: Option<f64>,
    others: Vec<f64>,
    y: f64,
    weight: f64,
}

fn extract_calibration_probs(row: &GateDecisionRow) -> Option<(Option<f64>, Vec<f64>)> {
    if row.raw_probs.is_empty() {
        return None;
    }
    let p_ignore = row
        .raw_probs
        .get("IGNORE")
        .copied()
        .filter(|v| v.is_finite());
    let others: Vec<f64> = row
        .raw_probs
        .iter()
        .filter(|(k, v)| k.as_str() != "IGNORE" && v.is_finite())
        .map(|(_, &v)| v)
        .collect();
    if p_ignore.is_none() && others.is_empty() {
        return None;
    }
    Some((p_ignore, others))
}

/// Exact Stage 1 runtime multi-option `Choice` calibration + `LogitBias::Scalar(gate_bias)`
/// transform (`1.0 - calibrated_probabilities["IGNORE"]`) matching
/// `crate::decision::calibrate_and_apply_biases` bit-for-bit.
fn runtime_respond_prob(p_ignore: Option<f64>, others: &[f64], a: f64, gate_bias: f64) -> f64 {
    let other_sum: f64 = others
        .iter()
        .map(|&v| crate::decision::platt_calibrate(v, a, 0.0))
        .sum();
    let ign = match p_ignore {
        Some(v) => {
            let p_cal = crate::decision::platt_calibrate(v, a, 0.0);
            crate::decision::apply_log_odds_bias(p_cal, -gate_bias)
        }
        None => 0.0,
    };
    let total = (ign + other_sum).max(1e-9);
    (1.0 - (ign / total)).clamp(0.0, 1.0)
}

fn eval_calibration_metrics(samples: &[CalibrationSample], a: f64, bias: f64) -> (f64, f64) {
    let mut w_sum = 0.0;
    let mut brier = 0.0;
    let mut logloss = 0.0;
    for s in samples {
        let p = runtime_respond_prob(s.p_ignore, &s.others, a, bias).clamp(1e-7, 1.0 - 1e-7);
        w_sum += s.weight;
        brier += s.weight * (p - s.y).powi(2);
        logloss += s.weight * -(s.y * p.ln() + (1.0 - s.y) * (1.0 - p).ln());
    }
    if w_sum <= 0.0 {
        (0.0, 0.0)
    } else {
        (brier / w_sum, logloss / w_sum)
    }
}

fn regularized_objective(samples: &[CalibrationSample], a: f64, bias: f64, lambda: f64) -> f64 {
    let mut nll = 0.5 * lambda * ((a - 1.0).powi(2) + bias.powi(2));
    for s in samples {
        let p = runtime_respond_prob(s.p_ignore, &s.others, a, bias).clamp(1e-7, 1.0 - 1e-7);
        nll += s.weight * -(s.y * p.ln() + (1.0 - s.y) * (1.0 - p).ln());
    }
    nll
}

/// Damped L2-regularized Gauss-Newton + Armijo backtracking solver over the exact runtime
/// multi-option `Choice` calibration transform (`calibrate_and_apply_biases`), bounded to
/// `platt_a in [0.25, 4.0]` and `gate_bias in [-1.5, 1.5]` (matching `PersonaRegistry`).
fn fit_platt_and_bias(samples: &[CalibrationSample]) -> (f64, f64) {
    const LAMBDA: f64 = 1e-2;

    // Coarse 2D grid warm-start to avoid bad stationary points on the multi-option surface.
    let mut a = 1.0_f64;
    let mut bias = 0.0_f64;
    let mut best_obj = regularized_objective(samples, a, bias, LAMBDA);
    for &a0 in &[0.5, 1.0, 1.5, 2.25] {
        for &b0 in &[-1.2, -0.6, 0.0, 0.6, 1.2] {
            let obj = regularized_objective(samples, a0, b0, LAMBDA);
            if obj < best_obj {
                best_obj = obj;
                a = a0;
                bias = b0;
            }
        }
    }

    for _ in 0..40 {
        let mut g_a = LAMBDA * (a - 1.0);
        let mut g_b = LAMBDA * bias;
        let mut h_aa = LAMBDA;
        let mut h_ab = 0.0_f64;
        let mut h_bb = LAMBDA;

        for s in samples {
            let Some(v_ign) = s.p_ignore else {
                continue;
            };
            if s.others.is_empty() {
                continue;
            }
            let mut s_sum = 0.0_f64;
            let mut ds_da = 0.0_f64;
            for &v in &s.others {
                let vc = v.clamp(1e-6, 1.0 - 1e-6);
                let l_j = (vc / (1.0 - vc)).ln();
                let q_j = crate::decision::platt_calibrate(v, a, 0.0);
                s_sum += q_j;
                ds_da += q_j * (1.0 - q_j) * l_j;
            }
            let v_ign_c = v_ign.clamp(1e-6, 1.0 - 1e-6);
            let l_ign = (v_ign_c / (1.0 - v_ign_c)).ln();
            let q_ign = crate::decision::platt_calibrate(v_ign, a, 0.0);
            let ign = crate::decision::apply_log_odds_bias(q_ign, -bias);
            let total = (ign + s_sum).max(1e-9);
            let p = (s_sum / total).clamp(1e-7, 1.0 - 1e-7);

            let dq_ign_active = if (1e-6..=(1.0 - 1e-6)).contains(&q_ign) {
                l_ign
            } else {
                0.0
            };
            // Exact log-odds Jacobian wrt (a, bias):
            //   dp/da   = p * (1 - p) * (ds_da / s_sum - (1 - ign) * dq_ign_active)
            //   dp/db   = p * (1 - p) * (1 - ign)
            let j_a = (ds_da / s_sum.max(1e-12)) - (1.0 - ign) * dq_ign_active;
            let j_b = 1.0 - ign;

            let diff = p - s.y;
            let var = (p * (1.0 - p)).max(1e-6);
            g_a += s.weight * diff * j_a;
            g_b += s.weight * diff * j_b;
            h_aa += s.weight * var * j_a * j_a;
            h_ab += s.weight * var * j_a * j_b;
            h_bb += s.weight * var * j_b * j_b;
        }

        let det = h_aa * h_bb - h_ab * h_ab;
        if det.abs() < 1e-12 || !det.is_finite() {
            break;
        }
        let step_a = ((h_bb * g_a - h_ab * g_b) / det).clamp(-0.5, 0.5);
        let step_b = ((-h_ab * g_a + h_aa * g_b) / det).clamp(-0.5, 0.5);

        let mut accepted = false;
        let mut alpha = 1.0_f64;
        for _ in 0..10 {
            let next_a = (a - alpha * step_a).clamp(PLATT_A_MIN, PLATT_A_MAX);
            let next_b = (bias - alpha * step_b).clamp(GATE_BIAS_MIN, GATE_BIAS_MAX);
            let next_obj = regularized_objective(samples, next_a, next_b, LAMBDA);
            if next_obj < best_obj - 1e-12 {
                let delta = (next_a - a).abs() + (next_b - bias).abs();
                a = next_a;
                bias = next_b;
                best_obj = next_obj;
                accepted = true;
                if delta < 1e-6 {
                    return (
                        (a * 1000.0).round() / 1000.0,
                        (bias * 1000.0).round() / 1000.0,
                    );
                }
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    (
        ((a * 1000.0).round() / 1000.0).clamp(PLATT_A_MIN, PLATT_A_MAX),
        ((bias * 1000.0).round() / 1000.0).clamp(GATE_BIAS_MIN, GATE_BIAS_MAX),
    )
}

impl fmt::Display for GateCalibrationFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.providers.is_empty() {
            return writeln!(
                f,
                "No labelled non-degraded gate decisions with raw probabilities found. Run `serve <platform> --shadow`, `gate-export`, label, and `gate-import` first."
            );
        }
        writeln!(
            f,
            "Stage 1 Gate Calibration Fit (Platt `a` + `gate_bias` on IGNORE):"
        )?;
        for p in &self.providers {
            writeln!(
                f,
                "\nProvider: {} (total={}, labeled respond={}, silent={})",
                p.provider, p.total_rows, p.labeled_respond, p.labeled_silent
            )?;
            if !p.sufficient_samples {
                writeln!(
                    f,
                    "  WARNING: fewer than {} labels per stratum; treat fitted values as exploratory.",
                    self.min_labels_per_stratum
                )?;
            }
            writeln!(
                f,
                "  Fitted:  platt_a = {:.3}, platt_b = {:.3} (kept 0.0 for Choice), gate_bias = {:+.3}",
                p.platt_a, p.platt_b, p.gate_bias
            )?;
            writeln!(
                f,
                "  Brier:   {:.4} -> {:.4} | LogLoss: {:.4} -> {:.4}",
                p.brier_before, p.brier_after, p.logloss_before, p.logloss_after
            )?;
            writeln!(
                f,
                "  Config snippet (model-quirks.json `profiles.{}.calibration[\"gate.action\"]`):",
                p.provider
            )?;
            writeln!(
                f,
                "    {{\"method\": \"platt\", \"a\": {:.3}, \"b\": 0.0}}",
                p.platt_a
            )?;
            writeln!(
                f,
                "  Scope/Default gateBias snippet (`masks/<scope>.json`):"
            )?;
            writeln!(f, "    {{\"gateBias\": {:.3}}}", p.gate_bias)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn row(
        id: i64,
        final_action: &str,
        model_action: &str,
        label: Option<&str>,
    ) -> GateDecisionRow {
        let mut raw_probs = HashMap::new();
        if final_action == "IGNORE" {
            raw_probs.insert("IGNORE".into(), 0.80);
            raw_probs.insert("REPLY_FAST".into(), 0.20);
        } else {
            raw_probs.insert("IGNORE".into(), 0.20);
            raw_probs.insert("REPLY_FAST".into(), 0.80);
        }
        GateDecisionRow {
            decision_id: id,
            ts: 1_000 + id,
            scope_key: if id % 2 == 0 {
                "group/qq/1".into()
            } else {
                "group/qq/2".into()
            },
            provider: "decision-system0-rules".into(),
            model_action: model_action.into(),
            final_action: final_action.into(),
            model_prob: 0.8,
            entropy: 0.5,
            raw_probs,
            gate_bias: 0.0,
            mentions_bot: final_action != "IGNORE",
            degraded: (id == 1).then(|| "Timeout".to_string()),
            latency_ms: id as u64 * 10,
            shadow: true,
            label: label.map(str::to_string),
            posture: "balanced".into(),
        }
    }

    #[test]
    fn gate_fit_recovers_gate_bias_and_improves_brier_and_logloss() {
        // Synthetic over-eager classifier: predicts P(respond) = 0.75 on frames where humans
        // mostly want silence (only 20% respond), and P(respond) = 0.25 on silent frames (5% respond).
        let mut rows = Vec::new();
        for i in 0..40 {
            let mut raw = HashMap::new();
            raw.insert("IGNORE".into(), 0.25);
            raw.insert("REPLY_FAST".into(), 0.75);
            rows.push(GateDecisionRow {
                decision_id: i,
                ts: 1000 + i,
                scope_key: "group/qq/1".into(),
                provider: "decision-openai-luna".into(),
                model_action: "REPLY_FAST".into(),
                final_action: "REPLY_FAST".into(),
                model_prob: 0.75,
                entropy: 0.56,
                raw_probs: raw,
                gate_bias: 0.0,
                mentions_bot: false,
                degraded: None,
                latency_ms: 40,
                shadow: true,
                label: Some(if i < 8 { "respond" } else { "silent" }.into()),
                posture: "balanced".into(),
            });
        }
        for i in 40..80 {
            let mut raw = HashMap::new();
            raw.insert("IGNORE".into(), 0.75);
            raw.insert("REPLY_FAST".into(), 0.25);
            rows.push(GateDecisionRow {
                decision_id: i,
                ts: 1000 + i,
                scope_key: "group/qq/1".into(),
                provider: "decision-openai-luna".into(),
                model_action: "IGNORE".into(),
                final_action: "IGNORE".into(),
                model_prob: 0.75,
                entropy: 0.56,
                raw_probs: raw,
                gate_bias: 0.0,
                mentions_bot: false,
                degraded: None,
                latency_ms: 40,
                shadow: true,
                label: Some(if i < 42 { "respond" } else { "silent" }.into()),
                posture: "balanced".into(),
            });
        }
        let fit = GateCalibrationFit::from_rows(&rows, 30);
        assert_eq!(fit.providers.len(), 1);
        let p = &fit.providers[0];
        assert!(p.sufficient_samples);
        assert_eq!(p.platt_b, 0.0);
        assert!(
            p.gate_bias <= -1.0 && p.gate_bias >= -1.5,
            "over-eager classifier must yield negative gate_bias clamped to [-1.5, 1.5], got {}",
            p.gate_bias
        );
        assert!(
            p.brier_after < p.brier_before,
            "Brier must improve ({} -> {})",
            p.brier_before,
            p.brier_after
        );
        assert!(
            p.logloss_after < p.logloss_before,
            "LogLoss must improve ({} -> {})",
            p.logloss_before,
            p.logloss_after
        );
    }

    #[test]
    fn gate_fit_runtime_respond_prob_matches_decision_calibration_exactly() {
        use crate::config::CalibrationEntry;
        use crate::core::seams::LogitBias;
        use crate::core::types::{AnswerStatus, DecisionAnswer, DecisionQuestion};
        use crate::decision::calibrate_and_apply_biases;

        let cases = [
            (
                "2-option over-eager",
                vec![("IGNORE", 0.25), ("REPLY_FAST", 0.75)],
                1.0,
                -1.5,
            ),
            (
                "4-option multi-action",
                vec![
                    ("IGNORE", 0.30),
                    ("REPLY_FAST", 0.40),
                    ("DELEGATE_TASK", 0.20),
                    ("REACT_EMOJI", 0.10),
                ],
                1.45,
                -0.85,
            ),
            (
                "4-option positive bias",
                vec![
                    ("IGNORE", 0.72),
                    ("REPLY_FAST", 0.12),
                    ("DELEGATE_TASK", 0.10),
                    ("REACT_EMOJI", 0.06),
                ],
                0.65,
                1.25,
            ),
        ];

        for (label, dist, platt_a, gate_bias) in cases {
            let options: Vec<String> = dist.iter().map(|(k, _)| (*k).to_string()).collect();
            let raw_map: HashMap<String, f64> =
                dist.iter().map(|(k, v)| ((*k).to_string(), *v)).collect();
            let questions = vec![DecisionQuestion::Choice {
                name: "action".into(),
                instruction: "choose".into(),
                options,
                option_descriptions: HashMap::new(),
                calibration_key: Some("gate.action".into()),
            }];
            let mut answers = HashMap::from([(
                "action".to_string(),
                DecisionAnswer::Choice {
                    status: AnswerStatus::Ok,
                    choice: "IGNORE".into(),
                    raw_probabilities: raw_map.clone(),
                    calibrated_probabilities: HashMap::new(),
                    entropy: 0.0,
                },
            )]);
            let biases = HashMap::from([("action".to_string(), LogitBias::Scalar(gate_bias))]);
            let per_key = HashMap::from([(
                "gate.action".to_string(),
                CalibrationEntry {
                    method: Some("platt".into()),
                    a: platt_a,
                    b: 0.0,
                    target_fpr_threshold: None,
                    max_entropy: None,
                },
            )]);

            calibrate_and_apply_biases(&questions, &mut answers, &biases, 1.0, 0.0, &per_key);

            let DecisionAnswer::Choice {
                calibrated_probabilities,
                ..
            } = &answers["action"]
            else {
                panic!("expected Choice answer");
            };
            let runtime_p_resp = 1.0 - calibrated_probabilities["IGNORE"];

            let p_ignore = raw_map.get("IGNORE").copied();
            let others: Vec<f64> = raw_map
                .iter()
                .filter(|(k, _)| k.as_str() != "IGNORE")
                .map(|(_, &v)| v)
                .collect();
            let fit_p_resp = runtime_respond_prob(p_ignore, &others, platt_a, gate_bias);

            assert!(
                (fit_p_resp - runtime_p_resp).abs() < 1e-12,
                "{label}: gate-fit {fit_p_resp} diverged from runtime {runtime_p_resp}"
            );
        }
    }

    #[test]
    fn report_scales_each_stratum_back_to_its_true_size() {
        // 10 frames: the bot responds to 2 and stays silent on 8.
        let mut rows = vec![
            row(1, "REPLY_FAST", "REPLY_FAST", Some("respond")),
            row(2, "REPLY_FAST", "IGNORE", Some("silent")),
        ];
        // Of the 8 silent frames, 4 are labelled and 1 of those deserved a reply.
        rows.push(row(3, "IGNORE", "IGNORE", Some("respond")));
        for id in 4..=6 {
            rows.push(row(id, "IGNORE", "IGNORE", Some("silent")));
        }
        for id in 7..=10 {
            rows.push(row(id, "IGNORE", "IGNORE", None));
        }

        let report = GateReport::from_rows(&rows);
        assert_eq!((report.total, report.shadow, report.scopes), (10, 10, 2));
        assert_eq!(report.respond, 2);
        assert_eq!(report.overridden, 1);
        assert_eq!(report.by_provider["decision-system0-rules"], (10, 1));
        assert_eq!(report.precision(), Some(0.5));
        assert_eq!(report.miss_rate(), Some(0.25));
        // 2 * 0.5 = 1 true response; 8 * 0.25 = 2 missed; recall = 1 / 3.
        let recall = report.estimated_recall().unwrap();
        assert!((recall - 1.0 / 3.0).abs() < 1e-9, "recall was {recall}");
        assert_eq!((report.latency_p50_ms, report.latency_p95_ms), (50, 100));

        let text = report.to_string();
        assert!(text.contains("Too few labels"));
        assert!(text.contains("Shadow decisions never saw"));
    }

    #[test]
    fn unlabelled_log_reports_rates_but_no_quality_numbers() {
        let rows = vec![
            row(1, "IGNORE", "IGNORE", None),
            row(2, "REPLY_FAST", "REPLY_FAST", None),
        ];
        let report = GateReport::from_rows(&rows);
        assert_eq!(report.respond_rate(), 0.5);
        assert_eq!(report.precision(), None);
        assert_eq!(report.estimated_recall(), None);
        assert!(report.to_string().contains("Labels: none"));
        assert!(
            GateReport::from_rows(&[])
                .to_string()
                .contains("No gate decisions")
        );
    }
}
