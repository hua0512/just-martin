//! Measurement of the Stage 1 gate on real traffic.
//!
//! Every classified frame is logged to `gate_decisions`, whether the bot was live or running in
//! observe-only shadow mode. A human then judges a sample (`gate-export` / `gate-import`), and
//! this module turns the log plus those labels into the numbers that say whether the gate is any
//! good: how often the bot would speak, how often a human agrees it should have, and how often it
//! stayed silent when a reply was wanted.

use crate::memory::store::GateDecisionRow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Below this many labels in a stratum the rate printed for it is noise, and the report says so.
const MIN_LABELS_PER_STRATUM: usize = 30;

#[derive(Debug, Default, Clone, PartialEq)]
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
        (hits + misses > 0.0).then(|| hits / (hits + misses))
    }
}

fn ratio(part: usize, whole: usize) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        id: i64,
        final_action: &str,
        model_action: &str,
        label: Option<&str>,
    ) -> GateDecisionRow {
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
            mentions_bot: final_action != "IGNORE",
            degraded: (id == 1).then(|| "Timeout".to_string()),
            latency_ms: id as u64 * 10,
            shadow: true,
            label: label.map(str::to_string),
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
