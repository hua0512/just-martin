use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelQuirksConfig {
    pub decision_router: DecisionRouterConfig,
    pub profiles: HashMap<String, ProfileConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionRouterConfig {
    pub primary: String,
    #[serde(default)]
    pub fallback_chain: Vec<String>,
    #[serde(default = "default_deadline_ms")]
    pub live_deadline_ms: u64,
    #[serde(default)]
    pub circuit_breaker: CircuitBreakerConfig,
}

fn default_deadline_ms() -> u64 {
    300
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CircuitBreakerConfig {
    #[serde(default = "default_failure_ratio")]
    pub failure_ratio_threshold: f64,
    #[serde(default = "default_window_seconds")]
    pub window_seconds: u64,
    #[serde(default = "default_open_duration_ms")]
    pub open_duration_ms: u64,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_ratio_threshold: default_failure_ratio(),
            window_seconds: default_window_seconds(),
            open_duration_ms: default_open_duration_ms(),
        }
    }
}

fn default_failure_ratio() -> f64 {
    0.3
}
fn default_window_seconds() -> u64 {
    20
}
fn default_open_duration_ms() -> u64 {
    30_000
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationEntry {
    pub method: Option<String>,
    #[serde(default = "default_one")]
    pub a: f64,
    #[serde(default)]
    pub b: f64,
    pub target_fpr_threshold: Option<f64>,
    pub max_entropy: Option<f64>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfileConfig {
    pub kind: String,
    pub endpoint: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub supports_native_batch: bool,
    #[serde(default = "default_batch")]
    pub max_batch_questions: usize,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub disable_thinking: bool,
    #[serde(default = "default_one")]
    pub request_temperature: f64,
    #[serde(default = "default_one")]
    pub logit_temperature: f64,
    #[serde(default = "default_top_logprobs")]
    pub top_logprobs: u8,
    #[serde(default = "default_max_unassigned")]
    pub max_unassigned_mass: f64,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub supports_prefix_caching: bool,
    #[serde(default)]
    pub cache_control_breakpoints: Vec<String>,
    #[serde(default)]
    pub max_tool_steps: Option<usize>,
    #[serde(default)]
    pub calibration: HashMap<String, CalibrationEntry>,
}

fn default_batch() -> usize {
    16
}
fn default_top_logprobs() -> u8 {
    16
}
fn default_max_unassigned() -> f64 {
    0.25
}

impl ProfileConfig {
    pub fn default_platt(&self) -> (f64, f64) {
        self.calibration
            .get("default")
            .map(|c| (c.a, c.b))
            .unwrap_or((1.0, 0.0))
    }

    pub fn platt_for(&self, key: Option<&str>) -> (f64, f64) {
        if let Some(k) = key
            && let Some(entry) = self.calibration.get(k)
        {
            return (entry.a, entry.b);
        }
        self.default_platt()
    }

    pub fn slow_gate_thresholds(&self) -> (f64, f64) {
        let entry = self
            .calibration
            .get("gate.action")
            .or_else(|| self.calibration.get("gate.delegate_slow"));
        let min_prob = entry.and_then(|e| e.target_fpr_threshold).unwrap_or(0.78);
        let max_ent = entry.and_then(|e| e.max_entropy).unwrap_or(0.55);
        (min_prob, max_ent)
    }

    pub fn vision_threshold(&self) -> f64 {
        self.calibration
            .get("gate.inspect_vision")
            .and_then(|e| e.target_fpr_threshold)
            .unwrap_or(0.78)
    }
}

impl ModelQuirksConfig {
    /// Collects calibrated `(min_prob, max_entropy)` slow-gate thresholds keyed by profile/provider ID
    /// so `SocialEngine` applies the exact thresholds of whichever provider actually served Stage 1.
    pub fn provider_slow_gate_thresholds(&self) -> HashMap<String, (f64, f64)> {
        self.profiles
            .iter()
            .map(|(id, profile)| (id.clone(), profile.slow_gate_thresholds()))
            .collect()
    }

    /// Collects calibrated `inspect_vision` thresholds keyed by profile/provider ID.
    pub fn provider_vision_thresholds(&self) -> HashMap<String, f64> {
        self.profiles
            .iter()
            .map(|(id, profile)| (id.clone(), profile.vision_threshold()))
            .collect()
    }
    pub fn load_from_file(
        path: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let raw = fs::read_to_string(path)?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    pub fn load_default_or_example() -> Option<Self> {
        for candidate in [
            "config/model-quirks.json",
            "config/model-quirks.example.json",
        ] {
            if Path::new(candidate).exists()
                && let Ok(cfg) = Self::load_from_file(candidate)
            {
                return Some(cfg);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_example_model_quirks_json() {
        let cfg = ModelQuirksConfig::load_from_file("config/model-quirks.example.json").unwrap();
        assert_eq!(cfg.decision_router.primary, "decision-openai-luna");
        assert!(cfg.profiles.contains_key("decision-jev"));
        assert!(cfg.profiles.contains_key("decision-local-logprobs"));
        let local = &cfg.profiles["decision-local-logprobs"];
        assert!(local.disable_thinking);
        assert!((local.request_temperature - 1.0).abs() < 1e-6);
        assert!((local.logit_temperature - 1.75).abs() < 1e-6);
    }
}
