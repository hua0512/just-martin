use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelQuirksConfig {
    pub decision_router: DecisionRouterConfig,
    /// Reusable custom gateway definitions (One API / New API / OpenRouter / LiteLLM / local vLLM & Ollama).
    #[serde(default)]
    pub gateways: HashMap<String, GatewayConfig>,
    #[serde(default)]
    pub roles: RoleRoutingConfig,
    pub profiles: HashMap<String, ProfileConfig>,
}

/// Reusable upstream gateway / relay configuration shared by any number of profiles.
/// Secrets stay in environment variables via `apiKeyEnv` and `headerEnvs`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GatewayConfig {
    /// Default wire protocol (`openai-compatible`, `anthropic-compatible`, `openai-transcribe`,
    /// `chat-audio`, `openai-embeddings`, `tavily`, `brave`, `searxng`, `perplexity-agent`).
    #[serde(default)]
    pub protocol: Option<String>,
    /// Base URL (e.g. `https://openrouter.ai/api/v1` or `http://127.0.0.1:11434/v1`).
    /// Standard protocol paths (`/chat/completions`, `/messages`, `/audio/transcriptions`, `/search`)
    /// are appended automatically unless already present.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional env var supplying `base_url` (e.g. `CUSTOM_GATEWAY_BASE_URL`, `LOCAL_VLLM_BASE_URL`).
    #[serde(default)]
    pub base_url_env: Option<String>,
    /// Optional env var supplying the API key / Bearer token.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// When `true` (e.g. local Ollama / vLLM), profiles activate even if `apiKeyEnv` is unset.
    #[serde(default)]
    pub auth_optional: bool,
    /// Static custom HTTP headers (e.g. `HTTP-Referer`, `X-Title`, `anthropic-beta`).
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Env-backed custom HTTP headers (`headerName -> ENV_VAR_NAME`, e.g. Azure `api-key`).
    #[serde(default)]
    pub header_envs: HashMap<String, String>,
    /// Extra top-level JSON fields merged into outbound LLM request bodies (e.g. `provider`, `reasoning_effort`).
    #[serde(default)]
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoleBinding {
    pub primary: String,
    #[serde(default)]
    pub fallback_chain: Vec<String>,
}

impl RoleBinding {
    pub fn ordered_profile_ids(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + self.fallback_chain.len());
        if !self.primary.trim().is_empty() {
            out.push(self.primary.clone());
        }
        for id in &self.fallback_chain {
            if !id.trim().is_empty() && !out.contains(id) {
                out.push(id.clone());
            }
        }
        out
    }
}

/// Declarative per-capability model & external-service bindings.
/// Each role resolves an ordered `primary + fallbackChain` against `ModelQuirksConfig::profiles`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoleRoutingConfig {
    pub voice_fast: Option<RoleBinding>,
    pub fast_tools: Option<RoleBinding>,
    pub planner_strong: Option<RoleBinding>,
    pub vision: Option<RoleBinding>,
    pub dreaming: Option<RoleBinding>,
    pub asr: Option<RoleBinding>,
    pub search: Option<RoleBinding>,
    pub embedding: Option<RoleBinding>,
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
    /// Wire protocol; optional when inheriting `protocol` from a named `gateway`.
    #[serde(default)]
    pub kind: String,
    /// Optional reference into `ModelQuirksConfig::gateways` to inherit `protocol`, `baseUrl`, `apiKeyEnv`, `headers`, `extraBody`.
    #[serde(default)]
    pub gateway: Option<String>,
    /// Explicit full endpoint URL (overrides `baseUrl` / `gateway.baseUrl`).
    pub endpoint: Option<String>,
    /// Optional env var supplying the full endpoint URL (e.g. `SEARXNG_ENDPOINT`).
    #[serde(default)]
    pub endpoint_env: Option<String>,
    /// Optional base URL (standard protocol path appended automatically).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional env var supplying `base_url`.
    #[serde(default)]
    pub base_url_env: Option<String>,
    /// Env var supplying the provider API key (secrets never live in JSON files).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// When `true`, profile activates even if `apiKeyEnv` is unset (e.g. local Ollama / vLLM).
    #[serde(default)]
    pub auth_optional: bool,
    pub model: Option<String>,
    /// Optional env var overriding `model` (e.g. `MODEL_VOICE_FAST`, `LOCAL_DECISION_MODEL`).
    #[serde(default)]
    pub model_env: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub header_envs: HashMap<String, String>,
    #[serde(default)]
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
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
    /// Optional ISO-639-1 language hint for ASR profiles (e.g. `"zh"`, `"en"`).
    #[serde(default)]
    pub language: Option<String>,
    /// For `chat-audio` ASR profiles: also request compact tone/emotion tag alongside transcript.
    #[serde(default)]
    pub extract_tone: bool,
    /// For search profiles (e.g. Tavily): `"basic"` or `"advanced"`.
    #[serde(default)]
    pub search_depth: Option<String>,
    /// Optional MRL output vector dimension for `openai-embeddings` profiles (clamped to `64..=1536`, e.g. `512`).
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// Per-profile minimum cosine similarity threshold for hybrid vector recall (candidates below are discarded before fusion).
    #[serde(default)]
    pub min_cosine: Option<f32>,
    /// Optional instruction prefix prepended to queries for asymmetric embedding models (e.g. `Qwen3-Embedding`).
    #[serde(default)]
    pub query_prefix: Option<String>,
    /// Optional instruction prefix prepended to wiki documents when embedding.
    #[serde(default)]
    pub document_prefix: Option<String>,
    /// Optional per-profile request timeout override in milliseconds.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub calibration: HashMap<String, CalibrationEntry>,
}

/// Fully resolved profile after merging inherited `GatewayConfig` defaults and environment lookups.
#[derive(Debug, Clone)]
pub struct ResolvedProfile {
    pub profile_id: String,
    pub kind: String,
    pub endpoint: String,
    pub api_key: String,
    pub api_key_env: Option<String>,
    pub model: Option<String>,
    pub headers: Vec<(String, String)>,
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub timeout_ms: Option<u64>,
}

/// Joins a gateway `base_url` with the protocol's standard API path unless `base_url` already
/// targets that path (or another explicit API endpoint suffix).
pub fn join_protocol_url(base_url: &str, protocol: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    let already_endpoint = [
        "/chat/completions",
        "/messages",
        "/audio/transcriptions",
        "/embeddings",
        "/decisions",
        "/systemone",
        "/decide",
        "/agent",
        "/search",
        "/llm/context",
    ]
    .iter()
    .any(|suffix| lower.ends_with(suffix));
    if already_endpoint {
        return trimmed.to_string();
    }
    match protocol {
        "openai-compatible" | "chat-audio" | "llm-as-jev" => format!("{trimmed}/chat/completions"),
        "anthropic-compatible" => format!("{trimmed}/messages"),
        "openai-transcribe" => format!("{trimmed}/audio/transcriptions"),
        "openai-embeddings" => format!("{trimmed}/embeddings"),
        "openai-decisions" => format!("{trimmed}/decisions"),
        "systemone" => format!("{trimmed}/systemone"),
        "jev-api" => format!("{trimmed}/decide"),
        "perplexity-agent" => format!("{trimmed}/agent"),
        "searxng" => format!("{trimmed}/search"),
        _ => trimmed.to_string(),
    }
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

    /// Resolves the per-profile cosine similarity floor (defaulting to `0.58` for higher-anisotropy
    /// Chinese/multilingual embeddings like `Qwen3-Embedding` / `BGE-M3` / `text-embedding-v4`,
    /// and `0.45` for OpenAI `text-embedding-3-*` / general models).
    pub fn effective_min_cosine(&self, model: Option<&str>) -> f32 {
        if let Some(c) = self.min_cosine
            && c.is_finite()
        {
            return c.clamp(0.05, 0.98);
        }
        let m = model
            .or(self.model.as_deref())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if m.contains("qwen")
            || m.contains("bge")
            || m.contains("text-embedding-v")
            || m.contains("gte")
            || m.contains("m3e")
        {
            0.58
        } else {
            0.45
        }
    }
}

impl ModelQuirksConfig {
    /// Resolves a profile against its optional `gateway` and environment lookup function.
    /// Returns `None` if no endpoint can be resolved, or if an `apiKeyEnv` is required (`!authOptional`)
    /// and unset/empty in the environment.
    pub fn resolve_profile_with_env<F>(
        &self,
        profile_id: &str,
        get_env: F,
    ) -> Option<ResolvedProfile>
    where
        F: Fn(&str) -> Option<String>,
    {
        self.resolve_profile_with_protocol_hint(profile_id, None, get_env)
    }

    /// Resolves an embedding profile (`roles.embedding`), ensuring that a profile inheriting a shared
    /// `"openai-compatible"` gateway (such as `local-vllm` or `custom-gateway`) automatically uses
    /// `"openai-embeddings"` (`/embeddings`) instead of `/chat/completions`.
    pub fn resolve_embedding_profile_with_env<F>(
        &self,
        profile_id: &str,
        get_env: F,
    ) -> Option<ResolvedProfile>
    where
        F: Fn(&str) -> Option<String>,
    {
        self.resolve_profile_with_protocol_hint(profile_id, Some("openai-embeddings"), get_env)
    }

    fn resolve_profile_with_protocol_hint<F>(
        &self,
        profile_id: &str,
        protocol_hint: Option<&str>,
        get_env: F,
    ) -> Option<ResolvedProfile>
    where
        F: Fn(&str) -> Option<String>,
    {
        let profile = self.profiles.get(profile_id)?;
        let gw = profile
            .gateway
            .as_deref()
            .and_then(|g| self.gateways.get(g));

        let non_empty_env = |name: &str| {
            get_env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };

        let kind = if !profile.kind.trim().is_empty() {
            let k = profile.kind.trim();
            if protocol_hint == Some("openai-embeddings") && k == "openai-compatible" {
                "openai-embeddings".to_string()
            } else {
                k.to_string()
            }
        } else if let Some(hint) = protocol_hint {
            hint.to_string()
        } else if let Some(p) = gw.and_then(|g| g.protocol.as_deref()).map(str::trim)
            && !p.is_empty()
        {
            p.to_string()
        } else {
            return None;
        };

        let explicit_endpoint = profile
            .endpoint_env
            .as_deref()
            .and_then(non_empty_env)
            .or_else(|| {
                profile
                    .endpoint
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        let resolved_base_url = profile
            .base_url_env
            .as_deref()
            .and_then(non_empty_env)
            .or_else(|| {
                profile
                    .base_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .or_else(|| {
                gw.and_then(|g| g.base_url_env.as_deref())
                    .and_then(non_empty_env)
            })
            .or_else(|| {
                gw.and_then(|g| g.base_url.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        let endpoint = match (explicit_endpoint, resolved_base_url) {
            (Some(ep), _) => ep,
            (None, Some(base)) => join_protocol_url(&base, &kind),
            (None, None) => return None,
        };

        let api_key_env = profile
            .api_key_env
            .as_deref()
            .or_else(|| gw.and_then(|g| g.api_key_env.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let auth_optional = profile.auth_optional || gw.is_some_and(|g| g.auth_optional);

        let api_key = match api_key_env.as_deref() {
            Some(env_name) => match non_empty_env(env_name) {
                Some(key) => key,
                None if auth_optional => String::new(),
                None => return None,
            },
            None => String::new(),
        };

        let model = profile
            .model_env
            .as_deref()
            .and_then(non_empty_env)
            .or_else(|| {
                profile
                    .model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        let mut merged_headers: HashMap<String, String> = HashMap::new();
        if let Some(g) = gw {
            for (k, v) in &g.headers {
                merged_headers.insert(k.clone(), v.clone());
            }
            for (k, env_name) in &g.header_envs {
                if let Some(val) = non_empty_env(env_name) {
                    merged_headers.insert(k.clone(), val);
                }
            }
        }
        for (k, v) in &profile.headers {
            merged_headers.insert(k.clone(), v.clone());
        }
        for (k, env_name) in &profile.header_envs {
            if let Some(val) = non_empty_env(env_name) {
                merged_headers.insert(k.clone(), val);
            }
        }
        let mut headers: Vec<(String, String)> = merged_headers.into_iter().collect();
        headers.sort_by(|a, b| a.0.cmp(&b.0));

        let extra_body = match (
            gw.and_then(|g| g.extra_body.as_ref()),
            profile.extra_body.as_ref(),
        ) {
            (None, None) => None,
            (Some(gb), None) => Some(gb.clone()),
            (None, Some(pb)) => Some(pb.clone()),
            (Some(gb), Some(pb)) => {
                let mut merged = gb.clone();
                for (k, v) in pb {
                    merged.insert(k.clone(), v.clone());
                }
                Some(merged)
            }
        };

        let timeout_ms = profile.timeout_ms.or_else(|| gw.and_then(|g| g.timeout_ms));

        Some(ResolvedProfile {
            profile_id: profile_id.to_string(),
            kind,
            endpoint,
            api_key,
            api_key_env,
            model,
            headers,
            extra_body,
            timeout_ms,
        })
    }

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

    /// Loads config along with `is_example_fallback` (`true` only when falling back to the checked-in
    /// `config/model-quirks.example.json` rather than an operator-supplied config file).
    /// Respects `JUST_MARTIN_MODEL_CONFIG` / `MODEL_CONFIG_PATH` overrides.
    pub fn load_with_source() -> Option<(Self, bool)> {
        for env_key in ["JUST_MARTIN_MODEL_CONFIG", "MODEL_CONFIG_PATH"] {
            if let Ok(path) = env::var(env_key)
                && !path.trim().is_empty()
                && Path::new(path.trim()).exists()
                && let Ok(cfg) = Self::load_from_file(path.trim())
            {
                return Some((cfg, false));
            }
        }
        if Path::new("config/model-quirks.json").exists()
            && let Ok(cfg) = Self::load_from_file("config/model-quirks.json")
        {
            return Some((cfg, false));
        }
        if Path::new("config/model-quirks.example.json").exists()
            && let Ok(cfg) = Self::load_from_file("config/model-quirks.example.json")
        {
            return Some((cfg, true));
        }
        None
    }

    pub fn load_default_or_example() -> Option<Self> {
        Self::load_with_source().map(|(c, _)| c)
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
        assert!(cfg.gateways.contains_key("custom-gateway"));
        assert!(cfg.gateways.contains_key("openrouter"));
        assert!(cfg.gateways.contains_key("local-vllm"));
        let local = &cfg.profiles["decision-local-logprobs"];
        assert!(local.disable_thinking);
        assert!((local.request_temperature - 1.0).abs() < 1e-6);
        assert!((local.logit_temperature - 1.75).abs() < 1e-6);
        assert_eq!(
            cfg.roles.voice_fast.as_ref().map(|r| r.primary.as_str()),
            Some("chat-fast")
        );
        assert_eq!(
            cfg.roles.fast_tools.as_ref().map(|r| r.primary.as_str()),
            Some("tools-fast")
        );
        assert_eq!(
            cfg.roles
                .planner_strong
                .as_ref()
                .map(|r| r.primary.as_str()),
            Some("agent-strong")
        );
        assert_eq!(
            cfg.roles.vision.as_ref().map(|r| r.primary.as_str()),
            Some("vision-qwen-vl")
        );
        assert_eq!(
            cfg.roles.asr.as_ref().map(|r| r.primary.as_str()),
            Some("asr-qwen3-flash")
        );
        assert_eq!(
            cfg.roles.search.as_ref().map(|r| r.primary.as_str()),
            Some("search-searxng")
        );
        assert_eq!(
            cfg.roles.embedding.as_ref().map(|r| r.primary.as_str()),
            Some("embed-local-qwen3")
        );
    }

    #[test]
    fn resolves_custom_gateway_base_url_headers_extra_body_and_keyless_local_vllm() {
        let raw = r#"{
          "decisionRouter": { "primary": "decision-system0-rules" },
          "gateways": {
            "my-relay": {
              "protocol": "openai-compatible",
              "baseUrlEnv": "RELAY_URL",
              "apiKeyEnv": "RELAY_KEY",
              "headers": { "X-Title": "just-martin" },
              "headerEnvs": { "X-Tenant": "RELAY_TENANT" },
              "extraBody": { "reasoning_effort": "medium" }
            },
            "local-ollama": {
              "protocol": "openai-compatible",
              "baseUrl": "http://127.0.0.1:11434/v1",
              "authOptional": true
            }
          },
          "profiles": {
            "custom-strong": {
              "gateway": "my-relay",
              "modelEnv": "CUSTOM_STRONG_MODEL",
              "model": "default-model",
              "extraBody": { "max_reasoning_tokens": 2048 }
            },
            "local-fast": {
              "gateway": "local-ollama",
              "model": "qwen3.5:14b"
            }
          }
        }"#;
        let cfg: ModelQuirksConfig = serde_json::from_str(raw).unwrap();

        let env_map = HashMap::from([
            ("RELAY_URL", "https://relay.example.com/v1/"),
            ("RELAY_KEY", "sk-relay-123"),
            ("RELAY_TENANT", "team-alpha"),
            ("CUSTOM_STRONG_MODEL", "anthropic/claude-sonnet-5-5"),
        ]);
        let lookup = |k: &str| env_map.get(k).map(|v| (*v).to_string());

        let resolved = cfg
            .resolve_profile_with_env("custom-strong", lookup)
            .expect("custom-strong resolves");
        assert_eq!(resolved.kind, "openai-compatible");
        assert_eq!(
            resolved.endpoint,
            "https://relay.example.com/v1/chat/completions"
        );
        assert_eq!(resolved.api_key, "sk-relay-123");
        assert_eq!(
            resolved.model.as_deref(),
            Some("anthropic/claude-sonnet-5-5")
        );
        assert!(
            resolved
                .headers
                .contains(&("X-Title".to_string(), "just-martin".to_string()))
        );
        assert!(
            resolved
                .headers
                .contains(&("X-Tenant".to_string(), "team-alpha".to_string()))
        );
        let eb = resolved.extra_body.as_ref().unwrap();
        assert_eq!(eb["reasoning_effort"], "medium");
        assert_eq!(eb["max_reasoning_tokens"], 2048);

        // Keyless local gateway activates cleanly without any API key!
        let local = cfg
            .resolve_profile_with_env("local-fast", |_| None)
            .expect("keyless local-fast resolves");
        assert_eq!(local.endpoint, "http://127.0.0.1:11434/v1/chat/completions");
        assert!(local.api_key.is_empty());
        assert_eq!(local.model.as_deref(), Some("qwen3.5:14b"));

        // Protocol URL join is idempotent when full endpoint is already provided
        assert_eq!(
            join_protocol_url(
                "https://relay.example.com/v1/messages",
                "anthropic-compatible"
            ),
            "https://relay.example.com/v1/messages"
        );
        assert_eq!(
            join_protocol_url("https://relay.example.com/v1", "anthropic-compatible"),
            "https://relay.example.com/v1/messages"
        );
        assert_eq!(
            join_protocol_url("https://relay.example.com/v1", "openai-embeddings"),
            "https://relay.example.com/v1/embeddings"
        );
        assert_eq!(
            join_protocol_url(
                "https://relay.example.com/v1/embeddings",
                "openai-embeddings"
            ),
            "https://relay.example.com/v1/embeddings"
        );
    }

    #[test]
    fn embedding_profile_inheriting_openai_compatible_gateway_joins_embeddings_endpoint() {
        let raw = r#"{
          "decisionRouter": { "primary": "decision-system0-rules" },
          "gateways": {
            "local-vllm": {
              "protocol": "openai-compatible",
              "baseUrl": "http://127.0.0.1:11434/v1",
              "authOptional": true
            }
          },
          "roles": {
            "embedding": { "primary": "local-embed" }
          },
          "profiles": {
            "local-embed": {
              "gateway": "local-vllm",
              "model": "Qwen3-Embedding-0.6B",
              "dimensions": 512
            },
            "openai-embed": {
              "kind": "openai-embeddings",
              "endpoint": "https://api.openai.com/v1/embeddings",
              "model": "text-embedding-3-small"
            }
          }
        }"#;
        let cfg: ModelQuirksConfig = serde_json::from_str(raw).unwrap();
        let resolved = cfg
            .resolve_embedding_profile_with_env("local-embed", |_| None)
            .expect("keyless local embedding profile resolves");
        assert_eq!(resolved.kind, "openai-embeddings");
        assert_eq!(resolved.endpoint, "http://127.0.0.1:11434/v1/embeddings");
        assert!((cfg.profiles["local-embed"].effective_min_cosine(None) - 0.58).abs() < 1e-6);
        assert!((cfg.profiles["openai-embed"].effective_min_cosine(None) - 0.45).abs() < 1e-6);
    }
}
