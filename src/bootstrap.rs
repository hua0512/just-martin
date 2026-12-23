//! Declarative provider, firewall, runtime, and adapter assembly from config files and environment.
//!
//! Lifts all runtime wiring out of the CLI binary so library consumers can instantiate
//! production [`ModelSuite`]s, [`ScopeFirewall`]s, and platform [`crate::runtime::LiveAdapter`]s
//! in a single call or customize individual seams via [`crate::api::HarnessBuilder`].

use crate::adapters::discord::{DiscordAdapter, DiscordConfig};
use crate::adapters::onebot_v11::{OneBotV11Adapter, OneBotV11Config};
use crate::adapters::telegram::{TelegramAdapter, TelegramConfig};
use crate::cognition::anthropic::{AnthropicCompatibleLlm, AnthropicConfig};
use crate::cognition::{
    ChatModelSeamAdapter, LlmTierConfig, MockFastLlm, OpenAiCompatibleLlm, RoleBackend,
    RoleLlmRouter, SocialEngine,
};
use crate::config::{
    ModelQuirksConfig, ProfileConfig, ResolvedProfile, RoleBinding, TelemetryBudgetConfig,
    join_protocol_url,
};
use crate::core::seams::{AsrSeam, DecisionSeam, EmbeddingSeam, LlmSeam, SearchDepth, SearchSeam};
use crate::core::types::LlmTier;
use crate::decision::{
    DecisionRouter, JevApiProvider, LlmAsJevProvider, OpenAiDecisionsProvider, System0RulesProvider,
};
use crate::harness::firewall::ScopeFirewall;
use crate::memory::embedding::{
    FallbackEmbeddingRouter, OpenAiEmbeddingConfig, OpenAiEmbeddingProvider,
};
use crate::runtime::{ProactiveConfig, RuntimeConfig};
use crate::skills::asr::{ChatAudioAsr, FallbackAsrRouter, OpenAiAudioTranscribeAsr};
use crate::skills::search::{
    BraveSearchProvider, FallbackSearchRouter, PerplexityAgentSearchProvider,
    SearxngSearchProvider, TavilySearchProvider,
};
use crate::stickers::{StickerEngineConfig, StickerIntakeMode, StickerSelectorMode};
use martin_agent::EventBus;
use martin_ai::{ChatModel, ModelRouter};
use martin_kernel::ScopeAuthority;
use std::collections::{HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Default neutral fallback persona when `data/persona` is absent. Written so it works for a chat
/// in any language.
pub const DEFAULT_PERSONA: &str = r#"You are Martin, a real, low-key member of this chat with your own opinions, and a personal helper when asked.
Rules:
1. Reply in the language of the chat, in short everyday sentences. No customer-service tone, no numbered lists in casual chat, no stock openers like "Great question!".
2. Keep your own view. Do not back down or apologise unless someone gives you new evidence.
3. Never bring anything from a private chat into a group chat."#;

/// Reads and trims a non-empty environment variable.
pub fn env_non_empty(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse_csv_env(name: &str) -> Vec<String> {
    env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Constructs a [`ScopeFirewall`] seeded from `OWNER_*_IDS` and `TRUSTED_*_IDS` environment variables.
pub fn build_firewall_from_env() -> ScopeFirewall {
    let mut owners = HashMap::new();
    owners.insert("local-sim".to_string(), vec!["owner".to_string()]);
    owners.insert("webui".to_string(), vec!["owner".to_string()]);
    for (platform, var) in [
        ("telegram", "OWNER_TELEGRAM_IDS"),
        ("qq", "OWNER_QQ_IDS"),
        ("discord", "OWNER_DISCORD_IDS"),
    ] {
        let ids = parse_csv_env(var);
        if !ids.is_empty() {
            owners.insert(platform.to_string(), ids);
        }
    }

    let mut trusted = HashMap::new();
    for (platform, var) in [
        ("telegram", "TRUSTED_TELEGRAM_IDS"),
        ("qq", "TRUSTED_QQ_IDS"),
        ("discord", "TRUSTED_DISCORD_IDS"),
    ] {
        let ids = parse_csv_env(var);
        if !ids.is_empty() {
            trusted.insert(platform.to_string(), ids);
        }
    }

    ScopeFirewall::new(owners, trusted)
}

/// Complete provider bundle (System 1 decisions, System 2 LLMs, ASR, Search, and Embeddings).
#[derive(Clone)]
pub struct ModelSuite {
    pub quirks_config: Option<ModelQuirksConfig>,
    pub is_example_fallback: bool,
    pub decision_router: Arc<DecisionRouter>,
    pub llm: Arc<dyn LlmSeam>,
    pub role_router: Option<Arc<RoleLlmRouter>>,
    pub live_llm: bool,
    pub asr: Option<Arc<dyn AsrSeam>>,
    pub tts: Option<Arc<dyn crate::core::seams::TtsSeam>>,
    pub sandbox: Option<Arc<dyn crate::core::seams::SandboxSeam>>,
    pub search: Option<Arc<dyn SearchSeam>>,
    pub embedding: Option<Arc<dyn EmbeddingSeam>>,
    pub telemetry_config: TelemetryBudgetConfig,
}

impl ModelSuite {
    /// Auto-discovers providers from `config/model-quirks.json` (or `.example.json`) and environment overrides.
    pub fn from_env() -> Self {
        let (quirks_cfg, is_example_fallback) = match ModelQuirksConfig::load_with_source() {
            Some((cfg, is_example)) => (Some(cfg), is_example),
            None => (None, false),
        };
        Self::from_quirks(quirks_cfg, is_example_fallback)
    }

    /// Loads providers from an explicit `model-quirks.json` file path plus environment secrets.
    pub fn from_config_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let cfg = ModelQuirksConfig::load_from_file(path).map_err(|e| e.to_string())?;
        Ok(Self::from_quirks(Some(cfg), false))
    }

    /// Pure offline deterministic suite (`System0RulesProvider` + `MockFastLlm`), requiring zero API keys.
    pub fn offline_mock() -> Self {
        let chain: Vec<Arc<dyn DecisionSeam>> = vec![Arc::new(System0RulesProvider::new())];
        let decision_router = Arc::new(DecisionRouter::new(chain, Duration::from_millis(100)));
        Self {
            quirks_config: None,
            is_example_fallback: false,
            decision_router,
            llm: Arc::new(MockFastLlm),
            role_router: None,
            live_llm: false,
            asr: None,
            tts: None,
            sandbox: None,
            search: None,
            embedding: None,
            telemetry_config: TelemetryBudgetConfig::default().sanitized(),
        }
    }

    /// Wraps any [`martin_ai::ChatModel`] (custom, OpenAI, Anthropic, or mock) into a full [`ModelSuite`]
    /// whose tool loops execute via [`martin_agent::AgentLoopRunner`].
    pub fn from_chat_model(
        model: Arc<dyn ChatModel>,
        events: EventBus,
        authority: ScopeAuthority,
    ) -> Self {
        Self::from_model_router(ModelRouter::uniform("custom", model), events, authority)
    }

    /// Wraps a multi-role [`martin_ai::ModelRouter`] into a full [`ModelSuite`].
    pub fn from_model_router(
        router: ModelRouter,
        events: EventBus,
        authority: ScopeAuthority,
    ) -> Self {
        let chain: Vec<Arc<dyn DecisionSeam>> = vec![Arc::new(System0RulesProvider::new())];
        let decision_router = Arc::new(DecisionRouter::new(chain, Duration::from_millis(200)));
        let adapter = ChatModelSeamAdapter::new(router, events, authority);
        Self {
            quirks_config: None,
            is_example_fallback: false,
            decision_router,
            llm: Arc::new(adapter),
            role_router: None,
            live_llm: true,
            asr: None,
            tts: None,
            sandbox: None,
            search: None,
            embedding: None,
            telemetry_config: TelemetryBudgetConfig::default().sanitized(),
        }
    }

    /// Builds a [`ModelSuite`] from an already-loaded [`ModelQuirksConfig`].
    pub fn from_quirks(
        quirks_config: Option<ModelQuirksConfig>,
        is_example_fallback: bool,
    ) -> Self {
        let cfg_ref = quirks_config.as_ref();
        let decision_router = build_decision_router(cfg_ref, is_example_fallback);
        let BuiltLlm {
            llm,
            router: role_router,
            live_llm,
        } = build_llm(cfg_ref, is_example_fallback);
        let asr = build_asr(cfg_ref, is_example_fallback);
        let tts = build_tts(cfg_ref, is_example_fallback);
        let sandbox = build_sandbox(cfg_ref, is_example_fallback);
        let search = build_search(cfg_ref);
        let embedding = build_embedding(cfg_ref, is_example_fallback);
        let telemetry_config = quirks_config
            .as_ref()
            .map(|c| c.telemetry.clone())
            .unwrap_or_default()
            .with_env_overrides()
            .sanitized();
        Self {
            quirks_config,
            is_example_fallback,
            decision_router,
            llm,
            role_router,
            live_llm,
            asr,
            tts,
            sandbox,
            search,
            embedding,
            telemetry_config,
        }
    }
}

/// Builds opt-in [`crate::core::seams::SandboxSeam`] from `sandbox` in `model-quirks.json` (default OFF).
pub fn build_sandbox(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> Option<Arc<dyn crate::core::seams::SandboxSeam>> {
    if is_example_fallback {
        return None;
    }
    let cfg = cfg?;
    crate::skills::sandbox::build_sandbox_seam_from_config(&cfg.sandbox, env_non_empty)
}

/// Builds opt-in [`crate::core::seams::TtsSeam`] from `roles.tts` in `model-quirks.json` (default OFF).
pub fn build_tts(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> Option<Arc<dyn crate::core::seams::TtsSeam>> {
    if is_example_fallback {
        return None;
    }
    let cfg = cfg?;
    crate::skills::tts::build_tts_seam_from_quirks(cfg, env_non_empty)
}

/// Builds [`DecisionRouter`] from `model-quirks.json` and environment variables.
pub fn build_decision_router(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> Arc<DecisionRouter> {
    let mut chain: Vec<Arc<dyn DecisionSeam>> = Vec::new();
    let deadline_ms = env_non_empty("DECISION_DEADLINE_MS")
        .and_then(|v| v.parse::<u64>().ok())
        .map(|ms| ms.clamp(100, 15_000))
        .unwrap_or_else(|| {
            cfg.map(|c| c.decision_router.live_deadline_ms)
                .unwrap_or(300)
        });
    let breaker_cfg = cfg
        .map(|c| c.decision_router.circuit_breaker.clone())
        .unwrap_or_default();

    let ordered_ids: Vec<String> = match cfg {
        Some(c) => {
            let mut ids = vec![c.decision_router.primary.clone()];
            ids.extend(c.decision_router.fallback_chain.iter().cloned());
            ids
        }
        None => vec![
            "decision-openai-luna".into(),
            "decision-jev".into(),
            "decision-local-logprobs".into(),
            "decision-system0-rules".into(),
        ],
    };

    let mut has_system0 = false;
    for id in ordered_ids {
        let profile = cfg.and_then(|c| c.profiles.get(&id));
        let resolved = cfg.and_then(|c| c.resolve_profile_with_env(&id, env_non_empty));
        let kind = resolved
            .as_ref()
            .map(|r| r.kind.as_str())
            .or_else(|| profile.map(|p| p.kind.as_str()).filter(|k| !k.is_empty()))
            .unwrap_or(id.as_str());
        let (pa, pb) = profile.map(|p| p.default_platt()).unwrap_or((1.0, 0.0));
        let per_key_cal = profile.map(|p| p.calibration.clone()).unwrap_or_default();

        match kind {
            "openai-decisions" | "decision-openai-luna" => {
                let explicit_ep = env_non_empty("OPENAI_DECISIONS_ENDPOINT");
                if is_example_fallback
                    && env_non_empty("CUSTOM_GATEWAY_BASE_URL").is_some()
                    && explicit_ep.is_none()
                {
                    continue;
                }
                let api_key = env_non_empty("OPENAI_DECISIONS_API_KEY")
                    .or_else(|| {
                        resolved
                            .as_ref()
                            .map(|r| r.api_key.clone())
                            .filter(|k| !k.is_empty())
                    })
                    .or_else(|| env_non_empty("OPENAI_API_KEY"))
                    .or_else(|| {
                        explicit_ep
                            .as_ref()
                            .and_then(|_| env_non_empty("CUSTOM_GATEWAY_API_KEY"))
                    });
                if let Some(api_key) = api_key {
                    let endpoint = explicit_ep
                        .map(|ep| join_protocol_url(&ep, "openai-decisions"))
                        .or_else(|| resolved.as_ref().map(|r| r.endpoint.clone()))
                        .unwrap_or_else(|| "https://api.openai.com/v1/decisions".to_string());
                    let model = env_non_empty("OPENAI_DECISIONS_MODEL")
                        .or_else(|| resolved.as_ref().and_then(|r| r.model.clone()))
                        .unwrap_or_else(|| "gpt-6-luna".to_string());
                    chain.push(Arc::new(
                        OpenAiDecisionsProvider::new(endpoint, api_key, model, pa, pb)
                            .with_profile_id(id.clone())
                            .with_calibration(per_key_cal),
                    ));
                }
            }
            "jev-api" | "systemone" | "decision-jev" => {
                let explicit_ep = env_non_empty("JEV_ENDPOINT");
                let explicit_model =
                    env_non_empty("JEV_MODEL").or_else(|| env_non_empty("SYSTEMONE_MODEL"));
                let custom_gw_sys1 = explicit_model
                    .as_ref()
                    .and_then(|_| env_non_empty("CUSTOM_GATEWAY_BASE_URL"))
                    .map(|base| join_protocol_url(&base, "systemone"));
                let has_explicit_target = explicit_ep.is_some() || custom_gw_sys1.is_some();

                let api_key = env_non_empty("JEV_API_KEY")
                    .or_else(|| {
                        resolved
                            .as_ref()
                            .map(|r| r.api_key.clone())
                            .filter(|k| !k.is_empty())
                    })
                    .or_else(|| {
                        if has_explicit_target {
                            env_non_empty("CUSTOM_GATEWAY_API_KEY").or(Some(String::new()))
                        } else {
                            None
                        }
                    });
                if let Some(api_key) = api_key {
                    let endpoint = explicit_ep
                        .map(|ep| {
                            if explicit_model.is_some() || kind == "systemone" {
                                join_protocol_url(&ep, "systemone")
                            } else {
                                join_protocol_url(&ep, "jev-api")
                            }
                        })
                        .or(custom_gw_sys1)
                        .or_else(|| resolved.as_ref().map(|r| r.endpoint.clone()))
                        .unwrap_or_else(|| "https://api.typesafe.ai/v1/decide".to_string());
                    let model =
                        explicit_model.or_else(|| resolved.as_ref().and_then(|r| r.model.clone()));
                    let supports_vision = match env_non_empty("JEV_SUPPORTS_VISION") {
                        Some(v) => {
                            matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
                        }
                        None => {
                            profile.is_some_and(|p| p.supports_vision)
                                || model.as_deref().is_some_and(|m| {
                                    let low = m.to_ascii_lowercase();
                                    low.starts_with("subq-snap")
                                        || low.starts_with("gemini-decision")
                                })
                        }
                    };
                    let mut provider = JevApiProvider::new(endpoint, api_key, pa, pb)
                        .with_profile_id(id.clone())
                        .with_supports_vision(supports_vision)
                        .with_calibration(per_key_cal);
                    if let Some(m) = model {
                        provider = provider.with_model(m);
                    }
                    chain.push(Arc::new(provider));
                }
            }
            "llm-as-jev" | "decision-local-logprobs" => {
                let endpoint = env_non_empty("LOCAL_DECISION_ENDPOINT")
                    .or_else(|| resolved.as_ref().map(|r| r.endpoint.clone()));
                if let Some(endpoint) = endpoint {
                    let api_key = env_non_empty("LOCAL_DECISION_API_KEY")
                        .or_else(|| resolved.as_ref().map(|r| r.api_key.clone()))
                        .unwrap_or_default();
                    let model = env_non_empty("LOCAL_DECISION_MODEL")
                        .or_else(|| resolved.as_ref().and_then(|r| r.model.clone()))
                        .unwrap_or_else(|| "qwen3-4b-instruct".to_string());
                    let disable_thinking = profile.is_none_or(|p| p.disable_thinking);
                    let req_temp = profile.map(|p| p.request_temperature).unwrap_or(1.0);
                    let logit_temp = profile.map(|p| p.logit_temperature).unwrap_or(1.75);
                    let top_lp = profile.map(|p| p.top_logprobs).unwrap_or(16);
                    let max_um = profile.map(|p| p.max_unassigned_mass).unwrap_or(0.25);
                    chain.push(Arc::new(
                        LlmAsJevProvider::new(
                            endpoint,
                            api_key,
                            model,
                            disable_thinking,
                            req_temp,
                            logit_temp,
                            top_lp,
                            max_um,
                            pa,
                            pb,
                        )
                        .with_profile_id(id.clone())
                        .with_calibration(per_key_cal),
                    ));
                }
            }
            "system0-rules" | "decision-system0-rules" if !has_system0 => {
                chain.push(Arc::new(System0RulesProvider::new()));
                has_system0 = true;
            }
            _ => {}
        }
    }

    if !has_system0 {
        chain.push(Arc::new(System0RulesProvider::new()));
    }
    let router = Arc::new(DecisionRouter::with_breaker_config(
        chain,
        Duration::from_millis(deadline_ms),
        breaker_cfg,
    ));
    tracing::info!(
        providers = ?router.provider_ids(),
        deadline_ms = router.total_deadline_ms(),
        "configured Stage 1 DecisionRouter"
    );
    router
}

fn instantiate_llm_from_resolved(
    resolved: ResolvedProfile,
    profile: Option<&ProfileConfig>,
) -> Option<RoleBackend> {
    let model = resolved.model?;
    let timeout = resolved.timeout_ms.map(Duration::from_millis);
    let max_out = profile.and_then(|p| p.max_output_tokens);
    let max_steps = profile.and_then(|p| p.max_tool_steps);
    match resolved.kind.as_str() {
        "openai-compatible" => {
            let temperature = profile.and_then(|p| p.temperature).unwrap_or(0.6);
            let client: Arc<dyn LlmSeam> = Arc::new(OpenAiCompatibleLlm::single(LlmTierConfig {
                endpoint: resolved.endpoint,
                api_key: resolved.api_key,
                model: model.clone(),
                temperature,
                extra_headers: resolved.headers,
                extra_body: resolved.extra_body,
                timeout,
            }));
            Some(
                RoleBackend::new(resolved.profile_id, model, client)
                    .with_limits(max_out, max_steps)
                    .with_pricing(profile.and_then(|p| p.pricing.clone())),
            )
        }
        "anthropic-compatible" => {
            let temperature = profile.and_then(|p| p.temperature).unwrap_or(0.4);
            let breakpoints = profile
                .map(|p| p.cache_control_breakpoints.clone())
                .filter(|b| !b.is_empty())
                .unwrap_or_else(|| vec!["zone1".into(), "zone2".into(), "zone3".into()]);
            let client: Arc<dyn LlmSeam> = Arc::new(AnthropicCompatibleLlm::new(AnthropicConfig {
                endpoint: resolved.endpoint,
                api_key: resolved.api_key,
                model: model.clone(),
                temperature,
                cache_breakpoints: breakpoints,
                extra_headers: resolved.headers,
                extra_body: resolved.extra_body,
                timeout,
            }));
            Some(
                RoleBackend::new(resolved.profile_id, model, client)
                    .with_limits(max_out, max_steps)
                    .with_pricing(profile.and_then(|p| p.pricing.clone())),
            )
        }
        _ => None,
    }
}

fn resolve_llm_role_chain(
    cfg: &ModelQuirksConfig,
    binding: Option<&RoleBinding>,
    is_example_fallback: bool,
) -> Vec<RoleBackend> {
    let Some(binding) = binding else {
        return Vec::new();
    };
    let anthropic_ep_override = env_non_empty("ANTHROPIC_ENDPOINT");
    let custom_gw_active = env_non_empty("CUSTOM_GATEWAY_BASE_URL").is_some();
    let mut out = Vec::new();
    for id in binding.ordered_profile_ids() {
        let Some(mut resolved) = cfg.resolve_profile_with_env(&id, env_non_empty) else {
            continue;
        };
        if is_example_fallback {
            if custom_gw_active {
                continue;
            }
            if resolved.kind == "anthropic-compatible"
                && resolved.api_key_env.as_deref() == Some("ANTHROPIC_API_KEY")
                && let Some(ref ep) = anthropic_ep_override
            {
                resolved.endpoint = join_protocol_url(ep, "anthropic-compatible");
            }
        }
        if let Some(backend) = instantiate_llm_from_resolved(resolved, cfg.profiles.get(&id)) {
            out.push(backend);
        }
    }
    out
}

/// Result of System 2 LLM assembly.
pub struct BuiltLlm {
    pub llm: Arc<dyn LlmSeam>,
    pub router: Option<Arc<RoleLlmRouter>>,
    pub live_llm: bool,
}

/// Builds ordered role chains plus the full configured profile catalog (for live `/model`
/// switching and `SIGHUP` / WebUI hot-reload).
pub fn build_llm_chains_and_catalog(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> (
    HashMap<LlmTier, Vec<RoleBackend>>,
    HashMap<String, RoleBackend>,
) {
    let mut chains: HashMap<LlmTier, Vec<RoleBackend>> = HashMap::new();
    let mut catalog: HashMap<String, RoleBackend> = HashMap::new();

    if let Some(c) = cfg {
        for (tier, binding) in [
            (LlmTier::Fast, c.roles.voice_fast.as_ref()),
            (LlmTier::FastTools, c.roles.fast_tools.as_ref()),
            (LlmTier::Strong, c.roles.planner_strong.as_ref()),
            (LlmTier::Vision, c.roles.vision.as_ref()),
            (LlmTier::Dreaming, c.roles.dreaming.as_ref()),
        ] {
            let resolved = resolve_llm_role_chain(c, binding, is_example_fallback);
            if !resolved.is_empty() {
                for b in &resolved {
                    catalog
                        .entry(b.profile_id.clone())
                        .or_insert_with(|| b.clone());
                }
                chains.insert(tier, resolved);
            }
        }
        // Populate profile catalog with any other configured LLM profiles in `model-quirks.json`
        // so `/model <role> <profile>` can switch to standby profiles without restarting.
        let custom_gw_active = env_non_empty("CUSTOM_GATEWAY_BASE_URL").is_some();
        let anthropic_ep_override = env_non_empty("ANTHROPIC_ENDPOINT");
        for (id, profile) in &c.profiles {
            if catalog.contains_key(id)
                || !matches!(
                    profile.kind.as_str(),
                    "openai-compatible" | "anthropic-compatible"
                )
            {
                continue;
            }
            if is_example_fallback && custom_gw_active {
                continue;
            }
            if let Some(mut resolved) = c.resolve_profile_with_env(id, env_non_empty) {
                if is_example_fallback
                    && resolved.kind == "anthropic-compatible"
                    && resolved.api_key_env.as_deref() == Some("ANTHROPIC_API_KEY")
                    && let Some(ref ep) = anthropic_ep_override
                {
                    resolved.endpoint = join_protocol_url(ep, "anthropic-compatible");
                }
                if let Some(backend) = instantiate_llm_from_resolved(resolved, Some(profile)) {
                    catalog.insert(id.clone(), backend);
                }
            }
        }
    }

    if let Some(base_url) = env_non_empty("CUSTOM_GATEWAY_BASE_URL") {
        let protocol = env_non_empty("CUSTOM_GATEWAY_PROTOCOL")
            .unwrap_or_else(|| "openai-compatible".to_string());
        let endpoint = join_protocol_url(&base_url, &protocol);
        let api_key = env_non_empty("CUSTOM_GATEWAY_API_KEY")
            .or_else(|| env_non_empty("LLM_API_KEY"))
            .unwrap_or_default();
        let default_model = env_non_empty("CUSTOM_GATEWAY_MODEL")
            .or_else(|| env_non_empty("LLM_MODEL"))
            .or_else(|| env_non_empty("MODEL_VOICE_FAST"));

        struct CustomGwRoleSpec {
            tier: LlmTier,
            model_env: &'static str,
            profile_id: &'static str,
            temp: f64,
            max_out: Option<u32>,
            max_steps: Option<usize>,
        }
        let role_specs = [
            CustomGwRoleSpec {
                tier: LlmTier::Fast,
                model_env: "MODEL_VOICE_FAST",
                profile_id: "custom-gw-fast",
                temp: 0.85,
                max_out: Some(240),
                max_steps: None,
            },
            CustomGwRoleSpec {
                tier: LlmTier::FastTools,
                model_env: "MODEL_FAST_TOOLS",
                profile_id: "custom-gw-tools",
                temp: 0.3,
                max_out: None,
                max_steps: Some(4),
            },
            CustomGwRoleSpec {
                tier: LlmTier::Strong,
                model_env: "MODEL_PLANNER_STRONG",
                profile_id: "custom-gw-strong",
                temp: 0.4,
                max_out: None,
                max_steps: Some(10),
            },
            CustomGwRoleSpec {
                tier: LlmTier::Vision,
                model_env: "MODEL_VISION",
                profile_id: "custom-gw-vision",
                temp: 0.6,
                max_out: Some(420),
                max_steps: None,
            },
            CustomGwRoleSpec {
                tier: LlmTier::Dreaming,
                model_env: "MODEL_DREAMING",
                profile_id: "custom-gw-dreaming",
                temp: 0.2,
                max_out: Some(4096),
                max_steps: None,
            },
        ];
        for spec in role_specs {
            let model = env_non_empty(spec.model_env).or_else(|| default_model.clone());
            let Some(model) = model else {
                continue;
            };
            let client: Arc<dyn LlmSeam> = if protocol == "anthropic-compatible" {
                Arc::new(AnthropicCompatibleLlm::new(AnthropicConfig::new(
                    endpoint.clone(),
                    api_key.clone(),
                    model.clone(),
                    spec.temp,
                    vec!["zone1".into(), "zone2".into(), "zone3".into()],
                )))
            } else {
                Arc::new(OpenAiCompatibleLlm::single(LlmTierConfig::new(
                    endpoint.clone(),
                    api_key.clone(),
                    model.clone(),
                    spec.temp,
                )))
            };
            let backend = RoleBackend::new(spec.profile_id, model, client)
                .with_limits(spec.max_out, spec.max_steps);
            chains.entry(spec.tier).or_default().insert(0, backend);
        }
    }

    let chat_profile = cfg.and_then(|c| c.profiles.get("chat-fast"));
    let strong_profile = cfg.and_then(|c| c.profiles.get("agent-strong"));

    if let Some(api_key) = env_non_empty("LLM_API_KEY") {
        let fast_endpoint = env_non_empty("LLM_ENDPOINT")
            .map(|ep| join_protocol_url(&ep, "openai-compatible"))
            .unwrap_or_else(|| "https://api.deepseek.com/v1/chat/completions".to_string());
        let fast_model = env_non_empty("LLM_MODEL")
            .or_else(|| chat_profile.and_then(|p| p.model.clone()))
            .unwrap_or_else(|| "deepseek-flash".to_string());
        let fast_temp = chat_profile.and_then(|p| p.temperature).unwrap_or(0.85);
        let fast_backend = RoleBackend::new(
            "env-llm-fast",
            fast_model.clone(),
            Arc::new(OpenAiCompatibleLlm::single(LlmTierConfig::new(
                fast_endpoint.clone(),
                api_key.clone(),
                fast_model.clone(),
                fast_temp,
            ))),
        )
        .with_limits(chat_profile.and_then(|p| p.max_output_tokens), None)
        .with_pricing(chat_profile.and_then(|p| p.pricing.clone()));
        chains
            .entry(LlmTier::Fast)
            .or_default()
            .insert(0, fast_backend);

        let has_explicit_strong_env = env_non_empty("LLM_STRONG_API_KEY").is_some()
            || env_non_empty("LLM_STRONG_MODEL").is_some()
            || env_non_empty("LLM_STRONG_ENDPOINT").is_some();
        let strong_endpoint = env_non_empty("LLM_STRONG_ENDPOINT")
            .map(|ep| join_protocol_url(&ep, "openai-compatible"))
            .unwrap_or(fast_endpoint);
        let strong_api_key = env_non_empty("LLM_STRONG_API_KEY").unwrap_or(api_key);
        let strong_model = env_non_empty("LLM_STRONG_MODEL")
            .or_else(|| {
                strong_profile
                    .filter(|p| p.kind == "openai-compatible")
                    .and_then(|p| p.model.clone())
            })
            .unwrap_or(fast_model);
        let strong_temp = strong_profile.and_then(|p| p.temperature).unwrap_or(0.4);
        let strong_backend = RoleBackend::new(
            "env-llm-strong",
            strong_model.clone(),
            Arc::new(OpenAiCompatibleLlm::single(LlmTierConfig::new(
                strong_endpoint,
                strong_api_key,
                strong_model,
                strong_temp,
            ))),
        )
        .with_limits(None, strong_profile.and_then(|p| p.max_tool_steps));
        if has_explicit_strong_env || !chains.contains_key(&LlmTier::Strong) {
            let entry = chains.entry(LlmTier::Strong).or_default();
            if has_explicit_strong_env {
                entry.insert(0, strong_backend.clone());
            } else {
                entry.push(strong_backend.clone());
            }
        }
        chains
            .entry(LlmTier::Dreaming)
            .or_insert_with(|| vec![strong_backend]);
    }

    if let Some(api_key) = env_non_empty("ANTHROPIC_API_KEY") {
        let has_env_override = env_non_empty("ANTHROPIC_MODEL").is_some()
            || env_non_empty("ANTHROPIC_ENDPOINT").is_some();
        if has_env_override || !chains.contains_key(&LlmTier::Strong) {
            let endpoint = env_non_empty("ANTHROPIC_ENDPOINT")
                .map(|ep| join_protocol_url(&ep, "anthropic-compatible"))
                .unwrap_or_else(|| "https://api.anthropic.com/v1/messages".to_string());
            let model = env_non_empty("ANTHROPIC_MODEL")
                .or_else(|| {
                    strong_profile
                        .filter(|p| p.kind == "anthropic-compatible")
                        .and_then(|p| p.model.clone())
                })
                .unwrap_or_else(|| "claude-sonnet-5-5".to_string());
            let temperature = strong_profile.and_then(|p| p.temperature).unwrap_or(0.4);
            let breakpoints = strong_profile
                .map(|p| p.cache_control_breakpoints.clone())
                .filter(|b| !b.is_empty())
                .unwrap_or_else(|| vec!["zone1".into(), "zone2".into(), "zone3".into()]);
            let client: Arc<dyn LlmSeam> = Arc::new(AnthropicCompatibleLlm::new(
                AnthropicConfig::new(endpoint, api_key, model.clone(), temperature, breakpoints),
            ));
            let backend = RoleBackend::new("env-anthropic", model, client)
                .with_limits(None, strong_profile.and_then(|p| p.max_tool_steps));
            chains
                .entry(LlmTier::Strong)
                .or_default()
                .insert(0, backend.clone());
            if has_env_override {
                chains
                    .entry(LlmTier::Vision)
                    .or_default()
                    .insert(0, backend);
            } else {
                chains
                    .entry(LlmTier::Vision)
                    .or_insert_with(|| vec![backend]);
            }
        }
    }

    for chain in chains.values() {
        for b in chain {
            catalog
                .entry(b.profile_id.clone())
                .or_insert_with(|| b.clone());
        }
    }
    (chains, catalog)
}

/// Builds System 2 [`RoleLlmRouter`] from `config/model-quirks.json` and environment overrides.
/// Always exposes a hot-swappable [`RoleLlmRouter`] (falling back to [`MockFastLlm`] on 0-key
/// startup) so the embedded 1-Key Setup Wizard and `SIGHUP` hot-reload work with zero restarts.
pub fn build_llm(cfg: Option<&ModelQuirksConfig>, is_example_fallback: bool) -> BuiltLlm {
    let (chains, catalog) = build_llm_chains_and_catalog(cfg, is_example_fallback);
    let router = Arc::new(
        RoleLlmRouter::new(chains)
            .with_profile_catalog(catalog)
            .with_fallback_llm(Arc::new(MockFastLlm)),
    );
    if router.is_empty() {
        BuiltLlm {
            llm: Arc::clone(&router) as Arc<dyn LlmSeam>,
            router: Some(router),
            live_llm: false,
        }
    } else {
        tracing::info!(roles = %router.describe_roles(), "configured multi-model RoleLlmRouter");
        BuiltLlm {
            llm: Arc::clone(&router) as Arc<dyn LlmSeam>,
            router: Some(router),
            live_llm: true,
        }
    }
}

/// Summary returned by [`HotReloader::reload`] (for `SIGHUP` logs and WebUI `/api/admin/reload`).
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HotReloadSummary {
    pub reloaded_at_ms: i64,
    pub quirks_reloaded: bool,
    pub persona_reloaded: bool,
    pub role_chains_updated: bool,
    pub limits_updated: bool,
    pub allowlist_updated: bool,
    pub active_roles: String,
}

/// Payload for the 1-Key WebUI Setup Wizard (`POST /api/v1/admin/setup/configure`).
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SingleKeySetupRequest {
    pub provider: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub protocol: Option<String>,
}

/// Secret-free confirmation returned by [`HotReloader::configure_single_key`].
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SingleKeySetupResult {
    pub ok: bool,
    pub provider: String,
    pub protocol: String,
    pub base_url: String,
    pub model: String,
    pub active_roles: String,
}

type LiveAllowScopesHandle = Arc<std::sync::RwLock<Option<HashSet<String>>>>;

/// Parses `JUST_MARTIN_ALLOW_SCOPES` (falling back to legacy `LIVE_ALLOW_SCOPES`), normalizing
/// `"__"` path separators to `"/"` identically between startup and hot-reload.
pub fn parse_live_allow_scopes_from_env() -> Option<HashSet<String>> {
    env_non_empty("JUST_MARTIN_ALLOW_SCOPES")
        .or_else(|| env_non_empty("LIVE_ALLOW_SCOPES"))
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().replace("__", "/"))
                .filter(|s| !s.is_empty())
                .collect()
        })
}

/// Coordinates zero-downtime hot-reload (`SIGHUP` + WebUI `/api/admin/reload`) and 1-Key live
/// provider configuration across `SocialEngine`, `RoleLlmRouter`, `PersonaRegistry`, and
/// `AgentRuntime`'s live scope allowlist.
pub struct HotReloader {
    engine: Arc<SocialEngine>,
    role_router: Option<Arc<RoleLlmRouter>>,
    persona_dir: PathBuf,
    fallback_persona: String,
    quirks_path: Option<PathBuf>,
    live_allow_scopes: std::sync::RwLock<Option<LiveAllowScopesHandle>>,
}

impl HotReloader {
    pub fn new(
        engine: Arc<SocialEngine>,
        role_router: Option<Arc<RoleLlmRouter>>,
        persona_dir: impl Into<PathBuf>,
        fallback_persona: impl Into<String>,
    ) -> Self {
        Self {
            engine,
            role_router,
            persona_dir: persona_dir.into(),
            fallback_persona: fallback_persona.into(),
            quirks_path: None,
            live_allow_scopes: std::sync::RwLock::new(None),
        }
    }

    pub fn with_quirks_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.quirks_path = Some(path.into());
        self
    }

    pub fn attach_live_allow_scopes(
        &self,
        handle: Arc<std::sync::RwLock<Option<HashSet<String>>>>,
    ) {
        *self
            .live_allow_scopes
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }

    pub fn update_live_allow_scopes(&self, allow: Option<HashSet<String>>) {
        if let Some(handle) = self
            .live_allow_scopes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            *handle.write().unwrap_or_else(|e| e.into_inner()) = allow;
        }
    }

    /// Reloads `model-quirks.json` (role chains + `ContentLimits`), `PersonaRegistry` (scope masks),
    /// and `LIVE_ALLOW_SCOPES` without restarting the process or dropping active connections.
    pub fn reload(&self) -> Result<HotReloadSummary, String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64;

        let loaded_quirks: Option<(ModelQuirksConfig, bool)> = if let Some(ref p) = self.quirks_path
        {
            let cfg = ModelQuirksConfig::load_from_file(p)
                .map_err(|e| format!("failed to reload {}: {e}", p.display()))?;
            Some((cfg, false))
        } else {
            ModelQuirksConfig::load_with_source()
        };

        let mut quirks_reloaded = false;
        let mut role_chains_updated = false;
        let mut limits_updated = false;

        if let Some((cfg, is_example)) = loaded_quirks {
            quirks_reloaded = true;
            let new_limits = cfg.limits.with_env_overrides().sanitized();
            self.engine.update_content_limits(new_limits);
            limits_updated = true;

            if let Some(ref router) = self.role_router {
                let (chains, catalog) = build_llm_chains_and_catalog(Some(&cfg), is_example);
                if !chains.is_empty() {
                    router.swap_role_chains(chains, catalog);
                    role_chains_updated = true;
                }
            }
            let new_tts = build_tts(Some(&cfg), is_example);
            self.engine.swap_tts_seam(new_tts);
            let new_sandbox = build_sandbox(Some(&cfg), is_example);
            self.engine.swap_sandbox_seam(new_sandbox);
        }

        let fresh_persona = crate::persona::PersonaRegistry::load_or_fallback(
            &self.persona_dir,
            &self.fallback_persona,
        );
        self.engine.swap_persona(Arc::new(fresh_persona));
        let persona_reloaded = true;

        let mut allowlist_updated = false;
        if let Some(handle) = self
            .live_allow_scopes
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let env_present = env::var("JUST_MARTIN_ALLOW_SCOPES").is_ok()
                || env::var("LIVE_ALLOW_SCOPES").is_ok();
            if env_present {
                *handle.write().unwrap_or_else(|e| e.into_inner()) =
                    parse_live_allow_scopes_from_env();
                allowlist_updated = true;
            }
        }

        let active_roles = self
            .role_router
            .as_ref()
            .map(|r| r.describe_roles())
            .unwrap_or_else(|| "direct/mock".to_string());

        tracing::info!(
            quirks_reloaded,
            persona_reloaded,
            role_chains_updated,
            limits_updated,
            allowlist_updated,
            active_roles = %active_roles,
            "hot-reloaded Just-Martin configuration"
        );

        Ok(HotReloadSummary {
            reloaded_at_ms: now_ms,
            quirks_reloaded,
            persona_reloaded,
            role_chains_updated,
            limits_updated,
            allowlist_updated,
            active_roles,
        })
    }

    /// Applies a single API key + provider preset directly into the live [`RoleLlmRouter`]
    /// (zero restart, zero secret echo).
    pub fn configure_single_key(
        &self,
        req: SingleKeySetupRequest,
    ) -> Result<SingleKeySetupResult, String> {
        let Some(ref router) = self.role_router else {
            return Err("live RoleLlmRouter is not available in this harness".to_string());
        };
        let provider_key = req.provider.trim().to_ascii_lowercase();
        if provider_key.is_empty() {
            return Err("provider is required".to_string());
        }
        let (default_base, default_model, default_proto) = match provider_key.as_str() {
            "openai" => (
                "https://api.openai.com/v1",
                "gpt-4o-mini",
                "openai-compatible",
            ),
            "anthropic" => (
                "https://api.anthropic.com",
                "claude-sonnet-4-5",
                "anthropic-compatible",
            ),
            "deepseek" => (
                "https://api.deepseek.com/v1",
                "deepseek-chat",
                "openai-compatible",
            ),
            "openrouter" => (
                "https://openrouter.ai/api/v1",
                "openai/gpt-4o-mini",
                "openai-compatible",
            ),
            "gemini" => (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "gemini-2.5-flash",
                "openai-compatible",
            ),
            "ollama" | "local" => (
                "http://127.0.0.1:11434/v1",
                "qwen2.5:7b",
                "openai-compatible",
            ),
            "custom" => ("", "", "openai-compatible"),
            other => {
                return Err(format!(
                    "unsupported provider `{other}` (use openai, anthropic, deepseek, openrouter, gemini, ollama, or custom)"
                ));
            }
        };

        let base_url = req
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_base)
            .to_string();
        if !base_url.starts_with("https://") && !base_url.starts_with("http://") {
            return Err("baseUrl must start with https:// or http://".to_string());
        }
        let model = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_model)
            .to_string();
        if model.is_empty() {
            return Err("model is required".to_string());
        }
        let api_key = req.api_key.trim().to_string();
        let is_local_base =
            base_url.starts_with("http://127.0.0.1") || base_url.starts_with("http://localhost");
        if api_key.is_empty() && !is_local_base {
            return Err("apiKey is required for non-local providers".to_string());
        }
        let protocol = req
            .protocol
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_proto)
            .to_ascii_lowercase();
        let endpoint = join_protocol_url(&base_url, &protocol);
        let profile_id = format!("setup-{provider_key}");

        let client: Arc<dyn LlmSeam> = if protocol == "anthropic-compatible" {
            Arc::new(AnthropicCompatibleLlm::new(AnthropicConfig::new(
                endpoint,
                api_key,
                model.clone(),
                0.6,
                vec!["zone1".into(), "zone2".into(), "zone3".into()],
            )))
        } else {
            Arc::new(OpenAiCompatibleLlm::single(LlmTierConfig::new(
                endpoint,
                api_key,
                model.clone(),
                0.6,
            )))
        };

        let backend = RoleBackend::new(profile_id.clone(), model.clone(), client);
        let mut chains = HashMap::new();
        for tier in [
            LlmTier::Fast,
            LlmTier::FastTools,
            LlmTier::Strong,
            LlmTier::Vision,
            LlmTier::Dreaming,
        ] {
            chains.insert(tier, vec![backend.clone()]);
        }
        let mut catalog = HashMap::new();
        catalog.insert(profile_id, backend);
        router.swap_role_chains(chains, catalog);

        let active_roles = router.describe_roles();
        Ok(SingleKeySetupResult {
            ok: true,
            provider: provider_key,
            protocol,
            base_url,
            model,
            active_roles,
        })
    }
}

/// Builds pluggable [`AsrSeam`] router from environment and `model-quirks.json`.
pub fn build_asr(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> Option<Arc<dyn AsrSeam>> {
    let mut providers: Vec<Arc<dyn AsrSeam>> = Vec::new();

    if let Some(endpoint) = env_non_empty("STT_API_ENDPOINT") {
        let api_key = env_non_empty("STT_API_KEY").unwrap_or_default();
        let model = env_non_empty("STT_MODEL").unwrap_or_else(|| "gpt-transcribe".to_string());
        let lang = env_non_empty("STT_LANGUAGE");
        let kind = env_non_empty("STT_PROVIDER").unwrap_or_else(|| "openai-transcribe".to_string());
        let timeout = Duration::from_secs(15);
        let p: Arc<dyn AsrSeam> = if kind.eq_ignore_ascii_case("chat-audio") {
            let extract_tone =
                env_non_empty("STT_EXTRACT_TONE").is_some_and(|v| v == "1" || v == "true");
            Arc::new(ChatAudioAsr::new(
                "env-chat-audio",
                join_protocol_url(&endpoint, "chat-audio"),
                api_key,
                model,
                lang,
                extract_tone,
                timeout,
            ))
        } else {
            Arc::new(OpenAiAudioTranscribeAsr::new(
                "env-openai-transcribe",
                join_protocol_url(&endpoint, "openai-transcribe"),
                api_key,
                model,
                lang,
                timeout,
            ))
        };
        providers.push(p);
    } else if let (Some(base_url), Some(model)) = (
        env_non_empty("CUSTOM_GATEWAY_BASE_URL"),
        env_non_empty("MODEL_ASR"),
    ) {
        let api_key = env_non_empty("CUSTOM_GATEWAY_API_KEY").unwrap_or_default();
        let kind = env_non_empty("STT_PROVIDER").unwrap_or_else(|| "openai-transcribe".to_string());
        let lang = env_non_empty("STT_LANGUAGE");
        let timeout = Duration::from_secs(15);
        let p: Arc<dyn AsrSeam> = if kind.eq_ignore_ascii_case("chat-audio") {
            Arc::new(ChatAudioAsr::new(
                "custom-gw-asr",
                join_protocol_url(&base_url, "chat-audio"),
                api_key,
                model,
                lang,
                false,
                timeout,
            ))
        } else {
            Arc::new(OpenAiAudioTranscribeAsr::new(
                "custom-gw-asr",
                join_protocol_url(&base_url, "openai-transcribe"),
                api_key,
                model,
                lang,
                timeout,
            ))
        };
        providers.push(p);
    }

    let skip_example_asr =
        is_example_fallback && env_non_empty("CUSTOM_GATEWAY_BASE_URL").is_some();
    if !skip_example_asr
        && let Some(c) = cfg
        && let Some(binding) = c.roles.asr.as_ref()
    {
        for id in binding.ordered_profile_ids() {
            let Some(profile) = c.profiles.get(&id) else {
                continue;
            };
            let Some(resolved) = c.resolve_profile_with_env(&id, env_non_empty) else {
                continue;
            };
            let timeout = Duration::from_millis(resolved.timeout_ms.unwrap_or(15_000));
            match resolved.kind.as_str() {
                "openai-transcribe" => {
                    let model = resolved
                        .model
                        .unwrap_or_else(|| "gpt-transcribe".to_string());
                    providers.push(Arc::new(
                        OpenAiAudioTranscribeAsr::new(
                            id,
                            resolved.endpoint,
                            resolved.api_key,
                            model,
                            profile.language.clone(),
                            timeout,
                        )
                        .with_headers(resolved.headers),
                    ));
                }
                "chat-audio" => {
                    let model = resolved
                        .model
                        .unwrap_or_else(|| "qwen3-asr-flash".to_string());
                    providers.push(Arc::new(
                        ChatAudioAsr::new(
                            id,
                            resolved.endpoint,
                            resolved.api_key,
                            model,
                            profile.language.clone(),
                            profile.extract_tone,
                            timeout,
                        )
                        .with_headers(resolved.headers),
                    ));
                }
                _ => {}
            }
        }
    }

    if providers.is_empty() {
        None
    } else {
        let router = FallbackAsrRouter::new(providers);
        tracing::info!(asr = router.provider_id(), "configured ASR router");
        Some(Arc::new(router))
    }
}

/// Builds pluggable [`SearchSeam`] router from `SEARCH_API_ENDPOINT` and `model-quirks.json`.
pub fn build_search(cfg: Option<&ModelQuirksConfig>) -> Option<Arc<dyn SearchSeam>> {
    let mut providers: Vec<Arc<dyn SearchSeam>> = Vec::new();

    if let Some(endpoint) = env_non_empty("SEARCH_API_ENDPOINT") {
        let api_key = env_non_empty("SEARCH_API_KEY");
        let kind = env_non_empty("SEARCH_PROVIDER").unwrap_or_else(|| "tavily".to_string());
        let timeout = Duration::from_secs(8);
        let p: Arc<dyn SearchSeam> = match kind.to_ascii_lowercase().as_str() {
            "brave" => Arc::new(BraveSearchProvider::new(
                "env-brave",
                endpoint,
                api_key.unwrap_or_default(),
                timeout,
            )),
            "searxng" => Arc::new(SearxngSearchProvider::new(
                "env-searxng",
                endpoint,
                api_key,
                timeout,
            )),
            "perplexity" | "perplexity-agent" => Arc::new(PerplexityAgentSearchProvider::new(
                "env-perplexity",
                join_protocol_url(&endpoint, "perplexity-agent"),
                api_key.unwrap_or_default(),
                env_non_empty("SEARCH_MODEL").unwrap_or_else(|| "perplexity/sonar".to_string()),
                Duration::from_secs(12),
            )),
            _ => Arc::new(TavilySearchProvider::new(
                "env-tavily",
                endpoint,
                api_key,
                SearchDepth::Basic,
                timeout,
            )),
        };
        providers.push(p);
    }

    if let Some(c) = cfg
        && let Some(binding) = c.roles.search.as_ref()
    {
        for id in binding.ordered_profile_ids() {
            let Some(profile) = c.profiles.get(&id) else {
                continue;
            };
            let Some(resolved) = c.resolve_profile_with_env(&id, env_non_empty) else {
                continue;
            };
            let timeout = Duration::from_millis(resolved.timeout_ms.unwrap_or(8_000));
            let opt_key = (!resolved.api_key.is_empty()).then_some(resolved.api_key.clone());
            match resolved.kind.as_str() {
                "searxng" => {
                    providers.push(Arc::new(SearxngSearchProvider::new(
                        id,
                        resolved.endpoint,
                        opt_key,
                        timeout,
                    )));
                }
                "tavily" => {
                    let depth = match profile.search_depth.as_deref() {
                        Some("advanced") => SearchDepth::Advanced,
                        _ => SearchDepth::Basic,
                    };
                    providers.push(Arc::new(TavilySearchProvider::new(
                        id,
                        resolved.endpoint,
                        opt_key,
                        depth,
                        timeout,
                    )));
                }
                "brave" => {
                    if let Some(key) = opt_key {
                        providers.push(Arc::new(BraveSearchProvider::new(
                            id,
                            resolved.endpoint,
                            key,
                            timeout,
                        )));
                    }
                }
                "perplexity-agent" => {
                    if let Some(key) = opt_key {
                        let model = resolved
                            .model
                            .unwrap_or_else(|| "perplexity/sonar".to_string());
                        providers.push(Arc::new(PerplexityAgentSearchProvider::new(
                            id,
                            resolved.endpoint,
                            key,
                            model,
                            timeout,
                        )));
                    }
                }
                _ => {}
            }
        }
    }

    if providers.is_empty() {
        None
    } else {
        let router = FallbackSearchRouter::new(providers);
        tracing::info!(search = router.provider_id(), "configured Search router");
        Some(Arc::new(router))
    }
}

fn default_min_cosine_for_model(model: &str) -> f32 {
    let lower = model.to_ascii_lowercase();
    if lower.contains("qwen")
        || lower.contains("bge")
        || lower.contains("text-embedding-v")
        || lower.contains("gte")
        || lower.contains("m3e")
    {
        0.58
    } else {
        0.45
    }
}

/// Builds optional Stage B [`EmbeddingSeam`] router from `EMBEDDING_*` env vars and `model-quirks.json`.
pub fn build_embedding(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> Option<Arc<dyn EmbeddingSeam>> {
    let mut providers: Vec<Arc<dyn EmbeddingSeam>> = Vec::new();
    let breaker_cfg = cfg
        .map(|c| c.decision_router.circuit_breaker.clone())
        .unwrap_or_default();

    let env_model = env_non_empty("EMBEDDING_MODEL")
        .or_else(|| env_non_empty("CUSTOM_GATEWAY_EMBEDDING_MODEL"));
    let env_endpoint = env_non_empty("EMBEDDING_ENDPOINT").or_else(|| {
        if env_model.is_some() {
            env_non_empty("CUSTOM_GATEWAY_BASE_URL")
        } else {
            None
        }
    });
    if let Some(raw_ep) = env_endpoint {
        let model = env_model.unwrap_or_else(|| "text-embedding-3-small".to_string());
        let endpoint = join_protocol_url(&raw_ep, "openai-embeddings");
        let api_key = env_non_empty("EMBEDDING_API_KEY")
            .or_else(|| env_non_empty("CUSTOM_GATEWAY_API_KEY"))
            .unwrap_or_default();
        let dimensions = env_non_empty("EMBEDDING_DIMENSIONS").and_then(|v| v.parse().ok());
        let min_cosine = env_non_empty("EMBEDDING_MIN_COSINE")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| default_min_cosine_for_model(&model));
        let query_prefix = env_non_empty("EMBEDDING_QUERY_PREFIX");
        let document_prefix = env_non_empty("EMBEDDING_DOCUMENT_PREFIX");
        providers.push(Arc::new(OpenAiEmbeddingProvider::new(
            OpenAiEmbeddingConfig {
                profile_id: "env-embedding".to_string(),
                endpoint,
                api_key,
                model,
                dimensions,
                min_cosine,
                document_prefix,
                query_prefix,
                headers: Vec::new(),
                extra_body: None,
                default_timeout_ms: 350,
            },
        )));
    }

    let skip_example_cloud =
        is_example_fallback && env_non_empty("CUSTOM_GATEWAY_BASE_URL").is_some();
    if let Some(c) = cfg
        && let Some(binding) = c.roles.embedding.as_ref()
    {
        for id in binding.ordered_profile_ids() {
            if skip_example_cloud
                && matches!(id.as_str(), "embed-dashscope-v4" | "embed-openai-small")
            {
                continue;
            }
            let Some(profile) = c.profiles.get(&id) else {
                continue;
            };
            let Some(resolved) = c.resolve_embedding_profile_with_env(&id, env_non_empty) else {
                continue;
            };
            if resolved.kind != "openai-embeddings" {
                continue;
            }
            let Some(model) = resolved.model.filter(|m| !m.is_empty()) else {
                continue;
            };
            let min_cosine = profile.effective_min_cosine(Some(&model));
            providers.push(Arc::new(OpenAiEmbeddingProvider::new(
                OpenAiEmbeddingConfig {
                    profile_id: id,
                    endpoint: resolved.endpoint,
                    api_key: resolved.api_key,
                    model,
                    dimensions: profile.dimensions,
                    min_cosine,
                    document_prefix: profile.document_prefix.clone(),
                    query_prefix: profile.query_prefix.clone(),
                    headers: resolved.headers,
                    extra_body: resolved.extra_body,
                    default_timeout_ms: resolved.timeout_ms.unwrap_or(350),
                },
            )));
        }
    }

    let router = FallbackEmbeddingRouter::new(providers, breaker_cfg)?;
    tracing::info!(
        fingerprint = %router.meta().model_fingerprint,
        min_cosine = router.meta().min_cosine,
        "configured optional Stage B Embedding router"
    );
    Some(Arc::new(router))
}

/// Builds [`StickerEngineConfig`] from `STICKER_*` and `MEDIA_CACHE_ROOT` environment variables.
pub fn build_sticker_config_from_env() -> StickerEngineConfig {
    let stickers_root = env_non_empty("STICKERS_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/stickers"));
    let mut st_cfg = StickerEngineConfig {
        stickers_root,
        ..Default::default()
    };
    if let Some(raw_max) = env_non_empty("STICKER_MAX_PER_SCOPE") {
        if raw_max.eq_ignore_ascii_case("unlimited") || raw_max == "0" {
            st_cfg.max_active_per_scope = None;
        } else if let Ok(n) = raw_max.parse::<usize>() {
            st_cfg.max_active_per_scope = Some(n.max(10));
        }
    }
    if env_non_empty("STICKER_INTAKE_MODE").is_some_and(|v| v.eq_ignore_ascii_case("stickers_only"))
    {
        st_cfg.intake_mode = StickerIntakeMode::StickersOnly;
    }
    if env_non_empty("STICKER_SELECTOR_MODE")
        .is_some_and(|v| v.eq_ignore_ascii_case("hybrid_plus_llm_rerank"))
    {
        st_cfg.selector_mode = StickerSelectorMode::HybridPlusLlmRerank;
    }
    if env_non_empty("STICKER_ALLOW_CURATED_DM").is_some_and(|v| v == "1" || v == "true") {
        st_cfg.allow_curated_in_dm = true;
    }
    if let Some(root) = env_non_empty("MEDIA_CACHE_ROOT") {
        st_cfg.media_cache_root = PathBuf::from(root);
    }
    if let Some(n) =
        env_non_empty("STICKER_QUORUM_MIN_SENDERS").and_then(|v| v.parse::<usize>().ok())
    {
        st_cfg.quorum_min_senders = n.clamp(1, 20);
    }
    if let Some(n) = env_non_empty("STICKER_MIN_COOLDOWN_SECS").and_then(|v| v.parse().ok()) {
        st_cfg.min_cooldown_secs = n;
    }
    if let Some(n) = env_non_empty("STICKER_ANTI_REPEAT_SECS").and_then(|v| v.parse().ok()) {
        st_cfg.anti_repeat_secs = n;
    }
    if let Some(n) =
        env_non_empty("STICKER_MAX_CONCURRENT_CURATIONS").and_then(|v| v.parse::<usize>().ok())
    {
        st_cfg.max_concurrent_curations = n.clamp(1, 8);
    }
    if let Some(n) = env_non_empty("STICKER_DAILY_VISION_LIMIT")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        st_cfg.daily_vision_limit = Some(n);
    }
    if let Some(n) = env_non_empty("STICKER_MAX_SENDS_PER_HOUR")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        st_cfg.max_sends_per_hour = Some(n);
    }
    st_cfg
}

/// `PROACTIVE_ENABLED`: the default for scopes that don't decide for themselves.
pub(crate) fn proactive_enabled_from_env() -> bool {
    env_non_empty("PROACTIVE_ENABLED")
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// Builds [`RuntimeConfig`] from environment variables (`REMINDER_POLL_SECS`, `DREAM_INTERVAL_SECS`,
/// `PROACTIVE_*`, `JUST_MARTIN_SHADOW`, `JUST_MARTIN_ALLOW_SCOPES`, `MAX_CONCURRENT_FRAMES`).
pub fn build_runtime_config_from_env(shadow_override: bool) -> RuntimeConfig {
    let reminder_secs = env::var("REMINDER_POLL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(5);
    let dream_secs = env::var("DREAM_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(3_600);
    let shadow = shadow_override
        || env::var("JUST_MARTIN_SHADOW")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
    let live_allow_scopes = parse_live_allow_scopes_from_env();

    let mut proactive = ProactiveConfig {
        enabled: proactive_enabled_from_env(),
        ..ProactiveConfig::default()
    };
    if let Some(secs) = env_non_empty("PROACTIVE_POLL_SECS").and_then(|v| v.parse::<u64>().ok()) {
        proactive.poll_interval = (secs > 0).then(|| Duration::from_secs(secs.max(30)));
    }
    if let Some(secs) = env_non_empty("PROACTIVE_MIN_IDLE_SECS").and_then(|v| v.parse::<u64>().ok())
    {
        proactive.min_idle_secs = secs.max(300);
    }
    if let Some(secs) = env_non_empty("PROACTIVE_MAX_IDLE_SECS").and_then(|v| v.parse::<u64>().ok())
    {
        proactive.max_idle_secs = secs.max(proactive.min_idle_secs + 60);
    }
    if let Some(secs) = env_non_empty("PROACTIVE_COOLDOWN_SECS").and_then(|v| v.parse::<u64>().ok())
    {
        proactive.cooldown_secs = secs.max(60);
    }
    if let Some(h) = env_non_empty("PROACTIVE_QUIET_START_HOUR").and_then(|v| v.parse::<u8>().ok())
    {
        proactive.quiet_start_hour = h % 24;
    }
    if let Some(h) = env_non_empty("PROACTIVE_QUIET_END_HOUR").and_then(|v| v.parse::<u8>().ok()) {
        proactive.quiet_end_hour = h % 24;
    }

    let dm_streaming_edit = env_non_empty("JUST_MARTIN_DM_STREAMING_EDIT")
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));

    RuntimeConfig {
        reminder_poll_interval: (reminder_secs > 0).then(|| Duration::from_secs(reminder_secs)),
        dream_interval: (dream_secs > 0).then(|| Duration::from_secs(dream_secs)),
        shadow,
        live_allow_scopes,
        max_concurrent_frames: env::var("MAX_CONCURRENT_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(RuntimeConfig::default().max_concurrent_frames),
        proactive,
        dm_streaming_edit,
        ..RuntimeConfig::default()
    }
}

/// Best-effort startup lookup of Telegram bot identity (`id`, `username`, `first_name`) via `getMe`.
pub async fn resolve_telegram_bot_identity(
    api_base: &str,
    token: &str,
) -> (Option<String>, String, Option<String>) {
    let url = format!("{}/bot{token}/getMe", api_base.trim_end_matches('/'));
    let Ok(client) = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(6))
        .redirect(reqwest::redirect::Policy::none())
        .build()
    else {
        return (None, String::new(), None);
    };
    let Ok(resp) = client.get(&url).send().await else {
        return (None, String::new(), None);
    };
    let Ok(json) = resp.json::<serde_json::Value>().await else {
        return (None, String::new(), None);
    };
    let res = &json["result"];
    let id = res["id"]
        .as_i64()
        .map(|i| i.to_string())
        .or_else(|| res["id"].as_u64().map(|u| u.to_string()))
        .or_else(|| {
            res["id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        });
    let username = res["username"]
        .as_str()
        .map(|s| s.trim().trim_start_matches('@').to_string())
        .unwrap_or_default();
    let first_name = res["first_name"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    (id, username, first_name)
}

/// Builds a production [`TelegramAdapter`] from environment variables bound to `engine`.
pub async fn build_telegram_adapter_from_env(
    engine: &SocialEngine,
    asr: Option<Arc<dyn AsrSeam>>,
    stickers_root: PathBuf,
) -> Result<Arc<TelegramAdapter>, String> {
    let token = env::var("TELEGRAM_BOT_TOKEN")
        .map_err(|_| "TELEGRAM_BOT_TOKEN env var is required for Telegram adapter".to_string())?;
    let api_base = env_non_empty("TELEGRAM_API_BASE")
        .unwrap_or_else(|| "https://api.telegram.org".to_string());
    let (tg_id, fetched_username, tg_first_name) =
        resolve_telegram_bot_identity(&api_base, &token).await;
    let username = env_non_empty("TELEGRAM_BOT_USERNAME")
        .map(|u| u.trim().trim_start_matches('@').to_string())
        .unwrap_or(fetched_username);
    engine.bot_identity().set_platform_identity(
        "telegram",
        tg_id.as_deref(),
        if username.is_empty() {
            None
        } else {
            Some(username.as_str())
        },
        tg_first_name.as_deref(),
    );
    let mut tg_cfg = TelegramConfig::new(token, username);
    tg_cfg.aliases = engine.persona.manifest.identity.call_names();
    tg_cfg.api_base = api_base;
    tg_cfg.asr = asr;
    tg_cfg.stickers_root = stickers_root;
    tg_cfg.content_limits = engine.content_limits.clone();
    Ok(Arc::new(
        TelegramAdapter::new(tg_cfg).with_persona(Arc::clone(&engine.persona)),
    ))
}

/// Builds a production [`OneBotV11Adapter`] from environment variables bound to `engine`.
pub fn build_onebot_adapter_from_env(
    engine: &SocialEngine,
    asr: Option<Arc<dyn AsrSeam>>,
    stickers_root: PathBuf,
) -> Arc<OneBotV11Adapter> {
    let ws_url = env_non_empty("ONEBOT_WS_URL");
    let http_base = env_non_empty("ONEBOT_HTTP_URL").unwrap_or_else(|| {
        if ws_url.is_some() {
            String::new()
        } else {
            "http://127.0.0.1:3000".to_string()
        }
    });
    let self_id = env::var("ONEBOT_SELF_ID").unwrap_or_default();
    let mut ob_cfg = OneBotV11Config::new(http_base, self_id);
    ob_cfg.ws_url = ws_url;
    ob_cfg.access_token = env_non_empty("ONEBOT_ACCESS_TOKEN");
    if let Some(raw_aliases) = env_non_empty("ONEBOT_ALIASES") {
        let parsed: Vec<String> = raw_aliases
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !parsed.is_empty() {
            ob_cfg.aliases = parsed;
        }
    } else {
        ob_cfg.aliases = engine.persona.manifest.identity.call_names();
    }
    ob_cfg.asr = asr;
    ob_cfg.stickers_root = stickers_root;
    ob_cfg.content_limits = engine.content_limits.clone();
    Arc::new(
        OneBotV11Adapter::new(ob_cfg)
            .with_bot_identity(engine.bot_identity())
            .with_persona(Arc::clone(&engine.persona)),
    )
}

/// Builds a production [`DiscordAdapter`] from environment variables bound to `engine`.
pub fn build_discord_adapter_from_env(
    engine: &SocialEngine,
    stickers_root: PathBuf,
) -> Result<Arc<DiscordAdapter>, String> {
    let token = env::var("DISCORD_BOT_TOKEN")
        .map_err(|_| "DISCORD_BOT_TOKEN env var is required for Discord adapter".to_string())?;
    let mut dc_cfg = DiscordConfig::new(token);
    if let Some(api) = env_non_empty("DISCORD_API_BASE") {
        dc_cfg.api_base = api;
    }
    if let Some(gw) = env_non_empty("DISCORD_GATEWAY_URL") {
        dc_cfg.gateway_url = gw;
    }
    if let Some(bot_id) = env_non_empty("DISCORD_BOT_ID") {
        dc_cfg.bot_user_id = bot_id;
    }
    if let Some(intents) = env_non_empty("DISCORD_INTENTS").and_then(|v| v.parse::<u64>().ok()) {
        dc_cfg.intents = intents;
    }
    dc_cfg.aliases = engine.persona.manifest.identity.call_names();
    dc_cfg.stickers_root = stickers_root;
    dc_cfg.content_limits = engine.content_limits.clone();
    Ok(Arc::new(
        DiscordAdapter::new(dc_cfg)
            .with_bot_identity(engine.bot_identity())
            .with_persona(Arc::clone(&engine.persona)),
    ))
}

/// Builds all enabled platform [`crate::runtime::LiveAdapter`]s declared in [`crate::config::AdaptersConfig`]
/// for single-process `just-martin serve --all` (RFC-0005 §6.1).
pub async fn build_configured_adapters(
    cfg: &crate::config::AdaptersConfig,
    engine: &SocialEngine,
    asr: Option<Arc<dyn AsrSeam>>,
    stickers_root: PathBuf,
) -> Result<Vec<Arc<dyn crate::runtime::LiveAdapter>>, String> {
    let mut adapters: Vec<Arc<dyn crate::runtime::LiveAdapter>> = Vec::new();

    if cfg.telegram.enabled {
        let token_key = cfg
            .telegram
            .token_env
            .as_deref()
            .unwrap_or("TELEGRAM_BOT_TOKEN");
        let token = env_non_empty(token_key).ok_or_else(|| {
            format!(
                "Telegram enabled in adapters config, but env var `{token_key}` is unset or empty"
            )
        })?;
        let api_base = cfg
            .telegram
            .api_base
            .clone()
            .or_else(|| env_non_empty("TELEGRAM_API_BASE"))
            .unwrap_or_else(|| "https://api.telegram.org".to_string());
        let (tg_id, fetched_username, tg_first_name) =
            resolve_telegram_bot_identity(&api_base, &token).await;
        let username = cfg
            .telegram
            .bot_username
            .as_deref()
            .or_else(|| {
                env::var("TELEGRAM_BOT_USERNAME")
                    .ok()
                    .as_deref()
                    .map(|_| "")
            })
            .filter(|s| !s.is_empty())
            .map(|u| u.trim().trim_start_matches('@').to_string())
            .or_else(|| {
                env_non_empty("TELEGRAM_BOT_USERNAME")
                    .map(|u| u.trim().trim_start_matches('@').to_string())
            })
            .unwrap_or(fetched_username);
        engine.bot_identity().set_platform_identity(
            "telegram",
            tg_id.as_deref(),
            if username.is_empty() {
                None
            } else {
                Some(username.as_str())
            },
            tg_first_name.as_deref(),
        );
        let mut tg_cfg = TelegramConfig::new(token, username);
        tg_cfg.aliases = engine.persona.manifest.identity.call_names();
        tg_cfg.api_base = api_base;
        tg_cfg.asr = asr.clone();
        tg_cfg.stickers_root = stickers_root.clone();
        tg_cfg.content_limits = engine.content_limits.clone();
        adapters.push(Arc::new(
            TelegramAdapter::new(tg_cfg).with_persona(Arc::clone(&engine.persona)),
        ));
    }

    if cfg.onebot.enabled {
        let ws_key = cfg.onebot.ws_url_env.as_deref().unwrap_or("ONEBOT_WS_URL");
        let http_key = cfg
            .onebot
            .http_url_env
            .as_deref()
            .unwrap_or("ONEBOT_HTTP_URL");
        let tok_key = cfg
            .onebot
            .access_token_env
            .as_deref()
            .unwrap_or("ONEBOT_ACCESS_TOKEN");
        let self_key = cfg
            .onebot
            .self_id_env
            .as_deref()
            .unwrap_or("ONEBOT_SELF_ID");
        let ws_url = env_non_empty(ws_key);
        let http_base = env_non_empty(http_key).unwrap_or_else(|| {
            if ws_url.is_some() {
                String::new()
            } else {
                "http://127.0.0.1:3000".to_string()
            }
        });
        let self_id = env::var(self_key).unwrap_or_default();
        let mut ob_cfg = OneBotV11Config::new(http_base, self_id);
        ob_cfg.ws_url = ws_url;
        ob_cfg.access_token = env_non_empty(tok_key);
        if let Some(raw_aliases) = env_non_empty("ONEBOT_ALIASES") {
            let parsed: Vec<String> = raw_aliases
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            if !parsed.is_empty() {
                ob_cfg.aliases = parsed;
            }
        } else {
            ob_cfg.aliases = engine.persona.manifest.identity.call_names();
        }
        ob_cfg.asr = asr.clone();
        ob_cfg.stickers_root = stickers_root.clone();
        ob_cfg.content_limits = engine.content_limits.clone();
        adapters.push(Arc::new(
            OneBotV11Adapter::new(ob_cfg)
                .with_bot_identity(engine.bot_identity())
                .with_persona(Arc::clone(&engine.persona)),
        ));
    }

    if cfg.discord.enabled {
        let tok_key = cfg
            .discord
            .token_env
            .as_deref()
            .unwrap_or("DISCORD_BOT_TOKEN");
        let token = env_non_empty(tok_key).ok_or_else(|| {
            format!("Discord enabled in adapters config, but env var `{tok_key}` is unset or empty")
        })?;
        let mut dc_cfg = DiscordConfig::new(token);
        if let Some(api) = cfg
            .discord
            .api_base
            .clone()
            .or_else(|| env_non_empty("DISCORD_API_BASE"))
        {
            dc_cfg.api_base = api;
        }
        if let Some(gw) = cfg
            .discord
            .gateway_url
            .clone()
            .or_else(|| env_non_empty("DISCORD_GATEWAY_URL"))
        {
            dc_cfg.gateway_url = gw;
        }
        let bid_key = cfg
            .discord
            .bot_id_env
            .as_deref()
            .unwrap_or("DISCORD_BOT_ID");
        if let Some(bot_id) = env_non_empty(bid_key) {
            dc_cfg.bot_user_id = bot_id;
        }
        if let Some(intents) = env_non_empty("DISCORD_INTENTS").and_then(|v| v.parse::<u64>().ok())
        {
            dc_cfg.intents = intents;
        }
        dc_cfg.aliases = engine.persona.manifest.identity.call_names();
        dc_cfg.stickers_root = stickers_root;
        dc_cfg.content_limits = engine.content_limits.clone();
        adapters.push(Arc::new(
            DiscordAdapter::new(dc_cfg)
                .with_bot_identity(engine.bot_identity())
                .with_persona(Arc::clone(&engine.persona)),
        ));
    }

    Ok(adapters)
}
