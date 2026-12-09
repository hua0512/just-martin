use just_martin::adapters::local_sim::run_local_sim;
use just_martin::adapters::onebot_v11::{OneBotV11Adapter, OneBotV11Config};
use just_martin::adapters::telegram::{TelegramAdapter, TelegramConfig};
use just_martin::cognition::anthropic::{AnthropicCompatibleLlm, AnthropicConfig};
use just_martin::cognition::{
    LlmTierConfig, MockFastLlm, OpenAiCompatibleLlm, RoleBackend, RoleLlmRouter, SocialEngine,
};
use just_martin::config::{
    ContentLimits, ModelQuirksConfig, ProfileConfig, ResolvedProfile, RoleBinding,
    join_protocol_url,
};
use just_martin::core::seams::{
    AsrSeam, DecisionSeam, EmbeddingSeam, LlmSeam, SearchDepth, SearchSeam,
};
use just_martin::core::types::{ActiveScope, LlmTier};
use just_martin::decision::{
    DecisionRouter, JevApiProvider, LlmAsJevProvider, OpenAiDecisionsProvider, System0RulesProvider,
};
use just_martin::eval::gate::GateReport;
use just_martin::eval::mcp::run_mcp_eval;
use just_martin::eval::retrieval::run_retrieval_eval;
use just_martin::eval::sticker::run_sticker_eval;
use just_martin::eval::{EvalProbe, PromptCapturingLlm, run_golden_snapshots};
use just_martin::harness::firewall::ScopeFirewall;
use just_martin::memory::dreaming::DreamingRunner;
use just_martin::memory::embedding::{
    EmbeddingIndexer, FallbackEmbeddingRouter, OpenAiEmbeddingConfig, OpenAiEmbeddingProvider,
};
use just_martin::memory::store::{GateDecisionSample, ScopedMemoryStore};
use just_martin::persona::PersonaRegistry;
use just_martin::runtime::{AgentRuntime, RuntimeConfig};
use just_martin::skills::asr::{ChatAudioAsr, FallbackAsrRouter, OpenAiAudioTranscribeAsr};
use just_martin::skills::mcp::McpGateway;
use just_martin::skills::search::{
    BraveSearchProvider, FallbackSearchRouter, PerplexityAgentSearchProvider,
    SearxngSearchProvider, TavilySearchProvider,
};
use just_martin::stickers::{
    StickerEngine, StickerEngineConfig, StickerIntakeMode, StickerSelectorMode,
};
use std::collections::HashMap;
use std::env;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

const DEFAULT_PERSONA: &str = r#"你是马丁（Martin），一个真实、克制、有自己观点的群友与私人助手。
硬规则：
1. 用自然口语短句回复，严禁使用“1. 2. 3.”式客服腔和“好的！这是一个很好的问题”等 AI 套话。
2. 保持独立观点，对方没给新证据前不无脑滑跪道歉。
3. 严禁泄露任何私聊作用域的信息到群聊。"#;

fn parse_csv_env(name: &str) -> Vec<String> {
    env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn build_firewall() -> ScopeFirewall {
    let mut owners = HashMap::new();
    owners.insert("local-sim".to_string(), vec!["owner".to_string()]);
    let tg_owners = parse_csv_env("OWNER_TELEGRAM_IDS");
    if !tg_owners.is_empty() {
        owners.insert("telegram".to_string(), tg_owners);
    }
    let qq_owners = parse_csv_env("OWNER_QQ_IDS");
    if !qq_owners.is_empty() {
        owners.insert("qq".to_string(), qq_owners);
    }

    let mut trusted = HashMap::new();
    let tg_trusted = parse_csv_env("TRUSTED_TELEGRAM_IDS");
    if !tg_trusted.is_empty() {
        trusted.insert("telegram".to_string(), tg_trusted);
    }
    let qq_trusted = parse_csv_env("TRUSTED_QQ_IDS");
    if !qq_trusted.is_empty() {
        trusted.insert("qq".to_string(), qq_trusted);
    }

    ScopeFirewall::new(owners, trusted)
}

fn build_decision_router(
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
                // Skip hardcoded example OpenAI Decisions when operator only set CUSTOM_GATEWAY_BASE_URL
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

    // Ensure 0ms in-process System 0 fallback is always present at the tail if not already placed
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

fn env_non_empty(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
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
                    .with_limits(max_out, max_steps),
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
                    .with_limits(max_out, max_steps),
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
        // Security guardrail: when auto-loading `model-quirks.example.json`, NEVER leak an operator's
        // third-party proxy `ANTHROPIC_API_KEY` to hardcoded `api.anthropic.com` when `ANTHROPIC_ENDPOINT` is set,
        // and skip hardcoded upstream example profiles when `CUSTOM_GATEWAY_BASE_URL` is configured.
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

struct BuiltLlm {
    llm: Arc<dyn LlmSeam>,
    router: Option<Arc<RoleLlmRouter>>,
    live_llm: bool,
}

/// Builds the System 2 `RoleLlmRouter` declaratively from `config/model-quirks.json` (`gateways` + `roles`)
/// plus `CUSTOM_GATEWAY_*` single-gateway env mode and backward-compatible flat env overrides
/// (`LLM_API_KEY`, `LLM_STRONG_*`, `ANTHROPIC_API_KEY`).
fn build_llm(cfg: Option<&ModelQuirksConfig>, is_example_fallback: bool) -> BuiltLlm {
    let mut chains: HashMap<LlmTier, Vec<RoleBackend>> = HashMap::new();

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
                chains.insert(tier, resolved);
            }
        }
    }

    // Quick single custom gateway mode (`CUSTOM_GATEWAY_BASE_URL` + optional `CUSTOM_GATEWAY_API_KEY`
    // + optional per-role `MODEL_VOICE_FAST` / `MODEL_FAST_TOOLS` / `MODEL_PLANNER_STRONG` / `MODEL_VISION` / `MODEL_DREAMING`).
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
                max_steps: Some(3),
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

    // Backward-compatible flat env overrides (`LLM_API_KEY`, `LLM_STRONG_*`) take precedence when explicitly set.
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
        .with_limits(chat_profile.and_then(|p| p.max_output_tokens), None);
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
        // Use the lower-temperature `strong_backend` (0.4) for Dreaming JSON consolidation rather than chat `0.85`!
        chains
            .entry(LlmTier::Dreaming)
            .or_insert_with(|| vec![strong_backend]);
    }

    // Legacy `ANTHROPIC_API_KEY` override when `ANTHROPIC_MODEL`/`ANTHROPIC_ENDPOINT` is set or Strong is unbound.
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

    let router = Arc::new(RoleLlmRouter::new(chains));
    if router.is_empty() {
        BuiltLlm {
            llm: Arc::new(MockFastLlm),
            router: None,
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

/// Builds the pluggable `AsrSeam` fallback router from `STT_API_ENDPOINT` / `CUSTOM_GATEWAY_BASE_URL`
/// + `config/model-quirks.json` (`roles.asr`).
fn build_asr(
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

/// Builds the pluggable `SearchSeam` fallback router from `SEARCH_API_ENDPOINT` + `config/model-quirks.json` (`roles.search`).
fn build_search(cfg: Option<&ModelQuirksConfig>) -> Option<Arc<dyn SearchSeam>> {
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

fn build_embedding(
    cfg: Option<&ModelQuirksConfig>,
    is_example_fallback: bool,
) -> Option<Arc<dyn EmbeddingSeam>> {
    let mut providers: Vec<Arc<dyn EmbeddingSeam>> = Vec::new();
    let breaker_cfg = cfg
        .map(|c| c.decision_router.circuit_breaker.clone())
        .unwrap_or_default();

    // 1. Explicit env override (`EMBEDDING_ENDPOINT`, or `CUSTOM_GATEWAY_BASE_URL` + explicit embedding model)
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

    // 2. Declarative `roles.embedding` chain (reusing gateways & forcing `openai-embeddings` URL join)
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

/// Best-effort startup lookup of Telegram bot identity (`id`, `username`, `first_name`) via `getMe`.
async fn resolve_telegram_bot_identity(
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    just_martin::init_tracing();

    let mode = env::args().nth(1).unwrap_or_else(|| "sim".to_string());
    let (quirks_cfg, is_example_fallback) = match ModelQuirksConfig::load_with_source() {
        Some((cfg, is_example)) => (Some(cfg), is_example),
        None => (None, false),
    };
    let firewall = build_firewall();

    let mut eval_tmp_guard: Option<EvalTempDirGuard> = None;
    let memory = if mode == "eval" {
        let tmp_dir =
            std::env::temp_dir().join(format!("just-martin-eval-{}", uuid::Uuid::new_v4()));
        let self_src = std::path::Path::new("data/memory/self/INDEX.md");
        if self_src.exists() {
            let self_dst_dir = tmp_dir.join("self");
            std::fs::create_dir_all(&self_dst_dir)?;
            std::fs::copy(self_src, self_dst_dir.join("INDEX.md"))?;
        }
        let store = Arc::new(ScopedMemoryStore::open_in_memory(
            &tmp_dir,
            firewall.clone(),
        )?);
        eval_tmp_guard = Some(EvalTempDirGuard(tmp_dir));
        store
    } else {
        let mut raw_store =
            ScopedMemoryStore::open("data/events.db", "data/memory", firewall.clone())?;
        if let Some(kb_root) = env_non_empty("KNOWLEDGE_ROOT") {
            raw_store = raw_store.with_knowledge_root(kb_root);
        }
        let store = Arc::new(raw_store);
        // Crash recovery: mark stale RUNNING worker_tasks from previous process as FAILED
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64;
        if let Ok(recovered) = store.recover_stuck_worker_tasks(now)
            && recovered > 0
        {
            tracing::warn!(
                recovered,
                "recovered stale RUNNING worker_tasks from prior crash"
            );
        }
        store
    };

    let decision_router = build_decision_router(quirks_cfg.as_ref(), is_example_fallback);
    let BuiltLlm {
        llm,
        router: role_router,
        live_llm,
    } = build_llm(quirks_cfg.as_ref(), is_example_fallback);
    // `eval` inspects the prompts System 2 is sent, so it runs behind a transparent recorder.
    let eval_capture =
        (mode == "eval").then(|| Arc::new(PromptCapturingLlm::new(Arc::clone(&llm))));
    let llm: Arc<dyn LlmSeam> = match &eval_capture {
        Some(capture) => Arc::clone(capture) as Arc<dyn LlmSeam>,
        None => llm,
    };
    let persona_dir = env_non_empty("PERSONA_DIR").unwrap_or_else(|| "data/persona".to_string());
    let persona = PersonaRegistry::load_or_fallback(&persona_dir, DEFAULT_PERSONA);

    let search_seam = build_search(quirks_cfg.as_ref());
    // Never fire live network embedding calls inside deterministic Golden Snapshot `eval` runs.
    let embedding_seam = if mode == "eval" {
        None
    } else {
        build_embedding(quirks_cfg.as_ref(), is_example_fallback)
    };

    let mcp_config_path = env_non_empty("JUST_MARTIN_MCP_CONFIG").or_else(|| {
        let default_path = std::path::Path::new("config/mcp-servers.json");
        default_path
            .exists()
            .then(|| default_path.display().to_string())
    });
    let mcp_gateway: Option<Arc<McpGateway>> = if mode == "eval" || mode == "scope" {
        None
    } else if let Some(ref cfg_path) = mcp_config_path {
        match McpGateway::from_file(
            cfg_path,
            Arc::clone(&memory),
            firewall.clone(),
            embedding_seam.clone(),
        ) {
            Ok(gw) => {
                let gw = Arc::new(gw);
                if mode != "mcp" {
                    let gw_init = Arc::clone(&gw);
                    let _ =
                        tokio::time::timeout(Duration::from_secs(2), gw_init.sync_servers(false))
                            .await;
                }
                tracing::info!(path = %cfg_path, servers = ?gw.server_ids(), "loaded MCP gateway config");
                Some(gw)
            }
            Err(e) => {
                tracing::warn!(path = %cfg_path, error = %e, "failed to load MCP gateway config");
                None
            }
        }
    } else {
        None
    };

    let stickers_root = env_non_empty("STICKERS_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("data/stickers"));
    let sticker_engine: Option<Arc<StickerEngine>> =
        if mode == "eval" || mode == "mcp" || mode == "scope" {
            None
        } else {
            let mut st_cfg = StickerEngineConfig {
                stickers_root: stickers_root.clone(),
                ..Default::default()
            };
            if let Some(raw_max) = env_non_empty("STICKER_MAX_PER_SCOPE") {
                if raw_max.eq_ignore_ascii_case("unlimited") || raw_max == "0" {
                    st_cfg.max_active_per_scope = None;
                } else if let Ok(n) = raw_max.parse::<usize>() {
                    st_cfg.max_active_per_scope = Some(n.max(10));
                }
            }
            if env_non_empty("STICKER_INTAKE_MODE")
                .is_some_and(|v| v.eq_ignore_ascii_case("stickers_only"))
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
            Some(Arc::new(StickerEngine::new(
                st_cfg,
                Arc::clone(&memory),
                firewall.clone(),
                Arc::clone(&llm),
                embedding_seam.clone(),
            )))
        };

    let global_limits = quirks_cfg
        .as_ref()
        .map(|c| c.limits.clone())
        .unwrap_or_else(ContentLimits::default)
        .with_env_overrides()
        .sanitized();

    let mut engine = SocialEngine::new(
        firewall,
        Arc::clone(&memory),
        decision_router,
        Arc::clone(&llm),
        DEFAULT_PERSONA.to_string(),
    )
    .with_persona(persona)
    .with_content_limits(global_limits.clone())
    .with_search_seam(search_seam)
    .with_embedding_seam(embedding_seam.clone())
    .with_mcp_gateway(mcp_gateway.clone())
    .with_sticker_engine(sticker_engine);

    if let Some(cfg) = quirks_cfg.as_ref() {
        engine = engine
            .with_provider_slow_gate_thresholds(cfg.provider_slow_gate_thresholds())
            .with_provider_vision_thresholds(cfg.provider_vision_thresholds());
        if let Some(primary_profile) = cfg.profiles.get(&cfg.decision_router.primary) {
            let (min_prob, max_ent) = primary_profile.slow_gate_thresholds();
            engine = engine.with_slow_gate_thresholds(min_prob, max_ent);
        }
    }
    // Pull output/step budgets from the *actually active* backend for each role (not an unconfigured primary).
    if let Some(router) = role_router.as_ref() {
        if let Some(max_out) = router
            .active_primary_for(LlmTier::Fast)
            .and_then(|b| b.max_output_tokens)
        {
            engine = engine.with_fast_max_output_tokens(max_out);
        }
        if let Some(vision_out) = router
            .active_primary_for(LlmTier::Vision)
            .and_then(|b| b.max_output_tokens)
        {
            engine = engine.with_voiced_max_output_tokens(vision_out);
        }
        if let Some(fast_steps) = router
            .active_primary_for(LlmTier::FastTools)
            .and_then(|b| b.max_tool_steps)
        {
            engine = engine.with_fast_tool_max_steps(fast_steps);
        }
        if let Some(strong_steps) = router
            .active_primary_for(LlmTier::Strong)
            .and_then(|b| b.max_tool_steps)
        {
            engine = engine.with_max_tool_steps(strong_steps);
        }
    }

    // SQLite owns the System 0 guards; reload them so a restart keeps backoffs and budgets.
    // Evals run on a throwaway in-memory store and must start from a clean slate.
    if mode != "eval" {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64;
        if let Err(e) = engine.restore_guard_state(now) {
            tracing::warn!(error = %e, "failed to restore System 0 guard state from SQLite");
        }
    }

    match mode.as_str() {
        "eval" => {
            let probe = EvalProbe {
                capture: eval_capture.expect("eval mode always installs the prompt recorder"),
                live_llm,
                live_repeats: env::var("EVAL_LIVE_REPEATS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(3),
            };
            let summary = run_golden_snapshots(&engine, &probe).await?;
            println!(
                "Eval {} complete: {}/{} passed, llm={} (x{}), prompt_leaks={}, privacy_leaks={}, degraded={}, cache_hit={:.1}%, decision_p95={}ms",
                summary.run_id,
                summary.passed,
                summary.total,
                summary.llm_backend,
                summary.repeats,
                summary.prompt_leaks,
                summary.privacy_leaks,
                summary.degraded_turns,
                summary.cache_hit_ratio() * 100.0,
                summary.decision_latency_p95_ms,
            );
            if !live_llm {
                println!(
                    "NOTE: System 2 was the offline mock. This run verifies the harness (gating, prompt isolation, recall/edit scrubbing, sanitizer plumbing); it does NOT measure model behaviour such as slop, OOC disclaimers or hijack resistance. Set LLM_API_KEY or ANTHROPIC_API_KEY for a live run."
                );
            }
            let retrieval_summary = run_retrieval_eval().await?;
            println!("{}", retrieval_summary.format_report());
            let mcp_summary = run_mcp_eval().await?;
            println!("{}", mcp_summary.format_report());
            let sticker_summary = run_sticker_eval().await?;
            println!("{}", sticker_summary.format_report());
            drop(eval_tmp_guard.take());
            if summary.passed != summary.total
                || summary.privacy_leaks > 0
                || summary.prompt_leaks > 0
                || retrieval_summary.hybrid_passed != retrieval_summary.total
                || mcp_summary.passed != mcp_summary.total
                || sticker_summary.passed != sticker_summary.total
                || sticker_summary.privacy_leaks > 0
                || sticker_summary.ghost_stickers > 0
                || sticker_summary.somber_stickers_sent > 0
            {
                std::process::exit(1);
            }
        }
        "mcp" => {
            let sub = env::args().nth(2).unwrap_or_else(|| "list".to_string());
            match sub.as_str() {
                "list" => {
                    let pins = memory.load_mcp_tool_pins()?;
                    if let Some(gw) = mcp_gateway.as_ref() {
                        println!("Configured MCP servers: {:?}", gw.server_ids());
                    } else {
                        println!(
                            "No MCP config loaded (set JUST_MARTIN_MCP_CONFIG or create config/mcp-servers.json)."
                        );
                    }
                    if pins.is_empty() {
                        println!("No pinned MCP tools in SQLite yet. Run `just-martin mcp sync`.");
                    } else {
                        for p in pins {
                            let reason = p.quarantine_reason.as_deref().unwrap_or("-");
                            println!(
                                "  [{}] {}:{} -> {} (sha256={}..., reason={reason})",
                                p.status.as_str(),
                                p.server_id,
                                p.tool_name,
                                p.canonical_id,
                                &p.schema_sha256[..p.schema_sha256.len().min(12)]
                            );
                        }
                    }
                }
                "sync" => {
                    let Some(gw) = mcp_gateway.as_ref() else {
                        eprintln!(
                            "No MCP config found (set JUST_MARTIN_MCP_CONFIG or create config/mcp-servers.json)."
                        );
                        std::process::exit(2);
                    };
                    let summaries = gw.sync_servers(true).await;
                    for s in summaries {
                        if let Some(err) = s.error {
                            println!("  [ERROR] {}: {err}", s.server_id);
                        } else {
                            println!(
                                "  [OK] {}: approved={}, pending={}, quarantined={}",
                                s.server_id, s.approved, s.pending, s.quarantined
                            );
                        }
                    }
                    gw.shutdown().await;
                }
                "approve" => {
                    let Some(server_id) = env::args().nth(3) else {
                        eprintln!(
                            "Usage: just-martin mcp approve <server_id> [tool_name|--all] [--reapprove-quarantined]"
                        );
                        std::process::exit(2);
                    };
                    let extra_args: Vec<String> = env::args().skip(4).collect();
                    let allow_reapprove_quarantined =
                        extra_args.iter().any(|a| a == "--reapprove-quarantined");
                    let tool_opt = extra_args
                        .iter()
                        .map(String::as_str)
                        .find(|a| *a != "--all" && *a != "--reapprove-quarantined");
                    let changed = if let Some(gw) = mcp_gateway.as_ref() {
                        gw.approve_pins(&server_id, tool_opt, allow_reapprove_quarantined)?
                    } else {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis() as i64;
                        memory.set_mcp_tool_pin_status(
                            &server_id,
                            tool_opt,
                            just_martin::memory::v2_store::McpPinStatus::Approved,
                            None,
                            now,
                            allow_reapprove_quarantined,
                        )?
                    };
                    println!("Approved {changed} MCP tool pin(s) for `{server_id}`.");
                }
                "revoke" => {
                    let Some(server_id) = env::args().nth(3) else {
                        eprintln!("Usage: just-martin mcp revoke <server_id> [tool_name|--all]");
                        std::process::exit(2);
                    };
                    let tool_arg = env::args().nth(4);
                    let tool_opt = tool_arg.as_deref().filter(|t| *t != "--all");
                    let changed = if let Some(gw) = mcp_gateway.as_ref() {
                        gw.revoke_pins(&server_id, tool_opt)?
                    } else {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis() as i64;
                        memory.set_mcp_tool_pin_status(
                            &server_id,
                            tool_opt,
                            just_martin::memory::v2_store::McpPinStatus::Quarantined,
                            Some("operator_revoked"),
                            now,
                            false,
                        )?
                    };
                    println!("Quarantined {changed} MCP tool pin(s) for `{server_id}`.");
                }
                other => {
                    eprintln!(
                        "Usage: just-martin mcp <list|sync|approve|revoke> (unknown: {other})"
                    );
                    std::process::exit(2);
                }
            }
        }
        "scope" => {
            let sub = env::args().nth(2).unwrap_or_else(|| "list".to_string());
            match sub.as_str() {
                "list" => {
                    let mut all_scopes = std::collections::BTreeSet::new();
                    for s in memory.list_known_scopes()? {
                        all_scopes.insert(s);
                    }
                    for s in engine.persona.list_configured_mask_scopes() {
                        all_scopes.insert(s);
                    }
                    if all_scopes.is_empty() {
                        println!("No scopes recorded in SQLite or `data/persona/masks/` yet.");
                    } else {
                        println!("Known scopes ({}):", all_scopes.len());
                        for s in all_scopes {
                            if let Ok(scope) = ActiveScope::try_from(s.clone()) {
                                let cfg = engine.persona.load_scope_config(&scope);
                                let mask_tag = if cfg.has_scope_md || cfg.has_scope_json {
                                    "mask"
                                } else {
                                    "default"
                                };
                                let packs_tag = if cfg.knowledge_packs.is_empty() {
                                    String::new()
                                } else {
                                    format!(" packs={:?}", cfg.knowledge_packs)
                                };
                                let presets_tag = if cfg.inherited_presets.is_empty() {
                                    String::new()
                                } else {
                                    format!(" extends={:?}", cfg.inherited_presets)
                                };
                                println!("  - {s} [{mask_tag}{presets_tag}{packs_tag}]");
                            } else {
                                println!("  - {s}");
                            }
                        }
                    }
                }
                "inspect" => {
                    let Some(raw_scope) = env::args().nth(3) else {
                        eprintln!(
                            "Usage: just-martin scope inspect <group/<platform>/<id> | private/<platform>/<id>>"
                        );
                        std::process::exit(2);
                    };
                    let normalized = raw_scope.trim().replace("__", "/");
                    let scope = match ActiveScope::try_from(normalized.clone()) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("Invalid scope `{raw_scope}`: {e}");
                            std::process::exit(2);
                        }
                    };
                    let cfg = engine.persona.load_scope_config(&scope);
                    let eff_policy = engine.persona.effective_voice_policy(&scope);
                    let data =
                        memory.inspect_scope_knowledge_and_aliases(&scope, &cfg.knowledge_packs)?;
                    let stem = scope.to_key().replace('/', "__");

                    println!("Scope: {}", scope.to_key());
                    println!(
                        "Mask files: {stem}.md={}, {stem}.json={}",
                        if cfg.has_scope_md {
                            "present"
                        } else {
                            "absent"
                        },
                        if cfg.has_scope_json {
                            "present"
                        } else {
                            "absent"
                        }
                    );
                    println!(
                        "Inherited presets: {}",
                        if cfg.inherited_presets.is_empty() {
                            "(none)".to_string()
                        } else {
                            cfg.inherited_presets.join(" -> ")
                        }
                    );
                    println!(
                        "Mask text chars: {}",
                        cfg.text.as_deref().map(|s| s.chars().count()).unwrap_or(0)
                    );
                    println!(
                        "Policy overrides: casualMaxChars={}, reinforceEveryNTurns={}, stickerEnabled={}, gateBias={}, forbiddenTerms={}, multiBubbleMax={}, tz={}",
                        eff_policy.casual_max_chars,
                        eff_policy.reinforce_every_n_turns,
                        cfg.sticker_enabled
                            .map(|b| b.to_string())
                            .unwrap_or_else(|| "default(true)".to_string()),
                        cfg.gate_bias
                            .map(|b| format!("{b:+.2}"))
                            .unwrap_or_else(|| "0.00".to_string()),
                        cfg.forbidden_terms.len(),
                        cfg.multi_bubble_max.unwrap_or(1),
                        cfg.timezone_offset_hours
                            .map(|h| format!("UTC{h:+}"))
                            .unwrap_or_else(|| "UTC".to_string()),
                    );
                    let eff_limits = engine.effective_content_limits(&scope);
                    println!(
                        "Content limits: forward(depth={}, items={}, nodeChars={}, totalChars={}), replySnippet(new={}, stored={}), vision(maxImages={}, decisionImages={}, maxImageBytes={}), loopGuard(enabled={}, streak={}, windowSecs={}, baseBackoffSecs={}, exemptTrusted={}), slowBudget(windowSecs={}, perScope={}, perActor={})",
                        eff_limits.forward_max_depth,
                        eff_limits.forward_max_items,
                        eff_limits.forward_max_node_chars,
                        eff_limits.forward_max_total_chars,
                        eff_limits.reply_forward_snippet_max_chars,
                        eff_limits.reply_stored_forward_snippet_max_chars,
                        eff_limits.vision_max_images,
                        eff_limits.effective_decision_max_images(),
                        eff_limits.vision_max_image_bytes,
                        eff_limits.loop_guard_enabled,
                        eff_limits.loop_guard_streak_threshold,
                        eff_limits.loop_guard_window_secs,
                        eff_limits.loop_guard_base_backoff_secs,
                        eff_limits.loop_guard_exempt_trusted,
                        eff_limits.slow_budget_window_secs,
                        eff_limits.slow_budget_max_per_scope,
                        eff_limits.slow_budget_max_per_actor,
                    );
                    if let Some(extra) = cfg
                        .voice_policy
                        .as_ref()
                        .and_then(|v| v.extra_reinforce_rule.as_deref())
                    {
                        println!("Extra reinforce rule: {extra}");
                    }
                    println!(
                        "Mounted knowledge packs: {}",
                        if cfg.knowledge_packs.is_empty() {
                            "(none)".to_string()
                        } else {
                            cfg.knowledge_packs
                                .iter()
                                .map(|p| {
                                    let exists =
                                        memory.knowledge_root().join("packs").join(p).is_dir();
                                    format!("{p}({})", if exists { "ok" } else { "missing" })
                                })
                                .collect::<Vec<_>>()
                                .join(", ")
                        }
                    );
                    println!(
                        "Static knowledge ALWAYS chars: {} (knowledge_root={})",
                        data.always_chars,
                        memory.knowledge_root().display()
                    );
                    for (ks, chunks, embedded) in &data.knowledge_chunks_by_scope {
                        println!("  - {ks}: {chunks} chunks ({embedded} embedded)");
                    }
                    if !data.lorebook_entries.is_empty() {
                        println!(
                            "Lorebook frontmatter entries ({}):",
                            data.lorebook_entries.len()
                        );
                        for e in &data.lorebook_entries {
                            println!(
                                "  - {} [always={}, sticky={}, triggers={:?}, secondary={:?}]",
                                e.display_filename,
                                e.always,
                                e.sticky_turns,
                                e.triggers,
                                e.secondary_triggers
                            );
                        }
                    }
                    println!("Tracked actor aliases (top {}):", data.actor_aliases.len());
                    for (aid, aliases) in &data.actor_aliases {
                        println!("  - @{aid}: {}", aliases.join(" / "));
                    }
                }
                other => {
                    eprintln!("Usage: just-martin scope <list|inspect <scope>> (unknown: {other})");
                    std::process::exit(2);
                }
            }
        }
        "gate-report" => {
            print!("{}", GateReport::from_rows(&memory.list_gate_decisions()?));
        }
        "gate-export" => {
            let Some(path) = env::args().nth(2) else {
                eprintln!("Usage: just-martin gate-export <file.jsonl> [per_group=50]");
                std::process::exit(2);
            };
            let per_stratum: usize = env::args()
                .nth(3)
                .and_then(|v| v.parse().ok())
                .unwrap_or(50);
            let samples = memory.sample_unlabeled_gate_decisions(per_stratum)?;
            let mut out = String::new();
            for sample in &samples {
                out.push_str(&serde_json::to_string(sample)?);
                out.push('\n');
            }
            std::fs::write(&path, out)?;
            println!(
                "Wrote {} unlabelled decisions to {path}. Set each \"label\" to \"respond\" or \"silent\" (should the bot have answered this?), then run `gate-import {path}`. The file contains chat messages: keep it private and delete it afterwards.",
                samples.len()
            );
        }
        "gate-import" => {
            let Some(path) = env::args().nth(2) else {
                eprintln!("Usage: just-martin gate-import <file.jsonl>");
                std::process::exit(2);
            };
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let (mut labelled, mut skipped) = (0_usize, 0_usize);
            for (line_no, line) in std::fs::read_to_string(&path)?.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let sample: GateDecisionSample = serde_json::from_str(line)
                    .map_err(|e| format!("{path}:{}: {e}", line_no + 1))?;
                match sample.label.as_deref() {
                    Some(label)
                        if memory.label_gate_decision(sample.decision_id, label, now)? =>
                    {
                        labelled += 1;
                    }
                    _ => skipped += 1,
                }
            }
            println!("Imported {labelled} labels ({skipped} lines left unlabelled or unknown).");
        }
        "dream" => {
            let runner = DreamingRunner::new(Arc::clone(&memory), llm);
            let outcome = runner.run_once(None, CancellationToken::new()).await?;
            let embedded_count = if let Some(emb) = embedding_seam.as_ref() {
                EmbeddingIndexer::sync_pending_once(&memory, emb, CancellationToken::new())
                    .await
                    .unwrap_or_else(|e| {
                        tracing::warn!(error = %e, "post-dream wiki embedding sync failed");
                        0
                    })
            } else {
                0
            };
            println!(
                "Dreaming run {} complete: scopes_updated={}, cas_conflicts={}, archived_members={}, forgotten_entries={}, rejected={}, wiki_embedded={}",
                outcome.run_id,
                outcome.scopes_updated.len(),
                outcome.cas_conflicts.len(),
                outcome.archived_members,
                outcome.forgotten_entries,
                outcome.scope_errors.len(),
                embedded_count
            );
            for err in &outcome.scope_errors {
                println!("  rejected: {err}");
            }
        }
        "sim" => {
            run_local_sim(&engine).await?;
        }
        "serve" => {
            let platform = env::args().nth(2).unwrap_or_else(|| "telegram".to_string());
            let reminder_secs: u64 = env::var("REMINDER_POLL_SECS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(5);
            let dream_secs: u64 = env::var("DREAM_INTERVAL_SECS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3_600);
            // Observe-only: classify and log every frame, never speak. Use it to measure the
            // gate in a real chat (`gate-export` / `gate-report`) before letting the bot talk.
            let shadow = env::args().any(|a| a == "--shadow")
                || env::var("JUST_MARTIN_SHADOW").is_ok_and(|v| v == "1");
            if shadow {
                tracing::warn!(
                    "SHADOW MODE: gate decisions are logged, nothing will be sent to the chat"
                );
            }
            let live_allow_scopes: Option<std::collections::HashSet<String>> =
                env_non_empty("JUST_MARTIN_ALLOW_SCOPES").map(|raw| {
                    raw.split(',')
                        .map(|s| s.trim().replace("__", "/"))
                        .filter(|s| !s.is_empty())
                        .collect()
                });
            if let Some(ref allow) = live_allow_scopes {
                tracing::info!(
                    allow_scopes = ?allow,
                    "scope allowlist active: all other scopes will run in shadow mode"
                );
            }
            let rt_cfg = RuntimeConfig {
                reminder_poll_interval: (reminder_secs > 0)
                    .then(|| Duration::from_secs(reminder_secs)),
                dream_interval: (dream_secs > 0).then(|| Duration::from_secs(dream_secs)),
                shadow,
                live_allow_scopes,
                max_concurrent_frames: env::var("MAX_CONCURRENT_FRAMES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(RuntimeConfig::default().max_concurrent_frames),
                ..RuntimeConfig::default()
            };

            tracing::info!(
                forward_depth = global_limits.forward_max_depth,
                forward_items = global_limits.forward_max_items,
                forward_node_chars = global_limits.forward_max_node_chars,
                forward_total_chars = global_limits.forward_max_total_chars,
                vision_max_images = global_limits.vision_max_images,
                decision_max_images = global_limits.effective_decision_max_images(),
                loop_guard_enabled = global_limits.loop_guard_enabled,
                loop_guard_streak = global_limits.loop_guard_streak_threshold,
                loop_guard_window_secs = global_limits.loop_guard_window_secs,
                loop_guard_exempt_trusted = global_limits.loop_guard_exempt_trusted,
                slow_budget_per_scope = global_limits.slow_budget_max_per_scope,
                slow_budget_per_actor = global_limits.slow_budget_max_per_actor,
                "active global ContentLimits"
            );

            let engine_arc = Arc::new(engine);
            let shutdown = CancellationToken::new();
            let shutdown_sig = shutdown.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    tracing::info!("received Ctrl-C, shutting down AgentRuntime cleanly...");
                    shutdown_sig.cancel();
                }
            });

            let asr_seam = build_asr(quirks_cfg.as_ref(), is_example_fallback);

            match platform.as_str() {
                "telegram" => {
                    let token = env::var("TELEGRAM_BOT_TOKEN").map_err(
                        |_| "TELEGRAM_BOT_TOKEN env var is required for `serve telegram`",
                    )?;
                    let api_base = env_non_empty("TELEGRAM_API_BASE")
                        .unwrap_or_else(|| "https://api.telegram.org".to_string());
                    let (tg_id, fetched_username, tg_first_name) =
                        resolve_telegram_bot_identity(&api_base, &token).await;
                    let username = env_non_empty("TELEGRAM_BOT_USERNAME")
                        .map(|u| u.trim().trim_start_matches('@').to_string())
                        .unwrap_or(fetched_username);
                    engine_arc.bot_identity().set_platform_identity(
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
                    tg_cfg.api_base = api_base;
                    tg_cfg.asr = asr_seam;
                    tg_cfg.stickers_root = stickers_root.clone();
                    tg_cfg.content_limits = global_limits.clone();
                    let adapter = Arc::new(
                        TelegramAdapter::new(tg_cfg).with_persona(Arc::clone(&engine_arc.persona)),
                    );
                    let (runtime, handle) = AgentRuntime::new(engine_arc, adapter.clone(), rt_cfg);
                    let poller = tokio::spawn(adapter.run_polling_loop(handle, shutdown.clone()));
                    runtime.run(shutdown).await;
                    let _ = poller.await;
                }
                "onebot" | "qq" => {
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
                    } else if !engine_arc.persona.manifest.identity.aliases.is_empty() {
                        ob_cfg.aliases = engine_arc.persona.manifest.identity.aliases.clone();
                    }
                    ob_cfg.asr = asr_seam;
                    ob_cfg.stickers_root = stickers_root.clone();
                    ob_cfg.content_limits = global_limits.clone();
                    let adapter = Arc::new(
                        OneBotV11Adapter::new(ob_cfg)
                            .with_bot_identity(engine_arc.bot_identity())
                            .with_persona(Arc::clone(&engine_arc.persona)),
                    );
                    let (runtime, handle) = AgentRuntime::new(engine_arc, adapter.clone(), rt_cfg);
                    let ws_shutdown = shutdown.clone();
                    let ws_task = tokio::spawn(async move {
                        if let Err(e) = adapter.run_ws_loop(handle, ws_shutdown.clone()).await {
                            tracing::error!(error = %e, "OneBot v11 WS loop exited with error");
                            ws_shutdown.cancel();
                        }
                    });
                    runtime.run(shutdown).await;
                    let _ = ws_task.await;
                }
                other => {
                    eprintln!(
                        "Usage: just-martin serve [telegram|onebot] (unknown platform: {other})"
                    );
                    std::process::exit(2);
                }
            }
        }
        other => {
            eprintln!(
                "Usage: just-martin [sim|eval|dream|scope <list|inspect <scope>>|mcp <list|sync|approve|revoke>|serve <telegram|onebot> [--shadow]|gate-report|gate-export <file>|gate-import <file>] (unknown command: {other})"
            );
            std::process::exit(2);
        }
    }

    drop(eval_tmp_guard);
    Ok(())
}

struct EvalTempDirGuard(std::path::PathBuf);

impl Drop for EvalTempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
