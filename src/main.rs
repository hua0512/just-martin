use just_martin::adapters::local_sim::run_local_sim;
use just_martin::adapters::onebot_v11::{OneBotV11Adapter, OneBotV11Config};
use just_martin::adapters::telegram::{TelegramAdapter, TelegramConfig};
use just_martin::cognition::anthropic::{AnthropicCompatibleLlm, AnthropicConfig, TieredLlmRouter};
use just_martin::cognition::{LlmTierConfig, MockFastLlm, OpenAiCompatibleLlm, SocialEngine};
use just_martin::config::ModelQuirksConfig;
use just_martin::core::seams::{DecisionSeam, LlmSeam};
use just_martin::decision::{
    DecisionRouter, JevApiProvider, LlmAsJevProvider, OpenAiDecisionsProvider, System0RulesProvider,
};
use just_martin::eval::gate::GateReport;
use just_martin::eval::{EvalProbe, PromptCapturingLlm, run_golden_snapshots};
use just_martin::harness::firewall::ScopeFirewall;
use just_martin::memory::dreaming::DreamingRunner;
use just_martin::memory::store::{GateDecisionSample, ScopedMemoryStore};
use just_martin::persona::PersonaRegistry;
use just_martin::runtime::{AgentRuntime, RuntimeConfig};
use just_martin::skills::SearchApiConfig;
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

fn build_decision_router(cfg: Option<&ModelQuirksConfig>) -> Arc<DecisionRouter> {
    let mut chain: Vec<Arc<dyn DecisionSeam>> = Vec::new();
    let deadline_ms = cfg
        .map(|c| c.decision_router.live_deadline_ms)
        .unwrap_or(300);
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
        let kind = profile.map(|p| p.kind.as_str()).unwrap_or(id.as_str());
        let (pa, pb) = profile.map(|p| p.default_platt()).unwrap_or((1.0, 0.0));
        let per_key_cal = profile.map(|p| p.calibration.clone()).unwrap_or_default();

        match kind {
            "openai-decisions" | "decision-openai-luna" => {
                if let Ok(api_key) = env::var("OPENAI_API_KEY") {
                    let endpoint = env::var("OPENAI_DECISIONS_ENDPOINT")
                        .ok()
                        .or_else(|| profile.and_then(|p| p.endpoint.clone()))
                        .unwrap_or_else(|| "https://api.openai.com/v1/decisions".to_string());
                    let model = env::var("OPENAI_DECISIONS_MODEL")
                        .ok()
                        .or_else(|| profile.and_then(|p| p.model.clone()))
                        .unwrap_or_else(|| "gpt-6-luna".to_string());
                    chain.push(Arc::new(
                        OpenAiDecisionsProvider::new(endpoint, api_key, model, pa, pb)
                            .with_profile_id(id.clone())
                            .with_calibration(per_key_cal),
                    ));
                }
            }
            "jev-api" | "decision-jev" => {
                if let Ok(api_key) = env::var("JEV_API_KEY") {
                    let endpoint = env::var("JEV_ENDPOINT")
                        .ok()
                        .or_else(|| profile.and_then(|p| p.endpoint.clone()))
                        .unwrap_or_else(|| "https://api.typesafe.ai/v1/decide".to_string());
                    chain.push(Arc::new(
                        JevApiProvider::new(endpoint, api_key, pa, pb)
                            .with_profile_id(id.clone())
                            .with_calibration(per_key_cal),
                    ));
                }
            }
            "llm-as-jev" | "decision-local-logprobs" => {
                if let Ok(endpoint) = env::var("LOCAL_DECISION_ENDPOINT") {
                    let api_key = env::var("LOCAL_DECISION_API_KEY").unwrap_or_default();
                    let model = env::var("LOCAL_DECISION_MODEL")
                        .ok()
                        .or_else(|| profile.and_then(|p| p.model.clone()))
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
    Arc::new(DecisionRouter::with_breaker_config(
        chain,
        Duration::from_millis(deadline_ms),
        breaker_cfg,
    ))
}

/// Builds the System 2 client and reports whether it is a live model (`true`) or the offline
/// `MockFastLlm` fallback (`false`), so `eval` can say what it was actually able to measure.
fn build_llm(cfg: Option<&ModelQuirksConfig>) -> (Arc<dyn LlmSeam>, bool) {
    let chat_profile = cfg.and_then(|c| c.profiles.get("chat-fast"));
    let strong_profile = cfg.and_then(|c| c.profiles.get("agent-strong"));

    let fast_llm: Option<Arc<dyn LlmSeam>> = env::var("LLM_API_KEY").ok().map(|api_key| {
        let fast_endpoint = env::var("LLM_ENDPOINT")
            .unwrap_or_else(|_| "https://api.deepseek.com/v1/chat/completions".to_string());
        let fast_model = env::var("LLM_MODEL")
            .ok()
            .or_else(|| chat_profile.and_then(|p| p.model.clone()))
            .unwrap_or_else(|| "deepseek-chat".to_string());
        let fast_temp = chat_profile.and_then(|p| p.temperature).unwrap_or(0.85);

        let strong_endpoint =
            env::var("LLM_STRONG_ENDPOINT").unwrap_or_else(|_| fast_endpoint.clone());
        let strong_api_key = env::var("LLM_STRONG_API_KEY").unwrap_or_else(|_| api_key.clone());
        let strong_model = env::var("LLM_STRONG_MODEL")
            .ok()
            .or_else(|| {
                strong_profile
                    .filter(|p| p.kind == "openai-compatible")
                    .and_then(|p| p.model.clone())
            })
            .unwrap_or_else(|| fast_model.clone());
        let strong_temp = strong_profile.and_then(|p| p.temperature).unwrap_or(0.4);

        let client: Arc<dyn LlmSeam> = Arc::new(OpenAiCompatibleLlm::with_tiers(
            LlmTierConfig {
                endpoint: fast_endpoint,
                api_key,
                model: fast_model,
                temperature: fast_temp,
            },
            LlmTierConfig {
                endpoint: strong_endpoint,
                api_key: strong_api_key,
                model: strong_model,
                temperature: strong_temp,
            },
        ));
        client
    });

    // Optional native Anthropic Messages API (`ANTHROPIC_API_KEY`) for Strong / Vision tiers
    // with explicit Zone 1–3 `cache_control` breakpoints and native `tool_use` loop!
    let anthropic_llm: Option<Arc<dyn LlmSeam>> =
        env::var("ANTHROPIC_API_KEY").ok().map(|api_key| {
            let endpoint = env::var("ANTHROPIC_ENDPOINT")
                .unwrap_or_else(|_| "https://api.anthropic.com/v1/messages".to_string());
            let model = env::var("ANTHROPIC_MODEL")
                .ok()
                .or_else(|| {
                    strong_profile
                        .filter(|p| p.kind == "anthropic-compatible")
                        .and_then(|p| p.model.clone())
                })
                .unwrap_or_else(|| "claude-sonnet-4-5".to_string());
            let temperature = strong_profile.and_then(|p| p.temperature).unwrap_or(0.4);
            let breakpoints = strong_profile
                .map(|p| p.cache_control_breakpoints.clone())
                .filter(|b| !b.is_empty())
                .unwrap_or_else(|| vec!["zone1".into(), "zone2".into(), "zone3".into()]);
            let client: Arc<dyn LlmSeam> = Arc::new(AnthropicCompatibleLlm::new(AnthropicConfig {
                endpoint,
                api_key,
                model,
                temperature,
                cache_breakpoints: breakpoints,
            }));
            client
        });

    match (fast_llm, anthropic_llm) {
        (Some(fast), Some(strong)) => (
            Arc::new(TieredLlmRouter::new(fast, Arc::clone(&strong), strong)),
            true,
        ),
        (Some(fast), None) => (fast, true),
        (None, Some(anthropic)) => (anthropic, true),
        (None, None) => (Arc::new(MockFastLlm), false),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    just_martin::init_tracing();

    let mode = env::args().nth(1).unwrap_or_else(|| "sim".to_string());
    let quirks_cfg = ModelQuirksConfig::load_default_or_example();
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
        let store = Arc::new(ScopedMemoryStore::open(
            "data/events.db",
            "data/memory",
            firewall.clone(),
        )?);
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

    let decision_router = build_decision_router(quirks_cfg.as_ref());
    let (llm, live_llm) = build_llm(quirks_cfg.as_ref());
    // `eval` inspects the prompts System 2 is sent, so it runs behind a transparent recorder.
    let eval_capture =
        (mode == "eval").then(|| Arc::new(PromptCapturingLlm::new(Arc::clone(&llm))));
    let llm: Arc<dyn LlmSeam> = match &eval_capture {
        Some(capture) => Arc::clone(capture) as Arc<dyn LlmSeam>,
        None => llm,
    };
    let persona = PersonaRegistry::load_or_fallback("data/persona", DEFAULT_PERSONA);

    let search_cfg = env::var("SEARCH_API_ENDPOINT")
        .ok()
        .map(|endpoint| SearchApiConfig {
            endpoint,
            api_key: env::var("SEARCH_API_KEY").ok(),
        });

    let mut engine = SocialEngine::new(
        firewall,
        Arc::clone(&memory),
        decision_router,
        Arc::clone(&llm),
        DEFAULT_PERSONA.to_string(),
    )
    .with_persona(persona)
    .with_search_config(search_cfg);

    if let Some(cfg) = quirks_cfg.as_ref() {
        engine = engine
            .with_provider_slow_gate_thresholds(cfg.provider_slow_gate_thresholds())
            .with_provider_vision_thresholds(cfg.provider_vision_thresholds());
        if let Some(primary_profile) = cfg.profiles.get(&cfg.decision_router.primary) {
            let (min_prob, max_ent) = primary_profile.slow_gate_thresholds();
            engine = engine.with_slow_gate_thresholds(min_prob, max_ent);
        }
        if let Some(max_out) = cfg
            .profiles
            .get("chat-fast")
            .and_then(|p| p.max_output_tokens)
        {
            engine = engine.with_fast_max_output_tokens(max_out);
        }
        if let Some(max_steps) = cfg
            .profiles
            .get("agent-strong")
            .and_then(|p| p.max_tool_steps)
        {
            engine = engine.with_max_tool_steps(max_steps);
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
            drop(eval_tmp_guard.take());
            if summary.passed != summary.total
                || summary.privacy_leaks > 0
                || summary.prompt_leaks > 0
            {
                std::process::exit(1);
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
            println!(
                "Dreaming run {} complete: scopes_updated={}, cas_conflicts={}, archived_members={}, forgotten_entries={}, rejected={}",
                outcome.run_id,
                outcome.scopes_updated.len(),
                outcome.cas_conflicts.len(),
                outcome.archived_members,
                outcome.forgotten_entries,
                outcome.scope_errors.len()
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
            let rt_cfg = RuntimeConfig {
                reminder_poll_interval: (reminder_secs > 0)
                    .then(|| Duration::from_secs(reminder_secs)),
                dream_interval: (dream_secs > 0).then(|| Duration::from_secs(dream_secs)),
                shadow,
                max_concurrent_frames: env::var("MAX_CONCURRENT_FRAMES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(RuntimeConfig::default().max_concurrent_frames),
                ..RuntimeConfig::default()
            };

            let engine_arc = Arc::new(engine);
            let shutdown = CancellationToken::new();
            let shutdown_sig = shutdown.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    tracing::info!("received Ctrl-C, shutting down AgentRuntime cleanly...");
                    shutdown_sig.cancel();
                }
            });

            match platform.as_str() {
                "telegram" => {
                    let token = env::var("TELEGRAM_BOT_TOKEN").map_err(
                        |_| "TELEGRAM_BOT_TOKEN env var is required for `serve telegram`",
                    )?;
                    let username = env::var("TELEGRAM_BOT_USERNAME").unwrap_or_default();
                    let mut tg_cfg = TelegramConfig::new(token, username);
                    if let Ok(base) = env::var("TELEGRAM_API_BASE") {
                        tg_cfg.api_base = base;
                    }
                    let adapter = Arc::new(TelegramAdapter::new(tg_cfg));
                    let (runtime, handle) = AgentRuntime::new(engine_arc, adapter.clone(), rt_cfg);
                    let poller = tokio::spawn(adapter.run_polling_loop(handle, shutdown.clone()));
                    runtime.run(shutdown).await;
                    let _ = poller.await;
                }
                "onebot" | "qq" => {
                    let http_base = env::var("ONEBOT_HTTP_URL")
                        .unwrap_or_else(|_| "http://127.0.0.1:3000".to_string());
                    let self_id = env::var("ONEBOT_SELF_ID").unwrap_or_default();
                    let mut ob_cfg = OneBotV11Config::new(http_base, self_id);
                    ob_cfg.ws_url = env::var("ONEBOT_WS_URL").ok();
                    ob_cfg.access_token = env::var("ONEBOT_ACCESS_TOKEN").ok();
                    let adapter = Arc::new(OneBotV11Adapter::new(ob_cfg));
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
                "Usage: just-martin [sim|eval|dream|serve <telegram|onebot> [--shadow]|gate-report|gate-export <file>|gate-import <file>] (unknown command: {other})"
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
