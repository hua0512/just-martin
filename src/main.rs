//! Thin CLI entrypoint for `just-martin`, built entirely on top of the public
//! [`just_martin::prelude`] library facade (`Harness::builder()`, `ModelSuite`, and typed `Plugin`s).

use just_martin::adapters::local_sim::run_local_sim;
use just_martin::bootstrap::{
    build_discord_adapter_from_env, build_onebot_adapter_from_env, build_runtime_config_from_env,
    build_sticker_config_from_env, build_telegram_adapter_from_env,
};
use just_martin::core::types::WikiFilename;
use just_martin::eval::camel_wakeup_multimodal::run_camel_wakeup_multimodal_eval;
use just_martin::eval::cognitive_bridge::run_cognitive_bridge_eval;
use just_martin::eval::gate::{GateCalibrationFit, GateReport};
use just_martin::eval::jargon_and_media::run_jargon_and_media_eval;
use just_martin::eval::mcp::run_mcp_eval;
use just_martin::eval::reminder::run_reminder_eval;
use just_martin::eval::retrieval::run_retrieval_eval;
use just_martin::eval::sticker::run_sticker_eval;
use just_martin::eval::temporal_memory::run_temporal_memory_eval;
use just_martin::eval::webui::run_webui_eval;
use just_martin::eval::{
    EvalProbe, PromptCapturingLlm, run_drift_and_cache_eval, run_golden_snapshots,
};
use just_martin::memory::embedding::EmbeddingIndexer;
use just_martin::memory::jargon::JargonStatus;
use just_martin::memory::store::GateDecisionSample;
use just_martin::memory::v2_store::McpPinStatus;
use just_martin::prelude::*;
use just_martin::skills::apply_owner_self_status_update;
use std::collections::BTreeSet;
use std::env;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

/// Windows gives the main thread 1 MB of stack, which is not enough for `run` in every mode.
const MAIN_STACK_BYTES: usize = 8 * 1024 * 1024;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    std::thread::Builder::new()
        .name("main".into())
        .stack_size(MAIN_STACK_BYTES)
        .spawn(run)?
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

#[tokio::main]
async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    just_martin::init_tracing();

    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_else(|| "sim".to_string());
    let mut models = ModelSuite::from_env();
    let live_llm = models.live_llm;

    if mode == "eval" {
        // Never fire live network embedding calls inside deterministic Golden Snapshot `eval` runs.
        models.embedding = None;
    }

    let eval_capture =
        (mode == "eval").then(|| Arc::new(PromptCapturingLlm::new(Arc::clone(&models.llm))));
    if let Some(ref capture) = eval_capture {
        models.llm = Arc::clone(capture) as Arc<dyn LlmSeam>;
    }

    let shadow_flag = mode == "serve" && args.iter().any(|a| a == "--shadow");
    let serve_all_flag = mode == "serve" && args.iter().any(|a| a == "--all");
    let adapters_cfg_arg = args
        .windows(2)
        .find(|w| w[0] == "--adapters-config")
        .map(|w| w[1].clone());
    let loaded_adapters_cfg = if serve_all_flag {
        Some(
            just_martin::config::AdaptersConfig::load_or_detect_from_env(
                adapters_cfg_arg.as_deref(),
            )
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?,
        )
    } else {
        None
    };
    let webui_env_enabled = env::var("JUST_MARTIN_WEBUI_ENABLED").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    });
    let webui_cli_flag = args.iter().any(|a| a == "--webui");
    let webui_bind_arg = args
        .windows(2)
        .find(|w| w[0] == "--webui-bind" || (mode == "dashboard" && w[0] == "--bind"))
        .map(|w| w[1].clone())
        .or_else(|| {
            loaded_adapters_cfg
                .as_ref()
                .and_then(|c| c.webchat.bind.clone())
        });
    let enable_webui = mode == "dashboard"
        || (mode == "serve"
            && (webui_cli_flag
                || webui_env_enabled
                || loaded_adapters_cfg
                    .as_ref()
                    .is_some_and(|c| c.webchat.enabled)));

    let mut runtime_cfg = build_runtime_config_from_env(shadow_flag);
    if loaded_adapters_cfg
        .as_ref()
        .is_some_and(|c| c.dm_streaming_edit)
    {
        runtime_cfg.dm_streaming_edit = true;
    }

    let mut builder = Harness::builder()
        .models(models)
        .runtime_config(runtime_cfg.clone())
        .plugin(PersonaPlugin::from_env());

    if mode == "eval" {
        builder = builder.ephemeral();
    } else if mode != "dashboard" {
        if mode != "scope" && mode != "jargon" {
            builder = builder.plugin(McpPlugin::from_env().with_eager_sync(mode != "mcp"));
        }
        if mode != "mcp" && mode != "scope" && mode != "jargon" {
            builder = builder.plugin(StickerPlugin::from_env());
        }
    }

    if enable_webui {
        #[cfg(feature = "webui")]
        {
            let mode_label = if mode == "dashboard" {
                "dashboard"
            } else if shadow_flag {
                "shadow"
            } else {
                "live"
            };
            let webui_cfg = WebUiConfig::from_env(webui_bind_arg.as_deref(), mode_label)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
            builder = builder.plugin(WebConsolePlugin::new(webui_cfg));
        }
        #[cfg(not(feature = "webui"))]
        {
            let _ = webui_bind_arg;
            eprintln!(
                "WebUI support was disabled at compile time. Recompile with `--features webui` (default feature)."
            );
            std::process::exit(2);
        }
    }

    let harness = builder.build().await?;
    let engine = harness.engine();
    let memory = harness.memory();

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
            let summary = run_golden_snapshots(engine, &probe).await?;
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
            if live_llm {
                let (passed, total) =
                    just_martin::eval::plans::run_plan_extraction_eval(&*harness.models().llm)
                        .await?;
                println!("Plan extraction (Dreaming model): {passed}/{total} chats read correctly");
            }
            let retrieval_summary = run_retrieval_eval().await?;
            println!("{}", retrieval_summary.format_report());
            let mcp_summary = run_mcp_eval().await?;
            println!("{}", mcp_summary.format_report());
            let sticker_summary = run_sticker_eval().await?;
            println!("{}", sticker_summary.format_report());
            let drift_summary = run_drift_and_cache_eval().await?;
            println!("{}", drift_summary.format_report());
            let reminder_summary = run_reminder_eval().await?;
            println!("{}", reminder_summary.format_report());
            let webui_summary = run_webui_eval().await?;
            println!("{}", webui_summary.format_report());
            let jargon_media_summary = run_jargon_and_media_eval().await?;
            println!("{}", jargon_media_summary.format_report());
            let cognitive_bridge_summary = run_cognitive_bridge_eval().await?;
            println!("{}", cognitive_bridge_summary.format_report());
            let temporal_memory_summary = run_temporal_memory_eval().await?;
            println!("{}", temporal_memory_summary.format_report());
            let camel_wakeup_summary = run_camel_wakeup_multimodal_eval().await?;
            println!("{}", camel_wakeup_summary.format_report());
            let phase3_summary =
                just_martin::eval::sandbox_skills_subagent::run_sandbox_skills_subagent_eval()
                    .await?;
            println!("{}", phase3_summary.format_report());
            let phase4_summary =
                just_martin::eval::privacy_ci::run_privacy_ci_gateway_eval().await?;
            println!("{}", phase4_summary.format_report());
            harness.shutdown().await;
            if summary.passed != summary.total
                || summary.privacy_leaks > 0
                || summary.prompt_leaks > 0
                || retrieval_summary.hybrid_passed != retrieval_summary.total
                || mcp_summary.passed != mcp_summary.total
                || sticker_summary.passed != sticker_summary.total
                || sticker_summary.privacy_leaks > 0
                || sticker_summary.ghost_stickers > 0
                || sticker_summary.somber_stickers_sent > 0
                || drift_summary.passed != drift_summary.total
                || reminder_summary.passed != reminder_summary.total
                || webui_summary.passed != webui_summary.total
                || jargon_media_summary.passed != jargon_media_summary.total
                || cognitive_bridge_summary.passed != cognitive_bridge_summary.total
                || temporal_memory_summary.passed != temporal_memory_summary.total
                || camel_wakeup_summary.passed != camel_wakeup_summary.total
                || phase3_summary.passed != phase3_summary.total
                || phase4_summary.passed != phase4_summary.total
            {
                std::process::exit(1);
            }
        }
        "mcp" => {
            let sub = env::args().nth(2).unwrap_or_else(|| "list".to_string());
            let mcp_gateway = engine.mcp_gateway();
            match sub.as_str() {
                "list" => {
                    let probe_ping = env::args().any(|a| a == "--ping");
                    let pins = memory.load_mcp_tool_pins()?;
                    if let Some(gw) = mcp_gateway.as_ref() {
                        let statuses = gw.server_statuses(probe_ping).await;
                        println!("Configured MCP servers ({}):", statuses.len());
                        for st in &statuses {
                            let breaker = if st.breaker_open { "open" } else { "closed" };
                            println!(
                                "  - {} [transport={:?}, startup={:?}, health={}, breaker={}] tools: approved={}, pending={}, quarantined={}",
                                st.server_id,
                                st.transport,
                                st.startup,
                                st.health,
                                breaker,
                                st.approved,
                                st.pending,
                                st.quarantined
                            );
                        }
                        if probe_ping {
                            gw.shutdown().await;
                        }
                    } else {
                        println!(
                            "No MCP config loaded (set JUST_MARTIN_MCP_CONFIG or create config/mcp-servers.json)."
                        );
                    }
                    if pins.is_empty() {
                        println!("No pinned MCP tools in SQLite yet. Run `just-martin mcp sync`.");
                    } else {
                        println!("Pinned MCP tools ({}):", pins.len());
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
                        memory.set_mcp_tool_pin_status(
                            &server_id,
                            tool_opt,
                            McpPinStatus::Approved,
                            None,
                            now_ms(),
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
                        memory.set_mcp_tool_pin_status(
                            &server_id,
                            tool_opt,
                            McpPinStatus::Quarantined,
                            Some("operator_revoked"),
                            now_ms(),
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
                    let mut all_scopes = BTreeSet::new();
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
                    let scope = match ActiveScope::try_from(normalized) {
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
                        "Policy overrides: casualMaxChars={}, reinforceEveryNTurns={}, stickerEnabled={}, proactiveEnabled={}, outboundReview={}, gateBias={}, forbiddenTerms={}, multiBubbleMax={}, tz={}",
                        eff_policy.casual_max_chars,
                        eff_policy.reinforce_every_n_turns,
                        cfg.sticker_enabled
                            .map(|b| b.to_string())
                            .unwrap_or_else(|| "default(true)".to_string()),
                        cfg.proactive_enabled
                            .map(|b| b.to_string())
                            .unwrap_or_else(|| "inherit".to_string()),
                        cfg.outbound_review
                            .map(|b| b.to_string())
                            .unwrap_or_else(|| "inherit".to_string()),
                        cfg.gate_bias
                            .map(|b| format!("{b:+.2}"))
                            .unwrap_or_else(|| "0.00".to_string()),
                        cfg.forbidden_terms.len(),
                        engine.persona.effective_multi_bubble_max(&scope),
                        just_martin::skills::cron::format_tz_spec(
                            cfg.timezone.as_deref(),
                            cfg.timezone_offset_hours,
                        ),
                    );
                    let ini = engine.persona.effective_initiative_policy(&scope);
                    println!(
                        "Initiative: socialPosture={}, memoryRecallMode={:?}, workingReaction={}, voiceWorkflows={}, proactive(enabled={}, modes={:?})",
                        ini.social_posture.as_str(),
                        ini.memory_recall_mode,
                        ini.working_reaction.as_deref().unwrap_or("none"),
                        ini.voice_workflows,
                        ini.proactive
                            .enabled
                            .map(|b| b.to_string())
                            .unwrap_or_else(|| "inherit".to_string()),
                        ini.proactive.modes,
                    );
                    let rhythm = engine.persona.effective_rhythm_policy(&scope);
                    println!(
                        "Rhythm: replyDelayMs={:?}, bubblePauseMs={:?}, activeHours={:?}, offHoursDelayMs={:?}",
                        rhythm.reply_delay_ms,
                        rhythm.bubble_pause_ms,
                        rhythm.active_hours,
                        rhythm.off_hours_delay_ms,
                    );
                    let closeness = engine.persona.effective_closeness_policy(&scope);
                    println!(
                        "Continuity: selfMemory={}, closeness(enabled={}, affects={:?})",
                        engine.persona.effective_self_memory_policy(&scope).enabled,
                        closeness.enabled,
                        closeness.affects,
                    );
                    for c in engine.memory.list_self_claims(&scope, None)? {
                        println!("  said about itself: {}", c.claim);
                    }
                    for job in engine.memory.list_pending_followups(&scope)? {
                        if let Some(plan) = job.followup_plan() {
                            println!(
                                "  will ask {} about: {} (after {})",
                                plan.person,
                                plan.summary,
                                just_martin::skills::cron::format_local_datetime(
                                    job.run_at,
                                    &job.tz_spec
                                ),
                            );
                        }
                    }
                    let eff_limits = engine.effective_content_limits(&scope);
                    println!(
                        "Content limits: forward(depth={}, items={}, nodeChars={}, totalChars={}), replySnippet(new={}, stored={}), vision(maxImages={}, decisionImages={}, maxImageBytes={}), loopGuard(enabled={}, streak={}, windowSecs={}, baseBackoffSecs={}, exemptTrusted={}), slowBudget(windowSecs={}, perScope={}, perActor={}), mentionBareAliases={}, timeGapDividerSecs={}, dynamicQuoteReply={}, mediaCaption(enabled={}, ambient={}, maxChars={}), zone3StepCap={}, zone3Format={}, reminder(maxPerScope={}, maxPerActor={}, maxCronScope={}, maxCronActor={}, minCronSecs={}, maxCronFires={}, maxHorizonDays={}, maxStalenessSecs={}), outboundMaxMentions={}, poke(mode={}, cooldownSecs={}), jargonEnabled={}, attachmentMaxBytes={}, videoStoryboard(enabled={}, maxDurationSecs={}, maxBytes={})",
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
                        eff_limits.mention_bare_aliases,
                        eff_limits.time_gap_divider_secs,
                        eff_limits.dynamic_quote_reply,
                        eff_limits.media_caption_enabled,
                        eff_limits.media_caption_ambient,
                        eff_limits.media_caption_max_chars,
                        eff_limits.zone3_step_cap,
                        eff_limits.zone3_format.as_str(),
                        eff_limits.reminder_max_per_scope,
                        eff_limits.reminder_max_per_actor,
                        eff_limits.reminder_max_cron_per_scope,
                        eff_limits.reminder_max_cron_per_actor,
                        eff_limits.reminder_min_cron_interval_secs,
                        eff_limits.reminder_max_cron_fires,
                        eff_limits.reminder_max_horizon_days,
                        eff_limits.reminder_max_staleness_secs,
                        eff_limits.outbound_max_mentions,
                        eff_limits.poke_reply_mode.as_str(),
                        eff_limits.poke_cooldown_secs,
                        eff_limits.jargon_enabled,
                        eff_limits.attachment_max_bytes,
                        eff_limits.video_storyboard_enabled,
                        eff_limits.video_max_duration_secs,
                        eff_limits.video_max_bytes,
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
                "sync" => {
                    let Some(raw_platform) = env::args().nth(3) else {
                        eprintln!(
                            "Usage: just-martin scope sync <qq|onebot|telegram|discord> <group_id|group/<platform>/<id>> [--roster] [--announcements] [--dry-run]"
                        );
                        std::process::exit(2);
                    };
                    let Some(raw_target) = env::args().nth(4) else {
                        eprintln!(
                            "Usage: just-martin scope sync <qq|onebot|telegram|discord> <group_id|group/<platform>/<id>> [--roster] [--announcements] [--dry-run]"
                        );
                        std::process::exit(2);
                    };
                    let flags: Vec<String> = env::args().skip(5).collect();
                    let want_roster_flag = flags.iter().any(|f| f == "--roster");
                    let want_ann_flag = flags.iter().any(|f| f == "--announcements");
                    let dry_run = flags.iter().any(|f| f == "--dry-run");
                    let sync_roster = want_roster_flag || !want_ann_flag;
                    let sync_announcements = want_ann_flag || !want_roster_flag;

                    let canonical_platform = match raw_platform.to_ascii_lowercase().as_str() {
                        "qq" | "onebot" => "qq",
                        "telegram" | "tg" => "telegram",
                        "discord" | "dc" => "discord",
                        other => {
                            eprintln!(
                                "Unsupported platform `{other}` (expected qq|telegram|discord)"
                            );
                            std::process::exit(2);
                        }
                    };
                    let normalized_target = raw_target.trim().replace("__", "/");
                    let scope = if normalized_target.contains('/') {
                        match ActiveScope::try_from(normalized_target) {
                            Ok(s) if s.is_group() && s.platform() == canonical_platform => s,
                            Ok(s) => {
                                eprintln!(
                                    "Scope `{s}` must be a group scope on platform `{canonical_platform}`"
                                );
                                std::process::exit(2);
                            }
                            Err(e) => {
                                eprintln!("Invalid scope `{raw_target}`: {e}");
                                std::process::exit(2);
                            }
                        }
                    } else {
                        match ActiveScope::group(canonical_platform, &normalized_target) {
                            Ok(s) => s,
                            Err(e) => {
                                eprintln!("Invalid group id `{raw_target}`: {e}");
                                std::process::exit(2);
                            }
                        }
                    };
                    let channel_id = scope.id().to_string();
                    let stickers_root = build_sticker_config_from_env().stickers_root;
                    let adapter: Arc<dyn AdapterSeam> = match canonical_platform {
                        "qq" => build_onebot_adapter_from_env(engine, None, stickers_root),
                        "telegram" => {
                            build_telegram_adapter_from_env(engine, None, stickers_root).await?
                        }
                        "discord" => build_discord_adapter_from_env(engine, stickers_root)?,
                        _ => unreachable!(),
                    };

                    println!(
                        "Syncing {} (dry_run={}, roster={}, announcements={})...",
                        scope.to_key(),
                        dry_run,
                        sync_roster,
                        sync_announcements
                    );
                    let mut sync_failed = false;
                    if sync_roster {
                        match adapter.fetch_group_roster(&channel_id).await {
                            Ok(members) => {
                                if dry_run {
                                    println!(
                                        "  [dry-run] fetched {} roster member(s) (showing up to 15):",
                                        members.len()
                                    );
                                    for m in members.iter().take(15) {
                                        println!(
                                            "    - @{} nick={} card={:?}",
                                            m.actor_id, m.nickname, m.card
                                        );
                                    }
                                } else {
                                    let inserted =
                                        memory.sync_cold_start_roster_aliases(&scope, &members)?;
                                    println!(
                                        "  [roster] fetched {} member(s), inserted {} new cold-start alias row(s) (existing active aliases & people.md untouched)",
                                        members.len(),
                                        inserted
                                    );
                                }
                            }
                            Err(e) => {
                                sync_failed = true;
                                eprintln!("  [roster] failed: {e}");
                                if canonical_platform == "qq" && e.to_string().contains("WebSocket")
                                {
                                    eprintln!(
                                        "  Hint: set ONEBOT_HTTP_URL for one-shot CLI `scope sync` calls."
                                    );
                                }
                            }
                        }
                    }
                    if sync_announcements {
                        match adapter.fetch_group_announcements(&channel_id).await {
                            Ok(announcements) => {
                                if dry_run {
                                    println!(
                                        "  [dry-run] fetched {} announcement(s):",
                                        announcements.len()
                                    );
                                    for a in announcements.iter().take(12) {
                                        let blocked =
                                            just_martin::persona::is_persona_override_directive(
                                                &a.text,
                                            );
                                        let preview: String = a.text.chars().take(80).collect();
                                        println!(
                                            "    - [{}]{} {preview}",
                                            a.id,
                                            if blocked { " [FILTERED_INJECTION]" } else { "" }
                                        );
                                    }
                                } else {
                                    let (path, written) = memory
                                        .write_group_announcements_knowledge(
                                            &scope,
                                            &announcements,
                                        )?;
                                    println!(
                                        "  [announcements] fetched {}, wrote {} sanitized announcement(s) to {} (always: false)",
                                        announcements.len(),
                                        written,
                                        path.display()
                                    );
                                }
                            }
                            Err(e) => {
                                sync_failed = true;
                                eprintln!("  [announcements] failed: {e}");
                            }
                        }
                    }
                    if sync_failed {
                        harness.shutdown().await;
                        std::process::exit(1);
                    }
                }
                other => {
                    eprintln!(
                        "Usage: just-martin scope <list|inspect <scope>|sync <platform> <group_id> [--roster] [--announcements] [--dry-run]> (unknown: {other})"
                    );
                    std::process::exit(2);
                }
            }
        }
        "self-status" => {
            let sub = env::args().nth(2).unwrap_or_else(|| "show".to_string());
            match sub.as_str() {
                "show" => {
                    let (body, sha) = memory
                        .read_disk_wiki_with_sha(&MemoryScope::SelfPublic, WikiFilename::Index)?;
                    println!(
                        "self/INDEX.md (sha256={}):\n{}",
                        sha.as_deref()
                            .map(|s| &s[..s.len().min(12)])
                            .unwrap_or("absent"),
                        if body.trim().is_empty() {
                            "(empty)"
                        } else {
                            body.trim()
                        }
                    );
                }
                "append" | "set" => {
                    let text: String = env::args().skip(3).collect::<Vec<_>>().join(" ");
                    if text.trim().is_empty() {
                        eprintln!(
                            "Usage: just-martin self-status <show|append <line>|set <markdown>>"
                        );
                        std::process::exit(2);
                    }
                    let update_mode = if sub == "set" { "replace" } else { "append" };
                    match apply_owner_self_status_update(memory, update_mode, &text) {
                        Ok(updated) => {
                            println!(
                                "Updated self/INDEX.md ({} chars):\n{updated}",
                                updated.chars().count()
                            );
                        }
                        Err(e) => {
                            eprintln!("Failed to update self/INDEX.md: {e}");
                            std::process::exit(1);
                        }
                    }
                }
                other => {
                    eprintln!(
                        "Usage: just-martin self-status <show|append <line>|set <markdown>> (unknown: {other})"
                    );
                    std::process::exit(2);
                }
            }
        }
        "gate-report" => {
            print!("{}", GateReport::from_rows(&memory.list_gate_decisions()?));
        }
        "gate-fit" => {
            let mut min_labels = 30usize;
            let mut posture: Option<String> = None;
            let args: Vec<String> = env::args().skip(2).collect();
            let mut i = 0;
            while i < args.len() {
                if args[i] == "--min-labels"
                    && let Some(val) = args.get(i + 1)
                    && let Ok(parsed) = val.parse::<usize>()
                {
                    min_labels = parsed.max(1);
                    i += 2;
                    continue;
                } else if let Some(rest) = args[i].strip_prefix("--min-labels=")
                    && let Ok(parsed) = rest.parse::<usize>()
                {
                    min_labels = parsed.max(1);
                } else if args[i] == "--posture" {
                    posture = args.get(i + 1).cloned();
                    i += 1;
                }
                i += 1;
            }
            if let Some(p) = posture.as_deref()
                && !matches!(p, "quiet" | "balanced" | "lively")
            {
                eprintln!("--posture must be quiet, balanced or lively");
                std::process::exit(2);
            }
            let mut rows = memory.list_gate_decisions()?;
            if let Some(p) = posture.as_deref() {
                rows.retain(|r| r.posture == p);
            }
            print!("{}", GateCalibrationFit::from_rows(&rows, min_labels));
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
            let now = now_ms();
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
        "jargon" => {
            let sub = env::args().nth(2).unwrap_or_else(|| "list".to_string());
            match sub.as_str() {
                "list" => {
                    let scope_arg = env::args().nth(3).map(|s| s.trim().replace("__", "/"));
                    let rows = memory.list_scope_jargon(scope_arg.as_deref(), None, 100)?;
                    if rows.is_empty() {
                        println!("No group jargon entries recorded yet.");
                    } else {
                        println!("Group jargon entries ({}):", rows.len());
                        for r in rows {
                            let reverify = if r.needs_reverify { " [reverify]" } else { "" };
                            let meaning_disp = if r.meaning.is_empty() {
                                "(no meaning)"
                            } else {
                                r.meaning.as_str()
                            };
                            println!(
                                "  #{} [{}]{reverify} {} | {} (obs={}, speakers={}) -> {}",
                                r.jargon_id,
                                r.status,
                                r.scope,
                                r.term,
                                r.obs_count,
                                r.distinct_speakers,
                                meaning_disp
                            );
                        }
                    }
                }
                "pin" | "reject" => {
                    let Some(id) = env::args().nth(3).and_then(|v| v.parse::<i64>().ok()) else {
                        eprintln!("Usage: just-martin jargon {sub} <jargon_id>");
                        std::process::exit(2);
                    };
                    let status = if sub == "pin" {
                        JargonStatus::Pinned
                    } else {
                        JargonStatus::Rejected
                    };
                    if memory.update_scope_jargon_admin(id, Some(status), None, now_ms())? {
                        println!("Updated jargon #{id} -> {}.", status.as_str());
                    } else {
                        eprintln!("Jargon #{id} not found.");
                        std::process::exit(1);
                    }
                }
                "edit" => {
                    let Some(id) = env::args().nth(3).and_then(|v| v.parse::<i64>().ok()) else {
                        eprintln!("Usage: just-martin jargon edit <jargon_id> <meaning>");
                        std::process::exit(2);
                    };
                    let meaning: String = env::args().skip(4).collect::<Vec<_>>().join(" ");
                    if meaning.trim().is_empty() {
                        eprintln!("Usage: just-martin jargon edit <jargon_id> <meaning>");
                        std::process::exit(2);
                    }
                    if memory.update_scope_jargon_admin(
                        id,
                        Some(JargonStatus::Pinned),
                        Some(meaning.trim()),
                        now_ms(),
                    )? {
                        println!("Pinned & updated jargon #{id} meaning.");
                    } else {
                        eprintln!("Jargon #{id} not found.");
                        std::process::exit(1);
                    }
                }
                other => {
                    eprintln!(
                        "Usage: just-martin jargon <list [scope]|pin <id>|edit <id> <meaning>|reject <id>> (unknown: {other})"
                    );
                    std::process::exit(2);
                }
            }
        }
        "dream" => {
            let runner = harness
                .dreaming_runner()
                .with_persona(Some(Arc::clone(&engine.persona)));
            let outcome = runner.run_once(None, CancellationToken::new()).await?;
            let embedded_count = if let Some(emb) = harness.models().embedding.as_ref() {
                EmbeddingIndexer::sync_pending_once(memory, emb, CancellationToken::new())
                    .await
                    .unwrap_or_else(|e| {
                        tracing::warn!(error = %e, "post-dream wiki embedding sync failed");
                        0
                    })
            } else {
                0
            };
            println!(
                "Dreaming run {} complete: scopes_updated={}, partial_fallbacks={}, cas_conflicts={}, archived_members={}, forgotten_entries={}, jargon_accepted={}, jargon_promoted={}, rejected={}, wiki_embedded={}",
                outcome.run_id,
                outcome.scopes_updated.len(),
                outcome.partial_fallbacks,
                outcome.cas_conflicts.len(),
                outcome.archived_members,
                outcome.forgotten_entries,
                outcome.jargon_accepted,
                outcome.jargon_promoted,
                outcome.scope_errors.len(),
                embedded_count
            );
            for err in &outcome.scope_errors {
                println!("  rejected: {err}");
            }
        }
        "sim" => {
            run_local_sim(engine).await?;
        }
        "dashboard" => {
            println!("Dashboard running (with unified WakeupBus poller). Press Ctrl-C to stop.");
            let dash_cancel = CancellationToken::new();
            let wakeup_handle =
                tokio::spawn(just_martin::runtime::wakeup::run_standalone_wakeup_loop(
                    Arc::clone(engine),
                    runtime_cfg.live_allow_scopes.clone(),
                    std::time::Duration::from_secs(2),
                    dash_cancel.clone(),
                ));
            let _ = tokio::signal::ctrl_c().await;
            dash_cancel.cancel();
            let _ = wakeup_handle.await;
        }
        "serve" => {
            if runtime_cfg.shadow {
                tracing::warn!(
                    "SHADOW MODE: gate decisions are logged, nothing will be sent to the chat"
                );
            }
            if let Some(ref allow) = runtime_cfg.live_allow_scopes {
                tracing::info!(
                    allow_scopes = ?allow,
                    "scope allowlist active: all other scopes will run in shadow mode"
                );
            }
            let stickers_root = build_sticker_config_from_env().stickers_root;
            let asr = harness.models().asr.clone();

            if let Some(ref adapters_cfg) = loaded_adapters_cfg {
                let live_adapters = just_martin::bootstrap::build_configured_adapters(
                    adapters_cfg,
                    engine,
                    asr,
                    stickers_root,
                )
                .await
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
                if live_adapters.is_empty() && !enable_webui {
                    eprintln!(
                        "No adapters enabled for `serve --all` (configure config/adapters.json or set TELEGRAM_BOT_TOKEN / ONEBOT_WS_URL / DISCORD_BOT_TOKEN / --webui)."
                    );
                    std::process::exit(2);
                }
                tracing::info!(
                    platforms = ?live_adapters.iter().map(|a| a.platform()).collect::<Vec<_>>(),
                    webui = enable_webui,
                    "starting unified single-process multi-adapter gateway (`serve --all`)"
                );
                harness.serve_all(live_adapters).await?;
            } else {
                let platform = {
                    let mut picked: Option<String> = None;
                    let mut i = 2usize;
                    while i < args.len() {
                        let a = &args[i];
                        if a == "--webui-bind" || a == "--bind" || a == "--adapters-config" {
                            i += 2;
                            continue;
                        }
                        if a.starts_with('-') {
                            i += 1;
                            continue;
                        }
                        picked = Some(a.clone());
                        break;
                    }
                    picked.unwrap_or_else(|| "telegram".to_string())
                };

                match platform.as_str() {
                    "telegram" => {
                        let adapter =
                            build_telegram_adapter_from_env(engine, asr, stickers_root).await?;
                        harness.serve(adapter).await?;
                    }
                    "onebot" | "qq" => {
                        let adapter = build_onebot_adapter_from_env(engine, asr, stickers_root);
                        harness.serve(adapter).await?;
                    }
                    "discord" => {
                        let adapter = build_discord_adapter_from_env(engine, stickers_root)?;
                        harness.serve(adapter).await?;
                    }
                    other => {
                        eprintln!(
                            "Usage: just-martin serve [--all | telegram | onebot | discord] (unknown platform: {other})"
                        );
                        std::process::exit(2);
                    }
                }
            }
        }
        other => {
            eprintln!(
                "Usage: just-martin [sim|eval|dream|dashboard [--bind <addr>]|self-status <show|append|set>|scope <list|inspect <scope>|sync <platform> <group_id>>|jargon <list [scope]|pin <id>|edit <id> <meaning>|reject <id>>|mcp <list|sync|approve|revoke>|serve <telegram|onebot|discord> [--shadow] [--webui] [--webui-bind <addr>]|gate-report|gate-fit [--min-labels N]|gate-export <file>|gate-import <file>] (unknown command: {other})"
            );
            std::process::exit(2);
        }
    }

    harness.shutdown().await;
    Ok(())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}
