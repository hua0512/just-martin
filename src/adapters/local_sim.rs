use crate::cognition::SocialEngine;
use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, EventFrame, InboundEvent, InboundEventKind, OutboundAction, TrustTier,
};
use crate::emotion::state_machine::decay_room_tempo_with_turns;
use crate::memory::dreaming::DreamingRunner;
use async_trait::async_trait;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

/// Local CLI `AdapterSeam` implementation for interactive simulation and testing.
pub struct LocalSimAdapter;

#[async_trait]
impl AdapterSeam for LocalSimAdapter {
    fn platform(&self) -> &str {
        "local-sim"
    }

    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        match action {
            OutboundAction::Text { text, mentions, .. } => {
                if mentions.is_empty() {
                    println!("  Martin: {text}");
                } else {
                    let tags = mentions
                        .iter()
                        .map(|m| {
                            format!(
                                "@{}",
                                m.display_name.as_deref().unwrap_or(m.actor_id.as_str())
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    println!("  Martin: {tags} {text}");
                }
            }
            OutboundAction::Reaction { emoji, .. } => println!("  Martin reacted: {emoji}"),
            OutboundAction::Sticker { phash, .. } => println!("  Martin sent sticker: {phash}"),
            OutboundAction::Poke {
                target_actor_id, ..
            } => println!("  Martin poked: {target_actor_id}"),
            OutboundAction::Image {
                file_path, caption, ..
            } => println!(
                "  Martin sent image: {file_path}{}",
                caption
                    .as_deref()
                    .map(|c| format!(" ({c})"))
                    .unwrap_or_default()
            ),
            OutboundAction::File {
                file_name,
                file_path,
                ..
            } => println!("  Martin sent file: {file_name} ({file_path})"),
            OutboundAction::Voice {
                file_path,
                duration_secs,
                ..
            } => println!(
                "  Martin sent voice: {file_path}{}",
                duration_secs
                    .map(|d| format!(" ({d}s)"))
                    .unwrap_or_default()
            ),
        }
        Ok(Some(format!(
            "sim-out-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        )))
    }

    fn parse_inbound(&self, raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
        serde_json::from_value(raw).map_err(|e| SeamError::Adapter(e.to_string()))
    }
}

/// Interactive CLI multi-user group chat & private DM simulator for V0/V1 verification.
pub async fn run_local_sim(
    engine: &SocialEngine,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let adapter = LocalSimAdapter;
    if let Some(st_eng) = engine.sticker_engine() {
        let _ = tokio::task::spawn_blocking(move || st_eng.sync_curated_packs()).await;
    }
    let mut current_scope = ActiveScope::group("local-sim", "dev-group")?;
    let mut current_actor = ("alice".to_string(), "老王".to_string(), TrustTier::Member);

    println!("=== Just-Martin V1 Local Social Simulator ===");
    println!("Commands:");
    println!("  /group <id>                Switch to group chat");
    println!("  /dm <user_id>              Switch to private DM");
    println!(
        "  /as <id> <name> <tier>     Switch speaker (tier: owner|trusted|member|unknown|bot)"
    );
    println!("  /edit <event_id> <text>    Simulate in-place message edit");
    println!("  /recall <event_id>         Simulate message recall tombstone");
    println!("  /remind <secs> <text>      Schedule a timed reminder in worker_tasks");
    println!("  /dream                     Run one-shot offline Dreaming consolidation");
    println!("  /search <query>            Test Chinese jieba-rs FTS5 + wiki recall");
    println!(
        "  /state                     Inspect live (decayed) RoomTempo & injected Wiki context"
    );
    println!("  /quit                      Exit");
    println!("Tip: Prefix message with `@martin` to mention the bot.\n");

    let stdin = io::stdin();
    loop {
        // Poll and print any due scheduled reminders for `local-sim` before prompting
        if let Ok(due_reminders) = engine
            .memory
            .claim_due_reminders_for_platform(now_ms(), Some("local-sim"))
        {
            for rem in due_reminders {
                let raw_text = engine.persona_snapshot().format_reminder(&rem.goal);
                let audit = engine.persona.sanitize_and_audit_outbound(
                    &raw_text,
                    &rem.scope,
                    crate::core::types::RoomTempoTag::Neutral,
                    &engine.forbidden_canaries,
                    false,
                );
                let ts = now_ms();
                if let Some(safe_text) = audit.text {
                    println!("  [REMINDER -> {}] {safe_text}", rem.scope);
                    let next_run = if rem.schedule_kind == "cron"
                        && rem.fire_count.saturating_add(1) < rem.max_fires
                    {
                        rem.cron_expr
                            .as_deref()
                            .and_then(|expr| {
                                crate::skills::cron::next_cron_after(
                                    expr,
                                    &rem.tz_spec,
                                    rem.run_at.max(ts),
                                )
                                .ok()
                            })
                            .filter(|&next_ms| rem.expires_at.is_none_or(|exp| next_ms <= exp))
                    } else {
                        None
                    };
                    if let Ok(true) = engine.memory.advance_or_finish_reminder_cas(
                        &rem.task_id,
                        next_run,
                        true,
                        true,
                        Some(&safe_text),
                        ts,
                    ) {
                        let _ = engine.memory.append_reminder_reply(
                            &rem.scope,
                            &rem.channel_id,
                            rem.effective_tier,
                            None,
                            &safe_text,
                            ts,
                        );
                    }
                } else {
                    let _ = engine.memory.advance_or_finish_reminder_cas(
                        &rem.task_id,
                        None,
                        false,
                        false,
                        Some("[BLOCKED_BY_AUDIT]"),
                        ts,
                    );
                }
            }
        }

        print!(
            "[{} | {}({})] > ",
            current_scope,
            current_actor.1,
            current_actor.2.as_str()
        );
        io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/quit" {
            break;
        }
        if let Some(id) = line.strip_prefix("/group ") {
            current_scope = ActiveScope::group("local-sim", id.trim())?;
            println!("-> Switched to {current_scope}");
            continue;
        }
        if let Some(id) = line.strip_prefix("/dm ") {
            current_scope = ActiveScope::private("local-sim", id.trim())?;
            println!("-> Switched to {current_scope}");
            continue;
        }
        if let Some(rest) = line.strip_prefix("/as ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 3 {
                let tier = match parts[2].to_ascii_lowercase().as_str() {
                    "owner" => TrustTier::Owner,
                    "trusted" => TrustTier::Trusted,
                    "unknown" => TrustTier::Unknown,
                    "bot" => TrustTier::Bot,
                    _ => TrustTier::Member,
                };
                current_actor = (parts[0].to_string(), parts[1].to_string(), tier);
                println!(
                    "-> Now speaking as {} ({:?})",
                    current_actor.1, current_actor.2
                );
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("/edit ") {
            if let Some((target_id, new_text)) = rest.trim().split_once(' ') {
                let updated = engine.memory.apply_message_edit(
                    &current_scope,
                    target_id.trim(),
                    &current_actor.0,
                    new_text.trim(),
                )?;
                println!("-> Edit `{}` applied={updated}", target_id.trim());
            }
            continue;
        }
        if let Some(target_id) = line.strip_prefix("/recall ") {
            let ts = now_ms();
            let eff_tier = engine.firewall.resolve_effective_tier(
                "local-sim",
                &current_actor.0,
                current_actor.2,
                &current_scope,
            );
            match engine.memory.tombstone_recall(
                &current_scope,
                target_id.trim(),
                &current_actor.0,
                eff_tier,
                ts,
            ) {
                Ok(seq) => println!(
                    "-> Recalled `{}` (seq={:?}), FTS & Wiki + historical blobs scrubbed.",
                    target_id.trim(),
                    seq
                ),
                Err(e) => println!("-> Recall rejected: {e}"),
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("/remind ") {
            if let Some((secs_str, msg)) = rest.trim().split_once(' ')
                && let Ok(secs) = secs_str.trim().parse::<i64>()
            {
                let now = now_ms();
                let tid = format!("rem-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
                engine.memory.insert_worker_task(
                    &tid,
                    &current_scope,
                    &current_scope.to_key(),
                    "sim-cli",
                    &current_actor.0,
                    current_actor.2,
                    msg.trim(),
                    "[\"schedule_reminder\"]",
                    "SCHEDULED",
                    Some(now + secs.max(1) * 1_000),
                    now,
                )?;
                println!("-> Scheduled reminder `{tid}` in {secs}s: {}", msg.trim());
            }
            continue;
        }
        if line == "/dream" {
            let runner = DreamingRunner::new(Arc::clone(&engine.memory), Arc::clone(&engine.llm))
                .with_persona(Some(engine.persona_snapshot()))
                .with_proactive_default(crate::bootstrap::proactive_enabled_from_env());
            let out = runner.run_once(None, CancellationToken::new()).await?;
            println!(
                "-> Dreaming {} complete: scopes_updated={}, cas_conflicts={}, archived={}",
                out.run_id,
                out.scopes_updated.len(),
                out.cas_conflicts.len(),
                out.archived_members
            );
            continue;
        }
        if let Some(q) = line.strip_prefix("/search ") {
            let res = engine.memory.recall(&current_scope, q.trim(), None, 5)?;
            println!(
                "-> Wiki hits: {}, Transcript hits: {}",
                res.wiki_chunks.len(),
                res.transcript_excerpts.len()
            );
            for w in res.wiki_chunks {
                println!("   [wiki:{}#{}] {}", w.filename, w.heading, w.excerpt);
            }
            for t in res.transcript_excerpts {
                println!(
                    "   [ev:{} id={}] {}: {}",
                    t.seq, t.event_id, t.actor_name, t.text
                );
            }
            continue;
        }
        if line == "/state" {
            let now = now_ms();
            let raw_tempo = engine.memory.load_room_tempo(&current_scope, now)?;
            let latest_seq = engine.memory.latest_scope_seq(&current_scope)?;
            let elapsed_turns = engine.memory.count_scope_messages_between(
                &current_scope,
                raw_tempo.updated_seq,
                latest_seq,
            )?;
            let tempo = decay_room_tempo_with_turns(
                &raw_tempo,
                current_scope.is_group(),
                now,
                elapsed_turns,
            );
            let injected = engine.memory.get_injected_context(
                &current_scope,
                None,
                &[current_actor.0.clone()],
            )?;
            println!(
                "-> RoomTempo (decayed): {}({})",
                tempo.tag.as_str(),
                tempo.level.value()
            );
            println!(
                "-> Intraday Highlights: {}",
                injected.intraday_highlights.len()
            );
            for h in injected.intraday_highlights {
                println!("   * [ev:{}] {}: {}", h.seq, h.actor_name, h.text);
            }
            continue;
        }

        let ts = now_ms();
        let ev_id = format!("sim-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let mentions_bot = line.contains("@martin") || line.contains("@马丁");
        let ev = InboundEvent {
            event_id: ev_id.clone(),
            seq: None,
            ts,
            platform: "local-sim".to_string(),
            scope: current_scope.clone(),
            channel_id: current_scope.to_key(),
            actor_id: current_actor.0.clone(),
            actor_name: current_actor.1.clone(),
            trust_tier: current_actor.2,
            kind: InboundEventKind::Message,
            text: Some(line.to_string()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        let frame = EventFrame {
            frame_id: format!("frame-{ev_id}"),
            scope: current_scope.clone(),
            platform: "local-sim".to_string(),
            channel_id: current_scope.to_key(),
            events: vec![ev],
            started_at: ts,
            closed_at: ts,
        };

        let outcome = engine
            .handle_frame(&frame, None, true, CancellationToken::new())
            .await?;
        let cache_str = outcome
            .token_usage
            .as_ref()
            .map(|u| {
                format!(
                    " | tok={}/{} (cached={})",
                    u.input_tokens, u.output_tokens, u.cached_tokens
                )
            })
            .unwrap_or_default();
        println!(
            "  [event_id={ev_id} | gate={:?} | provider={} ({}ms) | salience={}{cache_str}]",
            outcome.gate_action,
            outcome.decision_provider,
            outcome.decision_latency_ms,
            outcome.salience
        );
        if let Some(out) = outcome.outbound {
            let _ = adapter.send(out).await;
        }
        for extra in outcome.extra_outbounds {
            let _ = adapter.send(extra).await;
        }
        if let Some(followup) = outcome.followup_outbound {
            let _ = adapter.send(followup).await;
        }
    }
    Ok(())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}
