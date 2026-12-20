//! Controlled low-frequency proactive idle check-in evaluation and delivery commit.

use super::*;

impl SocialEngine {
    /// Evaluates a controlled low-frequency proactive check-in for an idle scope (RFC-0001 §4/§9).
    /// - System 0 hard gates: quiet hours (in scope timezone), `RoomTempo != Somber`, recent bot
    ///   activity cooldown, and `consecutive_unanswered == 0` (hard stop until a human speaks again!).
    /// - Stage 1 gate (`should_initiate` Predicate): fail-closed on degraded / System 0 rules so
    ///   zero System 2 tokens are ever spent without an explicit high-confidence live Stage 1 pass.
    /// - 100% Prompt-Cache preserving: reuses the exact same Zone 1 (`render_zone1`), Zone 2
    ///   (`render_zone2_block`), and Zone 3 (`load_zone3_transcript_turns`) as normal turns, placing
    ///   `<proactive_trigger .../>` strictly in Zone 4!
    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_proactive_turn(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        last_event_ts: i64,
        now_ts: i64,
        quiet_start_hour: u8,
        quiet_end_hour: u8,
        cancel: CancellationToken,
    ) -> Result<Option<OutboundAction>, BoxError> {
        if self
            .telemetry
            .as_ref()
            .is_some_and(|t| t.should_shed_purpose(&scope.to_key(), "proactive"))
        {
            tracing::warn!(
                scope = %scope,
                "daily budget exceeded under shed_background_and_slow; skipping proactive check-in"
            );
            return Ok(None);
        }

        let persona = self.persona_snapshot();
        let scope_cfg = persona.load_scope_config(scope);
        let tz_offset = scope_cfg
            .timezone_offset_hours
            .or_else(env_tz_offset_hours)
            .unwrap_or(0);
        if is_in_quiet_hours_with_scope_tz(
            now_ts,
            scope_cfg.timezone.as_deref(),
            tz_offset,
            quiet_start_hour,
            quiet_end_hour,
        ) {
            return Ok(None);
        }

        // Fail closed before any DB/LLM work if no live Stage 1 decision provider is configured.
        if !self
            .decision_router
            .provider_ids()
            .iter()
            .any(|id| *id != "decision-system0-rules")
        {
            return Ok(None);
        }

        let mem = Arc::clone(&self.memory);
        let scope_c = scope.clone();
        let packs = scope_cfg.knowledge_packs.clone();
        let tz_offset = scope_cfg.timezone_offset_hours.or_else(env_tz_offset_hours);
        let pro_limits = self.effective_content_limits(scope);
        let time_gap_secs = pro_limits.time_gap_divider_secs;
        let zone3_cap = pro_limits.zone3_step_cap;
        type ProactiveContextBundle = (
            TempoState,
            InjectedMemoryContext,
            Vec<ChatTurn>,
            Vec<String>,
            usize,
            usize,
        );
        let grounding_since_ts = last_event_ts.saturating_sub(24 * 3_600_000);
        let loaded = tokio::task::spawn_blocking(
            move || -> Result<Option<ProactiveContextBundle>, MemoryError> {
                let (_, unanswered) = mem.load_proactive_state(&scope_c.to_key())?;
                if unanswered > 0 {
                    return Ok(None);
                }
                let raw_tempo = mem.load_room_tempo(&scope_c, now_ts)?;
                let latest_seq = mem.latest_scope_seq_at(&scope_c, None)?;
                let turns_since =
                    mem.count_scope_messages_between(&scope_c, raw_tempo.updated_seq, latest_seq)?;
                let decayed =
                    decay_room_tempo_with_turns(&raw_tempo, scope_c.is_group(), now_ts, turns_since);
                let recent_bot = mem.count_recent_bot_replies(&scope_c, now_ts - 30 * 60_000)?;
                if decayed.tag == RoomTempoTag::Somber || recent_bot > 0 {
                    return Ok(None);
                }
                let injected = mem.get_injected_context_with_options(
                    &scope_c,
                    None,
                    &[],
                    &[],
                    &packs,
                )?;
                let zone3_fmt = pro_limits.zone3_format;
                let transcript = mem.load_zone3_transcript_turns_with_format(
                    &scope_c,
                    zone3_cap,
                    None,
                    tz_offset,
                    time_gap_secs,
                    zone3_fmt,
                )?;
                if transcript.is_empty() {
                    return Ok(None);
                }
                // Zero-Cost Proactive Grounding (RFC-0005 §6.2):
                // Directly query persisted high-salience (`>= 0.7`) recent events + active `memory_facts`
                // from SQLite at $0 extra LLM cost on `Ignore` turns (replaces ephemeral RAM thoughts!).
                let mut grounding_lines: Vec<String> = Vec::new();
                let mut high_salience_count = 0usize;
                let mut active_fact_count = 0usize;
                if let Ok(sal_events) = mem.load_high_salience_recent_events(
                    &scope_c,
                    0.7,
                    grounding_since_ts,
                    4,
                ) {
                    for (seq, actor, text, sal) in sal_events {
                        high_salience_count += 1;
                        grounding_lines.push(format!(
                            "[ev:{seq} salience={sal:.1}] {actor}: {text}"
                        ));
                    }
                }
                if let Ok(active_facts) =
                    mem.list_memory_facts(Some(&scope_c.to_key()), Some("ACTIVE"), 6)
                {
                    for f in active_facts {
                        active_fact_count += 1;
                        grounding_lines.push(format!(
                            "[fact] {} {} = {}",
                            f.subject_entity, f.predicate, f.object_value
                        ));
                    }
                }
                Ok(Some((
                    decayed,
                    injected,
                    transcript,
                    grounding_lines,
                    high_salience_count,
                    active_fact_count,
                )))
            },
        )
        .await??;

        let Some((
            decayed_tempo,
            injected,
            transcript_turns,
            grounding_lines,
            high_salience_count,
            active_fact_count,
        )) = loaded
        else {
            return Ok(None);
        };

        let idle_hours = now_ts.saturating_sub(last_event_ts).max(0) / 3_600_000;
        let mut trusted_meta = HashMap::new();
        trusted_meta.insert("mode".to_string(), serde_json::json!("proactive_checkin"));
        trusted_meta.insert(
            "scope_type".to_string(),
            serde_json::json!(if scope.is_group() { "group" } else { "private" }),
        );
        trusted_meta.insert("idle_hours".to_string(), serde_json::json!(idle_hours));
        trusted_meta.insert(
            "room_tempo".to_string(),
            serde_json::json!(decayed_tempo.tag.as_str()),
        );
        // System 0 Quarantine (RFC-0005 §6.2): keep ONLY scalar counts inside `trusted_meta`;
        // all user-authored high-salience text / fact snippets stay strictly in `untrusted_events`!
        trusted_meta.insert(
            "proactive_grounding_count".to_string(),
            serde_json::json!(grounding_lines.len()),
        );
        trusted_meta.insert(
            "high_salience_event_count".to_string(),
            serde_json::json!(high_salience_count),
        );
        trusted_meta.insert(
            "active_fact_count".to_string(),
            serde_json::json!(active_fact_count),
        );
        let mut tail_preview: Vec<UntrustedEventSummary> = transcript_turns
            .iter()
            .rev()
            .take(3)
            .rev()
            .enumerate()
            .map(|(i, turn)| UntrustedEventSummary {
                event_id: format!("ctx-{i}"),
                actor_id: turn.role.clone(),
                trust_tier: if turn.role == "assistant" {
                    TrustTier::Bot
                } else {
                    TrustTier::Member
                },
                mentions_bot: false,
                reply_to_bot: false,
                text: Some(truncate_chars(&turn.content, 240).into_owned()),
                has_media: false,
                attachment_tags: Vec::new(),
                is_forwarded: false,
                is_automatic_forward: false,
                reply_summary: None,
            })
            .collect();
        for (i, line) in grounding_lines.iter().take(6).enumerate() {
            tail_preview.push(UntrustedEventSummary {
                event_id: format!("grounding-{i}"),
                actor_id: "proactive_grounding".to_string(),
                trust_tier: TrustTier::Member,
                mentions_bot: false,
                reply_to_bot: false,
                text: Some(truncate_chars(line, 240).into_owned()),
                has_media: false,
                attachment_tags: Vec::new(),
                is_forwarded: false,
                is_automatic_forward: false,
                reply_summary: None,
            });
        }

        let dec_out = self
            .decision_router
            .evaluate(DecisionEvalInput {
                context: DecisionContext {
                    scope: scope.clone(),
                    trusted_meta,
                    untrusted_events: tail_preview,
                    media: Vec::new(),
                    candidate_draft: None,
                },
                questions: vec![DecisionQuestion::Predicate {
                    name: "should_initiate".to_string(),
                    condition: "This chat has been idle for several hours after an open thread. Would a brief, natural, non-intrusive check-in from Martin feel welcome right now?".to_string(),
                    calibration_key: Some("proactive.should_initiate".to_string()),
                }],
                logit_biases: HashMap::new(),
                deadline: Some(Duration::from_millis(350)),
                cancel: cancel.clone(),
            })
            .await?;

        let should_initiate = dec_out.provider_used != "decision-system0-rules"
            && dec_out.degraded_reason.is_none()
            && matches!(
                dec_out.answers.get("should_initiate"),
                Some(DecisionAnswer::Predicate {
                    status: AnswerStatus::Ok,
                    calibrated_probability,
                    ..
                }) if *calibrated_probability >= 0.65
            );
        if !should_initiate || cancel.is_cancelled() {
            return Ok(None);
        }

        // Exact Zone 1 + Zone 2 + Zone 3 prefix reuse (zero KV-Cache invalidation!);
        // volatile proactive trigger stays strictly inside Zone 4!
        let zone1_prefix = persona.render_zone1(scope).to_string();
        let low_freq_memory_block = render_zone2_block(&injected, &scope_cfg);
        let mut tail_parts = self.build_zone4_tail(
            scope,
            now_ts,
            &decayed_tempo,
            &[],
            &injected,
            &RecallResult::default(),
            None,
            &[],
            &[],
            &[],
            &[],
            None,
            false,
            false,
        );
        if !grounding_lines.is_empty() {
            let safe_lines: Vec<String> = grounding_lines
                .iter()
                .map(|l| format!("- {}", escape_xml_text(l)))
                .collect();
            tail_parts.push(format!(
                "<proactive_grounding>\n{}\n</proactive_grounding>",
                safe_lines.join("\n")
            ));
        }
        tail_parts.push(format!(
            "<proactive_trigger reason=\"idle_checkin\" idle_hours=\"{idle_hours}\">Chat has been quiet for ~{idle_hours}h. If natural, send one very brief, unobtrusive follow-up tied to recent context (never robotic or customer-service tone); otherwise leave empty.</proactive_trigger>"
        ));
        let prompt = FourZonePrompt {
            static_prefix: zone1_prefix,
            low_freq_memory_block,
            transcript_turns,
            transient_tail: tail_parts.join("\n\n"),
        };

        let proactive_attr = crate::telemetry::CallAttribution::new(
            format!("proactive-{now_ts}"),
            scope.to_key(),
            "proactive",
        );
        let (out, _tier, _brief) = crate::telemetry::with_call_attribution(
            proactive_attr,
            self.generate_voice_reply(scope, prompt, Vec::new(), &cancel),
        )
        .await?;
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let prepared = self
            .prepare_outbound(
                scope,
                channel_id,
                "",
                &[],
                "proactive",
                TrustTier::Trusted,
                now_ts,
                false,
                true,
                decayed_tempo.tag,
                ActorStanceTag::Neutral,
                false,
                None,
                &out.text,
                false,
                false,
                None,
                true,
                &cancel,
            )
            .await?;

        // Proactive check-ins must be a single clean channel message without replying to stale IDs
        let action = match prepared.outbound {
            Some(OutboundAction::Text {
                scope,
                channel_id,
                text,
                ..
            }) => Some(OutboundAction::Text {
                scope,
                channel_id,
                text,
                reply_to_event_id: None,
                typing_delay_ms: Some(400),
                mentions: Vec::new(),
            }),
            _ => None,
        };
        Ok(action)
    }

    /// Commits a delivered proactive check-in to SQLite `events` and advances `proactive_state`
    /// (`consecutive_unanswered += 1`) so no second proactive message can fire until a human replies.
    pub async fn commit_proactive_delivery(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        text: &str,
        sent_msg_id: Option<&str>,
        now_ts: i64,
    ) -> Result<(), BoxError> {
        let mem = Arc::clone(&self.memory);
        let sc = scope.clone();
        let ch = channel_id.to_string();
        let txt = text.to_string();
        let mid = sent_msg_id.map(str::to_string);
        tokio::task::spawn_blocking(move || -> Result<(), MemoryError> {
            mem.append_bot_reply_with_id(&sc, &ch, None, mid.as_deref(), &txt, now_ts)?;
            mem.record_proactive_sent(&sc.to_key(), now_ts)?;
            Ok(())
        })
        .await??;
        Ok(())
    }
}
