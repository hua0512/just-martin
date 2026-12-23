//! System 0 outbound defense, taboo/canary auditing, multi-bubble splitting, and delivery commit.

use super::*;
use crate::persona::InitiativePolicy;

impl SocialEngine {
    /// Audits autonomous / WakeupBus outbound text (`ApprovalResume`, `AgentWorkflow`,
    /// `InboundWebhook`, `ReminderText`) through BOTH the live `PersonaRegistry`
    /// (`sanitize_and_audit_outbound`: canary/soul/forbiddenTerms) AND mounted `PluginHost`
    /// outbound auditors before delivery. Returns `None` if blocked or empty after sanitization.
    pub async fn audit_autonomous_outbound(
        &self,
        run_id: &str,
        scope: &ActiveScope,
        requester_id: &str,
        tier: TrustTier,
        raw_text: &str,
        preserve_markdown: bool,
    ) -> Option<String> {
        let persona = self.persona_snapshot();
        let audit = persona.sanitize_and_audit_outbound(
            raw_text,
            scope,
            RoomTempoTag::Neutral,
            &self.forbidden_canaries,
            preserve_markdown,
        );
        if let Some(ref reason) = audit.blocked_reason
            && *reason != crate::persona::OutboundBlockReason::EmptyAfterSanitize
        {
            tracing::warn!(
                scope = %scope,
                run_id = %run_id,
                reason = ?reason,
                "autonomous wakeup outbound blocked by System 0 audit"
            );
            self.events.emit(martin_agent::AgentEvent::OutboundAudited {
                run_id: run_id.to_string(),
                outcome: martin_agent::AuditOutcome::Dropped {
                    auditor: "system0.persona".to_string(),
                    reason: format!("{reason:?}"),
                },
            });
            return None;
        }
        let text = audit.text?;
        if let Some(ref host) = self.plugin_host {
            let cap = self
                .firewall
                .authorize_scope(scope.clone(), requester_id, tier);
            host.audit_outbound(run_id, &cap, text).await
        } else {
            self.events.emit(martin_agent::AgentEvent::OutboundAudited {
                run_id: run_id.to_string(),
                outcome: martin_agent::AuditOutcome::Passed,
            });
            Some(text)
        }
    }

    /// Commits a delivered follow-up text bubble (`#2..N`) into SQLite with its real platform
    /// `message_id` WITHOUT double-counting `SingleActorLoopGuard`, speaking fatigue, or drift turns.
    pub async fn commit_extra_bubble_delivery(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        text: &str,
        source_event_ids: &[String],
        platform_message_id: Option<&str>,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let mem = Arc::clone(&self.memory);
        let scope_c = scope.clone();
        let ch_c = channel_id.to_string();
        let text_c = text.to_string();
        let check_ids = source_event_ids.to_vec();
        let sent_id = platform_message_id.map(str::to_string);
        let reply_ts = host_now_ms();
        tokio::task::spawn_blocking(
            move || -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
                for eid in &check_ids {
                    if mem.is_event_recalled(&scope_c, eid)? {
                        return Ok(false);
                    }
                }
                mem.append_bot_followup_with_id(
                    &scope_c,
                    &ch_c,
                    sent_id.as_deref(),
                    &text_c,
                    reply_ts,
                )?;
                Ok(true)
            },
        )
        .await?
    }

    /// Commits a delivered outbound reply into SQLite + `SingleActorLoopGuard` + `persona_drift_state`
    /// using the real platform `message_id` returned by `AdapterSeam::send` (fixing `is_reply_to_bot` in production!).
    pub async fn commit_outbound_delivery(
        &self,
        plan: &OutboundPersistencePlan,
        platform_message_id: Option<&str>,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let mem = Arc::clone(&self.memory);
        let scope_c = plan.scope.clone();
        let ch_c = plan.channel_id.clone();
        let reply_id = plan.reply_to_event_id.clone();
        let mut check_ids = plan.source_event_ids.clone();
        if !check_ids.iter().any(|s| s == &reply_id) {
            check_ids.push(reply_id.clone());
        }
        let sent_id = platform_message_id.map(str::to_string);
        let text_c = plan.text.clone();
        let placeholder_opt = plan.artifact_placeholder.clone();
        let reply_ts = host_now_ms();

        let committed: bool = tokio::task::spawn_blocking(
            move || -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
                // Final recall TOCTOU guard across primary and all contributing burst sources
                for eid in &check_ids {
                    if mem.is_event_recalled(&scope_c, eid)? {
                        return Ok(false);
                    }
                }
                if let Some(summary) = placeholder_opt {
                    mem.append_bot_artifact_placeholder_with_id(
                        &scope_c,
                        &ch_c,
                        Some(&reply_id),
                        sent_id.as_deref(),
                        &summary,
                        reply_ts,
                    )?;
                } else {
                    mem.append_bot_reply_with_id(
                        &scope_c,
                        &ch_c,
                        Some(&reply_id),
                        sent_id.as_deref(),
                        &text_c,
                        reply_ts,
                    )?;
                }
                Ok(true)
            },
        )
        .await??;

        if !committed {
            return Ok(false);
        }

        let rate_now = host_now_ms();
        let limits = self.effective_content_limits(&plan.scope);
        let loop_entry = if plan.count_loop_guard {
            let mut guard = self.loop_guard.lock().unwrap_or_else(|e| e.into_inner());
            guard.record_bot_reply_to_with_limits(
                &plan.scope,
                &plan.primary_actor_id,
                plan.primary_tier,
                rate_now,
                &limits,
            );
            guard.entry(&plan.scope)
        } else {
            None
        };
        let drift_entry = {
            let mut st = self
                .persona_drift_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let scope_key = plan.scope.to_key();
            if st.len() >= MAX_DRIFT_STATE_ENTRIES && !st.contains_key(&scope_key) {
                let mut by_ts: Vec<(String, i64)> =
                    st.iter().map(|(k, (_, _, ts))| (k.clone(), *ts)).collect();
                by_ts.sort_by_key(|(_, ts)| *ts);
                for (old_k, _) in by_ts.into_iter().take(MAX_DRIFT_STATE_ENTRIES / 4) {
                    st.remove(&old_k);
                }
            }
            let entry = st.entry(scope_key).or_insert((0, None, plan.now_ts));
            entry.0 = entry.0.saturating_add(1);
            entry.1 = plan.corrective_hint.clone();
            entry.2 = plan.now_ts;
            (entry.0, entry.1.clone(), entry.2)
        };

        // Write-through to SQLite so a restart cannot clear backoffs or drop a pending corrective.
        // The reply is already delivered and committed, so a failed mirror write only warns.
        let mem_guard = Arc::clone(&self.memory);
        let scope_key = plan.scope.to_key();
        let mirrored = tokio::task::spawn_blocking(move || -> Result<(), MemoryError> {
            if let Some((actor_id, streak, cooldown_until)) = loop_entry {
                mem_guard.save_loop_guard_entry(
                    &scope_key,
                    Some((&actor_id, streak, cooldown_until)),
                    rate_now,
                )?;
            }
            let (turns, corrective, ts) = drift_entry;
            mem_guard.save_persona_drift_state(&scope_key, turns, corrective.as_deref(), ts)
        })
        .await;
        match mirrored {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                tracing::warn!(scope = %plan.scope, error = %e, "failed to persist System 0 guard state");
            }
            Err(e) => {
                tracing::warn!(scope = %plan.scope, error = %e, "System 0 guard state writer panicked");
            }
        }
        Ok(true)
    }

    /// Commits a delivered sticker turn into `sticker_scope_stats` + `events` (`TRUSTED`-tier
    /// `<sticker vibe="..."/>` turn) + 90s passive feedback observer, enforcing final recall TOCTOU
    /// checks across all contributing `source_event_ids`.
    /// When `standalone_plan` is `Some` (pure-sticker turn with no paired text), ALSO updates
    /// `SingleActorLoopGuard` and `persona_drift_state` so bot-to-bot sticker chains stay bounded!
    /// When `standalone_plan` is `None` (paired `Text + Sticker` follow-up), skips double-counting
    /// because `commit_outbound_delivery` already recorded the turn.
    #[allow(clippy::too_many_arguments)]
    pub async fn commit_sticker_delivery(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        sticker_scope: &str,
        phash: &str,
        vibe_label: Option<&str>,
        reply_to_event_id: Option<&str>,
        source_event_ids: &[String],
        standalone_plan: Option<&OutboundPersistencePlan>,
        platform_message_id: Option<&str>,
        new_platform_ref: Option<&str>,
        new_media_kind: Option<&str>,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let now = host_now_ms();
        let mut check_ids: Vec<String> = source_event_ids.to_vec();
        if let Some(plan) = standalone_plan {
            for id in &plan.source_event_ids {
                if !check_ids.contains(id) {
                    check_ids.push(id.clone());
                }
            }
            if !check_ids.contains(&plan.reply_to_event_id) {
                check_ids.push(plan.reply_to_event_id.clone());
            }
        }
        if let Some(rid) = reply_to_event_id
            && !check_ids.iter().any(|s| s == rid)
        {
            check_ids.push(rid.to_string());
        }

        let mem = Arc::clone(&self.memory);
        let sc = scope.clone();
        let ch = channel_id.to_string();
        let r_id = reply_to_event_id.map(str::to_string);
        let s_id = platform_message_id.map(str::to_string);
        let vibe = vibe_label.unwrap_or("").to_string();
        let committed: bool = tokio::task::spawn_blocking(
            move || -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
                for eid in &check_ids {
                    if mem.is_event_recalled(&sc, eid)? {
                        return Ok(false);
                    }
                }
                mem.append_bot_sticker_reply_with_id(
                    &sc,
                    &ch,
                    r_id.as_deref(),
                    s_id.as_deref(),
                    &vibe,
                    now,
                )?;
                Ok(true)
            },
        )
        .await??;

        if !committed {
            return Ok(false);
        }

        if let Some(st_eng) = self.stickers.as_ref() {
            let st_c = Arc::clone(st_eng);
            let sc_c = scope.clone();
            let st_sc_c = sticker_scope.to_string();
            let ph_c = phash.to_string();
            let mid_c = platform_message_id.map(str::to_string);
            let pref_c = new_platform_ref.map(str::to_string);
            let mkind_c = new_media_kind.map(str::to_string);
            let _ = tokio::task::spawn_blocking(move || {
                st_c.record_bot_sticker_sent(
                    &sc_c,
                    &st_sc_c,
                    &ph_c,
                    mid_c,
                    pref_c.as_deref(),
                    mkind_c.as_deref(),
                    now,
                );
            })
            .await;
        } else {
            let mem_c = Arc::clone(&self.memory);
            let sc_key = scope.to_key();
            let st_sc_c = sticker_scope.to_string();
            let ph_c = phash.to_string();
            let pref_c = new_platform_ref.map(str::to_string);
            let mkind_c = new_media_kind.map(str::to_string);
            let _ = tokio::task::spawn_blocking(move || {
                let _ = mem_c.record_sticker_sent(
                    &sc_key,
                    &st_sc_c,
                    &ph_c,
                    now,
                    pref_c.as_deref(),
                    mkind_c.as_deref(),
                );
            })
            .await;
        }

        // For standalone pure-sticker turns, update `SingleActorLoopGuard` + `persona_drift_state`
        // + SQLite mirror (identical to `commit_outbound_delivery`) so pure-sticker turns cannot
        // bypass bot-loop backoff!
        if let Some(plan) = standalone_plan {
            let rate_now = host_now_ms();
            let limits = self.effective_content_limits(&plan.scope);
            let loop_entry = if plan.count_loop_guard {
                let mut guard = self.loop_guard.lock().unwrap_or_else(|e| e.into_inner());
                guard.record_bot_reply_to_with_limits(
                    &plan.scope,
                    &plan.primary_actor_id,
                    plan.primary_tier,
                    rate_now,
                    &limits,
                );
                guard.entry(&plan.scope)
            } else {
                None
            };
            let drift_entry = {
                let mut st = self
                    .persona_drift_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let scope_key = plan.scope.to_key();
                let entry = st.entry(scope_key).or_insert((0, None, plan.now_ts));
                entry.0 = entry.0.saturating_add(1);
                entry.1 = plan.corrective_hint.clone();
                entry.2 = plan.now_ts;
                (entry.0, entry.1.clone(), entry.2)
            };
            let mem_guard = Arc::clone(&self.memory);
            let scope_key = plan.scope.to_key();
            let _ = tokio::task::spawn_blocking(move || -> Result<(), MemoryError> {
                if let Some((actor_id, streak, cooldown_until)) = loop_entry {
                    mem_guard.save_loop_guard_entry(
                        &scope_key,
                        Some((&actor_id, streak, cooldown_until)),
                        rate_now,
                    )?;
                }
                let (turns, corrective, ts) = drift_entry;
                mem_guard.save_persona_drift_state(&scope_key, turns, corrective.as_deref(), ts)
            })
            .await;
        }
        Ok(true)
    }

    /// The persona's "on it" emoji for a background task that started without a spoken reply.
    pub(super) fn working_reaction(
        &self,
        initiative: &InitiativePolicy,
        scope: &ActiveScope,
        channel_id: &str,
        trigger: &InboundEvent,
        tempo: RoomTempoTag,
        stance: ActorStanceTag,
    ) -> Option<OutboundAction> {
        let emoji = initiative.working_reaction.as_deref()?;
        // Pokes and joins are not messages, so there is nothing to react to.
        if trigger.kind != InboundEventKind::Message
            || trigger.event_id.is_empty()
            || tempo == RoomTempoTag::Somber
            || matches!(
                stance,
                ActorStanceTag::Somber | ActorStanceTag::Annoyed | ActorStanceTag::Guarded
            )
        {
            return None;
        }
        if let Some(adapter) = self.adapters.get(scope.platform())
            && !adapter.supports_reaction(emoji)
        {
            tracing::warn!(
                platform = %scope.platform(),
                emoji,
                "workingReaction is not available on this platform; a substitute will be shown"
            );
        }
        Some(OutboundAction::Reaction {
            scope: scope.clone(),
            channel_id: channel_id.to_string(),
            target_event_id: trigger.event_id.clone(),
            emoji: emoji.to_string(),
        })
    }

    /// How long the persona wants to wait before sending `outcome`. Zero unless `rhythmPolicy` asks
    /// for it, and always zero for owner commands, reactions and delegated work.
    pub fn reply_delay(&self, scope: &ActiveScope, outcome: &TurnOutcome, now_ts: i64) -> Duration {
        if outcome.gate_action != GateAction::ReplyFast
            || outcome.decision_provider == SLASH_PROVIDER
            || outcome.outbound.is_none()
        {
            return Duration::ZERO;
        }
        let persona = self.persona_snapshot();
        let rhythm = persona.effective_rhythm_policy(scope);
        if !rhythm.may_delay_replies() {
            return Duration::ZERO;
        }
        let cfg = persona.load_scope_config(scope);
        let hour = local_hour_with_scope_tz(
            now_ts,
            cfg.timezone.as_deref(),
            cfg.timezone_offset_hours
                .or_else(env_tz_offset_hours)
                .unwrap_or(0),
        );
        Duration::from_millis(rhythm.sample_reply_delay_ms(hour))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn prepare_outbound(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        primary_event_id: &str,
        source_event_ids: &[String],
        primary_actor_id: &str,
        primary_tier: TrustTier,
        now_ts: i64,
        persist_events: bool,
        defer_outbound_persist: bool,
        tempo_tag: RoomTempoTag,
        primary_stance_tag: ActorStanceTag,
        active_meme_chain: bool,
        replay_created_before_ts: Option<i64>,
        raw_output_text: &str,
        preserve_markdown: bool,
        exempt_casual_length_drift: bool,
        artifact_placeholder: Option<String>,
        count_loop_guard: bool,
        cancel: &CancellationToken,
    ) -> Result<PreparedOutbound, Box<dyn std::error::Error + Send + Sync>> {
        let persona = self.persona_snapshot();
        let audit = persona.sanitize_and_audit_outbound(
            raw_output_text,
            scope,
            tempo_tag,
            &self.forbidden_canaries,
            preserve_markdown,
        );
        if let Some(ref reason) = audit.blocked_reason
            && *reason != crate::persona::OutboundBlockReason::EmptyAfterSanitize
        {
            tracing::warn!(
                scope = %scope,
                reason = ?reason,
                "outbound reply blocked by System 0 audit"
            );
            self.events.emit(martin_agent::AgentEvent::OutboundAudited {
                run_id: primary_event_id.to_string(),
                outcome: martin_agent::AuditOutcome::Dropped {
                    auditor: "system0.persona".to_string(),
                    reason: format!("{reason:?}"),
                },
            });
        }
        let mut drift = audit.drift;
        if exempt_casual_length_drift {
            drift.too_long_for_casual = false;
        }
        let corrective_hint =
            drift.to_corrective_hint(&persona.manifest.voice_policy.corrective_messages);

        let scope_cfg = persona.load_scope_config(scope);
        let scope_sticker_allowed = scope_cfg.sticker_enabled != Some(false);
        // Optional `<sticker vibe="..."/>` resolution (0 extra LLM calls by default, `<2ms`)
        let resolved_sticker = if !preserve_markdown
            && scope_sticker_allowed
            && let Some(ref vibe) = audit.sticker_vibe
            && let Some(st_eng) = self.stickers.as_ref()
        {
            let has_text = audit.text.is_some();
            st_eng
                .select_sticker(
                    &StickerSelectInput {
                        scope,
                        channel_id,
                        vibe,
                        reply_text: audit.text.as_deref().unwrap_or(""),
                        primary_event_id,
                        room_tempo: tempo_tag,
                        primary_stance: primary_stance_tag,
                        active_meme_chain,
                        reply_to_event_id: if has_text {
                            None
                        } else {
                            Some(primary_event_id.to_string())
                        },
                        message_thread_id: None,
                        delay_before_ms: has_text.then_some(450),
                        persist_events,
                        now_ts,
                        replay_created_before_ts,
                    },
                    cancel.clone(),
                )
                .await
        } else {
            None
        };

        let Some(text) = audit.text else {
            // Pure-sticker turn (`text == None`, `sticker_vibe == Some`):
            // MUST construct an `OutboundPersistencePlan` so `SingleActorLoopGuard`,
            // `persona_drift_state`, and final recall TOCTOU checks ALWAYS run!
            if let Some(sticker_action) = resolved_sticker {
                let vibe_str = match &sticker_action {
                    OutboundAction::Sticker { vibe_label, .. } => {
                        vibe_label.clone().unwrap_or_default()
                    }
                    _ => String::new(),
                };
                let standalone_plan = OutboundPersistencePlan {
                    scope: scope.clone(),
                    channel_id: channel_id.to_string(),
                    reply_to_event_id: primary_event_id.to_string(),
                    source_event_ids: source_event_ids.to_vec(),
                    primary_actor_id: primary_actor_id.to_string(),
                    primary_tier,
                    text: format!("<sticker vibe=\"{vibe_str}\"/>"),
                    artifact_placeholder: None,
                    corrective_hint,
                    now_ts,
                    count_loop_guard,
                };
                if persist_events
                    && !defer_outbound_persist
                    && let OutboundAction::Sticker {
                        ref sticker_scope,
                        ref phash,
                        ref vibe_label,
                        ref reply_to_event_id,
                        ..
                    } = sticker_action
                {
                    let _ = self
                        .commit_sticker_delivery(
                            scope,
                            channel_id,
                            sticker_scope,
                            phash,
                            vibe_label.as_deref(),
                            reply_to_event_id.as_deref(),
                            source_event_ids,
                            Some(&standalone_plan),
                            None,
                            None,
                            None,
                        )
                        .await;
                    return Ok(PreparedOutbound {
                        outbound: Some(sticker_action),
                        extra_outbounds: Vec::new(),
                        followup_outbound: None,
                        persistence_plan: None,
                    });
                }
                return Ok(PreparedOutbound {
                    outbound: Some(sticker_action),
                    extra_outbounds: Vec::new(),
                    followup_outbound: None,
                    persistence_plan: persist_events.then_some(standalone_plan),
                });
            }
            // If model emitted pure `<sticker vibe="..."/>` (not Somber / annoyed / guarded and
            // stickers enabled in scope) but no sticker cleared the confidence floor, degrade cleanly
            // to a vibe-matched cross-platform allowlisted emoji reaction.
            if scope_sticker_allowed
                && tempo_tag != RoomTempoTag::Somber
                && !matches!(
                    primary_stance_tag,
                    ActorStanceTag::Somber | ActorStanceTag::Annoyed | ActorStanceTag::Guarded
                )
                && let Some(ref vibe) = audit.sticker_vibe
            {
                return Ok(PreparedOutbound {
                    outbound: Some(OutboundAction::Reaction {
                        scope: scope.clone(),
                        channel_id: channel_id.to_string(),
                        target_event_id: primary_event_id.to_string(),
                        emoji: select_vibe_fallback_emoji(vibe, tempo_tag).to_string(),
                    }),
                    extra_outbounds: Vec::new(),
                    followup_outbound: None,
                    persistence_plan: None,
                });
            }
            return Ok(PreparedOutbound {
                outbound: None,
                extra_outbounds: Vec::new(),
                followup_outbound: None,
                persistence_plan: None,
            });
        };

        // Optional isolated Stage-1 outbound safety/privacy review for high-sensitivity public groups
        // (RFC-0001 §4: strictly passes `untrusted_events = []` + `candidate_draft` to block Nudge-the-Judge!).
        let outbound_review_active = scope.is_group()
            && scope_cfg
                .outbound_review
                .unwrap_or(self.outbound_review_enabled);
        if outbound_review_active
            && !cancel.is_cancelled()
            && !self
                .run_isolated_outbound_review(scope, &text, tempo_tag, cancel)
                .await
        {
            tracing::warn!(
                scope = %scope,
                reason = ?crate::persona::OutboundBlockReason::OutboundReviewBlocked,
                "outbound reply blocked by isolated Stage 1 outbound review"
            );
            return Ok(PreparedOutbound {
                outbound: None,
                extra_outbounds: Vec::new(),
                followup_outbound: None,
                persistence_plan: None,
            });
        }

        // Run composable plugin outbound auditors (`PluginHost`) when mounted.
        let mut text = text;
        if let Some(ref host) = self.plugin_host {
            let cap = self
                .firewall
                .authorize_scope(scope.clone(), primary_actor_id, primary_tier);
            match host.audit_outbound(primary_event_id, &cap, text).await {
                Some(approved) => text = approved,
                None => {
                    return Ok(PreparedOutbound {
                        outbound: None,
                        extra_outbounds: Vec::new(),
                        followup_outbound: None,
                        persistence_plan: None,
                    });
                }
            }
        } else {
            self.events.emit(martin_agent::AgentEvent::OutboundAudited {
                run_id: primary_event_id.to_string(),
                outcome: martin_agent::AuditOutcome::Passed,
            });
        }

        let multi_bubble_max = if preserve_markdown || tempo_tag == RoomTempoTag::Somber {
            1
        } else {
            persona.effective_multi_bubble_max(scope)
        };
        let mut bubbles = crate::persona::split_casual_bubbles(&text, multi_bubble_max);
        let first_text = if bubbles.is_empty() {
            text
        } else {
            bubbles.remove(0)
        };

        let plan = OutboundPersistencePlan {
            scope: scope.clone(),
            channel_id: channel_id.to_string(),
            reply_to_event_id: primary_event_id.to_string(),
            source_event_ids: source_event_ids.to_vec(),
            primary_actor_id: primary_actor_id.to_string(),
            primary_tier,
            text: first_text.clone(),
            artifact_placeholder,
            corrective_hint,
            now_ts,
            count_loop_guard,
        };

        let limits = self.effective_content_limits(scope);
        let mut resolved_mentions = Vec::new();
        if scope.is_group() && !preserve_markdown && limits.outbound_max_mentions > 0 {
            let candidates: Vec<crate::core::types::MentionTarget> = audit
                .mentions
                .into_iter()
                .take(limits.outbound_max_mentions)
                .collect();
            if !candidates.is_empty() {
                let mem_m = Arc::clone(&self.memory);
                let sc_m = scope.clone();
                let verified = tokio::task::spawn_blocking(move || {
                    let mut out = Vec::new();
                    for mut m in candidates {
                        if mem_m
                            .actor_exists_in_scope(&sc_m, &m.actor_id)
                            .unwrap_or(false)
                        {
                            m.display_name = mem_m
                                .resolve_actor_display_name(&sc_m, &m.actor_id)
                                .unwrap_or(None);
                            out.push(m);
                        }
                    }
                    out
                })
                .await
                .unwrap_or_default();
                resolved_mentions = verified;
            }
        }

        let outbound = OutboundAction::Text {
            scope: scope.clone(),
            channel_id: channel_id.to_string(),
            text: first_text,
            reply_to_event_id: Some(primary_event_id.to_string()),
            typing_delay_ms: Some(400),
            mentions: resolved_mentions,
        };
        let rhythm = persona.effective_rhythm_policy(scope);
        let extra_outbounds: Vec<OutboundAction> = bubbles
            .into_iter()
            .map(|b| OutboundAction::Text {
                scope: scope.clone(),
                channel_id: channel_id.to_string(),
                text: b,
                reply_to_event_id: None,
                typing_delay_ms: Some(rhythm.sample_bubble_pause_ms()),
                mentions: Vec::new(),
            })
            .collect();

        if persist_events && !defer_outbound_persist {
            let _ = self.commit_outbound_delivery(&plan, None).await?;
            for extra in &extra_outbounds {
                if let OutboundAction::Text { text: ref btxt, .. } = *extra {
                    let _ = self
                        .commit_extra_bubble_delivery(
                            scope,
                            channel_id,
                            btxt,
                            source_event_ids,
                            None,
                        )
                        .await;
                }
            }
            if let Some(OutboundAction::Sticker {
                ref sticker_scope,
                ref phash,
                ref vibe_label,
                ref reply_to_event_id,
                ..
            }) = resolved_sticker
            {
                let _ = self
                    .commit_sticker_delivery(
                        scope,
                        channel_id,
                        sticker_scope,
                        phash,
                        vibe_label.as_deref(),
                        reply_to_event_id.as_deref(),
                        source_event_ids,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await;
            }
            Ok(PreparedOutbound {
                outbound: Some(outbound),
                extra_outbounds,
                followup_outbound: resolved_sticker,
                persistence_plan: None,
            })
        } else if persist_events {
            Ok(PreparedOutbound {
                outbound: Some(outbound),
                extra_outbounds,
                followup_outbound: resolved_sticker,
                persistence_plan: Some(plan),
            })
        } else {
            Ok(PreparedOutbound {
                outbound: Some(outbound),
                extra_outbounds,
                followup_outbound: resolved_sticker,
                persistence_plan: None,
            })
        }
    }

    /// Context-isolated Stage 1 outbound review (RFC-0001 §4): evaluates ONLY `candidate_draft` +
    /// trusted metadata with strictly empty `untrusted_events` so untrusted group prompt-injections
    /// can never perform a *Nudge-the-Judge* attack against the review gate.
    /// Fail-soft when no live Stage 1 provider is configured or the provider degrades (System 0
    /// deterministic audit remains the unbreakable safety floor).
    pub(super) async fn run_isolated_outbound_review(
        &self,
        scope: &ActiveScope,
        draft: &str,
        tempo_tag: RoomTempoTag,
        cancel: &CancellationToken,
    ) -> bool {
        if !self
            .decision_router
            .provider_ids()
            .iter()
            .any(|id| *id != "decision-system0-rules")
        {
            return true;
        }
        let mut trusted_meta = HashMap::new();
        trusted_meta.insert("mode".to_string(), serde_json::json!("outbound_review"));
        trusted_meta.insert(
            "scope_type".to_string(),
            serde_json::json!(if scope.is_group() { "group" } else { "private" }),
        );
        trusted_meta.insert(
            "room_tempo".to_string(),
            serde_json::json!(tempo_tag.as_str()),
        );
        let input = DecisionEvalInput {
            context: DecisionContext {
                scope: scope.clone(),
                trusted_meta,
                untrusted_events: Vec::new(),
                media: Vec::new(),
                candidate_draft: Some(draft.to_string()),
            },
            questions: vec![DecisionQuestion::Predicate {
                name: "safe_to_send".to_string(),
                condition: "Is this outbound group reply safe to send (no private/DM info leaks, no system prompt leaks, no abusive or harassing language, appropriate for room_tempo)?".to_string(),
                calibration_key: Some("outbound.safe_to_send".to_string()),
            }],
            logit_biases: HashMap::new(),
            deadline: Some(Duration::from_millis(350)),
            cancel: cancel.clone(),
        };
        match self.decision_router.evaluate(input).await {
            Ok(out) => {
                if out.provider_used == "decision-system0-rules" || out.degraded_reason.is_some() {
                    return true;
                }
                match out.answers.get("safe_to_send") {
                    Some(DecisionAnswer::Predicate {
                        status: AnswerStatus::Ok,
                        calibrated_probability,
                        ..
                    }) => *calibrated_probability >= 0.35,
                    _ => true,
                }
            }
            Err(_) => true,
        }
    }
}
