//! Slow-brain slot reservation, detached/inline SlowWorker execution, replannable delivery recheck,
//! and recall guards.

use super::*;
use std::time::Instant;

/// Threshold above which a slow group run checks whether >=2 newer messages shifted the room
/// (RFC-0005 §6.2 Replannable Slow-Task Delivery Gate).
pub const DELIVERY_RECHECK_MIN_ELAPSED_MS: u64 = 3_000;
/// Minimum newer visible human group messages required to invoke `delivery_recheck`.
pub const DELIVERY_RECHECK_MIN_NEWER_MESSAGES: usize = 2;
/// Hard Stage 1 latency budget for `delivery_recheck` (`<= 250ms`, RFC-0005 §6.2).
pub const DELIVERY_RECHECK_DEADLINE_MS: u64 = 250;

/// Action selected by the RFC-0005 §6.2 Replannable Slow-Task Delivery Gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryRecheckAction {
    /// Deliver the prepared reply as-is (default, with wire quote to `primary_event_id`).
    SendAsIs,
    /// Rephrase a brief conversational bridge via `VoiceFast` when the group topic shifted.
    RephraseBridge,
    /// Drop stale ambient reply; strictly permitted ONLY when `(!mentions_bot && !ack_sent)` OR
    /// `current_tempo == RoomTempoTag::Somber`!
    CancelStale,
}

/// Outcome returned by [`SocialEngine::evaluate_slow_delivery_recheck`].
#[derive(Debug, Clone)]
pub struct DeliveryRecheckOutcome {
    pub action: DeliveryRecheckAction,
    pub newer_messages: usize,
    pub current_tempo: RoomTempoTag,
    pub final_text: String,
    pub clamped_from_cancel: bool,
}

impl SocialEngine {
    /// RFC-0005 §6.2 Replannable Slow-Task Delivery Gate:
    /// When a group `SlowWorker` run takes `> 3s` AND `>= 2` new visible human group messages
    /// arrived after `primary_event_id`, runs a `<= 250ms` Stage 1 `delivery_recheck`:
    /// - `SEND_AS_IS` (default with wire quote to `primary_event_id`);
    /// - `REPHRASE_BRIDGE` (brief conversational bridge via `VoiceFast` preserving anchors);
    /// - `CANCEL_STALE`: restricted STRICTLY to `(!mentions_bot && !ack_sent) || current_tempo == RoomTempoTag::Somber`
    ///   (NEVER silently dropping an explicit `@bot` request just because 2 messages landed!).
    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_slow_delivery_recheck(
        &self,
        scope: &ActiveScope,
        primary_event_id: &str,
        mentions_bot: bool,
        ack_sent: bool,
        elapsed_ms: u64,
        candidate_reply: &str,
        cancel: &CancellationToken,
    ) -> Result<DeliveryRecheckOutcome, Box<dyn std::error::Error + Send + Sync>> {
        self.evaluate_slow_delivery_recheck_with_sources(
            scope,
            primary_event_id,
            &[],
            mentions_bot,
            ack_sent,
            elapsed_ms,
            candidate_reply,
            cancel,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate_slow_delivery_recheck_with_sources(
        &self,
        scope: &ActiveScope,
        primary_event_id: &str,
        source_event_ids: &[String],
        mentions_bot: bool,
        ack_sent: bool,
        elapsed_ms: u64,
        candidate_reply: &str,
        cancel: &CancellationToken,
    ) -> Result<DeliveryRecheckOutcome, Box<dyn std::error::Error + Send + Sync>> {
        if !scope.is_group() || elapsed_ms <= DELIVERY_RECHECK_MIN_ELAPSED_MS {
            return Ok(DeliveryRecheckOutcome {
                action: DeliveryRecheckAction::SendAsIs,
                newer_messages: 0,
                current_tempo: RoomTempoTag::Neutral,
                final_text: candidate_reply.to_string(),
                clamped_from_cancel: false,
            });
        }

        let mem = Arc::clone(&self.memory);
        let sc = scope.clone();
        let peid = primary_event_id.to_string();
        let srcs = source_event_ids.to_vec();
        let now_ts = host_now_ms();
        let (newer_count, snippets, current_tempo) = tokio::task::spawn_blocking(
            move || -> Result<(usize, Vec<String>, RoomTempoTag), MemoryError> {
                let (cnt, snips) =
                    mem.count_newer_visible_group_messages_excluding(&sc, &peid, &srcs)?;
                let raw_tempo = mem.load_room_tempo(&sc, now_ts)?;
                let latest_seq = mem.latest_scope_seq_at(&sc, None)?;
                let turns_since =
                    mem.count_scope_messages_between(&sc, raw_tempo.updated_seq, latest_seq)?;
                let decayed =
                    decay_room_tempo_with_turns(&raw_tempo, sc.is_group(), now_ts, turns_since);
                Ok((cnt, snips, decayed.tag))
            },
        )
        .await??;

        if newer_count < DELIVERY_RECHECK_MIN_NEWER_MESSAGES {
            return Ok(DeliveryRecheckOutcome {
                action: DeliveryRecheckAction::SendAsIs,
                newer_messages: newer_count,
                current_tempo,
                final_text: candidate_reply.to_string(),
                clamped_from_cancel: false,
            });
        }

        let mut trusted_meta = HashMap::new();
        trusted_meta.insert("mode".to_string(), serde_json::json!("delivery_recheck"));
        trusted_meta.insert("newer_messages".to_string(), serde_json::json!(newer_count));
        trusted_meta.insert("mentions_bot".to_string(), serde_json::json!(mentions_bot));
        trusted_meta.insert("ack_sent".to_string(), serde_json::json!(ack_sent));
        trusted_meta.insert(
            "room_tempo".to_string(),
            serde_json::json!(current_tempo.as_str()),
        );
        let untrusted_events: Vec<UntrustedEventSummary> = snippets
            .iter()
            .enumerate()
            .map(|(i, s)| UntrustedEventSummary {
                event_id: format!("newer-{i}"),
                actor_id: "group_member".to_string(),
                trust_tier: TrustTier::Member,
                mentions_bot: false,
                reply_to_bot: false,
                text: Some(s.clone()),
                has_media: false,
                attachment_tags: Vec::new(),
                is_forwarded: false,
                is_automatic_forward: false,
                reply_summary: None,
            })
            .collect();

        let dec_res = self
            .decision_router
            .evaluate(DecisionEvalInput {
                context: DecisionContext {
                    scope: scope.clone(),
                    trusted_meta,
                    untrusted_events,
                    media: Vec::new(),
                    candidate_draft: Some(truncate_chars(candidate_reply, 300).into_owned()),
                },
                questions: vec![DecisionQuestion::Choice {
                    name: "delivery_recheck".to_string(),
                    instruction: "A background task just finished after >3s while newer group messages arrived. Choose SEND_AS_IS (quote the original message), REPHRASE_BRIDGE (add a brief bridge if the topic shifted), or CANCEL_STALE (only if unaddressed ambient task is stale or the room turned somber).".to_string(),
                    options: vec![
                        "SEND_AS_IS".to_string(),
                        "REPHRASE_BRIDGE".to_string(),
                        "CANCEL_STALE".to_string(),
                    ],
                    option_descriptions: HashMap::new(),
                    calibration_key: None,
                }],
                logit_biases: HashMap::new(),
                deadline: Some(Duration::from_millis(DELIVERY_RECHECK_DEADLINE_MS)),
                cancel: cancel.clone(),
            })
            .await;

        let raw_choice = dec_res
            .ok()
            .and_then(|out| match out.answers.get("delivery_recheck") {
                Some(DecisionAnswer::Choice { choice, .. }) => Some(choice.clone()),
                _ => None,
            })
            .unwrap_or_else(|| {
                if current_tempo == RoomTempoTag::Somber {
                    "CANCEL_STALE".to_string()
                } else {
                    "SEND_AS_IS".to_string()
                }
            });

        let mut action = match raw_choice.trim().to_ascii_uppercase().as_str() {
            "REPHRASE_BRIDGE" => DeliveryRecheckAction::RephraseBridge,
            "CANCEL_STALE" => DeliveryRecheckAction::CancelStale,
            _ => DeliveryRecheckAction::SendAsIs,
        };

        // Non-negotiable RFC-0005 §6.2 guardrail: `CANCEL_STALE` is restricted STRICTLY to
        // `(!mentions_bot && !ack_sent) || current_tempo == RoomTempoTag::Somber`.
        // NEVER silently drop an explicit `@bot` request or already-acked task in normal tempo!
        let cancel_allowed = (!mentions_bot && !ack_sent) || current_tempo == RoomTempoTag::Somber;
        let mut clamped_from_cancel = false;
        if action == DeliveryRecheckAction::CancelStale && !cancel_allowed {
            action = DeliveryRecheckAction::SendAsIs;
            clamped_from_cancel = true;
        }

        let final_text = match action {
            DeliveryRecheckAction::SendAsIs => candidate_reply.to_string(),
            DeliveryRecheckAction::CancelStale => String::new(),
            DeliveryRecheckAction::RephraseBridge => {
                // Generate ONLY a concise 1-clause opening bridge in the scope's persona/language
                // (<= 48 tokens) and prepend it cleanly to the verbatim `candidate_reply` so long
                // replies, Markdown code fences, URLs, and DirectArtifacts are NEVER truncated!
                let persona = self.persona_snapshot();
                let zone1 = persona.render_zone1(scope).to_string();
                let bridge_prompt = FourZonePrompt {
                    static_prefix: zone1,
                    low_freq_memory_block: String::new(),
                    transcript_turns: Vec::new(),
                    transient_tail: format!(
                        "<newer_group_messages>\n{}\n</newer_group_messages>\n\n<delayed_reply_preview>\n{}\n</delayed_reply_preview>\n\n\
                         [BRIDGE_ONLY] Output ONLY one ultra-brief conversational opening bridge clause (<= 18 words, matching the chat language and persona voice) to transition smoothly back to the delayed reply above. Do NOT repeat facts, URLs, code, or the reply body, and NEVER emit <delegate> tags.",
                        escape_xml_text(&snippets.join("\n")),
                        escape_xml_text(&truncate_chars(candidate_reply, 360)),
                    ),
                };
                let attr = crate::telemetry::CallAttribution::new(
                    format!("bridge-{primary_event_id}"),
                    scope.to_key(),
                    "delivery_bridge",
                );
                match crate::telemetry::with_call_attribution(
                    attr,
                    self.llm.generate_text(GenerateTextInput {
                        tier: LlmTier::Fast,
                        prompt: bridge_prompt,
                        max_tokens: 48,
                        media: Vec::new(),
                        cancel: cancel.clone(),
                    }),
                )
                .await
                {
                    Ok(out) => {
                        let safe_bridge = voice::strip_delegate_tags(&out.text)
                            .lines()
                            .map(str::trim)
                            .filter(|l| !l.is_empty())
                            .collect::<Vec<_>>()
                            .join(" ");
                        let bridge_ok = !safe_bridge.is_empty()
                            && safe_bridge.chars().count() <= 140
                            && !crate::skills::contains_outbound_secret_or_canary(&safe_bridge)
                            && !persona.violates_outbound_policy(
                                &safe_bridge,
                                scope,
                                &self.forbidden_canaries,
                            );
                        if !bridge_ok {
                            candidate_reply.to_string()
                        } else if candidate_reply.contains('\n') || candidate_reply.contains("```")
                        {
                            format!("{safe_bridge}\n{candidate_reply}")
                        } else {
                            format!("{safe_bridge} {candidate_reply}")
                        }
                    }
                    Err(_) => candidate_reply.to_string(),
                }
            }
        };

        Ok(DeliveryRecheckOutcome {
            action,
            newer_messages: newer_count,
            current_tempo,
            final_text,
            clamped_from_cancel,
        })
    }
    /// Reserves slow-brain capacity: one global semaphore permit plus the per-scope / per-actor
    /// budget (which also rejects tiers below `Member`). Replays (`persist_events = false`) only
    /// check the budget and never hold a slot.
    pub(crate) fn reserve_slow_slot(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        tier: TrustTier,
        rate_now_ts: i64,
        limits: &ContentLimits,
        persist_events: bool,
    ) -> (bool, Option<OwnedSlowSlotGuard>, Option<&'static str>) {
        if !persist_events {
            let budget = self.slow_budget.lock().unwrap_or_else(|e| e.into_inner());
            return match budget.can_acquire_with_limits(scope, actor_id, tier, rate_now_ts, limits)
            {
                Ok(()) => (true, None, None),
                Err(reason) => (false, None, Some(reason)),
            };
        }
        let Ok(global_permit) = Arc::clone(&self.global_slow_semaphore).try_acquire_owned() else {
            return (false, None, Some("global slow semaphore saturated"));
        };
        let mut budget = self.slow_budget.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(reason) =
            budget.try_acquire_with_limits(scope, actor_id, tier, rate_now_ts, limits)
        {
            return (false, None, Some(reason));
        }
        let guard = OwnedSlowSlotGuard {
            budget: Arc::clone(&self.slow_budget),
            scope: scope.clone(),
            _global_permit: Some(global_permit),
        };
        (true, Some(guard), None)
    }

    /// Executes a previously deferred `PendingSlowTask` (either inline from `handle_frame`
    /// or asynchronously in a detached `AgentRuntime` task). Releases `OwnedSlowSlotGuard` automatically on drop.
    pub async fn execute_pending_slow_task(
        &self,
        pending: PendingSlowTask,
        cancel: CancellationToken,
    ) -> Result<TurnOutcome, Box<dyn std::error::Error + Send + Sync>> {
        self.execute_pending_slow_task_with_controller(
            pending,
            martin_agent::RunController::new(cancel),
        )
        .await
    }

    /// Duplex-steerable variant of [`Self::execute_pending_slow_task`] accepting a live
    /// [`martin_agent::RunController`] so same-speaker corrections steer mid-flight!
    pub async fn execute_pending_slow_task_with_controller(
        &self,
        mut pending: PendingSlowTask,
        controller: martin_agent::RunController,
    ) -> Result<TurnOutcome, Box<dyn std::error::Error + Send + Sync>> {
        let cancel = controller.cancellation_token();
        let collect_all_sources = |pending: &PendingSlowTask| -> Vec<String> {
            let mut ids = pending.task_input.source_event_ids.clone();
            if !ids.iter().any(|s| s == &pending.primary_event_id) {
                ids.push(pending.primary_event_id.clone());
            }
            if let Some(ref live) = pending.live_source_event_ids {
                for eid in live.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    if !ids.iter().any(|s| s == eid) {
                        ids.push(eid.clone());
                    }
                }
            }
            ids
        };

        // Guard against recall TOCTOU across ALL contributing burst + steered events before starting SlowWorker
        if pending.persist_events {
            let mem_chk = Arc::clone(&self.memory);
            let sc = pending.scope.clone();
            let ids = collect_all_sources(&pending);
            let any_recalled = tokio::task::spawn_blocking(move || {
                for eid in &ids {
                    if mem_chk.is_event_recalled(&sc, eid)? {
                        return Ok::<_, MemoryError>(true);
                    }
                }
                Ok(false)
            })
            .await??;
            if any_recalled {
                return Err(Box::new(SeamError::Cancelled));
            }
        }

        let slow_started = Instant::now();
        let worker_out = Box::pin(self.slow_worker.execute_with_camel_and_sources(
            pending.task_input.clone(),
            controller,
            pending.live_source_event_ids.clone(),
            pending.pre_taint,
        ))
        .await?;
        let is_pending_approval = matches!(worker_out, SlowTaskOutput::PendingApproval { .. });

        let (mut raw_output_text, preserve_markdown, artifact_placeholder, total_usage) =
            match worker_out {
                SlowTaskOutput::DirectArtifact {
                    content,
                    compact_summary,
                    usage,
                } => (content, true, Some(compact_summary), usage),
                SlowTaskOutput::PendingApproval {
                    short_id,
                    tool_name,
                    reason,
                    usage,
                    ..
                } => {
                    // Immediately release SlowSlotGuard upon return (zero Slow-Slot DoS while awaiting Owner!).
                    let notice = if pending.scope.is_private()
                        && pending.primary_tier == TrustTier::Owner
                    {
                        format!(
                            "Action `{tool_name}` requires your approval (id `{short_id}`): {reason}\nReply `/approve {short_id}` or `/reject {short_id}` (or resolve in WebUI)."
                        )
                    } else {
                        format!(
                            "This external action (`{tool_name}`) requires Owner approval in private DM or WebUI (ref `{short_id}`)."
                        )
                    };
                    (notice, true, None, usage)
                }
                SlowTaskOutput::FoldedTask { folded, usage } => {
                    let mem4 = Arc::clone(&self.memory);
                    let scope_c = pending.scope.clone();
                    let as_of = pending.as_of_seq;
                    let scope_cfg_slow = self.persona_snapshot().load_scope_config(&pending.scope);
                    let tz_offset = scope_cfg_slow
                        .timezone_offset_hours
                        .or_else(env_tz_offset_hours);
                    let slow_eff_limits = self.effective_content_limits(&pending.scope);
                    let time_gap_secs = slow_eff_limits.time_gap_divider_secs;
                    let zone3_cap = slow_eff_limits.zone3_step_cap;
                    let zone3_fmt = slow_eff_limits.zone3_format;
                    let fold_now = host_now_ms();
                    let resolved_epoch = self
                        .resolve_active_zone3_epoch(
                            &pending.scope,
                            LlmTier::Fast,
                            &slow_eff_limits,
                            as_of,
                            tz_offset,
                            fold_now,
                        )
                        .await?;
                    let anchor_ov = resolved_epoch
                        .anchor_seq
                        .map(|seq| (seq, resolved_epoch.initial_day_marker.clone()));
                    let mut fresh_turns = tokio::task::spawn_blocking(move || {
                        mem4.load_zone3_transcript_turns_from_anchor(
                            &scope_c,
                            zone3_cap,
                            anchor_ov.as_ref().map(|(s, d)| (*s, d.as_deref())),
                            as_of,
                            tz_offset,
                            time_gap_secs,
                            zone3_fmt,
                        )
                    })
                    .await??;
                    append_unpersisted_block(
                        &mut fresh_turns,
                        pending.unpersisted_frame_block.as_deref(),
                    );

                    let mut anchor_note =
                        xml_block("worker_conclusion", &escape_xml_text(&folded.conclusion));
                    if !folded.exact_anchors.is_empty() {
                        let safe_anchors: Vec<String> = folded
                            .exact_anchors
                            .iter()
                            .map(|a| escape_xml_text(a))
                            .collect();
                        anchor_note.push_str(&format!(
                            "\n<exact_anchors>{}</exact_anchors>",
                            safe_anchors.join(" | ")
                        ));
                    }
                    pending.tail_parts.push(anchor_note);
                    let voiced_prompt = FourZonePrompt {
                        static_prefix: pending.zone1_prefix.clone(),
                        low_freq_memory_block: pending.low_freq_memory_block.clone(),
                        transcript_turns: fresh_turns,
                        transient_tail: pending.tail_parts.join("\n\n"),
                    };
                    let fold_attr = crate::telemetry::CallAttribution::new(
                        pending.task_input.task_id.clone(),
                        pending.scope.to_key(),
                        "voice_fold",
                    )
                    .with_gate_action(pending.gate_action.as_str());
                    let out = crate::telemetry::with_call_attribution(
                        fold_attr,
                        self.llm.generate_text(GenerateTextInput {
                            tier: LlmTier::Fast,
                            prompt: voiced_prompt,
                            max_tokens: self.voiced_max_output_tokens,
                            media: Vec::new(),
                            cancel: cancel.clone(),
                        }),
                    )
                    .await?;
                    if pending.persist_events {
                        self.commit_zone3_epoch(&pending.scope, &resolved_epoch, fold_now);
                    }
                    // Hard Security & Loop Fence (RFC-0005 §2.2): `<delegate>...</delegate>` is STRICTLY
                    // strip-only on `voice_fold` and NEVER re-enqueued (prevents VoiceFast -> SlowWorker loops).
                    let safe_folded_text = voice::strip_delegate_tags(&out.text);
                    let merged_usage = TokenUsage {
                        input_tokens: usage.input_tokens + out.usage.input_tokens,
                        cached_tokens: usage.cached_tokens + out.usage.cached_tokens,
                        output_tokens: usage.output_tokens + out.usage.output_tokens,
                    };
                    (safe_folded_text, false, None, merged_usage)
                }
            };

        if cancel.is_cancelled() {
            return Err(Box::new(SeamError::Cancelled));
        }

        // Re-check recall state across ALL contributing burst + steered events right before producing outbound reply
        let final_source_ids = collect_all_sources(&pending);
        if pending.persist_events {
            let mem_chk = Arc::clone(&self.memory);
            let sc = pending.scope.clone();
            let ids = final_source_ids.clone();
            let any_recalled = tokio::task::spawn_blocking(move || {
                for eid in &ids {
                    if mem_chk.is_event_recalled(&sc, eid)? {
                        return Ok::<_, MemoryError>(true);
                    }
                }
                Ok(false)
            })
            .await??;
            if any_recalled {
                return Err(Box::new(SeamError::Cancelled));
            }
        }

        // RFC-0005 §6.2 Replannable Slow-Task Delivery Gate (`> 3s` && `>= 2` newer group messages).
        if pending.scope.is_group() && !is_pending_approval {
            let elapsed_ms = slow_started.elapsed().as_millis() as u64;
            if elapsed_ms > DELIVERY_RECHECK_MIN_ELAPSED_MS
                && let Ok(recheck) = self
                    .evaluate_slow_delivery_recheck_with_sources(
                        &pending.scope,
                        &pending.primary_event_id,
                        &final_source_ids,
                        pending.mentions_bot,
                        pending.ack_sent,
                        elapsed_ms,
                        &raw_output_text,
                        &cancel,
                    )
                    .await
            {
                match recheck.action {
                    DeliveryRecheckAction::CancelStale => {
                        tracing::info!(
                            scope = %pending.scope,
                            primary_event_id = %pending.primary_event_id,
                            newer_messages = recheck.newer_messages,
                            tempo = ?recheck.current_tempo,
                            "slow delivery cancelled as stale by replannable delivery gate"
                        );
                        drop(pending._vision_single_flight_guards);
                        return Ok(TurnOutcome {
                            gate_action: pending.gate_action,
                            decision_provider: pending.decision_provider,
                            decision_latency_ms: pending.decision_latency_ms,
                            degraded_reason: pending.degraded_reason,
                            outbound: None,
                            extra_outbounds: Vec::new(),
                            followup_outbound: None,
                            persistence_plan: None,
                            salience: pending.salience,
                            token_usage: Some(total_usage),
                            pending_slow_task: None,
                        });
                    }
                    DeliveryRecheckAction::RephraseBridge => {
                        raw_output_text = recheck.final_text;
                    }
                    DeliveryRecheckAction::SendAsIs => {}
                }
            }
        }

        let prepared = self
            .prepare_outbound(
                &pending.scope,
                &pending.channel_id,
                &pending.primary_event_id,
                &final_source_ids,
                &pending.primary_actor_id,
                pending.primary_tier,
                pending.now_ts,
                pending.persist_events,
                pending.defer_outbound_persist,
                pending.updated_tempo_tag,
                pending.primary_stance_tag,
                false,
                pending.as_of_seq.map(|_| pending.now_ts),
                &raw_output_text,
                preserve_markdown,
                true,
                artifact_placeholder,
                !pending.ack_sent,
                &cancel,
            )
            .await?;

        // L2 Scoped Media Cache write-through for DelegateTask / DelegateArtifact Vision turns
        // (runs AFTER outbound audit succeeds; marks `is_complex_detail = true` for technical media tasks).
        if pending.persist_events
            && !cancel.is_cancelled()
            && !pending.uncached_vision_for_cache.is_empty()
            && let Some(OutboundAction::Text {
                text: ref safe_reply,
                ..
            }) = prepared.outbound
        {
            let slow_limits = self.effective_content_limits(&pending.scope);
            let fallback_hint = compact_snippet(safe_reply, 120);
            self.spawn_background_media_captioning(
                pending.scope.clone(),
                pending.uncached_vision_for_cache,
                pending._vision_single_flight_guards,
                None,
                Some(fallback_hint),
                true,
                &slow_limits,
            );
        } else {
            drop(pending._vision_single_flight_guards);
        }

        log_turn_telemetry(
            &pending.scope,
            pending.gate_action,
            &pending.decision_provider,
            pending.decision_latency_ms,
            pending.degraded_reason,
            Some(&total_usage),
        );

        Ok(TurnOutcome {
            gate_action: pending.gate_action,
            decision_provider: pending.decision_provider,
            decision_latency_ms: pending.decision_latency_ms,
            degraded_reason: pending.degraded_reason,
            outbound: prepared.outbound,
            extra_outbounds: prepared.extra_outbounds,
            followup_outbound: prepared.followup_outbound,
            persistence_plan: prepared.persistence_plan,
            salience: pending.salience,
            token_usage: Some(total_usage),
            pending_slow_task: None,
        })
    }

    /// Checks whether any of `source_event_ids` in `scope` has been recalled (used before sending
    /// paced multi-bubble follow-ups so a mid-pause Recall aborts remaining bubbles cleanly).
    pub async fn has_any_recalled_event(
        &self,
        scope: &ActiveScope,
        source_event_ids: &[String],
    ) -> bool {
        if source_event_ids.is_empty() {
            return false;
        }
        let mem = Arc::clone(&self.memory);
        let scope_c = scope.clone();
        let ids = source_event_ids.to_vec();
        tokio::task::spawn_blocking(move || {
            for eid in &ids {
                if mem.is_event_recalled(&scope_c, eid).unwrap_or(false) {
                    return true;
                }
            }
            false
        })
        .await
        .unwrap_or(false)
    }
}
