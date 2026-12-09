//! Slow-brain slot reservation, detached/inline SlowWorker execution, and recall guards.

use super::*;

impl SocialEngine {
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

        let (raw_output_text, preserve_markdown, artifact_placeholder, total_usage) = match Box::pin(
            self.slow_worker.execute_with_camel_and_sources(
                pending.task_input.clone(),
                controller,
                pending.live_source_event_ids.clone(),
                pending.pre_taint,
            ),
        )
        .await?
        {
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
                        anchor_ov
                            .as_ref()
                            .map(|(s, d)| (*s, d.as_deref())),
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
                    format!("[worker_conclusion]\n{}", escape_xml_text(&folded.conclusion));
                if !folded.exact_anchors.is_empty() {
                    let safe_anchors: Vec<String> = folded
                        .exact_anchors
                        .iter()
                        .map(|a| escape_xml_text(a))
                        .collect();
                    anchor_note.push_str(&format!(
                        "\n[exact_anchors]: {}",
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
