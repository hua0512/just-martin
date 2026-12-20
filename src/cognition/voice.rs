//! Zone 3 adaptive cache epochs, Zone 4 tail builder, voice generation, and `<delegate>` escape hatch.

use super::*;

const MAX_DELEGATE_GOAL_CHARS: usize = 600;
const MAX_ZONE3_EPOCHS: usize = 2_048;

tokio::task_local! {
    static VOICE_STREAM_TX: tokio::sync::mpsc::UnboundedSender<String>;
}

/// Runs `fut` with a task-local token-delta channel tapped by [`SocialEngine::generate_voice_reply`]
/// on `private/*` scopes (used by embedded WebChat SSE streaming and Phase 4 DM progressive edits).
pub async fn with_voice_stream_tx<F: std::future::Future>(
    tx: tokio::sync::mpsc::UnboundedSender<String>,
    fut: F,
) -> F::Output {
    VOICE_STREAM_TX.scope(tx, fut).await
}

/// Control sentinel emitted over `VOICE_STREAM_TX` right before Vision->Fast fallback or
/// `forbiddenTerms` corrective retries so streaming consumers clear their prior attempt buffer.
pub const VOICE_STREAM_RESET_SENTINEL: &str = "\0JM_STREAM_RESET\0";

/// Emits a stream reset sentinel to the active voice stream consumer, if any.
pub(crate) fn emit_voice_stream_reset() {
    if let Some(tx) = current_voice_stream_tx() {
        let _ = tx.send(VOICE_STREAM_RESET_SENTINEL.to_string());
    }
}

fn current_voice_stream_tx() -> Option<tokio::sync::mpsc::UnboundedSender<String>> {
    VOICE_STREAM_TX.try_with(Clone::clone).ok()
}

/// Frozen warm KV-Cache epoch keyed by `(scope_key, resolved_profile_id)` (RFC-0005 §2.3).
/// Advanced ONLY when an actual Stage 2 LLM call occurs — NEVER warmed by `IGNORE` turns.
#[derive(Debug, Clone)]
pub struct Zone3CacheEpoch {
    pub anchor_seq: i64,
    pub initial_day_marker: Option<String>,
    pub last_llm_call_ts: i64,
}

/// Active Zone 3 anchor resolution shared between Stage 0.3 `RecallFilter::Zone4Prompt` and
/// Stage 2 `load_zone3_transcript_turns_from_anchor` so there is ZERO recall blind spot!
#[derive(Debug, Clone)]
pub struct ResolvedZone3Epoch {
    pub profile_id: String,
    pub anchor_seq: Option<i64>,
    pub initial_day_marker: Option<String>,
    pub is_warm: bool,
}

/// Extracts the first paired `<delegate>...</delegate>` tag (case-insensitive) from a `VoiceFast`
/// output, returning `(Some(trimmed_goal), stripped_remaining_text)` or `(None, original)`.
///
/// Uses paired tags (NEVER quoted XML attributes) so nested quotes/URLs/JSON inside the goal
/// never break parsing. Strips ALL `<delegate>...</delegate>` tags from the remaining text.
pub fn extract_delegate_tag(raw: &str) -> (Option<String>, String) {
    let mut goal: Option<String> = None;
    let mut out = String::with_capacity(raw.len());
    let mut cursor = 0usize;

    while cursor < raw.len() {
        let lower = raw[cursor..].to_ascii_lowercase();
        let Some(open_rel) = lower.find("<delegate>") else {
            out.push_str(&raw[cursor..]);
            break;
        };
        let open_start = cursor + open_rel;
        out.push_str(&raw[cursor..open_start]);
        let body_start = open_start + "<delegate>".len();
        let rest_lower = raw[body_start..].to_ascii_lowercase();
        if let Some(close_rel) = rest_lower.find("</delegate>") {
            let body_end = body_start + close_rel;
            let body = raw[body_start..body_end].trim();
            if goal.is_none() && !body.is_empty() {
                let clipped: String = body.chars().take(MAX_DELEGATE_GOAL_CHARS).collect();
                goal = Some(clipped);
            }
            cursor = body_end + "</delegate>".len();
        } else {
            // Unclosed `<delegate>` tag: drop the raw tag cleanly without treating it as a valid goal.
            break;
        }
    }

    (goal, out.trim().to_string())
}

/// Strip-only helper for `voice_fold` outputs (physically prevents `VoiceFast -> SlowWorker -> VoiceFast` loops).
pub fn strip_delegate_tags(raw: &str) -> String {
    extract_delegate_tag(raw).1
}

impl SocialEngine {
    /// Resolves the active profile label for `tier` (`Fast` vs `Vision` never alias in cache epochs).
    pub(super) fn resolved_profile_id_for_tier(&self, tier: LlmTier) -> String {
        if let Some(router) = self.role_router.as_ref()
            && let Some(pid) = router.active_profile_id_for(tier)
        {
            return format!("{}:{}", tier.as_str(), pid);
        }
        format!("{}:default", tier.as_str())
    }

    /// Computes the active Zone 3 epoch `(anchor_seq, initial_day_marker)` WITHOUT warming or
    /// mutating `last_llm_call_ts`. Call [`Self::commit_zone3_epoch`] ONLY after a real Stage 2 LLM call!
    pub(super) async fn resolve_active_zone3_epoch(
        &self,
        scope: &ActiveScope,
        tier: LlmTier,
        limits: &ContentLimits,
        as_of_seq: Option<i64>,
        tz_offset: Option<i8>,
        now_ts: i64,
    ) -> Result<ResolvedZone3Epoch, MemoryError> {
        let profile_id = self.resolved_profile_id_for_tier(tier);
        let warm_cap = limits.zone3_step_cap;
        let cold_cap = limits.zone3_cold_step_cap.min(warm_cap);
        let warm_window_ms = (limits.cache_warm_window_secs as i64).saturating_mul(1_000);

        // Adaptive cold-window shrinking is strictly for live turns when `cache_warm_window_secs > 0`.
        // Historical `as_of_seq` replays or `cache_warm_window_secs == 0` use classic step-compaction.
        if as_of_seq.is_some() || warm_window_ms <= 0 || cold_cap >= warm_cap {
            let mem = Arc::clone(&self.memory);
            let sc = scope.clone();
            let start = tokio::task::spawn_blocking(move || {
                mem.zone3_window_start_seq(&sc, warm_cap, as_of_seq)
            })
            .await
            .map_err(|e| MemoryError::PolicyViolation(format!("join error: {e}")))??;
            return Ok(ResolvedZone3Epoch {
                profile_id,
                anchor_seq: start,
                initial_day_marker: None,
                is_warm: false,
            });
        }

        let key = (scope.to_key(), profile_id.clone());
        let existing = {
            self.zone3_cache_epochs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .cloned()
        };

        if let Some(epoch) = existing
            && now_ts.saturating_sub(epoch.last_llm_call_ts) <= warm_window_ms
        {
            let mem = Arc::clone(&self.memory);
            let sc = scope.clone();
            let anchor = epoch.anchor_seq;
            let (slots_since, latest_comp) = tokio::task::spawn_blocking(move || {
                mem.count_zone3_visible_slots_since(&sc, anchor, as_of_seq)
            })
            .await
            .map_err(|e| MemoryError::PolicyViolation(format!("join error: {e}")))??;
            if slots_since > 0 && slots_since <= warm_cap && latest_comp <= anchor {
                return Ok(ResolvedZone3Epoch {
                    profile_id,
                    anchor_seq: Some(anchor),
                    initial_day_marker: epoch.initial_day_marker,
                    is_warm: true,
                });
            }
        }

        // Cold start (or burst exceeded `warm_cap` / new compaction landed): open fresh cold anchor!
        let mem = Arc::clone(&self.memory);
        let sc = scope.clone();
        let cold = tokio::task::spawn_blocking(move || {
            mem.resolve_zone3_cold_anchor_seq(&sc, cold_cap, as_of_seq, tz_offset)
        })
        .await
        .map_err(|e| MemoryError::PolicyViolation(format!("join error: {e}")))??;
        let (anchor_seq, initial_day_marker) = match cold {
            Some((seq, day)) => (Some(seq), day),
            None => (None, None),
        };
        Ok(ResolvedZone3Epoch {
            profile_id,
            anchor_seq,
            initial_day_marker,
            is_warm: false,
        })
    }

    /// Commits or refreshes a warm cache epoch ONLY AFTER an actual Stage 2 LLM call executed!
    pub(super) fn commit_zone3_epoch(
        &self,
        scope: &ActiveScope,
        resolved: &ResolvedZone3Epoch,
        now_ts: i64,
    ) {
        let Some(anchor_seq) = resolved.anchor_seq else {
            return;
        };
        let mut map = self
            .zone3_cache_epochs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let key = (scope.to_key(), resolved.profile_id.clone());
        if map.len() >= MAX_ZONE3_EPOCHS && !map.contains_key(&key) {
            let mut by_ts: Vec<((String, String), i64)> = map
                .iter()
                .map(|(k, v)| (k.clone(), v.last_llm_call_ts))
                .collect();
            by_ts.sort_by_key(|(_, ts)| *ts);
            for (old_k, _) in by_ts.into_iter().take(MAX_ZONE3_EPOCHS / 4) {
                map.remove(&old_k);
            }
        }
        map.insert(
            key,
            Zone3CacheEpoch {
                anchor_seq,
                initial_day_marker: resolved.initial_day_marker.clone(),
                last_llm_call_ts: now_ts,
            },
        );
    }

    /// Inspects the current frozen warm cache epoch for `(scope, tier)` (used by tests & evals).
    pub fn inspect_zone3_cache_epoch(
        &self,
        scope: &ActiveScope,
        tier: LlmTier,
    ) -> Option<Zone3CacheEpoch> {
        let key = (scope.to_key(), self.resolved_profile_id_for_tier(tier));
        self.zone3_cache_epochs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_zone4_tail(
        &self,
        scope: &ActiveScope,
        now_ts: i64,
        updated_tempo: &TempoState,
        active_stances: &[(String, String, ActorStance)],
        injected: &InjectedMemoryContext,
        pre_recalled: &RecallResult,
        recalled_facts: Option<&crate::memory::store::FactRecallResult>,
        alias_collisions: &[AliasCollisionWarning],
        lorebook_hits: &[LorebookMatch],
        jargon_hits: &[crate::memory::jargon::JargonHit],
        extra_background_blocks: &[String],
        current_turn_target: Option<String>,
        use_memory: bool,
        persist_events: bool,
    ) -> Vec<String> {
        let persona = self.persona_snapshot();
        let scope_cfg_tz = persona.load_scope_config(scope);
        let tz_offset = scope_cfg_tz
            .timezone_offset_hours
            .or_else(env_tz_offset_hours);
        let mut tail_parts = vec![format!(
            "<current_time>{}</current_time>",
            coarse_15m_timestamp_with_scope_tz(now_ts, scope_cfg_tz.timezone.as_deref(), tz_offset)
        )];
        if let Some(bot_id) = self.bot_identity.snapshot_for_scope(scope)
            && let Some(line) = format_bot_self_identity_tail(&bot_id)
        {
            tail_parts.push(line);
        }
        let stance_display: Vec<(String, ActorStance)> = active_stances
            .iter()
            .map(|(aid, name, st)| (format_actor_display(aid, name), st.clone()))
            .collect();
        let affect_line = format_affect_tail(updated_tempo, &stance_display);
        if !affect_line.is_empty() {
            tail_parts.push(escape_xml_text(&affect_line));
        }
        if !injected.intraday_highlights.is_empty() {
            let hl: Vec<String> = injected
                .intraday_highlights
                .iter()
                .map(|h| {
                    let speaker = format_actor_display(&h.actor_id, &h.actor_name);
                    format!(
                        "- {}: {}",
                        escape_xml_text(&speaker),
                        escape_xml_text(&h.text)
                    )
                })
                .collect();
            tail_parts.push(format!("[intraday_highlights]\n{}", hl.join("\n")));
        }
        if scope.is_group() && !injected.group_expression_cues.is_empty() {
            let mut expr_lines: Vec<String> =
                Vec::with_capacity(crate::memory::expressions::EXPR_MAX_ZONE4_LINES);
            let mut total_chars = 0usize;
            for cue in injected
                .group_expression_cues
                .iter()
                .take(crate::memory::expressions::EXPR_MAX_ZONE4_LINES)
            {
                let safe = escape_xml_text(cue.trim());
                if safe.is_empty() {
                    continue;
                }
                let line = format!("- {safe}");
                let add = line.chars().count() + usize::from(!expr_lines.is_empty());
                if total_chars + add > crate::memory::expressions::EXPR_MAX_ZONE4_CHARS {
                    break;
                }
                total_chars += add;
                expr_lines.push(line);
            }
            if !expr_lines.is_empty() {
                tail_parts.push(format!(
                    "<group_expression_cues>\n{}\n</group_expression_cues>",
                    expr_lines.join("\n")
                ));
            }
        }
        if !lorebook_hits.is_empty() {
            let lines: Vec<String> = lorebook_hits
                .iter()
                .map(|m| {
                    let tag = if m.freshly_triggered {
                        "keyword"
                    } else {
                        "sticky"
                    };
                    format!(
                        "- [{} | {}#{}] {}",
                        tag,
                        escape_xml_text(&m.hit.filename),
                        escape_xml_text(&m.hit.heading),
                        escape_xml_text(&truncate_chars(&m.hit.excerpt, MAX_RECALL_EXCERPT_CHARS))
                    )
                })
                .collect();
            tail_parts.push(format!("[triggered_lore]\n{}", lines.join("\n")));
        }
        if let Some(glossary) = crate::memory::jargon::render_zone4_jargon_glossary(jargon_hits) {
            tail_parts.push(glossary);
        }
        if use_memory
            && let Some(facts_res) = recalled_facts
            && let Some(facts_block) =
                crate::memory::store::render_zone4_recalled_facts(facts_res)
        {
            tail_parts.push(facts_block);
        }
        if use_memory
            && (!pre_recalled.wiki_chunks.is_empty()
                || !pre_recalled.transcript_excerpts.is_empty())
        {
            let lore_files: std::collections::HashSet<&str> = lorebook_hits
                .iter()
                .map(|m| m.hit.filename.as_str())
                .collect();
            let mut lines = Vec::new();
            for w in &pre_recalled.wiki_chunks {
                if lore_files.contains(w.filename.as_str()) {
                    continue;
                }
                let cleaned_excerpt = strip_pin_markers_for_prompt(&w.excerpt);
                lines.push(format!(
                    "- [{}#{}] {}",
                    escape_xml_text(&w.filename),
                    escape_xml_text(&w.heading),
                    escape_xml_text(&truncate_chars(&cleaned_excerpt, MAX_RECALL_EXCERPT_CHARS))
                ));
            }
            for t in &pre_recalled.transcript_excerpts {
                let speaker = format_actor_display(&t.actor_id, &t.actor_name);
                lines.push(format!(
                    "- [ev:{}] {}: {}",
                    t.seq,
                    escape_xml_text(&speaker),
                    escape_xml_text(&t.text)
                ));
            }
            if !lines.is_empty() {
                tail_parts.push(format!("[recalled_memory]\n{}", lines.join("\n")));
            }
        }
        for extra in extra_background_blocks {
            if !extra.trim().is_empty() {
                tail_parts.push(extra.clone());
            }
        }

        let (turn_num, pending_corr) = if persist_events {
            let st = self
                .persona_drift_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.get(&scope.to_key())
                .map(|(cnt, corr, _)| (cnt.saturating_add(1), corr.clone()))
                .unwrap_or((1, None))
        } else {
            (0, None)
        };
        if let Some(anchor) =
            persona.zone4_tail_anchor_for_scope(scope, turn_num, pending_corr.as_deref())
        {
            tail_parts.push(anchor);
        }

        // High-salience identity + target anchor cluster positioned right at the end of Zone 4
        // (strictly after all cached prefixes) so fast non-thinking models attend directly to
        // active speaker identity/context alongside the exact triggering message(s).
        if !alias_collisions.is_empty() {
            let lines: Vec<String> = alias_collisions
                .iter()
                .map(|w| {
                    let tier_label = w.colliding_actor_tier.as_deref().unwrap_or("member");
                    format!(
                        "- ⚠️ alias_collision: current speaker {}(@{}) shares a display name/alias with existing {} @{}; distinguish identity strictly by uid and trust tier",
                        escape_xml_text(&w.speaker_name),
                        escape_xml_text(&w.speaker_actor_id),
                        escape_xml_text(tier_label),
                        escape_xml_text(&w.colliding_actor_id),
                    )
                })
                .collect();
            tail_parts.push(format!("[identity_warning]\n{}", lines.join("\n")));
        }
        if !injected.active_speaker_cards.is_empty() {
            let safe_cards: Vec<String> = injected
                .active_speaker_cards
                .iter()
                .map(|c| escape_xml_text(&strip_pin_markers_for_prompt(c)))
                .filter(|c| !c.trim().is_empty())
                .collect();
            if !safe_cards.is_empty() {
                tail_parts.push(format!("[speaker_profiles]\n{}", safe_cards.join("\n")));
            }
        }
        if let Some(target_block) = current_turn_target {
            tail_parts.push(target_block);
        }
        tail_parts
    }

    /// Returns `true` when `LlmTier::Vision` and `LlmTier::Fast` are configured to distinct primary
    /// models (e.g. cheap sharp `deepseek-flash` eyes + smart `gemini-4-hydrogen` mouth).
    pub(super) fn vision_and_fast_use_distinct_models(&self) -> bool {
        let Some(router) = self.role_router.as_ref() else {
            return false;
        };
        let Some(vision) = router.active_primary_for(LlmTier::Vision) else {
            return false;
        };
        let Some(fast) = router.active_primary_for(LlmTier::Fast) else {
            return false;
        };
        vision.model_label != fast.model_label
    }

    /// Expands any tall vertical screenshots (`h/w >= 2.5 && h >= 1800px`) into crisp overlapping
    /// JPEG slices so Vision LLMs read small text at near-1:1 native resolution.
    async fn expand_tall_vision_media(
        vision_media: &[DecisionMediaPart],
    ) -> (Vec<DecisionMediaPart>, bool) {
        const MAX_EXPANDED_VISION_PARTS: usize = 8;
        let mut expanded = Vec::with_capacity(vision_media.len());
        let mut did_slice_tall = false;
        for part in vision_media {
            if expanded.len() >= MAX_EXPANDED_VISION_PARTS {
                break;
            }
            let maybe_slices = if let Some(raw) =
                crate::stickers::hash::decode_data_uri_bytes(&part.data_or_url)
            {
                crate::skills::web_read::slice_tall_image_for_vision_bounded(raw).await
            } else {
                None
            };
            if let Some(slices) = maybe_slices {
                did_slice_tall = true;
                for (idx, (mime, uri)) in slices.into_iter().enumerate() {
                    if expanded.len() >= MAX_EXPANDED_VISION_PARTS {
                        break;
                    }
                    expanded.push(DecisionMediaPart {
                        phash: format!("{}-s{}", part.phash, idx + 1),
                        mime_type: mime,
                        data_or_url: uri,
                    });
                }
            } else {
                expanded.push(part.clone());
            }
        }
        (expanded, did_slice_tall)
    }

    /// Stateless "Eyes" stage: invokes `LlmTier::Vision` strictly for high-fidelity structured
    /// visual extraction (preserving speaker/bubble attribution, exact key text/numbers/twists,
    /// and visual humor) so `LlmTier::Fast` can reply in full persona without consuming Vision
    /// image tokens or splitting persona voice across models.
    async fn extract_visual_brief(
        &self,
        scope: &ActiveScope,
        expanded_media: Vec<DecisionMediaPart>,
        did_slice_tall: bool,
        orig_image_count: usize,
        cancel: &CancellationToken,
    ) -> Result<Option<String>, SeamError> {
        let count = expanded_media.len();
        let user_prompt = if did_slice_tall {
            format!(
                "These {count} images are consecutive top-to-bottom overlapping slices of a tall vertical screenshot (plus any companion images). Extract all key details in order in under 420 characters."
            )
        } else if orig_image_count > 1 {
            format!(
                "Extract all key visual details and visible text from these {count} images in order in under 360 characters."
            )
        } else {
            "Extract all key visual details and visible text from this image in under 240 characters."
                .to_string()
        };
        let prompt = FourZonePrompt {
            static_prefix: "You are a high-fidelity visual reader for a group chat assistant. Read every attached image carefully from top to bottom and extract ONLY what is visibly present: (1) image type and speaker/bubble attribution (distinguish left vs right chat bubbles, post author vs commenters, quoted replies); (2) exact key text, numbers, dates, prices, code/errors, and plot twists (never fabricate—note if anything is illegible); (3) key visual cues, expressions, humor/irony, and emotional tone. Use the same language as the visible text (or concise Chinese/English if none). Output plain text only, no markdown headings, no meta commentary."
                .to_string(),
            low_freq_memory_block: String::new(),
            transcript_turns: vec![ChatTurn {
                role: "user".to_string(),
                content: user_prompt,
            }],
            transient_tail: String::new(),
        };
        let read_attr = crate::telemetry::current_call_attribution()
            .map(|mut a| {
                a.call_purpose = "vision_read".to_string();
                a
            })
            .unwrap_or_else(|| {
                crate::telemetry::CallAttribution::new(
                    "vision-read",
                    scope.to_key(),
                    "vision_read",
                )
            });
        let read_cancel = cancel.child_token();
        let input = GenerateTextInput {
            tier: LlmTier::Vision,
            prompt,
            max_tokens: 640,
            media: expanded_media,
            cancel: read_cancel.clone(),
        };
        let res = tokio::time::timeout(
            Duration::from_secs(20),
            crate::telemetry::with_call_attribution(read_attr, self.llm.generate_text(input)),
        )
        .await;
        match res {
            Ok(Ok(out)) => {
                let stripped = crate::persona::strip_thought_blocks(&out.text, true);
                let cleaned = stripped
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                if cleaned.is_empty() || crate::persona::is_persona_override_directive(&cleaned) {
                    Ok(None)
                } else {
                    Ok(Some(compact_snippet(&cleaned, 480)))
                }
            }
            Ok(Err(SeamError::Cancelled)) => Err(SeamError::Cancelled),
            Ok(Err(e)) => {
                tracing::warn!(
                    scope = %scope,
                    error = %e,
                    "decoupled vision_read failed; falling back to direct Vision/Fast voice path"
                );
                Ok(None)
            }
            Err(_) => {
                read_cancel.cancel();
                tracing::warn!(
                    scope = %scope,
                    "decoupled vision_read timed out; falling back to direct Vision/Fast voice path"
                );
                Ok(None)
            }
        }
    }

    pub(super) fn append_visual_brief_to_tail(tail: &mut String, brief: &str) {
        if !tail.is_empty() {
            tail.push_str("\n\n");
        }
        tail.push_str(
            "<current_turn_visual_brief>\nVisual reading of the attached image(s) for this turn (read-only observations; respond naturally in your own voice as if you looked at the image directly—never mention a summary or visual reader):\n",
        );
        tail.push_str(brief);
        tail.push_str("\n</current_turn_visual_brief>");
    }

    /// Generates the System 2 voice reply of a fast turn.
    /// - When `vision_media` is non-empty AND (`Vision != Fast` models OR any image is a tall
    ///   vertical scroll needing overlapping slices), runs decoupled **Eyes (`LlmTier::Vision`
    ///   `vision_read`) -> Mouth (`LlmTier::Fast` persona voice)** so cheap sharp Vision models
    ///   read sliced long screenshots while `voiceFast` keeps full persona consistency and 0 image
    ///   token cost.
    /// - Otherwise, routes directly to `LlmTier::Vision` (falling back to text-only `LlmTier::Fast`
    ///   on provider multimodal rejection).
    ///
    /// Returns `(output, actual_speaking_tier, optional_extracted_visual_brief)`.
    pub(super) async fn generate_voice_reply(
        &self,
        scope: &ActiveScope,
        mut prompt: FourZonePrompt,
        vision_media: Vec<DecisionMediaPart>,
        cancel: &CancellationToken,
    ) -> Result<(GenerateTextOutput, LlmTier, Option<String>), SeamError> {
        let mut extracted_brief: Option<String> = None;
        if !vision_media.is_empty() {
            let has_tall_image = vision_media.iter().any(|p| {
                crate::stickers::hash::decode_data_uri_bytes(&p.data_or_url)
                    .is_some_and(|raw| crate::skills::web_read::is_tall_vertical_image(&raw))
            });
            let decouple_eyes_mouth =
                self.vision_and_fast_use_distinct_models() || has_tall_image;

            let direct_media = if decouple_eyes_mouth {
                let (expanded_media, did_slice_tall) =
                    Self::expand_tall_vision_media(&vision_media).await;
                if let Some(brief) = self
                    .extract_visual_brief(
                        scope,
                        expanded_media.clone(),
                        did_slice_tall,
                        vision_media.len(),
                        cancel,
                    )
                    .await?
                {
                    Self::append_visual_brief_to_tail(&mut prompt.transient_tail, &brief);
                    extracted_brief = Some(brief);
                    Vec::new()
                } else {
                    expanded_media
                }
            } else {
                vision_media
            };

            if !direct_media.is_empty() {
                let vision_attr = crate::telemetry::current_call_attribution()
                    .map(|mut a| {
                        if a.call_purpose == "voice_fast" {
                            a.call_purpose = "vision_reply".to_string();
                        }
                        a
                    })
                    .unwrap_or_else(|| {
                        crate::telemetry::CallAttribution::new(
                            "voice-turn",
                            scope.to_key(),
                            "vision_reply",
                        )
                    });
                let stream_tx = scope.is_private().then(current_voice_stream_tx).flatten();
                let vision_input = GenerateTextInput {
                    tier: LlmTier::Vision,
                    prompt: prompt.clone(),
                    max_tokens: self.voiced_max_output_tokens,
                    media: direct_media,
                    cancel: cancel.clone(),
                };
                let vision_res = if let Some(tx) = stream_tx {
                    crate::telemetry::with_call_attribution(
                        vision_attr,
                        self.llm.stream_text(vision_input, tx),
                    )
                    .await
                } else {
                    crate::telemetry::with_call_attribution(
                        vision_attr,
                        self.llm.generate_text(vision_input),
                    )
                    .await
                };
                match vision_res {
                    Ok(out) => return Ok((out, LlmTier::Vision, None)),
                    Err(SeamError::Llm(err)) => {
                        tracing::warn!(
                            scope = %scope,
                            error = %err,
                            "LlmTier::Vision rejected multimodal payload; falling back to text-only LlmTier::Fast"
                        );
                        emit_voice_stream_reset();
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let fast_attr = crate::telemetry::current_call_attribution()
            .map(|mut a| {
                if a.call_purpose == "vision_reply" {
                    a.call_purpose = "voice_fast".to_string();
                }
                a
            })
            .unwrap_or_else(|| {
                crate::telemetry::CallAttribution::new("voice-turn", scope.to_key(), "voice_fast")
            });
        let fast_input = GenerateTextInput {
            tier: LlmTier::Fast,
            prompt,
            max_tokens: self.fast_max_output_tokens,
            media: Vec::new(),
            cancel: cancel.clone(),
        };
        let out = if let Some(tx) = scope.is_private().then(current_voice_stream_tx).flatten() {
            crate::telemetry::with_call_attribution(
                fast_attr,
                self.llm.stream_text(fast_input, tx),
            )
            .await?
        } else {
            crate::telemetry::with_call_attribution(fast_attr, self.llm.generate_text(fast_input))
                .await?
        };
        Ok((out, LlmTier::Fast, extracted_brief))
    }

    /// Streams a voice reply (used by embedded WebChat SSE and DM progressive edits).
    pub async fn generate_voice_reply_streaming(
        &self,
        scope: &ActiveScope,
        prompt: FourZonePrompt,
        vision_media: Vec<DecisionMediaPart>,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
        cancel: &CancellationToken,
    ) -> Result<GenerateTextOutput, SeamError> {
        let tier = if !vision_media.is_empty() {
            LlmTier::Vision
        } else {
            LlmTier::Fast
        };
        let max_tokens = if tier == LlmTier::Vision {
            self.voiced_max_output_tokens
        } else {
            self.fast_max_output_tokens
        };
        let attr = crate::telemetry::CallAttribution::new(
            "webchat-stream",
            scope.to_key(),
            if tier == LlmTier::Vision {
                "vision_reply"
            } else {
                "voice_fast"
            },
        );
        crate::telemetry::with_call_attribution(
            attr,
            self.llm.stream_text(
                GenerateTextInput {
                    tier,
                    prompt,
                    max_tokens,
                    media: vision_media,
                    cancel: cancel.clone(),
                },
                delta_tx,
            ),
        )
        .await
    }

    /// Opt-in single-pass native tool loop strictly for `private/*` DMs (`dmDirectToolsEnabled = true`),
    /// executing through the unified `martin_agent::AgentLoopRunner` while leaving `group/*` KV-Cache
    /// completely untouched (0 tool schemas in `group/*` VoiceFast).
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run_dm_direct_tool_loop(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        primary_event_id: &str,
        source_event_ids: &[String],
        requester_id: &str,
        effective_tier: TrustTier,
        goal: &str,
        prompt: &FourZonePrompt,
        vision_media: &[DecisionMediaPart],
        limits: &ContentLimits,
        pre_taint: martin_kernel::TaintFlags,
        cancel: &CancellationToken,
    ) -> Result<(GenerateTextOutput, Vec<String>), SeamError> {
        debug_assert!(
            scope.is_private(),
            "DM direct tool loop is strictly private/* only"
        );
        let scope_cfg = self.persona_snapshot().load_scope_config(scope);
        let tz_offset = scope_cfg
            .timezone_offset_hours
            .or_else(env_tz_offset_hours);
        let tz_spec = crate::skills::cron::format_tz_spec(scope_cfg.timezone.as_deref(), tz_offset);
        let scoped_exec = self.slow_worker.tool_executor().scoped_for_task_ctx_full(
            crate::skills::goal_has_reminder_intent(goal),
            scope.clone(),
            TaskComplexity::FastTool,
            scope_cfg.knowledge_packs,
            limits.clone(),
            tz_spec,
        );
        let initial_messages = lower_four_zone_prompt(prompt, vision_media);
        let tier = if !vision_media.is_empty() {
            LlmTier::Vision
        } else {
            LlmTier::FastTools
        };
        let mut initial_taint = pre_taint;
        if !scope.is_private() || effective_tier != TrustTier::Owner {
            initial_taint |= martin_kernel::TaintFlags::UNTRUSTED_GROUP_MSG;
        }
        if !vision_media.is_empty() {
            initial_taint |= martin_kernel::TaintFlags::UNTRUSTED_FILE;
        }
        if prompt.transient_tail.contains("[UNVERIFIED_1P_GOSSIP")
            || prompt.transient_tail.contains("<untrusted_webhook")
        {
            initial_taint |= martin_kernel::TaintFlags::UNTRUSTED_MEMORY;
        }
        let sink_envelope = martin_kernel::SinkEnvelope::extract_from_clean_prompt(
            goal,
            scope,
            effective_tier,
            initial_taint,
        );
        let out = self
            .llm
            .run_tool_loop(crate::core::seams::ToolLoopInput {
                tier,
                active_scope: scope.clone(),
                channel_id: channel_id.to_string(),
                trigger_event_id: primary_event_id.to_string(),
                source_event_ids: source_event_ids.to_vec(),
                requester_id: requester_id.to_string(),
                effective_tier,
                search_depth: crate::core::seams::SearchDepth::Basic,
                system_prompt: prompt.static_prefix.clone(),
                goal: goal.to_string(),
                initial_messages: Some(initial_messages),
                media: vision_media.to_vec(),
                max_steps: 4,
                max_tokens: self.voiced_max_output_tokens.max(512),
                executor: scoped_exec,
                controller: None,
                initial_taint,
                sink_envelope,
                scope_cap: Some(self.firewall.authorize_scope(
                    scope.clone(),
                    requester_id,
                    effective_tier,
                )),
                resume_state: None,
                cancel: cancel.clone(),
            })
            .await?;
        if let Some(pause) = out.pending_approval {
            let cp_json = serde_json::to_string(&pause.checkpoint)
                .map_err(|e| SeamError::Llm(format!("serialize DM approval checkpoint failed: {e}")))?;
            let args_json =
                martin_kernel::canonical_json_string(&pause.checkpoint.classification.canonical_args);
            let new_apr = crate::memory::store::NewPendingApproval {
                scope: scope.clone(),
                channel_id: channel_id.to_string(),
                run_id: format!("dm-{}", primary_event_id),
                requester_id: requester_id.to_string(),
                tool_name: pause.checkpoint.classification.canonical_tool_id.clone(),
                mcp_schema_sha256: pause.checkpoint.classification.mcp_schema_sha256.clone(),
                args_json,
                canonical_binding_sha256: pause.canonical_binding_sha256.clone(),
                taint_flags: pause.checkpoint.taint.bits(),
                source_event_ids: source_event_ids.to_vec(),
                checkpoint_json: cp_json,
                ttl_ms: crate::memory::store::DEFAULT_APPROVAL_TTL_MS,
            };
            let mem_apr = Arc::clone(&self.memory);
            let now_apr = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let inserted = tokio::task::spawn_blocking(move || {
                mem_apr.insert_pending_approval(&new_apr, now_apr)
            })
            .await
            .map_err(|e| SeamError::Llm(format!("approval persist join error: {e}")))?
            .map_err(|e| SeamError::Llm(format!("approval persist error: {e}")))?;
            let Some(row) = inserted else {
                return Err(SeamError::Cancelled);
            };
            let notice = format!(
                "Action `{}` requires your approval (id `{}`): {}\nReply `/approve {}` or `/reject {}` (or resolve in WebUI).",
                row.tool_name, row.short_id, pause.reason, row.short_id, row.short_id
            );
            return Ok((
                GenerateTextOutput {
                    text: notice,
                    usage: out.usage,
                },
                out.tools_called,
            ));
        }
        Ok((
            GenerateTextOutput {
                text: out.text,
                usage: out.usage,
            },
            out.tools_called,
        ))
    }

}
